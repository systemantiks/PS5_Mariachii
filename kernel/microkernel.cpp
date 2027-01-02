// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "kernel/microkernel_internal.h"
#include "gpu/parallel_recorder.h"
#include "kernel/clock_domains.h"
#include "platform/sigaltstack_guard.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
#include "kernel/guest_trace.h"
#endif
#include "platform/hot_config.h"
#ifndef MARIACHII_PUBLIC_BUILD
#include "shader/compiler_interface.h"
#endif
#include "platform/mcrash.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>

#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <sched.h>
#include <unistd.h>

namespace mariachii::kernel {

Microkernel::Microkernel() {
#ifndef MARIACHII_PUBLIC_BUILD
    detail::NoteCondInstanceCreated();
#endif
    InitPiMutex(&rescue_mtx_);
    pthread_cond_init(&rescue_cv_, nullptr);
    InitPiMutex(&pause_mtx_);
    pthread_cond_init(&pause_cv_, nullptr);
    InitPiMutex(&activity_mtx_);
    pthread_cond_init(&activity_cv_, nullptr);
    InitPiMutex(&thread_mtx_);
    InitPiMutex(&exited_log_mtx_);
    InitPiMutex(&mem_mtx_);
    InitPiMutex(&event_mtx_);
    for (auto& cs : core_sched_) InitPiMutex(&cs.mtx);
    for (auto& mb : mtx_buckets_) InitPiMutex(&mb.mtx);
    for (auto& cb : cv_buckets_) InitPiMutex(&cb.mtx);
}

Microkernel::~Microkernel() {
    Shutdown();
    for (auto& cb : cv_buckets_) pthread_mutex_destroy(&cb.mtx);
    for (auto& mb : mtx_buckets_) pthread_mutex_destroy(&mb.mtx);
    for (auto& cs : core_sched_) pthread_mutex_destroy(&cs.mtx);
    pthread_mutex_destroy(&event_mtx_);
    pthread_mutex_destroy(&mem_mtx_);
    pthread_mutex_destroy(&exited_log_mtx_);
    pthread_mutex_destroy(&thread_mtx_);
    MARIACHII_COND_CLEAR(&rescue_cv_);
    pthread_cond_destroy(&rescue_cv_);
    pthread_mutex_destroy(&rescue_mtx_);
    pthread_cond_destroy(&pause_cv_);
    pthread_mutex_destroy(&pause_mtx_);
    pthread_cond_destroy(&activity_cv_);
    pthread_mutex_destroy(&activity_mtx_);
#ifndef MARIACHII_PUBLIC_BUILD
    detail::NoteCondInstanceDestroyed();
#endif
}


bool Microkernel::Init(cpu::A64Jit* jit, uint8_t* fastmem_base, platform::VideoOut* video_out,
                       gpu::Stage1FrontEnd* stage1, gpu::ParallelRecorder* recorder,
                       memory::GuestMemory* guest_mem) {
    if (initialized_) {
        return true;
    }
    jit_ = jit;
    std::memset(rescue_due_, 0, sizeof(rescue_due_));
    fastmem_base_ = fastmem_base;
    recorder_ = recorder;
    guest_mem_ = guest_mem;
    hw_alias_count_ = 0;
    // Allocate 4 rotating 2 MiB (16 KiB-page) dirty tables = 8 MiB total for zero-RFO JIT marking
    bool all_dp_ok = true;
    for (int i = 0; i < 4; ++i) {
        dirty_tables_[i] = static_cast<uint8_t*>(std::calloc(cpu::kDirtyPageEntries, 1));
        if (dirty_tables_[i] == nullptr) all_dp_ok = false;
    }
    dirty_pages_ = dirty_tables_[0];
    active_dirty_idx_.store(0u, std::memory_order_relaxed);
    active_dirty_table_.store(all_dp_ok ? dirty_tables_[0] : nullptr, std::memory_order_release);
    if (jit_ != nullptr && all_dp_ok) {
        jit_->SetDirtyPageTable(dirty_tables_[0]);
        jit_->SetDirtyPageTablePtr(&active_dirty_table_);
    }
    if (jit_ != nullptr) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            jit_->RegisterCorePreemptPtr(c, &core_sched_[c].preempt_req);
        }
        jit_->SetFastSvcCallback(&Microkernel::FastSvcCallback, this);
    }
    heap_mapped_units_ = 0;
    lazy_phys_mapped_units_ = 0;
    thread_tls_first_unit_ = kDefaultThreadTlsFirstUnit;
    phys_first_unit_ = kDefaultPhysFirstUnit;
    phys_next_unit_ = phys_first_unit_;
    lazy_phys_ranges_.clear();
    lazy_phys_free_.clear();
    tls_pool_mapped_ = false;
    tracked_unit_count_ = 0;
    mem_regions_.clear();
    mem_attr_spans_.clear();
    mem_perm_spans_.clear();
    mem_svc80_spans_.clear();
    has_mem_meta_spans_.store(0u, std::memory_order_relaxed);
    mem_regions_.reserve(1024);
    mem_regions_disjoint_ = true;
    for (auto& e : tmem_entries_) e = {};
    for (auto& ev : event_signaled_) ev.store(false, std::memory_order_relaxed);
    std::memset(sync_cancelled_, 0, sizeof(sync_cancelled_));
    event_signaled_[0].store(true, std::memory_order_relaxed); // 0x50000 = appletOE focus event
    pause_requested_.store(false, std::memory_order_relaxed);
    frozen_.store(false, std::memory_order_relaxed);
    guest_rate_.store(1, std::memory_order_relaxed);
    pause_announced_ = false;
    stop_requested_.store(false, std::memory_order_release);
    for (auto& t : guest_threads_) t = {};
    for (auto& rec : exited_threads_) {
        rec = {};
    }
    exited_thread_write_idx_ = 0;
    exited_thread_count_ = 0;
    last_stall_dump_sig_ = 0;
    last_stall_dump_ns_ = 0;
    last_stall_dump_suppressed_ = 0;
    buckets_ = new (std::nothrow) ArbBucket[kArbBuckets];
    tracked_unit_vas_ = new (std::nothrow) uint64_t[kTrackedTableSize]{};
    tracked_unit_ids_ = new (std::nothrow) uint32_t[kTrackedTableSize]{};
    phys_free_units_ = new (std::nothrow) uint32_t[kPhysUnitCount];
    phys_free_count_ = 0;
    if (buckets_ == nullptr || tracked_unit_vas_ == nullptr || tracked_unit_ids_ == nullptr ||
        phys_free_units_ == nullptr) {
        delete[] buckets_;
        delete[] tracked_unit_vas_;
        delete[] tracked_unit_ids_;
        delete[] phys_free_units_;
        buckets_ = nullptr;
        tracked_unit_vas_ = nullptr;
        tracked_unit_ids_ = nullptr;
        phys_free_units_ = nullptr;
        return false;
    }
    pthread_cond_init(&main_sched_cv_, nullptr);
    pthread_cond_init(&main_mutex_cv_, nullptr);
    pthread_cond_init(&main_addr_cv_, nullptr);
    for (auto& gt : guest_threads_) {
        pthread_cond_init(&gt.sched_cv, nullptr);
        pthread_cond_init(&gt.mutex_cv, nullptr);
        pthread_cond_init(&gt.addr_cv, nullptr);
        pthread_cond_init(&gt.condition_cv, nullptr);
    }
    for (size_t i = 0; i < kArbBuckets; ++i) {
        InitPiMutex(&buckets_[i].mtx);
        pthread_cond_init(&buckets_[i].cv, nullptr);
    }
    ipc_.Init(fastmem_base_, video_out, stage1, recorder, guest_mem_);
    ipc_.SetJit(jit_);
    ipc_.SetMicrokernel(this);
    if (jit_ != nullptr) {
        ipc_.SetJitStatsCallback(
            [](void* ctx, uint64_t* out_compiles, uint32_t* out_reclaims) {
                const auto* j = static_cast<const cpu::A64Jit*>(ctx);
                if (out_compiles != nullptr) *out_compiles = j->GetStats().compiles;
                if (out_reclaims != nullptr) *out_reclaims = j->JitEpoch();
#ifndef MARIACHII_PUBLIC_BUILD
                auto& pt = shader::GlobalPsoTelemetry();
                pt.jit_warmed_blocks.store(j->WarmedBlocks(), std::memory_order_relaxed);
                pt.jit_warmed_blocks_executed.store(j->WarmedBlocksExecuted(), std::memory_order_relaxed);
#endif
            },
            jit_);
    }
    if (active_dirty_table_.load(std::memory_order_relaxed) != nullptr) {
        ipc_.SetDirtyPageRing(dirty_tables_, &active_dirty_table_, &active_dirty_idx_);
        // Stage1 runs on gpu_thread_ behind guest Present rotation: bind it to frame-aligned dirty_tables_[idx]
        // (advanced by IpcHle::GpuThreadLoop after ExecutePresentOnGpuThread) so Frame F DMA/inline writes mark ring[F].
        if (stage1 != nullptr) stage1->SetDirtyPageTable(dirty_tables_[0], fastmem_base_, dirty_tables_[1], dirty_tables_[3]);
        if (recorder != nullptr) recorder->SetDirtyPageRing(dirty_tables_);
    }
    bound_recorder_ = recorder;
    // Keep A64Jit read-watch detached during live play so guest LDR/LDP paths stay zero-overhead
    // (deadline-aware passive overlap + SsboOscillationGuard handle sync without JIT bloom checks).
    if (jit_ != nullptr) {
        jit_->SetReadWatch(nullptr, nullptr, nullptr);
    }
    if (recorder != nullptr) {
        recorder->SetReadWatcher(nullptr);
    }
    ipc_.SetGuestClock([](void* ctx) -> uint64_t {
        const auto* k = static_cast<Microkernel*>(ctx);
        if (k->jit_ == nullptr) return platform::NowNs();
        return TicksToNs(k->jit_->CurrentGuestTick(), k->jit_->GuestCounterHz());
    }, this);
    ipc_.SetGuestTickClock([](void* ctx) -> uint64_t {
        const auto* k = static_cast<Microkernel*>(ctx);
        if (k->jit_ == nullptr) {
            return NsToTicks(platform::NowNs(), cpu::A64Jit::kSwitch2CounterHz);
        }
        return k->jit_->CurrentGuestTick();
    }, this);
    ipc_.SetEventSignaler(SignalIpcEvent, this);
    ipc_.SetEventClearer([](void* ctx, uint32_t h) {
        auto* self = static_cast<Microkernel*>(ctx);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            self->event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
        }
    });
    ipc_.SetTmemLookup([](void* ctx, uint32_t h, uint64_t* out_va, uint64_t* out_size) -> bool {
        return static_cast<Microkernel*>(ctx)->LookupTransferMemory(h, out_va, out_size);
    }, this);
    ipc_.SetRoMapper(
        [](void* ctx, uint64_t nro_addr, uint64_t nro_size, uint64_t bss_addr, uint64_t bss_size,
           uint64_t* out_load_addr) -> uint64_t {
            return static_cast<Microkernel*>(ctx)->MapManualLoadModule(nro_addr, nro_size, bss_addr,
                                                                       bss_size, out_load_addr);
        },
        [](void* ctx, uint64_t load_addr) -> uint64_t {
            return static_cast<Microkernel*>(ctx)->UnmapManualLoadModule(load_addr);
        },
        this);
    ipc_.SetCpuMemMetaLookup(
        [](void* ctx, uint64_t cpu_va, uint8_t* out_perm, uint32_t* out_attr, uint32_t* out_svc80) {
            static_cast<const Microkernel*>(ctx)->QueryCpuMemoryMeta(cpu_va, out_perm, out_attr, out_svc80);
        },
        this);
    guest_exited_process_.store(false, std::memory_order_relaxed);
    // Reserve the 1 MiB guest thread TLS pool in StackRegion before any svcMapMemory
    // so ASLR thread stacks never overlap live TLS pages.
    RegisterMemoryRegion(kThreadTlsBaseVa, kMaxGuestThreads * 0x1000ull, 12, 3);
    initialized_ = true;
    return true;
}

bool Microkernel::ConfigureBackingLayout(size_t next_free_unit) {
    if (tls_pool_mapped_ || !lazy_phys_ranges_.empty() || tracked_unit_count_ > 0 ||
        phys_next_unit_ != phys_first_unit_) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | called after backing allocation began");
        return false;
    }
    const size_t tls_u =
        (next_free_unit > kDefaultThreadTlsFirstUnit) ? next_free_unit : kDefaultThreadTlsFirstUnit;
    if (tls_u > kHeapFirstUnit || kThreadTlsUnits > kHeapFirstUnit - tls_u) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | next_free_unit=%zu overflows heap=%zu",
                      next_free_unit, kHeapFirstUnit);
        return false;
    }
    const size_t cand_phys = tls_u + kThreadTlsUnits;
    const size_t phys_u = (cand_phys > kDefaultPhysFirstUnit) ? cand_phys : kDefaultPhysFirstUnit;
    if (phys_u >= kHeapFirstUnit) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | phys_first_unit=%zu reaches heap=%zu",
                      phys_u, kHeapFirstUnit);
        return false;
    }
    thread_tls_first_unit_ = tls_u;
    phys_first_unit_ = phys_u;
    phys_next_unit_ = phys_u;
    if (tls_u != kDefaultThreadTlsFirstUnit || phys_u != kDefaultPhysFirstUnit) {
        platform::Log("kernel: backing layout raised | tls_unit=%zu phys_unit=%zu heap_unit=%zu (phys_avail=%zu MiB)",
                      thread_tls_first_unit_, phys_first_unit_, kHeapFirstUnit,
                      ((kHeapFirstUnit - phys_first_unit_) * memory::kUnitSize) >> 20);
    }
    return true;
}

bool Microkernel::ConfigureHeapOverride(uint64_t bytes) {
    if (guest_mem_ == nullptr || bytes == 0 || bytes > kHeapRegionSize) return false;
    const uint64_t aligned =
        (bytes + memory::kUnitSize - 1ull) & ~(static_cast<uint64_t>(memory::kUnitSize) - 1ull);
    guest_mem_->SetLazyFastmemRange(kHeapBaseVa, aligned, kHeapFirstUnit);
    heap_mapped_units_ = static_cast<size_t>(aligned / memory::kUnitSize);
    return true;
}

bool Microkernel::AccessibleLocked(uint64_t va, size_t n, uint32_t permission) const {
    if (!va || !n || n > memory::kFastmemSize || va > memory::kFastmemSize - n) return false;
    uint64_t cursor = va;
    const uint64_t end = va + n;
    const uint64_t heap_end = kHeapBaseVa + static_cast<uint64_t>(heap_mapped_units_) * memory::kUnitSize;
    const bool heap_perm_ok = ((3u & permission) == permission);
    if (heap_perm_ok && cursor >= kHeapBaseVa && cursor < heap_end) {
        cursor = std::min(end, heap_end);
    }
    for (const auto& r : mem_regions_) {
        if (cursor == end || r.base > cursor) break;
        if ((r.perm & permission) == permission && r.base + r.size > cursor)
            cursor = std::min(end, r.base + r.size);
        if (heap_perm_ok && cursor >= kHeapBaseVa && cursor < heap_end)
            cursor = std::min(end, heap_end);
    }
    if (cursor != end) return false;
    for (uint64_t page = va; page < end; page = (page | 0xfff) + 1) {
        uint64_t b = 0, s = 0;
        uint32_t enc = 0;
        QuerySpanLocked(mem_perm_spans_, page, &b, &s, &enc);
        if (enc && ((enc - 1) & permission) != permission) return false;
    }
    return true;
}

bool Microkernel::ReadGuestBuffer(uint64_t va, void* dst, size_t n) {
    pthread_mutex_lock(&mem_mtx_);
    bool readable = AccessibleLocked(va, n, 1);
    if (readable && guest_mem_) readable = guest_mem_->EnsureFastmemRangeResident(va, n);
    if (readable) std::memcpy(dst, fastmem_base_ + va, n);
    pthread_mutex_unlock(&mem_mtx_);
    return readable;
}

// The guest closes its handle as soon as the service takes a copy.
uint32_t Microkernel::CopyTransferMemory(uint32_t handle, size_t required) {
    uint32_t copy = 0;
    pthread_mutex_lock(&mem_mtx_);
    for (const auto& source : tmem_entries_) {
        if (!handle || source.handle != handle || source.size < required || (source.va & 0xfff)) continue;
        if (!AccessibleLocked(source.va, required, 3)) break;
        if (guest_mem_ && !guest_mem_->EnsureFastmemRangeResident(source.va, required)) break;
        for (auto& entry : tmem_entries_) {
            if (entry.handle) continue;
            entry = source;
            entry.handle = copy = next_tmem_handle_++ | 0x80000000u;
            break;
        }
        break;
    }
    pthread_mutex_unlock(&mem_mtx_);
    return copy;
}

void Microkernel::ReleaseTransferMemory(uint32_t handle) {
    if (!(handle & 0x80000000u)) return;
    pthread_mutex_lock(&mem_mtx_);
    for (auto& entry : tmem_entries_) if (entry.handle == handle) entry = {};
    pthread_mutex_unlock(&mem_mtx_);
}

bool Microkernel::LookupTransferMemory(uint32_t handle, uint64_t* out_va, uint64_t* out_size) {
    pthread_mutex_lock(&mem_mtx_);
    for (size_t i = 0; i < kMaxTransferMems; ++i) {
        if (tmem_entries_[i].handle == handle) {
            if (out_va) *out_va = tmem_entries_[i].va;
            if (out_size) *out_size = tmem_entries_[i].size;
            pthread_mutex_unlock(&mem_mtx_);
            return true;
        }
    }
    pthread_mutex_unlock(&mem_mtx_);
    return false;
}

uint64_t Microkernel::MapManualLoadModule(uint64_t nro_addr, uint64_t nro_size, uint64_t bss_addr,
                                          uint64_t bss_size, uint64_t* out_load_addr) {
    constexpr uint64_t kRoInvalidAddress = (1025ull << 9) | 22ull;
    constexpr uint64_t kRoInvalidSize = (1026ull << 9) | 22ull;
    constexpr uint64_t kRoInvalidNro = (4ull << 9) | 22ull;
    constexpr uint64_t kRoOutOfAddressSpace = (2ull << 9) | 22ull;
    if (out_load_addr) *out_load_addr = 0;
    if (!fastmem_base_) return kRoOutOfAddressSpace;
    if (nro_addr == 0 || (nro_addr & 0xFFFull) != 0 || (bss_addr & 0xFFFull) != 0) {
        return kRoInvalidAddress;
    }
    if (nro_size < 0x80ull || (nro_size & 0xFFFull) != 0 || (bss_size & 0xFFFull) != 0) {
        return kRoInvalidSize;
    }
    const uint64_t total_size = nro_size + bss_size;
    if (total_size < nro_size || nro_addr + nro_size < nro_addr ||
        nro_addr + nro_size > memory::kFastmemSize) {
        return kRoInvalidSize;
    }
    if (bss_size != 0 && (bss_addr == 0 || bss_addr + bss_size < bss_addr ||
                          bss_addr + bss_size > memory::kFastmemSize)) {
        return kRoInvalidAddress;
    }

    // Parse and validate NRO0 header at nro_addr.
    uint32_t hdr[16]{};
    std::memcpy(hdr, fastmem_base_ + nro_addr, sizeof(hdr));
    const uint32_t magic = hdr[4];     // +0x10 "NRO0"
    const uint32_t hdr_size = hdr[6];  // +0x18
    const uint32_t text_ofs = hdr[8];  // +0x20
    const uint32_t text_sz = hdr[9];   // +0x24
    const uint32_t ro_ofs = hdr[10];   // +0x28
    const uint32_t ro_sz = hdr[11];    // +0x2C
    const uint32_t rw_ofs = hdr[12];   // +0x30
    const uint32_t rw_sz = hdr[13];    // +0x34
    const uint32_t hdr_bss = hdr[14];  // +0x38
    if (magic != 0x304F524Eu || hdr_size != nro_size || hdr_bss != bss_size ||
        (text_sz & 0xFFFu) != 0 || (ro_sz & 0xFFFu) != 0 || (rw_sz & 0xFFFu) != 0 ||
        text_ofs != 0 || text_ofs + text_sz != ro_ofs ||
        ro_ofs + ro_sz != rw_ofs || rw_ofs + rw_sz != nro_size) {
        platform::Log("ldr:ro: MapManualLoadModule reject invalid NRO0 magic=0x%x sz=0x%x/0x%llx bss=0x%x/0x%llx",
                      magic, hdr_size, static_cast<unsigned long long>(nro_size),
                      hdr_bss, static_cast<unsigned long long>(bss_size));
        return kRoInvalidNro;
    }

    const uint64_t unit_sz = memory::kUnitSize;
    const uint64_t alloc_stride = (total_size + unit_sz - 1ull) & ~(unit_sz - 1ull);
    uint64_t load_addr = 0;

    pthread_mutex_lock(&mem_mtx_);
    auto try_find_in = [&](uint64_t range_begin, uint64_t range_end, uint64_t start_va) -> uint64_t {
        uint64_t va = (start_va >= range_begin && start_va < range_end) ? start_va : range_begin;
        va = (va + unit_sz - 1ull) & ~(unit_sz - 1ull);
        while (va + alloc_stride <= range_end && va + alloc_stride > va) {
            if (!HasOverlappingRegionLocked(va, alloc_stride)) return va;
            va += unit_sz;
        }
        return 0;
    };
    load_addr = try_find_in(0x20000000ull, 0x3F000000ull, ro_next_va_);
    if (load_addr == 0) {
        load_addr = try_find_in(0x60000000ull, 0xF0000000ull, ro_next_va_);
    }
    if (load_addr == 0) {
        load_addr = try_find_in(0x20000000ull, 0x3F000000ull, 0x20000000ull);
    }
    if (load_addr == 0) {
        pthread_mutex_unlock(&mem_mtx_);
        platform::Log("ldr:ro: MapManualLoadModule out of address space for 0x%llx bytes",
                      static_cast<unsigned long long>(total_size));
        return kRoOutOfAddressSpace;
    }

    // Reserve section regions atomically under mem_mtx_ matching Horizon CodeStatic/CodeMutable perms.
    bool reg_ok = true;
    if (text_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr, text_sz, 3u, 5u);
    if (ro_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr + text_sz, ro_sz, 3u, 1u);
    const uint64_t mut_sz = static_cast<uint64_t>(rw_sz) + bss_size;
    if (mut_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr + text_sz + ro_sz, mut_sz, 4u, 3u);
    if (!reg_ok) {
        if (text_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr, text_sz, 3u);
        if (ro_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz, ro_sz, 3u);
        if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz + ro_sz, mut_sz, 4u);
        pthread_mutex_unlock(&mem_mtx_);
        return kRoOutOfAddressSpace;
    }
    ro_next_va_ = load_addr + alloc_stride;
    pthread_mutex_unlock(&mem_mtx_);

    if (guest_mem_ != nullptr && !EnsureFastmemRangeMapped(load_addr, static_cast<size_t>(total_size))) {
        pthread_mutex_lock(&mem_mtx_);
        if (text_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr, text_sz, 3u);
        if (ro_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz, ro_sz, 3u);
        if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz + ro_sz, mut_sz, 4u);
        pthread_mutex_unlock(&mem_mtx_);
        return kRoOutOfAddressSpace;
    }

    std::memcpy(fastmem_base_ + load_addr, fastmem_base_ + nro_addr, static_cast<size_t>(nro_size));
    if (bss_size > 0) {
        std::memcpy(fastmem_base_ + load_addr + nro_size, fastmem_base_ + bss_addr, static_cast<size_t>(bss_size));
    }
    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), load_addr, static_cast<size_t>(total_size));

    pthread_mutex_lock(&mem_mtx_);
    ro_modules_.push_back({load_addr, nro_addr, nro_size, bss_addr, bss_size, text_sz, ro_sz, rw_sz});
    const size_t nro_idx = ro_modules_.size();
    pthread_mutex_unlock(&mem_mtx_);
#ifndef MARIACHII_PUBLIC_BUILD
    {
        char nro_name[32]{};
        std::snprintf(nro_name, sizeof(nro_name), "nro_%zu", nro_idx);
        platform::mcrash::RegisterModule(nro_name, load_addr, total_size, 0u, text_sz, ro_sz, rw_sz);
    }
#else
    (void)nro_idx;
#endif

    if (out_load_addr) *out_load_addr = load_addr;
    platform::Log("ldr:ro: MapManualLoadModule nro=0x%llx(0x%llx) bss=0x%llx(0x%llx) -> load=0x%llx (text=0x%x ro=0x%x rw=0x%x)",
                  static_cast<unsigned long long>(nro_addr), static_cast<unsigned long long>(nro_size),
                  static_cast<unsigned long long>(bss_addr), static_cast<unsigned long long>(bss_size),
                  static_cast<unsigned long long>(load_addr), text_sz, ro_sz, rw_sz);
    return kResultSuccess;
}

uint64_t Microkernel::UnmapManualLoadModule(uint64_t load_addr) {
    constexpr uint64_t kRoInvalidAddress = (1025ull << 9) | 22ull;
    constexpr uint64_t kRoNotLoaded = (8ull << 9) | 22ull;
    if (load_addr == 0 || (load_addr & 0xFFFull) != 0) return kRoInvalidAddress;

    RoModuleMapping mod{};
    bool found = false;
    pthread_mutex_lock(&mem_mtx_);
    for (size_t i = 0; i < ro_modules_.size(); ++i) {
        if (ro_modules_[i].load_addr == load_addr) {
            mod = ro_modules_[i];
            ro_modules_.erase(ro_modules_.begin() + static_cast<ptrdiff_t>(i));
            found = true;
            break;
        }
    }
    if (!found) {
        pthread_mutex_unlock(&mem_mtx_);
        return kRoNotLoaded;
    }
    const uint64_t total_size = mod.nro_size + mod.bss_size;
    if (mod.text_size > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr, mod.text_size, 3u);
    if (mod.ro_size > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr + mod.text_size, mod.ro_size, 3u);
    const uint64_t mut_sz = mod.rw_size + mod.bss_size;
    if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr + mod.text_size + mod.ro_size, mut_sz, 4u);
    if (guest_mem_ != nullptr) {
        ReleaseFastmemRangeLocked(mod.load_addr, static_cast<size_t>(total_size));
    }
    pthread_mutex_unlock(&mem_mtx_);

    platform::Log("ldr:ro: UnmapManualLoadModule load=0x%llx sz=0x%llx",
                  static_cast<unsigned long long>(mod.load_addr),
                  static_cast<unsigned long long>(total_size));
    return kResultSuccess;
}

void Microkernel::RequestStop() {
    pthread_mutex_lock(&event_mtx_);
    stop_requested_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&event_cv_);
    pthread_mutex_unlock(&event_mtx_);
    pthread_mutex_lock(&pause_mtx_);
    pause_requested_.store(false, std::memory_order_release);
    pthread_cond_broadcast(&pause_cv_);
    pthread_mutex_unlock(&pause_mtx_);
    pthread_mutex_lock(&activity_mtx_);
    pthread_cond_broadcast(&activity_cv_);
    pthread_mutex_unlock(&activity_mtx_);
    pthread_mutex_lock(&rescue_mtx_);
    pthread_cond_signal(&rescue_cv_);
    pthread_mutex_unlock(&rescue_mtx_);
    for (uint32_t c = 0u; c < 8u; ++c) {
        auto& cs = core_sched_[c];
        pthread_mutex_lock(&cs.mtx);
        SetCorePreemptLocked(c, true);
        WakeCoreWaitersLocked(cs, /*wake_all=*/true);
        pthread_mutex_unlock(&cs.mtx);
    }
    if (buckets_ != nullptr) {
        for (size_t i = 0; i < kArbBuckets; ++i) {
            pthread_mutex_lock(&buckets_[i].mtx);
            for (auto* w = buckets_[i].head; w; w = w->next) {
                if (w->wake_cv) pthread_cond_signal(w->wake_cv);
            }
            pthread_cond_broadcast(&buckets_[i].cv);
            pthread_mutex_unlock(&buckets_[i].mtx);
        }
    }
    for (auto& cb : cv_buckets_) {
        pthread_mutex_lock(&cb.mtx);
        cb.NotifyAllLocked();
        pthread_mutex_unlock(&cb.mtx);
    }
    for (auto& mb : mtx_buckets_) {
        pthread_mutex_lock(&mb.mtx);
        for (auto* w = mb.head; w; w = w->next) {
            if (w->wake_cv) pthread_cond_signal(w->wake_cv);
        }
        pthread_cond_broadcast(&mb.cv);
        pthread_mutex_unlock(&mb.mtx);
    }
    // All per-thread CVs have now been signaled under their owning mutexes.
    ipc_.SignalStop();
}

void Microkernel::Shutdown() {
    RequestStop();
    for (auto& t : guest_threads_) {
        if (t.used && t.started && !t.joined) {
            JoinThread(t.handle);
            t.joined = true;
        }
    }
    if (jit_ != nullptr) {
        jit_->SetFastSvcCallback(nullptr, nullptr);
    }
    ipc_.Shutdown();
    for (auto& gt : guest_threads_) {
        MARIACHII_COND_CLEAR(&gt.sched_cv);
        MARIACHII_COND_CLEAR(&gt.mutex_cv);
        MARIACHII_COND_CLEAR(&gt.addr_cv);
        MARIACHII_COND_CLEAR(&gt.condition_cv);
        pthread_cond_destroy(&gt.sched_cv);
        pthread_cond_destroy(&gt.mutex_cv);
        pthread_cond_destroy(&gt.addr_cv);
        pthread_cond_destroy(&gt.condition_cv);
    }
    MARIACHII_COND_CLEAR(&main_sched_cv_);
    MARIACHII_COND_CLEAR(&main_mutex_cv_);
    MARIACHII_COND_CLEAR(&main_addr_cv_);
    pthread_cond_destroy(&main_sched_cv_);
    pthread_cond_destroy(&main_mutex_cv_);
    pthread_cond_destroy(&main_addr_cv_);
    if (buckets_ != nullptr) {
        for (size_t i = 0; i < kArbBuckets; ++i) {
            MARIACHII_COND_CLEAR(&buckets_[i].cv);
            pthread_cond_destroy(&buckets_[i].cv);
            pthread_mutex_destroy(&buckets_[i].mtx);
        }
    }
#ifndef MARIACHII_PUBLIC_BUILD
    MARIACHII_COND_CLEAR(&event_cv_);
    for (auto& cs : core_sched_) MARIACHII_COND_CLEAR(&cs.cv);
    for (auto& mb : mtx_buckets_) MARIACHII_COND_CLEAR(&mb.cv);
    for (auto& cb : cv_buckets_) MARIACHII_COND_CLEAR(&cb.cv);
#endif
    delete[] buckets_;
    buckets_ = nullptr;
    delete[] tracked_unit_vas_;
    tracked_unit_vas_ = nullptr;
    delete[] tracked_unit_ids_;
    tracked_unit_ids_ = nullptr;
    delete[] phys_free_units_;
    phys_free_units_ = nullptr;
    phys_free_count_ = 0;
    active_dirty_table_.store(nullptr, std::memory_order_release);
    for (int i = 0; i < 4; ++i) {
        if (dirty_tables_[i] != nullptr) {
            std::free(dirty_tables_[i]);
            dirty_tables_[i] = nullptr;
        }
    }
    dirty_pages_ = nullptr;
    if (bound_recorder_ != nullptr) {
        bound_recorder_->SetReadWatcher(nullptr);
        bound_recorder_ = nullptr;
    }
    if (jit_ != nullptr) {
        jit_->SetReadWatch(nullptr, nullptr, nullptr);
    }
    if (ssbo_read_watcher_) {
        ssbo_read_watcher_->Reset();
    }
    hw_alias_count_ = 0;
    ro_modules_.clear();
    ro_next_va_ = 0x20000000ull;
    mem_regions_.clear();
    mem_attr_spans_.clear();
    mem_perm_spans_.clear();
    mem_svc80_spans_.clear();
    has_mem_meta_spans_.store(0u, std::memory_order_relaxed);
    mem_regions_.shrink_to_fit();
    mem_regions_disjoint_ = true;
    initialized_ = false;
}


bool Microkernel::SpawnThread(GuestThreadHandle& handle, uint32_t core_id, uint64_t entry_pc,
                              uint64_t sp, uint64_t arg0, uint64_t arg1, uint64_t tls_va) {
    handle.core_id = core_id % 6u;
    handle.finished = false;
    handle.exit_reason = cpu::HaltReason::None;
    handle.host_stack_base = nullptr;
    handle.host_stack_map_bytes = 0;
    jit_->InitState(handle.state, handle.core_id, entry_pc, sp);
    handle.state.x[0] = arg0;
    handle.state.x[1] = arg1;
    handle.state.tpidrro_el0 = tls_va;
    return StartHostThread(handle);
}

bool Microkernel::StartHostThread(GuestThreadHandle& handle) {
    auto* ctx = new (std::nothrow) ThreadStartCtx{this, &handle};
    if (ctx == nullptr) {
        return false;
    }
#ifndef MARIACHII_HOST_BUILD
    // Horizon guest threads execute on their own guest stack (state.sp) and only use the host
    // pthread stack for JIT/SVC/IPC calls (never RADV shader compilation). Allocate a guarded
    // 512 KiB host stack instead of PS5 Platform's default 2 MiB DM stack pool (saves 1.5 MiB
    // of Direct Memory per guest thread — ~140+ MiB on heavily threaded Switch 2 titles).
    constexpr size_t kGuestHostStackGuard = 65536u;
    constexpr size_t kGuestHostStackBytes = 512u * 1024u;
    constexpr size_t kGuestHostStackMapBytes = kGuestHostStackGuard + kGuestHostStackBytes;
    pthread_attr_t attr;
    bool use_custom_stack = false;
    void* stack_base = nullptr;
    if (ps5_vrange_reserve(kGuestHostStackMapBytes, nullptr, 65536u, &stack_base) == 0 && stack_base != nullptr) {
        void* stack_mem = static_cast<uint8_t*>(stack_base) + kGuestHostStackGuard;
        if (ps5_vrange_commit(stack_mem, kGuestHostStackBytes, PS5_SHM_READ | PS5_SHM_WRITE) == 0 &&
            pthread_attr_init(&attr) == 0) {
            if (pthread_attr_setstack(&attr, stack_mem, kGuestHostStackBytes) == 0) {
                handle.host_stack_base = stack_base;
                handle.host_stack_map_bytes = kGuestHostStackMapBytes;
                use_custom_stack = true;
            } else {
                pthread_attr_destroy(&attr);
                ps5_vrange_release(stack_base, kGuestHostStackMapBytes);
            }
        } else {
            ps5_vrange_release(stack_base, kGuestHostStackMapBytes);
        }
    }
    const int rc = pthread_create(&handle.host_thread, use_custom_stack ? &attr : nullptr, GuestThreadEntry, ctx);
    if (use_custom_stack) {
        pthread_attr_destroy(&attr);
    }
    if (rc != 0) {
        if (handle.host_stack_base != nullptr) {
            ps5_vrange_release(handle.host_stack_base, handle.host_stack_map_bytes);
            handle.host_stack_base = nullptr;
            handle.host_stack_map_bytes = 0;
        }
        delete ctx;
        return false;
    }
#else
    if (pthread_create(&handle.host_thread, nullptr, GuestThreadEntry, ctx) != 0) {
        delete ctx;
        return false;
    }
#endif
    // Pin child to the guest CPU's allowed host set (via HOT_PARAM(aff_guest_mask),
    // zero CPU-5 overlap) immediately so caller never starves child startup.
    const uint32_t c = handle.core_id % 6u;
    scePthreadSetaffinity(handle.host_thread,
                          sched::GuestDispatchMask(1ull << c, c, HOT_PARAM(aff_guest_mask),
                                                   HOT_PARAM(aff_guest_assist_cpu)));
    return true;
}

void Microkernel::JoinThread(GuestThreadHandle& handle) {
    pthread_join(handle.host_thread, nullptr);
#ifndef MARIACHII_HOST_BUILD
    if (handle.host_stack_base != nullptr) {
        ps5_vrange_release(handle.host_stack_base, handle.host_stack_map_bytes);
        handle.host_stack_base = nullptr;
        handle.host_stack_map_bytes = 0;
    }
#endif
}


uint32_t Microkernel::ReapplyLiveGuestAffinities() {
    struct LiveEntry {
        pthread_t thread{};
        uint64_t core_mask = 1ull;
        uint32_t core_id = 0u;
    };
    LiveEntry live[kMaxGuestThreads + 1u]{};
    uint32_t count = 0u;
    pthread_mutex_lock(&thread_mtx_);
    if (main_host_thread_valid_) {
        const uint32_t ideal = static_cast<uint32_t>(main_thread_ideal_core_ >= 0 ? main_thread_ideal_core_ : 0) % 6u;
        const uint64_t cmask = (main_thread_core_mask_ & 0x3Fu) ? (main_thread_core_mask_ & 0x3Fu) : (1ull << ideal);
        live[count++] = {main_host_thread_, cmask, ideal};
    }
    for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
        const ManagedThread& t = guest_threads_[i];
        if (!t.used || !t.started || t.joined) continue;
        if (__atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) continue;
        const uint32_t core = t.core_id % 6u;
        const uint64_t cmask = (t.core_mask & 0x3Fu) ? (t.core_mask & 0x3Fu) : (1ull << core);
        live[count++] = {t.handle.host_thread, cmask, core};
    }
    pthread_mutex_unlock(&thread_mtx_);
    uint32_t updated = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t host_mask = HostAffinityMaskForCoreMask(live[i].core_mask, live[i].core_id);
        if (scePthreadSetaffinity(live[i].thread, host_mask) == 0) {
            ++updated;
        }
    }
    return updated;
}

void* Microkernel::GuestThreadEntry(void* raw) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* ctx = static_cast<ThreadStartCtx*>(raw);
    Microkernel* self = ctx->kernel;
    GuestThreadHandle* h = ctx->handle;
    delete ctx;

    // 1:1 physical Zen 2 core pair mapping across the thread's allowed core_mask (CPUs 0..11,
    // leaving CPU 12 exclusive to gpu_thread); CoreSched preserves strict 1-thread-at-a-time
    // per guest core while allowing multi-core threads to migrate to any idle allowed core.
    uint32_t ideal_c = h->core_id % 6u;
    uint64_t cmask = 1ull << ideal_c;
    self->CurrentThreadIdealAndMask(h->state, &ideal_c, &cmask);
    const uint64_t host_mask = HostAffinityMaskForCoreMask(cmask, ideal_c);
    scePthreadSetaffinity(pthread_self(), host_mask);
    scePthreadSetprio(pthread_self(), HorizonToPs5Prio(self->CurrentThreadPriority(h->state)));

    h->exit_reason = self->RunGuestThread(h->state);
    uint32_t exit_slot = 0xFFFFu;
    uint32_t exit_tag = 0u;
    uint32_t brk_reason = 0u;
    uint32_t brk_res = 0u;
    bool hit_break = false;
    bool hit_exit_svc = false;
    pthread_mutex_lock(&self->thread_mtx_);
    for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
        if (&self->guest_threads_[i].handle == h) {
            exit_slot = i;
            exit_tag = 0x30000u | (static_cast<uint32_t>(self->guest_threads_[i].gen) << 8) | i;
            brk_reason = self->guest_threads_[i].last_break_reason;
            brk_res = self->guest_threads_[i].last_break_res;
            hit_break = self->guest_threads_[i].hit_break;
            hit_exit_svc = self->guest_threads_[i].hit_exit_svc;
            break;
        }
    }
    pthread_mutex_unlock(&self->thread_mtx_);
    self->RecordExitedThread(exit_slot, exit_tag, *h, brk_reason, brk_res, hit_break, hit_exit_svc);
    const bool abnormal_exit =
        (h->exit_reason != cpu::HaltReason::Return || h->state.pc == 0 || hit_break ||
         (!hit_exit_svc && !self->stop_requested_.load(std::memory_order_acquire)));
    if (abnormal_exit) {
        platform::Log("kernel: worker thread core=%u tag=0x%x exited reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx x0=0x%llx x1=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u",
                      h->core_id, exit_tag, static_cast<unsigned>(h->exit_reason), h->state.svc_num,
                      static_cast<unsigned long long>(h->state.pc),
                      static_cast<unsigned long long>(h->state.x[30]),
                      static_cast<unsigned long long>(h->state.sp),
                      static_cast<unsigned long long>(h->state.x[29]),
                      static_cast<unsigned long long>(h->state.x[0]),
                      static_cast<unsigned long long>(h->state.x[1]),
                      hit_break ? 1u : 0u, brk_reason, brk_res, hit_exit_svc ? 1u : 0u);
        if (h->exit_reason == cpu::HaltReason::InvalidInsn || h->state.pc == 0) {
            uint64_t fp = h->state.x[29];
            uint64_t prev_fp = 0ull;
            for (uint32_t fi = 0u; fi < 16u; ++fi) {
                if (fp < kStackRegionVa || fp + 16ull > kStackRegionVa + kStackRegionSize ||
                    (fp & 7ull) != 0ull || fp <= prev_fp) {
                    break;
                }
                uint64_t next_fp = 0ull;
                uint64_t ret_lr = 0ull;
                std::memcpy(&next_fp, self->fastmem_base_ + fp, 8);
                std::memcpy(&ret_lr, self->fastmem_base_ + fp + 8u, 8);
                platform::Log("kernel:   bt[%u] fp=0x%llx lr=0x%llx",
                              fi, static_cast<unsigned long long>(fp), static_cast<unsigned long long>(ret_lr));
                prev_fp = fp;
                fp = next_fp;
            }
        }
        if (h->state.pc == 0 && h->state.sp >= kStackRegionVa && h->state.sp < kStackRegionVa + kStackRegionSize) {
            for (uint64_t off = 0; off < 0x180; off += 8) {
                uint64_t v = 0;
                std::memcpy(&v, self->fastmem_base_ + h->state.sp + off, 8);
                if (v >= loader::MultiNsoLoader::kBaseVa && v < loader::MultiNsoLoader::kCodeRegionEndVa) {
                    platform::Log("kernel:   stk+0x%llx = 0x%llx",
                                  static_cast<unsigned long long>(off), static_cast<unsigned long long>(v));
                }
            }
        }
    }
    // Publish under event_mtx_ and wake WaitSynchronization callers waiting on this thread's handle.
    pthread_mutex_lock(&self->event_mtx_);
    __atomic_store_n(&h->finished, true, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&self->event_cv_);
    pthread_mutex_unlock(&self->event_mtx_);
    return nullptr;
}

bool Microkernel::AnyCoreIdleInMask(uint64_t mask) const {
    const uint64_t m = mask & 0x3Fu;
    for (uint32_t a = 0u; a < 6u; ++a) {
        if ((m & (1ull << a)) != 0u && core_sched_[a].is_idle.load(std::memory_order_acquire) != 0u) {
            return true;
        }
    }
    return false;
}

int32_t Microkernel::BestRunnablePrioLocked(const CoreSched& cs) const {
    int32_t best = cs.best_waiter_prio;
    for (uint32_t i = 0u; i < cs.stack_depth; ++i) {
        if (cs.stack[i].prio < best) best = cs.stack[i].prio;
    }
    return best;
}

int32_t Microkernel::FindLowestStarvedPrioLocked(const CoreSched& cs, int32_t min_strict_below) const {
    int32_t best = 64;
    if (cs.stack_depth > 0u) {
        const int32_t sp = cs.stack[cs.stack_depth - 1u].prio;
        if (sp > min_strict_below && sp < best) best = sp;
    }
    if (min_strict_below < 63) {
        const uint64_t above_mask = (min_strict_below < 0)
                                        ? cs.prio_waiter_mask
                                        : (cs.prio_waiter_mask & (~0ull << (min_strict_below + 1)));
        if (above_mask != 0ull) {
            const int32_t wp = static_cast<int32_t>(__builtin_ctzll(above_mask));
            if (wp < best) best = wp;
        }
    }
    return best;
}

void Microkernel::SanitizeStarveRescueLocked(CoreSched& cs) const {
    if (cs.starve_rescue_budget == 0u) return;
    bool has_target = (cs.stack_depth > 0u && cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio);
    if (!has_target && cs.starve_rescue_min_prio < 64) {
        const uint64_t mask = (cs.starve_rescue_min_prio <= 0)
                                  ? cs.prio_waiter_mask
                                  : (cs.prio_waiter_mask & (~0ull << cs.starve_rescue_min_prio));
        has_target = (mask != 0ull);
    }
    if (!has_target) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
    }
}

bool Microkernel::ShouldPreemptCoreLocked(uint32_t c) const {
    const CoreSched& cs = core_sched_[c & 7u];
    if (cs.active_cnt < CoreSched::kMaxActive) return false;
    if (cs.starve_rescue_budget > 0u && cs.max_active_prio >= 0 &&
        cs.max_active_prio < cs.starve_rescue_min_prio) {
        return true;
    }
    if (cs.starve_grace_until_ns != 0u && platform::NowNs() < cs.starve_grace_until_ns) {
        return false;
    }
    const int32_t best = BestRunnablePrioLocked(cs);
    if (best < cs.max_active_prio) return true;
    if (cs.max_active_prio >= 0 &&
        (cs.rr_expired_mask & (1ull << cs.max_active_prio)) != 0u &&
        cs.prio_waiters[cs.max_active_prio] > 0u) {
        return true;
    }
    // Horizon OS idle-core migration: if any runnable thread is waiting on this core
    // while the active thread is allowed to run on another currently-idle core, migrate the
    // active thread off so pinned waiters are never starved while other cores sit idle.
    const uint64_t alt_m = cs.active_alt_mask.load(std::memory_order_relaxed);
    if (best < 64 && alt_m != 0u &&
        AnyCoreIdleInMask(alt_m)) {
        return true;
    }
    return false;
}

bool Microkernel::IsStateActivityPaused(const cpu::CpuState& state) const noexcept {
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) == 0u, 1)) {
        return false;
    }
    const uint32_t slot = ThreadSlotForState(state);
    return thread_activity_[slot].paused.load(std::memory_order_acquire);
}

void Microkernel::WaitWhileActivityPaused(uint32_t slot) {
    if (slot > kMaxGuestThreads) return;
    if (!thread_activity_[slot].paused.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&activity_mtx_);
    while (thread_activity_[slot].paused.load(std::memory_order_acquire) &&
           !stop_requested_.load(std::memory_order_acquire)) {
        pthread_cond_wait(&activity_cv_, &activity_mtx_);
    }
    pthread_mutex_unlock(&activity_mtx_);
}

pthread_cond_t* Microkernel::ThreadSchedCv(const cpu::CpuState& state) {
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        return &guest_threads_[slot].sched_cv;
    }
    return &main_sched_cv_;
}

void Microkernel::WakeCoreWaitersLocked(CoreSched& cs, bool wake_all) {
    if (wake_all || stop_requested_.load(std::memory_order_acquire)) {
        for (uint32_t si = 0u; si < cs.stack_depth; ++si) {
            if (cs.stack[si].cv != nullptr) pthread_cond_signal(cs.stack[si].cv);
        }
        if (cs.waiter_count > 0u) {
            for (int32_t pr = 0; pr < 64; ++pr) {
                for (auto* w = cs.prio_head[pr]; w != nullptr; w = w->next) {
                    if (w->cv != nullptr) pthread_cond_signal(w->cv);
                }
            }
        }
        pthread_cond_broadcast(&cs.cv);
        return;
    }
    if (cs.handoff_waiters > 0u) {
        pthread_cond_broadcast(&cs.cv);
    }
    if (cs.active_cnt >= CoreSched::kMaxActive) return;
    if (cs.starve_rescue_budget > 0u) {
        if (cs.stack_depth > 0u && cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio) {
            if (cs.stack[cs.stack_depth - 1u].cv != nullptr) {
                pthread_cond_signal(cs.stack[cs.stack_depth - 1u].cv);
            }
            return;
        }
        for (int32_t pr = cs.starve_rescue_min_prio; pr < 64; ++pr) {
            if (cs.prio_head[pr] != nullptr) {
                if (cs.prio_head[pr]->cv != nullptr) pthread_cond_signal(cs.prio_head[pr]->cv);
                return;
            }
        }
        return;
    }
    const int32_t stack_p = (cs.stack_depth > 0u) ? cs.stack[cs.stack_depth - 1u].prio : 64;
    const int32_t wait_p = cs.best_waiter_prio;
    if (stack_p <= wait_p && stack_p < 64) {
        if (cs.stack[cs.stack_depth - 1u].cv != nullptr) {
            pthread_cond_signal(cs.stack[cs.stack_depth - 1u].cv);
        }
    } else if (wait_p < 64 && cs.prio_head[wait_p] != nullptr) {
        if (cs.prio_head[wait_p]->cv != nullptr) {
            pthread_cond_signal(cs.prio_head[wait_p]->cv);
        }
    }
}

void Microkernel::NotifyMultiWaitersCoreIdle(uint32_t idle_core) {
    if (idle_core >= 6u) return;
    const uint64_t bit = 1ull << idle_core;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if (c == idle_core) continue;
        // Read read-mostly multi_wait_mask (Cacheline 3) and active_alt_mask (Cacheline 2)
        // before touching Cacheline 1 (has_waiters) to minimize cross-CCX bus traffic.
        const bool multi_wait = (core_sched_[c].multi_wait_mask.load(std::memory_order_seq_cst) & bit) != 0u;
        const bool active_can_migrate =
            (core_sched_[c].active_alt_mask.load(std::memory_order_acquire) & bit) != 0u &&
            core_sched_[c].has_waiters.load(std::memory_order_acquire) != 0u;
        if (multi_wait || active_can_migrate) {
            pthread_mutex_lock(&core_sched_[c].mtx);
            if (multi_wait && core_sched_[c].waiter_count > 0u) {
                WakeCoreWaitersLocked(core_sched_[c], /*wake_all=*/true);
            }
            if (ShouldPreemptCoreLocked(c)) {
                SetCorePreemptLocked(c, true);
            }
            pthread_mutex_unlock(&core_sched_[c].mtx);
        }
    }
}

void Microkernel::WakeCoresInMask(uint64_t core_mask) {
    const uint64_t m = core_mask & 0x3Fu;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if ((m & (1ull << c)) == 0u) continue;
        CoreSched& cs = core_sched_[c];
        if (cs.has_waiters.load(std::memory_order_seq_cst) == 0u && cs.handoff_waiters == 0u) {
            continue;
        }
        pthread_mutex_lock(&cs.mtx);
        if (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u) {
            WakeCoreWaitersLocked(cs, /*wake_all=*/true);
        }
        pthread_mutex_unlock(&cs.mtx);
    }
}

void Microkernel::SetCorePreemptLocked(uint32_t c, bool val) {
    CoreSched& cs = core_sched_[c & 7u];
    cs.running_priority.store(cs.max_active_prio, std::memory_order_relaxed);
    if (cs.sleepers) ArmSleepHintLocked(c);
    const uint32_t cur = cs.preempt_req.load(std::memory_order_relaxed);
    if (val) {
        if ((cur & 1u) == 0u) cs.preempt_req.fetch_or(1u, std::memory_order_release);
    } else {
        if ((cur & 1u) != 0u) cs.preempt_req.fetch_and(~1u, std::memory_order_release);
    }
}

// A newly signalled thread can be behind an equal host-priority FIFO thread
// on the same logical CPU. Until it runs it cannot join the guest run queue.
// Nudge the current host at a JIT safepoint. LockCore still owns admission.
uint32_t Microkernel::WakeTarget(uint32_t core, int32_t priority) {
    if (core >= 6u) return 0;
    const int32_t active = core_sched_[core].running_priority.load(std::memory_order_relaxed);
    const uint32_t mode = HOT_PARAM(guest_wake_yield);
    // A guest admitted between the signal and the waiter's return from its
    // queue can occupy the same FIFO host CPU. Allow one host yield at entry.
    if (mode == 3u && active < 0 && static_cast<uint32_t>(priority) < 64u) {
        core_sched_[core].ready_priorities.fetch_or(1ull << priority, std::memory_order_release);
        return 0u;
    }
    if (active < priority) return 0;
    return mode && (active > priority || mode == 2u) ? 1u << core : 0u;
}

void Microkernel::NotifyReadyHosts(uint32_t mask) {
    while (mask) {
        const uint32_t core = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1u;
        if ((core_sched_[core].preempt_req.load(std::memory_order_relaxed) & kHostWake) == 0u) {
            core_sched_[core].preempt_req.fetch_or(kHostWake, std::memory_order_release);
        }
    }
}

uint32_t Microkernel::LockCore(uint32_t core_id, uint64_t core_mask, int32_t prio, cpu::CpuState& state,
                               int32_t* out_prio) {
    cpu_trace::Span task(cpu_trace::Work::Schedule, core_id);
    const uint32_t my_slot = ThreadSlotForState(state);
    thread_activity_[my_slot].cpu_state.store(&state, std::memory_order_release);
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) != 0u, 0)) {
        WaitWhileActivityPaused(my_slot);
    }
    uint32_t target = core_id % 6u;
    uint64_t mask = core_mask & 0x3Fu;
    if (mask == 0u) mask = 1ull << target;
    if ((mask & (1ull << target)) == 0u) {
        target = static_cast<uint32_t>(__builtin_ctzll(mask));
    }
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    auto is_blocked = [&](CoreSched& cs_ref, CoreSched::WaiterNode* self) -> bool {
        SanitizeStarveRescueLocked(cs_ref);
        if (cs_ref.active_cnt >= CoreSched::kMaxActive) return true;
        if (cs_ref.starve_rescue_budget > 0u) {
            if (p < cs_ref.starve_rescue_min_prio) return true;
            if (cs_ref.stack_depth > 0u &&
                cs_ref.stack[cs_ref.stack_depth - 1u].prio >= cs_ref.starve_rescue_min_prio) {
                return true;
            }
            for (int32_t i = cs_ref.starve_rescue_min_prio; i < p; ++i) {
                if (cs_ref.prio_waiters[i] != 0u) return true;
            }
            if (cs_ref.prio_head[p] != nullptr && cs_ref.prio_head[p] != self) return true;
            return false;
        }
        if (p > cs_ref.best_waiter_prio) return true;
        if (cs_ref.stack_depth > 0 && p >= cs_ref.stack[cs_ref.stack_depth - 1].prio) return true;
        if (cs_ref.prio_head[p] != nullptr && cs_ref.prio_head[p] != self) return true;
        return false;
    };
    auto claim_locked = [&](CoreSched& cs_ref, uint32_t c) {
        if (cs_ref.starve_rescue_budget > 0u && p >= cs_ref.starve_rescue_min_prio) {
            cs_ref.starve_rescue_budget = 0u;
            cs_ref.starve_rescue_min_prio = 64;
            StartRescueLocked(c, 350'000ull);
        } else {
            cs_ref.starve_grace_until_ns = 0u;
        }
        ++cs_ref.active_cnt;
        ++cs_ref.active_prios[p];
        ++cs_ref.claim_gen;
        ++cs_ref.prio_served_gen[p];
        cs_ref.prio_starve_since_ns[p] = 0u;
        cs_ref.starve_armed_mask &= ~(1ull << p);
        cs_ref.prio_starve_gen[p] = cs_ref.prio_served_gen[p];
        cs_ref.rr_expired_mask &= ~(1ull << p);
        if (p > cs_ref.max_active_prio) cs_ref.max_active_prio = p;
        const uint64_t new_alt = mask & ~(1ull << c);
        if (cs_ref.active_alt_mask.load(std::memory_order_relaxed) != new_alt) {
            cs_ref.active_alt_mask.store(new_alt, std::memory_order_release);
        }
        cs_ref.is_idle.store(0u, std::memory_order_seq_cst);
        cs_ref.active_slot = my_slot;
        thread_activity_[my_slot].on_core.store(true, std::memory_order_seq_cst);
        SetCorePreemptLocked(c, ShouldPreemptCoreLocked(c));
        cs_ref.has_waiters.store((cs_ref.waiter_count > 0u || cs_ref.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        state.core_id = c;
        state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs_ref.preempt_req);
        state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs_ref.has_waiters);
        if (out_prio != nullptr) *out_prio = p;
    };

    CoreSched* cs = &core_sched_[target];
    pthread_mutex_lock(&cs->mtx);
    const bool has_alt_cores = (mask & ~(1ull << target)) != 0u;
    if (!is_blocked(*cs, nullptr) && (!has_alt_cores || (cs->waiter_count == 0u && cs->stack_depth == 0u))) {
        claim_locked(*cs, target);
        pthread_mutex_unlock(&cs->mtx);
        return target;
    }
    // Horizon OS idle-core migration: if ideal core is busy and core_mask permits other cores,
    // immediately claim an idle allowed core (preferring same Zen 2 CCX to avoid cross-L3 bounces,
    // else remote CCX), or else wait on the core running the lowest-priority thread.
    if ((mask & ~(1ull << target)) != 0u) {
        int32_t best_active_prio = cs->max_active_prio;
        uint32_t best_core = target;
        const uint32_t target_ccx = sched::CoreCcx(target);
        pthread_mutex_unlock(&cs->mtx);
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            for (uint32_t k = 1u; k < 6u; ++k) {
                const uint32_t alt = (target + k) % 6u;
                if ((mask & (1ull << alt)) == 0u) continue;
                if ((sched::CoreCcx(alt) == target_ccx) != (pass == 0u)) continue;
                CoreSched& ca = core_sched_[alt];
                if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
                if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                    claim_locked(ca, alt);
                    pthread_mutex_unlock(&ca.mtx);
                    return alt;
                }
                if (ca.max_active_prio > best_active_prio && ca.max_active_prio > p && ca.best_waiter_prio > p) {
                    best_active_prio = ca.max_active_prio;
                    best_core = alt;
                }
                pthread_mutex_unlock(&ca.mtx);
            }
        }
        target = best_core;
        cs = &core_sched_[target];
        pthread_mutex_lock(&cs->mtx);
    }
    uint64_t alt_mask = mask & ~(1ull << target);
    uint32_t init_ideal = target;
    uint64_t init_thread_mask = mask;
    CurrentThreadIdealAndMask(state, &init_ideal, &init_thread_mask);
    init_thread_mask &= 0x3Fu;
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
    CoreSched::WaiterNode wnode{};
    wnode.cv = my_cv;
    auto register_waiter_locked = [&]() {
        ++cs->waiter_count;
        if (cs->prio_waiters[p]++ == 0u) {
            cs->prio_waiter_mask |= (1ull << p);
        }
        wnode.prev = cs->prio_tail[p];
        wnode.next = nullptr;
        if (cs->prio_tail[p] != nullptr) cs->prio_tail[p]->next = &wnode;
        else cs->prio_head[p] = &wnode;
        cs->prio_tail[p] = &wnode;
        if (p < cs->best_waiter_prio) cs->best_waiter_prio = p;
        cs->is_idle.store(0u, std::memory_order_seq_cst);
        cs->has_waiters.store(1u, std::memory_order_seq_cst);
        if (alt_mask != 0u) {
            uint64_t nm = cs->multi_wait_mask.load(std::memory_order_relaxed);
            for (uint32_t a = 0u; a < 6u; ++a) {
                if ((alt_mask & (1ull << a)) != 0u) {
                    ++cs->multi_wait_cnt[a];
                    nm |= (1ull << a);
                }
            }
            cs->multi_wait_mask.store(nm, std::memory_order_seq_cst);
        }
        if (ShouldPreemptCoreLocked(target)) {
            SetCorePreemptLocked(target, true);
        }
    };
    auto unregister_waiter_locked = [&]() {
        --cs->waiter_count;
        if (--cs->prio_waiters[p] == 0u) {
            cs->prio_waiter_mask &= ~(1ull << p);
            cs->rr_expired_mask &= ~(1ull << p);
        }
        if (wnode.prev != nullptr) wnode.prev->next = wnode.next;
        else cs->prio_head[p] = wnode.next;
        if (wnode.next != nullptr) wnode.next->prev = wnode.prev;
        else cs->prio_tail[p] = wnode.prev;
        wnode.prev = nullptr;
        wnode.next = nullptr;
        if (alt_mask != 0u) {
            uint64_t nm = cs->multi_wait_mask.load(std::memory_order_relaxed);
            for (uint32_t a = 0u; a < 6u; ++a) {
                if ((alt_mask & (1ull << a)) != 0u && cs->multi_wait_cnt[a] > 0u) {
                    if (--cs->multi_wait_cnt[a] == 0u) {
                        nm &= ~(1ull << a);
                    }
                }
            }
            cs->multi_wait_mask.store(nm, std::memory_order_release);
        }
        if (cs->waiter_count == 0) {
            cs->best_waiter_prio = 64;
        } else if (cs->prio_waiters[cs->best_waiter_prio] == 0) {
            cs->best_waiter_prio = cs->prio_waiter_mask
                                      ? static_cast<int32_t>(__builtin_ctzll(cs->prio_waiter_mask))
                                      : 64;
        }
        SetCorePreemptLocked(target, ShouldPreemptCoreLocked(target));
        cs->has_waiters.store((cs->waiter_count > 0u || cs->stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        if (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u) {
            cs->is_idle.store(1u, std::memory_order_seq_cst);
        }
    };
    if (is_blocked(*cs, nullptr)) {
        register_waiter_locked();
        auto check_prio_update = [&](bool pre_wait_only) -> bool {
            for (;;) {
                int32_t np = p;
                if (pre_wait_only) {
                    const bool is_guest_slot =
                        state.tpidrro_el0 >= kThreadTlsBaseVa &&
                        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull &&
                        guest_threads_[static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)].used;
                    if (is_guest_slot) {
                        const int32_t eff = CurrentThreadPriority(state);
                        np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
                    } else {
                        const int32_t inh = __atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_ACQUIRE);
                        if (inh >= p) return false;
                        np = (inh < 0) ? 0 : inh;
                    }
                } else {
                    const int32_t eff = CurrentThreadPriority(state);
                    np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
                }
                if (np == p) return false;
                const int32_t old_best = cs->best_waiter_prio;
                const bool was_head = (cs->prio_head[p] == &wnode);
                unregister_waiter_locked();
                p = np;
                if (!is_blocked(*cs, nullptr)) {
                    return true;
                }
                register_waiter_locked();
                if ((cs->best_waiter_prio > old_best || was_head) && cs->active_cnt < CoreSched::kMaxActive &&
                    (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u)) {
                    WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                }
            }
        };
        if (check_prio_update(/*pre_wait_only=*/true)) {
            claim_locked(*cs, target);
            pthread_mutex_unlock(&cs->mtx);
            return target;
        }
        while (is_blocked(*cs, &wnode) && !stop_requested_.load(std::memory_order_acquire)) {
            if (alt_mask != 0u) {
                bool any_alt_idle = false;
                for (uint32_t a = 0u; a < 6u; ++a) {
                    if ((alt_mask & (1ull << a)) != 0u &&
                        core_sched_[a].is_idle.load(std::memory_order_seq_cst) != 0u) {
                        any_alt_idle = true;
                        break;
                    }
                }
                if (any_alt_idle) {
                    unregister_waiter_locked();
                    const bool wake_same = (cs->active_cnt < CoreSched::kMaxActive &&
                                            (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u));
                    const bool became_idle = (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u);
                    if (wake_same) {
                        WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                    }
                    pthread_mutex_unlock(&cs->mtx);
                    if (became_idle) {
                        NotifyMultiWaitersCoreIdle(target);
                    }
                    const uint32_t target_ccx = sched::CoreCcx(target);
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        for (uint32_t k = 1u; k < 6u; ++k) {
                            const uint32_t alt = (target + k) % 6u;
                            if ((alt_mask & (1ull << alt)) == 0u) continue;
                            if ((sched::CoreCcx(alt) == target_ccx) != (pass == 0u)) continue;
                            CoreSched& ca = core_sched_[alt];
                            if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
                            if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                                claim_locked(ca, alt);
                                pthread_mutex_unlock(&ca.mtx);
                                return alt;
                            }
                            pthread_mutex_unlock(&ca.mtx);
                        }
                    }
                    pthread_mutex_lock(&cs->mtx);
                    if (!is_blocked(*cs, nullptr)) {
                        claim_locked(*cs, target);
                        pthread_mutex_unlock(&cs->mtx);
                        return target;
                    }
                    register_waiter_locked();
                    continue;
                }
            }
            const uint64_t wait_start = platform::NowNs();
            MARIACHII_COND_WAIT(my_cv, &cs->mtx, "LockCore");
            ipc_.RecordSchedulerWait(target, platform::NowNs() - wait_start);
            {
                uint32_t cur_ideal = target;
                uint64_t cur_mask = init_thread_mask;
                CurrentThreadIdealAndMask(state, &cur_ideal, &cur_mask);
                cur_mask &= 0x3Fu;
                if (cur_mask != 0u && cur_mask != init_thread_mask) {
                    init_thread_mask = cur_mask;
                    unregister_waiter_locked();
                    const bool wake_same = (cs->active_cnt < CoreSched::kMaxActive &&
                                            (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u));
                    const bool became_idle = (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u);
                    if (wake_same) {
                        WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                    }
                    pthread_mutex_unlock(&cs->mtx);
                    if (became_idle) {
                        NotifyMultiWaitersCoreIdle(target);
                    }
                    mask = cur_mask;
                    if ((mask & (1ull << target)) == 0u) {
                        target = ((mask & (1ull << (cur_ideal % 6u))) != 0u)
                                     ? (cur_ideal % 6u)
                                     : static_cast<uint32_t>(__builtin_ctzll(mask));
                    }
                    alt_mask = mask & ~(1ull << target);
                    const int32_t eff_m = CurrentThreadPriority(state);
                    p = (eff_m < 0) ? 0 : ((eff_m > 63) ? 63 : eff_m);
                    const uint32_t target_ccx = sched::CoreCcx(target);
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        for (uint32_t k = 0u; k < 6u; ++k) {
                            const uint32_t cand = (target + k) % 6u;
                            if ((mask & (1ull << cand)) == 0u) continue;
                            if ((sched::CoreCcx(cand) == target_ccx) != (pass == 0u)) continue;
                            CoreSched& ca = core_sched_[cand];
                            if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
                            if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                                claim_locked(ca, cand);
                                pthread_mutex_unlock(&ca.mtx);
                                return cand;
                            }
                            pthread_mutex_unlock(&ca.mtx);
                        }
                    }
                    cs = &core_sched_[target];
                    pthread_mutex_lock(&cs->mtx);
                    if (!is_blocked(*cs, nullptr)) {
                        claim_locked(*cs, target);
                        pthread_mutex_unlock(&cs->mtx);
                        return target;
                    }
                    register_waiter_locked();
                    continue;
                }
            }
            if (check_prio_update(/*pre_wait_only=*/false)) {
                claim_locked(*cs, target);
                pthread_mutex_unlock(&cs->mtx);
                return target;
            }
        }
        unregister_waiter_locked();
    }
    claim_locked(*cs, target);
    pthread_mutex_unlock(&cs->mtx);
    return target;
}

void Microkernel::SyncActivePriority(uint32_t core_id, int32_t& prio, const cpu::CpuState& state) {
    const int32_t eff0 = CurrentThreadPriority(state);
    const int32_t np = (eff0 < 0) ? 0 : ((eff0 > 63) ? 63 : eff0);
    if (np == prio) return;
    CoreSched& cs = core_sched_[core_id & 7u];
    const int32_t old_p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    if (cs.active_prios[old_p] > 0u) --cs.active_prios[old_p];
    ++cs.active_prios[np];
    int32_t mp = -1;
    for (int32_t i = 63; i >= 0; --i) {
        if (cs.active_prios[i] != 0u) { mp = i; break; }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    pthread_mutex_unlock(&cs.mtx);
    prio = np;
}

void Microkernel::RequestRescueCheck(uint32_t c, uint64_t when) {
    if (c >= 6u) return;
    pthread_mutex_lock(&rescue_mtx_);
    if (!rescue_due_[c] || when < rescue_due_[c]) rescue_due_[c] = when;
    if (when < ticker_sleep_until_) pthread_cond_signal(&rescue_cv_);
    pthread_mutex_unlock(&rescue_mtx_);
}

void Microkernel::StartRescueLocked(uint32_t c, uint64_t fallback_ns) {
    CoreSched& cs = core_sched_[c & 7u];
    const uint32_t slice_us = HOT_PARAM(rescue_slice_us);
    cs.starve_grace_until_ns = platform::NowNs() + (slice_us ? 1000ull * slice_us : fallback_ns);
    if (slice_us) RequestRescueCheck(c, cs.starve_grace_until_ns);
}

void Microkernel::ArmSleepHintLocked(uint32_t c) {
    auto& cs = core_sched_[c];
    uint64_t due = 0;
    for (auto* h = cs.sleepers; h; h = h->next) {
        if (h->due_ns && h->priority < cs.max_active_prio && (!due || h->due_ns < due))
            due = h->due_ns;
    }
    // A previous timer is harmless. The ticker always rechecks the list
    // and current priority before it can request a host scheduling point.
    if (due && (!cs.armed_sleep_ns || due < cs.armed_sleep_ns)) {
        cs.armed_sleep_ns = due;
        RequestRescueCheck(c, due);
    }
}

void Microkernel::WaitUntilSchedulerTick(uint64_t tick_ns) {
    // Only the ticker sleeps here. A guest core can request an earlier wake while
    // holding its lock, so release the timer lock before touching any core.
    const uint64_t slice_ns = HOT_PARAM(host_slice_us) * 1000ull;
    uint64_t host_due = slice_ns ? 0 : tick_ns;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pthread_mutex_lock(&rescue_mtx_);
        const uint64_t now = platform::NowNs();
        if (now >= tick_ns || stop_requested_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&rescue_mtx_);
            return;
        }
        // A FIFO peer woken by I/O can be ready on the host but unable to
        // register with the guest scheduler until the running JIT yields.
        // Only request a host scheduling point. Guest preemption still uses
        // the existing priority and time-slice policy.
        if (now >= host_due) {
            for (uint32_t c = 0; c < 6; ++c) {
                auto& cs = core_sched_[c];
                const uint64_t started = cs.batch_started_ns.load(std::memory_order_relaxed);
                if (started && now > started && now - started >= slice_ns)
                    cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
            }
            host_due = now + std::max<uint64_t>(100'000ull, slice_ns);
        }
        uint64_t next = std::min(host_due, tick_ns);
        uint32_t due_mask = 0u;
        for (uint32_t c = 0; c < 6; ++c) {
            const uint64_t due = rescue_due_[c];
            if (!due) continue;
            if (due <= now) {
                due_mask |= 1u << c;
                rescue_due_[c] = 0;
            } else if (due < next) {
                next = due;
            }
        }
        if (!due_mask) {
            timespec ts{};
            clock_gettime(CLOCK_REALTIME, &ts);
            const uint64_t ns = static_cast<uint64_t>(ts.tv_nsec) + (next - now);
            ts.tv_sec += static_cast<time_t>(ns / 1'000'000'000ull);
            ts.tv_nsec = static_cast<long>(ns % 1'000'000'000ull);
            ticker_sleep_until_ = next;
            MARIACHII_COND_TIMEDWAIT(&rescue_cv_, &rescue_mtx_, &ts, "WaitUntilSchedulerTick");
            ticker_sleep_until_ = 0;
        }
        pthread_mutex_unlock(&rescue_mtx_);
        while (due_mask) {
            const uint32_t c = static_cast<uint32_t>(__builtin_ctz(due_mask));
            due_mask &= due_mask - 1u;
            CoreSched& cs = core_sched_[c];
            if (pthread_mutex_trylock(&cs.mtx) != 0) {
                RequestRescueCheck(c, platform::NowNs() + 30'000ull);
                continue;
            }
            // A rescued owner might have blocked or yielded well before its
            // deadline. Re-evaluate the live owner and queues under the lock.
            const uint64_t until = cs.starve_grace_until_ns;
            if (until && until <= platform::NowNs()) {
                cs.starve_grace_until_ns = 0;
                if (!stop_requested_.load(std::memory_order_acquire) && ShouldPreemptCoreLocked(c))
                    SetCorePreemptLocked(c, true);
            } else if (until) {
                RequestRescueCheck(c, until);
            }
            if (cs.armed_sleep_ns) {
                cs.armed_sleep_ns = 0;
                const uint64_t check_ns = platform::NowNs();
                bool yield = false;
                for (auto* h = cs.sleepers; h; h = h->next) {
                    if (h->due_ns && h->due_ns <= check_ns && h->priority < cs.max_active_prio) {
                        h->due_ns = 0;
                        yield = true;
                    }
                }
                if (yield) cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
                ArmSleepHintLocked(c);
            }
            pthread_mutex_unlock(&cs.mtx);
        }
    }
}

void Microkernel::PulseTimeSliceQuantum() {
    const uint64_t now_ns = platform::NowNs();
    for (uint32_t c = 0u; c < 6u; ++c) {
        CoreSched& cs = core_sched_[c];
        // A host thread made runnable by a timer or I/O completion may not
        // have reached LockCore yet. Give FIFO peers a turn if one guest
        // batch has already run for an entire display interval.
        const uint64_t started = cs.batch_started_ns.load(std::memory_order_relaxed);
        if (started && now_ns > started && now_ns - started >= 16'666'667ull) {
            cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
        }
        if (cs.has_waiters.load(std::memory_order_acquire) == 0u) continue;
        if (pthread_mutex_trylock(&cs.mtx) != 0) continue;
        SanitizeStarveRescueLocked(cs);
        if (cs.starve_grace_until_ns != 0u && now_ns >= cs.starve_grace_until_ns) {
            cs.starve_grace_until_ns = 0u;
            SetCorePreemptLocked(c, ShouldPreemptCoreLocked(c));
        }
        if (cs.active_cnt > 0u && (cs.waiter_count > 0u || cs.stack_depth > 0u)) {
            const int32_t top_stack_p = (cs.stack_depth > 0u) ? cs.stack[cs.stack_depth - 1u].prio : -1;
            int32_t oldest_starved_p = 64;
            uint64_t oldest_since_ns = UINT64_MAX;
            for (int32_t pr = 0; pr < 64; ++pr) {
                const bool waiting_below =
                    (cs.max_active_prio >= 0 && pr > cs.max_active_prio) &&
                    (cs.prio_waiters[pr] > 0u || pr == top_stack_p);
                if (waiting_below) {
                    if (cs.prio_served_gen[pr] != cs.prio_starve_gen[pr] || cs.prio_starve_since_ns[pr] == 0u) {
                        cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                        cs.prio_starve_since_ns[pr] = now_ns;
                        cs.starve_armed_mask |= (1ull << pr);
                    } else if (now_ns - cs.prio_starve_since_ns[pr] >= 16'000'000ull &&
                               cs.prio_starve_since_ns[pr] < oldest_since_ns) {
                        oldest_since_ns = cs.prio_starve_since_ns[pr];
                        oldest_starved_p = pr;
                    }
                } else if ((cs.starve_armed_mask & (1ull << pr)) != 0ull) {
                    cs.prio_starve_since_ns[pr] = 0u;
                    cs.starve_armed_mask &= ~(1ull << pr);
                    cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                } else {
                    cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                }
            }
            if (oldest_starved_p < 64 && cs.starve_rescue_budget == 0u) {
                cs.starve_rescue_budget = 1u;
                cs.starve_rescue_min_prio = oldest_starved_p;
                cs.prio_starve_since_ns[oldest_starved_p] = now_ns;
                cs.starve_armed_mask |= (1ull << oldest_starved_p);
                cs.starve_grace_until_ns = 0u;
                SetCorePreemptLocked(c, true);
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            }
            if (BestRunnablePrioLocked(cs) <= cs.max_active_prio) {
                if (cs.claim_gen == cs.last_quantum_gen) {
                    SetCorePreemptLocked(c, true);
                } else {
                    cs.last_quantum_gen = cs.claim_gen;
                }
            } else {
                cs.last_quantum_gen = cs.claim_gen;
            }
            // Per-priority round-robin fairness independent of higher-priority LIFO preemption:
            // if a priority level has an active or stacked owner while equal-priority peers wait
            // and zero peers at that priority were served since the prior tick, arm its RR bit.
            uint64_t stacked_prio_mask = 0u;
            for (uint32_t si = 0u; si < cs.stack_depth && si < 64u; ++si) {
                const int32_t sp = cs.stack[si].prio;
                if (sp >= 0 && sp < 64) stacked_prio_mask |= (1ull << sp);
            }
            bool arm_rr_preempt = false;
            for (int32_t pr = 0; pr < 64; ++pr) {
                const bool has_owner = (cs.active_prios[pr] > 0u) || ((stacked_prio_mask & (1ull << pr)) != 0u);
                if (cs.prio_waiters[pr] > 0u && has_owner) {
                    if (cs.prio_served_gen[pr] == cs.prio_last_quantum_gen[pr]) {
                        cs.rr_expired_mask |= (1ull << pr);
                        if (cs.active_prios[pr] > 0u) arm_rr_preempt = true;
                    } else {
                        cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
                    }
                } else {
                    cs.rr_expired_mask &= ~(1ull << pr);
                    cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
                }
            }
            if (arm_rr_preempt) {
                SetCorePreemptLocked(c, true);
            }
        } else {
            cs.last_quantum_gen = cs.claim_gen;
            cs.rr_expired_mask = 0u;
            for (int32_t pr = 0; pr < 64; ++pr) {
                cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
            }
            if (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u) {
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            } else if (cs.starve_armed_mask != 0ull) {
                uint64_t m = cs.starve_armed_mask;
                while (m != 0ull) {
                    const uint32_t pr = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= m - 1ull;
                    cs.prio_starve_since_ns[pr] = 0u;
                    cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                }
                cs.starve_armed_mask = 0ull;
            }
        }
        pthread_mutex_unlock(&cs.mtx);
    }
}

void Microkernel::YieldPreempted(uint32_t core_id, int32_t& prio, cpu::CpuState& state) {
    CoreSched& cs = core_sched_[core_id & 7u];
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    state.excl_valid = 0; // ARM64 exception/context switch clears local exclusive monitor
    pthread_mutex_lock(&cs.mtx);
    SanitizeStarveRescueLocked(cs);
    if (cs.starve_rescue_budget > 0u && p < cs.starve_rescue_min_prio) {
        pthread_mutex_unlock(&cs.mtx);
        YieldSlice(core_id, prio, state, /*force_starve=*/true);
        return;
    }
    if (cs.active_cnt < CoreSched::kMaxActive) {
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        pthread_mutex_unlock(&cs.mtx);
        return;
    }
    if (cs.stack_depth > 0u && p >= cs.stack[cs.stack_depth - 1u].prio) {
        pthread_mutex_unlock(&cs.mtx);
        YieldSlice(core_id, prio, state, /*force_starve=*/false);
        return;
    }
    if (cs.best_waiter_prio >= p || cs.stack_depth >= 64u) {
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        pthread_mutex_unlock(&cs.mtx);
        return;
    }
    const uint64_t saved_alt_mask = cs.active_alt_mask.load(std::memory_order_relaxed);
    if (saved_alt_mask != 0u) {
        cs.active_alt_mask.store(0u, std::memory_order_release);
    }
    cs.starve_grace_until_ns = 0u;
    const uint32_t my_slot = ThreadSlotForState(state);
    if (cs.active_slot == my_slot) cs.active_slot = kMaxGuestThreads + 1u;
    thread_activity_[my_slot].on_core.store(false, std::memory_order_seq_cst);
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
#ifndef MARIACHII_PUBLIC_BUILD
    if (cs.stack_depth > 0u && p >= cs.stack[cs.stack_depth - 1u].prio) {
        platform::Log("kernel: INVARIANT VIOLATION CoreSched stack inversion c=%u p=%d top=%d depth=%u",
                      core_id, p, cs.stack[cs.stack_depth - 1u].prio, cs.stack_depth);
    }
#endif
    cs.stack[cs.stack_depth++] = {&state, p, my_cv};
    cs.has_waiters.store(1u, std::memory_order_seq_cst);
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    int32_t mp = -1;
    if (cs.active_cnt > 0u) {
        for (int32_t i = 63; i >= 0; --i) {
            if (cs.active_prios[i] != 0u) { mp = i; break; }
        }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, false);
    WakeCoreWaitersLocked(cs, /*wake_all=*/false);
    auto stack_blocked = [&]() -> bool {
        SanitizeStarveRescueLocked(cs);
        if (cs.active_cnt >= CoreSched::kMaxActive || cs.stack_depth == 0 ||
            cs.stack[cs.stack_depth - 1].state != &state) {
            return true;
        }
        if (cs.starve_rescue_budget > 0u) {
            return p < cs.starve_rescue_min_prio;
        }
        return cs.best_waiter_prio < p;
    };
    while (stack_blocked() && !stop_requested_.load(std::memory_order_acquire)) {
        const int32_t eff_now = CurrentThreadPriority(state);
        const int32_t np_now = (eff_now < 0) ? 0 : ((eff_now > 63) ? 63 : eff_now);
        if (np_now != p) {
            // Priority changed while preempted (e.g. transitive mutex PI or SetThreadPriority):
            // unwind this stale-priority stack entry and re-enter LockCore at np_now so a boosted
            // mutex owner can never deadlock underneath lower-priority stacked entries.
            for (uint32_t si = 0u; si < cs.stack_depth; ++si) {
                if (cs.stack[si].state == &state) {
                    for (uint32_t sj = si + 1u; sj < cs.stack_depth; ++sj) {
                        cs.stack[sj - 1u] = cs.stack[sj];
                    }
                    --cs.stack_depth;
                    break;
                }
            }
            SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
            cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u,
                                 std::memory_order_release);
            if (cs.active_cnt < CoreSched::kMaxActive &&
                (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u)) {
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            }
            pthread_mutex_unlock(&cs.mtx);
            (void)LockCore(core_id, 1ull << (core_id % 6u), np_now, state, &prio);
            return;
        }
        const uint64_t wait_start = platform::NowNs();
        MARIACHII_COND_WAIT(my_cv, &cs.mtx, "YieldPreempted");
        ipc_.RecordSchedulerWait(core_id, platform::NowNs() - wait_start);
    }
    if (cs.stack_depth > 0 && cs.stack[cs.stack_depth - 1].state == &state) {
        --cs.stack_depth;
    }
    const int32_t eff_exit = CurrentThreadPriority(state);
    p = (eff_exit < 0) ? 0 : ((eff_exit > 63) ? 63 : eff_exit);
    if (!stop_requested_.load(std::memory_order_acquire) &&
        (cs.rr_expired_mask & (1ull << p)) != 0u && cs.prio_waiters[p] > 0u) {
        SetCorePreemptLocked(core_id, false);
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
        pthread_mutex_unlock(&cs.mtx);
        (void)LockCore(core_id, 1ull << (core_id % 6u), p, state, &prio);
        return;
    }
    if (cs.starve_rescue_budget > 0u && p >= cs.starve_rescue_min_prio) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        StartRescueLocked(core_id, 2'000'000ull);
    } else {
        cs.starve_grace_until_ns = 0u;
    }
    ++cs.active_cnt;
    ++cs.active_prios[p];
    ++cs.claim_gen;
    ++cs.prio_served_gen[p];
    cs.prio_starve_since_ns[p] = 0u;
    cs.starve_armed_mask &= ~(1ull << p);
    cs.prio_starve_gen[p] = cs.prio_served_gen[p];
    if (p > cs.max_active_prio) cs.max_active_prio = p;
    if (cs.active_alt_mask.load(std::memory_order_relaxed) != saved_alt_mask) {
        cs.active_alt_mask.store(saved_alt_mask, std::memory_order_release);
    }
    cs.active_slot = my_slot;
    thread_activity_[my_slot].on_core.store(true, std::memory_order_seq_cst);
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    if (cs.handoff_waiters > 0u) {
        pthread_cond_broadcast(&cs.cv);
    }
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.preempt_req);
    state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.has_waiters);
    prio = p;
    pthread_mutex_unlock(&cs.mtx);
}

bool Microkernel::YieldSlice(uint32_t core_id, int32_t& prio, cpu::CpuState& state, bool force_starve) {
    CoreSched& cs = core_sched_[core_id & 7u];
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    SanitizeStarveRescueLocked(cs);
    if (cs.waiter_count == 0u && cs.stack_depth == 0u) {
        SetCorePreemptLocked(core_id, false);
        cs.has_waiters.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&cs.mtx);
        return false;
    }
    const bool rescue_defer = (cs.starve_rescue_budget > 0u && p < cs.starve_rescue_min_prio);
    const bool rr_expired = ((cs.rr_expired_mask & (1ull << p)) != 0u && cs.prio_waiters[p] > 0u);
    if (!rescue_defer && !rr_expired && cs.best_waiter_prio < p &&
        (cs.stack_depth == 0u || p < cs.stack[cs.stack_depth - 1u].prio)) {
        pthread_mutex_unlock(&cs.mtx);
        YieldPreempted(core_id, prio, state);
        return true;
    }
    if (!rescue_defer && BestRunnablePrioLocked(cs) > p && !force_starve) {
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        pthread_mutex_unlock(&cs.mtx);
        return false;
    }
    if (!rescue_defer && force_starve && cs.starve_rescue_budget == 0u) {
        const int32_t starved_p = FindLowestStarvedPrioLocked(cs, p);
        const uint64_t now_ns = platform::NowNs();
        const bool only_lower_waiting = (BestRunnablePrioLocked(cs) > p);
        const bool lower_starved = (starved_p < 64 && cs.prio_starve_since_ns[starved_p] != 0u &&
                                    now_ns >= cs.prio_starve_since_ns[starved_p] + 4'000'000ull);
        if (starved_p < 64 && (only_lower_waiting || lower_starved)) {
            cs.starve_rescue_budget = 1u;
            cs.starve_rescue_min_prio = starved_p;
            cs.prio_starve_since_ns[starved_p] = now_ns;
            cs.starve_armed_mask |= (1ull << starved_p);
        }
    }
    state.excl_valid = 0;
    if (cs.active_alt_mask.load(std::memory_order_relaxed) != 0u) {
        cs.active_alt_mask.store(0u, std::memory_order_release);
    }
    const uint32_t my_slot = ThreadSlotForState(state);
    if (cs.active_slot == my_slot) cs.active_slot = kMaxGuestThreads + 1u;
    thread_activity_[my_slot].on_core.store(false, std::memory_order_seq_cst);
    cs.starve_grace_until_ns = 0u;
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    int32_t mp = -1;
    if (cs.active_cnt > 0u) {
        for (int32_t i = 63; i >= 0; --i) {
            if (cs.active_prios[i] != 0u) { mp = i; break; }
        }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, false);
    const int32_t eff0 = CurrentThreadPriority(state);
    p = (eff0 < 0) ? 0 : ((eff0 > 63) ? 63 : eff0);
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
    CoreSched::WaiterNode wnode{};
    wnode.cv = my_cv;
    auto is_blocked = [&](CoreSched::WaiterNode* self) -> bool {
        SanitizeStarveRescueLocked(cs);
        if (cs.active_cnt >= CoreSched::kMaxActive) return true;
        if (cs.starve_rescue_budget > 0u) {
            if (p < cs.starve_rescue_min_prio) return true;
            if (cs.stack_depth > 0u &&
                cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio) {
                return true;
            }
            for (int32_t i = cs.starve_rescue_min_prio; i < p; ++i) {
                if (cs.prio_waiters[i] != 0u) return true;
            }
            if (cs.prio_head[p] != nullptr && cs.prio_head[p] != self) return true;
            return false;
        }
        if (p > cs.best_waiter_prio) return true;
        if (cs.stack_depth > 0 && p >= cs.stack[cs.stack_depth - 1].prio) return true;
        if (cs.prio_head[p] != nullptr && cs.prio_head[p] != self) return true;
        return false;
    };
    auto reg_w = [&]() {
        ++cs.waiter_count;
        if (cs.prio_waiters[p]++ == 0u) {
            cs.prio_waiter_mask |= (1ull << p);
        }
        wnode.prev = cs.prio_tail[p];
        wnode.next = nullptr;
        if (cs.prio_tail[p] != nullptr) cs.prio_tail[p]->next = &wnode;
        else cs.prio_head[p] = &wnode;
        cs.prio_tail[p] = &wnode;
        if (p < cs.best_waiter_prio) cs.best_waiter_prio = p;
        cs.is_idle.store(0u, std::memory_order_seq_cst);
        cs.has_waiters.store(1u, std::memory_order_seq_cst);
        if (ShouldPreemptCoreLocked(core_id)) {
            SetCorePreemptLocked(core_id, true);
        }
    };
    auto unreg_w = [&]() {
        --cs.waiter_count;
        if (--cs.prio_waiters[p] == 0u) {
            cs.prio_waiter_mask &= ~(1ull << p);
            cs.rr_expired_mask &= ~(1ull << p);
        }
        if (wnode.prev != nullptr) wnode.prev->next = wnode.next;
        else cs.prio_head[p] = wnode.next;
        if (wnode.next != nullptr) wnode.next->prev = wnode.prev;
        else cs.prio_tail[p] = wnode.prev;
        wnode.prev = nullptr;
        wnode.next = nullptr;
        if (cs.waiter_count == 0) {
            cs.best_waiter_prio = 64;
        } else if (cs.prio_waiters[cs.best_waiter_prio] == 0) {
            cs.best_waiter_prio = cs.prio_waiter_mask
                                      ? static_cast<int32_t>(__builtin_ctzll(cs.prio_waiter_mask))
                                      : 64;
        }
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    };
    // Queue directly at the FIFO tail of prio_head[p] so woken equal-priority or rescue
    // waiters always run in strict Horizon round-robin order without self-reacquire ping-pong.
    if (is_blocked(nullptr)) {
        reg_w();
        bool is_reg = true;
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
        auto sync_yield_prio = [&](bool pre_wait_only) {
            while (is_reg) {
                int32_t np = p;
                if (pre_wait_only) {
                    const bool is_guest_slot =
                        state.tpidrro_el0 >= kThreadTlsBaseVa &&
                        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull &&
                        guest_threads_[static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)].used;
                    if (is_guest_slot) {
                        const int32_t eff = CurrentThreadPriority(state);
                        np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
                    } else {
                        const int32_t inh = __atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_ACQUIRE);
                        if (inh >= p) break;
                        np = (inh < 0) ? 0 : inh;
                    }
                } else {
                    const int32_t eff = CurrentThreadPriority(state);
                    np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
                }
                if (np == p) break;
                const int32_t old_best = cs.best_waiter_prio;
                const bool was_head = (cs.prio_head[p] == &wnode);
                unreg_w();
                is_reg = false;
                p = np;
                if (!is_blocked(nullptr)) break;
                reg_w();
                is_reg = true;
                if ((cs.best_waiter_prio > old_best || was_head) && cs.active_cnt < CoreSched::kMaxActive &&
                    (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u)) {
                    WakeCoreWaitersLocked(cs, /*wake_all=*/false);
                }
            }
        };
        sync_yield_prio(/*pre_wait_only=*/true);
        while (is_reg && is_blocked(&wnode) && !stop_requested_.load(std::memory_order_acquire)) {
            const uint64_t wait_start = platform::NowNs();
            MARIACHII_COND_WAIT(my_cv, &cs.mtx, "YieldSlice");
            ipc_.RecordSchedulerWait(core_id, platform::NowNs() - wait_start);
            sync_yield_prio(/*pre_wait_only=*/false);
        }
        if (is_reg) {
            unreg_w();
        }
    }
    if (cs.starve_rescue_budget > 0u && p >= cs.starve_rescue_min_prio) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        StartRescueLocked(core_id, 350'000ull);
    } else {
        cs.starve_grace_until_ns = 0u;
    }
    ++cs.active_cnt;
    ++cs.active_prios[p];
    ++cs.claim_gen;
    ++cs.prio_served_gen[p];
    cs.prio_starve_since_ns[p] = 0u;
    cs.starve_armed_mask &= ~(1ull << p);
    cs.prio_starve_gen[p] = cs.prio_served_gen[p];
    cs.rr_expired_mask &= ~(1ull << p);
    if (p > cs.max_active_prio) cs.max_active_prio = p;
    {
        uint32_t dummy_ideal = core_id % 6u;
        uint64_t cmask = 1ull << dummy_ideal;
        CurrentThreadIdealAndMask(state, &dummy_ideal, &cmask);
        const uint64_t new_alt = (cmask & 0x3Fu) & ~(1ull << (core_id % 6u));
        if (cs.active_alt_mask.load(std::memory_order_relaxed) != new_alt) {
            cs.active_alt_mask.store(new_alt, std::memory_order_release);
        }
    }
    cs.is_idle.store(0u, std::memory_order_seq_cst);
    cs.active_slot = my_slot;
    thread_activity_[my_slot].on_core.store(true, std::memory_order_seq_cst);
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    state.core_id = core_id & 7u;
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.preempt_req);
    state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.has_waiters);
    prio = p;
    pthread_mutex_unlock(&cs.mtx);
    return true;
}

void Microkernel::UnlockCore(uint32_t core_id, int32_t prio) {
    CoreSched& cs = core_sched_[core_id & 7u];
    const int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    if (cs.active_alt_mask.load(std::memory_order_relaxed) != 0u) {
        cs.active_alt_mask.store(0u, std::memory_order_release);
    }
    const uint32_t prev_slot = cs.active_slot;
    cs.active_slot = kMaxGuestThreads + 1u;
    if (prev_slot <= kMaxGuestThreads) {
        thread_activity_[prev_slot].on_core.store(false, std::memory_order_seq_cst);
    }
    cs.starve_grace_until_ns = 0u;
    SanitizeStarveRescueLocked(cs);
    if (cs.active_cnt == 0u) {
        cs.max_active_prio = -1;
    } else if (p == cs.max_active_prio && cs.active_prios[p] == 0u) {
        int32_t mp = -1;
        for (int32_t i = p - 1; i >= 0; --i) {
            if (cs.active_prios[i] != 0u) { mp = i; break; }
        }
        cs.max_active_prio = mp;
    }
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    const bool became_idle = (cs.active_cnt == 0u && cs.waiter_count == 0u && cs.stack_depth == 0u);
    if (became_idle) {
        if (cs.starve_armed_mask != 0ull) {
            uint64_t m = cs.starve_armed_mask;
            while (m != 0ull) {
                const uint32_t pr = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                cs.prio_starve_since_ns[pr] = 0u;
                cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
            }
            cs.starve_armed_mask = 0ull;
        }
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        cs.is_idle.store(1u, std::memory_order_seq_cst);
    }
    if (cs.waiter_count > 0 || cs.stack_depth > 0 || cs.handoff_waiters > 0) {
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
    }
    pthread_mutex_unlock(&cs.mtx);
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) != 0u &&
                         prev_slot <= kMaxGuestThreads &&
                         thread_activity_[prev_slot].paused.load(std::memory_order_acquire), 0)) {
        pthread_mutex_lock(&activity_mtx_);
        pthread_cond_broadcast(&activity_cv_);
        pthread_mutex_unlock(&activity_mtx_);
    }
    if (became_idle) {
        NotifyMultiWaitersCoreIdle(core_id);
    }
}

int Microkernel::DecodeThreadHandle(uint32_t h) const {
    if (!IsThreadHandle(h)) return -1;
    const uint32_t slot = h & 0xFFu;
    const uint8_t gen = static_cast<uint8_t>((h >> 8) & 0xFFu);
    if (slot >= kMaxGuestThreads) return -1;
    const auto& t = guest_threads_[slot];
    if (!t.used || t.gen != gen) return -1;
    return static_cast<int>(slot);
}

bool Microkernel::ThreadHandleSignaled(uint32_t h) const {
    const int slot = DecodeThreadHandle(h);
    if (slot < 0) return false;
    const auto& t = guest_threads_[slot];
    if (!t.started) return false;
    return __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE);
}

void Microkernel::FreeThreadSlotLocked(uint32_t i) {
    auto& t = guest_threads_[i];
    if (t.started && !t.joined) {
        JoinThread(t.handle); // returns at once: callers only free slots whose thread has finished
    }
    t.used = false;
    t.started = false;
    t.joined = false;
    t.closed = false;
    __atomic_store_n(&t.open_handle, 0u, __ATOMIC_RELEASE);
    t.last_break_reason = 0;
    t.last_break_res = 0;
    t.hit_break = false;
    t.hit_exit_svc = false;
    __atomic_store_n(&t.inherited_prio, 64, __ATOMIC_RELEASE);
    __atomic_store_n(&t.waiting_mutex_owner, 0u, __ATOMIC_RELEASE);
    if (thread_activity_[i].paused.exchange(false, std::memory_order_acq_rel)) {
        any_activity_paused_.fetch_sub(1u, std::memory_order_acq_rel);
    }
    thread_activity_[i].on_core.store(false, std::memory_order_release);
    thread_activity_[i].cpu_state.store(nullptr, std::memory_order_release);
}


cpu::HaltReason Microkernel::RunGuestBatch(cpu::CpuState& state) {
    if (__builtin_expect(Pausing(), false)) return cpu::HaltReason::Park;
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) != 0u, 0) &&
        IsStateActivityPaused(state)) {
        return cpu::HaltReason::Park;
    }
    auto& cs = core_sched_[state.core_id & 7u];
    if (cs.ready_priorities.load(std::memory_order_relaxed)) {
        const auto ready = cs.ready_priorities.exchange(0, std::memory_order_acquire);
        if (ready && cs.running_priority.load(std::memory_order_relaxed) > __builtin_ctzll(ready))
            sched_yield();
    }
    cpu_trace::Span task(cpu_trace::Work::Guest, state.core_id);
    static_assert(CoreSched::kMaxActive == 1);
    const uint64_t start = platform::NowNs();
    const auto core = state.core_id & 7u;
    auto& flag = core_sched_[core].preempt_req;
    core_sched_[core].batch_started_ns.store(start, std::memory_order_relaxed);
    cpu::HaltReason halt;
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    if (__builtin_expect(guest_trace::enabled.load(std::memory_order_acquire), 0)) {
        auto& sampler = guest_trace::Instance();
        do {
            sampler.Enter(core, flag);
            halt = jit_->RunUntilHalt(state);
        } while (sampler.Leave(core, flag, {platform::NowNs(), state.pc, state.x[30], state.tpidrro_el0,
                                             core, static_cast<uint32_t>(halt)}));
    } else
#endif
    {
        halt = jit_->RunUntilHalt(state);
    }
    core_sched_[core].batch_started_ns.store(0, std::memory_order_relaxed);
    ipc_.RecordGuestJit(core, platform::NowNs() - start, state.tpidrro_el0);
    // The entry thread has a separate dispatch loop. Consume the FIFO wake
    // here so every dispatcher acknowledges it, even during the first frame.
    if (halt == cpu::HaltReason::SliceDone && (flag.load(std::memory_order_relaxed) & kHostWake)) {
        flag.fetch_and(~kHostWake, std::memory_order_acq_rel);
        task.Finish();
        sched_yield();
    }
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) != 0u, 0) &&
        IsStateActivityPaused(state) &&
        (halt == cpu::HaltReason::SliceDone || halt == cpu::HaltReason::UncompiledBranch)) {
        return cpu::HaltReason::Park;
    }
    return halt;
}

cpu::HaltReason Microkernel::RunGuestThread(cpu::CpuState& state) {
    if (loaded_waits_) ContinueLoadedWait(state);
    struct MainThreadRegGuard {
        Microkernel* k = nullptr;
        bool registered = false;
        ~MainThreadRegGuard() {
            if (registered && k != nullptr) {
                pthread_mutex_lock(&k->thread_mtx_);
                k->main_host_thread_valid_ = false;
                pthread_mutex_unlock(&k->thread_mtx_);
            }
        }
    } main_reg_guard{this, false};
    {
        pthread_mutex_lock(&thread_mtx_);
        bool is_managed = false;
        for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
            if (guest_threads_[i].used && &guest_threads_[i].handle.state == &state) {
                is_managed = true;
                break;
            }
        }
        if (!is_managed) {
            main_host_thread_ = pthread_self();
            main_host_thread_valid_ = true;
            main_reg_guard.registered = true;
        }
        pthread_mutex_unlock(&thread_mtx_);
    }
    auto guest_policy = [] {
        return HOT_PARAM(aff_guest_mask) | (uint64_t{HOT_PARAM(aff_guest_assist_cpu)} << 32);
    };
    uint64_t applied_guest_aff_policy = guest_policy();
    for (;;) {
        if (stop_requested_.load(std::memory_order_acquire)) {
            return cpu::HaltReason::Return;
        }
        uint32_t ideal = state.core_id % 6u;
        uint64_t cmask = 1ull << ideal;
        CurrentThreadIdealAndMask(state, &ideal, &cmask);
        const uint64_t cur_aff_policy = guest_policy();
        if (cur_aff_policy != applied_guest_aff_policy) {
            applied_guest_aff_policy = cur_aff_policy;
            scePthreadSetaffinity(pthread_self(), HostAffinityMaskForCoreMask(cmask, ideal));
        }
        const uint32_t last_c = state.core_id % 6u;
        const uint32_t pref = ((cmask & (1ull << last_c)) != 0u) ? last_c : ideal;
        int32_t prio = CurrentThreadPriority(state);
        uint32_t c = LockCore(pref, cmask, prio, state, &prio);
        uint32_t consec_slices = 0;
        uint32_t consec_yields = 0;
        uint32_t pinned_slices = 0;
        uint32_t fast_svcs_with_waiters = 0;
        auto defer_for_user_critical_section = [&]() -> bool {
            if (ReadTlsDisableCount(state) != 0u && pinned_slices < 64u) {
                ++pinned_slices;
                WriteTlsInterruptFlag(state, 1u);
                return true;
            }
            pinned_slices = 0;
            return false;
        };
        cpu::HaltReason reason = RunGuestBatch(state);
        for (;;) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                UnlockCore(c, prio);
                return cpu::HaltReason::Return;
            }
            bool yielded = false;
            if (reason == cpu::HaltReason::Svc &&
                TryHandleYieldSvc(state, c, prio, consec_yields >= 8u, &yielded)) {
                SyncActivePriority(c, prio, state);
                if (yielded) {
                    consec_slices = 0;
                    consec_yields = 0;
                } else if (HasCoreWaiters(c)) {
                    ++consec_yields;
                } else {
                    consec_yields = 0;
                }
                pinned_slices = 0;
                fast_svcs_with_waiters = 0;
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::Svc && TryHandleFastSvc(state, c)) {
                consec_slices = 0;
                if (!HasCoreWaiters(c)) {
                    consec_yields = 0;
                }
                SyncActivePriority(c, prio, state);
                if (CorePreemptRequested(c)) {
                    if (!defer_for_user_critical_section()) {
                        fast_svcs_with_waiters = 0;
                        CurrentThreadIdealAndMask(state, &ideal, &cmask);
                        const bool evicted = ((cmask & (1ull << c)) == 0u);
                        if (evicted || (cmask & ~(1ull << c)) != 0u) {
                            state.excl_valid = 0;
                            UnlockCore(c, prio);
                            prio = CurrentThreadPriority(state);
                            c = LockCore(evicted ? ideal : sched::NextCoreCcxAware(c, cmask), cmask, prio, state, &prio);
                        } else {
                            YieldSlice(c, prio, state, false);
                        }
                    }
                } else if (HasCoreWaiters(c)) {
                    if (++fast_svcs_with_waiters >= 512u) {
                        if (!defer_for_user_critical_section()) {
                            fast_svcs_with_waiters = 0;
                            CurrentThreadIdealAndMask(state, &ideal, &cmask);
                            const uint64_t alt_m = (cmask & 0x3Fu) & ~(1ull << (c % 6u));
                            if (alt_m != 0u && AnyCoreIdleInMask(alt_m)) {
                                state.excl_valid = 0;
                                UnlockCore(c, prio);
                                prio = CurrentThreadPriority(state);
                                c = LockCore(sched::NextCoreCcxAware(c, cmask), cmask, prio, state, &prio);
                            } else {
                                YieldSlice(c, prio, state, false);
                            }
                        }
                    }
                } else {
                    fast_svcs_with_waiters = 0;
                    pinned_slices = 0;
                }
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::UncompiledBranch) {
                consec_slices = 0;
                SyncActivePriority(c, prio, state);
                CurrentThreadIdealAndMask(state, &ideal, &cmask);
                const bool evicted = ((cmask & (1ull << c)) == 0u);
                if ((evicted || CorePreemptRequested(c)) && !defer_for_user_critical_section()) {
                    if (evicted || (cmask & ~(1ull << c)) != 0u) {
                        state.excl_valid = 0;
                        UnlockCore(c, prio);
                        prio = CurrentThreadPriority(state);
                        c = LockCore(evicted ? ideal : sched::NextCoreCcxAware(c, cmask), cmask, prio, state, &prio);
                    } else {
                        YieldSlice(c, prio, state, false);
                    }
                }
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::SliceDone) {
                ++consec_slices;
                SyncActivePriority(c, prio, state);
                CurrentThreadIdealAndMask(state, &ideal, &cmask);
                const bool evicted = ((cmask & (1ull << c)) == 0u);
                const bool has_waiters = HasCoreWaiters(c);
                bool is_spin_hint = false;
                if (has_waiters && fastmem_base_ != nullptr && state.pc >= 0x1004ull &&
                    state.pc <= memory::kFastmemSize && (state.pc & 3ull) == 0u) {
                    uint32_t prev_insn = 0;
                    std::memcpy(&prev_insn, fastmem_base_ + state.pc - 4ull, sizeof(prev_insn));
                    is_spin_hint = (prev_insn == 0xD503203Fu || prev_insn == 0xD503205Fu || prev_insn == 0xD503207Fu);
                }
                if (defer_for_user_critical_section()) {
                    reason = RunGuestBatch(state);
                    continue;
                }
                const uint64_t alt_m = (cmask & 0x3Fu) & ~(1ull << (c % 6u));
                if (evicted || (alt_m != 0u && (CorePreemptRequested(c) || (has_waiters && AnyCoreIdleInMask(alt_m))))) {
                    consec_slices = 0;
                    state.excl_valid = 0;
                    UnlockCore(c, prio);
                    prio = CurrentThreadPriority(state);
                    c = LockCore(evicted ? ideal : sched::NextCoreCcxAware(c, cmask), cmask, prio, state, &prio);
                } else if (has_waiters || CorePreemptRequested(c)) {
                    if (YieldSlice(c, prio, state, is_spin_hint || consec_slices >= 4u)) {
                        consec_slices = 0;
                    }
                }
                reason = RunGuestBatch(state);
                continue;
            }
            break;
        }
        state.excl_valid = 0;
        UnlockCore(c, prio);
        if (reason == cpu::HaltReason::Park) {
            ParkDispatcher(state);
            continue;
        }
        if (reason == cpu::HaltReason::Svc) {
            if (!HandleSvc(state)) {
                return cpu::HaltReason::Return;
            }
            continue;
        }
        return reason;
    }
}


} // namespace mariachii::kernel

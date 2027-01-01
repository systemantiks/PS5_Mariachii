// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/ram.h"

#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "memory/scene_residency.h"
#include "platform/ps5/log.h"
#include <ps5platform/kernel.h>
#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace mariachii::state {
using namespace memory;
using Kernel = kernel::Microkernel;
using Memory = GuestMemory;

namespace {
constexpr size_t kMaxScratchBytes = 32u << 20;
bool Span(uint64_t va, uint64_t size) { return va && size && size <= kFastmemSize && va <= kFastmemSize - size; }
bool UnitVa(uint64_t va) { return !(va % kUnitSize) && Span(va, kUnitSize); }
uint64_t Mark(const uint8_t* data) {
    return (uint64_t(crc32(0, data, kUnitSize)) << 32) | uint32_t(adler32(1, data, kUnitSize));
}
struct Range {
    uint64_t va, size, unit;
    bool heap;
};
struct TrackedEntry {
    size_t bucket = 0;
    uint64_t va = 0;
    uint32_t id = 0;
};
struct Gate {
    std::atomic<unsigned>& request;
    ~Gate() { request.store(0, std::memory_order_release); }
};
} // namespace

struct Ram::Scratch {
    std::vector<uint64_t> va = std::vector<uint64_t>(kTotalUnits);
    std::vector<Alias> aliases;
    std::vector<uint8_t> data = std::vector<uint8_t>(kUnitSize);
    std::vector<uint8_t> zipped = std::vector<uint8_t>(ZSTD_compressBound(kUnitSize));
    ZSTD_CCtx* compressor = ZSTD_createCCtx();
    size_t available = 0;
    uint64_t packed_budget = 0;
    static constexpr size_t kBatch = 16;
    std::array<size_t, kBatch> units{};
    std::vector<uint8_t> spill;
    size_t pending = 0, pages_written = 0, writes = 0;
    size_t scratch_bytes = kTotalUnits * sizeof(uint64_t) + kUnitSize + ZSTD_compressBound(kUnitSize);
    ~Scratch() { ZSTD_freeCCtx(compressor); }
    bool Account(size_t add) {
        if (add > kMaxScratchBytes - scratch_bytes) return false;
        scratch_bytes += add;
        return true;
    }
    void Release(size_t bytes) {
        scratch_bytes = scratch_bytes > bytes ? scratch_bytes - bytes : 0;
    }
};

bool Ram::Copy(Memory& m, size_t u, uint64_t va, uint8_t* dst) {
    const auto word = m.LockUnit(u);
    const auto state = UnitState(word & Memory::kStateMask);
    const auto phys = int64_t(word >> Memory::kPhysShift) << kUnitShift;
    const uint8_t* src = nullptr;
    if (state == UnitState::Warm && !(word & Memory::kMissingBackingBit))
        src = m.backing_base_ + u * kUnitSize;
    else if (state == UnitState::Warm || state == UnitState::Parked)
        src = m.PhysViewPtr(phys);
    if (src) std::memcpy(dst, src, kUnitSize);
    m.UnlockUnit(u, word);
    if (src) return true;
    if (!UnitVa(va)) return false;
    Memory::LazyRangeSnap lr{};
    if (!m.FindLazyRangeForVa(va, kUnitSize, &lr) || lr.first_unit + (va - lr.va) / kUnitSize != u) return false;
    auto* ptr = m.fastmem_base_ + va;
    const auto* result = m.ReadFastmemNoUnpack(ptr, kUnitSize, dst, kUnitSize, nullptr, nullptr);
    if (result == dst) return true;
    if (result != ptr || m.GetUnitState(u) != UnitState::Warm) return false;
    std::memcpy(dst, ptr, kUnitSize);
    return true;
}

uint64_t Ram::Baseline(Memory& m) {
    digest_ = 0;
    base_.clear();
    if (!m.unit_table_) return 0;
    std::vector<uint8_t> buf(kUnitSize);
    uint64_t id = 14695981039346656037ull;
    for (size_t u = 0; u < kTotalUnits; ++u) {
        if (m.GetUnitState(u) == UnitState::Unbacked) continue;
        Memory::LazyRangeSnap lr{};
        uint64_t va = 0;
        if (m.FindLazyRangeForUnit(u, &lr)) va = lr.va + (u - lr.first_unit) * kUnitSize;
        if (!Copy(m, u, va, buf.data())) return 0;
        auto hash = Mark(buf.data());
        id = ((id ^ hash) * 1099511628211ull ^ u) * 1099511628211ull;
        base_.emplace_back(u, hash);
    }
    digest_ = id;
    return digest_;
}

bool Ram::Topology(Archive& a, Kernel& k, Scratch& s) {
    auto& m = *k.guest_mem_;
    const bool load = a.Reading();
    auto check_regions = [&](const auto& entries) {
        for (const auto& r : entries)
            if (!a.Require(r.size && r.base <= UINT64_MAX - r.size)) return false;
        return true;
    };
    uint64_t digest = digest_;
    size_t tls = k.thread_tls_first_unit_, first = k.phys_first_unit_;
    if (!a.Tag(0x3150414d) || !a(digest, tls, first) ||
        !a.Require(digest == digest_ && tls == k.thread_tls_first_unit_ && first == k.phys_first_unit_,
                   "The application has changed"))
        return false;

    size_t heap_mapped_units = k.heap_mapped_units_;
    size_t lazy_phys_mapped_units = k.lazy_phys_mapped_units_;
    size_t phys_next_unit = k.phys_next_unit_;
    bool tls_pool_mapped = k.tls_pool_mapped_;
    size_t phys_free_count = k.phys_free_count_;
    uint32_t next_tmem_handle = k.next_tmem_handle_;
    std::array<Kernel::TransferMemEntry, Kernel::kMaxTransferMems> tmem_entries{};
    std::memcpy(tmem_entries.data(), k.tmem_entries_, sizeof(k.tmem_entries_));
    uint64_t guest_total_mem = k.guest_total_mem_;
    uint64_t system_resource_size = k.system_resource_size_;
    uint64_t ro_next_va = k.ro_next_va_;
    size_t hw_alias_count = k.hw_alias_count_;
    bool mem_regions_disjoint = k.mem_regions_disjoint_;

    if (!a(heap_mapped_units, lazy_phys_mapped_units, phys_next_unit, tls_pool_mapped, phys_free_count,
           next_tmem_handle, tmem_entries, guest_total_mem, system_resource_size, ro_next_va, hw_alias_count,
           mem_regions_disjoint) ||
        !a.Require(phys_next_unit >= first && phys_next_unit <= Kernel::kHeapFirstUnit &&
                   phys_free_count <= phys_next_unit - first && phys_free_count <= Kernel::kPhysUnitCount &&
                   hw_alias_count <= Kernel::kMaxHwAliases &&
                   heap_mapped_units <= kTotalUnits - Kernel::kHeapFirstUnit &&
                   lazy_phys_mapped_units <= kTotalUnits))
        return false;

    std::vector<uint32_t> phys_free_units;
    std::array<Kernel::HwAliasRange, Kernel::kMaxHwAliases> hw_aliases{};
    if (!load) {
        if (!a.Array(k.phys_free_units_, k.phys_free_count_) || !a.Array(k.hw_aliases_, k.hw_alias_count_))
            return false;
    } else {
        if (!a.Require(phys_free_count <= (a.Length() - a.Position()) / sizeof(uint32_t)) ||
            !a.Require(s.Account(phys_free_count * sizeof(uint32_t)), "State memory table exceeds budget"))
            return false;
        phys_free_units.resize(phys_free_count);
        if (!a.Array(phys_free_units.data(), phys_free_count) ||
            !a.Array(hw_aliases.data(), hw_alias_count))
            return false;
    }

    std::vector<Kernel::RoModuleMapping> ro_modules_buf;
    std::vector<Kernel::LazyPhysRange> lazy_phys_ranges_buf;
    std::vector<Kernel::LazyPhysSpan> lazy_phys_free_buf;
    std::vector<Kernel::GuestMemoryRegion> mem_regions_buf;
    std::vector<Kernel::GuestMemoryAttrSpan> mem_attr_spans_buf;
    std::vector<Kernel::GuestMemoryAttrSpan> mem_perm_spans_buf;
    std::vector<Kernel::GuestMemoryAttrSpan> mem_svc80_spans_buf;
    uint32_t has_mem_meta_spans = k.has_mem_meta_spans_.load(std::memory_order_relaxed);

    auto& ro_modules = load ? ro_modules_buf : k.ro_modules_;
    auto& lazy_phys_ranges = load ? lazy_phys_ranges_buf : k.lazy_phys_ranges_;
    auto& lazy_phys_free = load ? lazy_phys_free_buf : k.lazy_phys_free_;
    auto& mem_regions = load ? mem_regions_buf : k.mem_regions_;
    auto& mem_attr_spans = load ? mem_attr_spans_buf : k.mem_attr_spans_;
    auto& mem_perm_spans = load ? mem_perm_spans_buf : k.mem_perm_spans_;
    auto& mem_svc80_spans = load ? mem_svc80_spans_buf : k.mem_svc80_spans_;

    if (!a.Vector(ro_modules, 4096) || !a.Vector(lazy_phys_ranges, Memory::kMaxLazyRanges) ||
        !a.Vector(lazy_phys_free, kTotalUnits) || !a.Vector(mem_regions, Kernel::kMaxMemRegions) ||
        !check_regions(mem_regions) || !a.Vector(mem_attr_spans, Kernel::kMaxMemRegions) ||
        !check_regions(mem_attr_spans) || !a.Vector(mem_perm_spans, Kernel::kMaxMemRegions) ||
        !check_regions(mem_perm_spans) || !a.Vector(mem_svc80_spans, Kernel::kMaxMemRegions) ||
        !check_regions(mem_svc80_spans) || !a(has_mem_meta_spans))
        return false;

    const auto* phys_free_ptr = load ? phys_free_units.data() : k.phys_free_units_;
    for (size_t i = 0; i < phys_free_count; ++i)
        if (!a.Require(phys_free_ptr[i] >= first && phys_free_ptr[i] < phys_next_unit)) return false;
    for (const auto& t : tmem_entries)
        if (t.handle && !a.Require(Span(t.va, t.size))) return false;
    const auto* hw_alias_ptr = load ? hw_aliases.data() : k.hw_aliases_;
    for (size_t i = 0; i < hw_alias_count; ++i) {
        const auto& r = hw_alias_ptr[i];
        if (!a.Require(Span(r.src, r.size) && Span(r.dst, r.size))) return false;
    }
    for (const auto& r : lazy_phys_ranges)
        if (!a.Require(Span(r.va, r.size) && r.first_unit < kTotalUnits &&
                       r.size <= (kTotalUnits - r.first_unit) * kUnitSize))
            return false;
    for (const auto& r : lazy_phys_free)
        if (!a.Require(r.first_unit < kTotalUnits && r.count <= kTotalUnits - r.first_unit)) return false;

    uint32_t count = 0;
    std::vector<Memory::LazyRangeSnap> lr(Memory::kMaxLazyRanges);
    if (!a.Require(s.Account(lr.size() * sizeof(Memory::LazyRangeSnap)), "State memory table exceeds budget"))
        return false;
    if (!load) count = uint32_t(m.SnapshotLazyRanges(lr.data()));
    if (!a(count) || !a.Require(count <= lr.size())) return false;

    std::vector<Range> loaded_ranges;
    if (load) {
        if (!a.Require(s.Account(count * sizeof(Range)), "State memory table exceeds budget")) return false;
        loaded_ranges.reserve(count);
    }
    bool heap = false;
    for (size_t i = 0; i < count; ++i) {
        Range r = load ? Range{} : Range{lr[i].va, lr[i].size, lr[i].first_unit, lr[i].slot == 0};
        if (!a(r.va, r.size, r.unit, r.heap) ||
            !a.Require(UnitVa(r.va) && Span(r.va, r.size) && !(r.size % kUnitSize) && r.unit < kTotalUnits &&
                       r.size / kUnitSize <= kTotalUnits - r.unit && (!heap || !r.heap)))
            return false;
        heap |= r.heap;
        for (size_t j = 0; j < r.size / kUnitSize; ++j) {
            auto& dest = s.va[r.unit + j];
            if (!a.Require(!dest)) return false;
            dest = r.va + j * kUnitSize;
        }
        if (load) loaded_ranges.push_back(r);
    }
    if (tls_pool_mapped) {
        if (!a.Require(tls < kTotalUnits && Kernel::kThreadTlsUnits <= kTotalUnits - tls)) return false;
        for (size_t j = 0; j < Kernel::kThreadTlsUnits; ++j) {
            if (!a.Require(!s.va[tls + j])) return false;
            s.va[tls + j] = Kernel::kThreadTlsBaseVa + j * kUnitSize;
        }
    }

    size_t tracked_count = k.tracked_unit_count_;
    if (!a(tracked_count) || !a.Require(tracked_count < Kernel::kTrackedTableSize)) return false;

    std::vector<TrackedEntry> loaded_tracked;
    if (load) {
        constexpr size_t kTrackedWireBytes = sizeof(size_t) + sizeof(uint64_t) + sizeof(uint32_t);
        if (!a.Require(tracked_count <= (a.Length() - a.Position()) / kTrackedWireBytes) ||
            !a.Require(s.Account(tracked_count * sizeof(TrackedEntry)), "State tracked table exceeds budget"))
            return false;
        loaded_tracked.reserve(tracked_count);
    }

    // Store only occupied table buckets. Preserving their positions also
    // preserves collision chains while keeping alias counts independent.
    size_t scan = 0;
    for (size_t j = 0; j < tracked_count; ++j) {
        if (!load)
            while (scan < Kernel::kTrackedTableSize && !k.tracked_unit_vas_[scan]) ++scan;
        size_t bucket = scan;
        if (!a(bucket) || !a.Require(bucket >= scan && bucket < Kernel::kTrackedTableSize)) return false;
        uint64_t va = load ? 0 : k.tracked_unit_vas_[bucket];
        uint32_t id = load ? 0 : k.tracked_unit_ids_[bucket];
        if (!a(va, id) || !a.Require(UnitVa(va))) return false;
        size_t u = id & ~Kernel::kTrackedAliasBit;
        if (!a.Require(u < kTotalUnits)) return false;
        if (id & Kernel::kTrackedAliasBit) {
            if (!a.Require(s.Account(sizeof(Alias)), "State alias table exceeds budget")) return false;
            s.aliases.push_back({va, u});
        } else {
            if (!a.Require(!s.va[u] || s.va[u] == va)) return false;
            s.va[u] = va;
        }
        if (load) loaded_tracked.push_back({bucket, va, id});
        scan = bucket + 1;
    }

    if (!load) return true;

    // Commit validated topology atomically into Kernel and GuestMemory.
    k.heap_mapped_units_ = heap_mapped_units;
    k.lazy_phys_mapped_units_ = lazy_phys_mapped_units;
    k.phys_next_unit_ = phys_next_unit;
    k.tls_pool_mapped_ = tls_pool_mapped;
    k.phys_free_count_ = phys_free_count;
    k.next_tmem_handle_ = next_tmem_handle;
    std::memcpy(k.tmem_entries_, tmem_entries.data(), sizeof(k.tmem_entries_));
    k.guest_total_mem_ = guest_total_mem;
    k.system_resource_size_ = system_resource_size;
    k.ro_next_va_ = ro_next_va;
    k.hw_alias_count_ = hw_alias_count;
    k.mem_regions_disjoint_ = mem_regions_disjoint;
    if (phys_free_count)
        std::memcpy(k.phys_free_units_, phys_free_units.data(), phys_free_count * sizeof(uint32_t));
    if (hw_alias_count)
        std::memcpy(k.hw_aliases_, hw_aliases.data(), hw_alias_count * sizeof(Kernel::HwAliasRange));
    k.ro_modules_ = std::move(ro_modules_buf);
    k.lazy_phys_ranges_ = std::move(lazy_phys_ranges_buf);
    k.lazy_phys_free_ = std::move(lazy_phys_free_buf);
    k.mem_regions_ = std::move(mem_regions_buf);
    k.mem_attr_spans_ = std::move(mem_attr_spans_buf);
    k.mem_perm_spans_ = std::move(mem_perm_spans_buf);
    k.mem_svc80_spans_ = std::move(mem_svc80_spans_buf);
    k.has_mem_meta_spans_.store(has_mem_meta_spans, std::memory_order_relaxed);

    for (auto& r : m.lazy_ranges_) r.size.store(0, std::memory_order_release);
    m.lazy_range_hi_.store(1, std::memory_order_release);
    m.lazy_ranges_gen_.fetch_add(1, std::memory_order_release);
    for (const auto& r : loaded_ranges) {
        if (r.heap)
            m.SetLazyFastmemRange(r.va, r.size, r.unit);
        else if (!a.Require(m.AddLazyFastmemRange(r.va, r.size, r.unit)))
            return false;
    }

    std::memset(k.tracked_unit_vas_, 0, Kernel::kTrackedTableSize * sizeof(uint64_t));
    std::memset(k.tracked_unit_ids_, 0, Kernel::kTrackedTableSize * sizeof(uint32_t));
    for (const auto& e : loaded_tracked) {
        k.tracked_unit_vas_[e.bucket] = e.va;
        k.tracked_unit_ids_[e.bucket] = e.id;
    }
    k.tracked_unit_count_ = tracked_count;

    s.Release(phys_free_count * sizeof(uint32_t) + lr.size() * sizeof(Memory::LazyRangeSnap) +
              count * sizeof(Range) + tracked_count * sizeof(TrackedEntry));
    return true;
}

// The guest and packer are parked. A slot becomes visible only once its
// compressed bytes or its complete on-disk run are ready.
void Ram::PublishCold(Memory& m, size_t u, uint32_t index) {
    auto& slot = m.packed_slots_[index];
    slot.idle_reserve = false;
    slot.state.store(1, std::memory_order_release);
    ++m.packed_units_;
    ++m.total_packed_units_;
    m.unit_table_[u].store((uint64_t(index) << Memory::kPhysShift) | uint64_t(UnitState::Packed),
                           std::memory_order_release);
}

bool Ram::FlushCold(Memory& m, Scratch& s) {
    if (!s.pending) return true;
    std::array<uint32_t, Scratch::kBatch> slots;
    size_t found = 0;
    for (size_t i = 0; i < Memory::kMaxPackedSlots && found < s.pending; ++i) {
        const auto index = m.packed_cursor_++ & (Memory::kMaxPackedSlots - 1);
        if (!m.packed_slots_[index].state.load(std::memory_order_acquire)) slots[found++] = uint32_t(index);
    }
    if (found < s.pending) return false;
    for (size_t first = 0; first < s.pending;) {
        size_t count = s.pending - first;
        // Fragmented storage must still work down to a single free block.
        auto block = m.AllocSwapRun(count);
        while (block == Memory::kFlexSlabMalloc && count > 1) {
            count /= 2;
            block = m.AllocSwapRun(count);
        }
        if (block == Memory::kFlexSlabMalloc) return false;
        if (!m.WriteSwapRun(block, s.units.data() + first, count, s.spill.data() + first * kUnitSize)) {
            for (size_t i = 0; i < count; ++i) m.FreeSwapBlock(uint16_t(block + i));
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            auto& slot = m.packed_slots_[slots[first + i]];
            slot.data = nullptr;
            slot.slab_idx = uint16_t(block + i);
            slot.size = Memory::kSwapSizeMarker;
            ++m.packed_swap_units_;
            ++m.live_uncomp_swap_units_;
            PublishCold(m, s.units[first + i], slots[first + i]);
        }
        first += count;
        ++s.writes;
    }
    s.pages_written += s.pending;
    s.pending = 0;
    return true;
}

bool Ram::Cold(Memory& m, size_t u, Scratch& s) {
    if (!m.packed_slots_ || m.GetUnitState(u) != UnitState::Unbacked) return false;
    uint32_t index = 0;
    for (unsigned i = 0;; ++i) {
        if (i == Memory::kMaxPackedSlots) return false;
        index = m.packed_cursor_++ & (Memory::kMaxPackedSlots - 1);
        if (!m.packed_slots_[index].state.load(std::memory_order_acquire)) break;
    }
    auto& slot = m.packed_slots_[index];
    slot.data = nullptr;
    slot.size = 0;
    slot.slab_idx = Memory::kFlexSlabMalloc;
    if (s.compressor) {
        const auto n =
            ZSTD_compressCCtx(s.compressor, s.zipped.data(), s.zipped.size(), s.data.data(), kUnitSize, 1);
        if (n && n <= PackedSlab::kMaxPayload) {
            const auto growth = m.packed_dm_bytes_.load(std::memory_order_relaxed) < s.packed_budget
                                    ? Memory::SlabGrowth::Reserve : Memory::SlabGrowth::FlexOnly;
            slot.data = m.FlexPackAlloc(u, s.zipped.data(), uint32_t(n), &slot.slab_idx, &s.available, growth);
            if (slot.data) {
                slot.size = uint32_t(n);
                m.packed_bytes_.fetch_add(slot.size);
                PublishCold(m, u, index);
                return true;
            }
        }
    }
    if (s.spill.empty()) {
        if (!s.Account(Scratch::kBatch * kUnitSize)) return false;
        s.spill.resize(Scratch::kBatch * kUnitSize);
    }
    std::memcpy(s.spill.data() + s.pending * kUnitSize, s.data.data(), kUnitSize);
    s.units[s.pending++] = u;
    return s.pending < Scratch::kBatch || FlushCold(m, s);
}

bool Ram::Units(Archive& a, Memory& m, Scratch& s) {
    if (!a.Tag(0x314d4152)) return false;
    const bool load = a.Reading();
    size_t idx = 0;
    constexpr uint32_t end = kTotalUnits;
    std::vector<uint8_t> zero(kUnitSize);
    if (load) {
        (void)sceKernelAvailableFlexibleMemorySize(&s.available);
        // Charge the entire remaining expanded stream (RAM, images and buffers)
        // before allowing any compressed overflow. Keep the normal reserve floor.
        uint64_t free = 0;
        const uint64_t remaining = a.Length() - a.Position();
        if (platform::MemoryAccount::QueryImageHeadroom(free) && free != UINT64_MAX && free > remaining)
            s.packed_budget = std::min<uint64_t>(64ull << 20, ColdReserve::SlabBudget(free - remaining));
    }
    uint32_t total_backed = 0;
    if (!load) {
        for (uint32_t u = 0; u < end; ++u) {
            if (m.GetUnitState(u) != UnitState::Unbacked) ++total_backed;
        }
        if (total_backed == 0u) total_backed = 1u;
    }
    uint32_t count = 0;
    uint32_t backed_seen = 0;
    const uint64_t scan_start = platform::NowNs();
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t report_ns = scan_start, copy_ns = 0, ui_ns = 0;
    const auto swap_start = m.residency_.read_ns.load(std::memory_order_relaxed);
#endif
    for (uint32_t cursor = 0; load || cursor < end;) {
        uint32_t u = cursor;
        if (load) {
            if (!a(u) || !a.Require(u >= cursor && u <= end)) return false;
            if (u == end) break;
        } else if (m.GetUnitState(u) == UnitState::Unbacked) {
            ++cursor;
            continue;
        } else {
            ++backed_seen;
        }
        while (idx < base_.size() && base_[idx].first < u) ++idx;
        const auto va = s.va[u];
        const bool fixed = idx < base_.size() && base_[idx].first == u;
        cursor = u + 1;
        auto* buf = s.data.data();
        uint16_t pins = 0;
        bool empty = false, cold = false;
        if (!load) {
            pins = m.pin_count_[u].load(std::memory_order_relaxed);
            const auto kind = m.GetUnitState(u);
            if (!fixed && !va && !pins) continue; // Returned physical allocation.
#ifndef MARIACHII_PUBLIC_BUILD
            const auto copy_start = platform::NowNs();
#endif
            if (!a.Require(Copy(m, u, va, buf), "Can’t read a guest memory page")) return false;
#ifndef MARIACHII_PUBLIC_BUILD
            copy_ns += platform::NowNs() - copy_start;
#endif
            if (!(count++ % 64)) {
                const auto now = platform::NowNs();
                const double seconds = (now - scan_start) / 1e9;
                const double mib = backed_seen * (kUnitSize / 1048576.);
                const double total_mib = total_backed * (kUnitSize / 1048576.);
                char label[96] = "Saving memory";
                if (seconds >= 1.)
                    std::snprintf(label, sizeof(label), "Saving memory · %.0f / %.0f MiB · %.1f MiB/s",
                                  mib, total_mib, mib / seconds);
                a.Step(label, backed_seen, total_backed);
#ifndef MARIACHII_PUBLIC_BUILD
                ui_ns += platform::NowNs() - now;
                if (now - report_ns >= 5'000'000'000ull) {
                    const auto swap_ns = m.residency_.read_ns.load(std::memory_order_relaxed) - swap_start;
                    platform::Log("state: scan=%.1f/%.1f MiB elapsed=%.1f s copy=%.0f ms (swap=%.0f ms) ui=%.0f ms",
                                  mib, total_mib, seconds, copy_ns / 1e6, swap_ns / 1e6, ui_ns / 1e6);
                    report_ns = now;
                }
#endif
            }
            if (fixed && !pins && Mark(buf) == base_[idx].second) continue;
            empty = std::memcmp(buf, zero.data(), kUnitSize) == 0;
            cold = kind == UnitState::Packed && !pins && !fixed && !empty && va;
            if (empty && !fixed && !pins) {
                Memory::LazyRangeSnap range{};
                if (m.FindLazyRangeForVa(va, kUnitSize, &range)) continue;
            }
            if (!a(u)) return false;
        }
        if (!a(pins, empty, cold) || (!empty && !a.Bytes(buf, kUnitSize))) return false;
        if (!load) continue;
        if (!(count++ % 64)) a.Step("Loading memory", a.Position(), a.Length());
        if (!a.Require(fixed || va || pins)) return false;
        if (empty) std::memset(buf, 0, kUnitSize);
        if (cold) {
            Memory::LazyRangeSnap range{};
            if (!a.Require(!fixed && va && !pins && !empty && m.FindLazyRangeForVa(va, kUnitSize, &range) &&
                               range.first_unit + (va - range.va) / kUnitSize == u && Cold(m, u, s),
                           "Not enough room to restore cold memory"))
                return false;
        } else {
            // The loader has already mapped code, stack and the main TLS.
            // Backing writes update their existing fastmem aliases as well.
            if (!a.Require(m.EnsureWarm(u, va), "Not enough memory to load this state")) return false;
            std::memcpy(m.BackingBase() + u * kUnitSize, buf, kUnitSize);
            m.pin_count_[u].store(pins, std::memory_order_release);
        }
    }
    if (!load) {
        uint32_t sentinel = end;
        return a(sentinel);
    }
    if (!a.Require(FlushCold(m, s), "Could not finish restoring cold memory")) return false;
#ifndef MARIACHII_PUBLIC_BUILD
    platform::Log("state: restored RAM pages=%u spill_pages=%zu spill_runs=%zu packed_dm_mib=%u",
                  count, s.pages_written, s.writes, unsigned(m.packed_dm_bytes_.load() >> 20));
#endif
    for (auto alias : s.aliases)
        if (!a.Require(m.IsUnitPinned(alias.unit) && m.MapFastmemUnit(alias.va, alias.unit))) return false;
    return true;
}

bool Ram::Transfer(Archive& a, Kernel& k) {
    auto* m = k.guest_mem_;
    if (!a.Require(m && digest_ && m->unit_table_ && m->pin_count_ && k.phys_free_units_ &&
                       k.tracked_unit_vas_ && k.tracked_unit_ids_ && (a.Reading() || k.Frozen()),
                   "Guest memory isn’t ready"))
        return false;
    if (!a.Reading()) a.SetFlags(a.Flags() | kSecRam);
    m->CancelPendingPrefetch();
    Gate guard{m->state_transfer_};
    if (m->pack_thread_running_) {
        guard.request.store(1, std::memory_order_release);
        auto start = platform::NowNs();
        while (guard.request.load(std::memory_order_acquire) != 2) {
            if (platform::NowNs() - start > 4000000000ull) return a.Require(false, "Memory is busy · try again");
            usleep(1000);
        }
    }
    Scratch scratch;
    return Topology(a, k, scratch) && Units(a, *m, scratch);
}
} // namespace mariachii::state

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit_internal.h"

#include <ps5platform/kernel.h>
#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#endif

namespace mariachii::cpu {
using namespace a64_jit_internal;

PcTraceEntry g_pc_trace[64]{};
std::atomic<uint64_t> g_pc_trace_idx{0};

namespace a64_jit_internal {
std::atomic<uint32_t> g_zero_preempt{0};

extern "C" uint32_t MariachiiCrc32(uint32_t crc, uint64_t val, uint32_t sz_and_c) {
    const uint32_t poly = (sz_and_c & 4u) ? 0x82F63B78u : 0xEDB88320u;
    const uint32_t nbytes = 1u << (sz_and_c & 3u);
    for (uint32_t b = 0; b < nbytes; ++b) {
        crc ^= static_cast<uint32_t>((val >> (b * 8)) & 0xFFu);
        for (int i = 0; i < 8; ++i) {
            crc = (crc & 1u) ? ((crc >> 1) ^ poly) : (crc >> 1);
        }
    }
    return crc;
}
} // namespace a64_jit_internal

A64Jit::~A64Jit() {
    Shutdown();
}

bool A64Jit::Init(uint8_t* fastmem_base, size_t cache_bytes, uint64_t max_code_va) {
    if (initialized_) {
        return true;
    }
    fastmem_base_ = fastmem_base;
    if (!jit_mem_.Init(cache_bytes)) {
        return false;
    }

    SetGuestCounterHz(kSwitch2CounterHz);
    leaves_.reset(new (std::nothrow) Leaf[kLeafCount]{});
    inlined_calls_.store(0, std::memory_order_relaxed);
    cntpct_base_ = __rdtsc();

    // Size the flat dispatch table to the loaded executable span (1M-entry / 4 MiB granularity,
    // +1M headroom) instead of eagerly reserving 256 MiB of PS5 Flexible Memory for every title.
    constexpr size_t kFlatTableMinEntries = 4u * 1024u * 1024u;
    size_t want_entries = kFlatTableMaxEntries;
    if (max_code_va > kFlatTableBase) {
        const uint64_t raw_entries = ((max_code_va - kFlatTableBase) + 3ull) >> 2;
        const uint64_t aligned = ((raw_entries + (1ull << 20)) & ~((1ull << 20) - 1ull));
        if (aligned <= kFlatTableMinEntries) want_entries = kFlatTableMinEntries;
        else if (aligned >= kFlatTableMaxEntries) want_entries = kFlatTableMaxEntries;
        else want_entries = static_cast<size_t>(aligned);
    }
    void* ft = mmap(nullptr, want_entries * sizeof(uint32_t), PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ft != MAP_FAILED) {
        flat_table_ = static_cast<uint32_t*>(ft);
        flat_table_entries_ = want_entries;
        flat_table_mmapped_ = true;
    } else {
        const size_t fb = std::min(want_entries, kFlatTableFallbackEntries);
        ft = mmap(nullptr, fb * sizeof(uint32_t), PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ft != MAP_FAILED) {
            flat_table_ = static_cast<uint32_t*>(ft);
            flat_table_entries_ = fb;
            flat_table_mmapped_ = true;
        } else {
            flat_table_ = static_cast<uint32_t*>(std::calloc(fb, sizeof(uint32_t)));
            flat_table_entries_ = flat_table_ ? fb : 0u;
            flat_table_mmapped_ = false;
        }
    }
    if (flat_table_ == nullptr) {
        platform::Log("a64_jit: FAIL | flat dispatch table alloc(%zu MiB) failed (low memory?)",
                      static_cast<size_t>(kFlatTableFallbackEntries * sizeof(uint32_t) / (1024 * 1024)));
        jit_mem_.Shutdown();
        return false;
    }
    std::memset(flat_table_chunk_dirty_, 0, sizeof(flat_table_chunk_dirty_));
    // Reserve Page 0 (4 KiB) exclusively for shared RIP-relative loop-safepoint flag
    // so code starts on Page 1+ (zero Zen 2 SMC cross-page penalty, 1-uop safepoints!).
    {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&compile_mutex_, &mattr) != 0) pthread_mutex_init(&compile_mutex_, nullptr);
        if (pthread_mutex_init(&reclaim_mtx_, &mattr) != 0) pthread_mutex_init(&reclaim_mtx_, nullptr);
        if (pthread_mutex_init(&tier2_q_mtx_, &mattr) != 0) pthread_mutex_init(&tier2_q_mtx_, nullptr);
        pthread_mutexattr_destroy(&mattr);
        pthread_cond_init(&tier2_q_cv_, nullptr);
    }
    JitSlice hdr = jit_mem_.Reserve(4096);
    if (hdr.rw != nullptr && hdr.rx != nullptr) {
        std::memset(hdr.rw, 0, 64);
        jit_mem_.Commit(hdr, 4096);
        preempt_mask_rw_ = reinterpret_cast<std::atomic<uint32_t>*>(hdr.rw);
        preempt_mask_rx_ = hdr.rx;
    }
    EmitTrampoline();
    EmitFastSvcStub();
    EmitDirtyStubs();
    EmitReadWatchStub();
    trampoline_end_offset_ = jit_mem_.UsedBytes();
    flat_table_hi_ = 0;
    for (auto& slot : core_active_) {
        slot.active.store(0u, std::memory_order_relaxed);
    }
    reclaim_requested_.store(false, std::memory_order_relaxed);
    jit_epoch_.store(0u, std::memory_order_relaxed);
    init_ns_ = platform::NowNs();
    last_reclaim_ns_ = 0;
    quiet_sample_ns_ = init_ns_;
    quiet_sample_compiles_ = 0;
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    pending_patches_.Init();
    tier1_branch_sites_.Init();
    tier1_entry_sites_.Init();
    tier2_regions_.clear();
    tier1_hits_ = std::make_unique<uint32_t[]>(8u * kTier1HitSlots);
    std::memset(tier1_hits_.get(), 0, 8u * kTier1HitSlots * sizeof(uint32_t));
    tier2_seen_enabled_.store(HOT_PARAM(jit_tier2_enable) != 0u, std::memory_order_relaxed);
    tier2_promotions_.store(0u, std::memory_order_relaxed);
    tier2_code_bytes_.store(0u, std::memory_order_relaxed);
    initialized_ = true;
    platform::Log("a64_jit: init OK (6-reg pinned + CMP/B.cond fusion + %zuM flat zero-collision dispatch) | trampoline=%p",
                  flat_table_entries_ >> 20, reinterpret_cast<void*>(trampoline_));
    return true;
}

void A64Jit::Shutdown() {
    StopTier2Worker();
    StopWarmup();
    plan_.reset();
    plan_path_.clear();
    pending_patches_.Shutdown();
    tier1_branch_sites_.Shutdown();
    tier1_entry_sites_.Shutdown();
#ifndef MARIACHII_PUBLIC_BUILD
    ClearWarmChunks();
    warmed_blocks_.store(0, std::memory_order_relaxed);
    warmed_blocks_executed_.store(0, std::memory_order_relaxed);
#endif
    tier2_regions_.clear();
    tier1_hits_.reset();
    tier2_code_bytes_.store(0u, std::memory_order_relaxed);
    shared_exits_ = {};
    leaves_.reset();
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    jit_mem_.Shutdown();
    if (flat_table_) {
        if (flat_table_mmapped_) {
            munmap(flat_table_, flat_table_entries_ * sizeof(uint32_t));
        } else {
            std::free(flat_table_);
        }
    }
    flat_table_ = nullptr;
    flat_table_entries_ = 0;
    flat_table_mmapped_ = false;
    preempt_mask_rw_ = nullptr;
    preempt_mask_rx_ = nullptr;
    trampoline_ = nullptr;
    fast_svc_stub_ = nullptr;
    read_watch_stub_ = nullptr;
    fast_svc_fn_.store(nullptr, std::memory_order_release);
    fast_svc_user_ = nullptr;
    initialized_ = false;
}

void A64Jit::InitState(CpuState& state, uint32_t core_id, uint64_t entry_pc, uint64_t sp) const {
    state = CpuState{};
    for (uint32_t i = 0; i < 16u; ++i) {
        state.rsb_guest[i] = ~0ull;
    }
    for (uint32_t i = 0; i < CpuState::kIcacheEntries; ++i) {
        state.icache[i] = {~0ull, 0ull};
    }
    state.pc = entry_pc;
    state.sp = sp;
    state.core_id = core_id;
    state.fastmem_base = fastmem_base_;
    state.dirty_pages = dirty_pages_;
    state.dirty_pages_ptr = reinterpret_cast<uint8_t* const*>(dirty_pages_ptr_);
    state.read_watch_table = read_watch_table_;
    state.read_watch_fn = read_watch_fn_;
    state.read_watch_ctx = read_watch_ctx_;
    SyncCounter(state);
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&g_zero_preempt);
    state.jit_epoch = jit_epoch_.load(std::memory_order_acquire);
}

void A64Jit::SetGuestCounterHz(uint64_t hz) {
    guest_counter_hz_ = (hz != 0) ? hz : kSwitch2CounterHz;
    const uint64_t tsc_freq = sceKernelGetTscFrequency();
    normal_cntpct_mul_ = tsc_freq != 0
                      ? static_cast<uint64_t>(
                            (static_cast<unsigned __int128>(guest_counter_hz_) << 32) / tsc_freq)
                      : (1ull << 32);
    cntpct_mul_.store(normal_cntpct_mul_, std::memory_order_relaxed);
}

void A64Jit::SyncCounter(CpuState& state) const {
    state.cntpct_base = cntpct_base_.load(std::memory_order_relaxed);
    state.cntpct_mul = cntpct_mul_.load(std::memory_order_relaxed);
}

uint64_t A64Jit::CurrentGuestTick() const {
    for (;;) {
        const auto epoch = counter_epoch_.load(std::memory_order_acquire);
        const uint64_t base = cntpct_base_.load(std::memory_order_relaxed);
        const uint64_t mul = cntpct_mul_.load(std::memory_order_relaxed);
        const uint64_t dt = __rdtsc() - base;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(epoch & 1) && counter_epoch_.load(std::memory_order_relaxed) == epoch)
            return mul ? static_cast<uint64_t>((static_cast<unsigned __int128>(dt) * mul) >> 32) : base;
    }
}

void A64Jit::FreezeCounter() {
    FreezeCounterAt(CurrentGuestTick());
}

void A64Jit::FreezeCounterAt(uint64_t tick) {
    counter_epoch_.fetch_add(1, std::memory_order_acq_rel);
    cntpct_mul_.store(0, std::memory_order_relaxed);
    cntpct_base_.store(tick, std::memory_order_relaxed);
    counter_epoch_.fetch_add(1, std::memory_order_release);
}

void A64Jit::ResumeCounter(uint64_t tick, unsigned multiplier) {
    const auto mul = normal_cntpct_mul_ * std::clamp(multiplier, 1u, 16u);
    if (!mul) return;
    // Round up when converting back to TSC cycles to prevent a backwards tick.
    const auto dt = static_cast<uint64_t>(((static_cast<unsigned __int128>(tick) << 32) + mul - 1) / mul);
    counter_epoch_.fetch_add(1, std::memory_order_acq_rel);
    cntpct_base_.store(__rdtsc() - dt, std::memory_order_relaxed);
    cntpct_mul_.store(mul, std::memory_order_relaxed);
    counter_epoch_.fetch_add(1, std::memory_order_release);
}

void A64Jit::EmitTrampoline() {
    // SysV ABI: rdi = CpuState*, rsi = rx_code
    JitSlice slice = jit_mem_.Reserve(640);
    X64Emitter e(slice.rw, slice.capacity);

    e.Push(RBX);
    e.Push(RBP);
    e.Push(R12);
    e.Push(R13);
    e.Push(R14);
    e.Push(R15);
    e.SubImm32(RSP, 8, true);

    e.Lea(R14, RDI, kJitStateBias, true);
    e.Mov(R10, RSI, true);
    e.Load64(R15, R14, kOffFastmem);
    e.Stmxcsr(R14, kOffHostMxcsr);
    e.Ldmxcsr(R14, kOffGuestMxcsr);

    // Load 8 pinned guest registers once on JIT entry
    e.Load64(RBX, R14, kOffX(0));
    e.Load64(RBP, R14, kOffX(1));
    e.Load64(R12, R14, kOffX(2));
    e.Load64(R13, R14, kOffX(3));
    e.Load64(R11, R14, kOffX(8));
    e.Load64(RSI, R14, kOffSp);
    e.Load64(RDI, R14, kOffX(29));
    EmitReloadPinnedV(e);

    // Save post-CallReg RSP and HW-RSB depth limit so BL/BLR/RET use Zen 2's hardware RAS
    // and any exit (SVC/SliceDone/UncompiledBranch) unwinds all nested frames in 1 instruction.
    e.Mov(RAX, RSP, true);
    e.SubImm32(RAX, 8, true);
    e.Store64(R14, kOffTrampolineRsp, RAX);
    e.SubImm32(RAX, kHwRsbMaxBytes, true);
    e.Store64(R14, kOffRspLimit, RAX);

    // Inline fast-dispatch loop: stays inside JIT across B/BL/RET/BR/BLR without spilling pinned regs!
    const size_t loop_off = e.Size();
    e.CallReg(R10);

    e.Load32(RAX, R14, kOffHalt);
    e.CmpImm32(RAX, static_cast<int32_t>(HaltReason::UncompiledBranch), false);
    const size_t j_exit1 = e.JccRel32Placeholder(CC_NE);

    e.Load64(RAX, R14, kOffPc);
    e.SubImm32(RAX, static_cast<int32_t>(kFlatTableBase), true);
    e.ShrImm(RAX, 2, true);
    e.CmpImm32(RAX, static_cast<int32_t>(flat_table_entries_), true);
    const size_t j_exit2 = e.JccRel32Placeholder(CC_AE);

    e.ShlImm(RAX, 2, true);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(flat_table_));
    e.LoadIndexed32(R10, RDX, RAX, 0);
    e.Test(R10, R10, false);
    const size_t j_exit3 = e.JccRel32Placeholder(CC_E);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(jit_mem_.RxBase()));
    e.Add(R10, RDX, true);
    e.JmpRel32To(loop_off);

    const size_t exit_off = e.Size();
    e.PatchRel32(j_exit1, exit_off);
    e.PatchRel32(j_exit2, exit_off);
    e.PatchRel32(j_exit3, exit_off);

    // Store 8 pinned guest registers back on JIT exit
    e.Store64(R14, kOffX(0), RBX);
    e.Store64(R14, kOffX(1), RBP);
    e.Store64(R14, kOffX(2), R12);
    e.Store64(R14, kOffX(3), R13);
    e.Store64(R14, kOffX(8), R11);
    e.Store64(R14, kOffSp, RSI);
    e.Store64(R14, kOffX(29), RDI);
    EmitFlushPinnedV(e);
    EmitFoldMxcsrToFpsr(e, RAX, RCX);
    e.Ldmxcsr(R14, kOffHostMxcsr);

    e.AddImm32(RSP, 8, true);
    e.Pop(R15);
    e.Pop(R14);
    e.Pop(R13);
    e.Pop(R12);
    e.Pop(RBP);
    e.Pop(RBX);
    e.Ret();

    jit_mem_.Commit(slice, e.Size());
    trampoline_ = reinterpret_cast<TrampolineFn>(slice.rx);
}

void A64Jit::EmitFastSvcStub() {
    static_assert(sizeof(std::atomic<FastSvcFn>) == sizeof(void*), "atomic<FastSvcFn> must be 64-bit");
    // Entry from JIT CallRel32Imm: [R14 + kOffPc] == pc + 4, ECX == svc_num, RSP % 16 == 0.
    // Performs 0 stack pushes so RSP stays 16-byte aligned for SysV AMD64 CallReg(RAX), and
    // returns via RET on handled=true so all nested Zen 2 HW RAS frames remain intact.
    JitSlice slice = jit_mem_.Reserve(640);
    X64Emitter e(slice.rw, slice.capacity);

    e.Store32(R14, kOffSvc, RCX);
    ReadNzcv(e);
    e.Store32(R14, kOffNzcv, RAX);

    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&fast_svc_fn_));
    e.Load64(RAX, RAX, 0);
    e.Test(RAX, RAX, true);
    const size_t j_null = e.JccRel32Placeholder(CC_E);

    // Flush all 8 pinned GPRs (RBX..RDI + R9 inside EmitFlushPinnedV) + 10 pinned XMMs.
    e.Store64(R14, kOffX(0), RBX);
    e.Store64(R14, kOffX(1), RBP);
    e.Store64(R14, kOffX(2), R12);
    e.Store64(R14, kOffX(3), R13);
    e.Store64(R14, kOffX(8), R11);
    e.Store64(R14, kOffSp, RSI);
    e.Store64(R14, kOffX(29), RDI);
    EmitFlushPinnedV(e); // does not clobber RAX or RCX
    EmitFoldMxcsrToFpsr(e, R10, RDX);
    e.Ldmxcsr(R14, kOffHostMxcsr);

    // SysV AMD64 call: bool fast_svc_fn(RDI=CpuState*, ESI=svc_num, RDX=user)
    EmitStateArg(e);
    e.Mov(RSI, RCX, false);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(&fast_svc_user_));
    e.Load64(RDX, RDX, 0);
    e.CallReg(RAX);
    e.Ldmxcsr(R14, kOffGuestMxcsr);
    e.Movzx8To32(R10, RAX);
    e.Load32(RAX, R14, kOffNzcv);
    WriteNzcv(e);

    // Unconditionally reload ALL pinned GPRs + XMMs BEFORE branching so slow exit's
    // trampoline flush writes intact architectural state back to CpuState.
    e.Load64(RBX, R14, kOffX(0));
    e.Load64(RBP, R14, kOffX(1));
    e.Load64(R12, R14, kOffX(2));
    e.Load64(R13, R14, kOffX(3));
    e.Load64(R11, R14, kOffX(8));
    e.Load64(RSI, R14, kOffSp);
    e.Load64(RDI, R14, kOffX(29));
    EmitReloadPinnedV(e); // does not clobber R10

    e.Test(R10, R10, false);
    const size_t j_slow = e.JccRel8Placeholder(CC_E);
    e.Ret();

    const size_t slow_off = e.Size();
    e.PatchRel32(j_null, slow_off);
    e.PatchRel8(j_slow, slow_off);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(HaltReason::Svc));
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();

    jit_mem_.Commit(slice, e.Size());
    fast_svc_stub_ = slice.rx;
}

void A64Jit::EmitDirtyStubs() {
    // All regions share the exact same short-store checks. Keep these with
    // the trampoline so that even an epoch reset leaves each target valid.
    std::memset(dirty_stubs_, 0, sizeof(dirty_stubs_));
    JitSlice slice = jit_mem_.Reserve(2u * kDirtyStubLimit * 128u);
    if (!slice.rw || !slice.rx) return;
    X64Emitter e(slice.rw, slice.capacity);
    for (uint8_t mode = 1u; mode <= 2u; ++mode) {
        for (uint32_t width = 1; width <= kDirtyStubLimit; ++width) {
            while (!e.Overflowed() && (e.Size() & 15u)) e.Emit8(0x90);
            dirty_stubs_[mode - 1u][width] = slice.rx + e.Size();
            // R8 holds the first guest byte. Only R8, R10 and flags change.
            EmitMarkDirtyPage(e, mode, R8, 0, width);
            e.Ret();
        }
    }
    if (e.Overflowed()) {
        std::memset(dirty_stubs_, 0, sizeof(dirty_stubs_));
        return;
    }
    jit_mem_.Commit(slice, e.Size());
}

void A64Jit::EmitReadWatchStub() {
    // Shared cold stub invoked via CallRel32Imm when a non-stack guest load hits a 1 KiB
    // watched SSBO bloom entry. Entry: R8 = exact 64-bit guest cpu_va, RSP % 16 == 0 or 8
    // (odd HW-RSB BL nesting depth shifts RSP by 8 bytes, so align dynamically via RBP).
    // Preserves all live guest GPRs (RBX, RBP, R12..R15 callee-saved; RCX, RDX, RSI, RDI,
    // R11, RAX pushed; R9 + XMM6..XMM15 flushed to CpuState). Clobbers only R8, R10, EFLAGS.
    read_watch_stub_ = nullptr;
    JitSlice slice = jit_mem_.Reserve(512);
    if (!slice.rw || !slice.rx) return;
    X64Emitter e(slice.rw, slice.capacity);

    e.Push(RBP);
    e.Mov(RBP, RSP, true);
    e.AndImm32(RSP, -16, true);
    e.Push(RCX);
    e.Push(RDX);
    e.Push(RSI);
    e.Push(RDI);
    e.Push(R11);
    e.Push(RAX);
    EmitFlushPinnedV(e);
    e.SubImm32(RSP, 16, true);
    e.Stmxcsr(RSP, 0);
    e.Ldmxcsr(R14, kOffHostMxcsr);

    e.Load64(RAX, R14, kOffReadWatchFn);
    e.Test(RAX, RAX, true);
    const size_t j_null = e.JccRel8Placeholder(CC_E);
    e.Mov(RDI, R8, true);
    e.Load64(RSI, R14, kOffReadWatchCtx);
    e.CallReg(RAX);
    e.PatchRel8(j_null, e.Size());

    e.Ldmxcsr(RSP, 0);
    e.AddImm32(RSP, 16, true);
    EmitReloadPinnedV(e);
    e.Pop(RAX);
    e.Pop(R11);
    e.Pop(RDI);
    e.Pop(RSI);
    e.Pop(RDX);
    e.Pop(RCX);
    e.Mov(RSP, RBP, true);
    e.Pop(RBP);
    e.Ret();

    if (e.Overflowed()) return;
    jit_mem_.Commit(slice, e.Size());
    read_watch_stub_ = slice.rx;
}

HaltReason A64Jit::RunUntilHalt(CpuState& state) {
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t prev_block_pc = 0ull;
    uint64_t recent_pcs[4]{};
    uint32_t recent_idx = 0u;
#endif
    uint64_t reclaim_retry_pc = ~0ull;
    for (;;) {
        if (state.pc == 0 || (state.pc & 3ull) != 0 || state.pc < 0x08000000ull || state.pc >= 0x100000000ull) {
#ifndef MARIACHII_PUBLIC_BUILD
            constexpr uint64_t kGuestCodeStart = 0x08000000ull;
            constexpr uint64_t kGuestCodeEnd = 0x100000000ull;
            const uint64_t pc_rol8 = (state.pc << 8u) | (state.pc >> 56u);
            auto can_read_guest = [this](uint64_t gva, size_t len, uint64_t limit) -> bool {
                if (fastmem_base_ == nullptr || len == 0u || gva >= limit || len > limit - gva) {
                    return false;
                }
                uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
                const uintptr_t end_req = cur + len;
                if (end_req < cur) return false;
                while (cur < end_req) {
                    void* seg_start = nullptr;
                    void* seg_end = nullptr;
                    uint32_t prot = 0;
                    if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0 ||
                        (prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
                        return false;
                    }
                    const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                    if (se <= cur) return false;
                    cur = se;
                }
                return true;
            };
            auto dump_insns = [&](const char* label, uint64_t center) {
                if (center < kGuestCodeStart || center >= kGuestCodeEnd || (center & 3ull) != 0ull) {
                    platform::Log("a64_jit: %s insns @0x%llx: <out-of-range/unaligned>",
                                  label, static_cast<unsigned long long>(center));
                    return;
                }
                // Dump 16 instruction words spanning [center - 32, center + 28] safely word-by-word.
                char buf_lo[128]{};
                char buf_hi[128]{};
                int pos_lo = 0;
                int pos_hi = 0;
                for (uint32_t k = 0; k < 16u; ++k) {
                    const uint64_t back = (k < 8u) ? static_cast<uint64_t>(8u - k) * 4ull : 0ull;
                    const uint64_t fwd = (k >= 8u) ? static_cast<uint64_t>(k - 8u) * 4ull : 0ull;
                    const bool valid_addr = (k < 8u) ? (center >= back) : (center <= UINT64_MAX - fwd);
                    const uint64_t waddr = (k < 8u) ? (center - back) : (center + fwd);
                    char* dst = (k < 8u) ? buf_lo : buf_hi;
                    int& pos = (k < 8u) ? pos_lo : pos_hi;
                    const size_t rem = (k < 8u) ? (sizeof(buf_lo) - static_cast<size_t>(pos))
                                                : (sizeof(buf_hi) - static_cast<size_t>(pos));
                    if (rem == 0u) continue;
                    int n = 0;
                    if (valid_addr && waddr >= kGuestCodeStart && can_read_guest(waddr, 4u, kGuestCodeEnd)) {
                        uint32_t word = 0u;
                        std::memcpy(&word, fastmem_base_ + waddr, sizeof(word));
                        n = std::snprintf(dst + pos, rem, "%s%08x", (pos > 0) ? " " : "", word);
                    } else {
                        n = std::snprintf(dst + pos, rem, "%s????????", (pos > 0) ? " " : "");
                    }
                    if (n > 0) pos += (static_cast<size_t>(n) < rem) ? n : static_cast<int>(rem - 1u);
                }
                platform::Log("a64_jit: %s@0x%llx [-32..-4]:  %s",
                              label, static_cast<unsigned long long>(center), buf_lo);
                platform::Log("a64_jit: %s@0x%llx [+0..+28]:  %s",
                              label, static_cast<unsigned long long>(center), buf_hi);
            };
            platform::Log("a64_jit: BAD PC=0x%llx (rol8=0x%llx) prev_block_pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx core=%u",
                          static_cast<unsigned long long>(state.pc),
                          static_cast<unsigned long long>(pc_rol8),
                          static_cast<unsigned long long>(prev_block_pc),
                          static_cast<unsigned long long>(state.x[30]),
                          static_cast<unsigned long long>(state.sp),
                          static_cast<unsigned long long>(state.x[29]), state.core_id);
            platform::Log("a64_jit: recent_pcs[old..new]: 0x%llx -> 0x%llx -> 0x%llx -> 0x%llx (entries=%u)",
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 0u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 1u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 2u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 3u) & 3u]),
                          recent_idx);
            platform::Log("a64_jit: x0..x5:   %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[0]),
                          static_cast<unsigned long long>(state.x[1]),
                          static_cast<unsigned long long>(state.x[2]),
                          static_cast<unsigned long long>(state.x[3]),
                          static_cast<unsigned long long>(state.x[4]),
                          static_cast<unsigned long long>(state.x[5]));
            platform::Log("a64_jit: x6..x11:  %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[6]),
                          static_cast<unsigned long long>(state.x[7]),
                          static_cast<unsigned long long>(state.x[8]),
                          static_cast<unsigned long long>(state.x[9]),
                          static_cast<unsigned long long>(state.x[10]),
                          static_cast<unsigned long long>(state.x[11]));
            platform::Log("a64_jit: x12..x17: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[12]),
                          static_cast<unsigned long long>(state.x[13]),
                          static_cast<unsigned long long>(state.x[14]),
                          static_cast<unsigned long long>(state.x[15]),
                          static_cast<unsigned long long>(state.x[16]),
                          static_cast<unsigned long long>(state.x[17]));
            platform::Log("a64_jit: x19..x24: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[19]),
                          static_cast<unsigned long long>(state.x[20]),
                          static_cast<unsigned long long>(state.x[21]),
                          static_cast<unsigned long long>(state.x[22]),
                          static_cast<unsigned long long>(state.x[23]),
                          static_cast<unsigned long long>(state.x[24]));
            platform::Log("a64_jit: x25..x30: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[25]),
                          static_cast<unsigned long long>(state.x[26]),
                          static_cast<unsigned long long>(state.x[27]),
                          static_cast<unsigned long long>(state.x[28]),
                          static_cast<unsigned long long>(state.x[29]),
                          static_cast<unsigned long long>(state.x[30]));
            const uint32_t ridx = state.rsb_idx;
            platform::Log("a64_jit: rsb[top..top-7] (idx=%u): %llx %llx %llx %llx | %llx %llx %llx %llx",
                          ridx,
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 1u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 2u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 3u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 4u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 5u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 6u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 7u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 8u) & 15u]));
            dump_insns("prev_block", prev_block_pc);
            if (state.x[30] != prev_block_pc) {
                dump_insns("lr", state.x[30]);
            }
            uint64_t fp = state.x[29];
            for (int f = 0; f < 16 && fp >= 0x10000000ull && fp < 0x2000000000ull && (fp & 7ull) == 0; ++f) {
                if (!can_read_guest(fp, 16u, 0x2000000000ull)) {
                    break;
                }
                uint64_t next_fp = 0, next_lr = 0;
                std::memcpy(&next_fp, fastmem_base_ + fp, 8);
                std::memcpy(&next_lr, fastmem_base_ + fp + 8, 8);
                platform::Log("a64_jit:   bt[%d] lr=0x%llx fp=0x%llx",
                              f, static_cast<unsigned long long>(next_lr), static_cast<unsigned long long>(next_fp));
                if (next_fp <= fp || next_fp - fp > 0x100000ull) break;
                fp = next_fp;
            }
            const size_t mw = platform::mcrash::CaptureCpuFault(
                platform::mcrash::FaultKind::BadPc, state, 0u, state.pc, prev_block_pc);
            if (mw > 0u) {
                platform::Log("mcrash: wrote %s (%zu bytes) on BAD PC=0x%llx",
                              platform::mcrash::OutputPath(), mw, static_cast<unsigned long long>(state.pc));
            }
#endif
            state.halt_reason = static_cast<uint32_t>(state.pc == 0 ? HaltReason::Return : HaltReason::InvalidInsn);
            return static_cast<HaltReason>(state.halt_reason);
        }
        while (reclaim_requested_.load(std::memory_order_acquire)) {
            usleep(200);
        }
        auto& active_slot = core_active_[state.core_id & 7u].active;
        active_slot.fetch_add(1u, std::memory_order_seq_cst);
        if (reclaim_requested_.load(std::memory_order_seq_cst)) {
            active_slot.fetch_sub(1u, std::memory_order_acq_rel);
            continue;
        }
        const uint32_t cur_epoch = jit_epoch_.load(std::memory_order_acquire);
        if (state.jit_epoch != cur_epoch) {
            for (uint32_t i = 0; i < 16u; ++i) state.rsb_guest[i] = ~0ull;
            for (uint32_t i = 0; i < CpuState::kIcacheEntries; ++i) state.icache[i] = {~0ull, 0ull};
            state.jit_epoch = cur_epoch;
        }
        void* code = nullptr;
        if (HOT_PARAM(jit_tier2_enable) != 0u || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit)) {
            if (!tier2_seen_enabled_.load(std::memory_order_relaxed)) {
                tier2_seen_enabled_.store(true, std::memory_order_release);
            }
            code = MaybePromoteTier2(state.pc, state.core_id);
        }
        if (code == nullptr) {
            code = GetOrCompile(state.pc);
        }
        if (code == nullptr) {
            active_slot.fetch_sub(1u, std::memory_order_acq_rel);
            if (jit_mem_.IsLazyVrange() && reclaim_retry_pc != state.pc) {
                reclaim_retry_pc = state.pc;
                const size_t freed = ReclaimColdCacheNow(600);
                if (freed > 0u || jit_mem_.UsedBytes() < (128ull << 20)) {
                    continue;
                }
            }
            state.halt_reason = static_cast<uint32_t>(HaltReason::InvalidInsn);
            return HaltReason::InvalidInsn;
        }
#ifndef MARIACHII_PUBLIC_BUILD
        prev_block_pc = state.pc;
        recent_pcs[recent_idx & 3u] = state.pc;
        ++recent_idx;
        platform::mcrash::RecordCorePc(state.core_id, state.pc);
#endif
        state.halt_reason = static_cast<uint32_t>(HaltReason::None);
        state.jit_flags = PackJitFlags(state.nzcv);
        trampoline_(&state, code);
        state.nzcv = GuestFlags(state.jit_flags);
        active_slot.fetch_sub(1u, std::memory_order_acq_rel);
        const auto reason = static_cast<HaltReason>(state.halt_reason);
        if (fpcr_reclaim_pending_.exchange(false, std::memory_order_acq_rel)) {
            ReclaimColdCacheNow(600);
            if (reason == HaltReason::SliceDone) continue;
        }
        if (reason == HaltReason::SliceDone && reclaim_requested_.load(std::memory_order_acquire)) {
            continue;
        }
        if (reason != HaltReason::UncompiledBranch) {
            if (reason == HaltReason::InvalidInsn) {
#ifdef MARIACHII_PUBLIC_BUILD
                platform::Log("a64_jit: unsupported guest instruction");
#else
                auto can_read_mapped = [this](uint64_t gva, size_t len, uint64_t limit) -> bool {
                    if (fastmem_base_ == nullptr || len == 0u || gva >= limit || len > limit - gva) {
                        return false;
                    }
                    uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
                    const uintptr_t end_req = cur + len;
                    if (end_req < cur) return false;
                    while (cur < end_req) {
                        void* seg_start = nullptr;
                        void* seg_end = nullptr;
                        uint32_t prot = 0;
                        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0 ||
                            (prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
                            return false;
                        }
                        const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                        if (se <= cur) return false;
                        cur = se;
                    }
                    return true;
                };
                uint32_t bad_insn = 0u;
                const bool pc_mapped = ((state.pc & 3ull) == 0ull && can_read_mapped(state.pc, 4u, 0x4000000000ull));
                if (pc_mapped) {
                    std::memcpy(&bad_insn, fastmem_base_ + state.pc, sizeof(bad_insn));
                }
                auto probe_str = [&](uint64_t addr, char* out, size_t max_chars) -> size_t {
                    size_t len = 0u;
                    if (addr < 0x100000ull || addr >= 0x4000000000ull) {
                        out[0] = '\0';
                        return 0u;
                    }
                    const uint64_t max_probe = std::min<uint64_t>(max_chars, 0x4000000000ull - addr);
                    for (uint64_t i = 0u; i < max_probe; ++i) {
                        if ((i == 0u || ((addr + i) & 0xFFFull) == 0ull) &&
                            !can_read_mapped(addr + i, 1u, 0x4000000000ull)) {
                            break;
                        }
                        const unsigned char ch = static_cast<unsigned char>(fastmem_base_[addr + i]);
                        if (ch == 0u) break;
                        if (ch >= 0x20u && ch <= 0x7Eu) {
                            out[len++] = (ch == '"') ? '\'' : static_cast<char>(ch);
                        } else if (ch == '\n' || ch == '\r' || ch == '\t') {
                            out[len++] = ' ';
                        } else {
                            if (i == 0u) len = 0u;
                            break;
                        }
                    }
                    out[len] = '\0';
                    return len;
                };
                char x0_str[97]{};
                char x1_str[97]{};
                const uint64_t x0 = state.x[0];
                const uint64_t x1 = state.x[1];
                const size_t x0_len = probe_str(x0, x0_str, 96u);
                const size_t x1_len = probe_str(x1, x1_str, 96u);
                const bool x0_mapped = (x0 >= 0x100000ull && x0 <= 0x4000000000ull - 32ull &&
                                        can_read_mapped(x0, 32u, 0x4000000000ull));
                char x0_hex[96]{};
                if (x0_mapped) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    size_t p = 0u;
                    for (uint32_t i = 0u; i < 32u && p + 3u < sizeof(x0_hex); ++i) {
                        const uint8_t b = static_cast<uint8_t>(fastmem_base_[x0 + i]);
                        x0_hex[p++] = kHex[b >> 4];
                        x0_hex[p++] = kHex[b & 0xFu];
                        if ((i & 3u) == 3u && i + 1u < 32u) x0_hex[p++] = ' ';
                    }
                    x0_hex[p] = '\0';
                }
                platform::Log("a64_jit: unhandled insn 0x%08x (pc_mapped=%u) at pc=0x%llx lr=0x%llx x0=0x%llx(mapped=%u) x1=0x%llx",
                              bad_insn, pc_mapped ? 1u : 0u,
                              static_cast<unsigned long long>(state.pc),
                              static_cast<unsigned long long>(state.x[30]),
                              static_cast<unsigned long long>(x0), x0_mapped ? 1u : 0u,
                              static_cast<unsigned long long>(x1));
                {
                    const size_t mw = platform::mcrash::CaptureCpuFault(
                        platform::mcrash::FaultKind::InvalidInsn, state, 0u, state.pc, bad_insn);
                    if (mw > 0u) {
                        platform::Log("mcrash: wrote %s (%zu bytes) on InvalidInsn=0x%08x at pc=0x%llx",
                                      platform::mcrash::OutputPath(), mw, bad_insn,
                                      static_cast<unsigned long long>(state.pc));
                    }
                }
                if (x0_mapped) {
                    platform::Log("a64_jit:   x0[0..31]: %s", x0_hex);
                }
                if (x0_len >= 2u) {
                    platform::Log("a64_jit:   x0_str=\"%s\"", x0_str);
                }
                if (x1_len >= 2u) {
                    platform::Log("a64_jit:   x1_str=\"%s\"", x1_str);
                }
                // For UDF #imm16 traps (e.g. runtime assertions), dump up to 96 printable ASCII chars
                // and 16 hex bytes at x0 even when fewer than 32 bytes are mapped or byte 0 is non-ASCII.
                if (pc_mapped && (bad_insn & 0xffff0000u) == 0u &&
                    x0 >= 0x100000ull && x0 < 0x4000000000ull &&
                    can_read_mapped(x0, 1u, 0x4000000000ull)) {
                    const uint64_t udf_max = std::min<uint64_t>(96u, 0x4000000000ull - x0);
                    char udf_str[97]{};
                    char udf_hex[52]{};
                    static constexpr char kHex[] = "0123456789abcdef";
                    size_t hp = 0u;
                    size_t sp = 0u;
                    for (uint64_t i = 0u; i < udf_max; ++i) {
                        if (i > 0u && ((x0 + i) & 0xFFFull) == 0ull &&
                            !can_read_mapped(x0 + i, 1u, 0x4000000000ull)) {
                            break;
                        }
                        const unsigned char ch = static_cast<unsigned char>(fastmem_base_[x0 + i]);
                        if (i < 16u && hp + 3u < sizeof(udf_hex)) {
                            udf_hex[hp++] = kHex[ch >> 4];
                            udf_hex[hp++] = kHex[ch & 0xFu];
                            if ((i & 3u) == 3u && i + 1u < 16u) udf_hex[hp++] = ' ';
                        }
                        if (ch == 0u && sp > 0u) break;
                        udf_str[sp++] = (ch >= 0x20u && ch <= 0x7Eu)
                                            ? ((ch == '"') ? '\'' : static_cast<char>(ch))
                                            : '.';
                    }
                    udf_hex[hp] = '\0';
                    udf_str[sp] = '\0';
                    if (hp > 0u) {
                        platform::Log("a64_jit:   udf=0x%04x x0_hex16=%s x0_ascii=\"%s\"",
                                      bad_insn & 0xFFFFu, udf_hex, udf_str);
                    }
                }
#endif
            }
            return reason;
        }
    }
}

size_t A64Jit::ReclaimColdCacheNow(int restore_prio) {
    if (!initialized_ || preempt_mask_rw_ == nullptr || trampoline_end_offset_ == 0u) return 0u;
    pthread_mutex_lock(&reclaim_mtx_);
#ifndef MARIACHII_HOST_BUILD
    // Temporarily lift caller priority above guest cores (600) while staying below GPU (384)
    // so runnable guest threads cannot starve the clear and decommit.
    scePthreadSetprio(pthread_self(), 595);
#else
    (void)restore_prio;
#endif
    reclaim_requested_.store(true, std::memory_order_seq_cst);
    preempt_mask_rw_->fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    g_zero_preempt.fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    for (auto* p : core_preempt_ptrs_) {
        if (p != nullptr) p->fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    }

    const uint64_t t0 = platform::NowNs();
    bool quiesced = false;
    while (platform::NowNs() - t0 < 50'000'000ull) {
        if (!AnyJitCoreActive()) {
            quiesced = true;
            break;
        }
        usleep(50);
    }

    size_t freed = 0u;
    uint32_t new_epoch = jit_epoch_.load(std::memory_order_relaxed);
    if (quiesced) {
        pthread_mutex_lock(&compile_mutex_);
        if (!AnyJitCoreActive()) {
            if (flat_table_ != nullptr && flat_table_hi_ > 0u) {
                const size_t chunk_entries = size_t{1} << kFlatChunkShift;
                for (size_t c = 0; c < kFlatChunkCount; ++c) {
                    if (!flat_table_chunk_dirty_[c]) continue;
                    const size_t off = c << kFlatChunkShift;
                    if (off < flat_table_entries_) {
                        const size_t n = (flat_table_entries_ - off < chunk_entries)
                                             ? (flat_table_entries_ - off)
                                             : chunk_entries;
                        std::memset(flat_table_ + off, 0, n * sizeof(uint32_t));
                    }
                    flat_table_chunk_dirty_[c] = 0u;
                }
                flat_table_hi_ = 0u;
            }
            pending_patches_.Clear();
            tier1_branch_sites_.Clear();
            tier1_entry_sites_.Clear();
#ifndef MARIACHII_PUBLIC_BUILD
            ClearWarmChunks();
#endif
            tier2_regions_.clear();
            if (tier1_hits_) std::memset(tier1_hits_.get(), 0, 8u * kTier1HitSlots * sizeof(uint32_t));
            tier2_code_bytes_.store(0u, std::memory_order_relaxed);
            shared_exits_ = {};
            if (leaves_) std::memset(leaves_.get(), 0, kLeafCount * sizeof(Leaf));
            std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
            freed = jit_mem_.ResetAndDecommitAfterFirstChunk(trampoline_end_offset_);
            new_epoch = jit_epoch_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        }
        pthread_mutex_unlock(&compile_mutex_);
    }

    for (auto* p : core_preempt_ptrs_) {
        if (p != nullptr) p->fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    }
    g_zero_preempt.fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    preempt_mask_rw_->fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    reclaim_requested_.store(false, std::memory_order_seq_cst);
#ifndef MARIACHII_HOST_BUILD
    scePthreadSetprio(pthread_self(), restore_prio);
#endif
    if (freed > 0u) {
        const uint64_t finished = platform::NowNs();
        // The monitor owns the quiet-window samples. An allocation failure can
        // also enter this function on a guest core.
        last_reclaim_ns_.store(finished, std::memory_order_release);
        platform::Log("a64_jit: reclaimed %.1f MiB cold JIT cache (epoch=%u, quiesce=%.2f ms)",
                      static_cast<double>(freed) / (1024.0 * 1024.0), new_epoch,
                      static_cast<double>(finished - t0) / 1e6);
    }
    pthread_mutex_unlock(&reclaim_mtx_);
    return freed;
}

size_t A64Jit::InvalidateCache(uint32_t scope) {
    if (!initialized_) return 0u;
    const char* scope_name = (scope == 1u) ? "tier2" : "all";
    if (scope == 1u) {
        size_t reverted_bytes = 0u;
        pthread_mutex_lock(&compile_mutex_);
        std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
        if (tier1_hits_) {
            std::memset(tier1_hits_.get(), 0, 8u * kTier1HitSlots * sizeof(uint32_t));
        }
        for (const auto& kv : tier2_regions_) {
            const Tier2Record& rec = kv.second;
            reverted_bytes += rec.code_bytes;
            if (rec.tier1_entry.rw_disp != nullptr) {
                __atomic_store_n(rec.tier1_entry.rw_disp, 0, __ATOMIC_RELEASE);
                tier1_entry_sites_.GetOrInsert(rec.flat_idx) = rec.tier1_entry;
            }
            const uint8_t* revert_rx = rec.tier1_rx;
            uint32_t revert_off = rec.tier1_off;
            if (revert_rx == nullptr && !rec.patched_sites.empty()) {
                Tier2BuildMeta t1_meta;
                if (void* t1 = CompileRegionImpl(rec.entry_pc, 256u, /*is_tier2=*/false, &t1_meta)) {
                    revert_rx = static_cast<const uint8_t*>(t1);
                    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
                    const uintptr_t rel_off = reinterpret_cast<uintptr_t>(t1) - rx_base;
                    if (rel_off > 0u && rel_off <= UINT32_MAX) {
                        revert_off = static_cast<uint32_t>(rel_off);
                        if (t1_meta.entry_site.rw_disp != nullptr) {
                            tier1_entry_sites_.GetOrInsert(rec.flat_idx) = t1_meta.entry_site;
                        }
                    }
                }
            }
            if (revert_rx != nullptr) {
                for (const auto& ps : rec.patched_sites) {
                    if (ps.rw_disp != nullptr && ps.rx_next_rip != nullptr) {
                        const int64_t rel = reinterpret_cast<intptr_t>(revert_rx) -
                                            reinterpret_cast<intptr_t>(ps.rx_next_rip);
                        if (rel >= INT32_MIN && rel <= INT32_MAX) {
                            __atomic_store_n(ps.rw_disp, static_cast<int32_t>(rel), __ATOMIC_RELEASE);
                        }
                    }
                }
            }
            if (rec.in_flat && flat_table_ != nullptr) {
                __atomic_store_n(&flat_table_[rec.flat_idx], revert_off, __ATOMIC_RELEASE);
            } else if (revert_rx != nullptr) {
                jit_mem_.Publish(rec.entry_pc, const_cast<uint8_t*>(revert_rx), /*overwrite=*/true);
            }
        }
        tier2_regions_.clear();
        tier2_code_bytes_.store(0u, std::memory_order_relaxed);
        const uint32_t epoch = jit_epoch_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        pthread_mutex_unlock(&compile_mutex_);
        platform::Log("a64_jit: hot_jit_invalidate scope=%s epoch=%u reverted=%.1f KiB (Tier-1 preserved)",
                      scope_name, epoch, static_cast<double>(reverted_bytes) / 1024.0);
        return reverted_bytes;
    }
    pthread_mutex_lock(&compile_mutex_);
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    pthread_mutex_unlock(&compile_mutex_);
    const size_t freed = ReclaimColdCacheNow(595);
    const uint32_t epoch = jit_epoch_.load(std::memory_order_acquire);
    platform::Log("a64_jit: hot_jit_invalidate scope=%s epoch=%u freed=%.1f MiB",
                  scope_name, epoch, static_cast<double>(freed) / (1024.0 * 1024.0));
    return freed;
}

size_t A64Jit::MaybeReclaimColdCache(uint64_t dm_free_bytes, bool on_scene_transition) {
    if (!initialized_ || !jit_mem_.IsLazyVrange()) return 0u;
    const uint64_t now_ns = platform::NowNs();
    const uint64_t cur_comp = compiles_.load(std::memory_order_relaxed);
    const size_t committed = jit_mem_.CommittedBytes();
    const uint64_t last = last_reclaim_ns_.load(std::memory_order_acquire);
    uint64_t high_mib = HOT_PARAM(jit_reclaim_high_mib);
    const uint64_t low_mib = HOT_PARAM(jit_reclaim_low_mib);
    bool hot_ok = false;
    uint32_t hot_high_mib = 0u;
    MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::JitTier2Emit, hot::HotJitOps,
                               hot::HotReaderId::PrefetchThread,
                               pick_reclaim_threshold_mib, hot_ok, hot_high_mib,
                               dm_free_bytes, static_cast<uint32_t>(committed >> 20));
    if (hot_ok && hot_high_mib > 0u) {
        high_mib = hot_high_mib;
    }
    const bool pressure = ShouldReclaimCode(dm_free_bytes, committed, on_scene_transition, high_mib, low_mib);
    if (on_scene_transition) {
        if (!pressure || (last && now_ns < last + 30'000'000'000ull)) return 0u;
        return ReclaimColdCacheNow();
    }
    if (!pressure || now_ns < init_ns_ + 45'000'000'000ull ||
        (last && now_ns < last + 120'000'000'000ull)) {
        quiet_sample_ns_ = now_ns;
        quiet_sample_compiles_ = cur_comp;
        return 0u;
    }
    if (now_ns < quiet_sample_ns_ + 6'000'000'000ull) return 0u;
    const uint64_t delta_comp = (cur_comp >= quiet_sample_compiles_) ? (cur_comp - quiet_sample_compiles_) : 0u;
    quiet_sample_ns_ = now_ns;
    quiet_sample_compiles_ = cur_comp;
    if (delta_comp > 240u) return 0u; // Active loading/compile burst — wait for steady gameplay.
    return ReclaimColdCacheNow();
}

JitStats A64Jit::GetStats() const {
    return {
        compiles_.load(std::memory_order_relaxed),
        cache_hits_.load(std::memory_order_relaxed),
        jit_mem_.PublishedBlocks(),
        jit_mem_.UsedBytes(),
    };
}

// BEGIN vector-fp-minmax (tested as x86-64 against arm64 hardware results)
// XMM0 = Vn, XMM1 = Vm (4 x f32) -> XMM0 = A64 FMAX/FMIN/FMAXNM/FMINNM per lane, branch-free.
// maxps/minps return the second operand for NaN lanes and for +0 vs -0; A64 propagates the NaN and orders
// -0 below +0. Equal lanes take the AND (max) / OR (min) of the bit patterns, unordered lanes take
// Vn + Vm (the first NaN, quieted). NM forms first replace a lone NaN with the other lane's number.
void* A64Jit::CompileRegion(uint64_t entry_pc, size_t bytes_per_insn) {
    return CompileRegionImpl(entry_pc, bytes_per_insn, /*is_tier2=*/false, nullptr);
}

void* A64Jit::CompileRegionImpl(uint64_t entry_pc, size_t bytes_per_insn, bool is_tier2, Tier2BuildMeta* out_meta) {
    if (out_meta != nullptr) {
        out_meta->code_bytes = 0u;
        out_meta->entry_site = {};
        out_meta->osr_targets.clear();
    }
    constexpr size_t kMaxTier1Insns = TranslationPlan::kDecodeBytes / sizeof(uint32_t);
    constexpr size_t kMaxTier2Insns = 1536u; // 6 KiB window captures large bitstream/DSP loops
    size_t max_insns = kMaxTier1Insns;
    if (is_tier2) {
        if (plan_ != nullptr) {
            max_insns = std::max(kMaxTier1Insns, plan_->MaxDecodeInsnsFrom(entry_pc, kMaxTier2Insns));
        } else {
            const size_t page_rem = (65536u - static_cast<size_t>(entry_pc & 65535u)) >> 2;
            max_insns = std::max(kMaxTier1Insns, std::min(kMaxTier2Insns, page_rem));
        }
    }
    const auto* guest_code = reinterpret_cast<const uint32_t*>(fastmem_base_ + entry_pc);

    size_t count = 0;
    size_t max_seen_fwd_target = 0;
    while (count < max_insns) {
        const uint32_t insn = guest_code[count];
        // Stop before zero padding / UDF#0 between functions so we never scan across
        // inter-function padding into unrelated stubs (if it's the very first insn, keep 1).
        if (insn == 0x00000000u) {
            if (count == 0) ++count;
            break;
        }
        const size_t cur_i = count;
        ++count;
        // Track forward conditional branch targets so intra-function if/else unconditional B
        // merges compile into a single region without ever scanning past standalone tail B / NRO0 headers.
        int64_t fwd_rel = 0;
        if ((insn & 0xFF000010u) == 0x54000000u) { // B.cond
            fwd_rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
        } else if ((insn & 0x7E000000u) == 0x34000000u) { // CBZ / CBNZ
            fwd_rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
        } else if ((insn & 0x7E000000u) == 0x36000000u) { // TBZ / TBNZ
            fwd_rel = SignExtend((insn >> 5) & 0x3FFFu, 14);
        }
        if (fwd_rel > 0) {
            const size_t t = cur_i + static_cast<size_t>(fwd_rel);
            if (t < max_insns && t > max_seen_fwd_target) max_seen_fwd_target = t;
        }
        if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFBFFu) == 0xD65F0BFFu) {
            if (count > max_seen_fwd_target) break; // RET / RETAA / RETAB
            continue;
        }
        if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u || (insn & 0xFFFFFB1Fu) == 0xD61F081Fu ||
            (insn & 0xFFFFFB00u) == 0xD71F0800u) break; // BR / BRAAZ / BRABZ / BRAA / BRAB
        if ((insn & 0xFFE0001Fu) == 0xD4000001u) {
            const uint32_t svc_num = (insn >> 5) & 0xFFFFu;
            const bool inline_svc =
                (svc_num == 0x10u || svc_num == 0x1eu ||
                 (fast_svc_stub_ != nullptr &&
                  fast_svc_fn_.load(std::memory_order_acquire) != nullptr &&
                  IsFastStubSvc(svc_num)));
            if (!inline_svc) break;
        } else if ((insn & 0xFFE0001Fu) == 0xD4200000u) {
            break;
        }
        if ((insn & 0xFC000000u) == 0x14000000u) {
            // Only cross unconditional B when an earlier conditional branch in this function
            // already jumps past it (if/else diamond), never on standalone tail B or NRO0 headers.
            if (count > max_seen_fwd_target) break;
            const int64_t b_rel = SignExtend(insn & 0x03FFFFFFu, 26);
            if (b_rel > 0) {
                const size_t bt = cur_i + static_cast<size_t>(b_rel);
                if (bt < max_insns && bt > max_seen_fwd_target) max_seen_fwd_target = bt;
            }
        }
    }

    // Reserve bytes_per_insn + margin (Commit() reclaims unused tail bytes back into write_offset_).
    const size_t eff_bpi = (count > kMaxTier1Insns && bytes_per_insn == 512u) ? 256u : bytes_per_insn;
    JitSlice slice = jit_mem_.Reserve(count * eff_bpi + ((count > kMaxTier1Insns) ? 16384u : 8192u));
    if (slice.rw == nullptr) {
        platform::Log("a64_jit: code cache full at pc=0x%llx (used=%zu)",
                      static_cast<unsigned long long>(entry_pc), jit_mem_.UsedBytes());
        return nullptr;
    }
    X64Emitter e(slice.rw, slice.capacity);
    const uint8_t track_dirty = (dirty_pages_ptr_ != nullptr) ? 2u : ((dirty_pages_ != nullptr) ? 1u : 0u);

    uint8_t is_branch_target[kMaxTier2Insns]{};
    uint8_t is_back_target[kMaxTier2Insns]{};
    for (size_t i = 0; i < count; ++i) {
        const uint32_t w = guest_code[i];
        int64_t rel = 0;
        bool has_rel = false;
        if ((w & 0x7C000000u) == 0x14000000u) { // B / BL
            rel = SignExtend(w & 0x03FFFFFFu, 26);
            has_rel = true;
            if ((w >> 31) != 0 && i + 1 < count) is_branch_target[i + 1] = 1; // BL return continuation
        } else if ((w & 0xFFFFFC1Fu) == 0xD63F0000u || (w & 0xFFFFFB1Fu) == 0xD63F081Fu ||
                   (w & 0xFFFFFB00u) == 0xD73F0800u) { // BLR / BLRAA* / BLRAB*
            if (i + 1 < count) is_branch_target[i + 1] = 1;
        } else if ((w & 0xFFE0001Fu) == 0xD4000001u) { // SVC
            const uint32_t s = (w >> 5) & 0xFFFFu;
            if (fast_svc_stub_ != nullptr && IsFastStubSvc(s) && i + 1 < count) {
                is_branch_target[i + 1] = 1;
            }
        } else if ((w & 0xFF000010u) == 0x54000000u) { // B.cond
            rel = SignExtend((w >> 5) & 0x7FFFFu, 19);
            has_rel = true;
        } else if ((w & 0x7E000000u) == 0x34000000u) { // CBZ / CBNZ
            rel = SignExtend((w >> 5) & 0x7FFFFu, 19);
            has_rel = true;
        } else if ((w & 0x7E000000u) == 0x36000000u) { // TBZ / TBNZ
            rel = SignExtend((w >> 5) & 0x3FFFu, 14);
            has_rel = true;
        }
        if (has_rel) {
            const int64_t tidx = static_cast<int64_t>(i) + rel;
            if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
                is_branch_target[static_cast<size_t>(tidx)] = 1;
                if (rel <= 0) is_back_target[static_cast<size_t>(tidx)] = 1;
            }
        }
    }

    // Pre-pass for dirty-page tracking:
    // 1) Skip all SP-relative stores (rn == 31u: Horizon OS thread stacks live in StackRegion and are never GPU-mapped).
    // 2) Coalesce runs of non-writeback base+disp stores to the same rn within one 4 KiB span (separated only by
    //    whitelisted straight-line non-rn-writing instructions) into ONE EmitMarkDirtyPage at the last store of the run.
    uint8_t dirty_skip[kMaxTier2Insns]{};
    int32_t dirty_coal_disp[kMaxTier2Insns]{};
    uint32_t dirty_coal_span[kMaxTier2Insns]{};
    if (track_dirty) {
        auto decode_pure_store = [](uint32_t w, uint32_t* out_rn, int32_t* out_disp, uint32_t* out_span,
                                    int32_t* out_wb_delta, int32_t* out_emit_base_delta) -> bool {
            *out_wb_delta = 0;
            *out_emit_base_delta = 0;
            // STP non-writeback (mode == 0/2) + post-index (mode == 1) + pre-index (mode == 3), is_load == 0
            if ((w & 0x3A400000u) == 0x28000000u) {
                const uint32_t mode = (w >> 23) & 3u;
                const uint32_t opc = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const int32_t imm7 = static_cast<int32_t>(SignExtend((w >> 15) & 0x7Fu, 7));
                int32_t elem = 0;
                if (!is_vec) {
                    if (opc != 0u && opc != 2u) return false;
                    elem = (opc == 2u) ? 8 : 4;
                } else if (opc <= 2u) {
                    elem = (opc == 0u) ? 4 : ((opc == 1u) ? 8 : 16);
                } else {
                    return false;
                }
                const int32_t off = imm7 * elem;
                *out_rn = (w >> 5) & 31u;
                *out_span = static_cast<uint32_t>(elem * 2);
                if (mode == 1u) {
                    *out_disp = 0;
                    *out_wb_delta = off;
                    *out_emit_base_delta = 0;
                } else if (mode == 3u) {
                    *out_disp = off;
                    *out_wb_delta = off;
                    *out_emit_base_delta = off;
                } else {
                    *out_disp = off;
                }
                return true;
            }
            // STR unsigned offset (GPR + SIMD Q/B/H/S/D)
            if ((w & 0x3B000000u) == 0x39000000u) {
                const uint32_t size = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                const uint32_t imm12 = (w >> 10) & 0xFFFu;
                if (!is_vec) {
                    if (opc != 0u) return false;
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << size);
                    *out_span = 1u << size;
                    return true;
                }
                if (size == 0u && opc == 2u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << 4);
                    *out_span = 16u;
                    return true;
                }
                if (opc == 0u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << size);
                    *out_span = 1u << size;
                    return true;
                }
                return false;
            }
            // STUR unscaled (mode == 0) + STR post-index (mode == 1) + STR pre-index (mode == 3)
            if ((w & 0x3B200000u) == 0x38000000u) {
                const uint32_t mode = (w >> 10) & 3u;
                if (mode == 2u) return false;
                const uint32_t size = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                const int32_t imm9 = static_cast<int32_t>(SignExtend((w >> 12) & 0x1FFu, 9));
                uint32_t sp = 0u;
                if (!is_vec) {
                    if (opc != 0u) return false;
                    sp = 1u << size;
                } else if (size == 0u && opc == 2u) {
                    sp = 16u;
                } else if (opc == 0u) {
                    sp = 1u << size;
                } else {
                    return false;
                }
                *out_rn = (w >> 5) & 31u;
                *out_span = sp;
                if (mode == 1u) {
                    *out_disp = 0;
                    *out_wb_delta = imm9;
                    *out_emit_base_delta = 0;
                } else if (mode == 3u) {
                    *out_disp = imm9;
                    *out_wb_delta = imm9;
                    *out_emit_base_delta = imm9;
                } else {
                    *out_disp = imm9;
                }
                return true;
            }
            return false;
        };
        auto is_safe_between = [](uint32_t w, uint32_t rn) -> bool {
            // Non-writeback unsigned-offset LDR/STR (never modifies rn unless GPR load targets rn)
            if ((w & 0x3B000000u) == 0x39000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Unscaled LDUR/STUR (mode == 0)
            if ((w & 0x3B200C00u) == 0x38000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Non-writeback LDP/STP (mode == 0 or 2)
            if ((w & 0x3A000000u) == 0x28000000u) {
                const uint32_t mode = (w >> 23) & 3u;
                if (mode != 0u && mode != 2u) return false;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const bool is_load = ((w >> 22) & 1u) != 0u;
                if (is_vec || !is_load) return true;
                return ((w & 31u) != rn) && (((w >> 10) & 31u) != rn);
            }
            // Pure GPR ALU: ADD/SUB imm/shifted-reg, logical shifted-reg, MOVZ/MOVN/MOVK,
            // bitfield (UBFM/SBFM/BFM), CSEL/CSINC/CSINV/CSNEG, MADD/MSUB/MUL, ADR/ADRP
            if ((w & 0x1F000000u) == 0x11000000u || (w & 0x1F200000u) == 0x0B000000u ||
                (w & 0x1F000000u) == 0x0A000000u || (w & 0x1F800000u) == 0x12800000u ||
                (w & 0x1F800000u) == 0x13000000u || (w & 0x1FE00800u) == 0x1A800000u ||
                (w & 0x1FE00000u) == 0x1B000000u || (w & 0x1F000000u) == 0x10000000u) {
                return (w & 31u) != rn;
            }
            // LDR literal (GPR or SIMD)
            if ((w & 0x3B000000u) == 0x18000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                return is_vec || (w & 31u) != rn;
            }
            // Register-offset LDR/STR (never writes base rn unless GPR load targets rn)
            if ((w & 0x3B200C00u) == 0x38200800u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Pure FP / AdvSIMD data-processing (never writes GPRs)
            if ((w & 0xFF200C00u) == 0x1E200800u || (w & 0xFF000000u) == 0x1F000000u ||
                (w & 0x9F200400u) == 0x0E200400u || (w & 0xFF207C00u) == 0x1E204000u ||
                (w & 0x0F000000u) == 0x0E000000u || (w & 0x5F000000u) == 0x0F000000u) {
                // Exclude SMOV/UMOV and scalar FP-to-GPR (FMOV/FCVT* Wd/Xd) which write GPR Rd
                if ((w & 0xBFE0AC00u) == 0x0E002C00u || (w & 0x5F000000u) == 0x1E000000u) {
                    return (w & 31u) != rn;
                }
                return true;
            }
            return false;
        };
        for (size_t i = 0; i < count; ++i) {
            if (dirty_skip[i]) continue;
            uint32_t rn0 = 0, sp0 = 0;
            int32_t d0 = 0, wb0 = 0, eb0 = 0;
            if (!decode_pure_store(guest_code[i], &rn0, &d0, &sp0, &wb0, &eb0)) continue;
            if (rn0 == 31u) {
                dirty_skip[i] = 1u;
                continue;
            }
            int32_t min_d = d0;
            int32_t max_e = d0 + static_cast<int32_t>(sp0) - 1;
            int32_t cur_rn_delta = wb0;
            int32_t last_emit_base = eb0;
            size_t last_j = i;
            size_t run_indices[64]{};
            size_t run_cnt = 0;
            run_indices[run_cnt++] = i;
            for (size_t j = i + 1u; j < count && run_cnt < 64u; ++j) {
                if (is_branch_target[j]) break;
                uint32_t rn2 = 0, sp2 = 0;
                int32_t d2 = 0, wb2 = 0, eb2 = 0;
                if (decode_pure_store(guest_code[j], &rn2, &d2, &sp2, &wb2, &eb2)) {
                    if (rn2 == rn0) {
                        const int32_t eff_d2 = cur_rn_delta + d2;
                        const int32_t nmin = (eff_d2 < min_d) ? eff_d2 : min_d;
                        const int32_t e2 = eff_d2 + static_cast<int32_t>(sp2) - 1;
                        const int32_t nmax = (e2 > max_e) ? e2 : max_e;
                        if (nmax - nmin < static_cast<int32_t>(kDirtyPageSize)) {
                            min_d = nmin;
                            max_e = nmax;
                            last_emit_base = cur_rn_delta + eb2;
                            cur_rn_delta += wb2;
                            last_j = j;
                            run_indices[run_cnt++] = j;
                            continue;
                        }
                        break;
                    }
                    // Store to another register doesn't modify rn0 — keep scanning
                    continue;
                }
                if (!is_safe_between(guest_code[j], rn0)) break;
            }
            if (run_cnt > 1u) {
                for (size_t k = 0; k + 1u < run_cnt; ++k) {
                    dirty_skip[run_indices[k]] = 1u;
                }
                dirty_coal_disp[last_j] = min_d - last_emit_base;
                dirty_coal_span[last_j] = static_cast<uint32_t>(max_e - min_d + 1);
            }
        }
    }

    std::vector<ColdStub> cold_stubs;
    cold_stubs.reserve(32);

    const bool compact_marks = HOT_PARAM(jit_compact_marks) != 0u;
    const bool use_leaves = leaves_ && HOT_PARAM(jit_leaf_inline);
    auto leaf_index = [](uint64_t pc) { return ((pc >> 2) ^ (pc >> 14)) & (kLeafCount - 1u); };
    size_t leaf_length = SIZE_MAX;
    unsigned spliced = 0;
    auto emit_dirty_for_insn = [&](size_t ii, Reg addr_r, int32_t disp, uint32_t span, uint32_t rn_reg) {
        if (track_dirty == 0u || rn_reg == 31u || dirty_skip[ii]) return;
        if (dirty_coal_span[ii] != 0u) {
            disp = dirty_coal_disp[ii];
            span = dirty_coal_span[ii];
        }
        if (compact_marks && span <= kDirtyStubLimit) {
            const auto* target = dirty_stubs_[track_dirty - 1u][span];
            if (target && slice.rx && slice.capacity < INT32_MAX &&
                reinterpret_cast<intptr_t>(slice.rx) - reinterpret_cast<intptr_t>(target) <=
                    INT32_MAX - static_cast<intptr_t>(slice.capacity)) {
                if (disp) e.Lea(R8, addr_r, disp, true);
                else e.Mov(R8, addr_r, true);
                const intptr_t next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
                e.CallDirtyTracker(static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - next));
                e.InvalidateGpr(R8);
                e.InvalidateGpr(R10);
                return;
            }
        }
        EmitMarkDirtyPage(e, track_dirty, addr_r, disp, span, R8, R10, &cold_stubs);
    };
    CodegenCtx cx{e};
    int32_t active_scope_idx = -1;
    std::vector<LocalBranchPatch> local_tier1_sites;
    auto* tier1_sites_ptr = (!is_tier2 && count >= 3u) ? &local_tier1_sites : nullptr;

    const bool track_read_watch = (read_watch_table_ != nullptr && read_watch_stub_ != nullptr &&
                                   slice.rx != nullptr && slice.capacity < INT32_MAX);
    auto emit_read_watch = [&](Reg addr_r, int32_t disp, uint32_t rn_reg) {
        if (!track_read_watch || rn_reg == 31u) return;
        if (disp != 0) e.Lea(R8, addr_r, disp, true);
        else e.Mov(R8, addr_r, true);
        e.Mov(R10, R8, true);
        e.ShrImm(R10, kReadWatchShift, true);
        e.AndImm32(R10, static_cast<uint32_t>(kReadWatchMask), false);
        e.Load64(RAX, R14, kOffReadWatchTable);
        e.CmpMem8IndexedImm(RAX, R10, 0, 0);
        const size_t j_hit = e.JccRel32Placeholder(CC_NE);
        cold_stubs.push_back({ColdStub::ReadWatch, j_hit, 0, cx.HasLiveYmm(), e.Size(), 0u, active_scope_idx, 0u});
    };

    std::vector<size_t> insn_x64_off(count + 1, 0);
    std::vector<Fixup> fixups;
    fixups.reserve(64);
    std::vector<LocalBranchPatch> local_patches;
    local_patches.reserve(16);
    auto exits = shared_exits_;

    auto are_flags_dead_at_target = [&](int64_t tidx, uint64_t target_pc) -> bool {
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            return AreFlagsDeadAt(guest_code, count, static_cast<size_t>(tidx));
        }
        // Safe same-64KiB-page peek lets out-of-region CMP/TST/FCMP + B.cond elide CaptureFlags!
        if ((target_pc & ~0xFFFFull) == (entry_pc & ~0xFFFFull) &&
            ((target_pc + 64ull) & ~0xFFFFull) == (target_pc & ~0xFFFFull)) {
            return AreFlagsDeadAt(reinterpret_cast<const uint32_t*>(fastmem_base_ + target_pc), 16, 0);
        }
        return false;
    };

    size_t cur_branch_src_idx = 0;
    std::vector<X64Emitter::GprCopySnapshot> fallthrough_gpr;
    std::vector<X64Emitter::GprCopySnapshot> branch_gpr;
    std::vector<uint8_t> has_fallthrough_gpr;
    std::vector<uint8_t> has_branch_gpr;

    auto emit_cond_branch = [&](Cc cc, int64_t rel_insns, int64_t tidx, uint64_t target_pc) {
        cx.FlushAllYmmAndZeroUpper();
        if (is_tier2 && cur_branch_src_idx < branch_gpr.size()) {
            branch_gpr[cur_branch_src_idx] = e.SaveGprState();
            has_branch_gpr[cur_branch_src_idx] = 1u;
        }
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            fixups.push_back({e.JccRel32Placeholder(cc), static_cast<size_t>(tidx), cur_branch_src_idx, active_scope_idx});
        } else if (rel_insns > 0 && flat_table_ != nullptr && slice.rx != nullptr && target_pc >= kFlatTableBase && active_scope_idx < 0) {
            const uint64_t fidx = (target_pc - kFlatTableBase) >> 2;
            if (fidx < flat_table_entries_) {
                if (const uint32_t off = __atomic_load_n(&flat_table_[fidx], __ATOMIC_ACQUIRE); off != 0u) {
                    if (tier1_sites_ptr != nullptr) {
                        while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice.rw + e.Size()) + 2u) & 3u) != 0u) {
                            e.Emit8(0x90);
                        }
                    }
                    const intptr_t existing = static_cast<intptr_t>(reinterpret_cast<uint64_t>(jit_mem_.RxBase()) + off);
                    const intptr_t cur_next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 6;
                    const int64_t rel = existing - cur_next;
                    if (rel >= INT32_MIN && rel <= INT32_MAX) {
                        const size_t p = e.JccRel32Placeholder(cc);
                        if (!e.Overflowed()) {
                            const int32_t d32 = static_cast<int32_t>(rel);
                            std::memcpy(slice.rw + p, &d32, sizeof(d32));
                            if (tier1_sites_ptr != nullptr) {
                                tier1_sites_ptr->push_back({static_cast<uint32_t>(fidx),
                                                            reinterpret_cast<int32_t*>(slice.rw + p),
                                                            slice.rx + p + 4u});
                            }
                        }
                        return;
                    }
                }
                if (slice.rw != nullptr) {
                    while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice.rw + e.Size()) + 2u) & 3u) != 0u) {
                        e.Emit8(0x90);
                    }
                    const size_t p = e.JccRel32Placeholder(cc);
                    if (!e.Overflowed() && p >= 1u) {
                        local_patches.push_back({static_cast<uint32_t>(fidx),
                                                 reinterpret_cast<int32_t*>(slice.rw + p),
                                                 slice.rx + p + 4u});
                    }
                    cold_stubs.push_back({ColdStub::FlatLookupOnly, p, target_pc, false, 0u, 0u, active_scope_idx, 0u});
                    return;
                }
            }
            cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(cc), target_pc, false, 0u, 0u, active_scope_idx, 0u});
        } else {
            const bool remote_loop = !is_tier2 && rel_insns < 0 &&
                -rel_insns < static_cast<int64_t>(kMaxTier2Insns) &&
                target_pc >= kFlatTableBase && active_scope_idx < 0 &&
                tier1_hits_ != nullptr &&
                (HOT_PARAM(jit_tier2_enable) != 0u ||
                 tier2_seen_enabled_.load(std::memory_order_relaxed) ||
                 MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit));
            const uint32_t slot = remote_loop
                ? static_cast<uint32_t>((((target_pc >> 2) * 2654435761u) >> 16) & (kTier1HitSlots - 1u))
                : 0u;
            cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(cc), target_pc,
                                  rel_insns <= 0, 0u, remote_loop ? 1u : 0u, active_scope_idx, slot});
        }
    };

    // Per-core private safepoint: reads only this core's cache-line-isolated CoreSched::preempt_req
    // (bit 0 = core preempt, bit 31 = JIT reclaim), eliminating cross-core false trips and RFO ping-pong!
    auto emit_safepoint_pc = [&](uint64_t target_pc) {
        e.Load64(RAX, R14, kOffPreemptPtr);
        e.Load32(RAX, RAX, 0);
        e.Test(RAX, RAX, false);
        cold_stubs.push_back({ColdStub::PreemptPc, e.JccRel32Placeholder(CC_NE), target_pc, false, 0u, 0u, active_scope_idx, 0u});
    };
    auto emit_safepoint_reg = [&]() {
        e.Load64(RAX, R14, kOffPreemptPtr);
        e.Load32(RAX, RAX, 0);
        e.Test(RAX, RAX, false);
        cold_stubs.push_back({ColdStub::PreemptReg, e.JccRel32Placeholder(CC_NE), 0, false, 0u, 0u, active_scope_idx, 0u});
    };

    auto emit_branch_target = [&](size_t cur_idx, int64_t rel_insns, uint64_t target_pc, bool is_call = false) {
        cx.FlushAllYmmAndZeroUpper();
        const int64_t tidx = static_cast<int64_t>(cur_idx) + rel_insns;
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            if (is_tier2 && !is_call && cur_idx < branch_gpr.size()) {
                branch_gpr[cur_idx] = e.SaveGprState();
                has_branch_gpr[cur_idx] = 1u;
            }
            const size_t p = e.JmpRel32Placeholder();
            fixups.push_back({p, static_cast<size_t>(tidx), cur_idx, active_scope_idx});
        } else {
            if (active_scope_idx >= 0) {
                cold_stubs.push_back({ColdStub::BorrowExit, e.JmpRel32Placeholder(), target_pc,
                                      (!is_call && rel_insns <= 0), 0u, count, active_scope_idx, 0u});
                return;
            }
            if (!is_call && rel_insns < 0 && -rel_insns < static_cast<int64_t>(kMaxTier2Insns) &&
                !is_tier2 && target_pc >= kFlatTableBase && active_scope_idx < 0 &&
                tier1_hits_ != nullptr &&
                (HOT_PARAM(jit_tier2_enable) != 0u ||
                 tier2_seen_enabled_.load(std::memory_order_relaxed) ||
                 MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit))) {
                const uint32_t slot = static_cast<uint32_t>((((target_pc >> 2) * 2654435761u) >> 16) & (kTier1HitSlots - 1u));
                cold_stubs.push_back({ColdStub::ChainPc, e.JmpRel32Placeholder(), target_pc,
                                      true, 0u, 1u, active_scope_idx, slot});
                return;
            }
            if (!is_call && rel_insns <= 0) {
                emit_safepoint_pc(target_pc);
            }
            EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_,
                              reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                              target_pc, &local_patches, &cold_stubs, tier1_sites_ptr);
        }
    };

    bool has_any_backedge = false;
    for (size_t i = 0; i < count; ++i) {
        if (is_back_target[i]) { has_any_backedge = true; break; }
    }
    if (!is_tier2 && out_meta != nullptr && slice.rw != nullptr && slice.rx != nullptr &&
        count >= 3u && (has_any_backedge || HOT_PARAM(jit_tier2_enable) != 0u ||
                       tier2_seen_enabled_.load(std::memory_order_relaxed) ||
                       MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit))) {
        while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice.rw + e.Size()) + 1u) & 3u) != 0u) {
            e.Emit8(0x90);
        }
        const size_t disp_off = e.JmpRel32Placeholder();
        e.PatchRel32(disp_off, e.Size()); // default: JMP +0 (fall straight through into Tier-1)
        out_meta->entry_site = {reinterpret_cast<int32_t*>(slice.rw + disp_off), slice.rx + disp_off + 4u};
    }

#ifndef MARIACHII_PUBLIC_BUILD
    {
        constexpr int32_t kOffPcIdx =
            static_cast<int32_t>(offsetof(CpuState, mcrash_pc_idx)) - kJitStateBias;
        constexpr int32_t kOffPcRing =
            static_cast<int32_t>(offsetof(CpuState, mcrash_pc_ring)) - kJitStateBias;
        e.Load32(RAX, R14, kOffPcIdx);
        e.Lea(RDX, RAX, 1, false);
        e.Store32(R14, kOffPcIdx, RDX);
        e.AndImm32(RAX, CpuState::kMcrashPcRingEntries - 1u, false);
        if (entry_pc <= INT32_MAX) {
            e.StoreImm32Indexed64(R14, RAX, 3, kOffPcRing, static_cast<int32_t>(entry_pc));
        } else {
            e.ShlImm(RAX, 3, true);
            e.MovImm64(RCX, entry_pc);
            e.StoreIndexed64(R14, RAX, kOffPcRing, RCX);
        }
    }
#endif
    bool region_uses_fp_sysreg = false;
    bool region_reads_fpsr = false;
    size_t first_fpcr_write_idx = count;
    size_t last_fpsr_read_idx = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t w = guest_code[i];
        if ((w & 0xFFF00000u) == 0xD5300000u) {
            const uint32_t sr = (w >> 5) & 0xFFFFu;
            if (sr == 0xDA21u) {
                region_reads_fpsr = true;
                region_uses_fp_sysreg = true;
                last_fpsr_read_idx = i;
            }
        } else if ((w & 0xFFF00000u) == 0xD5100000u) {
            const uint32_t sr = (w >> 5) & 0xFFFFu;
            if (sr == 0xDA20u && first_fpcr_write_idx == count) {
                first_fpcr_write_idx = i;
            } else if (sr == 0xDA21u) {
                region_uses_fp_sysreg = true;
            }
        }
    }
    const bool region_reads_fpsr_after_fpcr =
        region_reads_fpsr && (last_fpsr_read_idx > first_fpcr_write_idx || has_any_backedge);
    const bool exact_fp = region_uses_fp_sysreg || fpcr_exact_mode_.load(std::memory_order_acquire);
    const bool emit_tier2_probes = !is_tier2 && has_any_backedge && tier1_hits_ != nullptr &&
        (HOT_PARAM(jit_tier2_enable) != 0u || tier2_seen_enabled_.load(std::memory_order_relaxed) ||
         MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit));
    Tier2RegionPlan tier2_plan;
    if (is_tier2) {
        tier2_plan = AnalyzeTier2Region(guest_code, count, exact_fp, HOT_PARAM(jit_vector_fast) != 0u);
        fallthrough_gpr.resize(count);
        branch_gpr.resize(count);
        has_fallthrough_gpr.assign(count, 0u);
        has_branch_gpr.assign(count, 0u);
    }

    size_t idx = 0;
    bool terminal = false;
    for (; idx < count; ++idx) {
        if (idx > 0 && e.Size() + 1024 + cold_stubs.size() * 160 > slice.capacity) {
            break;
        }
        if (active_scope_idx >= 0 && idx > tier2_plan.scopes[active_scope_idx].tail_idx) {
            if (!IsUnconditionalControlFlow(guest_code[idx - 1u])) {
                cx.EmitUnborrow(tier2_plan.scopes[active_scope_idx]);
            } else {
                cx.FlushAllYmmAndZeroUpper();
                e.ForgetGpr();
            }
            active_scope_idx = -1;
            cx.active_scope = nullptr;
        }
        if (is_branch_target[idx]) {
            cx.FlushAllYmmAndZeroUpper();
            if (is_tier2 && !is_back_target[idx] && !tier2_plan.has_call_entry[idx] && idx > 0u && tier2_plan.scope_start_at[idx] < 0) {
                const auto& preds = tier2_plan.in_preds[idx];
                const int32_t dst_sc = tier2_plan.scope_of[idx];
                if (preds.size() == 1u && preds[0].from_idx < idx && tier2_plan.scope_of[preds[0].from_idx] == dst_sc) {
                    const size_t pf = preds[0].from_idx;
                    const bool ok = preds[0].is_branch ? (has_branch_gpr[pf] != 0u) : (has_fallthrough_gpr[pf] != 0u);
                    if (ok) {
                        e.RestoreGprState(preds[0].is_branch ? branch_gpr[pf] : fallthrough_gpr[pf]);
                    } else {
                        e.ForgetGpr();
                    }
                } else if (preds.size() == 2u && preds[0].from_idx < idx && preds[1].from_idx < idx &&
                           tier2_plan.scope_of[preds[0].from_idx] == dst_sc &&
                           tier2_plan.scope_of[preds[1].from_idx] == dst_sc) {
                    const size_t pf0 = preds[0].from_idx;
                    const size_t pf1 = preds[1].from_idx;
                    const bool ok0 = preds[0].is_branch ? (has_branch_gpr[pf0] != 0u) : (has_fallthrough_gpr[pf0] != 0u);
                    const bool ok1 = preds[1].is_branch ? (has_branch_gpr[pf1] != 0u) : (has_fallthrough_gpr[pf1] != 0u);
                    if (ok0 && ok1) {
                        const auto& s0 = preds[0].is_branch ? branch_gpr[pf0] : fallthrough_gpr[pf0];
                        const auto& s1 = preds[1].is_branch ? branch_gpr[pf1] : fallthrough_gpr[pf1];
                        e.RestoreGprState(X64Emitter::IntersectGprState(s0, s1));
                    } else {
                        e.ForgetGpr();
                    }
                } else {
                    e.ForgetGpr();
                }
            } else {
                e.ForgetGpr();
            }
        }
        const uint64_t pc = entry_pc + idx * 4;
        if (is_tier2 && tier2_plan.scope_start_at[idx] >= 0) {
            const int32_t sid = tier2_plan.scope_start_at[idx];
            BorrowScope& sc = tier2_plan.scopes[sid];
            sc.preheader_off = e.Size();
            cx.EmitBorrow(sc);
#ifdef MARIACHII_JIT_TEST_HOOKS
            if (!sc.gpr.empty()) test_gpr_borrow_scopes.fetch_add(1, std::memory_order_relaxed);
            test_vector_borrows.fetch_add(sc.vreg.size(), std::memory_order_relaxed);
#endif
            active_scope_idx = sid;
            cx.active_scope = &sc;
            while (!e.Overflowed() && (e.Size() & 15u) != 0u) e.Emit8(0x90);
            sc.loop_off = e.Size();
        } else if (is_tier2 && is_back_target[idx]) {
            while (!e.Overflowed() && (e.Size() & 15u) != 0u) e.Emit8(0x90);
        }
        insn_x64_off[idx] = e.Size();
        if (is_tier2 && out_meta != nullptr && is_back_target[idx] &&
            (active_scope_idx < 0 || tier2_plan.scope_start_at[idx] == active_scope_idx)) {
            const size_t osr_off = (tier2_plan.scope_start_at[idx] >= 0)
                                       ? tier2_plan.scopes[tier2_plan.scope_start_at[idx]].preheader_off
                                       : insn_x64_off[idx];
            out_meta->osr_targets.push_back({pc, slice.rx + osr_off});
        }
        if (emit_tier2_probes && is_back_target[idx]) {
            const uint32_t slot = static_cast<uint32_t>((((pc >> 2) * 2654435761u) >> 16) & (kTier1HitSlots - 1u));
            e.Load32(RAX, R14, kOffCoreId);
            e.AndImm32(RAX, 7u, false);
            e.ShlImm(RAX, kTier1HitShift, false);
            e.AddImm32(RAX, static_cast<int32_t>(slot), false);
            e.MovImm64(RCX, reinterpret_cast<uint64_t>(tier1_hits_.get()));
            e.SubMem32IndexedScaleImm(RCX, RAX, 2, 0, 1);
            cold_stubs.push_back({ColdStub::Tier2Promote, e.JccRel32Placeholder(CC_LE), pc, false, e.Size(), 0u, -1, slot});
        }
        if (is_back_target[idx]) {
            // 1-uop RIP-relative loop safepoint (13 B inline; per-core verification + exit live in cold tail).
            emit_safepoint_pc(pc);
        }
        const size_t start_idx = idx;
        cur_branch_src_idx = start_idx;
        const size_t cold_start_cnt = cold_stubs.size();
        struct InsnLoopGuard {
            CodegenCtx& cx_ref;
            std::vector<ColdStub>& stubs_ref;
            size_t cold_from;
            int32_t scope_idx;
            bool record_gpr;
            size_t s_idx;
            size_t& cur_idx_ref;
            std::vector<X64Emitter::GprCopySnapshot>& ft_gpr;
            std::vector<uint8_t>& has_ft;
            ~InsnLoopGuard() {
                for (size_t ci = cold_from; ci < stubs_ref.size(); ++ci) {
                    if (stubs_ref[ci].kind != ColdStub::Tier2Promote && stubs_ref[ci].borrow_scope < 0) {
                        stubs_ref[ci].borrow_scope = scope_idx;
                    }
                }
                if (record_gpr && s_idx < ft_gpr.size()) {
                    const auto snap = cx_ref.e.SaveGprState();
                    ft_gpr[s_idx] = snap;
                    has_ft[s_idx] = 1u;
                    if (cur_idx_ref != s_idx && cur_idx_ref < ft_gpr.size()) {
                        ft_gpr[cur_idx_ref] = snap;
                        has_ft[cur_idx_ref] = 1u;
                    }
                }
            }
        } insn_guard{cx, cold_stubs, cold_start_cnt, active_scope_idx, is_tier2, start_idx, idx, fallthrough_gpr, has_fallthrough_gpr};
        const uint32_t insn = guest_code[idx];

        struct LambdaEnv {
            decltype(emit_dirty_for_insn)& dirty;
            decltype(emit_read_watch)& rw;
            decltype(are_flags_dead_at_target)& fd;
            decltype(emit_cond_branch)& cb;
            decltype(emit_safepoint_reg)& sp;
            decltype(emit_branch_target)& bt;
        } lenv{emit_dirty_for_insn, emit_read_watch, are_flags_dead_at_target,
               emit_cond_branch, emit_safepoint_reg, emit_branch_target};
        InsnEmitCtx ictx{
            this, cx, e, slice, guest_code, count, idx, entry_pc, pc, insn,
            is_tier2, exact_fp, region_reads_fpsr_after_fpcr, active_scope_idx, terminal,
            track_dirty, track_read_watch, compact_marks, is_branch_target, dirty_skip,
            dirty_coal_disp, dirty_coal_span, cold_stubs, fixups, local_patches,
            tier1_sites_ptr, cur_branch_src_idx, insn_x64_off, exits, fallthrough_gpr, branch_gpr,
            has_fallthrough_gpr, has_branch_gpr, use_leaves, leaf_length, spliced,
            fastmem_base_, flat_table_, flat_table_entries_, jit_mem_.RxBase(),
            nullptr,
            [](void* p, size_t ii, Reg ar, int32_t d, uint32_t sp, uint32_t rn) {
                static_cast<LambdaEnv*>(p)->dirty(ii, ar, d, sp, rn);
            },
            [](void* p, Reg ar, int32_t d, uint32_t rn) {
                static_cast<LambdaEnv*>(p)->rw(ar, d, rn);
            },
            [](void* p, int64_t t, uint64_t tp) -> bool {
                return static_cast<LambdaEnv*>(p)->fd(t, tp);
            },
            [](void* p, Cc cc, int64_t r, int64_t t, uint64_t tp) {
                static_cast<LambdaEnv*>(p)->cb(cc, r, t, tp);
            },
            [](void* p) { static_cast<LambdaEnv*>(p)->sp(); },
            [](void* p, size_t ci, int64_t r, uint64_t tp, bool ic) {
                static_cast<LambdaEnv*>(p)->bt(ci, r, tp, ic);
            },
            &lenv,
        };
        if (TryEmitIntInsn(ictx) == InsnEmitStatus::Continue) continue;
        if (TryEmitMemAtomicInsn(ictx) == InsnEmitStatus::Continue) continue;
        if (TryEmitFpSimdInsn(ictx) == InsnEmitStatus::Continue) continue;
        platform::Log("a64_jit: unhandled insn 0x%08x at pc=0x%llx", insn,
                      static_cast<unsigned long long>(pc));
        if (active_scope_idx >= 0) {
            cx.EmitUnborrow(tier2_plan.scopes[active_scope_idx]);
            active_scope_idx = -1;
            cx.active_scope = nullptr;
        } else {
            cx.FlushAllYmmAndZeroUpper();
        }
        EmitExit(e, pc, HaltReason::InvalidInsn);
        terminal = true;
        ++idx;
        break;
    }

    const uint64_t jit_rx_base = reinterpret_cast<uint64_t>(jit_mem_.RxBase());
    const size_t compiled_count = idx;
    insn_x64_off[compiled_count] = e.Size();
    // Calls, inline services and truncated translations can still fall through.
    cx.FlushAllYmmAndZeroUpper();
    if (!terminal) {
        if (active_scope_idx >= 0) {
            cx.EmitUnborrow(tier2_plan.scopes[active_scope_idx]);
            active_scope_idx = -1;
            cx.active_scope = nullptr;
        }
        EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_,
                          entry_pc + compiled_count * 4, &local_patches, nullptr, tier1_sites_ptr);
    }

    auto retry_after_overflow = [&](const char* phase) -> void* {
        // compile_mutex_ is held and nothing outside slice has been published; reclaim it before retrying.
        jit_mem_.Commit(slice, 0);
        if (bytes_per_insn < 2048u) {
            platform::Log("a64_jit: emitter overflow at pc=0x%llx (%s, %zu/%zu insns, %zu B/insn), retrying with %zu",
                          static_cast<unsigned long long>(entry_pc), phase, compiled_count, count,
                          bytes_per_insn, bytes_per_insn * 2u);
            return CompileRegionImpl(entry_pc, bytes_per_insn * 2u, is_tier2, out_meta);
        }
        platform::Log("a64_jit: emitter overflow at pc=0x%llx (%s, compiled=%zu/%zu cap=%zu)",
                      static_cast<unsigned long long>(entry_pc), phase, compiled_count, count, slice.capacity);
        return nullptr;
    };

    if (e.Overflowed()) {
        return retry_after_overflow("body");
    }

    auto target_entry_off = [&](size_t tidx, int32_t src_scope) -> size_t {
        if (is_tier2 && tidx < count && tier2_plan.scope_start_at[tidx] >= 0) {
            const int32_t dst_scope = tier2_plan.scope_start_at[tidx];
            return (src_scope == dst_scope)
                       ? tier2_plan.scopes[dst_scope].loop_off
                       : tier2_plan.scopes[dst_scope].preheader_off;
        }
        return insn_x64_off[tidx];
    };

    for (const auto& f : fixups) {
        bool need_unborrow = false;
        if (f.src_scope >= 0) {
            const BorrowScope& sc = tier2_plan.scopes[f.src_scope];
            if (f.target_idx >= compiled_count || f.target_idx < sc.hdr_idx || f.target_idx > sc.tail_idx) {
                need_unborrow = true;
            }
        }
        if (need_unborrow) {
            cold_stubs.push_back({ColdStub::BorrowExit, f.patch_off, entry_pc + f.target_idx * 4,
                                  (f.target_idx <= f.src_idx), 0u, f.target_idx, f.src_scope, 0u});
        } else if (f.target_idx < compiled_count) {
            e.PatchRel32(f.patch_off, target_entry_off(f.target_idx, f.src_scope));
        } else {
            const size_t stub_off = e.Size();
            EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_, jit_rx_base,
                              kFlatTableBase, flat_table_entries_, entry_pc + f.target_idx * 4,
                              &local_patches, nullptr, tier1_sites_ptr);
            e.PatchRel32(f.patch_off, stub_off);
        }
    }

    // Emit out-of-line cold stubs (preempt exits, out-of-region chain targets, BL flat lookups, icache misses)
    // after the hot body so loops and calls stay compact inside Zen 2's 32 KiB L1I & 4K Op-Cache.
    // Share only exits with no embedded guest PC, local continuation or writable
    // chain patch. Branch directly to the existing RX address, without a veneer.
    // Keep new targets private until Commit so an overflow retry cannot see them.
    auto preempt_pc = [&](uint64_t pc) {
        e.MovImm64(RAX, pc);
        if (!JumpToTail(e, slice.rx, exits.preempt_pc)) EmitDynamicExit(e, RAX, HaltReason::SliceDone);
    };
    for (const auto& cs : cold_stubs) {
        if (e.Overflowed()) return retry_after_overflow("cold stubs");
        const uint8_t** shared = nullptr;
        switch (cs.kind) {
        case ColdStub::PreemptReg: shared = &exits.preempt_reg; break;
        case ColdStub::DynJump: shared = &exits.dyn_jump; break;
        case ColdStub::JmpRcx: shared = &exits.jmp_rcx; break;
        case ColdStub::RetMiss: shared = &exits.ret_miss; break;
        case ColdStub::RetMismatch: shared = &exits.ret_mismatch; break;
        default: break;
        }
        if (shared && cs.borrow_scope < 0) {
            if (*shared) {
                const intptr_t disp = reinterpret_cast<intptr_t>(*shared) -
                                      reinterpret_cast<intptr_t>(slice.rx + cs.patch_off + 4u);
                if (disp >= INT32_MIN && disp <= INT32_MAX) {
                    const auto rel = static_cast<int32_t>(disp);
                    std::memcpy(slice.rw + cs.patch_off, &rel, sizeof(rel));
                    continue;
                }
            }
            *shared = slice.rx + e.Size();
        }
        const size_t stub_off = e.Size();
        e.PatchRel32(cs.patch_off, stub_off);
        auto unborrow_cold = [&](int32_t sc_idx) {
            if (sc_idx >= 0) {
                const BorrowScope& sc = tier2_plan.scopes[sc_idx];
                for (const auto& vb : sc.vreg) {
                    e.MovdquStore(R14, kOffVMem(vb.new_v), vb.host_xmm);
                    e.MovdquLoad(vb.host_xmm, R14, kOffVMem(vb.orig_v));
                }
                for (const auto& b : sc.gpr) {
                    e.Store64(R14, kOffX(b.new_guest), b.host_reg);
                    e.Load64(b.host_reg, R14, kOffX(b.orig_guest));
                }
            }
        };
        auto reborrow_cold = [&](int32_t sc_idx) {
            if (sc_idx >= 0) {
                const BorrowScope& sc = tier2_plan.scopes[sc_idx];
                for (const auto& b : sc.gpr) {
                    e.Store64(R14, kOffX(b.orig_guest), b.host_reg);
                    e.Load64(b.host_reg, R14, kOffX(b.new_guest));
                }
                for (const auto& vb : sc.vreg) {
                    e.MovdquStore(R14, kOffVMem(vb.orig_v), vb.host_xmm);
                    e.MovdquLoad(vb.host_xmm, R14, kOffVMem(vb.new_v));
                }
            }
        };
        switch (cs.kind) {
        case ColdStub::PreemptPc:
            unborrow_cold(cs.borrow_scope);
            preempt_pc(cs.pc);
            break;
        case ColdStub::PreemptReg:
            unborrow_cold(cs.borrow_scope);
            EmitDynamicExit(e, R10, HaltReason::SliceDone);
            break;
        case ColdStub::ChainPc:
            unborrow_cold(cs.borrow_scope);
            if (cs.check_preempt) {
                e.Load64(RAX, R14, kOffPreemptPtr);
                e.Load32(RAX, RAX, 0);
                e.Test(RAX, RAX, false);
                const size_t j_no = e.JccRel32Placeholder(CC_E);
                preempt_pc(cs.pc);
                e.PatchRel32(j_no, e.Size());
            }
            if (!is_tier2 && cs.check_preempt && cs.target_idx == 1u && tier1_hits_ != nullptr) {
                e.Load32(RAX, R14, kOffCoreId);
                e.AndImm32(RAX, 7u, false);
                e.ShlImm(RAX, kTier1HitShift, false);
                e.AddImm32(RAX, static_cast<int32_t>(cs.slot), false);
                e.MovImm64(RCX, reinterpret_cast<uint64_t>(tier1_hits_.get()));
                e.SubMem32IndexedScaleImm(RCX, RAX, 2, 0, 1);
                const size_t j_skip_prom = e.JccRel32Placeholder(CC_G);
                e.Store64(R14, kOffX(0), RBX);
                e.Store64(R14, kOffX(1), RBP);
                e.Store64(R14, kOffX(2), R12);
                e.Store64(R14, kOffX(3), R13);
                e.Store64(R14, kOffX(8), R11);
                e.Store64(R14, kOffSp, RSI);
                e.Store64(R14, kOffX(29), RDI);
                for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquStore(R14, kOffVMem(v), PinnedV(v));
                e.Store64(R14, kOffX(19), R9);
                e.MovImm64(RAX, cs.pc);
                e.Store64(R14, kOffPc, RAX);
                e.Ldmxcsr(R14, kOffHostMxcsr);
                e.Push(RAX);
                e.Load32(RSI, R14, kOffCoreId);
                e.MovImm64(RDI, reinterpret_cast<uint64_t>(this));
                e.MovImm64(RDX, cs.pc);
                e.MovImm64(RCX, cs.pc);
                e.MovImm32(R8, cs.slot);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&PromoteFromLoopThunk));
                e.CallReg(RAX);
                e.AddImm32(RSP, 8, true);
                e.Mov(R10, RAX, true);
                e.Ldmxcsr(R14, kOffGuestMxcsr);
                e.Load64(RBX, R14, kOffX(0));
                e.Load64(RBP, R14, kOffX(1));
                e.Load64(R12, R14, kOffX(2));
                e.Load64(R13, R14, kOffX(3));
                e.Load64(R11, R14, kOffX(8));
                e.Load64(RSI, R14, kOffSp);
                e.Load64(RDI, R14, kOffX(29));
                for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquLoad(PinnedV(v), R14, kOffVMem(v));
                e.Load64(R9, R14, kOffX(19));
                e.Test(R10, R10, true);
                const size_t j_no_osr = e.JccRel8Placeholder(CC_E);
                e.JmpReg(R10);
                e.PatchRel8(j_no_osr, e.Size());
                e.PatchRel32(j_skip_prom, e.Size());
            }
            EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_, jit_rx_base,
                              kFlatTableBase, flat_table_entries_, cs.pc, &local_patches, nullptr, tier1_sites_ptr);
            break;
        case ColdStub::BorrowExit:
            unborrow_cold(cs.borrow_scope);
            if (cs.target_idx < compiled_count) {
                e.JmpRel32To(target_entry_off(cs.target_idx, -1));
            } else {
                if (cs.check_preempt) {
                    e.Load64(RAX, R14, kOffPreemptPtr);
                    e.Load32(RAX, RAX, 0);
                    e.Test(RAX, RAX, false);
                    const size_t j_no = e.JccRel32Placeholder(CC_E);
                    preempt_pc(cs.pc);
                    e.PatchRel32(j_no, e.Size());
                }
                EmitFastChainExit(e, slice.rw, slice.rx, exits.flat_lookup, flat_table_, jit_rx_base,
                                  kFlatTableBase, flat_table_entries_, cs.pc, &local_patches, nullptr, tier1_sites_ptr);
            }
            break;
        case ColdStub::FlatLookupOnly:
            EmitFlatLookupFallback(e, slice.rx, exits.flat_lookup, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_, cs.pc);
            break;
        case ColdStub::DynJump: {
            // In: R10 = guest target PC, RAX = 2-way icache byte offset (set*2 * 16)
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest + 16);
            e.Cmp(RCX, R10, true);
            const size_t j_w1_miss = e.JccRel8Placeholder(CC_NE);
            e.LoadIndexed64(RDX, R14, RAX, kOffIcacheHost + 16);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
            e.StoreIndexed64(R14, RAX, kOffIcacheGuest + 16, RCX);
            e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
            e.StoreIndexed64(R14, RAX, kOffIcacheHost + 16, RCX);
            e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
            e.JmpReg(RDX);
            e.PatchRel8(j_w1_miss, e.Size());
            e.Mov(RDX, R10, true);
            e.SubImm32(RDX, static_cast<int32_t>(kFlatTableBase), true);
            e.ShrImm(RDX, 2, true);
            e.CmpImm32(RDX, static_cast<int32_t>(flat_table_entries_), true);
            const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
            e.ShlImm(RDX, 2, true);
            e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
            e.LoadIndexed32(RDX, RCX, RDX, 0);
            e.Test(RDX, RDX, false);
            const size_t j_m2 = e.JccRel32Placeholder(CC_E);
            e.MovImm64(RCX, jit_rx_base);
            e.Add(RDX, RCX, true);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
            e.StoreIndexed64(R14, RAX, kOffIcacheGuest + 16, RCX);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
            e.StoreIndexed64(R14, RAX, kOffIcacheHost + 16, RCX);
            e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
            e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
            e.JmpReg(RDX);
            const size_t m_off = e.Size();
            e.PatchRel32(j_m1, m_off);
            e.PatchRel32(j_m2, m_off);
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        case ColdStub::DynCall: {
            // In: R10 = guest target PC, RDX = 2-way icache byte offset, RAX = pc+4 (preserved!).
            e.LoadIndexed64(RCX, R14, RDX, kOffIcacheGuest + 16);
            e.Cmp(RCX, R10, true);
            const size_t j_w1_miss = e.JccRel8Placeholder(CC_NE);
            e.LoadIndexed64(RCX, R14, RDX, kOffIcacheHost + 16);
            e.LoadIndexed64(R8, R14, RDX, kOffIcacheGuest);
            e.StoreIndexed64(R14, RDX, kOffIcacheGuest + 16, R8);
            e.StoreIndexed64(R14, RDX, kOffIcacheGuest, R10);
            e.LoadIndexed64(R8, R14, RDX, kOffIcacheHost);
            e.StoreIndexed64(R14, RDX, kOffIcacheHost + 16, R8);
            e.StoreIndexed64(R14, RDX, kOffIcacheHost, RCX);
            e.JmpRel32To(cs.resume_off);
            e.PatchRel8(j_w1_miss, e.Size());
            e.Mov(R8, R10, true);
            e.SubImm32(R8, static_cast<int32_t>(kFlatTableBase), true);
            e.ShrImm(R8, 2, true);
            e.CmpImm32(R8, static_cast<int32_t>(flat_table_entries_), true);
            const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
            e.ShlImm(R8, 2, true);
            e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
            e.LoadIndexed32(RCX, RCX, R8, 0);
            e.Test(RCX, RCX, false);
            const size_t j_m2 = e.JccRel32Placeholder(CC_E);
            e.MovImm64(R8, jit_rx_base);
            e.Add(RCX, R8, true);
            e.LoadIndexed64(R8, R14, RDX, kOffIcacheGuest);
            e.StoreIndexed64(R14, RDX, kOffIcacheGuest + 16, R8);
            e.LoadIndexed64(R8, R14, RDX, kOffIcacheHost);
            e.StoreIndexed64(R14, RDX, kOffIcacheHost + 16, R8);
            e.StoreIndexed64(R14, RDX, kOffIcacheGuest, R10);
            e.StoreIndexed64(R14, RDX, kOffIcacheHost, RCX);
            e.JmpRel32To(cs.resume_off);
            const size_t m_off = e.Size();
            e.PatchRel32(j_m1, m_off);
            e.PatchRel32(j_m2, m_off);
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        case ColdStub::JmpRcx:
            e.JmpReg(RCX);
            break;
        case ColdStub::DirtyCross:
            e.StoreImm8Indexed(R10, R8, 0, 1);
            e.AddImm32(R8, 1, false);
            e.AndImm32(R8, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(R10, R8, 0, 1);
            e.JmpRel32To(cs.resume_off);
            break;
        case ColdStub::ReadWatch: {
            if (cs.check_preempt) {
                e.SubImm32(RSP, 96, true);
                e.VmovdquStore256(RSP, 0, XMM3);
                e.VmovdquStore256(RSP, 32, XMM4);
                e.VmovdquStore256(RSP, 64, XMM5);
                e.Vzeroupper();
            }
            if (cs.borrow_scope >= 0) {
                e.Push(R8);
                unborrow_cold(cs.borrow_scope);
                e.Pop(R8);
            }
            const intptr_t next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
            e.CallRel32Imm(static_cast<int32_t>(reinterpret_cast<intptr_t>(read_watch_stub_) - next));
            reborrow_cold(cs.borrow_scope);
            if (cs.check_preempt) {
                e.VmovdquLoad256(XMM3, RSP, 0);
                e.VmovdquLoad256(XMM4, RSP, 32);
                e.VmovdquLoad256(XMM5, RSP, 64);
                e.AddImm32(RSP, 96, true);
            }
            e.JmpRel32To(cs.resume_off);
            break;
        }
        case ColdStub::Tier2Promote: {
            // Flush pinned GPRs + V-regs, invoke PromoteFromLoopThunk(this, core_id, entry_pc, loop_pc, slot).
            // Preserves RSP % 16 == 8 on fallback, or tail-jumps directly to Tier-2 OSR entry!
            e.Store64(R14, kOffX(0), RBX);
            e.Store64(R14, kOffX(1), RBP);
            e.Store64(R14, kOffX(2), R12);
            e.Store64(R14, kOffX(3), R13);
            e.Store64(R14, kOffX(8), R11);
            e.Store64(R14, kOffSp, RSI);
            e.Store64(R14, kOffX(29), RDI);
            for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquStore(R14, kOffVMem(v), PinnedV(v));
            e.Store64(R14, kOffX(19), R9);
            e.MovImm64(RAX, cs.pc);
            e.Store64(R14, kOffPc, RAX);
            e.Ldmxcsr(R14, kOffHostMxcsr);
            e.Push(RAX); // RSP is now 16-byte aligned for SysV AMD64 call
            e.Load32(RSI, R14, kOffCoreId);
            e.MovImm64(RDI, reinterpret_cast<uint64_t>(this));
            e.MovImm64(RDX, entry_pc);
            e.MovImm64(RCX, cs.pc);
            e.MovImm32(R8, cs.slot);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&PromoteFromLoopThunk));
            e.CallReg(RAX);
            e.AddImm32(RSP, 8, true);
            e.Mov(R10, RAX, true);
            e.Ldmxcsr(R14, kOffGuestMxcsr);
            e.Load64(RBX, R14, kOffX(0));
            e.Load64(RBP, R14, kOffX(1));
            e.Load64(R12, R14, kOffX(2));
            e.Load64(R13, R14, kOffX(3));
            e.Load64(R11, R14, kOffX(8));
            e.Load64(RSI, R14, kOffSp);
            e.Load64(RDI, R14, kOffX(29));
            for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquLoad(PinnedV(v), R14, kOffVMem(v));
            e.Load64(R9, R14, kOffX(19));
            e.Test(R10, R10, true);
            const size_t j_no_osr = e.JccRel8Placeholder(CC_E);
            e.JmpReg(R10);
            e.PatchRel8(j_no_osr, e.Size());
            e.JmpRel32To(cs.resume_off);
            break;
        }
        case ColdStub::RetMismatch: {
            // Check up to 4 skipped HW-RAS frames (e.g. tail-BR/coroutine unwind) before resetting RSP.
            e.MovImm32(RCX, 4);
            const size_t scan_top = e.Size();
            e.AddImm32(RSP, 16, true);
            e.CmpMem64(RSP, R14, kOffTrampolineRsp);
            const size_t j_empty = e.JccRel8Placeholder(CC_AE);
            e.CmpMem64(R10, RSP, 8);
            const size_t j_hit = e.JccRel8Placeholder(CC_E);
            e.SubImm32(RCX, 1, false);
            const size_t j_next = e.JccRel8Placeholder(CC_NE);
            const size_t reset_off = e.Size();
            e.PatchRel8(j_empty, reset_off);
            e.Load64(RSP, R14, kOffTrampolineRsp);
            const size_t miss_fall = e.Size();
            const size_t j_skip_ret = e.JmpRel8Placeholder();
            e.PatchRel8(j_next, scan_top);
            const size_t hit_off = e.Size();
            e.PatchRel8(j_hit, hit_off);
            e.RetImm16(8);
            e.PatchRel8(j_skip_ret, e.Size());
            (void)miss_fall;
            [[fallthrough]];
        }
        case ColdStub::RetMiss: {
            if (flat_table_ != nullptr) {
                e.Mov(RAX, R10, true);
                e.ShrImm(RAX, 2, true);
                e.Mov(RCX, RAX, true);
                e.ShrImm(RCX, 9, true);
                e.Xor(RAX, RCX, false);
                e.AndImm32(RAX, static_cast<int32_t>(CpuState::kIcacheEntries - 2u), false);
                e.ShlImm(RAX, 4, true);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
                e.Cmp(RCX, R10, true);
                const size_t j_ic_miss = e.JccRel8Placeholder(CC_NE);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
                e.JmpReg(RCX);
                e.PatchRel8(j_ic_miss, e.Size());
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest + 16);
                e.Cmp(RCX, R10, true);
                const size_t j_w1_miss = e.JccRel8Placeholder(CC_NE);
                e.LoadIndexed64(RDX, R14, RAX, kOffIcacheHost + 16);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
                e.StoreIndexed64(R14, RAX, kOffIcacheGuest + 16, RCX);
                e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
                e.StoreIndexed64(R14, RAX, kOffIcacheHost + 16, RCX);
                e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
                e.JmpReg(RDX);
                e.PatchRel8(j_w1_miss, e.Size());
                e.Mov(RDX, R10, true);
                e.SubImm32(RDX, static_cast<int32_t>(kFlatTableBase), true);
                e.ShrImm(RDX, 2, true);
                e.CmpImm32(RDX, static_cast<int32_t>(flat_table_entries_), true);
                const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
                e.ShlImm(RDX, 2, true);
                e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
                e.LoadIndexed32(RDX, RCX, RDX, 0);
                e.Test(RDX, RDX, false);
                const size_t j_m2 = e.JccRel32Placeholder(CC_E);
                e.MovImm64(RCX, jit_rx_base);
                e.Add(RDX, RCX, true);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
                e.StoreIndexed64(R14, RAX, kOffIcacheGuest + 16, RCX);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
                e.StoreIndexed64(R14, RAX, kOffIcacheHost + 16, RCX);
                e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
                e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
                e.JmpReg(RDX);
                const size_t m_off = e.Size();
                e.PatchRel32(j_m1, m_off);
                e.PatchRel32(j_m2, m_off);
            }
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        }
    }

    if (e.Overflowed()) {
        return retry_after_overflow("post-patch");
    }

    jit_mem_.Commit(slice, e.Size());
    if (out_meta != nullptr) {
        out_meta->code_bytes = static_cast<uint32_t>(e.Size());
    }
    shared_exits_ = exits;
    if (leaf_length != SIZE_MAX)
        leaves_[leaf_index(entry_pc)] = {entry_pc, slice.rw, static_cast<uint32_t>(leaf_length)};
    if (spliced) inlined_calls_.fetch_add(spliced, std::memory_order_relaxed);
    for (const auto& lp : local_patches) {
        pending_patches_.GetOrInsert(lp.target_idx).Push({lp.rw_disp, lp.rx_next_rip});
    }
    for (const auto& ls : local_tier1_sites) {
        // Direct callers compiled after promotion need a durable undo site.
        if (!tier2_regions_.empty()) {
            auto it = tier2_regions_.find(kFlatTableBase + 4ull * ls.target_idx);
            if (it != tier2_regions_.end()) {
                it->second.patched_sites.push_back({ls.rw_disp, ls.rx_next_rip});
                continue;
            }
        }
        auto& vec = tier1_branch_sites_.GetOrInsert(ls.target_idx);
        if (vec.size() < 64u) vec.push_back({ls.rw_disp, ls.rx_next_rip});
    }
    return slice.rx;
}


} // namespace mariachii::cpu

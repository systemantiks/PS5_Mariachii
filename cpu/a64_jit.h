// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"
#include "cpu/jit_memory.h"
#include "cpu/translation_plan.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <pthread.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mariachii::cpu {

namespace a64_jit_internal {
enum class InsnEmitStatus : uint8_t;
struct InsnEmitCtx;

// Optional links only. Evicting one leaves dispatch through the flat table
// or the original Tier-1 code intact. Never discard live Tier-2 undo records.
// The compiler owns this cache under compile_mutex_.
template<class T, size_t Capacity>
class PatchCache {
    static constexpr unsigned kWays = 8;
    static constexpr size_t kSets = Capacity / kWays;
    static_assert(Capacity % kWays == 0 && kSets && !(kSets & (kSets - 1)));
    struct Set {
        uint32_t tags[kWays]{};
        unsigned next = 0;
        T values[kWays]{};
    };
    std::unique_ptr<Set[]> sets_;
    T uncached_{};

    Set& Bucket(uint32_t idx) {
        // Flat indices are at most 26 bits. Mix aligned branch targets and
        // reserve tag zero for an empty way, including when idx itself is 0.
        return sets_[(static_cast<uint64_t>(idx * 2654435761u) * kSets) >> 32];
    }

public:
    void Init() { sets_.reset(new (std::nothrow) Set[kSets]); }
    void Shutdown() {
        sets_.reset();
        uncached_ = {};
    }
    void Clear() {
        if (!sets_) return;
        for (size_t i = 0; i < kSets; ++i) sets_[i] = {};
    }
    T& GetOrInsert(uint32_t idx) {
        if (!sets_) {
            uncached_ = {};
            return uncached_;
        }
        auto& set = Bucket(idx);
        unsigned slot = kWays;
        for (unsigned i = 0; i < kWays; ++i) {
            if (set.tags[i] == idx + 1u) return set.values[i];
            if (!set.tags[i] && slot == kWays) slot = i;
        }
        if (slot == kWays) slot = set.next++ % kWays;
        set.tags[slot] = idx + 1u;
        set.values[slot] = {};
        return set.values[slot];
    }
    T Take(uint32_t idx) {
        if (!sets_) return {};
        auto& set = Bucket(idx);
        for (unsigned i = 0; i < kWays; ++i) {
            if (set.tags[i] != idx + 1u) continue;
            set.tags[i] = 0;
            return std::move(set.values[i]);
        }
        return {};
    }
};
} // namespace a64_jit_internal

struct JitStats {
    uint64_t compiles = 0;
    uint64_t cache_hits = 0;
    uint64_t blocks_published = 0;
    uint64_t code_bytes = 0;
};

// Shared-cache A64 -> x86_64 JIT compiler for PS5 Zen 2.
// Guest cores share a single RX code cache and lock-free lookup table.
class A64Jit {
public:
    A64Jit() = default;
    ~A64Jit();

    A64Jit(const A64Jit&) = delete;
    A64Jit& operator=(const A64Jit&) = delete;

    static constexpr uint64_t kSwitch1CounterHz = 19'200'000ull;
    static constexpr uint64_t kSwitch2CounterHz = 31'250'000ull;

    bool Init(uint8_t* fastmem_base, size_t cache_bytes = JitMemory::kDefaultCacheSize,
              uint64_t max_code_va = 0);
    void Shutdown();
    void SetDmReclaimHook(JitMemory::DmReclaimHook hook, void* user) { jit_mem_.SetDmReclaimHook(hook, user); }

    // Sets the guest CNTPCT/CNTFRQ frequency (31.25 MHz for Switch 2 titles, 19.2 MHz for Switch 1).
    // Must be called before InitState / compiling blocks.
    void SetGuestCounterHz(uint64_t hz);
    uint64_t GuestCounterHz() const { return guest_counter_hz_; }

    // Attaches an 8 MiB 4 KiB-page dirty byte table marked on every A64 JIT guest store.
    // Must be called before compiling blocks / InitState.
    void SetDirtyPageTable(uint8_t* dirty_pages) { dirty_pages_ = dirty_pages; }
    void SetDirtyPageTablePtr(std::atomic<uint8_t*>* dirty_pages_ptr) { dirty_pages_ptr_ = dirty_pages_ptr; }
    using ReadWatchFn = void (*)(uint64_t cpu_va, void* ctx);
    void SetReadWatch(const uint8_t* table, ReadWatchFn fn, void* ctx) {
        read_watch_table_ = table;
        read_watch_fn_ = fn;
        read_watch_ctx_ = ctx;
    }
    void SetCorePreempt(uint32_t core_id, bool preempted) {
        if (preempt_mask_rw_ == nullptr) return;
        const uint32_t bit = 1u << (core_id & 7u);
        if (preempted) preempt_mask_rw_->fetch_or(bit, std::memory_order_release);
        else preempt_mask_rw_->fetch_and(~bit, std::memory_order_release);
    }
    void RegisterCorePreemptPtr(uint32_t core_id, std::atomic<uint32_t>* ptr) {
        if (core_id < 8u) core_preempt_ptrs_[core_id] = ptr;
    }
    uint8_t* DirtyPageTable() const { return dirty_pages_; }

    // An epoch reset drops hot code too. Reserve it for scene changes and genuine
    // pressure below the guest packer's gameplay waterline. Allocation failure
    // still takes the synchronous recovery path in RunUntilHalt.
    static constexpr bool ShouldReclaimCode(uint64_t free_bytes, size_t committed, bool transition) {
        constexpr uint64_t mib = 1ull << 20;
        return transition ? committed >= 160 * mib && free_bytes < 8192 * mib
                          : committed >= 192 * mib && free_bytes < 320 * mib;
    }
    static constexpr bool ShouldReclaimCode(uint64_t free_bytes, size_t committed, bool transition,
                                            uint64_t high_mib, uint64_t low_mib) {
        constexpr uint64_t mib = 1ull << 20;
        return transition ? committed >= ((low_mib * 5u) / 6u) * mib && free_bytes < 8192 * mib
                          : committed >= low_mib * mib && free_bytes < high_mib * mib;
    }
    size_t MaybeReclaimColdCache(uint64_t dm_free_bytes, bool on_scene_transition = false);
    // Unconditionally runs a quiescent-epoch cache reset + decommit (used by MaybeReclaimColdCache & tests).
    size_t ReclaimColdCacheNow(int restore_prio = 730);
    // Live hot-swap invalidation consumer (scope: 1=tier2, 2=all).
    size_t InvalidateCache(uint32_t scope);
    // Activates exact FPCR/FPSR lowering once a guest observes FPSR and enables non-default FZ/DN.
    // Returns true on the one-time false->true transition so callers can invalidate stale fast blocks.
    bool EnableFpcrExactMode() {
        if (!fpcr_exact_mode_.exchange(true, std::memory_order_acq_rel)) {
            fpcr_reclaim_pending_.store(true, std::memory_order_release);
            return true;
        }
        return false;
    }
    void NoteFpsrObserved() { fpsr_observed_.store(true, std::memory_order_release); }
    bool FpsrObserved() const { return fpsr_observed_.load(std::memory_order_acquire); }
    bool IsFpcrExactMode() const { return fpcr_exact_mode_.load(std::memory_order_acquire); }
    uint64_t Tier2Promotions() const { return tier2_promotions_.load(std::memory_order_relaxed); }
    uint64_t Tier2CodeBytes() const { return tier2_code_bytes_.load(std::memory_order_relaxed); }
    size_t Tier2RegionCount() const;
    uint64_t InlinedCalls() const { return inlined_calls_.load(std::memory_order_relaxed); }
    size_t FlatTableEntries() const { return flat_table_entries_; }
    uint32_t JitEpoch() const { return jit_epoch_.load(std::memory_order_acquire); }
    size_t CommittedCodeBytes() const { return jit_mem_.CommittedBytes(); }

    // Looks up or compiles the A64 block/function at guest_pc, returning its RX pointer.
    void* GetOrCompile(uint64_t guest_pc);
    // Compiles and publishes a Tier-2 optimized region for `entry_pc` (returns RX pointer).
    void* CompileRegionTier2(uint64_t entry_pc, size_t bytes_per_insn = 512);
    // Loop-backedge OSR promotion entry point (called from Tier-1 loop probe cold stub).
    void* PromoteFromLoop(uint32_t core_id, uint64_t entry_pc, uint64_t loop_pc, uint32_t slot);
    // Start once after loading and registering static text, before guest execution.
    bool StartTranslationPlan(const TranslationPlan::Text* text, size_t n, const char* path);
    bool Warming() const { return warming_.load(std::memory_order_acquire); }
    void StopWarmup();
    void StartTier2Worker();
    void StopTier2Worker();
    // Only after guest shutdown, including other users of the compilation cache.
    bool SaveTranslationPlan() const;

    // Executes guest code starting at state.pc until SVC, BRK, Return (PC==0), or InvalidInsn.
    HaltReason RunUntilHalt(CpuState& state);

    using FastSvcFn = bool (*)(CpuState* state, uint32_t svc_num, void* user);
    void SetFastSvcCallback(FastSvcFn fn, void* user) {
        fast_svc_user_ = user;
        fast_svc_fn_.store(fn, std::memory_order_release);
    }

    // Initializes CpuState timing & fastmem fields for a guest core.
    void InitState(CpuState& state, uint32_t core_id, uint64_t entry_pc, uint64_t sp) const;

    // Unified guest CNTPCT tick (matches inline MRS CNTPCT_EL0 epoch and GuestCounterHz).
    uint64_t CurrentGuestTick() const;
    // Only the dispatcher barrier may change the epoch. Existing translated
    // blocks read these two values from the thread state on every counter read.
    void FreezeCounter();
    void FreezeCounterAt(uint64_t tick);
    void ResumeCounter(uint64_t tick, unsigned multiplier);
    void SyncCounter(CpuState& state) const;

    JitStats GetStats() const;
#ifndef MARIACHII_PUBLIC_BUILD
    struct ColdTiming {
        uint64_t blocks, compile_ns, queued_ns;
    };
    ColdTiming TakeColdTiming() {
        return {cold_blocks_.exchange(0, std::memory_order_relaxed),
                cold_ns_.exchange(0, std::memory_order_relaxed),
                queued_ns_.exchange(0, std::memory_order_relaxed)};
    }
    uint64_t WarmedBlocks() const { return warmed_blocks_.load(std::memory_order_relaxed); }
    uint64_t WarmedBlocksExecuted() const { return warmed_blocks_executed_.load(std::memory_order_relaxed); }
    void NoteWarmedBlockCompiled(uint64_t guest_pc);
    void NoteWarmedBlockExecuted(uint64_t guest_pc);
#endif

private:
    using TrampolineFn = void (*)(CpuState* state, void* rx_code);
    static constexpr uint64_t kFlatTableBase = 0x08000000ull;
    static constexpr size_t kFlatTableMaxEntries = 64u * 1024u * 1024u; // covers [0x08000000..0x18000000) (main+subsdk+sdk), demand-paged!
    static constexpr size_t kFlatTableFallbackEntries = 24u * 1024u * 1024u;
    static constexpr size_t kFlatChunkShift = 18u; // 262,144 entries = 1 MiB per dirty tracking chunk
    static constexpr size_t kFlatChunkCount = kFlatTableMaxEntries >> kFlatChunkShift;

    void EmitTrampoline();
    void EmitFastSvcStub();
    void EmitDirtyStubs();
    void EmitReadWatchStub();
    // bytes_per_insn sizes the code slice; on emitter overflow the region is recompiled with twice as much.
    void* CompileRegion(uint64_t entry_pc, size_t bytes_per_insn = 256);
    struct Tier2OsrTarget {
        uint64_t loop_pc = 0;
        const uint8_t* osr_rx = nullptr;
    };
    struct Tier1EntrySite {
        int32_t* rw_disp = nullptr;
        const uint8_t* rx_next_rip = nullptr;
    };
    struct Tier2BuildMeta {
        uint32_t code_bytes = 0;
        Tier1EntrySite entry_site{};
        std::vector<Tier2OsrTarget> osr_targets;
    };
    void* CompileRegionImpl(uint64_t entry_pc, size_t bytes_per_insn, bool is_tier2, Tier2BuildMeta* out_meta = nullptr);
    friend struct a64_jit_internal::InsnEmitCtx;
    a64_jit_internal::InsnEmitStatus TryEmitIntInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitMemAtomicInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitFpSimdInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitFpScalarInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdFpFastInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdFp2RegInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdFpScalarInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdFpGeneralInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdFp16Insn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdIntEarlyInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdIntMidInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdShiftPermInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdIntLateInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdIntRdmInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdLdStFastInsn(a64_jit_internal::InsnEmitCtx& ictx);
    a64_jit_internal::InsnEmitStatus TryEmitSimdLdStMultiCryptoInsn(a64_jit_internal::InsnEmitCtx& ictx);
    void* PublishTier2Locked(uint64_t entry_pc, void* compiled, const Tier2BuildMeta& meta);
    void* CompileAndPublish(uint64_t pc, bool record_in_plan = true);
    void WarmStaticRegions();
    std::unique_ptr<TranslationPlan> plan_;
    std::string plan_path_;
    uint32_t plan_epoch_{};
    pthread_t warm_thread_{};
    bool warm_started_{};
    std::atomic<bool> warm_stop_{false}, warming_{false};
    std::atomic<uint32_t> compile_waiters_{0};
#ifndef MARIACHII_PUBLIC_BUILD
    std::atomic<uint64_t> warmed_blocks_{0};
    std::atomic<uint64_t> warmed_blocks_executed_{0};
    // Allocate 32 KiB only for chunks visited by the background compiler.
    // Each first execution claims one bit, even when multiple cores enter.
    struct WarmChunk {
        std::atomic<uint64_t> bits[(1u << kFlatChunkShift) / 64u]{};
        std::atomic<uint64_t>& Word(uint64_t idx) {
            return bits[(idx & ((1u << kFlatChunkShift) - 1u)) >> 6];
        }
    };
    std::atomic<WarmChunk*> warmed_chunks_[kFlatChunkCount]{};
    void ClearWarmChunks();
#endif
    static constexpr size_t kTier2QueueSize = 256u;
    struct Tier2Job {
        uint64_t pc = 0;
        uint32_t epoch = 0;
    };
    Tier2Job tier2_queue_[kTier2QueueSize]{};
    uint32_t tier2_q_head_ = 0;
    uint32_t tier2_q_tail_ = 0;
    pthread_mutex_t tier2_q_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t tier2_q_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_t tier2_thread_{};
    std::atomic<bool> tier2_bg_active_{false};
    std::atomic<bool> tier2_bg_stop_{false};
    bool tier2_thread_started_ = false;
    void Tier2WorkerLoop();
    bool EnqueueTier2Job(uint64_t guest_pc);
    void* MaybePromoteTier2(uint64_t guest_pc, uint32_t core_id);

    JitMemory jit_mem_{};
    uint8_t* fastmem_base_ = nullptr;
    uint8_t* dirty_pages_ = nullptr;
    std::atomic<uint8_t*>* dirty_pages_ptr_ = nullptr;
    const uint8_t* read_watch_table_ = nullptr;
    ReadWatchFn read_watch_fn_ = nullptr;
    void* read_watch_ctx_ = nullptr;
    const uint8_t* read_watch_stub_ = nullptr;
    std::atomic<uint32_t>* preempt_mask_rw_ = nullptr;
    const uint8_t* preempt_mask_rx_ = nullptr;
    std::atomic<uint32_t>* core_preempt_ptrs_[8]{};
    TrampolineFn trampoline_ = nullptr;
    const uint8_t* fast_svc_stub_ = nullptr;
    std::atomic<FastSvcFn> fast_svc_fn_{nullptr};
    void* fast_svc_user_ = nullptr;
    size_t trampoline_end_offset_ = 0;
    // These cold branches have the same register contract at every site.
    // Owned by compile_mutex_ and discarded with the code epoch.
    struct SharedExits {
        const uint8_t* preempt_reg = nullptr;
        const uint8_t* preempt_pc = nullptr;
        const uint8_t* flat_lookup = nullptr;
        const uint8_t* dyn_jump = nullptr;
        const uint8_t* jmp_rcx = nullptr;
        const uint8_t* ret_miss = nullptr;
        const uint8_t* ret_mismatch = nullptr;
    } shared_exits_;
    static constexpr uint32_t kDirtyStubLimit = 64;
    const uint8_t* dirty_stubs_[2][kDirtyStubLimit + 1]{};
    // Only the compiler reads these entries, under compile_mutex_. The
    // sources are immutable until the whole code epoch is retired.
    struct Leaf {
        uint64_t pc;
        const uint8_t* source;
        uint32_t bytes;
    };
    static constexpr size_t kLeafCount = 4096;
    std::unique_ptr<Leaf[]> leaves_;
    std::atomic<uint64_t> inlined_calls_{0};
    uint32_t* flat_table_ = nullptr; // 32-bit byte offset from jit_mem_.RxBase() (0 = uncompiled; demand-paged)
    size_t flat_table_entries_ = 0;
    bool flat_table_mmapped_ = false;
    size_t flat_table_hi_ = 0;
    uint8_t flat_table_chunk_dirty_[kFlatChunkCount]{};

    static constexpr uint32_t kPreemptBitReclaim = 0x80000000u;
    struct alignas(64) CoreActiveSlot {
        std::atomic<uint32_t> active{0};
    };
    CoreActiveSlot core_active_[8]{};
    bool AnyJitCoreActive() const {
        for (uint32_t i = 0; i < 8u; ++i) {
            if (core_active_[i].active.load(std::memory_order_seq_cst) != 0u) return true;
        }
        return false;
    }
    std::atomic<bool> reclaim_requested_{false};
    std::atomic<bool> fpsr_observed_{false};
    std::atomic<bool> fpcr_exact_mode_{false};
    std::atomic<bool> fpcr_reclaim_pending_{false};
    std::atomic<uint32_t> jit_epoch_{0};
    pthread_mutex_t reclaim_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint64_t init_ns_ = 0;
    std::atomic<uint64_t> last_reclaim_ns_{0};
    uint64_t quiet_sample_ns_ = 0;
    uint64_t quiet_sample_compiles_ = 0;

    uint64_t guest_counter_hz_ = kSwitch2CounterHz;
    uint64_t normal_cntpct_mul_ = 0;
    std::atomic<uint64_t> cntpct_mul_{0}, cntpct_base_{0};
    std::atomic<uint32_t> counter_epoch_{0};

    mutable pthread_mutex_t compile_mutex_ = PTHREAD_MUTEX_INITIALIZER;
    struct PendingBranchPatch {
        int32_t* rw_disp = nullptr;
        const uint8_t* rx_next_rip = nullptr;
    };
    struct PendingPatchList {
        PendingBranchPatch inline_p[2]{};
        uint8_t inline_cnt = 0;
        std::unique_ptr<std::vector<PendingBranchPatch>> extra;
        void Push(const PendingBranchPatch& p) {
            if (inline_cnt < 2u) {
                inline_p[inline_cnt++] = p;
            } else {
                if (!extra) extra = std::make_unique<std::vector<PendingBranchPatch>>();
                if (extra->size() < 64u) extra->push_back(p);
            }
        }
    };
    struct Tier2Record {
        uint64_t entry_pc = 0;
        uint32_t flat_idx = 0;
        bool in_flat = false;
        uint32_t tier1_off = 0;
        uint32_t tier2_off = 0;
        uint32_t code_bytes = 0;
        const uint8_t* tier1_rx = nullptr;
        const uint8_t* tier2_rx = nullptr;
        Tier1EntrySite tier1_entry{};
        std::vector<Tier2OsrTarget> osr_targets;
        std::vector<PendingBranchPatch> patched_sites;
    };
    static constexpr size_t kMaxPendingPatchTargets = 131072u;
    static constexpr size_t kMaxTier1PatchTargets = 65536u;
    static constexpr size_t kHotPcTableSize = 2048u;
    static constexpr uint32_t kTier1HitShift = 12u;
    static constexpr size_t kTier1HitSlots = 1u << kTier1HitShift; // 4096 per core -> 128 KiB total
    a64_jit_internal::PatchCache<PendingPatchList, kMaxPendingPatchTargets> pending_patches_;
    a64_jit_internal::PatchCache<std::vector<PendingBranchPatch>, kMaxTier1PatchTargets> tier1_branch_sites_;
    a64_jit_internal::PatchCache<Tier1EntrySite, kMaxTier1PatchTargets> tier1_entry_sites_;
    std::unordered_map<uint64_t, Tier2Record> tier2_regions_;
    std::unique_ptr<uint32_t[]> tier1_hits_;
    struct HotPcEntry {
        uint64_t pc;
        uint32_t hits;
        uint8_t promoted;
    };
    HotPcEntry hot_pcs_[kHotPcTableSize]{};
    std::atomic<bool> tier2_seen_enabled_{false};
    std::atomic<uint64_t> tier2_promotions_{0};
    std::atomic<uint64_t> tier2_code_bytes_{0};
    std::atomic<uint64_t> compiles_{0};
    std::atomic<uint64_t> cache_hits_{0};
#ifndef MARIACHII_PUBLIC_BUILD
    std::atomic<uint64_t> cold_blocks_{0}, cold_ns_{0}, queued_ns_{0};
#endif
    uint64_t patches_applied_ = 0;
    bool initialized_ = false;
};

} // namespace mariachii::cpu

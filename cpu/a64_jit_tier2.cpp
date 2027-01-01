// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit_internal.h"

#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#endif

namespace mariachii::cpu {
using namespace a64_jit_internal;

bool A64Jit::StartTranslationPlan(const TranslationPlan::Text* text, size_t n, const char* path) {
    if (!initialized_ || !flat_table_ || !path || !*path || plan_ || !HOT_PARAM(jit_warm_plan))
        return false;
    auto plan = std::unique_ptr<TranslationPlan>(new (std::nothrow) TranslationPlan);
    if (!plan || !plan->Init(fastmem_base_, kFlatTableBase, kFlatTableMaxEntries * 4ull, text, n))
        return false;
    plan_path_ = path;
    plan_epoch_ = JitEpoch();
    plan_ = std::move(plan);
    if (!plan_->Load(path)) return true;
    warm_stop_.store(false, std::memory_order_release);
    warming_.store(true, std::memory_order_release);
    warm_started_ = pthread_create(&warm_thread_, nullptr, [](void* ctx) -> void* {
        auto* jit = static_cast<A64Jit*>(ctx);
        jit->WarmStaticRegions();
        jit->warming_.store(false, std::memory_order_release);
        return nullptr;
    }, this) == 0;
    if (!warm_started_) warming_.store(false, std::memory_order_release);
    return true;
}

void A64Jit::StopWarmup() {
    if (!warm_started_) return;
    warm_stop_.store(true, std::memory_order_release);
    pthread_join(warm_thread_, nullptr);
    warm_started_ = false;
}

void A64Jit::StartTier2Worker() {
    if (!initialized_ || tier2_thread_started_) return;
    pthread_mutex_lock(&tier2_q_mtx_);
    tier2_q_head_ = 0u;
    tier2_q_tail_ = 0u;
    tier2_bg_stop_.store(false, std::memory_order_release);
    pthread_mutex_unlock(&tier2_q_mtx_);
    tier2_thread_started_ = pthread_create(&tier2_thread_, nullptr, [](void* ctx) -> void* {
        static_cast<A64Jit*>(ctx)->Tier2WorkerLoop();
        return nullptr;
    }, this) == 0;
    if (tier2_thread_started_) {
        tier2_bg_active_.store(true, std::memory_order_release);
    }
}

void A64Jit::StopTier2Worker() {
    if (!tier2_thread_started_) return;
    tier2_bg_active_.store(false, std::memory_order_release);
    pthread_mutex_lock(&tier2_q_mtx_);
    tier2_bg_stop_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&tier2_q_cv_);
    pthread_mutex_unlock(&tier2_q_mtx_);
    pthread_join(tier2_thread_, nullptr);
    tier2_thread_started_ = false;
}

bool A64Jit::EnqueueTier2Job(uint64_t guest_pc) {
    if (!tier2_bg_active_.load(std::memory_order_acquire)) return false;
    bool enqueued = false;
    pthread_mutex_lock(&tier2_q_mtx_);
    if (!tier2_bg_stop_.load(std::memory_order_relaxed) &&
        static_cast<uint32_t>(tier2_q_tail_ - tier2_q_head_) < kTier2QueueSize) {
        const bool was_empty = (tier2_q_head_ == tier2_q_tail_);
        tier2_queue_[tier2_q_tail_ & (kTier2QueueSize - 1u)] = {guest_pc, JitEpoch()};
        ++tier2_q_tail_;
        if (was_empty) pthread_cond_signal(&tier2_q_cv_);
        enqueued = true;
    }
    pthread_mutex_unlock(&tier2_q_mtx_);
    return enqueued;
}

void A64Jit::Tier2WorkerLoop() {
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), sched::kBgAcoCpuMasks[1]);
    (void)scePthreadSetprio(pthread_self(), sched::kPrioBgAco + 5);
#endif
    for (;;) {
        Tier2Job job{};
        pthread_mutex_lock(&tier2_q_mtx_);
        while (tier2_q_head_ == tier2_q_tail_ && !tier2_bg_stop_.load(std::memory_order_acquire)) {
            pthread_cond_wait(&tier2_q_cv_, &tier2_q_mtx_);
        }
        if (tier2_bg_stop_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&tier2_q_mtx_);
            break;
        }
        job = tier2_queue_[tier2_q_head_ & (kTier2QueueSize - 1u)];
        ++tier2_q_head_;
        pthread_mutex_unlock(&tier2_q_mtx_);

        if (job.pc == 0ull || job.epoch != JitEpoch() ||
            reclaim_requested_.load(std::memory_order_acquire)) {
            continue;
        }
        // Always yield to foreground cold Tier-1 compiles so hot guest cores never queue behind Tier-2.
        bool locked = false;
        while (!tier2_bg_stop_.load(std::memory_order_acquire) &&
               !reclaim_requested_.load(std::memory_order_acquire) &&
               job.epoch == JitEpoch()) {
            if (compile_waiters_.load(std::memory_order_acquire) == 0u &&
                pthread_mutex_trylock(&compile_mutex_) == 0) {
                locked = true;
                break;
            }
            usleep(100);
        }
        if (!locked) continue;
        if (job.epoch == JitEpoch() && !reclaim_requested_.load(std::memory_order_acquire) &&
            HOT_PARAM(jit_tier2_enable) != 0u &&
            tier2_regions_.find(job.pc) == tier2_regions_.end()) {
            Tier2BuildMeta meta;
            void* compiled = CompileRegionImpl(job.pc, /*bytes_per_insn=*/512u, /*is_tier2=*/true, &meta);
            if (compiled != nullptr) {
                PublishTier2Locked(job.pc, compiled, meta);
            } else {
                HotPcEntry& he = hot_pcs_[((job.pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
                if (__atomic_load_n(&he.pc, __ATOMIC_RELAXED) == job.pc) {
                    __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
                }
            }
        }
        pthread_mutex_unlock(&compile_mutex_);
    }
}

bool A64Jit::SaveTranslationPlan() const {
    return plan_ && !warm_started_ && JitEpoch() == plan_epoch_ && plan_->Save(plan_path_.c_str());
}

void A64Jit::WarmStaticRegions() {
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), sched::kBgAcoCpuMasks[0]);
    (void)scePthreadSetprio(pthread_self(), sched::kPrioBgAco + 5);
#endif
    // No second publisher. Take the normal compilation lock for one translation
    // at a time, yield to all cold requests and stop at any invalidation.
    const size_t limit = std::min<size_t>(jit_mem_.TotalBytes() / 3u, 256u << 20);
    const uint64_t begin = platform::NowNs();
    size_t cursor = 0, built = 0;
    while (cursor < plan_->Size() && !warm_stop_.load(std::memory_order_acquire) &&
           plan_epoch_ == JitEpoch() && !reclaim_requested_.load(std::memory_order_acquire)) {
        if (jit_mem_.UsedBytes() >= limit || !HOT_PARAM(jit_warm_plan)) break;
        if (!(cursor & 127u)) {
            uint64_t free = 0;
            if (platform::GetCachedDmStats(&free) && free < (2048ull << 20)) break;
            if (platform::NowNs() - begin > 45'000'000'000ull) break;
        }
        const uint64_t pc = plan_->Pc(cursor);
        if (pc < kFlatTableBase || ((pc - kFlatTableBase) >> 2) >= flat_table_entries_) {
            ++cursor;
            continue;
        }
        const size_t idx = (pc - kFlatTableBase) >> 2;
        if (compile_waiters_.load(std::memory_order_acquire) || pthread_mutex_trylock(&compile_mutex_)) {
            usleep(100);
            continue;
        }
        if (plan_epoch_ != JitEpoch() || reclaim_requested_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&compile_mutex_);
            break;
        }
        bool ok = true;
        if (!__atomic_load_n(&flat_table_[idx], __ATOMIC_ACQUIRE)) {
            ok = CompileAndPublish(pc, /*record_in_plan=*/false) != nullptr;
            if (ok) ++built;
        }
        pthread_mutex_unlock(&compile_mutex_);
        if (!ok) break;
        if (!(++cursor & 31u)) usleep(80);
    }
    platform::Log("a64_jit: warmed %zu translations, visited %zu/%zu sites in %.1f ms",
                  built, cursor, plan_->Size(), static_cast<double>(platform::NowNs() - begin) / 1e6);
}

void* A64Jit::GetOrCompile(uint64_t guest_pc) {
    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = (flat_table_ != nullptr && guest_pc >= kFlatTableBase &&
                          ((guest_pc - kFlatTableBase) >> 2) < flat_table_entries_);
    const uint64_t flat_idx = in_flat ? ((guest_pc - kFlatTableBase) >> 2) : 0ull;
    if (in_flat) {
        if (const uint32_t off = __atomic_load_n(&flat_table_[flat_idx], __ATOMIC_ACQUIRE); off != 0u) {
#ifndef MARIACHII_PUBLIC_BUILD
            NoteWarmedBlockExecuted(guest_pc);
#endif
            return reinterpret_cast<void*>(rx_base + off);
        }
    } else if (void* existing = jit_mem_.Lookup(guest_pc)) {
        return existing;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t queued = platform::NowNs();
#endif
    compile_waiters_.fetch_add(1, std::memory_order_release);
    pthread_mutex_lock(&compile_mutex_);
    compile_waiters_.fetch_sub(1, std::memory_order_release);
#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t acquired = platform::NowNs();
    queued_ns_.fetch_add(acquired - queued, std::memory_order_relaxed);
#endif
    if (in_flat) {
        if (const uint32_t off = __atomic_load_n(&flat_table_[flat_idx], __ATOMIC_ACQUIRE); off != 0u) {
            pthread_mutex_unlock(&compile_mutex_);
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return reinterpret_cast<void*>(rx_base + off);
        }
    } else if (void* existing = jit_mem_.Lookup(guest_pc)) {
        pthread_mutex_unlock(&compile_mutex_);
        cache_hits_.fetch_add(1, std::memory_order_relaxed);
        return existing;
    }
    void* compiled = CompileAndPublish(guest_pc);
#ifndef MARIACHII_PUBLIC_BUILD
    cold_ns_.fetch_add(platform::NowNs() - acquired, std::memory_order_relaxed);
    cold_blocks_.fetch_add(1, std::memory_order_relaxed);
#endif
    pthread_mutex_unlock(&compile_mutex_);
    return compiled;
}

size_t A64Jit::Tier2RegionCount() const {
    pthread_mutex_lock(&compile_mutex_);
    const size_t cnt = tier2_regions_.size();
    pthread_mutex_unlock(&compile_mutex_);
    return cnt;
}

void* A64Jit::PublishTier2Locked(uint64_t entry_pc, void* compiled, const Tier2BuildMeta& meta) {
    if (compiled == nullptr) return nullptr;
    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = (flat_table_ != nullptr && entry_pc >= kFlatTableBase &&
                          ((entry_pc - kFlatTableBase) >> 2) < flat_table_entries_);
    const uint64_t flat_idx = in_flat ? ((entry_pc - kFlatTableBase) >> 2) : 0ull;

    Tier2Record rec;
    rec.entry_pc = entry_pc;
    rec.in_flat = in_flat;
    rec.flat_idx = static_cast<uint32_t>(flat_idx);
    rec.code_bytes = meta.code_bytes;
    rec.tier2_rx = static_cast<const uint8_t*>(compiled);
    rec.osr_targets = meta.osr_targets;

    auto old_it = tier2_regions_.find(entry_pc);
    if (old_it != tier2_regions_.end()) {
        rec.tier1_off = old_it->second.tier1_off;
        rec.tier1_rx = old_it->second.tier1_rx;
        rec.tier1_entry = old_it->second.tier1_entry;
        rec.patched_sites = std::move(old_it->second.patched_sites);
        tier2_code_bytes_.fetch_sub(old_it->second.code_bytes, std::memory_order_relaxed);
    } else {
        if (in_flat) {
            rec.tier1_off = __atomic_load_n(&flat_table_[flat_idx], __ATOMIC_ACQUIRE);
            if (rec.tier1_off != 0u) rec.tier1_rx = reinterpret_cast<const uint8_t*>(rx_base + rec.tier1_off);
        } else {
            rec.tier1_rx = static_cast<const uint8_t*>(jit_mem_.Lookup(entry_pc));
        }
        if (in_flat) rec.tier1_entry = tier1_entry_sites_.Take(static_cast<uint32_t>(flat_idx));
    }

    auto apply_atomic_patch = [&](const PendingBranchPatch& ps, const void* target) {
        if (ps.rw_disp == nullptr || ps.rx_next_rip == nullptr || target == nullptr) return false;
        const int64_t rel = reinterpret_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(ps.rx_next_rip);
        if (rel >= INT32_MIN && rel <= INT32_MAX) {
            __atomic_store_n(ps.rw_disp, static_cast<int32_t>(rel), __ATOMIC_RELEASE);
            ++patches_applied_;
            return true;
        }
        return false;
    };

    bool published_flat = false;
    if (in_flat) {
        const uintptr_t comp_addr = reinterpret_cast<uintptr_t>(compiled);
        const uintptr_t rel_off = (comp_addr > rx_base) ? (comp_addr - rx_base) : 0u;
        if (rel_off > 0u && rel_off <= UINT32_MAX) {
            rec.tier2_off = static_cast<uint32_t>(rel_off);
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&flat_table_[flat_idx], rec.tier2_off, __ATOMIC_RELEASE);
            if (flat_idx + 1u > flat_table_hi_) flat_table_hi_ = static_cast<size_t>(flat_idx + 1u);
            const size_t cidx = static_cast<size_t>(flat_idx >> kFlatChunkShift);
            if (cidx < kFlatChunkCount) flat_table_chunk_dirty_[cidx] = 1u;
            jit_mem_.NotePublishedBlock();
            published_flat = true;

            auto redirect = [&](const PendingBranchPatch& ps) {
                if (apply_atomic_patch(ps, compiled)) rec.patched_sites.push_back(ps);
            };
            const auto pending = pending_patches_.Take(rec.flat_idx);
            for (uint8_t i = 0; i < pending.inline_cnt; ++i) redirect(pending.inline_p[i]);
            if (pending.extra) for (const auto& ps : *pending.extra) redirect(ps);
            for (const auto& ps : tier1_branch_sites_.Take(rec.flat_idx)) redirect(ps);
            if (rec.tier1_entry.rw_disp != nullptr) {
                PendingBranchPatch ep{rec.tier1_entry.rw_disp, rec.tier1_entry.rx_next_rip};
                apply_atomic_patch(ep, compiled);
            }
        }
    }
    if (!published_flat) {
        jit_mem_.Publish(entry_pc, compiled, /*overwrite=*/true);
    }

    tier2_regions_[entry_pc] = std::move(rec);
    compiles_.fetch_add(1, std::memory_order_relaxed);
    tier2_promotions_.fetch_add(1, std::memory_order_relaxed);
    tier2_code_bytes_.fetch_add(meta.code_bytes, std::memory_order_relaxed);
    hot::GlobalHotConfig().RecordJitTier2Promotion();
    return compiled;
}

void* A64Jit::CompileRegionTier2(uint64_t entry_pc, size_t bytes_per_insn) {
    if (!initialized_) return nullptr;
    pthread_mutex_lock(&compile_mutex_);
    auto existing = tier2_regions_.find(entry_pc);
    if (existing != tier2_regions_.end() && existing->second.tier2_rx != nullptr) {
        void* rx = const_cast<void*>(static_cast<const void*>(existing->second.tier2_rx));
        pthread_mutex_unlock(&compile_mutex_);
        return rx;
    }
    Tier2BuildMeta meta;
    void* compiled = CompileRegionImpl(entry_pc, bytes_per_insn, /*is_tier2=*/true, &meta);
    if (compiled != nullptr) {
        compiled = PublishTier2Locked(entry_pc, compiled, meta);
        HotPcEntry& he = hot_pcs_[((entry_pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
        __atomic_store_n(&he.pc, entry_pc, __ATOMIC_RELAXED);
        __atomic_store_n(&he.promoted, 1u, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&compile_mutex_);
    return compiled;
}

void* A64Jit::PromoteFromLoop(uint32_t core_id, uint64_t entry_pc, uint64_t loop_pc, uint32_t slot) {
    if (!initialized_ || !tier1_hits_) return nullptr;
    const uint32_t c = core_id & 7u;
    const uint32_t idx = (c << kTier1HitShift) | (slot & (kTier1HitSlots - 1u));
    int32_t* cnt_ptr = reinterpret_cast<int32_t*>(&tier1_hits_[idx]);
    const int32_t cur = __atomic_load_n(cnt_ptr, __ATOMIC_RELAXED);

    const uint32_t threshold = std::max<uint32_t>(1u, HOT_PARAM(jit_tier2_threshold));
    const bool enabled = (HOT_PARAM(jit_tier2_enable) != 0u) || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit);
    if (!enabled) {
        if (cur < 0) {
            __atomic_store_n(cnt_ptr, static_cast<int32_t>(threshold > 1u ? threshold - 1u : 0u), __ATOMIC_RELAXED);
        }
        return nullptr;
    }

    if (cur < 0 && threshold > 1u) {
        if (pthread_mutex_trylock(&compile_mutex_) == 0) {
            auto it = tier2_regions_.find(entry_pc);
            const uint8_t* osr = nullptr;
            if (it != tier2_regions_.end()) {
                for (const auto& t : it->second.osr_targets) {
                    if (t.loop_pc == loop_pc) { osr = t.osr_rx; break; }
                }
            }
            pthread_mutex_unlock(&compile_mutex_);
            if (osr != nullptr) {
                __atomic_store_n(cnt_ptr, 0x3FFFFFFF, __ATOMIC_RELAXED);
                return const_cast<uint8_t*>(osr);
            }
        }
        __atomic_store_n(cnt_ptr, static_cast<int32_t>(threshold - 1u), __ATOMIC_RELAXED);
        return nullptr;
    }

    if (tier2_bg_active_.load(std::memory_order_acquire)) {
        if (pthread_mutex_trylock(&compile_mutex_) == 0) {
            auto it = tier2_regions_.find(entry_pc);
            const uint8_t* osr = nullptr;
            if (it != tier2_regions_.end()) {
                for (const auto& t : it->second.osr_targets) {
                    if (t.loop_pc == loop_pc) {
                        osr = t.osr_rx;
                        break;
                    }
                }
                pthread_mutex_unlock(&compile_mutex_);
                __atomic_store_n(cnt_ptr, 0x3FFFFFFF, __ATOMIC_RELAXED);
                return const_cast<uint8_t*>(osr);
            }
            pthread_mutex_unlock(&compile_mutex_);
        }
        HotPcEntry& he = hot_pcs_[((entry_pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
        if (__atomic_load_n(&he.pc, __ATOMIC_RELAXED) != entry_pc) {
            __atomic_store_n(&he.pc, entry_pc, __ATOMIC_RELAXED);
            __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
        }
        uint8_t expected = 0u;
        if (__atomic_compare_exchange_n(&he.promoted, &expected, 1u, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            if (!EnqueueTier2Job(entry_pc)) {
                __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
            }
        }
        __atomic_store_n(cnt_ptr, static_cast<int32_t>(std::max<uint32_t>(threshold, 32u)), __ATOMIC_RELAXED);
        return nullptr;
    }

    pthread_mutex_lock(&compile_mutex_);
    auto it = tier2_regions_.find(entry_pc);
    if (it == tier2_regions_.end()) {
        Tier2BuildMeta meta;
        void* compiled = CompileRegionImpl(entry_pc, /*bytes_per_insn=*/512u, /*is_tier2=*/true, &meta);
        if (compiled != nullptr) {
            PublishTier2Locked(entry_pc, compiled, meta);
            HotPcEntry& he = hot_pcs_[((entry_pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
            __atomic_store_n(&he.pc, entry_pc, __ATOMIC_RELAXED);
            __atomic_store_n(&he.promoted, 1u, __ATOMIC_RELEASE);
            it = tier2_regions_.find(entry_pc);
        }
    }
    const uint8_t* osr = nullptr;
    if (it != tier2_regions_.end()) {
        for (const auto& t : it->second.osr_targets) {
            if (t.loop_pc == loop_pc) {
                osr = t.osr_rx;
                break;
            }
        }
    }
    __atomic_store_n(cnt_ptr, 0x3FFFFFFF, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&compile_mutex_);
    return const_cast<uint8_t*>(osr);
}

#ifndef MARIACHII_PUBLIC_BUILD
void A64Jit::ClearWarmChunks() {
    // Reclaim runs with all JIT cores quiescent and the compiler locked.
    for (auto& chunk : warmed_chunks_) delete chunk.exchange(nullptr, std::memory_order_relaxed);
}

void A64Jit::NoteWarmedBlockCompiled(uint64_t guest_pc) {
    const uint64_t idx = (guest_pc - kFlatTableBase) >> 2;
    if (idx >= flat_table_entries_ || (guest_pc & 3u)) return;
    auto& slot = warmed_chunks_[idx >> kFlatChunkShift];
    WarmChunk* chunk = slot.load(std::memory_order_acquire);
    if (!chunk) {
        auto* fresh = new (std::nothrow) WarmChunk{};
        if (!fresh) return;
        if (slot.compare_exchange_strong(chunk, fresh, std::memory_order_acq_rel)) chunk = fresh;
        else delete fresh;
    }
    chunk->Word(idx).fetch_or(1ull << (idx & 63u), std::memory_order_relaxed);
    warmed_blocks_.fetch_add(1u, std::memory_order_relaxed);
}

void A64Jit::NoteWarmedBlockExecuted(uint64_t guest_pc) {
    const uint64_t idx = (guest_pc - kFlatTableBase) >> 2;
    if (idx >= flat_table_entries_ || (guest_pc & 3u)) return;
    auto* chunk = warmed_chunks_[idx >> kFlatChunkShift].load(std::memory_order_acquire);
    if (!chunk) return;
    auto& word = chunk->Word(idx);
    const uint64_t bit = 1ull << (idx & 63u);
    if ((word.load(std::memory_order_relaxed) & bit) &&
        (word.fetch_and(~bit, std::memory_order_relaxed) & bit)) {
        warmed_blocks_executed_.fetch_add(1u, std::memory_order_relaxed);
    }
}
#endif

void* A64Jit::CompileAndPublish(uint64_t guest_pc, bool record_in_plan) {
    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = flat_table_ && guest_pc >= kFlatTableBase &&
                         ((guest_pc - kFlatTableBase) >> 2) < flat_table_entries_;
    const uint64_t flat_idx = in_flat ? ((guest_pc - kFlatTableBase) >> 2) : 0;
    Tier2BuildMeta meta;
    void* compiled = CompileRegionImpl(guest_pc, /*bytes_per_insn=*/256u, /*is_tier2=*/false, &meta);
    if (compiled != nullptr) {
        bool published_flat = false;
        if (in_flat) {
            const uintptr_t comp_addr = reinterpret_cast<uintptr_t>(compiled);
            const uintptr_t rel_off = (comp_addr > rx_base) ? (comp_addr - rx_base) : 0u;
            if (rel_off > 0u && rel_off <= UINT32_MAX) {
                if (meta.entry_site.rw_disp != nullptr) {
                    tier1_entry_sites_.GetOrInsert(static_cast<uint32_t>(flat_idx)) = meta.entry_site;
                }
#ifndef MARIACHII_PUBLIC_BUILD
                // Publish the counter bit before another core can enter through the flat table.
                if (!record_in_plan) NoteWarmedBlockCompiled(guest_pc);
#endif
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&flat_table_[flat_idx], static_cast<uint32_t>(rel_off), __ATOMIC_RELEASE);
                if (flat_idx + 1u > flat_table_hi_) flat_table_hi_ = static_cast<size_t>(flat_idx + 1u);
                const size_t cidx = static_cast<size_t>(flat_idx >> kFlatChunkShift);
                if (cidx < kFlatChunkCount) flat_table_chunk_dirty_[cidx] = 1u;
                jit_mem_.NotePublishedBlock();
                published_flat = true;
                auto pending = pending_patches_.Take(static_cast<uint32_t>(flat_idx));
                if (pending.inline_cnt) {
                    auto apply_patch = [&](const PendingBranchPatch& ps) {
                        const int64_t rel = reinterpret_cast<intptr_t>(compiled) -
                                            (reinterpret_cast<intptr_t>(ps.rx_next_rip));
                        if (rel >= INT32_MIN && rel <= INT32_MAX) {
                            __atomic_store_n(ps.rw_disp, static_cast<int32_t>(rel), __ATOMIC_RELEASE);
                            ++patches_applied_;
                        }
                    };
                    for (uint8_t i = 0; i < pending.inline_cnt; ++i) apply_patch(pending.inline_p[i]);
                    if (pending.extra) for (const auto& ps : *pending.extra) apply_patch(ps);
                }
            }
        }
        if (!published_flat) {
            if (!jit_mem_.Publish(guest_pc, compiled) && jit_mem_.Lookup(guest_pc) == nullptr) {
                static std::atomic<uint32_t> s_sat_logs{0u};
                if (s_sat_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                    platform::Log("a64_jit: hash table publish saturated at pc=0x%llx used=%.1f MiB",
                                  static_cast<unsigned long long>(guest_pc),
                                  static_cast<double>(jit_mem_.UsedBytes()) / (1024.0 * 1024.0));
                }
            }
        }
        if (record_in_plan && plan_ && plan_epoch_ == JitEpoch()) plan_->Note(guest_pc);
        compiles_.fetch_add(1, std::memory_order_relaxed);
    }
    return compiled;
}

void* A64Jit::MaybePromoteTier2(uint64_t guest_pc, uint32_t core_id) {
    HotPcEntry& he = hot_pcs_[((guest_pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
    const uint64_t cur_pc = __atomic_load_n(&he.pc, __ATOMIC_RELAXED);
    uint32_t hits = 1u;
    uint8_t promoted = 0u;
    if (cur_pc != guest_pc) {
        __atomic_store_n(&he.pc, guest_pc, __ATOMIC_RELAXED);
        __atomic_store_n(&he.hits, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
    } else {
        hits = __atomic_load_n(&he.hits, __ATOMIC_RELAXED);
        if (hits < UINT32_MAX) {
            ++hits;
            __atomic_store_n(&he.hits, hits, __ATOMIC_RELAXED);
        }
        promoted = __atomic_load_n(&he.promoted, __ATOMIC_ACQUIRE);
    }
    if (promoted != 0u) {
        return nullptr;
    }

    bool promote = (HOT_PARAM(jit_tier2_enable) != 0u) && (hits >= HOT_PARAM(jit_tier2_threshold));
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit)) {
        bool hot_ok = false;
        bool hot_prom = false;
        (void)core_id;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::JitTier2Emit, hot::HotJitOps,
            static_cast<uint32_t>(hot::HotReaderId::GuestCore0) + (core_id % 6u),
            should_promote_tier2, hot_ok, hot_prom, guest_pc, hits, 32u);
        if (hot_ok) {
            promote = hot_prom;
        }
    }
    if (!promote) {
        return nullptr;
    }

    uint8_t expected = 0u;
    if (!__atomic_compare_exchange_n(&he.promoted, &expected, 1u, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return nullptr;
    }

    if (tier2_bg_active_.load(std::memory_order_acquire)) {
        if (!EnqueueTier2Job(guest_pc)) {
            __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
        }
        return nullptr;
    }

    pthread_mutex_lock(&compile_mutex_);
    if (auto existing = tier2_regions_.find(guest_pc);
        existing != tier2_regions_.end() && existing->second.tier2_rx != nullptr) {
        void* rx = const_cast<void*>(static_cast<const void*>(existing->second.tier2_rx));
        pthread_mutex_unlock(&compile_mutex_);
        return rx;
    }
    Tier2BuildMeta meta;
    void* compiled = CompileRegionImpl(guest_pc, /*bytes_per_insn=*/512u, /*is_tier2=*/true, &meta);
    if (compiled != nullptr) {
        compiled = PublishTier2Locked(guest_pc, compiled, meta);
    } else {
        __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&compile_mutex_);
    return compiled;
}



namespace a64_jit_internal {

bool IsCleanBorrowInsn(uint32_t insn, bool exact_fp, bool vector_fast,
                       uint32_t* gpr_mask, uint32_t* v_mask,
                       uint16_t* gpr_freq, uint16_t* v_freq) {
    auto rn = [&]() { return (insn >> 5) & 31u; };
    auto rm = [&]() { return (insn >> 16) & 31u; };
    auto rd = [&]() { return insn & 31u; };
    auto ra = [&]() { return (insn >> 10) & 31u; };

    if (insn == 0xD503201Fu || (insn & 0xFFFFF01Fu) == 0xD503301Fu) return true; // NOP / barriers
    if ((insn & 0xFC000000u) == 0x14000000u) return true; // B
    if ((insn & 0xFF000010u) == 0x54000000u) return true; // B.cond
    if ((insn & 0x7E000000u) == 0x34000000u || (insn & 0x7E000000u) == 0x36000000u) {
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x1F000000u) == 0x10000000u || (insn & 0x1F800000u) == 0x12800000u) {
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x1F000000u) == 0x11000000u || (insn & 0x1F800000u) == 0x12000000u ||
        (insn & 0x1F800000u) == 0x13000000u || (insn & 0x1F800000u) == 0x13800000u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        if ((insn & 0x1F800000u) == 0x13800000u) NoteGpr(rm(), gpr_mask, gpr_freq);
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x1F000000u) == 0x0A000000u || (insn & 0x1F000000u) == 0x0B000000u ||
        (insn & 0x1FE00800u) == 0x1A800000u || (insn & 0x1FE0FC00u) == 0x1A000000u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        NoteGpr(rm(), gpr_mask, gpr_freq);
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x3FE00410u) == 0x3A400000u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        if (((insn >> 11) & 1u) == 0u) NoteGpr(rm(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x5FE00000u) == 0x1AC00000u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        NoteGpr(rm(), gpr_mask, gpr_freq);
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x5FFF0000u) == 0x5AC00000u && ((insn >> 10) & 63u) <= 5u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x1F000000u) == 0x1B000000u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        NoteGpr(rm(), gpr_mask, gpr_freq);
        NoteGpr(ra(), gpr_mask, gpr_freq);
        NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x3B000000u) == 0x18000000u) {
        if ((insn >> 26) & 1u) NoteVreg(rd(), v_mask, v_freq);
        else NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x3A000000u) == 0x28000000u) {
        const uint32_t rt2 = (insn >> 10) & 31u;
        NoteGpr(rn(), gpr_mask, gpr_freq);
        if ((insn >> 26) & 1u) { NoteVreg(rd(), v_mask, v_freq); NoteVreg(rt2, v_mask, v_freq); }
        else { NoteGpr(rd(), gpr_mask, gpr_freq); NoteGpr(rt2, gpr_mask, gpr_freq); }
        return true;
    }
    if ((insn & 0x3B000000u) == 0x39000000u ||
        ((insn & 0x3B200000u) == 0x38000000u && ((insn >> 10) & 3u) != 2u)) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        if ((insn >> 26) & 1u) NoteVreg(rd(), v_mask, v_freq);
        else NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    if ((insn & 0x3B200C00u) == 0x38200800u) {
        NoteGpr(rn(), gpr_mask, gpr_freq);
        NoteGpr(rm(), gpr_mask, gpr_freq);
        if ((insn >> 26) & 1u) NoteVreg(rd(), v_mask, v_freq);
        else NoteGpr(rd(), gpr_mask, gpr_freq);
        return true;
    }
    // Pure integer NEON, bit-moves, FCSEL, and single-struct loads/stores never depend on exact_fp.
    if ((insn & 0x9F20FC00u) == 0x0E201C00u ||
        ((insn & 0x9F20FC00u) == 0x0E208400u && ((((insn >> 30) & 1u) != 0u) || (((insn >> 22) & 3u) < 3u))) ||
        ((insn & 0xBF20FC00u) == 0x0E209C00u && ((insn >> 29) & 1u) == 0u &&
         (((insn >> 22) & 3u) == 1u || ((insn >> 22) & 3u) == 2u))) {
        NoteVreg(rn(), v_mask, v_freq);
        NoteVreg(rm(), v_mask, v_freq);
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    if ((insn & 0x9FF80C00u) == 0x0F000400u) {
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    // Scalar FMOV (GPR <-> S/D/H/D[1]) and bit-exact unary FMOV/FABS/FNEG (S/D) + FCSEL (S/D/H)
    if ((insn & 0x7F20FC00u) == 0x1E200000u) {
        const bool sf = ((insn >> 31) & 1u) != 0u;
        const uint32_t ftype = (insn >> 22) & 3u;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        if ((ftype <= 1u || ftype == 3u) && rmode_op == 0x07u) { // FMOV S/D/H, W/X
            NoteGpr(rn(), gpr_mask, gpr_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        if ((ftype <= 1u || ftype == 3u) && rmode_op == 0x06u) { // FMOV W/X, S/D/H
            NoteVreg(rn(), v_mask, v_freq);
            NoteGpr(rd(), gpr_mask, gpr_freq);
            return true;
        }
        if (ftype == 2u && sf && (rmode_op == 0x0Eu || rmode_op == 0x0Fu)) { // FMOV Xd, Vn.D[1] / Vd.D[1], Xn
            if (rmode_op == 0x0Eu) { NoteVreg(rn(), v_mask, v_freq); NoteGpr(rd(), gpr_mask, gpr_freq); }
            else { NoteGpr(rn(), gpr_mask, gpr_freq); NoteVreg(rd(), v_mask, v_freq); }
            return true;
        }
        if (!exact_fp && ftype <= 1u && (rmode_op == 0x02u || rmode_op == 0x03u)) { // SCVTF / UCVTF
            NoteGpr(rn(), gpr_mask, gpr_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        if (!exact_fp && ftype <= 1u &&
            (rmode_op == 0x00u || rmode_op == 0x04u || rmode_op == 0x08u || rmode_op == 0x10u || rmode_op == 0x18u ||
             (!sf && (rmode_op == 0x01u || rmode_op == 0x05u || rmode_op == 0x09u || rmode_op == 0x11u || rmode_op == 0x19u)))) {
            // FCVT{N,A,P,M,Z}{S,U} (inline cvttss2si/cvttsd2si; rare overflow cold stub flushes/reloads pinned V)
            NoteVreg(rn(), v_mask, v_freq);
            NoteGpr(rd(), gpr_mask, gpr_freq);
            return true;
        }
    }
    if ((insn & 0xFF207C00u) == 0x1E204000u) {
        const uint32_t ftype = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (ftype <= 1u && opc <= 2u) { // FMOV / FABS / FNEG (S/D)
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    if ((insn & 0xFF200C00u) == 0x1E200C00u && ((insn >> 22) & 3u) != 2u) { // FCSEL (S/D/H)
        NoteVreg(rn(), v_mask, v_freq);
        NoteVreg(rm(), v_mask, v_freq);
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    // 28h. AdvSIMD Copy: DUP (general/element), INS (general/element), UMOV, SMOV
    if ((insn & 0x9FE08400u) == 0x0E000400u) {
        const uint32_t imm5 = (insn >> 16) & 0x1Fu;
        if ((imm5 & 0xFu) != 0u) {
            const bool is_q = ((insn >> 30) & 1u) != 0u;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            if (op == 0u && (imm4 == 1u || imm4 == 3u)) {
                NoteGpr(rn(), gpr_mask, gpr_freq);
                NoteVreg(rd(), v_mask, v_freq);
                return true;
            }
            if (op == 0u && (imm4 == 5u || imm4 == 7u)) {
                NoteVreg(rn(), v_mask, v_freq);
                NoteGpr(rd(), gpr_mask, gpr_freq);
                return true;
            }
            if ((op == 0u && imm4 == 0u) || (op == 1u && is_q)) {
                NoteVreg(rn(), v_mask, v_freq);
                NoteVreg(rd(), v_mask, v_freq);
                return true;
            }
        }
    }
    // 28i. AdvSIMD Load/Store Single Structure: LD1/ST1/LD1R..LD4R
    if ((insn & 0xBF9F0000u) == 0x0D000000u || (insn & 0xBF800000u) == 0x0D800000u) {
        const bool post_idx = ((insn >> 23) & 1u) != 0u;
        const bool is_load = ((insn >> 22) & 1u) != 0u;
        const uint32_t r_bit = (insn >> 21) & 1u;
        const uint32_t opc = (insn >> 13) & 7u;
        const uint32_t s_bit = (insn >> 12) & 1u;
        const uint32_t sz = (insn >> 10) & 3u;
        const uint32_t scale_grp = opc >> 1;
        const bool valid_single =
            (scale_grp == 0u) ||
            (scale_grp == 1u && (sz & 1u) == 0u) ||
            (scale_grp == 2u && ((sz & 1u) == 0u || s_bit == 0u)) ||
            (scale_grp == 3u && is_load);
        if (valid_single) {
            const uint32_t regs = (((opc & 1u) << 1) | r_bit) + 1u;
            NoteGpr(rn(), gpr_mask, gpr_freq);
            if (post_idx && rm() != 31u) NoteGpr(rm(), gpr_mask, gpr_freq);
            for (uint32_t r = 0u; r < regs; ++r) NoteVreg((rd() + r) & 31u, v_mask, v_freq);
            return true;
        }
    }
    // 28m. AdvSIMD Permute: ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 (B/H/S/D)
    if ((insn & 0xBF208C00u) == 0x0E000800u) {
        const bool is_q = ((insn >> 30) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 7u;
        if ((opc == 1u || opc == 2u || opc == 3u || opc == 5u || opc == 6u || opc == 7u) &&
            (sz <= 2u || (sz == 3u && is_q))) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28t. AdvSIMD EXT (8B / 16B)
    if ((insn & 0xBFE08400u) == 0x2E000000u) {
        NoteVreg(rn(), v_mask, v_freq);
        NoteVreg(rm(), v_mask, v_freq);
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    // 28o. AdvSIMD CNT (8B/16B), REV64/REV32/REV16/NOT (excl. RBIT), ADDV/SMAXV/UMAXV/SMINV/UMINV 4S
    if ((insn & 0xBFFFFC00u) == 0x0E205800u) { // CNT
        NoteVreg(rn(), v_mask, v_freq);
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
        const bool is_u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 0x1Fu;
        if (opc == 0x00u || (opc == 0x01u && !is_u) || (opc == 0x05u && is_u && sz == 0u)) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        // 28y. XTN/XTN2 (sz <= 2), SQXTUN/SQXTN/UQXTN (sz <= 1)
        if ((opc == 0x12u && !is_u && sz <= 2u) ||
            (((opc == 0x12u && is_u) || opc == 0x14u) && sz <= 1u)) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        // 28v2. 2-Reg Misc Int inlined ops (ABS/NEG/CM* #0, plus SADDLP/UADDLP/SADALP/UADALP under vector_fast)
        if (sz <= 2u && (opc == 0x08u || opc == 0x09u || (opc == 0x0Au && !is_u) || opc == 0x0Bu ||
                         (vector_fast && (opc == 0x02u || opc == 0x06u)))) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    if ((insn & 0x9F3E0C00u) == 0x0E300800u) {
        const bool is_q = ((insn >> 30) & 1u) != 0u;
        const bool is_u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 0x1Fu;
        if (is_q && sz == 2u && ((opc == 0x1Bu && !is_u) || opc == 0x0Au || opc == 0x1Au)) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28s. AdvSIMD SSHLL/USHLL/SHLL
    if (((insn & 0x9F80FC00u) == 0x0F00A400u && ((insn >> 19) & 0x7u) != 0u) ||
        ((insn & 0xBF3FFC00u) == 0x2E213800u && ((insn >> 22) & 3u) <= 2u)) {
        NoteVreg(rn(), v_mask, v_freq);
        NoteVreg(rd(), v_mask, v_freq);
        return true;
    }
    // 28s2. AdvSIMD Vector Shift by Immediate (inlined paths only)
    if ((insn & 0x9F800400u) == 0x0F000400u && ((insn >> 19) & 0xFu) != 0u) {
        const bool is_u = ((insn >> 29) & 1u) != 0u;
        const uint32_t immh = (insn >> 19) & 0xFu;
        const uint32_t opc = (insn >> 11) & 0x1Fu;
        const int esize = (immh & 8u) ? 8 : ((immh & 4u) ? 4 : ((immh & 2u) ? 2 : 1));
        const bool shrn_ok = vector_fast && !is_u && immh < 8u && (opc == 0x10u || opc == 0x11u);
        const bool qshrn_ok = immh >= 1u && immh <= 3u &&
                              ((opc == 0x12u || opc == 0x13u) || (is_u && (opc == 0x10u || opc == 0x11u)));
        const bool basic_ok = esize >= 2 && ((opc == 0x0Au && !is_u) || (opc == 0x00u && (is_u || esize <= 4)));
        const bool ext_ok = esize <= 4 &&
                            ((esize == 1 && ((opc == 0x0Au && !is_u) || opc == 0x00u)) ||
                             opc == 0x02u || opc == 0x04u || opc == 0x06u);
        const bool ins_ok = is_u && (opc == 0x0Au || opc == 0x08u);
        if (shrn_ok || qshrn_ok || basic_ok || ext_ok || ins_ok) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28s3. AdvSIMD Table Lookup (TBL / TBX)
    if ((insn & 0xBFE08C00u) == 0x0E000000u) {
        const uint32_t len = ((insn >> 13) & 3u) + 1u;
        const bool is_tbx = ((insn >> 12) & 1u) != 0u;
        if (((len == 1u || len == 2u) && !is_tbx) || vector_fast) {
            for (uint32_t i = 0u; i < len; ++i) NoteVreg((rn() + i) & 31u, v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28z. AdvSIMD Three Different (inlined integer ops only)
    if ((insn & 0x9F200C00u) == 0x0E200000u) {
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 0xFu;
        if (sz != 3u &&
            (opc == 0x0u || opc == 0x1u || opc == 0x2u || opc == 0x3u ||
             opc == 0x4u || opc == 0x6u || ((opc == 0x5u || opc == 0x7u) && sz <= 1u) ||
             opc == 0x8u || opc == 0xAu || opc == 0xCu)) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28s4. AdvSIMD Vector x Indexed Element (inlined integer ops)
    if ((insn & 0x9F000400u) == 0x0F000000u) {
        const bool u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 12) & 0xFu;
        if ((size_t{sz} == 1u || size_t{sz} == 2u) &&
            ((!u && (opc == 0x8u || opc == 0x0u || opc == 0x4u)) ||
             opc == 0xAu || opc == 0x2u || opc == 0x6u ||
             (sz == 1u && !u && (opc == 0xCu || opc == 0xDu)))) {
            const uint32_t rm_el = (sz == 1u) ? ((insn >> 16) & 0xFu)
                                              : ((((insn >> 20) & 1u) << 4) | ((insn >> 16) & 0xFu));
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm_el, v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28q. AdvSIMD 3-Same Integer (all 100%-inlined vector paths)
    if ((insn & 0x9F200400u) == 0x0E200400u) {
        const bool is_q = ((insn >> 30) & 1u) != 0u;
        const bool is_u = ((insn >> 29) & 1u) != 0u;
        const uint32_t sz = (insn >> 22) & 3u;
        const uint32_t opc = (insn >> 11) & 0x1Fu;
        const bool ok =
            (opc == 0x11u && (sz <= 2u || is_q)) ||
            ((opc == 0x06u || opc == 0x07u) && sz <= 2u) ||
            (((opc == 0x13u && !is_u) || opc == 0x12u) && (sz == 1u || sz == 2u)) ||
            (opc == 0x08u && sz == 2u) ||
            ((opc == 0x00u || opc == 0x02u || opc == 0x04u) && sz <= 2u) ||
            ((opc == 0x01u || opc == 0x05u) && sz <= 1u) ||
            ((opc == 0x0Eu || opc == 0x0Fu) && sz <= 2u) ||
            ((opc == 0x0Cu || opc == 0x0Du) && sz <= 2u) ||
            (opc == 0x16u && sz == 1u) ||
            (opc == 0x17u && !is_u && (sz <= 2u || is_q)) ||
            ((opc == 0x14u || opc == 0x15u) && sz <= 2u);
        if (ok) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    // 28r. AdvSIMD Load/Store Multiple Structures (inlined paths only)
    if ((insn & 0xBFBF0000u) == 0x0C000000u || (insn & 0xBFA00000u) == 0x0C800000u) {
        const bool is_q = ((insn >> 30) & 1u) != 0u;
        const bool post_idx = ((insn >> 23) & 1u) != 0u;
        const bool is_load = ((insn >> 22) & 1u) != 0u;
        const uint32_t opc = (insn >> 12) & 0xFu;
        const uint32_t sz = (insn >> 10) & 3u;
        uint32_t nregs = 0u;
        if (opc == 0x7u) nregs = 1u;
        else if (opc == 0xAu) nregs = 2u;
        else if (opc == 0x6u) nregs = 3u;
        else if (opc == 0x2u) nregs = 4u;
        else if (opc == 0x8u && sz <= 2u) nregs = 2u;
        else if (opc == 0x4u && sz == 2u) nregs = 3u;
        else if (opc == 0x0u && (sz <= 1u || (sz == 2u && (is_load || is_q)))) nregs = 4u;
        if (nregs > 0u) {
            NoteGpr(rn(), gpr_mask, gpr_freq);
            if (post_idx && rm() != 31u) NoteGpr(rm(), gpr_mask, gpr_freq);
            for (uint32_t r = 0u; r < nregs; ++r) NoteVreg((rd() + r) & 31u, v_mask, v_freq);
            return true;
        }
    }
    if (!exact_fp) {
        const uint32_t ftype = (insn >> 22) & 3u;
        if ((insn & 0x9F200400u) == 0x0E200400u) {
            const uint32_t op_key = insn & 0xBFE0FC00u;
            if (op_key == 0x0E20D400u || op_key == 0x0EA0D400u || op_key == 0x2E20DC00u ||
                op_key == 0x2E20FC00u || op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u ||
                op_key == 0x0E20E400u || op_key == 0x2E20E400u || op_key == 0x2EA0E400u ||
                op_key == 0x0E60D400u || op_key == 0x0EE0D400u || op_key == 0x2E60DC00u ||
                op_key == 0x2E60FC00u || op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u) {
                NoteVreg(rn(), v_mask, v_freq);
                NoteVreg(rm(), v_mask, v_freq);
                NoteVreg(rd(), v_mask, v_freq);
                return true;
            }
        }
        if ((insn & 0x9F000400u) == 0x0F000000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t u = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            if (!u && sz == 2u && (opc == 0x1u || opc == 0x5u || opc == 0x9u)) {
                const uint32_t rm_idx = (((insn >> 20) & 1u) << 4) | ((insn >> 16) & 0xFu);
                NoteVreg(rn(), v_mask, v_freq);
                NoteVreg(rm_idx, v_mask, v_freq);
                NoteVreg(rd(), v_mask, v_freq);
                return true;
            }
        }
        if ((insn & 0xFF200C00u) == 0x1E200800u && ftype <= 1u && ((insn >> 12) & 0xFu) <= 8u) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        if ((insn & 0xFF800000u) == 0x1F000000u && ftype <= 1u) {
            NoteVreg(rn(), v_mask, v_freq);
            NoteVreg(rm(), v_mask, v_freq);
            NoteVreg(ra(), v_mask, v_freq);
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
        if ((insn & 0xFF20FC07u) == 0x1E202000u && ftype <= 1u) {
            NoteVreg(rn(), v_mask, v_freq);
            if (((insn >> 3) & 1u) == 0u) NoteVreg(rm(), v_mask, v_freq);
            return true;
        }
        if ((insn & 0xFF201FE0u) == 0x1E201000u && ftype <= 1u) {
            NoteVreg(rd(), v_mask, v_freq);
            return true;
        }
    }
    return false;
}

Tier2RegionPlan AnalyzeTier2Region(const uint32_t* code, size_t count, bool exact_fp, bool vector_fast) {
    Tier2RegionPlan plan;
    plan.scope_start_at.assign(count, -1);
    plan.scope_of.assign(count, -1);
    plan.in_preds.resize(count);
    plan.has_call_entry.assign(count, 0u);

    struct BackSpan { size_t hdr; size_t tail; };
    std::vector<BackSpan> raw_loops;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t wi = code[i];
        if ((wi & 0xFC000000u) == 0x94000000u) { // BL
            const int64_t call_tidx = static_cast<int64_t>(i) + SignExtend(wi & 0x03FFFFFFu, 26);
            if (call_tidx >= 0 && call_tidx < static_cast<int64_t>(count)) {
                const size_t ct = static_cast<size_t>(call_tidx);
                plan.has_call_entry[ct] = 1u;
                if (plan.in_preds[ct].size() < 4u) {
                    plan.in_preds[ct].push_back({i, true});
                }
            }
        }
        int64_t tidx = -1;
        bool falls = true;
        GetDirectBranchTarget(code, count, i, &tidx, &falls);
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            const size_t t = static_cast<size_t>(tidx);
            if (plan.in_preds[t].size() < 4u) {
                plan.in_preds[t].push_back({i, true});
            }
            if (t <= i) {
                raw_loops.push_back({t, i});
            }
        }
        if (falls && i + 1u < count && plan.in_preds[i + 1u].size() < 4u) {
            plan.in_preds[i + 1u].push_back({i, false});
        }
    }

    std::vector<BackSpan> merged_loops;
    for (const auto& sp : raw_loops) {
        bool merged = false;
        for (auto& m : merged_loops) {
            if (m.hdr == sp.hdr) {
                if (sp.tail > m.tail) m.tail = sp.tail;
                merged = true;
                break;
            }
        }
        if (!merged) merged_loops.push_back(sp);
    }

    std::sort(merged_loops.begin(), merged_loops.end(), [](const BackSpan& a, const BackSpan& b) {
        const size_t la = a.tail - a.hdr;
        const size_t lb = b.tail - b.hdr;
        return (la != lb) ? (la < lb) : (a.hdr < b.hdr);
    });

    static constexpr uint8_t kBorrowPoolGpr[] = {19u, 29u, 8u, 3u, 2u, 1u, 0u};
    static constexpr Reg kBorrowPoolHostReg[] = {R9, RDI, R11, R13, R12, RBP, RBX};
    static constexpr uint8_t kBorrowPoolV[] = {9u, 8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u};

    for (const auto& lp : merged_loops) {
        if (lp.tail - lp.hdr < 1u) continue;
        bool overlaps = false;
        for (const auto& ex : plan.scopes) {
            if (!(lp.tail < ex.hdr_idx || lp.hdr > ex.tail_idx)) {
                overlaps = true;
                break;
            }
        }
        if (overlaps) continue;

        bool single_entry = true;
        for (size_t i = 0; i < count && single_entry; ++i) {
            if (i >= lp.hdr && i <= lp.tail) continue;
            int64_t tidx = -1;
            bool falls = true;
            GetDirectBranchTarget(code, count, i, &tidx, &falls);
            if (tidx > static_cast<int64_t>(lp.hdr) && tidx <= static_cast<int64_t>(lp.tail)) {
                single_entry = false;
            }
            if (falls && i + 1u > lp.hdr && i + 1u <= lp.tail) {
                single_entry = false;
            }
        }
        if (!single_entry) continue;

        uint32_t gpr_mask = 0u, v_mask = 0u;
        uint16_t gpr_freq[32]{}, v_freq[32]{};
        bool clean = true;
        for (size_t i = lp.hdr; i <= lp.tail; ++i) {
            if (!IsCleanBorrowInsn(code[i], exact_fp, vector_fast, &gpr_mask, &v_mask, gpr_freq, v_freq)) {
                clean = false;
                break;
            }
        }
        if (!clean) continue;

        BorrowScope sc;
        sc.hdr_idx = lp.hdr;
        sc.tail_idx = lp.tail;

        std::vector<uint8_t> cand_gpr;
        for (uint32_t r = 0; r < 31u; ++r) {
            Reg pg{};
            if (!GetPinnedReg(r, false, &pg) && ((gpr_mask >> r) & 1u) != 0u && gpr_freq[r] >= 1u) {
                cand_gpr.push_back(static_cast<uint8_t>(r));
            }
        }
        std::sort(cand_gpr.begin(), cand_gpr.end(), [&](uint8_t a, uint8_t b) {
            return gpr_freq[a] > gpr_freq[b];
        });
        size_t g_i = 0;
        for (size_t k = 0; k < sizeof(kBorrowPoolGpr) && g_i < cand_gpr.size(); ++k) {
            const uint8_t orig = kBorrowPoolGpr[k];
            if (((gpr_mask >> orig) & 1u) == 0u) {
                sc.gpr.push_back({kBorrowPoolHostReg[k], orig, cand_gpr[g_i++]});
            }
        }

        std::vector<uint8_t> cand_v;
        for (uint32_t v = kNumPinnedV; v < 32u; ++v) {
            if (((v_mask >> v) & 1u) != 0u && v_freq[v] >= 1u) {
                cand_v.push_back(static_cast<uint8_t>(v));
            }
        }
        std::sort(cand_v.begin(), cand_v.end(), [&](uint8_t a, uint8_t b) {
            return v_freq[a] > v_freq[b];
        });
        size_t v_i = 0;
        for (size_t k = 0; k < sizeof(kBorrowPoolV) && v_i < cand_v.size(); ++k) {
            const uint8_t orig = kBorrowPoolV[k];
            if (((v_mask >> orig) & 1u) == 0u) {
                sc.vreg.push_back({PinnedV(orig), orig, cand_v[v_i++]});
            }
        }

        if (sc.gpr.empty() && sc.vreg.empty()) continue;
        sc.InitMaps();
        const int32_t sc_idx = static_cast<int32_t>(plan.scopes.size());
        plan.scope_start_at[lp.hdr] = sc_idx;
        for (size_t k = lp.hdr; k <= lp.tail; ++k) plan.scope_of[k] = sc_idx;
        plan.scopes.push_back(std::move(sc));
    }
    return plan;
}

bool TryEmitPairedVectorOp(CodegenCtx& cx, const uint32_t* code, size_t idx, size_t count,
                           const uint8_t* is_branch_target, bool exact_fp) {
    if (exact_fp || idx + 1u >= count || is_branch_target[idx + 1u]) return false;
    const uint32_t w0 = code[idx];
    const uint32_t w1 = code[idx + 1u];

    auto decode_pair_regs = [](uint32_t insn, uint32_t* rd, uint32_t* rn, uint32_t* rm) {
        *rd = insn & 31u;
        *rn = (insn >> 5) & 31u;
        *rm = (insn >> 16) & 31u;
    };

    auto consumes_pair_soon = [&](uint32_t rd0, uint32_t rd1) -> bool {
        const size_t lim = std::min(count, idx + 6u);
        for (size_t i = idx + 2u; i < lim; ++i) {
            if (is_branch_target[i]) break;
            const uint32_t wi = code[i];
            if ((wi & 0x3A400000u) == 0x28000000u && ((wi >> 26) & 1u) != 0u && ((wi >> 30) & 3u) == 2u) {
                if ((wi & 31u) == rd0 && ((wi >> 10) & 31u) == rd1) return true; // STP Q rd0, rd1
            }
            if (i + 1u < lim && !is_branch_target[i + 1u]) {
                const uint32_t wj = code[i + 1u];
                const uint32_t rni = (wi >> 5) & 31u, rmi = (wi >> 16) & 31u;
                const uint32_t rnj = (wj >> 5) & 31u, rmj = (wj >> 16) & 31u;
                if ((rni == rd0 && rnj == rd1) || (rmi == rd0 && rmj == rd1)) {
                    if ((wi & 0x9F200400u) == 0x0E200400u || (wi & 0x9F20FC00u) == 0x0E201C00u ||
                        (wi & 0x9F20FC00u) == 0x0E208400u || (wi & 0xBF20FC00u) == 0x0E209C00u) {
                        return true;
                    }
                }
                if ((wi & 0xFFC00000u) == 0x3D800000u && (wj & 0xFFC00000u) == 0x3D800000u &&
                    (wi & 31u) == rd0 && (wj & 31u) == rd1) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_pair_legal = [&](uint32_t rd0, uint32_t rn0, uint32_t rm0,
                                uint32_t rd1, uint32_t rn1, uint32_t rm1) {
        if (rd0 == rd1) return false;
        if (rd0 == rn1 || rd0 == rm1) return false;
        const bool warm = (cx.FindYmmPair(rn0, rn1) >= 0) ||
                          (cx.FindYmmPair(rm0, rm1) >= 0) ||
                          (cx.FindYmmPair(rd0, rd1) >= 0);
        return warm || consumes_pair_soon(rd0, rd1);
    };

    // A. AdvSIMD 3-Same FP (.4S / .2D)
    if ((w0 & 0x9F200400u) == 0x0E200400u && (w1 & 0x9F200400u) == 0x0E200400u) {
        const bool q0 = ((w0 >> 30) & 1u) != 0u;
        const bool q1 = ((w1 >> 30) & 1u) != 0u;
        const uint32_t k0 = w0 & 0xBFE0FC00u;
        const uint32_t k1 = w1 & 0xBFE0FC00u;
        if (q0 && q1 && k0 == k1) {
            uint32_t rd0, rn0, rm0, rd1, rn1, rm1;
            decode_pair_regs(w0, &rd0, &rn0, &rm0);
            decode_pair_regs(w1, &rd1, &rn1, &rm1);
            const bool is_rmw = (k0 == 0x0E20CC00u || k0 == 0x0EA0CC00u ||
                                 k0 == 0x0E60CC00u || k0 == 0x0EE0CC00u);
            const bool is_fp = is_rmw ||
                k0 == 0x0E20D400u || k0 == 0x0EA0D400u || k0 == 0x2E20DC00u || k0 == 0x2E20FC00u ||
                k0 == 0x0E60D400u || k0 == 0x0EE0D400u || k0 == 0x2E60DC00u || k0 == 0x2E60FC00u;
            if (is_fp && check_pair_legal(rd0, rn0, rm0, rd1, rn1, rm1)) {
                const Xmm yn = cx.AcquireYmmReadPair(rn0, rn1, XMM0);
                const Xmm ym = cx.AcquireYmmReadPair(rm0, rm1, XMM1, static_cast<int>(yn), -1);
                const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, is_rmw, static_cast<int>(yn), static_cast<int>(ym));
                if (k0 == 0x0E20D400u) cx.e.Vaddps256(yd, yn, ym);
                else if (k0 == 0x0EA0D400u) cx.e.Vsubps256(yd, yn, ym);
                else if (k0 == 0x2E20DC00u) cx.e.Vmulps256(yd, yn, ym);
                else if (k0 == 0x2E20FC00u) cx.e.Vdivps256(yd, yn, ym);
                else if (k0 == 0x0E20CC00u) cx.e.Vfmadd231ps256(yd, yn, ym);
                else if (k0 == 0x0EA0CC00u) cx.e.Vfnmadd231ps256(yd, yn, ym);
                else if (k0 == 0x0E60D400u) cx.e.Vaddpd256(yd, yn, ym);
                else if (k0 == 0x0EE0D400u) cx.e.Vsubpd256(yd, yn, ym);
                else if (k0 == 0x2E60DC00u) cx.e.Vmulpd256(yd, yn, ym);
                else if (k0 == 0x2E60FC00u) cx.e.Vdivpd256(yd, yn, ym);
                else if (k0 == 0x0E60CC00u) cx.e.Vfmadd231pd256(yd, yn, ym);
                else cx.e.Vfnmadd231pd256(yd, yn, ym);
                return true;
            }
        }
    }

    // B. AdvSIMD Bitwise 3-Same (.16B): AND / BIC / ORR(MOV) / EOR
    if ((w0 & 0x9F20FC00u) == 0x0E201C00u && (w1 & 0x9F20FC00u) == 0x0E201C00u) {
        const bool q0 = ((w0 >> 30) & 1u) != 0u;
        const bool q1 = ((w1 >> 30) & 1u) != 0u;
        const uint32_t op0 = (((w0 >> 29) & 1u) << 2) | ((w0 >> 22) & 3u);
        const uint32_t op1 = (((w1 >> 29) & 1u) << 2) | ((w1 >> 22) & 3u);
        if (q0 && q1 && op0 == op1 && (op0 == 0u || op0 == 1u || op0 == 2u || op0 == 4u)) {
            uint32_t rd0, rn0, rm0, rd1, rn1, rm1;
            decode_pair_regs(w0, &rd0, &rn0, &rm0);
            decode_pair_regs(w1, &rd1, &rn1, &rm1);
            if (check_pair_legal(rd0, rn0, rm0, rd1, rn1, rm1)) {
                const Xmm yn = cx.AcquireYmmReadPair(rn0, rn1, XMM0);
                if (op0 == 2u && rn0 == rm0 && rn1 == rm1) {
                    const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, false, static_cast<int>(yn), -1);
                    if (yd != yn) cx.e.Vpor256(yd, yn, yn);
                    return true;
                }
                const Xmm ym = cx.AcquireYmmReadPair(rm0, rm1, XMM1, static_cast<int>(yn), -1);
                const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, false, static_cast<int>(yn), static_cast<int>(ym));
                if (op0 == 0u) cx.e.Vpand256(yd, yn, ym);
                else if (op0 == 1u) cx.e.Vpandn256(yd, ym, yn);
                else if (op0 == 2u) cx.e.Vpor256(yd, yn, ym);
                else cx.e.Vpxor256(yd, yn, ym);
                return true;
            }
        }
    }

    // C. AdvSIMD 3-Same Integer ADD / SUB (.16B / .8H / .4S / .2D)
    if ((w0 & 0x9F20FC00u) == 0x0E208400u && (w1 & 0x9F20FC00u) == 0x0E208400u) {
        const bool q0 = ((w0 >> 30) & 1u) != 0u;
        const bool q1 = ((w1 >> 30) & 1u) != 0u;
        const uint32_t k0 = w0 & 0xE0E0FC00u;
        const uint32_t k1 = w1 & 0xE0E0FC00u;
        if (q0 && q1 && k0 == k1) {
            uint32_t rd0, rn0, rm0, rd1, rn1, rm1;
            decode_pair_regs(w0, &rd0, &rn0, &rm0);
            decode_pair_regs(w1, &rd1, &rn1, &rm1);
            if (check_pair_legal(rd0, rn0, rm0, rd1, rn1, rm1)) {
                const bool is_sub = ((w0 >> 29) & 1u) != 0u;
                const uint32_t sz = (w0 >> 22) & 3u;
                const Xmm yn = cx.AcquireYmmReadPair(rn0, rn1, XMM0);
                const Xmm ym = cx.AcquireYmmReadPair(rm0, rm1, XMM1, static_cast<int>(yn), -1);
                const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, false, static_cast<int>(yn), static_cast<int>(ym));
                if (sz == 0u) { if (is_sub) cx.e.Vpsubb256(yd, yn, ym); else cx.e.Vpaddb256(yd, yn, ym); }
                else if (sz == 1u) { if (is_sub) cx.e.Vpsubw256(yd, yn, ym); else cx.e.Vpaddw256(yd, yn, ym); }
                else if (sz == 2u) { if (is_sub) cx.e.Vpsubd256(yd, yn, ym); else cx.e.Vpaddd256(yd, yn, ym); }
                else { if (is_sub) cx.e.Vpsubq256(yd, yn, ym); else cx.e.Vpaddq256(yd, yn, ym); }
                return true;
            }
        }
    }

    // D. AdvSIMD 3-Same Integer MUL (.8H / .4S)
    if ((w0 & 0xBF20FC00u) == 0x0E209C00u && (w1 & 0xBF20FC00u) == 0x0E209C00u) {
        const bool q0 = ((w0 >> 30) & 1u) != 0u;
        const bool q1 = ((w1 >> 30) & 1u) != 0u;
        const uint32_t sz0 = (w0 >> 22) & 3u;
        const uint32_t sz1 = (w1 >> 22) & 3u;
        if (q0 && q1 && sz0 == sz1 && (sz0 == 1u || sz0 == 2u)) {
            uint32_t rd0, rn0, rm0, rd1, rn1, rm1;
            decode_pair_regs(w0, &rd0, &rn0, &rm0);
            decode_pair_regs(w1, &rd1, &rn1, &rm1);
            if (check_pair_legal(rd0, rn0, rm0, rd1, rn1, rm1)) {
                const Xmm yn = cx.AcquireYmmReadPair(rn0, rn1, XMM0);
                const Xmm ym = cx.AcquireYmmReadPair(rm0, rm1, XMM1, static_cast<int>(yn), -1);
                const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, false, static_cast<int>(yn), static_cast<int>(ym));
                if (sz0 == 1u) cx.e.Vpmullw256(yd, yn, ym);
                else cx.e.Vpmulld256(yd, yn, ym);
                return true;
            }
        }
    }

    // E. AdvSIMD ByElem FMUL/FMLA/FMLS (.4S)
    if ((w0 & 0x9F000400u) == 0x0F000000u && (w1 & 0x9F000400u) == 0x0F000000u) {
        const bool q0 = ((w0 >> 30) & 1u) != 0u;
        const bool q1 = ((w1 >> 30) & 1u) != 0u;
        const uint32_t u0 = (w0 >> 29) & 1u;
        const uint32_t u1 = (w1 >> 29) & 1u;
        const uint32_t sz0 = (w0 >> 22) & 3u;
        const uint32_t sz1 = (w1 >> 22) & 3u;
        const uint32_t opc0 = (w0 >> 12) & 0xFu;
        const uint32_t opc1 = (w1 >> 12) & 0xFu;
        if (q0 && q1 && !u0 && !u1 && sz0 == 2u && sz1 == 2u && opc0 == opc1 &&
            (opc0 == 0x1u || opc0 == 0x5u || opc0 == 0x9u)) {
            const uint32_t rm0 = (((w0 >> 20) & 1u) << 4) | ((w0 >> 16) & 0xFu);
            const uint32_t rm1 = (((w1 >> 20) & 1u) << 4) | ((w1 >> 16) & 0xFu);
            const uint32_t e0 = (((w0 >> 11) & 1u) << 1) | ((w0 >> 21) & 1u);
            const uint32_t e1 = (((w1 >> 11) & 1u) << 1) | ((w1 >> 21) & 1u);
            const uint32_t rn0 = (w0 >> 5) & 31u, rd0 = w0 & 31u;
            const uint32_t rn1 = (w1 >> 5) & 31u, rd1 = w1 & 31u;
            if (rm0 == rm1 && e0 == e1 && rd0 != rm0 && rd1 != rm0 &&
                check_pair_legal(rd0, rn0, rm0, rd1, rn1, rm1)) {
                cx.FlushVIfPaired(rm0);
                const Xmm yn = cx.AcquireYmmReadPair(rn0, rn1, XMM0);
                if (cx.IsPinnedVNoFlush(rm0)) {
                    cx.e.Vpshufd(XMM1, cx.PinnedVNoFlush(rm0), static_cast<uint8_t>(e0 * 0x55u));
                    cx.e.Vinserti128(XMM1, XMM1, XMM1, 1);
                } else {
                    cx.e.VbroadcastssLoad(XMM1, R14, kOffVMem(rm0) + static_cast<int32_t>(e0 * 4u));
                    cx.e.Vinserti128(XMM1, XMM1, XMM1, 1);
                }
                const bool is_rmw = (opc0 != 0x9u);
                const Xmm yd = cx.AcquireYmmWritePair(rd0, rd1, is_rmw, static_cast<int>(yn), static_cast<int>(XMM1));
                if (opc0 == 0x9u) cx.e.Vmulps256(yd, yn, XMM1);
                else if (opc0 == 0x1u) cx.e.Vfmadd231ps256(yd, yn, XMM1);
                else cx.e.Vfnmadd231ps256(yd, yn, XMM1);
                return true;
            }
        }
    }
    return false;
}

bool LookaheadUsesVectorPair(const uint32_t* code, size_t start_idx, size_t count,
                             const uint8_t* is_branch_target,
                             uint32_t v0, uint32_t v1) {
    if (v0 == v1) return false;
    const size_t lim = std::min(count, start_idx + 6u);
    for (size_t i = start_idx; i + 1u < lim; ++i) {
        if (is_branch_target[i] || is_branch_target[i + 1u]) break;
        const uint32_t w0 = code[i];
        const uint32_t w1 = code[i + 1u];
        const uint32_t rn0 = (w0 >> 5) & 31u, rm0 = (w0 >> 16) & 31u;
        const uint32_t rn1 = (w1 >> 5) & 31u, rm1 = (w1 >> 16) & 31u;
        if ((rn0 == v0 && rn1 == v1) || (rm0 == v0 && rm1 == v1)) {
            if ((w0 & 0x9F200400u) == 0x0E200400u || (w0 & 0x9F20FC00u) == 0x0E201C00u ||
                (w0 & 0x9F20FC00u) == 0x0E208400u || (w0 & 0xBF20FC00u) == 0x0E209C00u ||
                (w0 & 0x9F000400u) == 0x0F000000u) {
                return true;
            }
        }
    }
    return false;
}



} // namespace a64_jit_internal

} // namespace mariachii::cpu

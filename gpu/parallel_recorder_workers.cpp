// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "gpu/parallel_recorder.h"
#include "gpu/recorder_jobs_inl.h"
#include "platform/sigaltstack_guard.h"
#include "gpu/constant_plan.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/kernel.h>
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int sceKernelUsleep(uint32_t microseconds);
#else
#include <unistd.h>
#endif
#include "platform/memory_account.h"
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <sched.h>

namespace mariachii::gpu {

static inline void WaitSpinOrBackoff(uint32_t& spins, uint32_t spin_limit = 8192u) noexcept {
    if (spins < spin_limit) {
        _mm_pause();
        ++spins;
#ifdef MARIACHII_HOST_BUILD
    } else if (spins < spin_limit * 8u) {
        sched_yield();
        ++spins;
    } else {
        usleep(50);
    }
#else
    } else if (spins < (spin_limit * 16u > 16384u ? spin_limit * 16u : 16384u)) {
        sched_yield();
        for (int k = 0; k < 8; ++k) _mm_pause();
        ++spins;
    } else {
        sceKernelUsleep(50);
    }
#endif
}

void ParallelRecorder::WakeWorkers() {
    // An inactive worker may see the next job's active count before its
    // release. Publish membership and generation as a single ticket.
    static_assert(kMaxWorkers < 8u);
    const uint64_t next = (job_epoch_.load(std::memory_order_relaxed) & ~7ull) + 8ull;
    job_epoch_.store(next | active_workers_.load(std::memory_order_relaxed), std::memory_order_seq_cst);
    if (workers_sleeping_.load(std::memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&worker_mtx_);
        pthread_cond_broadcast(&worker_cv_);
        pthread_mutex_unlock(&worker_mtx_);
    }
}

void* ParallelRecorder::WorkerEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* w = static_cast<Worker*>(arg);
#ifndef MARIACHII_HOST_BUILD
    // Worker 0 runs inline on the renderer. Only workers 1..3 enter here.
    // Respects HOT_PARAM(aff_workers_mask) (default {9, 7, 3}, strictly off CPU 5 and even guest CPUs).
    const uint64_t mask = sched::WorkerAffinity(w->id, HOT_PARAM(aff_workers_mask));
    scePthreadSetaffinity(pthread_self(), mask);
    scePthreadSetprio(pthread_self(), sched::kPrioFrameCritical);
#endif
    w->owner->WorkerLoop(*w);
    return nullptr;
}

void ParallelRecorder::RunParallelFor(uint32_t count, ParallelForFn fn, void* user) {
    if (fn == nullptr || count == 0u) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    if (!initialized_ || count < 16u) {
        fn(0u, count, 0u, user);
        return;
    }
    DispatchCustomFor(count, kMaxWorkers, fn, user);
}

void ParallelRecorder::RunParallelExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user) {
    if (fn == nullptr || count == 0u) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    uint32_t nw = (max_workers < kMaxWorkers) ? max_workers : kMaxWorkers;
    if (nw > count) nw = count;
    if (!initialized_ || nw <= 1u) {
        fn(0u, count, 0u, user);
        return;
    }
    DispatchCustomFor(count, nw, fn, user);
}

void ParallelRecorder::DispatchCustomFor(uint32_t count, uint32_t worker_count, ParallelForFn fn, void* user) {
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > kMaxWorkers) worker_count = kMaxWorkers;
    // Acquire worker_pool_busy_ BEFORE publishing pfor_* fields so a concurrent
    // TryRunParallelForExact() on gpu_thread_ can never have its live arguments overwritten mid-run.
    while (worker_pool_busy_.exchange(1u, std::memory_order_acquire) != 0u) {
        _mm_pause();
    }
    pfor_count_ = count;
    pfor_fn_ = fn;
    pfor_user_ = user;
    job_kind_.store(static_cast<uint32_t>(WorkerJobKind::CustomFor), std::memory_order_relaxed);
    active_workers_.store(worker_count, std::memory_order_relaxed);
    completed_workers_.Reset();
    if (worker_count > 1u) {
        WakeWorkers();
    }
    const uint32_t b1 = pfor_count_ / worker_count;
    if (b1 > 0u) pfor_fn_(0u, b1, 0u, pfor_user_);
    JoinWorkerJob(worker_count);
}

void ParallelRecorder::DispatchWorkers(WorkerJobKind kind, uint32_t worker_count) {
    if (worker_count == 0) worker_count = 1;
    if (worker_count > kMaxWorkers) worker_count = kMaxWorkers;
    BeginWorkerJob(kind, worker_count);
    // Worker 0 uses the calling thread while the other three execute in parallel.
    if (kind == WorkerJobKind::CopyCbufsAndRefreshSsbos) {
        RunWorkerCopyAndRefresh(workers_[0]);
    } else if (kind == WorkerJobKind::ResolveTextures) {
        RunWorkerResolveTextures(workers_[0]);
    } else if (kind == WorkerJobKind::CustomFor) {
        const uint32_t b1 = pfor_count_ / worker_count;
        if (b1 > 0u) pfor_fn_(0u, b1, 0u, pfor_user_);
    }
    JoinWorkerJob(worker_count);
}

void ParallelRecorder::BeginWorkerJob(WorkerJobKind kind, uint32_t worker_count) {
    while (worker_pool_busy_.exchange(1u, std::memory_order_acquire) != 0u) {
        _mm_pause();
    }
    job_kind_.store(static_cast<uint32_t>(kind), std::memory_order_relaxed);
    active_workers_.store(worker_count, std::memory_order_relaxed);
    completed_workers_.Reset();
    if (worker_count > 1u) {
        WakeWorkers();
    }
}

bool ParallelRecorder::TryRunParallelForExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user) {
    if (fn == nullptr || count == 0u) return true;
    uint32_t nw = (max_workers < kMaxWorkers) ? max_workers : kMaxWorkers;
    if (nw > count) nw = count;
    if (!initialized_ || nw <= 1u) {
        fn(0u, count, 0u, user);
        return true;
    }
    uint32_t expected = 0u;
    if (!worker_pool_busy_.compare_exchange_strong(expected, 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
        return false;
    }
    pfor_count_ = count;
    pfor_fn_ = fn;
    pfor_user_ = user;
    job_kind_.store(static_cast<uint32_t>(WorkerJobKind::CustomFor), std::memory_order_relaxed);
    active_workers_.store(nw, std::memory_order_relaxed);
    completed_workers_.Reset();
    WakeWorkers();
    const uint32_t b1 = pfor_count_ / nw;
    if (b1 > 0u) pfor_fn_(0u, b1, 0u, pfor_user_);
    JoinWorkerJob(nw);
    return true;
}

void ParallelRecorder::JoinWorkerJob(uint32_t worker_count) {
    cpu_trace::Span wait(cpu_trace::Work::WaitWorker, worker_count);
    completed_workers_.Finish();
    const uint32_t sm = HOT_PARAM(stage2_spin_mode);
    uint32_t spin_limit = (sm == 1u) ? 0u : ((sm == 2u) ? 24576u : 8192u);
    // A sleeping coordinator adds its own wake-up to the time the guest waits.
    if (const uint32_t window = snap_window_.Steps(); window > spin_limit) spin_limit = window;
    uint32_t spins = 0u;
    while (completed_workers_.Count() < worker_count) {
        if (spins < spin_limit) {
            _mm_pause();
            ++spins;
        } else {
            completed_workers_.Wait(worker_count);
            break;
        }
    }
    worker_pool_busy_.store(0u, std::memory_order_release);
}

void ParallelRecorder::PrepareDeferredConstants(const std::vector<DrawPacket>& draws,
                                                 std::vector<DrawResources>& resources) {
    frame_hot_cfg_ = hot::GlobalHotConfig().ActiveSnapshot();
    if (++shared_def_cb_epoch_ >= 0x3FFFFFFFu) {
        for (auto& entry : shared_def_cb_) entry.state.store(0u, std::memory_order_relaxed);
        shared_def_cb_epoch_ = 1u;
    }
    cur_draws_ = &draws;
    cur_draw_res_mut_ = &resources;
    indirect_draw_count_.store(0u, std::memory_order_relaxed);
    job_def_cb_cnt_.store(0u, std::memory_order_relaxed);
    next_def_cb_.store(0u, std::memory_order_relaxed);
}

void ParallelRecorder::BeginConstantSnapshot(const std::vector<DrawPacket>& draws,
                                             std::vector<DrawResources>& resources,
                                             const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user) {
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    PrepareDeferredConstants(draws, resources);
    job_fastmem_ = fastmem;
    job_translate_span_ts_ = translate;
    job_translate_user_ = user;
    constant_snapshot_active_ = true;
    BeginWorkerJob(WorkerJobKind::SnapshotConstants, kMaxWorkers);
}

void ParallelRecorder::FinishConstantSnapshot() {
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    if (!constant_snapshot_active_) return;
    constant_snapshot_active_ = false;
    bg_chain_constants_ = false;
    CopyDeferredConstants(0);
    JoinWorkerJob(kMaxWorkers);
    job_constant_plan_ = nullptr;
}

void ParallelRecorder::BeginBgSsboRefresh(const uint8_t* fastmem, TranslateSpanWorkerFn translate,
                                          void* user, uint32_t cur_frame,
                                          const std::vector<DrawPacket>* chain_draws,
                                          std::vector<DrawResources>* chain_resources,
                                          ConstantPlan* chain_constants) {
    if (bg_ssbo_refresh_active_) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (translate == nullptr) return;
    if (ssbo_refresh_indices_.empty() && large_ssbo_count_ == 0u) {
        if (chain_draws != nullptr && chain_resources != nullptr) {
            job_constant_plan_ = chain_constants;
            BeginConstantSnapshot(*chain_draws, *chain_resources, fastmem, translate, user);
        }
        return;
    }
    job_fastmem_ = fastmem;
    job_translate_span_ts_ = translate;
    job_translate_user_ = user;
    job_cur_frame_ = cur_frame;
    next_ssbo_ref_.store(0u, std::memory_order_relaxed);
    job_ssbo_copy_bytes_.store(0ull, std::memory_order_relaxed);
    job_ssbo_skip_bytes_.store(0ull, std::memory_order_relaxed);
    bg_ssbo_workers_done_.Reset();
    bg_prev_slot_idle_ = PollSlotFence(cur_slot_ ^ 1u);
    large_ssbo_slices_.clear();
    next_large_ssbo_slice_.store(0u, std::memory_order_relaxed);
    if (large_ssbo_count_ > 0u) {
        const bool has_dp_bg = (guest_dirty_pages_ != nullptr);
        const uint32_t dp_win_bg = use_dirty_ring_ ? 2u : 1u;
        const uint64_t tlb_ep_bg = cur_tlb_epoch_;
        for (uint32_t li = 0u; li < large_ssbo_count_; ++li) {
            auto& e = ssbo_entries_[large_ssbo_indices_[li]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool use_dp = has_dp_bg && (e.last_checked_frame != 0u) &&
                                (e.last_checked_frame + dp_win_bg >= cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            if (tlb_ep_bg != 0ull && e.cached_tlb_epoch != tlb_ep_bg) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep_bg;
            }
            if (use_dp && tlb_ep_bg != 0ull && e.cached_tlb_epoch == tlb_ep_bg &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsDirtyPageRange(e.cached_cpu_va, e.size)) {
                continue;
            }
            constexpr uint32_t kMinSlice = 262144u;
            uint32_t n_slices = (e.size + kMinSlice - 1u) / kMinSlice;
            if (n_slices < kMaxWorkers) n_slices = kMaxWorkers;
            if (n_slices > 16u) n_slices = 16u;
            for (uint32_t s = 0u; s < n_slices; ++s) {
                const uint32_t q0 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * s) / n_slices);
                const uint32_t q1 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * (s + 1u)) / n_slices);
                if (q1 > q0) large_ssbo_slices_.push_back({li, q0, q1});
            }
        }
    }
    if (chain_draws != nullptr && chain_resources != nullptr) {
        PrepareDeferredConstants(*chain_draws, *chain_resources);
        job_constant_plan_ = chain_constants;
        bg_chain_constants_ = true;
        constant_snapshot_active_ = true;
    } else {
        bg_chain_constants_ = false;
    }
    bg_ssbo_refresh_active_ = true;
    BeginWorkerJob(WorkerJobKind::BgRefreshSsbos, kMaxWorkers);
}

void ParallelRecorder::RunWorkerBgRefreshSsbos(Worker& w) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint32_t n_ssbo = static_cast<uint32_t>(ssbo_refresh_indices_.size());
    const bool has_dp = (guest_dirty_pages_ != nullptr);
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const bool direct_write = bg_prev_slot_idle_;
    const bool no_hw_aliases = frame_hw_aliases_.empty();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    uint64_t local_copy = 0;
    uint64_t local_skip = 0;
    for (;;) {
        const uint32_t base_si = next_ssbo_ref_.fetch_add(8u, std::memory_order_relaxed);
        if (base_si >= n_ssbo) break;
        const uint32_t end_si = (base_si + 8u < n_ssbo) ? (base_si + 8u) : n_ssbo;
        for (uint32_t si = base_si; si < end_si; ++si) {
            auto& e = ssbo_entries_[ssbo_refresh_indices_[si]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame != 0u) &&
                                (e.last_checked_frame + dp_win >= cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            uint32_t copied_b = 0;
            uint32_t done = 0;
            while (done < e.size) {
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (done == 0 && tlb_ep != 0 && e.cached_tlb_epoch == tlb_ep) {
                    cpu = e.cached_cpu_va;
                    contig = e.cached_contig;
                } else {
                    cpu = tspan(e.guest_va + done, &contig, wid, user);
                    if (done == 0 && tlb_ep != 0) {
                        e.cached_cpu_va = cpu;
                        e.cached_contig = contig;
                        e.cached_tlb_epoch = tlb_ep;
                    }
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                    done += step;
                    continue;
                }
                const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
                if (use_dp && !IsDirtyPageRange(cpu, take)) {
                    done += take;
                    continue;
                }
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        const uint32_t dp_rem =
                            cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                        const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                        off += (skip < take - off) ? skip : (take - off);
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + done + off, fastmem + caddr, pg) != 0) {
                        if (direct_write) {
                            std::memcpy(cur_ptr + done + off, fastmem + caddr, pg);
                            ssbo_pool_.FlushCpuRangeNoFence(e.host_off[cur_s] + done + off, pg);
                            if (dbl) {
                                std::memcpy(next_ptr + done + off, fastmem + caddr, pg);
                                ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                            }
                        } else if (dbl) {
                            std::memcpy(next_ptr + done + off, fastmem + caddr, pg);
                            ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        }
                        copied_b += pg;
                    }
                    off += pg;
                }
                done += take;
            }
            if (copied_b > 0u) {
                local_copy += copied_b;
                e.active_slot = static_cast<uint8_t>(next_s);
                e.last_upload_frame[next_s] = cur_frame;
                if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                e.clean_streak = 0;
            } else {
                local_skip += e.size;
                if (e.clean_streak < 1000u) ++e.clean_streak;
            }
            e.last_checked_frame = cur_frame;
        }
    }
    const uint32_t n_slices = static_cast<uint32_t>(large_ssbo_slices_.size());
    for (;;) {
        const uint32_t sl_idx = next_large_ssbo_slice_.fetch_add(1u, std::memory_order_relaxed);
        if (sl_idx >= n_slices) break;
        const auto& sl = large_ssbo_slices_[sl_idx];
        const uint32_t li = sl.li;
        const auto& e = ssbo_entries_[large_ssbo_indices_[li]];
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
        const bool use_dp = has_dp && (e.last_checked_frame != 0u) &&
                            (e.last_checked_frame + dp_win >= cur_frame) &&
                            (e.last_upload_frame[cur_s] != 0u);
        uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
        uint8_t* next_ptr = pool_base + e.host_off[next_s];
        const uint32_t q0 = sl.q0;
        const uint32_t q1 = sl.q1;
        uint32_t pos = q0;
        bool slice_changed = false;
        while (pos < q1) {
            uint64_t contig = 0;
            uint64_t cpu = 0;
            if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && pos < e.cached_contig &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                cpu = e.cached_cpu_va + pos;
                contig = e.cached_contig - pos;
            } else {
                cpu = tspan(e.guest_va + pos, &contig, wid, user);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                const uint32_t step = (q1 - pos < 4096u) ? (q1 - pos) : 4096u;
                pos += step;
                continue;
            }
            const uint32_t take = (q1 - pos < contig) ? (q1 - pos) : static_cast<uint32_t>(contig);
            if (use_dp && !IsDirtyPageRange(cpu, take)) {
                pos += take;
                continue;
            }
            uint32_t off = 0;
            while (off < take) {
                const uint64_t caddr = cpu + off;
                constexpr uint32_t kDpSkip = 32u * cpu::kDirtyPageSize;
                if (use_dp && (caddr & (cpu::kDirtyPageSize - 1u)) == 0u && (take - off) >= kDpSkip) {
                    const uint32_t slot = static_cast<uint32_t>((caddr >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (slot + 32u <= cpu::kDirtyPageMask + 1u &&
                        (no_hw_aliases || (caddr + kDpSkip <= frame_hw_alias_min_) ||
                         (caddr >= frame_hw_alias_max_))) {
#ifdef __AVX2__
                        const __m256i v0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>((use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot));
                        const __m256i v = use_dirty_ring_
                                              ? _mm256_or_si256(v0, _mm256_loadu_si256(
                                                                        reinterpret_cast<const __m256i*>(dp_prev_ + slot)))
                                              : v0;
                        if (_mm256_testz_si256(v, v)) {
                            off += kDpSkip;
                            continue;
                        }
#else
                        uint64_t w0[4], w1[4]{};
                        std::memcpy(w0, (use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot, 32);
                        if (use_dirty_ring_) std::memcpy(w1, dp_prev_ + slot, 32);
                        if (((w0[0] | w1[0]) | (w0[1] | w1[1]) | (w0[2] | w1[2]) | (w0[3] | w1[3])) == 0ull) {
                            off += kDpSkip;
                            continue;
                        }
#endif
                    }
                }
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                if (use_dp && !IsDirtyPage(caddr)) {
                    off += pg;
                    continue;
                }
                if (e.last_upload_frame[cur_s] == 0u ||
                    std::memcmp(cur_ptr + pos + off, fastmem + caddr, pg) != 0) {
                    if (direct_write) {
                        std::memcpy(cur_ptr + pos + off, fastmem + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[cur_s] + pos + off, pg);
                        if (dbl) {
                            std::memcpy(next_ptr + pos + off, fastmem + caddr, pg);
                            ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + pos + off, pg);
                        }
                    } else if (dbl) {
                        std::memcpy(next_ptr + pos + off, fastmem + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + pos + off, pg);
                        StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                    } else {
                        StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                    }
                    local_copy += pg;
                    slice_changed = true;
                }
                off += pg;
            }
            pos += take;
        }
        if (slice_changed) {
            large_ssbo_changed_[li].store(1u, std::memory_order_relaxed);
        }
    }
    if (local_copy) {
        ssbo_pool_.FlushCpuFence();
        job_ssbo_copy_bytes_.fetch_add(local_copy, std::memory_order_relaxed);
    }
    if (local_skip) job_ssbo_skip_bytes_.fetch_add(local_skip, std::memory_order_relaxed);
}

void ParallelRecorder::JoinBgSsboRefresh() {
    if (!bg_ssbo_refresh_active_) return;
    bg_ssbo_refresh_active_ = false;
    // Worker 0 helps drain any remaining small/medium RO SSBOs AND large RO slices before joining workers 1..3.
    if (next_ssbo_ref_.load(std::memory_order_relaxed) < ssbo_refresh_indices_.size() ||
        next_large_ssbo_slice_.load(std::memory_order_relaxed) < large_ssbo_slices_.size()) {
        RunWorkerBgRefreshSsbos(workers_[0]);
    }
    if (bg_chain_constants_) {
        // Workers 1..3 continue directly into CopyDeferredConstants without sleeping/waking.
        uint32_t spins = 0u;
        while (bg_ssbo_workers_done_.Count() < (kMaxWorkers - 1u)) {
            if (spins < 2048u) {
                _mm_pause();
                ++spins;
            } else {
                platform::ScopedStallNote note(
                    platform::StallWaitKind::PipelineCompile,
                    0xB60000ull | static_cast<uint64_t>(bg_ssbo_workers_done_.Count()));
                bg_ssbo_workers_done_.Wait((kMaxWorkers - 1u));
                break;
            }
        }
    } else {
        JoinWorkerJob(kMaxWorkers);
    }
    const uint32_t cur_frame = job_cur_frame_;
    uint64_t local_skip = 0;
    for (uint32_t li = 0; li < large_ssbo_count_; ++li) {
        auto& e = ssbo_entries_[large_ssbo_indices_[li]];
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        if (large_ssbo_changed_[li].load(std::memory_order_relaxed) != 0u) {
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            e.active_slot = static_cast<uint8_t>(next_s);
            e.last_upload_frame[next_s] = cur_frame;
            if (dbl) e.last_upload_frame[cur_s] = cur_frame;
            e.clean_streak = 0;
            e.last_checked_frame = cur_frame;
        } else {
            if (e.clean_streak < 1000u) ++e.clean_streak;
            e.last_checked_frame = cur_frame;
            local_skip += e.size;
        }
    }
    ssbo_copy_bytes_ += job_ssbo_copy_bytes_.load(std::memory_order_relaxed);
    ssbo_skip_bytes_ += job_ssbo_skip_bytes_.load(std::memory_order_relaxed) + local_skip;
}

void ParallelRecorder::CopyDeferredConstants(uint32_t wid) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const auto& draws = *cur_draws_;
    auto& draw_res = *cur_draw_res_mut_;
    const uint32_t n_draws = static_cast<uint32_t>(
        draws.size() < draw_res.size() ? draws.size() : draw_res.size());
    const uint32_t dcb_epoch = shared_def_cb_epoch_;
    const uint32_t want_claim = (dcb_epoch << 2) | 1u;
    const uint32_t want_ready = (dcb_epoch << 2) | 2u;
    uint32_t def_last_pid = 0;
    const shader::CompiledPipeline* def_last_cp = nullptr;
    uint64_t def_last_gva[5][18]{};
    uint64_t def_last_hva[5][18]{};
    uint32_t def_last_sz[5][18]{};
    uint32_t local_dcb_cnt = 0;
    struct WorkerSpanSlot {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t cpu = 0;
    };
    WorkerSpanSlot dcb_spans[4]{};
    uint32_t dcb_span_rr = 0u;
    auto copy_def_cb = [&](uint64_t gva, uint32_t sz, uint8_t* dst) {
        for (uint32_t k = 0; k < 4u; ++k) {
            const auto& sp = dcb_spans[k];
            if (gva >= sp.gva && gva + sz <= sp.end) {
                std::memcpy(dst, fastmem + sp.cpu + (gva - sp.gva), sz);
                return;
            }
        }
        uint32_t done = 0;
        while (done < sz) {
            uint64_t contig = 0;
            const uint64_t qgva = gva + done;
            const uint64_t cpu = tspan(qgva, &contig, wid, user);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) break;
            if (contig >= 65536ull) {
                dcb_spans[dcb_span_rr++ & 3u] = {qgva, qgva + contig, cpu};
            }
            const uint32_t take = (sz - done < contig) ? (sz - done) : static_cast<uint32_t>(contig);
            std::memcpy(dst + done, fastmem + cpu, take);
            done += take;
        }
        if (done < sz) std::memset(dst + done, 0, sz - done);
    };
    // Per-worker 64 KiB local ubo_ring_ bump chunk (turns 2700+ atomics into ~30) + 64-entry L1 def_cb cache!
    uint8_t* loc_ubo_cpu = nullptr;
    uint64_t loc_ubo_gpu = 0;
    uint32_t loc_ubo_rem = 0;
    auto alloc_def_cb = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
        const uint32_t al = (sz + 255u) & ~255u;
        if (al <= loc_ubo_rem) {
            *out_cpu = loc_ubo_cpu;
            *out_gpu = loc_ubo_gpu;
            loc_ubo_cpu += al;
            loc_ubo_gpu += al;
            loc_ubo_rem -= al;
            return true;
        }
        constexpr uint32_t kChunk = 65536u;
        // Keep the existing remainder available for small constants.
        if (al >= kChunk / 2) return ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, al, 256u, out_cpu, out_gpu);
        const uint32_t req = kChunk;
        void* c = nullptr;
        uint64_t g = 0;
        if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, req, 256u, &c, &g)) {
            *out_cpu = c;
            *out_gpu = g;
            loc_ubo_cpu = static_cast<uint8_t*>(c) + al;
            loc_ubo_gpu = g + al;
            loc_ubo_rem = req - al;
            return true;
        }
        if (req != al && ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, al, 256u, &c, &g)) {
            *out_cpu = c;
            *out_gpu = g;
            return true;
        }
        return false;
    };
    struct LocalDefCb { uint64_t gva; uint64_t hva; uint32_t sz; };
    LocalDefCb loc_dcb[256]{};
    auto resolve_def_slot = [&](uint32_t st, uint32_t sl, uint64_t gva, uint32_t sz,
                                uint64_t& out_hva, uint32_t& out_hsz) -> bool {
        if (gva == def_last_gva[st][sl] && sz <= def_last_sz[st][sl] && def_last_hva[st][sl] != 0) {
            out_hva = def_last_hva[st][sl];
            out_hsz = def_last_sz[st][sl];
            return true;
        }
        const uint32_t lslot = static_cast<uint32_t>(((gva >> 8) ^ (gva >> 16)) & 255u);
        if (loc_dcb[lslot].gva == gva && loc_dcb[lslot].sz >= sz && loc_dcb[lslot].hva != 0) {
            out_hva = loc_dcb[lslot].hva;
            out_hsz = loc_dcb[lslot].sz;
            def_last_gva[st][sl] = gva;
            def_last_hva[st][sl] = out_hva;
            def_last_sz[st][sl] = out_hsz;
            return true;
        }
        const uint64_t h64 = ((gva >> 8) ^ (gva >> 22)) * 0x9e3779b97f4a7c15ull;
        const uint32_t hslot = static_cast<uint32_t>(h64 >> 50) & (kSharedDefCbSlots - 1u);
        uint64_t hva = 0;
        uint32_t hsz = sz;
        bool hit = false;
        for (uint32_t pr = 0; pr < 16u; ++pr) {
            const uint32_t s = (hslot + pr) & (kSharedDefCbSlots - 1u);
            auto& he = shared_def_cb_[s];
            uint32_t cur_st = he.state.load(std::memory_order_acquire);
            if ((cur_st >> 2) != dcb_epoch) {
                if (he.state.compare_exchange_strong(cur_st, want_claim,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
                    void* dcpu = nullptr;
                    if (alloc_def_cb(sz, &dcpu, &hva)) {
                        copy_def_cb(gva, sz, static_cast<uint8_t*>(dcpu));
                        ++local_dcb_cnt;
                    } else {
                        static std::atomic<uint32_t> s_ubo_ovf{0};
                        if (s_ubo_ovf.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                            platform::Log("ubo_ring: OVERFLOW need=%u used=%zu/%zu gva=0x%llx",
                                          sz, ubo_ring_.UsedBytesSlot(cur_ubo_slot_), ubo_ring_.Capacity(),
                                          static_cast<unsigned long long>(gva));
                        }
                    }
                    he.gva = gva;
                    he.host_va = hva;
                    he.sz = hva ? sz : 0u;
                    he.state.store(want_ready, std::memory_order_release);
                    hsz = he.sz;
                    hit = true;
                    break;
                }
            }
            uint32_t claim_spins = 0u;
            while (cur_st == want_claim) {
                WaitSpinOrBackoff(claim_spins, 1024u);
                cur_st = he.state.load(std::memory_order_acquire);
            }
            if (cur_st == want_ready && he.gva == gva) {
                if (he.sz >= sz && he.host_va != 0) {
                    hva = he.host_va;
                    hsz = he.sz;
                    hit = true;
                    break;
                }
            }
        }
        if (!hit) {
            void* dcpu = nullptr;
            if (alloc_def_cb(sz, &dcpu, &hva)) {
                copy_def_cb(gva, sz, static_cast<uint8_t*>(dcpu));
                ++local_dcb_cnt;
                hsz = sz;
            } else {
                static std::atomic<uint32_t> s_ubo_ovf2{0};
                if (s_ubo_ovf2.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                    platform::Log("ubo_ring: OVERFLOW(miss) need=%u used=%zu/%zu gva=0x%llx",
                                  sz, ubo_ring_.UsedBytesSlot(cur_ubo_slot_), ubo_ring_.Capacity(),
                                  static_cast<unsigned long long>(gva));
                }
            }
        }
        if (hva == 0) return false;
        out_hva = hva;
        out_hsz = hsz;
        def_last_gva[st][sl] = gva;
        def_last_hva[st][sl] = hva;
        def_last_sz[st][sl] = hsz;
        loc_dcb[lslot] = {gva, hva, hsz};
        return true;
    };
    uint32_t local_bp_hits_dc = 0u;
    uint32_t local_bp_byp_dc = 0u;
    for (;;) {
        const uint32_t base = next_def_cb_.fetch_add(32u, std::memory_order_relaxed);
        if (base >= n_draws) break;
        const uint32_t end = (base + 32u < n_draws) ? (base + 32u) : n_draws;
        uint32_t indirect[32];
        uint32_t count = 0;
        for (uint32_t di = base; di < end; ++di) {
            if (di + 2u < end) {
                __builtin_prefetch(&draw_res[di + 2u], 0, 1);
            }
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (dr.indirect_gpu_va != 0) {
                indirect[count++] = di;
            }
            if (__builtin_expect(d.pipeline_id != 0 && dr.tess != nullptr, 0)) {
                DrawTessInfo* ti = dr.tess;
                const uint32_t tp0 = ti->cb_guest_mask[0] & ~ti->cb_valid_mask[0];
                const uint32_t tp1 = ti->cb_guest_mask[1] & ~ti->cb_valid_mask[1];
                if ((tp0 | tp1) != 0u) {
                    const shader::CompiledPipeline* cp_t = (d.pipeline_id == def_last_pid)
                                                               ? def_last_cp
                                                               : pipe_cache_.FindById(d.pipeline_id);
                    def_last_pid = d.pipeline_id;
                    def_last_cp = cp_t;
                    if (cp_t != nullptr) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            const uint32_t st = 3u + ts;
                            uint32_t dm = (ti->cb_guest_mask[ts] & ~ti->cb_valid_mask[ts]) & cp_t->cbuf_need_mask[st];
                            while (dm != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                                dm &= dm - 1u;
                                const uint64_t gva = ti->cb_guest_va[ts][sl];
                                if (gva < 0x100000ull) continue;
                                const uint32_t sz = ConstantExtent(ti->cb_size[ts][sl], cp_t->cbuf_need_sizes[st][sl]);
                                uint64_t hva = 0ull;
                                uint32_t hsz = 0u;
                                if (resolve_def_slot(st, sl, gva, sz, hva, hsz)) {
                                    ti->cb_host_va[ts][sl] = hva;
                                    ti->cb_size[ts][sl] = hsz;
                                    ti->cb_valid_mask[ts] |= (1u << sl);
                                }
                            }
                        }
                    }
                }
            }
            if (d.pipeline_id == 0 || dr.cbufs == nullptr || dr.cbufs->owner_draw != di) continue;
            if (frame_hot_cfg_.binding_plan_cache != 0u) {
                if (job_constant_plan_ && job_constant_plan_->Apply(di, d.pipeline_id, dr, alloc_def_cb,
                        [&](const ConstantPlan::Slot& slot, uint8_t* dst) {
                            if (slot.cpu) std::memcpy(dst, fastmem + slot.cpu, slot.bytes);
                            else copy_def_cb(slot.gva, slot.bytes, dst);
                            ++local_dcb_cnt;
                        })) {
                    ++local_bp_hits_dc;
                    continue;
                }
            } else if (job_constant_plan_ != nullptr && (di & 63u) == 0u) {
                ++local_bp_byp_dc;
            }
            DrawCbufBlock* blk = dr.cbufs;
            const uint32_t pend0 = blk->guest_mask[0] & ~blk->valid_mask[0];
            const uint32_t pend1 = blk->guest_mask[1] & ~blk->valid_mask[1];
            const uint32_t pend2 = blk->guest_mask[2] & ~blk->valid_mask[2];
            if ((pend0 | pend1 | pend2) == 0u) continue;
            const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                     ? def_last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            def_last_pid = d.pipeline_id;
            def_last_cp = cp;
            if (cp == nullptr) continue;
            const uint32_t st_end = (pend2 != 0u) ? 3u : 2u;
            for (uint32_t st = 0; st < st_end; ++st) {
                uint32_t dm = (blk->guest_mask[st] & ~blk->valid_mask[st]) & cp->cbuf_need_mask[st];
                while (dm != 0) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                    dm &= dm - 1u;
                    auto& ce = blk->Entry(st, sl);
                    const uint64_t gva = ce.guest_va;
                    if (gva < 0x100000ull) continue;
                    const uint32_t sz = ConstantExtent(ce.size, cp->cbuf_need_sizes[st][sl]);
                    uint64_t hva = 0ull;
                    uint32_t hsz = 0u;
                    if (resolve_def_slot(st, sl, gva, sz, hva, hsz)) {
                        ce.host_va = hva;
                        ce.size = hsz;
                        blk->valid_mask[st] |= (1u << sl);
                    }
                }
            }
        }
        if (count) {
            const uint32_t first = indirect_draw_count_.fetch_add(count, std::memory_order_relaxed);
            if (first < kMaxIndirectDraws) {
                std::memcpy(indirect_draw_buf_ + first, indirect,
                            std::min(count, kMaxIndirectDraws - first) * sizeof(uint32_t));
            }
        }
    }
    if (local_dcb_cnt) job_def_cb_cnt_.fetch_add(local_dcb_cnt, std::memory_order_relaxed);
    if (local_bp_hits_dc || local_bp_byp_dc) {
        hot::GlobalHotConfig().RecordBindingPlanBatch(local_bp_hits_dc >> 6u, local_bp_byp_dc);
    }
}

void ParallelRecorder::CopyVertexTransfers() {
    // 0. Copy dynamic vertex/index buffers (and async zero-fills) into vtx_ring_ in parallel across all 4 CCX-1 workers
    const uint32_t n_vtx = static_cast<uint32_t>(pending_vtx_copies_.size());
    bool did_nt_stream = false;
#ifndef MARIACHII_HOST_BUILD
    bool did_wb_flush = false;
    auto flush_wb_lines = [](const void* ptr, size_t len) {
        if (len == 0u) return;
        const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t{63u};
        const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + len;
        for (uintptr_t p = start; p < end; p += 64u) {
            _mm_clflushopt(reinterpret_cast<const void*>(p));
        }
    };
#endif
    for (;;) {
        const uint32_t base = next_vtx_cp_.fetch_add(8u, std::memory_order_relaxed);
        if (base >= n_vtx) break;
        const uint32_t end = (base + 8u < n_vtx) ? (base + 8u) : n_vtx;
        for (uint32_t idx = base; idx < end; ++idx) {
            const auto& vc = pending_vtx_copies_[idx];
            if (!vc.dst || vc.sz == 0) continue;
            if (vc.src == nullptr) {
                std::memset(vc.dst, 0, vc.sz);
#ifndef MARIACHII_HOST_BUILD
                flush_wb_lines(vc.dst, vc.sz);
                did_wb_flush = true;
#endif
                continue;
            }
#ifdef __AVX2__
            // Restrict non-temporal streaming strictly to 64-byte-aligned interior cache lines
            // (never sharing a 64 B line with a WB head/tail or an adjacent worker's slice!).
            if (vc.sz >= 4096u && (reinterpret_cast<uintptr_t>(vc.dst) & 63u) == 0u) {
                uint8_t* dst = vc.dst;
                const uint8_t* src = vc.src;
                size_t rem = vc.sz;
                while (rem >= 128u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
                    src += 128;
                    dst += 128;
                    rem -= 128;
                }
                if (rem > 0u) {
                    std::memcpy(dst, src, rem);
#ifndef MARIACHII_HOST_BUILD
                    flush_wb_lines(dst, rem);
                    did_wb_flush = true;
#endif
                }
                did_nt_stream = true;
                continue;
            }
#endif
            std::memcpy(vc.dst, vc.src, vc.sz);
#ifndef MARIACHII_HOST_BUILD
            flush_wb_lines(vc.dst, vc.sz);
            did_wb_flush = true;
#endif
        }
    }
#ifndef MARIACHII_HOST_BUILD
    if (did_wb_flush) {
        _mm_mfence();
    } else if (did_nt_stream) {
        _mm_sfence();
    }
#else
    if (did_nt_stream) {
        _mm_sfence();
    }
#endif
}

void ParallelRecorder::RunWorkerCopyAndRefresh(Worker& w) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint32_t n_workers = active_workers_.load(std::memory_order_relaxed);
    const bool prof_w0 = job_prof_tex_ && (wid == 0u);
    if (prof_w0) job_prof_w0_ns_[0] = platform::NowNs();

    if (!pending_vtx_copies_.empty()) CopyVertexTransfers();
    if (prof_w0) job_prof_w0_ns_[1] = platform::NowNs();

    if (job_parallel_def_cb_) {
        CopyDeferredConstants(wid);
    } else {
        const uint32_t n_cb = static_cast<uint32_t>(deferred_cbufs_.size());
        for (;;) {
            const uint32_t base = next_def_cb_.fetch_add(16u, std::memory_order_relaxed);
            if (base >= n_cb) break;
            const uint32_t end = (base + 16u < n_cb) ? (base + 16u) : n_cb;
            for (uint32_t idx = base; idx < end; ++idx) {
                const auto& dc = deferred_cbufs_[idx];
                if (!dc.dst || dc.sz == 0) continue;
                uint32_t done = 0;
                while (done < dc.sz) {
                    uint64_t contig = 0;
                    const uint64_t cpu = tspan(dc.gva + done, &contig, wid, user);
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) break;
                    const uint32_t take = (dc.sz - done < contig) ? (dc.sz - done) : static_cast<uint32_t>(contig);
                    std::memcpy(dc.dst + done, fastmem + cpu, take);
                    done += take;
                }
                if (done < dc.sz) std::memset(dc.dst + done, 0, dc.sz - done);
            }
        }
    }
    if (prof_w0) job_prof_w0_ns_[2] = platform::NowNs();

    // 2. Refresh live small/medium read-only SSBOs in parallel using exact 4 KiB dirty-page tracking
    const uint32_t n_ssbo = static_cast<uint32_t>(ssbo_refresh_indices_.size());
    const bool has_dp = (guest_dirty_pages_ != nullptr);
    const bool no_hw_aliases = frame_hw_aliases_.empty();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    uint64_t local_copy = 0;
    uint64_t local_skip = 0;
    for (;;) {
        const uint32_t base_si = next_ssbo_ref_.fetch_add(8u, std::memory_order_relaxed);
        if (base_si >= n_ssbo) break;
        const uint32_t end_si = (base_si + 8u < n_ssbo) ? (base_si + 8u) : n_ssbo;
        for (uint32_t si = base_si; si < end_si; ++si) {
            auto& e = ssbo_entries_[ssbo_refresh_indices_[si]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            uint32_t copied_b = 0;
            uint32_t done = 0;
            while (done < e.size) {
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (done == 0 && tlb_ep != 0 && e.cached_tlb_epoch == tlb_ep) {
                    cpu = e.cached_cpu_va;
                    contig = e.cached_contig;
                } else {
                    cpu = tspan(e.guest_va + done, &contig, wid, user);
                    if (done == 0 && tlb_ep != 0) {
                        e.cached_cpu_va = cpu;
                        e.cached_contig = contig;
                        e.cached_tlb_epoch = tlb_ep;
                    }
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                    done += step;
                    continue;
                }
                const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
                if (use_dp && !IsDirtyPageRange(cpu, take)) {
                    done += take;
                    continue;
                }
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        const uint32_t dp_rem =
                            cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                        const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                        off += (skip < take - off) ? skip : (take - off);
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + done + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + done + off, fastmem + caddr, pg);
                            ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        }
                        copied_b += pg;
                    }
                    off += pg;
                }
                done += take;
            }
            if (copied_b > 0u) {
                local_copy += copied_b;
                e.active_slot = static_cast<uint8_t>(next_s);
                e.last_upload_frame[next_s] = cur_frame;
                if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                e.clean_streak = 0;
            } else {
                local_skip += e.size;
                if (e.clean_streak < 1000u) ++e.clean_streak;
            }
            e.last_checked_frame = cur_frame;
        }
    }
    if (prof_w0) job_prof_w0_ns_[3] = platform::NowNs();

    // 3. 4-way parallel single-pass page-level dirty check + delta stage for large live RO SSBOs (>= 256 KiB)
    const uint32_t n_large = large_ssbo_count_;
    if (n_large > 0 && n_workers > 0) {
        for (uint32_t li = 0; li < n_large; ++li) {
            const auto& e = ssbo_entries_[large_ssbo_indices_[li]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            const uint32_t q0 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * wid) / n_workers);
            const uint32_t q1 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * (wid + 1u)) / n_workers);
            uint32_t pos = q0;
            bool slice_changed = false;
            while (pos < q1) {
                uint64_t contig = 0;
                const uint64_t cpu = tspan(e.guest_va + pos, &contig, wid, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (q1 - pos < 4096u) ? (q1 - pos) : 4096u;
                    pos += step;
                    continue;
                }
                const uint32_t take = (q1 - pos < contig) ? (q1 - pos) : static_cast<uint32_t>(contig);
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    constexpr uint32_t kDpSkip = 32u * cpu::kDirtyPageSize;
                    if (use_dp && (caddr & (cpu::kDirtyPageSize - 1u)) == 0u && (take - off) >= kDpSkip) {
                        const uint32_t slot = static_cast<uint32_t>((caddr >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                        if (slot + 32u <= cpu::kDirtyPageMask + 1u &&
                            (no_hw_aliases || (caddr + kDpSkip <= frame_hw_alias_min_) ||
                             (caddr >= frame_hw_alias_max_))) {
#ifdef __AVX2__
                            const __m256i v0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>((use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot));
                            const __m256i v = use_dirty_ring_
                                                  ? _mm256_or_si256(v0, _mm256_loadu_si256(
                                                                            reinterpret_cast<const __m256i*>(dp_prev_ + slot)))
                                                  : v0;
                            if (_mm256_testz_si256(v, v)) {
                                off += kDpSkip;
                                continue;
                            }
#else
                            uint64_t w0[4], w1[4]{};
                            std::memcpy(w0, (use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot, 32);
                            if (use_dirty_ring_) std::memcpy(w1, dp_prev_ + slot, 32);
                            if (((w0[0] | w1[0]) | (w0[1] | w1[1]) | (w0[2] | w1[2]) | (w0[3] | w1[3])) == 0ull) {
                                off += kDpSkip;
                                continue;
                            }
#endif
                        }
                    }
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        off += pg;
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + pos + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + pos + off, fastmem + caddr, pg);
                            ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + pos + off, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        }
                        local_copy += pg;
                        slice_changed = true;
                    }
                    off += pg;
                }
                pos += take;
            }
            if (slice_changed) {
                large_ssbo_changed_[li].store(1u, std::memory_order_relaxed);
            }
        }
        large_copy_done_.fetch_add(1u, std::memory_order_acq_rel);
        uint32_t lc_spins = 0u;
        while (large_copy_done_.load(std::memory_order_acquire) < n_workers) {
            WaitSpinOrBackoff(lc_spins, 2048u);
        }
        if (wid == 0u) {
            for (uint32_t li = 0; li < n_large; ++li) {
                auto& e = ssbo_entries_[large_ssbo_indices_[li]];
                const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
                if (large_ssbo_changed_[li].load(std::memory_order_relaxed) != 0u) {
                    const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
                    e.active_slot = static_cast<uint8_t>(next_s);
                    e.last_upload_frame[next_s] = cur_frame;
                    if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                    e.clean_streak = 0;
                    e.last_checked_frame = cur_frame;
                } else {
                    if (e.clean_streak < 1000u) ++e.clean_streak;
                    e.last_checked_frame = cur_frame;
                    local_skip += e.size;
                }
            }
        }
    }
    if (local_copy) {
        ssbo_pool_.FlushCpuFence();
        job_ssbo_copy_bytes_.fetch_add(local_copy, std::memory_order_relaxed);
    }
    if (local_skip) job_ssbo_skip_bytes_.fetch_add(local_skip, std::memory_order_relaxed);
    if (prof_w0) job_prof_w0_ns_[4] = platform::NowNs();

    // 4. 4-way parallel dirty-row memcmp for active pitch-R8 HUD font atlases!
    if (dirty_pitch_count_ > 0 && n_workers > 0) {
        for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
            const auto& job = dirty_pitch_jobs_[fi];
            const uint32_t y0 = (job.height * wid) / n_workers;
            const uint32_t y1 = (job.height * (wid + 1u)) / n_workers;
            uint32_t lmin = UINT32_MAX, lmax = 0u;
            TextureCache::CheckDirtyPitchR8Slice(job, y0, y1, &lmin, &lmax, wid);
            if (lmin < lmax) {
                uint32_t cur_min = dirty_pitch_min_y_[fi].load(std::memory_order_relaxed);
                while (lmin < cur_min && !dirty_pitch_min_y_[fi].compare_exchange_weak(cur_min, lmin, std::memory_order_relaxed)) {}
                uint32_t cur_max = dirty_pitch_max_y_[fi].load(std::memory_order_relaxed);
                while (lmax > cur_max && !dirty_pitch_max_y_[fi].compare_exchange_weak(cur_max, lmax, std::memory_order_relaxed)) {}
            }
        }
    }
    if (prof_w0) job_prof_w0_ns_[5] = platform::NowNs();
}

void ParallelRecorder::WorkerLoop(Worker& w) {
    uint64_t seen_epoch = 0;
#ifndef MARIACHII_HOST_BUILD
    uint64_t applied_aff = sched::WorkerAffinity(w.id, HOT_PARAM(aff_workers_mask));
#endif
    for (;;) {
        uint64_t ep = job_epoch_.load(std::memory_order_acquire);
        if (ep == seen_epoch) {
            cpu_trace::Span wait(cpu_trace::Work::WaitJobs, w.id);
            const uint32_t sm = HOT_PARAM(stage2_spin_mode);
            const int spin_limit = (sm == 1u) ? 0 : ((sm == 2u) ? 4096 : 512);
            // Short spin keeps intra-frame dispatches low-latency while yielding SMT cycles to guest cores.
            for (int spin = 0; spin < spin_limit && ep == seen_epoch; ++spin) {
                _mm_pause();
                ep = job_epoch_.load(std::memory_order_acquire);
            }
            // Inside a snapshot window the next dispatch is imminent and the guest
            // is blocked on it, so stay awake instead of paying a wake-up per job.
            if (ep == seen_epoch) ep = snap_window_.Spin(job_epoch_, seen_epoch);
            if (ep == seen_epoch) {
                pthread_mutex_lock(&worker_mtx_);
                workers_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                while ((ep = job_epoch_.load(std::memory_order_seq_cst)) == seen_epoch) {
                    pthread_cond_wait(&worker_cv_, &worker_mtx_);
                }
                workers_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                pthread_mutex_unlock(&worker_mtx_);
            }
        }
        seen_epoch = ep;
        if (stop_workers_.load(std::memory_order_acquire)) {
            return;
        }
#ifndef MARIACHII_HOST_BUILD
        {
            const uint64_t want_aff = sched::WorkerAffinity(w.id, HOT_PARAM(aff_workers_mask));
            if (want_aff != applied_aff) {
                applied_aff = want_aff;
                scePthreadSetaffinity(pthread_self(), applied_aff);
            }
        }
#endif

        const uint32_t job_workers = static_cast<uint32_t>(ep & 7u);
        if (w.id < job_workers) {
            const auto kind = static_cast<WorkerJobKind>(job_kind_.load(std::memory_order_relaxed));
            cpu_trace::Span job(cpu_trace::Work::Worker, w.id * 16u + static_cast<uint32_t>(kind));
            if (kind == WorkerJobKind::SnapshotConstants) {
                CopyDeferredConstants(w.id);
                completed_workers_.Finish();
                continue;
            }
            if (kind == WorkerJobKind::BgRefreshSsbos) {
                RunWorkerBgRefreshSsbos(w);
                const bool chain = bg_chain_constants_;
                bg_ssbo_workers_done_.Finish();
                if (chain) {
                    CopyDeferredConstants(w.id);
                }
                completed_workers_.Finish();
                continue;
            }
            if (kind == WorkerJobKind::CopyCbufsAndRefreshSsbos) {
                RunWorkerCopyAndRefresh(w);
                completed_workers_.Finish();
                continue;
            }
            if (kind == WorkerJobKind::ResolveTextures) {
                RunWorkerResolveTextures(w);
                completed_workers_.Finish();
                continue;
            }
            if (kind == WorkerJobKind::CustomFor) {
                const uint32_t b0 = (pfor_count_ * w.id) / job_workers;
                const uint32_t b1 = (pfor_count_ * (w.id + 1u)) / job_workers;
                if (b0 < b1) pfor_fn_(b0, b1, w.id, pfor_user_);
                completed_workers_.Finish();
                continue;
            }
            const uint32_t fslot = cur_slot_;
            const uint64_t recording_start = platform::NowNs();
            const VkResult reset = ctx_->ResetCommandPool(ctx_->device, w.pools[fslot], 0);
            if (reset != VK_SUCCESS && reset != VK_ERROR_OUT_OF_HOST_MEMORY && reset != VK_ERROR_OUT_OF_DEVICE_MEMORY)
                VkContext::StopOnGpuError("reset worker command pool", reset);
            const auto& passes = *cur_passes_;
            const auto& draws = *cur_draws_;
            const uint32_t total_chunks = pass_chunk_count_;

            const DrawResources* res_base =
                (cur_draw_res_ != nullptr && cur_draw_res_->size() == draws.size())
                    ? cur_draw_res_->data()
                    : nullptr;
            const bool pool_ok = (reset == VK_SUCCESS);
            uint32_t local_cb = 0u;
            for (;;) {
                const uint32_t ci = next_pass_.fetch_add(1, std::memory_order_relaxed);
                if (ci >= total_chunks) break;
                RecordSecondaryChunk(w, ci, local_cb, fslot, pool_ok, passes, draws, res_base);
            }
            const uint64_t w_end_ns = platform::NowNs();
            timeline::Worker(next_present_seq_, w.id, recording_start, w_end_ns);
            completed_workers_.Finish();
        }
    }
}

} // namespace mariachii::gpu

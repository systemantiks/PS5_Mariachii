// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle_gpu_internal.h"
#include "kernel/ipc_video.h"
#include "gpu/debug_server.h"
#include "gpu/geometry_plan.h"
#include "kernel/vertex_preflight.h"
#include "platform/ps5/video_out.h"
#include "video/host1x_video.h"
#include "kernel/ipc_gpu_submit.h"
#include "cpu/a64_jit.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "kernel/frame_pace.h"
#include "memory/guest_memory.h"
#include "memory/scene_residency.h"
#include "kernel/microkernel.h"
#include "kernel/sync_trace.h"
#include "gpu/guest_span_read.h"
#include "gpu/mframe.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_regs.h"
#include "kernel/frame_timeline.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/memory_account.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "shader/compiler_interface.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {

extern std::atomic<uint32_t> g_ipc_session_gen;


void IpcHle::PublishFrameSemaphores(uint32_t slot, bool dma, bool snapshot_ready, uint64_t seq) {
    auto& sems = recording_frame_.sems;
    if (dma) slot_has_dma_rb_[slot] = true;
    const uint32_t smode = ActiveSyncMode();
    const bool has_any_ssbo = recorder_->HasPendingSsboReadbacks(slot);
    const bool has_cpu_ssbo = recorder_->HasCpuVisibleSsboReadbacks(slot) ||
                              recorder_->HasPendingDmaSsboReadbacks(slot);
    const bool has_sf_occ = (smode == 0u) || recorder_->HasSameFrameOccRead(slot);
    const bool trace_on = sync_trace::Active();

    uint32_t cpu_rb_first_cs = UINT32_MAX, cpu_rb_last_cs = 0u;
    const bool has_cpu_cs = (recorder_ != nullptr &&
                             recorder_->FrameCpuReadSsboComputeBound(slot, &cpu_rb_first_cs, &cpu_rb_last_cs));
    (void)cpu_rb_last_cs;

    if (has_cpu_cs) {
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (recording_frame_.gpu_syncpts[sp] != 0u &&
                (recording_frame_.sp_prod_mask[sp] & gpu::kProdGpuSsboWrite) != 0u) {
                recording_frame_.sp_prod_mask[sp] |= gpu::kProdCpuReadSsbo;
            }
        }
    }

    if (!sems.empty()) {
        if (has_cpu_cs) {
            for (auto& s : sems) {
                if (s.point == gpu::ReleasePoint::Completion &&
                    s.after_compute > cpu_rb_first_cs &&
                    (s.producer_mask & gpu::kProdGpuSsboWrite) != 0u) {
                    s.producer_mask |= gpu::kProdCpuReadSsbo;
                    if (s.syncpt_id < kGpuSyncptEnd) {
                        recording_frame_.sp_prod_mask[s.syncpt_id] |= gpu::kProdCpuReadSsbo;
                    }
                }
            }
        }
        const uint32_t total_passes = static_cast<uint32_t>(recording_frame_.passes.size());
        const uint32_t total_computes = static_cast<uint32_t>(recording_frame_.computes.size());
        const uint32_t total_work = total_passes + total_computes;
        const bool has_gpu_work = total_work > 0u;
        const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
        bool has_ts_report = false;
        if (has_gpu_work) {
            for (const auto& s : sems) {
                const bool is_shim = (s.gpu_va >= shim_base &&
                                      s.gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull);
                if (!is_shim && s.long_report && s.payload == 0u && s.gpu_va >= 0x100000ull) {
                    has_ts_report = true;
                    break;
                }
            }
        }
        uint64_t slot_ts_start = 0ull;
        uint64_t slot_ts_end = 0ull;
        uint32_t slot_ts_work = 0u;
        const uint64_t raw_game_busy_ns =
            (has_ts_report && recorder_ != nullptr) ? recorder_->LastKnownGameGpuBusyNs() : 0ull;
        pthread_mutex_lock(&gpu_mtx_);
        const bool prior_nonempty = !slot_pending_sems_[slot].empty();
        if (!prior_nonempty) {
            slot_rb_sp_mask_[slot] = 0u;
            slot_total_passes_[slot] = total_passes;
            slot_total_computes_[slot] = total_computes;
            slot_ts_start_ns_[slot] = 0ull;
            slot_ts_end_ns_[slot] = 0ull;
            slot_ts_total_work_[slot] = 0u;
        } else {
            if (total_passes > slot_total_passes_[slot]) slot_total_passes_[slot] = total_passes;
            if (total_computes > slot_total_computes_[slot]) slot_total_computes_[slot] = total_computes;
        }
        if (has_ts_report) {
            if (slot_ts_end_ns_[slot] == 0ull) {
                // Single-write coherent GPU timestamps: scale pure game GPU busy time (excluding
                // simulated Fat/Slim ballast) with Boost /4 headroom so host RADV emulation latency
                // and cold shader compiles never trigger guest DRS resolution halving, while keeping
                // strict intra-frame and inter-frame monotonicity across all immediate and deferred
                // timestamp reports in the slot without retroactive overwrites.
                uint64_t span = raw_game_busy_ns / 4ull;
                const uint64_t min_span = std::max<uint64_t>(static_cast<uint64_t>(total_work) * 1000ull, 10'000ull);
                constexpr uint64_t kMaxSpanNs = 4'000'000ull;
                if (span < min_span) span = min_span;
                if (span > kMaxSpanNs) span = kMaxSpanNs;
                const uint64_t now_ns = GuestNowNs();
                const uint64_t t_end = std::max<uint64_t>(now_ns, last_gpu_ts_end_ns_ + span + 1000ull);
                const uint64_t t_start = t_end - span;
                last_gpu_ts_end_ns_ = t_end;
                slot_ts_start_ns_[slot] = t_start;
                slot_ts_end_ns_[slot] = t_end;
                slot_ts_total_work_[slot] = total_work;
            }
            slot_ts_start = slot_ts_start_ns_[slot];
            slot_ts_end = slot_ts_end_ns_[slot];
            slot_ts_work = slot_ts_total_work_[slot];
        }
        pthread_mutex_unlock(&gpu_mtx_);
        std::vector<PendingGpuSem> deferred;
        uint32_t deferred_sp_mask = 0u;
        gpu::CrossPageSemaphoreOrder order;
        gpu::CrossPageSemaphoreOrder shadow_order;
        uint32_t published = 0;
        uint32_t blocked = 0;
        for (const auto& s : sems) {
            if (s.gpu_va < 0x100000ull) continue; // null/unmapped report is a no-op
            const uint64_t mapped = TranslateGpuVaLockFree(s.gpu_va);
            const uint64_t raw_va =
                (mapped != 0ull) ? mapped
                                 : (gpu_map_count_.load(std::memory_order_acquire) == 0u ? s.gpu_va : 0ull);
            const uint64_t cpu_va = (raw_va >= 0x8000000ull && raw_va < 0x4000000000ull) ? raw_va : 0ull;
            uint64_t mirror_va = 0ull;
            if (cpu_va != 0ull) {
                if (IsSemRegionSecondPage(cpu_va)) {
                    const uint64_t mva = cpu_va - 0x1000ull;
                    if (!IsSemDirectWord(mva)) mirror_va = mva;
                } else if (IsSemRegionFirstPage(cpu_va)) {
                    mirror_va = cpu_va + 0x1000ull;
                }
            }
            gpu::SemClassifyInput in{};
            in.cpu_va = cpu_va;
            in.mirror_va = mirror_va;
            in.point = s.point;
            in.long_report = s.long_report;
            in.producer_mask = has_sf_occ
                                   ? s.producer_mask
                                   : static_cast<uint8_t>(s.producer_mask & ~gpu::kProdOccQuery);
            in.syncpt_id = s.syncpt_id;
            in.slot_has_dma_rb = dma;
            in.slot_has_any_ssbo_rb = has_any_ssbo;
            in.slot_has_cpu_ssbo_rb = has_cpu_ssbo;
            in.snapshot_ready = snapshot_ready;
            in.prior_pending_nonempty = prior_nonempty;
            in.sync_mode = smode;

            gpu::SemClassifyResult res{};
            bool hot_ok = false;
            bool hot_handled = false;
#ifndef MARIACHII_PUBLIC_BUILD
            if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::SyncPolicy)) {
                MARIACHII_HOT_CALL_GUARDED(
                    hot::HotSlot::SyncPolicy, hot::HotSyncOps, hot::HotReaderId::RenderThread,
                    classify_sem, hot_ok, hot_handled,
                    &in, &order, smode == 0u ? &shadow_order : nullptr, &res);
            }
#endif
            if (!(hot_ok && hot_handled)) {
                res = gpu::ClassifySemaphore(in, order, smode == 0u ? &shadow_order : nullptr);
            }
            if (trace_on) {
                sync_trace::Record(
                    sync_trace::Kind::SemClassified, seq, s.gpu_va, submit_seq_counter_, slot,
                    static_cast<uint32_t>(s.channel_id),
                    sync_trace::PackSpScope(s.syncpt_id,
                                            static_cast<uint8_t>((res.defer ? 1u : 0u) |
                                                                 (res.shadow_would_defer ? 2u : 0u) |
                                                                 (static_cast<uint8_t>(s.point) << 2)),
                                            s.producer_mask, static_cast<uint8_t>(res.verdict)),
                    s.payload, static_cast<uint32_t>(res.shadow_verdict),
                    static_cast<uint32_t>(cpu_va & 0xFFFFFFFFu), static_cast<uint32_t>(cpu_va >> 32));
            }
            if (res.defer) {
                deferred.push_back(s);
                blocked += (s.point == gpu::ReleasePoint::InputsConsumed) ? 1u : 0u;
                if (s.syncpt_id < kGpuSyncptEnd) {
                    deferred_sp_mask |= (1u << s.syncpt_id);
                }
            } else {
                uint64_t sem_ts = s.inline_ts_ns;
                const bool is_shim = (s.gpu_va >= shim_base &&
                                      s.gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull);
                if (sem_ts == 0ull && !is_shim && has_gpu_work && s.long_report && s.payload == 0u &&
                    slot_ts_end > slot_ts_start && slot_ts_work > 0u) {
                    double frac = static_cast<double>(s.after_pass + s.after_compute) /
                                  static_cast<double>(slot_ts_work);
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                    sem_ts = slot_ts_start +
                             static_cast<uint64_t>(static_cast<double>(slot_ts_end - slot_ts_start) * frac);
                }
                WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report, sem_ts);
                ++published;
                if (trace_on) {
                    sync_trace::Record(
                        sync_trace::Kind::SemPublished, seq, s.gpu_va, submit_seq_counter_, slot,
                        static_cast<uint32_t>(s.channel_id),
                        sync_trace::PackSpScope(s.syncpt_id, 1u, s.producer_mask, static_cast<uint8_t>(res.verdict)),
                        s.payload, 0u, 0u, 0u);
                }
            }
        }
        if (!deferred.empty()) {
            pthread_mutex_lock(&gpu_mtx_);
            auto& pending = slot_pending_sems_[slot];
            pending.insert(pending.end(), deferred.begin(), deferred.end());
            slot_rb_sp_mask_[slot] |= deferred_sp_mask;
            pthread_mutex_unlock(&gpu_mtx_);
        }
        if (snapshot_ready) {
            timeline::Set(seq, timeline::SnapshotSemaphores, published);
            timeline::Set(seq, timeline::OrderedSemaphores, blocked);
        }
        sems.clear();
    }

    // Per-channel syncpoint advancement at Snapshot for channels with zero DMA/CPU-visible readbacks.
    if (snapshot_ready && smode >= 1u && !dma) {
        auto& frame = recording_frame_;
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (frame.gpu_syncpts[sp] == 0u) continue;
            const uint8_t pmask = frame.sp_prod_mask[sp];
            const bool sp_has_dma = (pmask & gpu::kProdDmaReadback) != 0u;
            const bool sp_has_cpu_ssbo = (pmask & gpu::kProdCpuReadSsbo) != 0u;
            const bool sp_deferred_sem = (slot_rb_sp_mask_[slot] & (1u << sp)) != 0u;
            const bool safe_now =
                !sp_has_dma && !sp_deferred_sem &&
                (smode >= 2u || !sp_has_cpu_ssbo);
            if (safe_now) {
                AdvanceCompletedGpuSyncpt(sp, frame.gpu_syncpts[sp]);
                frame.gpu_syncpts[sp] = 0u;
            }
        }
    }
}

bool IpcHle::Stage1HasPendingReadback() const {
    if (stage1_ == nullptr) return false;
    if (!stage1_->Computes().empty() || !stage1_->OccQueries().empty()) return true;
    for (const auto& cp : stage1_->GpuCopies()) {
        if ((cp.kind == gpu::GpuCopyKind::DmaBufferCopy && cp.copy_bytes >= 4u && cp.copy_bytes <= 2097152u) ||
            (cp.kind == gpu::GpuCopyKind::Fermi2DBlit && cp.dst_linear != 0u) ||
            cp.kind == gpu::GpuCopyKind::DmaImageToBuffer) {
            return true;
        }
    }
    for (const auto& p : stage1_->Passes()) {
        if (p.rt_linear_mask != 0u) return true;
        if (p.draw_count > 0u && p.HasAnyColorRt() && p.rt_depth <= 1u && !p.rt_is_volume &&
            p.rt_base_layer == 0u && p.width > 0u && p.height > 0u &&
            static_cast<uint64_t>(p.width) * static_cast<uint64_t>(p.height) <= 4096ull) {
            return true;
        }
    }
    return false;
}

void IpcHle::NotifyFenceWatch(uint32_t slot, uint64_t gen) {
    if (slot >= 2u || gen == 0ull || !fence_watch_started_) return;
    pthread_mutex_lock(&fence_watch_mtx_);
    fence_watch_gen_[slot] = gen;
    fence_watch_armed_[slot] = true;
    pthread_cond_signal(&fence_watch_cv_);
    pthread_mutex_unlock(&fence_watch_mtx_);
}

void* IpcHle::FenceWatchThreadEntry(void* arg) {
    scePthreadSetaffinity(pthread_self(), sched::kBackgroundCpuMask);
    scePthreadSetprio(pthread_self(), sched::kPrioFlipObserver);
    static_cast<IpcHle*>(arg)->FenceWatchLoop();
    return nullptr;
}

void IpcHle::FenceWatchLoop() {
    for (;;) {
        pthread_mutex_lock(&fence_watch_mtx_);
        while (!fence_watch_stop_ && !fence_watch_armed_[0] && !fence_watch_armed_[1]) {
            pthread_cond_wait(&fence_watch_cv_, &fence_watch_mtx_);
        }
        if (fence_watch_stop_) {
            pthread_mutex_unlock(&fence_watch_mtx_);
            break;
        }
        uint32_t s = 0u;
        if (fence_watch_armed_[0] && fence_watch_armed_[1]) {
            s = (fence_watch_gen_[0] <= fence_watch_gen_[1]) ? 0u : 1u;
        } else {
            s = fence_watch_armed_[0] ? 0u : 1u;
        }
        const uint64_t gen = fence_watch_gen_[s];
        pthread_mutex_unlock(&fence_watch_mtx_);

        if (recorder_ == nullptr || gen == 0ull) {
            pthread_mutex_lock(&fence_watch_mtx_);
            if (fence_watch_gen_[s] == gen) fence_watch_armed_[s] = false;
            pthread_mutex_unlock(&fence_watch_mtx_);
            continue;
        }

        auto is_stop_or_stale = [&]() -> bool {
            if (recorder_->SlotFenceGen(s) != gen) return true;
            pthread_mutex_lock(&fence_watch_mtx_);
            const bool st = fence_watch_stop_ || !fence_watch_armed_[s] || fence_watch_gen_[s] != gen;
            pthread_mutex_unlock(&fence_watch_mtx_);
            return st;
        };

        // Only wake the owner. It rechecks the event and drains all CPU-visible
        // effects itself. The observer never writes or reuses a guest slot.
        using FwRes = gpu::ParallelRecorder::SlotFenceWaitResult;
        bool cpu_rb_signaled = false;
        bool readiness_signaled = false;
        bool fence_signaled = false;
        while (!is_stop_or_stale()) {
            if (!cpu_rb_signaled && !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                MidRbOccSatisfied(s, /*has_dma=*/false)) {
                pthread_mutex_lock(&gpu_mtx_);
                if (recorder_->SlotFenceGen(s) == gen) {
                    cpu_rb_signaled = true;
                    slot_ready_pending_.store(true, std::memory_order_release);
                    if (sync_trace::Active()) {
                        sync_trace::Record(sync_trace::Kind::FenceObserved, slot_timing_seq_[s],
                                           0, 0, s, 0, sync_trace::PackSpScope(0, 3, 0, 0), 0, 0, 0, 0);
                    }
                    pthread_cond_signal(&gpu_cv_);
                }
                pthread_mutex_unlock(&gpu_mtx_);
            }
            if (!readiness_signaled && recorder_->GuestWritesReady(s, gen)) {
                pthread_mutex_lock(&gpu_mtx_);
                if (recorder_->SlotFenceGen(s) == gen) {
                    readiness_signaled = true;
                    slot_ready_pending_.store(true, std::memory_order_release);
                    if (sync_trace::Active()) {
                        sync_trace::Record(sync_trace::Kind::FenceObserved, slot_timing_seq_[s],
                                           0, 0, s, 0, sync_trace::PackSpScope(0, 2, 0, 0), 0, 0, 0, 0);
                    }
                    pthread_cond_signal(&gpu_cv_);
                }
                pthread_mutex_unlock(&gpu_mtx_);
            }
            const FwRes wr = recorder_->WaitSlotFenceHandle(s, gen, 0ull);
            if (wr == FwRes::Signaled) {
                fence_signaled = true;
                break;
            }
            if (wr == FwRes::StaleOrCompleted) {
                if (recorder_->SlotFenceGen(s) == gen) {
                    fence_signaled = true;
                }
                break;
            }
            const bool fast_wake =
                (syncpt_mem_armed_mask_.load(std::memory_order_relaxed) != 0u) ||
                (__atomic_load_n(&active_syncpt1_waiters_, __ATOMIC_RELAXED) != 0u);
#ifdef MARIACHII_HOST_BUILD
            usleep(fast_wake ? 25u : 100u);
#else
            sceKernelUsleep(fast_wake ? 25u : 100u);
#endif
        }
        if (fence_signaled) {
            pthread_mutex_lock(&gpu_mtx_);
            if (!readiness_signaled && recorder_->SlotFenceGen(s) == gen)
                slot_ready_pending_.store(true, std::memory_order_release);
            pthread_cond_signal(&gpu_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
        }
        pthread_mutex_lock(&fence_watch_mtx_);
        if (fence_watch_gen_[s] == gen) {
            fence_watch_armed_[s] = false;
        }
        pthread_mutex_unlock(&fence_watch_mtx_);
    }
}

void IpcHle::HotWakeThunk(void* user) {
    if (user != nullptr) {
        static_cast<IpcHle*>(user)->NotifyHotPending();
    }
}

bool IpcHle::HasPendingHotState() const noexcept {
#ifdef MARIACHII_PUBLIC_BUILD
    return false;
#else
    if (hot::GlobalHotConfig().HasPending() || hot::GlobalHotConfig().AffinityDirty() ||
        hot::GlobalHotLoader().HasAnyPending()) {
        return true;
    }
    if (dbg_state_ != nullptr) {
        if (dbg_state_->req_jit_invalidate.load(std::memory_order_acquire) != 0u ||
            dbg_state_->req_shader_invalidate_va.load(std::memory_order_acquire) != 0ull) {
            return true;
        }
    }
    return false;
#endif
}

void IpcHle::CommitHotStateAtQuiescentBoundary([[maybe_unused]] uint64_t pres_num) {
#ifndef MARIACHII_PUBLIC_BUILD
    bool aff_changed = false;
    if (hot::GlobalHotConfig().CommitAtFrameBoundary(pres_num, &aff_changed)) {
        const auto& hc = hot::GlobalHotConfig().Active();
        if (dbg_state_ != nullptr) {
            dbg_state_->flag_sync_mode.store(hc.sync_mode, std::memory_order_release);
            dbg_state_->flag_vtx_static.store(hc.vtx_static, std::memory_order_release);
            dbg_state_->flag_hle_dp_skip.store(hc.hle_dp_skip, std::memory_order_release);
            dbg_state_->flag_async_present.store(hc.async_present, std::memory_order_release);
        }
        if (guest_mem_ != nullptr && hc.sim_dm_ballast_mib != guest_mem_->SimDmBallastMiB()) {
            (void)guest_mem_->SyncSimDmBallast(hc.sim_dm_ballast_mib);
        }
        const uint32_t remote_fps = frame_pace::Sanitize(hc.pace_target_fps);
        const uint32_t want_fps = remote_fps ? remote_fps : pace_request_fps_.load(std::memory_order_acquire);
        if (want_fps != pace_target_fps_.load(std::memory_order_acquire)) ApplyTargetFrameRate();
    }
    hot::GlobalHotLoader().CommitPendingAtFrameBoundary(pres_num);
    if (aff_changed || hot::GlobalHotConfig().ConsumeAffinityDirty()) {
        if (kern_ != nullptr) {
            (void)kern_->ReapplyLiveGuestAffinities();
        }
        hot::GlobalHotConfig().RecordAffinityApplied();
    }
    if (dbg_state_ != nullptr) {
        const uint32_t jit_scope = dbg_state_->req_jit_invalidate.exchange(0u, std::memory_order_acq_rel);
        if (jit_scope != 0u) {
            if (jit_ != nullptr) {
                const size_t freed = jit_->InvalidateCache(jit_scope);
                hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, jit_->JitEpoch(), freed);
            } else {
                hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, 0ull, 0ull);
            }
        }
        const uint64_t sh_va = dbg_state_->req_shader_invalidate_va.exchange(0ull, std::memory_order_acq_rel);
        if (sh_va != 0ull) {
            uint32_t evicted = 0u;
            if (recorder_ != nullptr) {
                evicted = recorder_->InvalidateShaderByVa(sh_va);
            }
            if (preflight_ != nullptr) {
                std::memset(preflight_->pipelines, 0, sizeof(preflight_->pipelines));
            }
            hot::GlobalHotConfig().RecordShaderInvalidate(sh_va, evicted);
        }
    }
#endif
}

void IpcHle::NotifyHotPending() {
    pthread_mutex_lock(&gpu_mtx_);
    if (!gpu_thread_started_) {
        // Pre-first-GPFIFO/Present boot window: no GPU or render threads are running yet.
        CommitHotStateAtQuiescentBoundary(present_count_);
        pthread_mutex_unlock(&gpu_mtx_);
        return;
    }
    pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::GpuThreadLoop() {
    pending_rb_sem_since_ns_ = 0;
    uint64_t unsub_sp_since_ns = 0;
    bool was_menu_pausing = false;
    for (;;) {
        GpuWorkItem item{};
        pthread_mutex_lock(&gpu_mtx_);
        ServiceRenderer();
        if (gpu_stop_) {
            gpu_busy_ = false;
            pthread_cond_broadcast(&gpu_done_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
            break;
        }
        if (gpu_queue_.empty()) {
            cpu_trace::Span wait(cpu_trace::Work::WaitInput);
            while (gpu_queue_.empty() && !gpu_stop_) {
#ifndef MARIACHII_PUBLIC_BUILD
                if (frame_phase_ == FramePhase::Idle && !preparing_prefix_ && !pending_prefix_.count &&
                    !parse_busy_ && HasPendingHotState()) {
                    pthread_mutex_unlock(&gpu_mtx_);
                    CommitHotStateAtQuiescentBoundary(present_count_);
                    pthread_mutex_lock(&gpu_mtx_);
                    if (gpu_stop_ || !gpu_queue_.empty()) break;
                }
#endif
                if (display_requested_.load(std::memory_order_acquire) && frame_phase_ == FramePhase::Idle &&
                    !preparing_prefix_ && !pending_prefix_.count) {
                    const uint64_t generation = display_generation_.load(std::memory_order_acquire);
                    // The producer still owns the renderer while draining
                    // pending presents and overlay slots. Keep waits off the
                    // ticker and let a canceled handoff resume guest work.
                    gpu_busy_ = true;
                    pthread_mutex_unlock(&gpu_mtx_);
                    if (recorder_) recorder_->AcquireMenuDisplay();
                    pthread_mutex_lock(&gpu_mtx_);
                    gpu_busy_ = false;
                    pthread_cond_broadcast(&gpu_done_cv_);
                    if (gpu_stop_ || !gpu_queue_.empty() || frame_phase_ != FramePhase::Idle ||
                        preparing_prefix_ || pending_prefix_.count ||
                        !display_requested_.load(std::memory_order_acquire) ||
                        generation != display_generation_.load(std::memory_order_acquire)) continue;
                    display_grant_generation_ = generation;
                    display_released_ = true;
                    while (!gpu_stop_ && display_requested_.load(std::memory_order_acquire) &&
                           generation == display_generation_.load(std::memory_order_acquire)) {
                        // Cancellation never blocks on gpu_mtx_. Its broadcast
                        // can race this wait, so bound that window even when
                        // the ticker exits immediately after cancellation.
                        timespec deadline{};
                        clock_gettime(CLOCK_REALTIME, &deadline);
                        deadline.tv_nsec += 100'000'000L;
                        if (deadline.tv_nsec >= 1'000'000'000L) {
                            ++deadline.tv_sec;
                            deadline.tv_nsec -= 1'000'000'000L;
                        }
                        pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &deadline);
                    }
                    display_released_ = false;
                    pending_rb_sem_since_ns_ = 0;
                    unsub_sp_since_ns = 0;
                    last_nonpresent_parse_ns_ = platform::NowNs();
                    continue;
                }
#ifndef MARIACHII_HOST_BUILD
                // An idle applet redraw is a real flip. Defer it until Sol
                // hands the display back, even after the final step request.
                if (keyboard_redraw_ && !recorder_->MenuStepping() &&
                    frame_phase_ == FramePhase::Idle && !preparing_prefix_) {
                    keyboard_redraw_ = false;
                    if (keyboard_.Visible() || keyboard_standalone_) {
                        const bool entering = !keyboard_standalone_;
                        keyboard_standalone_ = keyboard_.Visible();
                        gpu_busy_ = true;
                        pthread_mutex_unlock(&gpu_mtx_);
                        recorder_->PresentIdleKeyboard(entering, vsync_ticks_.load(std::memory_order_acquire));
                        pthread_mutex_lock(&gpu_mtx_);
                        if (gpu_stop_ || !gpu_queue_.empty()) break;
                    }
                }
#endif
                auto any_gpu_sp_pending = [&]() -> bool {
                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                        if (frame_max_gpu_syncpt_[sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                            return true;
                        }
                    }
                    return false;
                };
                const uint32_t sp_mem_mask = syncpt_mem_armed_mask_.load(std::memory_order_acquire);
                const bool sp_mem_armed = (sp_mem_mask != 0u);
                const bool sp_poll_only = !sp_mem_armed && active_syncpt1_waiters_ == 0u &&
                                          syncpt1_poll_req_.load(std::memory_order_acquire);
                if (active_syncpt1_waiters_ > 0u || sp_mem_armed || sp_poll_only) {
                    const bool has_parked = (stage1_ != nullptr && stage1_->HasParkedChannels());
                    if (!has_parked) {
                        std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
                    }
                    const bool stage1_rb = Stage1HasPendingReadback();
                    // First, drain any Vulkan slot whose GPU fence is ALREADY signaled (0 ms, non-blocking).
                    // Double-buffered engines frequently poll/wait on Frame N-1 while Frame N is in flight;
                    // advancing the already-completed slot avoids serializing the entire pipeline.
                    if (recorder_ != nullptr) {
                        bool any_ready_slot = false;
                        uint32_t ready_mask = 0u;
                        uint32_t early_rb_mask = 0u;
                        const bool can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            bool slot_has = slot_has_dma_rb_[s] || recorder_->HasPendingCopyReadbacks(s) ||
                                            !slot_pending_sems_[s].empty() ||
                                            recorder_->HasPendingOccQueries(s) ||
                                            recorder_->HasPendingSsboReadbacks(s);
                            for (uint32_t sp = kGpuSyncptBase; !slot_has && sp < kGpuSyncptEnd; ++sp) {
                                if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    slot_has = true;
                                }
                            }
                            if (slot_has && recorder_->PollSlotReadbacks(s)) {
                                ready_mask |= (1u << s);
                                any_ready_slot = true;
                            } else if (can_drain_ssbo && slot_has &&
                                       !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                                       !slot_has_dma_rb_[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                                       recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                                       MidRbOccSatisfied(s, slot_has_dma_rb_[s])) {
                                early_rb_mask |= (1u << s);
                                any_ready_slot = true;
                            }
                        }
                        if (any_ready_slot) {
                            uint32_t prev_sp[kGpuSyncptEnd]{};
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                prev_sp[sp] = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                            }
                            // Prefix planning owns a separate translation lane.
                            // Worker jobs serialize via the recorder's pool lock.
                            const bool parallel = can_drain_ssbo && HOT_PARAM(readback_parallel);
                            pthread_mutex_unlock(&gpu_mtx_);
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if ((ready_mask & (1u << s)) != 0u) {
                                    if (can_drain_ssbo && recorder_ != nullptr && ActiveSyncMode() >= 1u &&
                                        recorder_->HasPendingSsboReadbacks(s)) {
                                        DrainSlotReadbacks(s, false, 0.0,
                                                           /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true,
                                                           /*priority_only=*/true,
                                                           /*allow_parallel=*/parallel);
                                    }
                                    if (recorder_ == nullptr || !can_drain_ssbo ||
                                        recorder_->HasPendingSsboReadbacks(s) ||
                                        recorder_->HasPendingOccQueries(s) ||
                                        recorder_->HasPendingCopyReadbacks(s) ||
                                        HasSlotPendingSems(s) || HasSlotPendingSyncpt(s) ||
                                        slot_has_dma_rb_[s]) {
                                        DrainSlotReadbacks(s, false, 0.0,
                                                           /*drain_ssbos=*/can_drain_ssbo,
                                                           /*concurrent_guest=*/true,
                                                           /*priority_only=*/false,
                                                           /*allow_parallel=*/parallel);
                                    }
                                } else if ((early_rb_mask & (1u << s)) != 0u) {
                                    recorder_->ClearCpuRbEventArmed(s);
                                    slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                                    DrainSlotReadbacks(s, false, 0.0,
                                                       /*drain_ssbos=*/true,
                                                       /*concurrent_guest=*/true,
                                                       /*priority_only=*/true,
                                                       /*allow_parallel=*/false);
                                }
                            }
                            pthread_mutex_lock(&gpu_mtx_);
                            bool polled_advanced = false;
                            uint32_t advanced_mask = 0u;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (__atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED) > prev_sp[sp]) {
                                    polled_advanced = true;
                                    advanced_mask |= (1u << sp);
                                }
                            }
                            if (advanced_mask != 0u) {
                                syncpt_mem_armed_mask_.fetch_and(~advanced_mask, std::memory_order_release);
                            }
                            if (gpu_stop_ || !gpu_queue_.empty()) break;
                            if (polled_advanced && active_syncpt1_waiters_ == 0u &&
                                syncpt_mem_armed_mask_.load(std::memory_order_acquire) == 0u) {
                                syncpt1_poll_req_.store(false, std::memory_order_release);
                                continue;
                            }
                        }
                    }
                    if (sp_poll_only) {
                        // Non-blocking QueryCounter poll: never stall on an in-flight Vulkan frame.
                        // If both slots are idle and there is no pending Stage 1 readback, we can
                        // advance unsubmitted CPU-only syncpoints immediately with 0 ms GPU stall.
                        bool any_slot_busy = false;
                        for (uint32_t s = 0u; s < 2u && !any_slot_busy; ++s) {
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    any_slot_busy = true;
                                    break;
                                }
                            }
                        }
                        if (!any_slot_busy && !stage1_rb && frame_phase_ == FramePhase::Idle &&
                            !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                            slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty()) {
                            uint32_t safe_targets[kGpuSyncptEnd]{};
                            bool any_unsub = false;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                uint32_t target_sp = frame_max_gpu_syncpt_[sp];
                                if (has_parked && parked_min_gpu_syncpt_[sp] != 0u && target_sp >= parked_min_gpu_syncpt_[sp]) {
                                    target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                                }
                                if (target_sp > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    safe_targets[sp] = target_sp;
                                    any_unsub = true;
                                }
                            }
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                            if (any_unsub) {
                                pthread_mutex_unlock(&gpu_mtx_);
                                if (stage1_ != nullptr) {
                                    stage1_->FlushDeferredCbufsNow();
                                    stage1_->SnapshotUnsnapshottedVbRanges();
                                }
                                FlushPendingSemaphores();
                                for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                    if (safe_targets[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                }
                                pthread_mutex_lock(&gpu_mtx_);
                                continue;
                            }
                        } else if (!stage1_rb || !any_gpu_sp_pending()) {
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                        }
                    } else {
                        // Blocking syncpoint wait (active_syncpt1_waiters_ > 0 or syncpt_mem_armed_mask_ != 0).
                        // Only wait on slots that actually advance a requested syncpoint!
                        constexpr uint32_t kAllGpuSpMask =
                            ((1u << kGpuSyncptEnd) - 1u) & ~((1u << kGpuSyncptBase) - 1u);
                        uint32_t needed_mask = sp_mem_mask;
                        if (active_syncpt1_waiters_ > 0u) {
                            uint32_t slot_wait_cnt = 0u;
                            for (uint32_t i = 0u; i < kSyncptWaiterSlots; ++i) {
                                if (syncpt1_waiters_[i].active && IsGpuSyncpt(syncpt1_waiters_[i].sp_id)) {
                                    needed_mask |= (1u << syncpt1_waiters_[i].sp_id);
                                    ++slot_wait_cnt;
                                }
                            }
                            if (active_syncpt1_waiters_ > slot_wait_cnt) {
                                needed_mask |= kAllGpuSpMask; // nvhost-ctrl blocking wait
                            }
                        }
                        int oldest_slot = -1;
                        uint32_t oldest_val = 0xFFFFFFFFu;
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            uint32_t smax = 0u;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if ((needed_mask & (1u << sp)) == 0u) continue;
                                const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                                if (slot_gpu_syncpt_[s][sp] > cur && slot_gpu_syncpt_[s][sp] > smax) {
                                    smax = slot_gpu_syncpt_[s][sp];
                                }
                            }
                            if (smax > 0u && smax < oldest_val) {
                                oldest_val = smax;
                                oldest_slot = static_cast<int>(s);
                            }
                        }
                        if (oldest_slot >= 0 && recorder_ != nullptr) {
                            // Never block gpu_thread (Stage 1 parser!) inside vkWaitForFences while
                            // an in-flight Vulkan frame is still running on GPU: PollSlotFence above
                            // already drains completed slots in 0 ms, and a short timedwait on gpu_cv_
                            // wakes gpu_thread in ~2 us the instant Guest CPU submits more GPFIFO work!
                            struct timespec ts {};
                            clock_gettime(CLOCK_REALTIME, &ts);
                            ts.tv_nsec += fence_watch_started_ ? 1'000'000l : 300'000l;
                            if (ts.tv_nsec >= 1'000'000'000l) {
                                ts.tv_sec += 1;
                                ts.tv_nsec -= 1'000'000'000l;
                            }
                            pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                            continue;
                        }
                        // Check if ANY Vulkan slot still has an in-flight GPU fence before advancing
                        // unsubmitted syncpoints; if so, yield briefly on gpu_cv_ instead of calling
                        // blocking WaitAllInFlight() on the parser thread.
                        bool any_slot_inflight = false;
                        if (recorder_ != nullptr) {
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if (!recorder_->PollSlotFence(s)) {
                                    any_slot_inflight = true;
                                }
                            }
                        }
                        if (any_slot_inflight) {
                            struct timespec ts {};
                            clock_gettime(CLOCK_REALTIME, &ts);
                            ts.tv_nsec += fence_watch_started_ ? 1'000'000l : 300'000l;
                            if (ts.tv_nsec >= 1'000'000'000l) {
                                ts.tv_sec += 1;
                                ts.tv_nsec -= 1'000'000'000l;
                            }
                            pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                            continue;
                        }
                        uint32_t safe_targets[kGpuSyncptEnd]{};
                        bool any_advance = false;
                        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                            if ((needed_mask & (1u << sp)) == 0u) continue;
                            const uint32_t max_sp = (slot_gpu_syncpt_[0][sp] > slot_gpu_syncpt_[1][sp])
                                                        ? slot_gpu_syncpt_[0][sp]
                                                        : slot_gpu_syncpt_[1][sp];
                            uint32_t target_sp = (frame_max_gpu_syncpt_[sp] > max_sp) ? frame_max_gpu_syncpt_[sp] : max_sp;
                            if (has_parked && parked_min_gpu_syncpt_[sp] != 0u && target_sp >= parked_min_gpu_syncpt_[sp]) {
                                target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                            }
                            const uint32_t completed_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                            const uint32_t safe_t = stage1_rb ? max_sp : target_sp;
                            if (safe_t > completed_sp) {
                                safe_targets[sp] = safe_t;
                                any_advance = true;
                            }
                        }
                        if (!stage1_rb || any_advance || !any_gpu_sp_pending()) {
                            syncpt_mem_armed_mask_.fetch_and(~sp_mem_mask, std::memory_order_release);
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                        }
                        if (any_advance) {
                            const bool can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
                            const bool can_flush_psem =
                                !stage1_rb && can_drain_ssbo &&
                                !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty();
                            const bool parallel = can_drain_ssbo && HOT_PARAM(readback_parallel);
                            pthread_mutex_unlock(&gpu_mtx_);
                            const uint64_t tsp0 = platform::NowNs();
                            if (recorder_ != nullptr) {
                                for (uint32_t s = 0u; s < 2u; ++s) {
                                    if (can_drain_ssbo && ActiveSyncMode() >= 1u &&
                                        recorder_->HasPendingSsboReadbacks(s)) {
                                        DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true, /*priority_only=*/true,
                                                           /*allow_parallel=*/parallel);
                                    }
                                    if (!can_drain_ssbo || recorder_->HasPendingSsboReadbacks(s) ||
                                        recorder_->HasPendingOccQueries(s) ||
                                        recorder_->HasPendingCopyReadbacks(s) ||
                                        HasSlotPendingSems(s) || HasSlotPendingSyncpt(s) ||
                                        slot_has_dma_rb_[s]) {
                                        DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/can_drain_ssbo,
                                                           /*concurrent_guest=*/true, /*priority_only=*/false,
                                                           /*allow_parallel=*/parallel);
                                    }
                                }
                            }
                            if (stage1_ != nullptr) {
                                stage1_->FlushDeferredCbufsNow();
                                stage1_->SnapshotUnsnapshottedVbRanges();
                            }
                            if (can_flush_psem && !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                !HasSlotPendingSems(0u) && !HasSlotPendingSems(1u)) {
                                FlushPendingSemaphores();
                            }
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (safe_targets[sp] > 0u) {
                                    AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                }
                            }
                            acc_sp_wait_ms_ += static_cast<double>(platform::NowNs() - tsp0) / 1e6;
                            pthread_mutex_lock(&gpu_mtx_);
                            continue;
                        }
                    }
                }
                if (!pending_sems_.empty() && frame_phase_ == FramePhase::Idle &&
                    !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                    slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty() &&
                    (stage1_ == nullptr ||
                     (stage1_->Draws().empty() && stage1_->Computes().empty() && stage1_->GpuCopies().empty()))) {
                    pending_rb_sem_since_ns_ = 0;
                    pthread_mutex_unlock(&gpu_mtx_);
                    FlushPendingSemaphores();
                    pthread_mutex_lock(&gpu_mtx_);
                    continue;
                }
                if (stage1_ != nullptr && stage1_->HasParkedChannels()) {
                    // An empty queue between submits is not a GPU dependency cycle.
                    // Allow external pacing fences first. Bound a circular guest CPU
                    // wait at one frame so a synchronous drain can still complete.
                    using Mode = gpu::Stage1FrontEnd::ResumeMode;
                    const uint64_t now_pk = platform::NowNs();
                    if (parked_since_ns_ == 0u) parked_since_ns_ = now_pk;
                    const uint64_t age = now_pk - parked_since_ns_;
                    const bool drain_req = gpu_drain_waiters_.load(std::memory_order_acquire) != 0u;
                    const Mode mode = (drain_req || age >= 16'666'667ull) ? Mode::Watchdog :
                                      age >= 8'000'000ull ? Mode::External : Mode::Ready;
                    pthread_mutex_unlock(&gpu_mtx_);
                    parse_timing_.forced += mode != Mode::Ready;
                    const uint64_t resume_start = platform::NowNs();
                    stage1_->ResumeParkedChannels(mode);
                    parse_timing_.ns += platform::NowNs() - resume_start;
                    pthread_mutex_lock(&gpu_mtx_);
                    if (!stage1_->HasParkedChannels()) parked_since_ns_ = 0u;
                    if (!gpu_queue_.empty()) break;
                    if (stage1_->HasParkedChannels()) {
                        const bool render_idle = (frame_phase_ == FramePhase::Idle);
                        bool p_slot_has[2]{};
                        bool p_slot_dma[2]{slot_has_dma_rb_[0], slot_has_dma_rb_[1]};
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            const bool has_sems = !slot_pending_sems_[s].empty();
                            p_slot_has[s] = p_slot_dma[s] || has_sems ||
                                            (recorder_ != nullptr &&
                                             (recorder_->HasPendingCopyReadbacks(s) ||
                                              recorder_->HasPendingOccQueries(s) ||
                                              recorder_->HasPendingSsboReadbacks(s)));
                            for (uint32_t sp = kGpuSyncptBase; !p_slot_has[s] && sp < kGpuSyncptEnd; ++sp) {
                                if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    p_slot_has[s] = true;
                                }
                            }
                        }
                        if (p_slot_has[0] || p_slot_has[1]) {
                            pthread_mutex_unlock(&gpu_mtx_);
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if (!p_slot_has[s]) continue;
                                if (recorder_ == nullptr || recorder_->PollSlotReadbacks(s)) {
                                    DrainSlotReadbacks(s, false, 0.0,
                                                       /*drain_ssbos=*/render_idle,
                                                       /*concurrent_guest=*/true,
                                                       /*priority_only=*/false,
                                                       /*allow_parallel=*/false);
                                } else if (render_idle &&
                                           !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                                           !p_slot_dma[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                                           recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                                           MidRbOccSatisfied(s, p_slot_dma[s])) {
                                    recorder_->ClearCpuRbEventArmed(s);
                                    slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                                    DrainSlotReadbacks(s, false, 0.0,
                                                       /*drain_ssbos=*/true,
                                                       /*concurrent_guest=*/true,
                                                       /*priority_only=*/true,
                                                       /*allow_parallel=*/false);
                                }
                            }
                            pthread_mutex_lock(&gpu_mtx_);
                            if (!gpu_queue_.empty()) break;
                        }
                        struct timespec ts {};
                        clock_gettime(CLOCK_REALTIME, &ts);
                        ts.tv_nsec += drain_req ? 250'000l : 1'000'000l;
                        if (ts.tv_nsec >= 1'000'000'000l) {
                            ts.tv_sec += 1;
                            ts.tv_nsec -= 1'000'000'000l;
                        }
                        pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                        continue;
                    }
                    continue; // parked work ran: its fences may be due
                }
                parked_since_ns_ = 0u;
                gpu_busy_ = false;
                pthread_cond_broadcast(&gpu_done_cv_);
                const uint64_t tgw0 = platform::NowNs();
                const bool has_slot_rb =
                    !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty() ||
                    slot_has_dma_rb_[0] || slot_has_dma_rb_[1] ||
                    (recorder_ != nullptr &&
                     (recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u) ||
                      recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u)));
                auto any_slot_sp_pending = [&]() -> bool {
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        if (recorder_ != nullptr && recorder_->HasPendingOccQueries(s)) return true;
                        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                            if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                const bool has_slot_sp = any_slot_sp_pending();
                const bool has_unsub_sem = !pending_sems_.empty();
                const bool has_unsub_sp = any_gpu_sp_pending();
                auto waiter_needs_unsub_sp_ex = [&](bool* out_explicit_rb) -> bool {
                    if (out_explicit_rb != nullptr) *out_explicit_rb = false;
                    const uint32_t sp_mem = syncpt_mem_armed_mask_.load(std::memory_order_acquire);
                    if (active_syncpt1_waiters_ == 0u && sp_mem == 0u) return false;
                    bool stage1_explicit_rb = false;
                    if (stage1_ != nullptr) {
                        if (!stage1_->OccQueries().empty()) {
                            stage1_explicit_rb = true;
                        } else {
                            for (const auto& cp : stage1_->GpuCopies()) {
                                if ((cp.kind == gpu::GpuCopyKind::DmaBufferCopy && cp.copy_bytes >= 4u &&
                                     cp.copy_bytes <= 2097152u) ||
                                    (cp.kind == gpu::GpuCopyKind::Fermi2DBlit && cp.dst_linear != 0u) ||
                                    cp.kind == gpu::GpuCopyKind::DmaImageToBuffer) {
                                    stage1_explicit_rb = true;
                                    break;
                                }
                            }
                            if (!stage1_explicit_rb) {
                                for (const auto& p : stage1_->Passes()) {
                                    if (p.rt_linear_mask != 0u ||
                                        (p.draw_count > 0u && p.HasAnyColorRt() && p.rt_depth <= 1u &&
                                         !p.rt_is_volume && p.rt_base_layer == 0u && p.width > 0u && p.height > 0u &&
                                         static_cast<uint64_t>(p.width) * static_cast<uint64_t>(p.height) <= 4096ull)) {
                                        stage1_explicit_rb = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    bool needed = false;
                    uint32_t slot_wait_cnt = 0u;
                    for (uint32_t i = 0u; i < kSyncptWaiterSlots; ++i) {
                        if (syncpt1_waiters_[i].active && IsGpuSyncpt(syncpt1_waiters_[i].sp_id)) {
                            ++slot_wait_cnt;
                            const uint32_t sp = syncpt1_waiters_[i].sp_id;
                            const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                            const uint32_t smax = std::max(cur, std::max(slot_gpu_syncpt_[0][sp], slot_gpu_syncpt_[1][sp]));
                            if (frame_max_gpu_syncpt_[sp] > smax && syncpt1_waiters_[i].target > smax) {
                                needed = true;
                                if (out_explicit_rb != nullptr &&
                                    (stage1_explicit_rb ||
                                     (frame_sp_prod_mask_[sp] & (gpu::kProdDmaReadback | gpu::kProdCpuReadSsbo)) != 0u)) {
                                    *out_explicit_rb = true;
                                }
                            }
                        }
                    }
                    const bool generic_waiter = (active_syncpt1_waiters_ > slot_wait_cnt);
                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                        if (!generic_waiter && (sp_mem & (1u << sp)) == 0u) continue;
                        const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                        const uint32_t smax = std::max(cur, std::max(slot_gpu_syncpt_[0][sp], slot_gpu_syncpt_[1][sp]));
                        if (frame_max_gpu_syncpt_[sp] > smax) {
                            needed = true;
                            if (out_explicit_rb != nullptr &&
                                (stage1_explicit_rb ||
                                 (frame_sp_prod_mask_[sp] & (gpu::kProdDmaReadback | gpu::kProdCpuReadSsbo)) != 0u)) {
                                *out_explicit_rb = true;
                            }
                        }
                    }
                    return needed;
                };
                auto waiter_needs_unsub_sp = [&]() -> bool { return waiter_needs_unsub_sp_ex(nullptr); };
                auto any_slot_inflight_now = [&]() -> bool {
                    if (recorder_ == nullptr) return false;
                    return !recorder_->PollSlotFence(0u) || !recorder_->PollSlotFence(1u);
                };
                const bool has_syncpt_rb_wait =
                    (active_syncpt1_waiters_ > 0u || syncpt_mem_armed_mask_.load(std::memory_order_acquire) != 0u) &&
                    has_unsub_sp;
                const bool has_stage1_work =
                    stage1_ != nullptr &&
                    (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                     !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
                const bool stage1_rb = (has_unsub_sem || has_syncpt_rb_wait || has_unsub_sp) && Stage1HasPendingReadback();
                const bool need_offscreen_flush = stage1_rb || (has_unsub_sem && has_stage1_work);
                const bool trapped_idle_syncpt_wait =
                    has_syncpt_rb_wait && need_offscreen_flush &&
                    frame_phase_ == FramePhase::Idle &&
                    (stage1_ == nullptr || !stage1_->HasParkedChannels()) &&
                    !any_slot_inflight_now() && waiter_needs_unsub_sp();
                if (!need_offscreen_flush) {
                    pending_rb_sem_since_ns_ = 0;
                } else if (pending_rb_sem_since_ns_ == 0) {
                    pending_rb_sem_since_ns_ = tgw0;
                }
                if (!has_unsub_sp) {
                    unsub_sp_since_ns = 0;
                } else if (unsub_sp_since_ns == 0) {
                    unsub_sp_since_ns = tgw0;
                }
                if (has_slot_rb || has_slot_sp || has_unsub_sem || has_unsub_sp || need_offscreen_flush) {
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += trapped_idle_syncpt_wait
                                      ? 300'000l
                                      : (has_slot_rb ? (fence_watch_started_ ? 1'000'000l : 500'000l)
                                                     : ((has_slot_sp && fence_watch_started_) ? 1'000'000l : 3'000'000l));
                    if (ts.tv_nsec >= 1'000'000'000l) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1'000'000'000l;
                    }
                    pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                    const uint64_t tgw1 = platform::NowNs();
                    acc_guest_wait_ms_ += static_cast<double>(tgw1 - tgw0) / 1e6;
                    if (gpu_queue_.empty()) {
                        const bool cur_slot_rb =
                            !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty() ||
                            slot_has_dma_rb_[0] || slot_has_dma_rb_[1] ||
                            (recorder_ != nullptr &&
                             (recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u) ||
                              recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u)));
                        const bool cur_slot_sp = any_slot_sp_pending();
                        const bool cur_unsub_sp = any_gpu_sp_pending();
                        bool waiter_explicit_rb = false;
                        const bool waiter_unsub = waiter_needs_unsub_sp_ex(&waiter_explicit_rb);
                        const bool cur_syncpt_rb_wait = waiter_unsub;
                        const bool cur_has_stage1_work =
                            stage1_ != nullptr &&
                            (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                             !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
                        const bool cur_stage1_rb =
                            (!pending_sems_.empty() || cur_syncpt_rb_wait || cur_unsub_sp) && Stage1HasPendingReadback();
                        const bool cur_need_flush = cur_stage1_rb || (!pending_sems_.empty() && cur_has_stage1_work);
                        const uint64_t rb_idle_ns =
                            (cur_need_flush && pending_rb_sem_since_ns_ != 0) ? (tgw1 - pending_rb_sem_since_ns_) : 0ull;
                        const bool cur_trapped_idle =
                            waiter_unsub && cur_need_flush &&
                            frame_phase_ == FramePhase::Idle &&
                            (stage1_ == nullptr || !stage1_->HasParkedChannels()) &&
                            !any_slot_inflight_now();
                        const bool capture_armed =
                            dbg_state_ != nullptr &&
                            dbg_state_->req_mframe.load(std::memory_order_acquire) != 0u;
                        const uint64_t flush_wait_ns =
                            capture_armed
                                ? (waiter_unsub ? 60'000'000ull : 250'000'000ull)
                                : (cur_trapped_idle ? (waiter_explicit_rb ? 1'500'000ull : 4'000'000ull)
                                                    : (waiter_unsub ? 8'000'000ull : 45'000'000ull));
                        const bool menu_pausing =
                            (kern_ != nullptr && kern_->Pausing()) ||
                            display_requested_.load(std::memory_order_acquire);
                        if (was_menu_pausing && !menu_pausing) {
                            // Reset idle timers on pause exit so multi-second menu pauses or
                            // 6-core wake-up jitter never fire an immediate mid-frame flush.
                            pending_rb_sem_since_ns_ = 0;
                            unsub_sp_since_ns = 0;
                            last_nonpresent_parse_ns_ = tgw1;
                        }
                        was_menu_pausing = menu_pausing;
                        const uint64_t eff_true_idle_ns =
                            (last_nonpresent_parse_ns_ != 0ull && tgw1 > last_nonpresent_parse_ns_)
                                ? (tgw1 - last_nonpresent_parse_ns_)
                                : (pending_rb_sem_since_ns_ != 0ull ? (tgw1 - pending_rb_sem_since_ns_) : 0ull);
                        // Require genuine gpu_queue idle time (eff_true_idle_ns) so active multi-kick frames
                        // never fire premature mid-frame flushes; retain 45 ms watchdog once idle >= 8 ms
                        // (deferred to flush_wait_ns during armed/active captures so Frame 0 / .mseq frames stay whole).
                        const bool idle_ready =
                            (eff_true_idle_ns >= flush_wait_ns) ||
                            (!capture_armed && rb_idle_ns >= 45'000'000ull && eff_true_idle_ns >= 8'000'000ull);
                        const bool do_offscreen_flush =
                            !menu_pausing && cur_need_flush && recorder_ != nullptr && stage1_ != nullptr &&
                            frame_phase_ == FramePhase::Idle && idle_ready;
                        if (do_offscreen_flush) {
                            uint32_t flushed_sp_mask = 0u;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                                if (frame_max_gpu_syncpt_[sp] > cur) flushed_sp_mask |= (1u << sp);
                            }
                            if (flushed_sp_mask != 0u) {
                                syncpt_mem_armed_mask_.fetch_and(~flushed_sp_mask, std::memory_order_acq_rel);
                            }
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                            pending_rb_sem_since_ns_ = 0;
                            unsub_sp_since_ns = 0;
                            gpu_busy_ = true;
                            cancel_prefix_ = true;
                            pending_prefix_ = {};
                            while (preparing_prefix_) {
                                pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                pending_prefix_ = {};
                            }
                            cancel_prefix_ = false;
                            uint32_t flush_didx = next_parse_dirty_idx_;
                            if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
                                // Do NOT rotate dirty_ring_ on offscreen flushes: rotating early shifts
                                // double-buffered Frame F-1 CPU zero-resets into dp_scrub_ before Present!
                                flush_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            GpuWorkItem flush_item{};
                            flush_item.is_present = true;
                            flush_item.is_offscreen_flush = true;
                            flush_item.dirty_table_idx = flush_didx;
                            SealFrame(std::move(flush_item));
                            pthread_mutex_lock(&gpu_mtx_);
                            if (render_started_ && !gpu_stop_) {
                                frame_phase_ = FramePhase::Sealed;
                                pthread_cond_signal(&render_cv_);
                                ServiceRenderer();
                            } else {
                                pthread_mutex_unlock(&gpu_mtx_);
                                RenderSealedFrame();
                                CompletePresent();
                                pthread_mutex_lock(&gpu_mtx_);
                            }
                            continue;
                        }
                        if (cur_slot_rb || cur_slot_sp || (!pending_sems_.empty() && !cur_need_flush)) {
                            const bool render_idle = (frame_phase_ == FramePhase::Idle);
                            bool slot_has[2]{};
                            bool slot_dma[2]{slot_has_dma_rb_[0], slot_has_dma_rb_[1]};
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                const bool has_sems = !slot_pending_sems_[s].empty();
                                slot_has[s] = slot_dma[s] || has_sems ||
                                              (recorder_ != nullptr &&
                                               (recorder_->HasPendingCopyReadbacks(s) ||
                                                recorder_->HasPendingOccQueries(s) ||
                                                recorder_->HasPendingSsboReadbacks(s)));
                                for (uint32_t sp = kGpuSyncptBase; !slot_has[s] && sp < kGpuSyncptEnd; ++sp) {
                                    if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                        slot_has[s] = true;
                                    }
                                }
                            }
                            const bool parallel = render_idle && HOT_PARAM(readback_parallel);
                            pthread_mutex_unlock(&gpu_mtx_);
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if (slot_has[s]) {
                                    // Never block gpu_thread on vkWaitForFences during idle timeout:
                                    // polling lets incoming FirstGpfifo submissions start parsing immediately
                                    // instead of stalling 6-10 ms waiting on the prior frame's GPU fence!
                                    if (recorder_ == nullptr || recorder_->PollSlotReadbacks(s)) {
                                        if (render_idle && recorder_ != nullptr && ActiveSyncMode() >= 1u &&
                                            recorder_->HasPendingSsboReadbacks(s)) {
                                            DrainSlotReadbacks(s, false, 0.0,
                                                               /*drain_ssbos=*/true,
                                                               /*concurrent_guest=*/true,
                                                               /*priority_only=*/true,
                                                               /*allow_parallel=*/parallel);
                                        }
                                        if (recorder_ == nullptr || !render_idle ||
                                            recorder_->HasPendingSsboReadbacks(s) ||
                                            recorder_->HasPendingOccQueries(s) ||
                                            recorder_->HasPendingCopyReadbacks(s) ||
                                            HasSlotPendingSems(s) || HasSlotPendingSyncpt(s) ||
                                            slot_has_dma_rb_[s]) {
                                            DrainSlotReadbacks(s, false, 0.0,
                                                               /*drain_ssbos=*/render_idle,
                                                               /*concurrent_guest=*/true,
                                                               /*priority_only=*/false,
                                                               /*allow_parallel=*/parallel);
                                        }
                                    } else if (render_idle &&
                                               !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                                               !slot_dma[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                                               recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                                               MidRbOccSatisfied(s, slot_dma[s])) {
                                        recorder_->ClearCpuRbEventArmed(s);
                                        slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                                        DrainSlotReadbacks(s, false, 0.0,
                                                           /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true,
                                                           /*priority_only=*/true,
                                                           /*allow_parallel=*/false);
                                    }
                                }
                            }
                            if (render_idle && !cur_need_flush && !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                !HasSlotPendingSems(0u) && !HasSlotPendingSems(1u)) {
                                FlushPendingSemaphores();
                            }
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        // If the guest stopped presenting (e.g., scene transition nvnSyncWait polling
                        // the RO syncpt counter) and both Vulkan slots are already idle/drained for >= 45 ms,
                        // advance any safe unsubmitted CPU-only GPU syncpoints so nvnSyncWait never deadlocks.
                        if (gpu_queue_.empty() && !cur_stage1_rb && frame_phase_ == FramePhase::Idle &&
                            any_gpu_sp_pending() &&
                            unsub_sp_since_ns != 0 && (tgw1 - unsub_sp_since_ns) >= 45'000'000ull &&
                            !any_slot_sp_pending() &&
                            !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                            slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty()) {
                            bool any_slot_inflight = false;
                            if (recorder_ != nullptr) {
                                for (uint32_t s = 0u; s < 2u; ++s) {
                                    if (!recorder_->PollSlotFence(s)) any_slot_inflight = true;
                                }
                            }
                            if (!any_slot_inflight) {
                                const bool has_parked = (stage1_ != nullptr && stage1_->HasParkedChannels());
                                uint32_t safe_targets[kGpuSyncptEnd]{};
                                bool any_unsub = false;
                                for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                    uint32_t target_sp = frame_max_gpu_syncpt_[sp];
                                    if (has_parked && parked_min_gpu_syncpt_[sp] != 0u &&
                                        target_sp >= parked_min_gpu_syncpt_[sp]) {
                                        target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                                    }
                                    if (target_sp > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                        safe_targets[sp] = target_sp;
                                        any_unsub = true;
                                    }
                                }
                                unsub_sp_since_ns = 0;
                                if (any_unsub) {
                                    pthread_mutex_unlock(&gpu_mtx_);
                                    if (stage1_ != nullptr) {
                                        stage1_->FlushDeferredCbufsNow();
                                        stage1_->SnapshotUnsnapshottedVbRanges();
                                    }
                                    FlushPendingSemaphores();
                                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                        if (safe_targets[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                    }
                                    pthread_mutex_lock(&gpu_mtx_);
                                }
                            }
                        }
                    }
                } else {
                    if (gpu_stop_ || !gpu_queue_.empty()) break;
                    pthread_cond_wait(&gpu_cv_, &gpu_mtx_);
                    acc_guest_wait_ms_ += static_cast<double>(platform::NowNs() - tgw0) / 1e6;
                }
            }
            if (gpu_stop_) {
                gpu_busy_ = false;
                pthread_cond_broadcast(&gpu_done_cv_);
                pthread_mutex_unlock(&gpu_mtx_);
                break;
            }
        }
        // Preserve mid-load offscreen-flush and unsubmitted-syncpoint timers across non-present
        // queue items while pending semaphores/readbacks or unsubmitted syncpoints are still waiting.
        const bool next_is_present = gpu_queue_.front().is_present;
        if (next_is_present) {
            pending_rb_sem_since_ns_ = 0;
            last_nonpresent_parse_ns_ = 0;
            unsub_sp_since_ns = 0;
        } else {
            const bool still_has_stage1_work =
                stage1_ != nullptr &&
                (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                 !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
            const bool still_need_flush =
                (!pending_sems_.empty() && still_has_stage1_work) ||
                ((!pending_sems_.empty() ||
                  active_syncpt1_waiters_ > 0u ||
                  syncpt_mem_armed_mask_.load(std::memory_order_acquire) != 0u) &&
                 Stage1HasPendingReadback());
            if (!still_need_flush) {
                pending_rb_sem_since_ns_ = 0;
            } else if (pending_rb_sem_since_ns_ == 0) {
                pending_rb_sem_since_ns_ = platform::NowNs();
            }
            bool still_unsub_sp = false;
            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                if (frame_max_gpu_syncpt_[sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                    still_unsub_sp = true;
                    break;
                }
            }
            if (!still_unsub_sp) {
                unsub_sp_since_ns = 0;
            } else if (unsub_sp_since_ns == 0) {
                unsub_sp_since_ns = platform::NowNs();
            }
        }
        gpu_busy_ = true;
        item = std::move(gpu_queue_.front());
        gpu_queue_.pop_front();
        if (item.is_present) {
            cancel_prefix_ = true;
            pending_prefix_ = {};
            while (preparing_prefix_) {
                pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                pending_prefix_ = {};
            }
            cancel_prefix_ = false;
        }
        pthread_mutex_unlock(&gpu_mtx_);

        if (!item.is_present) {
            ParseSubmission(item, /*can_retire=*/true);
            pthread_mutex_lock(&gpu_mtx_);
            last_nonpresent_parse_ns_ = platform::NowNs();
            if (gpu_free_pool_.size() < 24u) {
                gpu_free_pool_.push_back(std::move(item));
            }
            pthread_mutex_unlock(&gpu_mtx_);
            PollCompletedSlotSyncpt();
        } else {
            SealFrame(std::move(item));
            pthread_mutex_lock(&gpu_mtx_);
            if (render_started_ && !gpu_stop_) {
                frame_phase_ = FramePhase::Sealed;
                pthread_cond_signal(&render_cv_);
                pthread_mutex_unlock(&gpu_mtx_);
            } else {
                cancel_prefix_ = true;
                pending_prefix_ = {};
                while (preparing_prefix_) {
                    pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                    pending_prefix_ = {};
                }
                cancel_prefix_ = false;
                pthread_mutex_unlock(&gpu_mtx_);
                RenderSealedFrame();
                CompletePresent();
            }
        }
    }
}

void IpcHle::SealFrame(GpuWorkItem&& request) {
    auto& frame = recording_frame_;
    frame.request = std::move(request);
    const bool is_flush = frame.request.is_offscreen_flush;
    const auto pres_num = frame.request.present_seq;
    if (!is_flush) {
        const uint64_t seal_ns = platform::NowNs();
        const uint64_t queued_ns = frame.request.queued_ns;
        timeline::Set(pres_num, timeline::PresentStart, seal_ns);
        last_pres_tail_ns_.store(queued_ns != 0u && seal_ns > queued_ns ? seal_ns - queued_ns : 0ull,
                                 std::memory_order_relaxed);
        next_parse_dirty_idx_ = (frame.request.dirty_table_idx + 1u) & 3u;
    }
    parked_since_ns_ = 0;
    if (stage1_ == nullptr || recorder_ == nullptr) return;
    recorder_->TrimIdleUboChunks();
    if (!is_flush) {
        const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
        stage1_->SignalExternalSemaphore(shim_base + static_cast<uint64_t>(kVi2ReleaseSyncpt) * 0x1000ull,
                                         static_cast<uint32_t>(pres_num));
        stage1_->SignalExternalSemaphore(shim_base + static_cast<uint64_t>(kOunceVi2ReleaseSyncpt) * 0x1000ull,
                                         static_cast<uint32_t>(pres_num));
    }
    PollCompletedSlotSyncpt();
    if (!is_flush) timeline::Set(pres_num, timeline::SealBegin, platform::NowNs());
    parse_timing_.forced += stage1_->HasParkedChannels();
    stage1_->EndFrame();
    frame.stats = stage1_->Stats();
    if (!is_flush) {
        timeline::Set(pres_num, timeline::ExternalResumes, frame.stats.external_resumes);
        timeline::Set(pres_num, timeline::WatchdogResumes, frame.stats.watchdog_resumes);
        timeline::Set(pres_num, timeline::SealResumes, frame.stats.seal_resumes);
    }
    frame.shader_count = stage1_->DiscoveredShaders().size();
    std::memcpy(frame.gpu_syncpts, frame_max_gpu_syncpt_, sizeof(frame.gpu_syncpts));
    static_assert(kGpuSyncptEnd <= gpu::Stage1FrontEnd::kTrackedSyncpoints);
    for (uint32_t sp = 0; sp < kGpuSyncptEnd; ++sp)
        frame.sp_prod_mask[sp] = frame_sp_prod_mask_[sp] | stage1_->ResumedProducerMask(sp);
    std::memset(frame_sp_prod_mask_, 0, sizeof(frame_sp_prod_mask_));
    frame.sems.clear();
    frame.sems.swap(pending_sems_);
    stage1_->ExchangeFrame(frame);
    if (dirty_ring_[0]) {
        stage1_->SetDirtyPageTable(dirty_ring_[next_parse_dirty_idx_], fastmem_base_,
                                   dirty_ring_[(next_parse_dirty_idx_ + 1u) & 3u],
                                   dirty_ring_[(next_parse_dirty_idx_ + 3u) & 3u]);
    }
    if (!is_flush) {
        timeline::Set(pres_num, timeline::SealEnd, platform::NowNs());
        PublishParseTiming(pres_num);
    }
}


void IpcHle::DetectSealedSceneResolution(uint64_t pres_num, uint64_t present_rt_va,
                                         uint32_t shown_w, uint32_t shown_h,
                                         uint32_t& scene_res_w, uint32_t& scene_res_h) const {
    const auto& frame = recording_frame_;

        auto pass_eff_res = [&](const gpu::PassBatch& pass, uint32_t& out_w, uint32_t& out_h) {
            out_w = pass.width;
            out_h = pass.height;
            if (pass.draw_count == 0u || frame.resources.empty()) return;
            const size_t d0 = pass.first_draw;
            const size_t d1 = std::min<size_t>(frame.resources.size(),
                                               std::min<size_t>(d0 + pass.draw_count, d0 + 16u));
            uint32_t max_vw = 0u, max_vh = 0u;
            for (size_t di = d0; di < d1; ++di) {
                const auto* st = frame.resources[di].state;
                if (!st || !st->has_viewport) continue;
                const uint32_t vw = static_cast<uint32_t>(std::lround(std::fabs(st->vp_w)));
                const uint32_t vh = static_cast<uint32_t>(std::lround(std::fabs(st->vp_h)));
                if (vw > max_vw) max_vw = vw;
                if (vh > max_vh) max_vh = vh;
            }
            if (max_vw >= 240u && max_vh >= 135u) {
                out_w = std::min(pass.width, max_vw);
                out_h = std::min(pass.height, max_vh);
            }
        };
        uint32_t ext_w = 0, ext_h = 0, ext_draws = 0;
        uint32_t any_ws_w = 0, any_ws_h = 0, any_ws_draws = 0;
        uint32_t all_w = 0, all_h = 0, all_draws = 0;
        for (const auto& pass : frame.passes) {
            if (!pass.rt_va || pass.draw_count == 0u) continue;
            uint32_t pw = pass.width, ph = pass.height;
            pass_eff_res(pass, pw, ph);
            if (pass.draw_count > all_draws) {
                all_w = pw;
                all_h = ph;
                all_draws = pass.draw_count;
            }
            const bool is_scene_candidate = (pass.rt_depth < 6u && pw != ph && ph >= 240u);
            if (is_scene_candidate) {
                if (pass.draw_count > any_ws_draws) {
                    any_ws_w = pw;
                    any_ws_h = ph;
                    any_ws_draws = pass.draw_count;
                }
                if (pass.rt_va != present_rt_va && pass.draw_count > ext_draws) {
                    ext_w = pw;
                    ext_h = ph;
                    ext_draws = pass.draw_count;
                }
            }
        }
        if (ext_draws >= 8u &&
            (ext_draws >= any_ws_draws ||
             static_cast<uint64_t>(ext_w) * ext_h >= static_cast<uint64_t>(any_ws_w) * any_ws_h)) {
            scene_res_w = ext_w;
            scene_res_h = ext_h;
        } else if (any_ws_draws > 0u) {
            scene_res_w = any_ws_w;
            scene_res_h = any_ws_h;
        } else if (all_draws > 0u) {
            scene_res_w = all_w;
            scene_res_h = all_h;
        } else {
            scene_res_w = shown_w;
            scene_res_h = shown_h;
        }
#ifdef MARIACHII_HOST_BUILD
        (void)scene_res_w;
        (void)scene_res_h;
#endif
#if !defined(MARIACHII_PUBLIC_BUILD)
        timeline::Set(pres_num, timeline::BusiestColorWidth, all_w);
        timeline::Set(pres_num, timeline::BusiestColorHeight, all_h);
        timeline::Set(pres_num, timeline::BusiestColorDraws, all_draws);
        timeline::Set(pres_num, timeline::PresentWidth, shown_w);
        timeline::Set(pres_num, timeline::PresentHeight, shown_h);
#endif

}

void IpcHle::FinalizeSealedFrameMetrics(const SealedFrameMetricsCtx& ctx,
                                        const SealedFrameMetricsExtra& extra) {
    const auto& frame = recording_frame_;
    const auto& item = frame.request;
    const auto& st = frame.stats;
    const uint64_t pres_num = ctx.pres_num;
    const size_t shader_count = ctx.shader_count;
    [[maybe_unused]] const uint32_t scene_res_w = ctx.scene_res_w;
    [[maybe_unused]] const uint32_t scene_res_h = ctx.scene_res_h;
    const double cur_gw_ms = ctx.cur_gw_ms;
    const double cur_spw_ms = ctx.cur_spw_ms;
    const bool new_pres_session = ctx.new_pres_session;

        static double s_win_gpu_cpu_sum = 0.0;
        static uint32_t s_win_cnt = 0;
        static double s_win_gap[5]{};
        static double s_win_gprof[6]{};
        static uint64_t s_prev_faults = 0;
        static uint64_t s_prev_fault_ns = 0;
        static uint64_t s_prev_swap_reads = 0;
        static uint64_t s_prev_swap_ns = 0;
        static uint64_t s_prev_jit_compiles = 0;
        static uint32_t s_prev_jit_reclaims = 0;
        static bool s_prev_init = false;
        if (new_pres_session) {
            s_win_gpu_cpu_sum = 0.0;
            s_win_cnt = 0;
            std::memset(s_win_gap, 0, sizeof(s_win_gap));
            std::memset(s_win_gprof, 0, sizeof(s_win_gprof));
            s_prev_faults = s_prev_fault_ns = s_prev_swap_reads = s_prev_swap_ns = s_prev_jit_compiles = 0;
            s_prev_jit_reclaims = 0;
            s_prev_init = false;
        }
        const bool is_log_boundary = (pres_num <= 10 || (pres_num % 30) == 0);
        double cur_fdt_ms = 16.67;
        double cur_p99_ms = 16.67;
        double win_max_dt = 0.0;
        uint32_t win_drops = 0;
        double avg_dt_ms = 0.0;
        double cur_qp_ms = last_pres_ms_;
        pthread_mutex_lock(&pres_stat_mtx_);
        if (new_pres_session) {
            pres_done_dt_head_ = 0u;
            pres_done_dt_tail_ = 0u;
            if (dbg_state_) dbg_state_->ResetCompileFails();
        }
        cur_fdt_ms = pres_last_dt_ms_;
        cur_p99_ms = pres_cur_p99_ms_;
        cur_qp_ms = pres_last_qp_ms_;
        float completed_dts[16]{};
        uint32_t n_completed_dts = 0u;
        while (pres_done_dt_head_ != pres_done_dt_tail_ && n_completed_dts < 16u) {
            completed_dts[n_completed_dts++] = pres_done_dt_ring_[pres_done_dt_head_ & 15u];
            ++pres_done_dt_head_;
        }
        if (is_log_boundary) {
            win_max_dt = pres_win_max_dt_;
            win_drops = pres_win_drops_;
            if (pres_win_cnt_ > 0u && pres_prev_done_ns_ > pres_win_start_ns_ && pres_num > 10) {
                avg_dt_ms = static_cast<double>(pres_prev_done_ns_ - pres_win_start_ns_) /
                            (static_cast<double>(pres_win_cnt_) * 1e6);
            }
            pres_win_max_dt_ = 0.0;
            pres_win_drops_ = 0;
            pres_win_cnt_ = 0;
            pres_win_start_ns_ = pres_prev_done_ns_;
        }
        pthread_mutex_unlock(&pres_stat_mtx_);
        const double cur_gcpu_ms = (st.parse_ms + last_vb_ms_ + last_tex_ms_ + last_gpu_rec_ms_ + last_gpu_wait_ms_);
        s_win_gpu_cpu_sum += cur_gcpu_ms;
        ++s_win_cnt;
        s_win_gap[0] += cur_gw_ms;
        s_win_gap[1] += cur_spw_ms;
        s_win_gap[2] += last_acq_ms_;
        s_win_gap[3] += cur_qp_ms;
        s_win_gap[4] += last_slot_ms_;
        const double cur_gc_ms = static_cast<double>(
            item.guest_cpu_ns ? item.guest_cpu_ns : last_guest_cpu_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_pw_ms = static_cast<double>(last_pres_wait_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_ps_ms = static_cast<double>(last_pres_snap_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_pc_ms = static_cast<double>(last_pres_pace_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_spg_ms = static_cast<double>(acc_guest_sp_wait_ns_.exchange(0, std::memory_order_relaxed)) / 1e6;
        s_win_gprof[0] += cur_gc_ms;
        s_win_gprof[1] += cur_pw_ms;
        s_win_gprof[2] += cur_ps_ms;
        s_win_gprof[3] += cur_pc_ms;
        s_win_gprof[4] += cur_spg_ms;
        s_win_gprof[5] += static_cast<double>(last_pres_tail_ns_.load(std::memory_order_relaxed)) / 1e6;
#ifndef MARIACHII_HOST_BUILD
        if ((pres_num % 15u) == 0u || cached_dm_free_mib_ == 0u) {
            uint64_t dm_free_b = 0;
            if (platform::MemoryAccount::QueryImageHeadroom(dm_free_b) ||
                platform::GetCachedDmStats(&dm_free_b)) {
                cached_dm_free_mib_ = static_cast<uint32_t>(dm_free_b / (1024ull * 1024ull));
            }
        }
        if (perf_overlay_ != nullptr) {
            ui::PerfFrameSample ps{};
            ps.frame_dt_ms = static_cast<float>(cur_fdt_ms);
            ps.cpu_total_ms = static_cast<float>(cur_gcpu_ms);
            ps.parse_ms = static_cast<float>(st.parse_ms);
            ps.vb_ms = static_cast<float>(last_vb_ms_);
            ps.tex_ms = static_cast<float>(last_tex_ms_);
            ps.rec_ms = static_cast<float>(last_gpu_rec_ms_);
            ps.gpu_busy_ms = static_cast<float>(last_gpu_busy_ms_);
            ps.draws = st.draws_built;
            ps.passes = st.passes_built;
            ps.tex_vram_mib = recorder_->TextureVramMiB();
            ps.dm_free_mib = cached_dm_free_mib_;
            ps.dm_packed_mib = (guest_mem_ != nullptr) ? guest_mem_->PackedMiB() : 0u;
            ps.shaders_compiling = recorder_->PendingShaderCompileCount();
            ps.shaders_compiled_frame = extra.pso_compiles;
            ps.shaders_cached = recorder_->CachedPipelineCount();
            ps.shader_compile_ms = static_cast<float>(extra.pso_compile_ms);
            ps.render_width = scene_res_w;
            ps.render_height = scene_res_h;
            perf_overlay_->PushFrameSample(ps);
        }
#endif
        if (dbg_state_) {
            gpu::DebugStatusSnapshot ds{};
            ds.present_num = pres_num;
            ds.passes = st.passes_built;
            ds.draws = st.draws_built;
            ds.macros = st.macro_calls;
            ds.clears = st.clears;
            ds.shaders = static_cast<uint32_t>(shader_count);
            ds.parse_ms = st.parse_ms;
            ds.vb_ms = last_vb_ms_;
            ds.tex_ms = last_tex_ms_;
            ds.rec_ms = last_gpu_rec_ms_;
            ds.wait_ms = last_gpu_wait_ms_;
            ds.gpu_ms = last_gpu_busy_ms_;
            ds.dt_ms = cur_fdt_ms;
            ds.p99_ms = cur_p99_ms;
            ds.vram_mib = recorder_->TextureVramMiB();
#ifdef MARIACHII_HOST_BUILD
            // Headless runs have no performance overlay updating this cache.
            uint64_t cached_bytes = 0;
            if (platform::GetCachedDmStats(&cached_bytes))
                ds.dm_free_mib = static_cast<uint32_t>(cached_bytes >> 20);
#else
            ds.dm_free_mib = cached_dm_free_mib_;
#endif

            uint32_t d_faults = 0, d_swaps = 0, d_jit_comp = 0, d_jit_recl = 0;
            float d_fault_ms = 0.0f, d_swap_ms = 0.0f;
            if (guest_mem_ != nullptr) {
                const auto fstat = guest_mem_->GetFaultStats();
                const uint64_t cur_faults = fstat.backing_faults + fstat.rewarm_faults + fstat.unpack_faults;
                if (s_prev_init) {
                    if (cur_faults >= s_prev_faults) d_faults = static_cast<uint32_t>(cur_faults - s_prev_faults);
                    if (fstat.signal_ns >= s_prev_fault_ns) d_fault_ms = static_cast<float>(fstat.signal_ns - s_prev_fault_ns) / 1e6f;
                    if (fstat.swap_reads >= s_prev_swap_reads) d_swaps = static_cast<uint32_t>(fstat.swap_reads - s_prev_swap_reads);
                    if (fstat.swap_ns >= s_prev_swap_ns) d_swap_ms = static_cast<float>(fstat.swap_ns - s_prev_swap_ns) / 1e6f;
                }
                s_prev_faults = cur_faults;
                s_prev_fault_ns = fstat.signal_ns;
                s_prev_swap_reads = fstat.swap_reads;
                s_prev_swap_ns = fstat.swap_ns;
            }
            if (jit_stats_fn_ != nullptr) {
                uint64_t cur_jc = 0;
                uint32_t cur_jr = 0;
                jit_stats_fn_(jit_stats_ctx_, &cur_jc, &cur_jr);
                if (s_prev_init) {
                    if (cur_jc >= s_prev_jit_compiles) d_jit_comp = static_cast<uint32_t>(cur_jc - s_prev_jit_compiles);
                    if (cur_jr >= s_prev_jit_reclaims) d_jit_recl = cur_jr - s_prev_jit_reclaims;
                }
                s_prev_jit_compiles = cur_jc;
                s_prev_jit_reclaims = cur_jr;
            }
            s_prev_init = true;

            gpu::FrameStatsSample fs{};
            fs.present_num = pres_num;
            fs.dt_ms = static_cast<float>(cur_fdt_ms);
            fs.gc_ms = static_cast<float>(cur_gc_ms);
            fs.ps_ms = static_cast<float>(cur_ps_ms);
            fs.pw_ms = static_cast<float>(cur_pw_ms);
            fs.pc_ms = static_cast<float>(cur_pc_ms);
            fs.parse_ms = static_cast<float>(st.parse_ms);
            fs.vb_ms = static_cast<float>(last_vb_ms_);
            fs.tex_ms = static_cast<float>(last_tex_ms_);
            fs.rec_ms = static_cast<float>(last_gpu_rec_ms_);
            fs.wait_ms = static_cast<float>(last_gpu_wait_ms_);
            fs.gpu_ms = static_cast<float>(last_gpu_busy_ms_);
            fs.gw_ms = static_cast<float>(cur_gw_ms);
            fs.spw_ms = static_cast<float>(cur_spw_ms);
            fs.spg_ms = static_cast<float>(cur_spg_ms);
            fs.overlap_ms = static_cast<float>(extra.overlap_ms);
            fs.draws = st.draws_built;
            fs.passes = st.passes_built;
            fs.macros = st.macro_calls;
            fs.faults = d_faults;
            fs.fault_ms = d_fault_ms;
            fs.swap_reads = d_swaps;
            fs.swap_read_ms = d_swap_ms;
            fs.tex_uploads = extra.tex_uploads;
            fs.tex_reuploads = extra.tex_reuploads;
            fs.pso_compiles = extra.pso_compiles;
            fs.pso_compile_ms = static_cast<float>(extra.pso_compile_ms);
            fs.jit_compiles = d_jit_comp;
            fs.jit_reclaims = d_jit_recl;
            const uint32_t cur_sw = last_swap_interval_.load(std::memory_order_relaxed);
            const uint32_t cur_hz = last_req_hz_.load(std::memory_order_relaxed);
            const uint32_t eff_sw = (cur_sw >= 1u && cur_sw <= 4u) ? cur_sw : 1u;
            fs.swap_interval = (cur_hz >= 30u && cur_hz <= 35u && eff_sw == 1u) ? 2u : eff_sw;
            fs.overlap_eligible = extra.overlap_eligible;
            fs.overlap_active = extra.overlap_active;
            if (n_completed_dts == 0u) {
                dbg_state_->PublishStatus(ds);
            } else {
                fs.dt_ms = completed_dts[0];
                dbg_state_->PublishStatusAndFrameStats(ds, fs);
                for (uint32_t ci = 1u; ci < n_completed_dts; ++ci) {
                    gpu::FrameStatsSample fs_extra = fs;
                    fs_extra.dt_ms = completed_dts[ci];
                    fs_extra.faults = 0u;
                    fs_extra.swap_reads = 0u;
                    fs_extra.tex_uploads = 0u;
                    fs_extra.tex_reuploads = 0u;
                    fs_extra.pso_compiles = 0u;
                    fs_extra.pso_compile_ms = 0.0f;
                    fs_extra.jit_compiles = 0u;
                    fs_extra.jit_reclaims = 0u;
                    dbg_state_->PublishStatusAndFrameStats(ds, fs_extra);
                }
            }
        }
        if (is_log_boundary) {
            const double avg_gcpu = (s_win_cnt > 0) ? (s_win_gpu_cpu_sum / s_win_cnt) : 0.0;
            platform::Log(
                "nx2:vi2: Present #%llu | passes=%u draws=%u macros=%u clears=%u shaders=%zu (parse=%.2f vb=%.2f tex=%.2f rec=%.2f wait=%.2f gpu=%.2f dt=%.2f ms p99=%.1f max=%.1f drop=%u/30 sw=%u | avg30=%.2f | gw=%.2f spw=%.2f acq=%.2f pres=%.2f slot=%.2f | gc=%.2f pw=%.2f ps=%.2f pc=%.2f spg=%.2f pt=%.2f)",
                static_cast<unsigned long long>(pres_num), st.passes_built, st.draws_built,
                st.macro_calls, st.clears, shader_count,
                st.parse_ms, last_vb_ms_, last_tex_ms_, last_gpu_rec_ms_, last_gpu_wait_ms_,
                last_gpu_busy_ms_, avg_dt_ms, cur_p99_ms, win_max_dt, win_drops,
                last_swap_interval_.load(std::memory_order_relaxed), avg_gcpu,
                s_win_cnt > 0 ? s_win_gap[0] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gap[1] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gap[2] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gap[3] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gap[4] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[0] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gprof[1] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[2] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gprof[3] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[4] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[5] / s_win_cnt : 0.0);
            for (double& g : s_win_gap) g = 0.0;
            for (double& g : s_win_gprof) g = 0.0;
            s_win_gpu_cpu_sum = 0.0;
            s_win_cnt = 0;
        }

}

    // Loading-screen / map-change memory reclaim detector:
    // - Arms once >= 45 frames of active 3D gameplay (passes >= 8 && draws >= 256) have rendered.
    // - Preserves that armed state across intermediate pause/save menus (passes > 8 || draws > 48).
    // - Triggers when a low-draw non-video loading screen (passes <= 8 && draws <= 48 && computes <= 16)
    //   persists for 12 consecutive frames (~0.2 s), purging old-map host GPU caches/pools once and
    //   running GuestMemory's unthrottled in-RAM compression sweep until the new scene renders.
void IpcHle::UpdateSealedFrameTransition(uint32_t cur_pres_gen, uint64_t pres_num,
                                         size_t n_passes, size_t n_draws, size_t n_computes,
                                         bool& reset_static_vb_on_next_draw) {

        static uint32_t s_trans_session_gen = 0;
        static uint32_t s_scene_3d_frames = 0;
        static uint32_t s_steady_3d_streak = 0;
        static uint32_t s_steady_2d_streak = 0;
        static uint32_t s_loading_streak = 0;
        static uint32_t s_ui_load_streak = 0;
        static uint32_t s_non_loading_streak = 0;
        static uint32_t s_last_vdec_sp = 0;
        static uint32_t s_vdec_cooldown = 0;
        static bool s_transition_active = false;
        static bool s_initial_reserve_active = false;
        static uint32_t s_initial_reserve_frames = 0;
        static memory::InitialLoadReserve s_initial_reserve{};
        static uint32_t s_light_streak = 0;
        if (s_trans_session_gen != cur_pres_gen) {
            s_trans_session_gen = cur_pres_gen;
            s_initial_reserve = {};
            s_initial_reserve_active = false;
            s_initial_reserve_frames = 0;
            s_light_streak = 0;
            s_scene_3d_frames = 0;
            s_steady_3d_streak = 0;
            s_steady_2d_streak = 0;
            s_loading_streak = 0;
            s_ui_load_streak = 0;
            s_non_loading_streak = 0;
            unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
            uint32_t vdec_sp_init = static_cast<uint32_t>(host1x_video_->VicFramesWritten());
            for (const auto& kv : vdec_sessions_) { if (kv.second) vdec_sp_init += kv.second->engine.CompletedSyncpt(); }
            s_last_vdec_sp = vdec_sp_init;
            s_vdec_cooldown = 0;
            reset_static_vb_on_next_draw = false;
            if (s_transition_active) {
                s_transition_active = false;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
            }
        }
        uint32_t cur_vdec_sp = static_cast<uint32_t>(host1x_video_->VicFramesWritten());
        for (const auto& kv : vdec_sessions_) { if (kv.second) cur_vdec_sp += kv.second->engine.CompletedSyncpt(); }
        if (cur_vdec_sp != s_last_vdec_sp) {
            s_last_vdec_sp = cur_vdec_sp;
            s_vdec_cooldown = 45u;
        } else if (s_vdec_cooldown > 0u) {
            --s_vdec_cooldown;
        }
        const uint64_t unmapped_b = unmapped_gpu_bytes_since_3d_.load(std::memory_order_relaxed);
        const bool min_load_frame =
            ((n_passes <= 8u && n_draws <= 48u) || (n_passes <= 4u && n_draws <= 160u)) &&
            n_computes <= 16u && s_vdec_cooldown == 0u;
        const bool ui_unmap_load_frame =
            (n_passes <= 10u && n_draws <= 256u && n_computes <= 24u && s_vdec_cooldown == 0u);
        const bool boot_light = !s_scene_3d_frames && memory::InitialLoadReserve::LightFrame(
            s_vdec_cooldown, n_passes, n_draws, n_computes);
        s_light_streak = boot_light ? std::min(120u, s_light_streak + 1u) : 0u;
        if (n_passes >= 8u && n_draws >= 256u) {
            (void)s_initial_reserve.Observe(true, 0u, UINT64_MAX);
            if (s_scene_3d_frames < 60u) ++s_scene_3d_frames;
            if (++s_steady_3d_streak >= 20u && unmapped_b != 0ull) {
                unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
            }
            s_loading_streak = 0u;
            s_ui_load_streak = 0u;
            s_non_loading_streak = 0u;
            if (s_transition_active) {
                s_transition_active = false;
                s_initial_reserve_active = false;
                s_initial_reserve_frames = 0;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
                platform::Log("nx2:vi2: scene-transition reclaim complete at Present #%llu (passes=%zu draws=%zu)",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws);
            }
        } else if (min_load_frame || ui_unmap_load_frame || boot_light) {
            s_steady_3d_streak = 0u;
            if (min_load_frame) ++s_loading_streak;
            else s_loading_streak = 0u;
            ++s_ui_load_streak;
            s_non_loading_streak = 0u;
            const bool fire_min = (s_loading_streak >= 12u);
            const bool fire_ui_unmap = (s_ui_load_streak >= 8u && unmapped_b >= 32ull * 1024 * 1024);
            // Arm the existing memory worker on the first pressured loading
            // screen. Keep video, render targets and all pipeline state intact.
            uint64_t free_bytes = UINT64_MAX;
            if (!s_transition_active && guest_mem_ && (fire_min || s_light_streak >= 120u) &&
                !s_initial_reserve.finished &&
                platform::GetCachedDmStats(&free_bytes) &&
                s_initial_reserve.Observe(false, s_loading_streak, free_bytes, s_light_streak)) {
                s_transition_active = true;
                s_initial_reserve_active = true;
                s_initial_reserve_frames = 0u;
                platform::Log("nx2:vi2: first scene reserve at Present #%llu (free=%llu MiB)",
                              static_cast<unsigned long long>(pres_num),
                              static_cast<unsigned long long>(free_bytes >> 20));
                guest_mem_->BeginSceneTransitionReclaim();
            } else if (s_transition_active && s_initial_reserve_active) {
                ++s_initial_reserve_frames;
                uint64_t cur_free = 0ull;
                const bool have_free = platform::GetCachedDmStats(&cur_free);
                // Bound initial reserve packing so low-draw / 2D titles that never exceed 256 draws
                // exit transition burst mode cleanly instead of keeping PackWorker permanently at prio 600.
                if (s_initial_reserve_frames >= 120u || (have_free && cur_free >= (4352ull << 20))) {
                    s_transition_active = false;
                    s_initial_reserve_active = false;
                    s_initial_reserve_frames = 0u;
                    if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
                    platform::Log("nx2:vi2: initial scene reserve complete at Present #%llu (free=%llu MiB)",
                                  static_cast<unsigned long long>(pres_num),
                                  static_cast<unsigned long long>(cur_free >> 20));
                }
            }
            if (!s_transition_active && s_scene_3d_frames >= 45u && (fire_min || fire_ui_unmap)) {
                s_transition_active = true;
                scene_transitions_detected_.fetch_add(1u, std::memory_order_acq_rel);
                s_scene_3d_frames = 0u;
                unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
                reset_static_vb_on_next_draw = true;
                platform::Log("nx2:vi2: scene-transition detected at Present #%llu (passes=%zu draws=%zu computes=%zu unmapped=%llu MiB); purging old-map memory",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws, n_computes,
                              static_cast<unsigned long long>(unmapped_b >> 20));
                recorder_->SetStaticVtxBankUsage(0, 0, 0);
                // Sync the latest GPU TLB epoch before PurgeForSceneTransition drains deferred SSBO
                // readbacks so entries invalidated by recent CPU/GPU unmaps never touch PROT_NONE fastmem.
                recorder_->SetGpuTlbEpoch(gpu_tlb_epoch_.load(std::memory_order_acquire));
                recorder_->PurgeForSceneTransition(
                    fastmem_base_,
                    [](uint64_t gva, void* u) -> uint64_t {
                        return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
                    },
                    this);
                if (guest_mem_ != nullptr) {
                    guest_mem_->BeginSceneTransitionReclaim();
                }
                // Crash-safe append-only flush of newly compiled SPIR-V during loading screens (zero rename()).
                (void)shader::FlushSpirvDiskCacheIfPending(32u);
            }
        } else {
            s_steady_3d_streak = 0u;
            s_loading_streak = 0u;
            s_ui_load_streak = 0u;
            if (s_transition_active && ++s_non_loading_streak >= 12u) {
                s_transition_active = false;
                s_initial_reserve_active = false;
                s_initial_reserve_frames = 0u;
                s_non_loading_streak = 0u;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
                platform::Log("nx2:vi2: scene-transition reclaim complete at Present #%llu (passes=%zu draws=%zu)",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws);
            }
        }
        if (n_passes >= 1u && n_draws >= 4u && s_vdec_cooldown == 0u && unmapped_b == 0ull && !s_transition_active) {
            if (s_steady_2d_streak < 120u) ++s_steady_2d_streak;
        } else {
            s_steady_2d_streak = 0u;
        }
        const bool steady = memory::SceneResidency::Steady(s_steady_3d_streak, s_vdec_cooldown,
                                                           s_transition_active) ||
                            (s_steady_2d_streak >= 60u && !s_vdec_cooldown && !s_transition_active);
        recorder_->SetSteadyRendering(steady);
        if (guest_mem_) guest_mem_->SetSteadyRendering(steady);

}

} // namespace mariachii::kernel

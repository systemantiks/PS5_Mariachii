// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_vi.h"
#include "kernel/ipc_hle.h"
#include "kernel/ipc_video.h"
#include "gpu/debug_server.h"
#include "kernel/mboot.h"
#include "platform/ps5/video_out.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/microkernel.h"
#include "kernel/cpu_trace.h"
#include "platform/mcrash.h"
#include <unistd.h>
#include "kernel/deadline_sched.h"
#include "kernel/frame_pace.h"
#include "kernel/frame_timeline.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" int sceKernelUsleep(uint32_t microseconds);

namespace mariachii::kernel {
using namespace ipc_internal;

void IpcHle::SubmitPresentLocked(uint64_t pres_rt_va, uint32_t swap_interval, uint32_t req_hz,
                                 uint32_t shown_size, uint32_t flags, uint32_t swap_word,
                                 uint64_t request_ns) {
    const uint64_t seq = ReservePresentLocked();
    platform::mcrash::UpdatePresentCount(seq);
    OnGuestPresent();
#ifndef MARIACHII_PUBLIC_BUILD
    if (mboot_recorder_->IsRecording()) {
        const uint64_t rt_cva = (pres_rt_va != 0ull) ? TranslateGpuVaLockFree(pres_rt_va) : 0ull;
        mboot_recorder_->RecordPresentMilestone(seq, pres_rt_va, rt_cva, swap_interval, req_hz, shown_size, flags);
    }
#endif
    const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
    if (hva != 0) UpdateHidSharedMemory(hva);
    if (stage1_ == nullptr || recorder_ == nullptr) return;
    EnsureGpuThreadStarted();
    const uint64_t t_pe = platform::NowNs();
    const uint64_t prev_ex = last_pres_exit_ns_.load(std::memory_order_relaxed);
    const uint64_t this_guest_cpu_ns = (prev_ex != 0 && t_pe >= prev_ex) ? (t_pe - prev_ex) : 0ull;
    if (this_guest_cpu_ns != 0ull) {
        last_guest_cpu_ns_.store(this_guest_cpu_ns, std::memory_order_relaxed);
    }
    last_pres_enter_ns_.store(t_pe, std::memory_order_relaxed);
    pthread_mutex_lock(&gpfifo_submit_mtx_);
    pthread_mutex_lock(&gpu_mtx_);
    // The wait releases ipc_mtx_. Another producer may reserve a later ID
    // before we wake, but must not enqueue or snapshot out of order.
    while (!gpu_stop_ &&
           (gpu_present_submitted_ + 1u != seq ||
            gpu_present_submitted_ >= gpu_present_done_ + 1u ||
            gpu_drain_waiters_.load(std::memory_order_acquire) != 0u)) {
        pthread_mutex_unlock(&gpfifo_submit_mtx_);
        pthread_mutex_unlock(&ipc_mtx_);
        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        pthread_mutex_unlock(&gpu_mtx_);
        pthread_mutex_lock(&ipc_mtx_);
        pthread_mutex_lock(&gpfifo_submit_mtx_);
        pthread_mutex_lock(&gpu_mtx_);
    }
    if (gpu_stop_) {
        pthread_mutex_unlock(&gpu_mtx_);
        pthread_mutex_unlock(&gpfifo_submit_mtx_);
        return;
    }
    if (swap_interval < 1u) swap_interval = 1u;
    if (swap_interval > 4u) swap_interval = 4u;
    if (req_hz < 30u || req_hz > 240u) req_hz = 60u;
    // A target frame rate replaces the cadence the guest asked for.
    const uint32_t pace_fps = pace_target_fps_.load(std::memory_order_relaxed);
    if (pace_fps != 0u) {
        const frame_pace::Cadence forced = frame_pace::Resolve(pace_fps, swap_interval, req_hz);
        swap_interval = forced.swap_interval;
        req_hz = forced.hz;
    }
    last_req_hz_.store(req_hz, std::memory_order_release);
    const uint32_t prev_sw = last_swap_interval_.exchange(swap_interval, std::memory_order_acq_rel);
    const uint64_t cur_vt0 = vsync_ticks_.load(std::memory_order_acquire);
    if (swap_interval < prev_sw && cur_vt0 > 0u) {
        if (pace_last_vsync_tick_ > cur_vt0) pace_last_vsync_tick_ = cur_vt0;
        if (last_present_pace_vt_ > cur_vt0) last_present_pace_vt_ = cur_vt0;
        pthread_mutex_lock(&vsync_mtx_);
        pthread_cond_broadcast(&vsync_cv_);
        pthread_mutex_unlock(&vsync_mtx_);
    }
    uint64_t target_vt = 0ull;
    uint64_t pres_vt = 0ull;
    if (req_hz == 60u && cur_vt0 > 0u) {
        target_vt = (pace_last_vsync_tick_ != 0u)
                        ? (pace_last_vsync_tick_ + static_cast<uint64_t>(swap_interval))
                        : cur_vt0;
        if (cur_vt0 > target_vt) target_vt = cur_vt0;
        pres_vt = PresentationTick(presentation_vsync_, target_vt, last_present_pace_vt_, swap_interval);
        last_present_pace_vt_ = pres_vt;
    }
    const uint64_t t_pq = platform::NowNs();
    last_pres_wait_ns_.store(t_pq - t_pe, std::memory_order_relaxed);
    last_pres_queued_ns_.store(t_pq, std::memory_order_relaxed);
    const uint64_t my_pres = ++gpu_present_submitted_;
    GpuWorkItem item{};
    item.is_present = true;
    item.present_seq = seq;
    item.queued_ns = t_pq;
    item.guest_cpu_ns = this_guest_cpu_ns;
    timeline::Open(seq);
    timeline::Set(seq, timeline::Request, request_ns);
    timeline::Set(seq, timeline::Enqueue, t_pq);
    timeline::Set(seq, timeline::SwapWord, swap_word);
    timeline::Set(seq, timeline::SwapInterval, swap_interval);
    timeline::Set(seq, timeline::GuestHz, req_hz * frame_pace::TickMultiplier(pace_fps));
    item.present_rt_va = pres_rt_va;
    item.pace_vsync_tick = pres_vt;
    item.present_shown_size = shown_size;
    item.present_flags = flags;
    if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
        const uint32_t cur_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
        item.dirty_table_idx = cur_didx;
        const uint32_t next_didx = (cur_didx + 1u) & 3u;
        dirty_idx_ptr_->store(next_didx, std::memory_order_relaxed);
        dirty_pages_ptr_->store(dirty_ring_[next_didx], std::memory_order_release);
    }
    gpu_queue_.push_back(std::move(item));
    pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpfifo_submit_mtx_);
    pthread_mutex_unlock(&ipc_mtx_);
    const uint32_t async_mode = (dbg_state_ != nullptr)
                                    ? dbg_state_->flag_async_present.load(std::memory_order_relaxed)
                                    : 0u;
    const uint64_t t_sn0 = platform::NowNs();
    if (async_mode == 0u) {
        while (!gpu_stop_ && gpu_present_snapped_ < my_pres) {
            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        }
    } else if (async_mode == 2u) {
        while (!gpu_stop_ && gpu_present_snapped_ + 1u < my_pres) {
            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
        }
    }
    const uint64_t t_sn1 = platform::NowNs();
    timeline::Set(seq, timeline::GuestWake, t_sn1);
    last_pres_snap_ns_.store(t_sn1 - t_sn0, std::memory_order_relaxed);
    pthread_mutex_unlock(&gpu_mtx_);
    if (!headless_fast_present_ && !uncapped_) {
        if (req_hz == 60u && target_vt > 0u) {
            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
            if (cur_vt < target_vt) {
                pthread_mutex_lock(&vsync_mtx_);
                while (!vsync_stop_.load(std::memory_order_acquire) &&
                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                }
                pthread_mutex_unlock(&vsync_mtx_);
            }
            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, swap_interval);
        }
    }
    const uint64_t t_ex = platform::NowNs();
    timeline::Set(seq, timeline::PaceEnd, t_ex);
    last_pres_pace_ns_.store(t_ex > t_sn1 ? (t_ex - t_sn1) : 0ull, std::memory_order_relaxed);
    last_pres_exit_ns_.store(t_ex, std::memory_order_relaxed);
    pthread_mutex_lock(&ipc_mtx_);
}


void IpcHle::TickVsync() {
    if (dbg_state_ != nullptr && dbg_state_->req_quit.exchange(false, std::memory_order_acq_rel)) {
        platform::Log("hid: orderly session exit requested via debug server");
        quit_requested_ns_ = platform::NowNs();
        quit_resignaled_ = false;
        SignalStop();
        if (on_exit_requested_) {
            on_exit_requested_(on_exit_ctx_);
        }
        return;
    }
    if (quit_requested_ns_ != 0ull) {
        const uint64_t elapsed = platform::NowNs() - quit_requested_ns_;
        if (!quit_resignaled_ && elapsed >= 250'000'000ull) {
            quit_resignaled_ = true;
            SignalStop();
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
#ifndef MARIACHII_HOST_BUILD
        if (elapsed >= 1'500'000'000ull) {
            platform::Log("hid: quit watchdog: session still alive after 1.5s; forcing clean exit");
            _exit(0);
        }
#endif
    }
    // The same thread enforces the pause deadline. During quiescence,
    // acquire all VI delivery owners before consuming even one flip. On
    // contention leave the whole guest tick pending for a later call.
    struct TickLock {
        pthread_mutex_t* held = nullptr;
        bool Try(pthread_mutex_t& m) {
            if (pthread_mutex_trylock(&m)) return false;
            held = &m;
            return true;
        }
        void Release() {
            if (held) pthread_mutex_unlock(held);
            held = nullptr;
        }
        ~TickLock() { Release(); }
    } pace, vsync, mirror, event;
    const bool pausing = kern_ && kern_->Pausing();
    auto signal = signal_event_fn_;
    uint32_t events[48]{};
    uint32_t decoded[std::size(events)];
    uint32_t decoded_count = 0;
    if (pausing) {
        TickLock sessions;
        if (!sessions.Try(vdec_sessions_mtx_)) return;
        for (const auto& kv : vdec_sessions_) {
            if (!kv.second || decoded_count == std::size(decoded)) break;
            const auto handle = kv.second->event_handle.load(std::memory_order_acquire);
            if (!handle) continue;
            const auto ready = kv.second->engine.TryHasInputRoom();
            if (!ready) return;
            if (*ready) decoded[decoded_count++] = handle;
        }
        if (!pace.Try(vi2_pace_mtx_) || !vsync.Try(vsync_mtx_) || !mirror.Try(syncpt_mirror_mtx_)) return;
        if (signal == Microkernel::SignalIpcEvent && signal_event_ctx_ == kern_) {
            if (!event.Try(kern_->event_mtx_)) return;
            signal = Microkernel::SignalIpcEventLocked;
        }
    }
    const uint64_t cur_vt = vsync_ticks_.fetch_add(1, std::memory_order_acq_rel) + 1ull;
    uint32_t count = 0;
    uint32_t due_rel = 0;
    {
        if (!pausing) pthread_mutex_lock(&vi2_pace_mtx_);
        while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
            const auto f = vi2_pending_flips_.front();
            vi2_pending_flips_.pop_front();
            if (f.rel_val > due_rel) due_rel = f.rel_val;
        }
        if (due_rel != 0u) {
            const uint32_t prev = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
            if (due_rel > prev) {
                __atomic_store_n(&syncpoints_[kVi2ReleaseSyncpt], due_rel, __ATOMIC_RELEASE);
            }
            const uint32_t cur_rel = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
            if (active_vi2_rel_waiters_ > 0u) {
                for (uint32_t i = 0; i < 32u && count < 48u; ++i) {
                    if (vi2_rel_waiters_[i].active && vi2_rel_waiters_[i].target <= cur_rel) {
                        events[count++] = vi2_rel_waiters_[i].event_handle;
                        vi2_rel_waiters_[i].active = false;
                        if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                    }
                }
            }
        }
        if (pausing) pace.Release();
        else pthread_mutex_unlock(&vi2_pace_mtx_);
    }
    if (!pausing) pthread_mutex_lock(&vsync_mtx_);
    pthread_cond_broadcast(&vsync_cv_);
    if (pausing) {
        vsync.Release();
        uint32_t notify = 0;
        PollSyncptMemory(true, due_rel ? static_cast<int32_t>(kVi2ReleaseSyncpt) : -1, &notify);
        mirror.Release();
        if (notify && signal) signal(signal_event_ctx_, notify);
    } else {
        pthread_mutex_unlock(&vsync_mtx_);
    }
    if (!pausing && due_rel != 0u) {
        MirrorSyncptValue(kVi2ReleaseSyncpt, __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE));
    }
    // Fully lock-free read of VSync events and HID shmem VA so realtime ticker_thread
    // NEVER blocks on ipc_mtx_ during any guest IPC.
    const uint32_t mask = nx2_vi2_vsync_mask_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < 16; ++i) {
        if ((mask & (1u << i)) != 0u && count < 48u) {
            const uint32_t ev = nx2_vi2_events_[i].load(std::memory_order_acquire);
            if (ev != 0u) events[count++] = ev;
        }
    }
    // A 120 target doubles the ticks, not time: the audio fallback keeps
    // running once per display period.
    const uint32_t tick_mult = pace_tick_mult_.load(std::memory_order_relaxed);
    const bool period_tick = tick_mult <= 1u || (cur_vt % tick_mult) == 0u;
    const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
    if (aev != 0u && period_tick && !audio_out_.IsRunning() && count < 48u) {
        events[count++] = aev;
    }
    if (period_tick && !audio_out_.IsRunning()) {
        PumpAudSmxStreams(256u, signal);
    }
    if (pausing) {
        for (uint32_t i = 0; i < decoded_count && count < std::size(events); ++i)
            events[count++] = decoded[i];
    } else {
        pthread_mutex_lock(&vdec_sessions_mtx_);
        for (const auto& kv : vdec_sessions_) {
            if (!kv.second || count >= 48u) break;
            const uint32_t vev = kv.second->event_handle.load(std::memory_order_acquire);
            if (vev != 0u && kv.second->engine.HasInputRoom()) {
                events[count++] = vev;
            }
        }
        pthread_mutex_unlock(&vdec_sessions_mtx_);
    }
    const uint32_t sv_ev = vi_vsync_ev_.load(std::memory_order_acquire);
    if (sv_ev != 0u && count < 48u) {
        events[count++] = sv_ev;
    }
    const uint64_t hid_va = hid_shmem_va_.load(std::memory_order_acquire);

    if (signal) {
        for (uint32_t i = 0; i < count; ++i) {
            signal(signal_event_ctx_, events[i]);
        }
    }
    event.Release();
    // req_quit is serviced immediately at the top of TickVsync() before any lock acquisition.
    if (dbg_state_ != nullptr &&
        dbg_state_->req_return_to_menu.exchange(0u, std::memory_order_acq_rel) != 0u) {
        if (!exit_to_menu_requested_.exchange(true, std::memory_order_acq_rel)) {
            platform::Log("hid: return_to_menu requested via debug server");
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
    }
    if (dbg_state_ != nullptr &&
        dbg_state_->req_soft_restart.exchange(false, std::memory_order_acq_rel)) {
        if (!soft_restart_requested_.exchange(true, std::memory_order_acq_rel)) {
            platform::Log("hid: hot_soft_restart requested via debug server");
            if (on_exit_requested_) {
                on_exit_requested_(on_exit_ctx_);
            }
        }
    }
    // While guests park, keep the ticker available for the pause deadline
    // even if another thread is still sampling HID. Guest reads still wait.
    if (hid_va != 0) {
        UpdateHidSharedMemory(hid_va, pausing);
    } else {
        PollDualSenseButtons(pausing); // Include loading screens before the application maps HID.
    }
#ifndef MARIACHII_HOST_BUILD
    // Normal frames already composite the keyboard. Only wake an idle producer
    // if the applet has stopped guest presentation, including one clear on exit.
    if ((keyboard_.Visible() || keyboard_tick_active_) && pthread_mutex_trylock(&gpu_mtx_) == 0) {
        keyboard_tick_active_ = keyboard_.Visible();
        if (!gpu_stop_ && recorder_ && platform::NowNs() >= keyboard_idle_after_) {
            keyboard_redraw_ = true;
            pthread_cond_signal(&gpu_cv_);
        }
        pthread_mutex_unlock(&gpu_mtx_);
    }
#endif
    if (!pausing) PollSyncptMemory(true, -1);
}


void IpcHle::WaitForVsyncTickCb(uint64_t target_tick, void* user) {
    if (target_tick == 0 || user == nullptr) return;
    auto* self = static_cast<IpcHle*>(user);
    if (self->headless_fast_present_ || self->uncapped_ ||
        self->display_requested_.load(std::memory_order_acquire)) return;
    if (HOT_PARAM(pacing_headroom_us) != 0) {
        hot::GlobalHotConfig().RecordPacingAdjust();
    }
    uint64_t cur = self->vsync_ticks_.load(std::memory_order_acquire);
    const uint32_t cur_sw = self->last_swap_interval_.load(std::memory_order_acquire);
    const uint32_t cur_hz = self->last_req_hz_.load(std::memory_order_acquire);
    const uint32_t eff_sw = (cur_hz == 30u) ? (cur_sw * 2u) : cur_sw;
    if (eff_sw == 1u && target_tick > cur + 1u) {
        target_tick = cur + 1u;
    }
    if (cur < target_tick) {
        pthread_mutex_lock(&self->vsync_mtx_);
        while (!self->vsync_stop_.load(std::memory_order_acquire) &&
               !self->display_requested_.load(std::memory_order_acquire)) {
            cur = self->vsync_ticks_.load(std::memory_order_acquire);
            if (self->last_swap_interval_.load(std::memory_order_acquire) == 1u && target_tick > cur + 1u) {
                target_tick = cur + 1u;
            }
            if (cur >= target_tick) break;
            pthread_cond_wait(&self->vsync_cv_, &self->vsync_mtx_);
        }
        pthread_mutex_unlock(&self->vsync_mtx_);
    }
}


void IpcHle::PresentDoneCb(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user) {
    if (user == nullptr) return;
    timeline::Set(pres_seq, timeline::CallbackNs, done_ns);
    timeline::Set(pres_seq, timeline::QueuePresentNs, static_cast<uint64_t>(present_ms * 1e6 + 0.5));
    auto* self = static_cast<IpcHle*>(user);
    pthread_mutex_lock(&self->pres_stat_mtx_);
    double cur_dt = 16.67;
    if (self->pres_prev_done_ns_ != 0u && done_ns >= self->pres_prev_done_ns_) {
        cur_dt = static_cast<double>(done_ns - self->pres_prev_done_ns_) / 1e6;
        if (cur_dt > self->pres_win_max_dt_) self->pres_win_max_dt_ = cur_dt;
        const uint32_t cur_sw = self->last_swap_interval_.load(std::memory_order_relaxed);
        const uint32_t cur_hz = self->last_req_hz_.load(std::memory_order_relaxed);
        const uint32_t eff_sw = (cur_sw >= 1u && cur_sw <= 4u) ? cur_sw : 1u;
        const uint32_t eff_hz = (cur_hz >= 30u && cur_hz <= 240u) ? cur_hz : 60u;
        const double drop_thresh_ms = frame_pace::DropThresholdMs(
            eff_sw, eff_hz, self->pace_tick_mult_.load(std::memory_order_relaxed));
        if (cur_dt > drop_thresh_ms) ++self->pres_win_drops_;
        timeline::Set(pres_seq, timeline::ReportedDrop, cur_dt > drop_thresh_ms);
        self->pres_fdt_ring_[self->pres_fdt_pos_] = static_cast<float>(cur_dt);
        self->pres_fdt_pos_ = (self->pres_fdt_pos_ + 1u) % 300u;
        if (static_cast<uint32_t>(self->pres_done_dt_tail_ - self->pres_done_dt_head_) >= 16u) {
            ++self->pres_done_dt_head_;
        }
        self->pres_done_dt_ring_[self->pres_done_dt_tail_ & 15u] = static_cast<float>(cur_dt);
        ++self->pres_done_dt_tail_;
        if (self->pres_fdt_filled_ < 300u) ++self->pres_fdt_filled_;
        if (self->pres_win_start_ns_ == 0u) self->pres_win_start_ns_ = self->pres_prev_done_ns_;
        ++self->pres_win_cnt_;
        if (self->pres_fdt_filled_ >= 30u && ((pres_seq % 10u) == 0u || (self->pres_win_cnt_ % 10u) == 0u)) {
            float tmp[300];
            const uint32_t nf = self->pres_fdt_filled_;
            std::memcpy(tmp, self->pres_fdt_ring_, nf * sizeof(float));
            const uint32_t rank = (99u * nf + 99u) / 100u;
            std::nth_element(tmp, tmp + rank - 1, tmp + nf);
            self->pres_cur_p99_ms_ = tmp[rank - 1];
        }

    }
    self->pres_prev_done_ns_ = done_ns;
    self->pres_last_dt_ms_ = cur_dt;
    self->pres_last_qp_ms_ = present_ms;
    pthread_mutex_unlock(&self->pres_stat_mtx_);
}


uint64_t IpcHle::HandleNx2Vi2Request(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                     uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                     const uint32_t* args) {
        const uint32_t num_ss = (tls[0] >> 16) & 0xFu;
        const uint32_t num_sb = (tls[0] >> 20) & 0xFu;
        const uint32_t num_rb = (tls[0] >> 24) & 0xFu;
        uint32_t tipc_desc_w = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[tipc_desc_w++];
            if (sh & 1u) tipc_desc_w += 2u;
            tipc_desc_w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        auto tipc_buf_b0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_rb == 0u) return false;
            const uint32_t bi = tipc_desc_w + num_ss * 2u + num_sb * 3u;
            const uint32_t w0 = tls[bi];
            const uint32_t w1 = tls[bi + 1u];
            const uint32_t w2 = tls[bi + 2u];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };
            if (tipc_cmd < kVi2CmdStatsCap) {
                vi2_cmd_counts_[tipc_cmd].fetch_add(1u, std::memory_order_relaxed);
            } else {
                vi2_cmd_other_count_.fetch_add(1u, std::memory_order_relaxed);
            }
            const bool is_always_quiet_vi2 =
                (tipc_cmd == 21 || tipc_cmd == 53 || tipc_cmd == 103 || tipc_cmd == 104 ||
                 tipc_cmd == 105 || tipc_cmd == 106 || tipc_cmd == 212 ||
                 tipc_cmd == 228 || tipc_cmd == 229);
            bool log_vi2 = !is_always_quiet_vi2;
            if (tipc_cmd == 107) log_vi2 = (vi2_log_107_++ < 16u);
            else if (tipc_cmd == 301) log_vi2 = (vi2_log_301_++ < 16u);
            else if (tipc_cmd == 354) log_vi2 = (vi2_log_354_++ < 16u);
            if (log_vi2) {
                platform::Log("ipc: [TIPC] svc=nx2:vi2(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, args[0], args[1]);
            }
            auto post_vi2_notif = [&](uint32_t idx) {
                if (idx < 1024u) {
                    pthread_mutex_lock(&vi2_pace_mtx_);
                    vi2_notif_bits_[idx >> 5] |= (1u << (idx & 31u));
                    pthread_mutex_unlock(&vi2_pace_mtx_);
                    const uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_acquire);
                    if (nev != 0u && signal_event_fn_) {
                        signal_event_fn_(signal_event_ctx_, nev);
                    }
                }
            };
            if (tipc_cmd == 0) { WriteTipcResponse(tls, msg_type, 0, 0, args, 2); return kResultSuccess; }
            if (tipc_cmd == 1) { const uint32_t out[1] = {255u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 3 || tipc_cmd == 5) { const uint32_t out[1] = {7u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 53) { // GetRecordedTimestamps(B buf, u32 recorder, u64 checkpoints, u64 max_count)
                const uint32_t recorder = args[0];
                const uint64_t checkpoints =
                    (static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32)) & 0x1Full;
                const uint64_t max_count =
                    static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                if (recorder >= 15u || !vi2_recorded_valid_[recorder]) {
                    const uint32_t out[3] = {0u, 0u, 1u};
                    WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                    return kResultSuccess;
                }
                const uint64_t nbits = static_cast<uint64_t>(__builtin_popcountll(checkpoints));
                const uint64_t count = nbits < max_count ? nbits : max_count;
                uint64_t ticks[5]{};
                const uint64_t ts = vi2_recorded_ticks_[recorder];
                for (uint64_t i = 0; i < count && i < 5u; ++i) ticks[i] = ts;
                uint64_t baddr = 0, bsz = 0;
                uint64_t written = 0;
                if (count > 0u && tipc_buf_b0(&baddr, &bsz) && fastmem_base_ != nullptr &&
                    baddr >= 0x100000ull && baddr + bsz <= memory::kFastmemSize) {
                    const uint64_t want = (count < 5u ? count : 5u) * sizeof(uint64_t);
                    written = want < bsz ? want : bsz;
                    std::memcpy(fastmem_base_ + baddr, ticks, static_cast<size_t>(written));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), baddr, static_cast<size_t>(written));
                }
                const uint32_t out[3] = {static_cast<uint32_t>(written), static_cast<uint32_t>(written >> 32), 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                return kResultSuccess;
            }
            if (tipc_cmd == 21) { // CollectNotifications -> rb[0] (128 bytes = 1024-bit notification bitmap)
                uint32_t bits_copy[32]{};
                pthread_mutex_lock(&vi2_pace_mtx_);
                std::memcpy(bits_copy, vi2_notif_bits_, sizeof(bits_copy));
                std::memset(vi2_notif_bits_, 0, sizeof(vi2_notif_bits_));
                pthread_mutex_unlock(&vi2_pace_mtx_);
                uint64_t baddr = 0, bsz = 0;
                if (tipc_buf_b0(&baddr, &bsz) && fastmem_base_ != nullptr && baddr >= 0x100000ull &&
                    baddr + bsz <= memory::kFastmemSize) {
                    const size_t n = bsz < sizeof(bits_copy) ? static_cast<size_t>(bsz) : sizeof(bits_copy);
                    std::memcpy(fastmem_base_ + baddr, bits_copy, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), baddr, n);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // OpenDisplay(u64 name, u32 notif_idx)
                const uint64_t dname = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t nidx = args[2];
                bool updated = false;
                for (auto& d : vi2_displays_) {
                    if (d.name == dname) { d.notif_idx = nidx; updated = true; break; }
                }
                if (!updated) vi2_displays_.push_back({dname, nidx});
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 102) { // CloseDisplay(u64 name) -> post display close notification
                const uint64_t dname = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                for (auto it = vi2_displays_.begin(); it != vi2_displays_.end(); ++it) {
                    if (it->name == dname) {
                        post_vi2_notif(it->notif_idx);
                        vi2_displays_.erase(it);
                        break;
                    }
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { const uint32_t out[2] = {60u, 0u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 201) { // CreateLayer(u64 token, u32 destroy_notif, u32 avail_notif)
                const uint64_t tok = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t d_notif = args[2];
                const uint32_t a_notif = args[3];
                pthread_mutex_lock(&vi2_pace_mtx_);
                bool updated = false;
                for (auto& l : vi2_layers_) {
                    if (l.token == tok) {
                        l.destroy_notif = d_notif;
                        l.avail_notif = a_notif;
                        l.held_slots = 0ull;
                        updated = true;
                        break;
                    }
                }
                if (!updated) vi2_layers_.push_back({tok, d_notif, a_notif, 0ull});
                pthread_mutex_unlock(&vi2_pace_mtx_);
                post_vi2_notif(a_notif);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // CloseLayer(u64 token) -> post layer destroy notification
                const uint64_t tok = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                uint32_t d_notif = 0xFFFFFFFFu;
                uint32_t max_erased_rel = 0;
                pthread_mutex_lock(&vi2_pace_mtx_);
                for (auto it = vi2_pending_flips_.begin(); it != vi2_pending_flips_.end(); ) {
                    if (it->layer_token == tok) {
                        if (it->rel_val > max_erased_rel) max_erased_rel = it->rel_val;
                        it = vi2_pending_flips_.erase(it);
                    } else ++it;
                }
                for (auto it = vi2_layers_.begin(); it != vi2_layers_.end(); ++it) {
                    if (it->token == tok) {
                        d_notif = it->destroy_notif;
                        vi2_layers_.erase(it);
                        break;
                    }
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (max_erased_rel != 0u) AdvanceVi2ReleaseSyncpt(max_erased_rel);
                if (d_notif < 1024u) post_vi2_notif(d_notif);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            // QueryDisplayHdrStatus: SDR, peak 300 nits (Switch 2 HDR calibration default; paper white 200 = ceil(peak / 1.5)).
            if (tipc_cmd == 104) { const uint32_t out[3] = {1u, 0u, 300u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 3); return kResultSuccess; }
            if (tipc_cmd == 105) { const uint32_t out[1] = {200u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 1); return kResultSuccess; }
            if (tipc_cmd == 106) { const uint32_t out[2] = {4u, 0u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 212) {
                const uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                uint32_t due_rel = 0;
                pthread_mutex_lock(&vi2_pace_mtx_);
                while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                    const auto f = vi2_pending_flips_.front();
                    vi2_pending_flips_.pop_front();
                    if (f.rel_val > due_rel) due_rel = f.rel_val;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                const uint32_t out[2] = {0x7FFFu, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 228 || tipc_cmd == 229) {
                const uint64_t request_ns = tipc_cmd == 229 ? platform::NowNs() : 0;
                uint64_t seq = 0;
                uint64_t snap_guest_ticks = 0;
                uint64_t avail_mask = 0x7FFFull;
                uint32_t paced_rel_val = 0u;
                const uint64_t layer_tok = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t req_slot = args[2] & 0x3Fu;
                if (tipc_cmd == 228) {
                    uint32_t a_notif = 0xFFFFFFFFu;
                    uint32_t erased_rel = 0;
                    pthread_mutex_lock(&vi2_pace_mtx_);
                    for (auto it = vi2_pending_flips_.begin(); it != vi2_pending_flips_.end(); ) {
                        if (it->layer_token == layer_tok && it->slot == req_slot) {
                            if (it->rel_val > erased_rel) erased_rel = it->rel_val;
                            it = vi2_pending_flips_.erase(it);
                        } else ++it;
                    }
                    for (auto& l : vi2_layers_) {
                        if (l.token == layer_tok) {
                            l.held_slots &= ~(1ull << req_slot);
                            a_notif = l.avail_notif;
                            break;
                        }
                    }
                    pthread_mutex_unlock(&vi2_pace_mtx_);
                    if (erased_rel != 0u) AdvanceVi2ReleaseSyncpt(erased_rel);
                    if (a_notif < 1024u) post_vi2_notif(a_notif);
                }
                if (tipc_cmd == 229) {
                    seq = ReservePresentLocked();
                    platform::mcrash::UpdatePresentCount(seq);
                    OnGuestPresent();
                }
                const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                if (hva != 0) UpdateHidSharedMemory(hva);
                if (tipc_cmd == 229 && stage1_ != nullptr && recorder_ != nullptr) {
                    EnsureGpuThreadStarted();
                    // Enqueue PresentClientBuffer under ipc_mtx_ -> gpu_mtx_ so next-frame GPFIFO submits
                    // from other threads can never slip ahead of this frame's present (F7), then release
                    // ipc_mtx_ before waiting on gpu_done_cv_ so audio/HID/RomFS/vsync never stall.
                    const uint64_t t_pe = platform::NowNs();
                    const uint64_t prev_ex = last_pres_exit_ns_.load(std::memory_order_relaxed);
                    const uint64_t this_guest_cpu_ns =
                        (prev_ex != 0 && t_pe >= prev_ex) ? (t_pe - prev_ex) : 0ull;
                    if (this_guest_cpu_ns != 0ull) {
                        last_guest_cpu_ns_.store(this_guest_cpu_ns, std::memory_order_relaxed);
                    }
                    last_pres_enter_ns_.store(t_pe, std::memory_order_relaxed);
                    // Wait for previous present without holding ipc_mtx_ so audio/HID/RomFS/vsync never stall,
                    // then enqueue PresentClientBuffer under ipc_mtx_ -> gpu_mtx_ so no SubmitGpfifo from
                    // another thread can slip ahead of this frame's present (F7).
                    pthread_mutex_lock(&gpfifo_submit_mtx_);
                    pthread_mutex_lock(&gpu_mtx_);
                    while (!gpu_stop_ &&
                           (gpu_present_submitted_ + 1u != seq ||
                            gpu_present_submitted_ >= gpu_present_done_ + 1u ||
                            gpu_drain_waiters_.load(std::memory_order_acquire) != 0u)) {
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                    }
                    if (gpu_stop_) {
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        const bool emit_dep = g_ounce_tipc_move_handles.load(std::memory_order_relaxed);
                        const uint32_t sp = emit_dep ? kOunceVi2ReleaseSyncpt : kVi2ReleaseSyncpt;
                        __atomic_store_n(&syncpoints_[sp], rel_val, __ATOMIC_RELEASE);
                        MirrorSyncptValue(sp, rel_val);
                        const uint32_t out[6] = {0x7FFFu, 0u, emit_dep ? ~kOunceVi2ReleaseSyncpt : 0u,
                                                 emit_dep ? 1u : 0u, emit_dep ? rel_val : 0u, 0u};
                        WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                        return kResultSuccess;
                    }
                    const uint32_t w12 = args[10];
                    const uint32_t guest_interval = ((w12 >> 16) < 1u) ? 1u : (((w12 >> 16) > 4u) ? 4u : (w12 >> 16));
                    const uint32_t guest_hz = ((w12 & 0xFFFFu) >= 30u && (w12 & 0xFFFFu) <= 240u) ? (w12 & 0xFFFFu) : 60u;
                    // A target frame rate replaces the cadence the guest asked for. The log
                    // and the boot trace keep recording the guest's own request.
                    const uint32_t pace_fps = pace_target_fps_.load(std::memory_order_relaxed);
                    const frame_pace::Cadence cadence = frame_pace::Resolve(pace_fps, guest_interval, guest_hz);
                    const uint32_t swap_interval = cadence.swap_interval;
                    const uint32_t req_hz = cadence.hz;
                    last_req_hz_.store(req_hz, std::memory_order_release);
                    const uint32_t prev_sw = last_swap_interval_.exchange(swap_interval, std::memory_order_acq_rel);
                    if (w12 != last_swap_word_) {
                        last_swap_word_ = w12;
                        platform::Log("nx2:vi2: present #%llu swap_interval=%u at %u Hz (word12=0x%08x)",
                                      static_cast<unsigned long long>(seq), guest_interval, guest_hz, w12);
                    }
                    const uint64_t cur_vt0 = vsync_ticks_.load(std::memory_order_acquire);
                    if (swap_interval < prev_sw && cur_vt0 > 0u) {
                        uint64_t max_q_vt = cur_vt0;
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        for (size_t fi = 0; fi < vi2_pending_flips_.size(); ++fi) {
                            const uint64_t cap_vt = cur_vt0 + 1ull + static_cast<uint64_t>(fi);
                            if (vi2_pending_flips_[fi].target_vt > cap_vt) {
                                vi2_pending_flips_[fi].target_vt = cap_vt;
                            }
                            if (vi2_pending_flips_[fi].target_vt > max_q_vt) {
                                max_q_vt = vi2_pending_flips_[fi].target_vt;
                            }
                        }
                        pthread_mutex_unlock(&vi2_pace_mtx_);
                        if (pace_last_vsync_tick_ > max_q_vt) pace_last_vsync_tick_ = max_q_vt;
                        if (last_present_pace_vt_ > max_q_vt) last_present_pace_vt_ = max_q_vt;
                        pthread_mutex_lock(&vsync_mtx_);
                        pthread_cond_broadcast(&vsync_cv_);
                        pthread_mutex_unlock(&vsync_mtx_);
                    }
                    const bool is_vsync_paced_hz = (req_hz == 60u || req_hz == 30u);
                    const uint32_t eff_vsync_interval = (req_hz == 30u) ? (swap_interval * 2u) : swap_interval;
                    uint64_t target_vt = 0ull;
                    uint64_t pres_vt = 0ull;
                    if (is_vsync_paced_hz && cur_vt0 > 0u) {
                        target_vt = (pace_last_vsync_tick_ != 0u)
                                        ? (pace_last_vsync_tick_ + static_cast<uint64_t>(eff_vsync_interval))
                                        : cur_vt0;
                        if (cur_vt0 > target_vt) target_vt = cur_vt0;
                        pres_vt = PresentationTick(presentation_vsync_, target_vt, last_present_pace_vt_, eff_vsync_interval);
                        last_present_pace_vt_ = pres_vt;
                    }
                    const uint64_t pres_rt_va = ResolveNativeImageGpuVa(args[3]);
#ifndef MARIACHII_PUBLIC_BUILD
                    if (mboot_recorder_->IsRecording()) {
                        const uint64_t rt_cva = (pres_rt_va != 0ull) ? TranslateGpuVaLockFree(pres_rt_va) : 0ull;
                        mboot_recorder_->RecordPresentMilestone(seq, pres_rt_va, rt_cva, guest_interval, guest_hz,
                                                               args[5], args[6]);
                    }
#endif
                    const uint64_t t_pq = platform::NowNs();
                    last_pres_wait_ns_.store(t_pq - t_pe, std::memory_order_relaxed);
                    last_pres_queued_ns_.store(t_pq, std::memory_order_relaxed);
                    const uint64_t my_pres = ++gpu_present_submitted_;
                    GpuWorkItem item{};
                    item.is_present = true;
                    item.present_seq = seq;
                    item.queued_ns = t_pq;
                    item.guest_cpu_ns = this_guest_cpu_ns;
                    timeline::Open(seq);
                    timeline::Set(seq, timeline::Request, request_ns);
                    timeline::Set(seq, timeline::Enqueue, t_pq);
                    timeline::Set(seq, timeline::SwapWord, w12);
                    timeline::Set(seq, timeline::SwapInterval, swap_interval);
                    timeline::Set(seq, timeline::GuestHz, req_hz * frame_pace::TickMultiplier(pace_fps));
                    timeline::Set(seq, timeline::GpuWaitArmed, gpu_wait_armed_ns_.exchange(0, std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuWaitMask, gpu_wait_mask_.exchange(0, std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuMapCount, gpu_map_count_.load(std::memory_order_relaxed));
                    timeline::Set(seq, timeline::GpuMapEpoch, gpu_tlb_epoch_.load(std::memory_order_relaxed));
                    item.present_rt_va = pres_rt_va;
                    item.pace_vsync_tick = pres_vt;
                    item.present_shown_size = args[5];
                    item.present_flags = args[6];
                    if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
                        const uint32_t cur_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
                        item.dirty_table_idx = cur_didx;
                        const uint32_t next_didx = (cur_didx + 1u) & 3u;
                        dirty_idx_ptr_->store(next_didx, std::memory_order_relaxed);
                        dirty_pages_ptr_->store(dirty_ring_[next_didx], std::memory_order_release);
                    }
                    gpu_queue_.push_back(std::move(item));
                    pthread_cond_signal(&gpu_cv_);
                    pthread_mutex_unlock(&gpfifo_submit_mtx_);
                    pthread_mutex_unlock(&ipc_mtx_);
                    const uint32_t async_mode = (dbg_state_ != nullptr)
                                                    ? dbg_state_->flag_async_present.load(std::memory_order_relaxed)
                                                    : 0u;
                    // async_mode: 0 = safe sync (default: wait for my_pres to snapshot guest RAM before returning,
                    //                 preventing single-buffered UI UBO/texture and stall races on Frame N+1),
                    //             1 = fully async (no present backpressure, debug A/B only),
                    //             2 = 1-frame pipelined overlap (debug A/B only).
                    const uint64_t t_sn0 = platform::NowNs();
                    cpu_trace::Span wait_snapshot(cpu_trace::Work::WaitGuest);
                    if (async_mode == 0u) {
                        while (!gpu_stop_ && gpu_present_snapped_ < my_pres) {
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        }
                    } else if (async_mode == 2u) {
                        while (!gpu_stop_ && gpu_present_snapped_ + 1u < my_pres) {
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                        }
                    }
                    const uint64_t t_sn1 = platform::NowNs();
                    wait_snapshot.Finish();
                    snap_guest_ticks = GuestNowTicks();
                    timeline::Set(seq, timeline::GuestWake, t_sn1);
                    last_pres_snap_ns_.store(t_sn1 - t_sn0, std::memory_order_relaxed);
                    pthread_mutex_unlock(&gpu_mtx_);
                    bool has_paced_layer = false;
                    if (!headless_fast_present_ && !uncapped_ && is_vsync_paced_hz && target_vt > 0u &&
                        !g_ounce_tipc_move_handles.load(std::memory_order_relaxed)) {
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        for (const auto& l : vi2_layers_) {
                            if (l.token == layer_tok) { has_paced_layer = true; break; }
                        }
                        pthread_mutex_unlock(&vi2_pace_mtx_);
                    }
                    if (has_paced_layer) {
                        // Real Switch 2 nx2:vi2 PresentClientBuffer returns immediately with all
                        // slots acquirable and a NativeSyncHandle release fence (kVi2ReleaseSyncpt)
                        // signaled by TickVsync() at target_vt. Engines that wait on window_acquire_sync
                        // inside swapBuffer_() (outside draw-time measurement) sleep cleanly on the
                        // release fence at 60 Hz; engines that ignore the release fence fall back to
                        // tight 1-frame VBlank pacing here once startup probing finishes.
                        // Only fall back to blocking inside PresentClientBuffer if the guest has
                        // repeatedly overflowed the 4-frame pending-flip queue without ever waiting
                        // on kVi2ReleaseSyncpt; slow boot frames must never lock a release-fence
                        // engine out of non-blocking present pacing.
                        const bool guest_uses_rel =
                            vi2_rel_wait_seen_.load(std::memory_order_acquire) || (vi2_rel_overflow_count_ < 4u);
                        if (guest_uses_rel) {
                            for (;;) {
                                uint64_t wait_vt = 0ull;
                                uint32_t due_rel = 0u;
                                const uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                                pthread_mutex_lock(&vi2_pace_mtx_);
                                while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                                    const auto f = vi2_pending_flips_.front();
                                    vi2_pending_flips_.pop_front();
                                    if (f.rel_val > due_rel) due_rel = f.rel_val;
                                }
                                size_t layer_queued = 0;
                                uint64_t layer_front_vt = 0;
                                for (const auto& f : vi2_pending_flips_) {
                                    if (f.layer_token == layer_tok) {
                                        if (layer_queued == 0) layer_front_vt = f.target_vt;
                                        ++layer_queued;
                                    }
                                }
                                if (layer_queued >= 4u && !vsync_stop_.load(std::memory_order_acquire)) {
                                    if (!vi2_rel_wait_seen_.load(std::memory_order_acquire) &&
                                        vi2_rel_overflow_count_ < 4u) {
                                        ++vi2_rel_overflow_count_;
                                    }
                                    wait_vt = layer_front_vt;
                                    pthread_mutex_unlock(&vi2_pace_mtx_);
                                    if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                                    pthread_mutex_lock(&vsync_mtx_);
                                    while (!vsync_stop_.load(std::memory_order_acquire) &&
                                           vsync_ticks_.load(std::memory_order_acquire) < wait_vt) {
                                        pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                    }
                                    pthread_mutex_unlock(&vsync_mtx_);
                                    continue;
                                }
                                paced_rel_val = ++vi2_rel_seq_;
                                vi2_rel_issued_.store(paced_rel_val, std::memory_order_release);
                                if (target_vt > cur_vt && !vsync_stop_.load(std::memory_order_acquire)) {
                                    vi2_pending_flips_.push_back({target_vt, layer_tok, req_slot, 0xFFFFFFFFu, paced_rel_val});
                                } else {
                                    if (paced_rel_val > due_rel) due_rel = paced_rel_val;
                                }
                                pthread_mutex_unlock(&vi2_pace_mtx_);
                                if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                                pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, eff_vsync_interval);
                                break;
                            }
                        } else {
                            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                            if (cur_vt < target_vt) {
                                pthread_mutex_lock(&vsync_mtx_);
                                while (!vsync_stop_.load(std::memory_order_acquire) &&
                                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                }
                                pthread_mutex_unlock(&vsync_mtx_);
                            }
                            uint32_t due_rel = 0u;
                            pthread_mutex_lock(&vi2_pace_mtx_);
                            while (!vi2_pending_flips_.empty() && vi2_pending_flips_.front().target_vt <= cur_vt) {
                                const auto f = vi2_pending_flips_.front();
                                vi2_pending_flips_.pop_front();
                                if (f.rel_val > due_rel) due_rel = f.rel_val;
                            }
                            paced_rel_val = ++vi2_rel_seq_;
                            vi2_rel_issued_.store(paced_rel_val, std::memory_order_release);
                            if (paced_rel_val > due_rel) due_rel = paced_rel_val;
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                            if (due_rel != 0u) AdvanceVi2ReleaseSyncpt(due_rel);
                            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, eff_vsync_interval);
                        }
                    } else if (!headless_fast_present_ && !uncapped_) {
                        if (is_vsync_paced_hz && target_vt > 0u) {
                            uint64_t cur_vt = vsync_ticks_.load(std::memory_order_acquire);
                            if (cur_vt < target_vt) {
                                pthread_mutex_lock(&vsync_mtx_);
                                while (!vsync_stop_.load(std::memory_order_acquire) &&
                                       (cur_vt = vsync_ticks_.load(std::memory_order_acquire)) < target_vt) {
                                    pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                }
                                pthread_mutex_unlock(&vsync_mtx_);
                            }
                            pace_last_vsync_tick_ = NextPaceVsyncTick(target_vt, cur_vt, eff_vsync_interval);
                        } else {
                            const uint64_t interval_ns = (
                                (req_hz == 60u && host_vblank_ns_ >= 16'000'000ull && host_vblank_ns_ <= 17'000'000ull)
                                    ? (host_vblank_ns_ * static_cast<uint64_t>(swap_interval))
                                    : ((1'000'000'000ull * static_cast<uint64_t>(swap_interval)) / req_hz)) /
                                presenting_rate_;
                            const uint64_t now_p = platform::NowNs();
                            uint64_t deadline = (pace_last_deadline_ns_ != 0)
                                                    ? (pace_last_deadline_ns_ + interval_ns)
                                                    : now_p;
                            if (pace_last_deadline_ns_ == 0 || now_p > deadline + interval_ns) {
                                deadline = now_p;
                            }
                            pace_last_deadline_ns_ = deadline;
                            if (!vsync_stop_.load(std::memory_order_acquire) && now_p < deadline) {
                                const uint64_t rem_ns = deadline - now_p;
                                if (rem_ns > 150'000ull) {
#ifndef MARIACHII_HOST_BUILD
                                    sceKernelUsleep(static_cast<uint32_t>((rem_ns - 100'000ull) / 1000ull));
#else
                                    ::usleep(static_cast<useconds_t>((rem_ns - 100'000ull) / 1000ull));
#endif
                                }
                                while (platform::NowNs() < deadline) {
                                    _mm_pause();
                                }
                            }
                        }
                    }
                    const uint64_t t_ex = platform::NowNs();
                    timeline::Set(seq, timeline::PaceEnd, t_ex);
                    last_pres_pace_ns_.store(t_ex > t_sn1 ? (t_ex - t_sn1) : 0ull, std::memory_order_relaxed);
                    last_pres_exit_ns_.store(t_ex, std::memory_order_relaxed);
                    pthread_mutex_lock(&ipc_mtx_);
                } else if (present_count_ <= 10 || (present_count_ % 60) == 0) {
                    platform::Log("nx2:vi2: PresentClientBuffer #%llu (cmd=%u args=[0x%x 0x%x])",
                                  static_cast<unsigned long long>(present_count_), tipc_cmd, args[0], args[1]);
                }
                uint32_t rel_tok = 0u, rel_mode = 0u, rel_lo = 0u;
                if (tipc_cmd == 229) {
                    const uint32_t recorder = args[16] & 0xFu;
                    if (recorder != 0u && recorder <= 15u) {
                        vi2_recorded_ticks_[recorder - 1u] =
                            (snap_guest_ticks != 0ull) ? snap_guest_ticks : GuestNowTicks();
                        vi2_recorded_valid_[recorder - 1u] = true;
                    }
                    if (g_ounce_tipc_move_handles.load(std::memory_order_relaxed)) {
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        __atomic_store_n(&syncpoints_[kOunceVi2ReleaseSyncpt], rel_val, __ATOMIC_RELEASE);
                        MirrorSyncptValue(kOunceVi2ReleaseSyncpt, rel_val);
                        rel_tok = ~kOunceVi2ReleaseSyncpt;
                        rel_mode = 1u;
                        rel_lo = rel_val;
                    } else if (paced_rel_val != 0u) {
                        // Double-buffered release fence at 60 Hz (swap_interval == 1): return the
                        // previous frame's scanout fence (N-1) so engines overlap Frame N+1 with
                        // Frame N's Vulkan record & GPU execution without queuing extra frames in
                        // the WSI swapchain during swap_interval >= 2 (30 Hz) intervals.
                        const uint32_t cur_sw = last_swap_interval_.load(std::memory_order_relaxed);
                        if (cur_sw == 1u) {
                            if (paced_rel_val > 1u) {
                                rel_tok = ~kVi2ReleaseSyncpt;
                                rel_mode = 0u;
                                rel_lo = paced_rel_val - 1u;
                            }
                        } else {
                            rel_tok = ~kVi2ReleaseSyncpt;
                            rel_mode = 0u;
                            rel_lo = paced_rel_val;
                        }
                    } else {
                        const uint32_t rel_val = static_cast<uint32_t>(present_count_);
                        AdvanceVi2ReleaseSyncpt(rel_val);
                    }
                }
                const uint32_t out[6] = {static_cast<uint32_t>(avail_mask),
                                         static_cast<uint32_t>(avail_mask >> 32),
                                         rel_tok, rel_mode, rel_lo, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                if (seq) timeline::Set(seq, timeline::GuestExit, platform::NowNs());
                return kResultSuccess;
            }
            auto vi2_event_for = [&](uint32_t idx) -> uint32_t {
                const uint32_t i = idx & 15u;
                uint32_t ev = nx2_vi2_events_[i].load(std::memory_order_relaxed);
                if (ev == 0) {
                    ev = next_event_handle_++;
                    nx2_vi2_events_[i].store(ev, std::memory_order_release);
                    TagEventName(ev, (i == 0u) ? "vi2:vsync" : "vi2:ev");
                }
                return ev;
            };
            if (tipc_cmd == 11) {
                uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_relaxed);
                if (nev == 0u) {
                    nev = next_event_handle_++;
                    nx2_vi2_notif_ev_.store(nev, std::memory_order_release);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, nev);
                return kResultSuccess;
            }
            if (tipc_cmd == 354) { // QueryDisplayRefreshRate -> bit 0 = 60 Hz, bit 63 = VRR (0)
                const uint32_t out[2] = {1u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 355) { // QueryDisplayBufferMaxResolution -> level 2 (in 0..3)
                const uint32_t out[2] = {2u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 356) { // QueryDisplayModeCapability -> {60Hz, SDR, 60Hz}
                const uint32_t out[6] = {1u, 0u, 1u, 0u, 1u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 6);
                return kResultSuccess;
            }
            if (tipc_cmd == 31 || tipc_cmd == 32) { // AcquireNativeEvent / DuplicateNativeEvent
                uint32_t idx = args[0];
                if (tipc_cmd == 32 && ((tls[1] >> 31) & 1u)) {
                    const uint32_t sh = tls[2];
                    const uint32_t off = 3u + ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu) + ((sh & 1u) ? 2u : 0u);
                    idx = tls[off];
                }
                const uint32_t bit = 1u << (idx & 15u);
                const uint32_t ev = vi2_event_for(idx);
                if (tipc_cmd == 31 || (nx2_vi2_bound_mask_.load(std::memory_order_acquire) & bit) == 0u) {
                    nx2_vi2_vsync_mask_.fetch_or(bit, std::memory_order_release);
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 261) { // BindVsync(display_name u64, slot u32)
                const uint32_t slot_idx = args[2] & 15u;
                const uint32_t ev = vi2_event_for(slot_idx);
                nx2_vi2_bound_mask_.fetch_or(1u << slot_idx, std::memory_order_release);
                nx2_vi2_vsync_mask_.fetch_or(1u << slot_idx, std::memory_order_release);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd >= 262 && tipc_cmd <= 272) {
                const uint32_t slot_idx = args[2] & 15u;
                nx2_vi2_bound_mask_.fetch_or(1u << slot_idx, std::memory_order_release);
                nx2_vi2_vsync_mask_.fetch_and(~(1u << slot_idx), std::memory_order_release);
                if ((tipc_cmd & 1u) != 0) {
                    const uint32_t ev = vi2_event_for(slot_idx);
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
}

uint64_t IpcHle::HandleViRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                 const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        // Horizon Switch 1 VI stack: vi:{u,s,m} root -> IApplicationDisplayService ->
        // ISystemDisplayService / IManagerDisplayService / IHOSBinderDriver (IGraphicBufferProducer).
        auto reply_sub = [&](DomainObjKind dkind, const char* sname) {
            if (is_domain) {
                ReplyDomainObj(tls, dkind);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::Vi);
                if (sub_h != 0) {
                    handle_is_domain_[sub_h - 0x10000u] = false;
                    std::snprintf(handle_name_[sub_h - 0x10000u], 16, "%s", sname);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
        };
        auto write_native_window_parcel = [&](uint64_t dst_va, uint64_t dst_sz, int32_t binder_id) -> uint64_t {
            uint8_t parcel[0x3C]{};
            const uint32_t hdr[4] = {0x28u, 0x10u, 4u, 0x38u}; // ParcelHeader
            std::memcpy(parcel + 0x00, hdr, 16);
            const uint32_t magic = 2u, pid = 1u;
            const uint64_t bid = static_cast<uint64_t>(binder_id);
            std::memcpy(parcel + 0x10, &magic, 4);
            std::memcpy(parcel + 0x14, &pid, 4);
            std::memcpy(parcel + 0x18, &bid, 8);
            std::memcpy(parcel + 0x28, "dispdrv", 8);
            if (dst_va != 0 && dst_sz > 0 && fastmem_base_ != nullptr) {
                const size_t n = std::min<size_t>(static_cast<size_t>(dst_sz), sizeof(parcel));
                std::memcpy(fastmem_base_ + dst_va, parcel, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_va, n);
            }
            return sizeof(parcel);
        };

        DomainObjKind vkind = DomainObjKind::Root;
        if (is_domain) {
            vkind = dom_kind;
        } else if (std::strcmp(handle_name_[slot], "vi:disp") == 0) {
            vkind = DomainObjKind::ViAppDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:sys") == 0) {
            vkind = DomainObjKind::ViSysDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:mgr") == 0) {
            vkind = DomainObjKind::ViMgrDisplay;
        } else if (std::strcmp(handle_name_[slot], "vi:binder") == 0) {
            vkind = DomainObjKind::ViBinder;
        }

        if (vkind == DomainObjKind::Root) {
            // vi:u cmd 0, vi:s cmd 1, vi:m cmd 2/3 -> GetDisplayService -> IApplicationDisplayService
            if (cmd_id == 0 || cmd_id == 1 || cmd_id == 2 || cmd_id == 3) {
                platform::Log("vi: %s::GetDisplayService(cmd=%u) -> IApplicationDisplayService",
                              handle_name_[slot], cmd_id);
                reply_sub(DomainObjKind::ViAppDisplay, "vi:disp");
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViAppDisplay) {
            if (cmd_id == 100 || cmd_id == 103) { // GetRelayService / GetIndirectDisplayTransactionService
                reply_sub(DomainObjKind::ViBinder, "vi:binder");
                return kResultSuccess;
            }
            if (cmd_id == 101) { // GetSystemDisplayService
                reply_sub(DomainObjKind::ViSysDisplay, "vi:sys");
                return kResultSuccess;
            }
            if (cmd_id == 102) { // GetManagerDisplayService
                reply_sub(DomainObjKind::ViMgrDisplay, "vi:mgr");
                return kResultSuccess;
            }
            if (cmd_id == 1000) { // ListDisplays
                uint64_t out_va = 0, out_sz = 0;
                uint64_t count = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 0x60 && fastmem_base_) {
                    uint8_t info[0x60]{};
                    std::memcpy(info, "Default", 8);
                    info[0x40] = 1; // has_limited_layers
                    const uint64_t max_layers = 1, w = 1920, h = 1080;
                    std::memcpy(info + 0x48, &max_layers, 8);
                    std::memcpy(info + 0x50, &w, 8);
                    std::memcpy(info + 0x58, &h, 8);
                    std::memcpy(fastmem_base_ + out_va, info, sizeof(info));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(info));
                    count = 1;
                }
                const uint32_t out[2] = {static_cast<uint32_t>(count), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1010 || cmd_id == 1011) { // OpenDisplay / OpenDefaultDisplay -> display_id=1
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1102) { // GetDisplayResolution -> 1280x720 (s64, s64)
                const uint32_t out[4] = {1280u, 0u, 720u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2020) { // OpenLayer -> NativeWindow parcel + u64 size
                uint64_t out_va = 0, out_sz = 0;
                (void)GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint64_t psz = write_native_window_parcel(out_va, out_sz, 1);
                platform::Log("vi: OpenLayer -> binder_id=1 parcel=%llu bytes",
                              static_cast<unsigned long long>(psz));
                const uint32_t out[2] = {static_cast<uint32_t>(psz), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2030) { // CreateStrayLayer -> (u64 layer_id=1, u64 size) + NativeWindow parcel
                uint64_t out_va = 0, out_sz = 0;
                (void)GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint64_t psz = write_native_window_parcel(out_va, out_sz, 1);
                platform::Log("vi: CreateStrayLayer -> layer_id=1 binder_id=1 parcel=%llu bytes",
                              static_cast<unsigned long long>(psz));
                const uint32_t out[4] = {1u, 0u, static_cast<uint32_t>(psz), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2102) { // ConvertScalingMode
                static constexpr uint32_t kMap[5] = {3u, 0u, 1u, 2u, 4u};
                const uint32_t m = args[0] < 5u ? kMap[args[0]] : 1u;
                const uint32_t out[2] = {m, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2460) { // GetIndirectLayerImageRequiredMemoryInfo(s64 w, s64 h) -> (s64 sz, s64 align)
                const uint64_t w = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint64_t h = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t sz = ((w * h * 4ull) + 0x1FFFFull) & ~0x1FFFFull;
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32), 0x1000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 5202) { // GetDisplayVsyncEvent -> copy event handle (signaled at 60 Hz)
                uint32_t ev = vi_vsync_ev_.load(std::memory_order_relaxed);
                if (ev == 0u) {
                    ev = next_event_handle_++;
                    vi_vsync_ev_.store(ev, std::memory_order_release);
                }
                platform::Log("vi: GetDisplayVsyncEvent -> event=0x%x", ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            const uint32_t zero[6]{};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 6, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViSysDisplay || vkind == DomainObjKind::ViMgrDisplay) {
            if (cmd_id == 2010) { // CreateManagedLayer -> u64 layer_id=1
                const uint32_t out[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1200) { const uint32_t out[2] = {0u, 0u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 1202) { const uint32_t out[2] = {100u, 0u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 1203) { const uint32_t out[2] = {1920u, 1080u}; WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain); return kResultSuccess; }
            if (cmd_id == 3000) { // ListDisplayModes
                uint64_t out_va = 0, out_sz = 0;
                uint64_t cnt = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 16 && fastmem_base_) {
                    const uint32_t dm[4] = {1920u, 1080u, 0x42700000u, 0u}; // 1920x1080 @ 60.0f
                    std::memcpy(fastmem_base_ + out_va, dm, sizeof(dm));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(dm));
                    cnt = 1;
                }
                const uint32_t out[2] = {static_cast<uint32_t>(cnt), 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3200) { // GetDisplayMode -> DisplayMode(16B)
                const uint32_t dm[4] = {1920u, 1080u, 0x42700000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, dm, 4, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[4]{};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
            return kResultSuccess;
        }

        if (vkind == DomainObjKind::ViBinder) {
            if (cmd_id == 1) { // AdjustRefcount
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // GetNativeHandle -> BufferQueue wait event
                if (vi_binder_ev_ == 0u) {
                    vi_binder_ev_ = next_event_handle_++;
                    TagEventName(vi_binder_ev_, "vi:binder");
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, vi_binder_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 3) { // TransactParcel / TransactParcelAuto
                const uint32_t txn_id = args[1];
                uint64_t in_va = 0, in_sz = 0, out_va = 0, out_sz = 0;
                const bool have_in = GetCmifSendBuffer(tls, 0, &in_va, &in_sz);
                const bool have_out = GetCmifRecvBuffer(tls, 0, &out_va, &out_sz);
                const uint8_t* pin = (have_in && fastmem_base_) ? (fastmem_base_ + in_va) : nullptr;
                size_t rpos = 0;
                if (pin && in_sz >= 16) {
                    uint32_t data_off = 0;
                    std::memcpy(&data_off, pin + 4, 4);
                    rpos = data_off;
                    // Skip Android InterfaceToken: u32 strict_policy, u32 utf16_len, (len+1)*u16, align4
                    if (rpos + 8 <= in_sz) {
                        uint32_t tlen = 0;
                        std::memcpy(&tlen, pin + rpos + 4, 4);
                        rpos += 8u + static_cast<size_t>(tlen + 1u) * 2u;
                        rpos = (rpos + 3u) & ~3u;
                    }
                }
                auto read_u32 = [&]() -> uint32_t {
                    uint32_t v = 0;
                    if (pin && rpos + 4 <= in_sz) std::memcpy(&v, pin + rpos, 4);
                    rpos += 4;
                    return v;
                };
                auto read_s64 = [&]() -> int64_t {
                    int64_t v = 0;
                    if (pin && rpos + 8 <= in_sz) std::memcpy(&v, pin + rpos, 8);
                    rpos += 8;
                    return v;
                };
                std::vector<uint8_t> pout;
                pout.reserve(512);
                auto write_bytes = [&](const void* src, size_t n) {
                    const size_t aligned = (n + 3u) & ~3u;
                    const size_t old = pout.size();
                    pout.resize(old + aligned, 0u);
                    if (n > 0) std::memcpy(pout.data() + old, src, n);
                };
                auto write_u32 = [&](uint32_t v) { write_bytes(&v, 4); };
                auto write_s64 = [&](int64_t v) { write_bytes(&v, 8); };

                int32_t status = 0; // Status::NoError
                if (txn_id == 1u) { // REQUEST_BUFFER(slot)
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    if (slot_idx >= 0 && slot_idx < 64 && bq_slots_[slot_idx].prealloc) {
                        write_u32(1u);
                        write_s64(0x16C);
                        write_bytes(bq_slots_[slot_idx].raw, 0x16C);
                    } else {
                        write_u32(0u);
                    }
                } else if (txn_id == 2u) { // SET_BUFFER_COUNT
                    bq_buffer_count_ = read_u32();
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 3u) { // DEQUEUE_BUFFER(async, w, h, fmt, usage)
                    (void)read_u32(); // async
                    const uint32_t dw = read_u32();
                    const uint32_t dh = read_u32();
                    (void)read_u32(); // fmt
                    (void)read_u32(); // usage
                    if (dw > 0) bq_w_ = dw;
                    if (dh > 0) bq_h_ = dh;
                    int32_t chosen = -1;
                    for (uint32_t tries = 0; tries < 64u; ++tries) {
                        const uint32_t cand = (bq_next_slot_ + tries) & 63u;
                        if (bq_slots_[cand].prealloc && !bq_slots_[cand].dequeued) {
                            chosen = static_cast<int32_t>(cand);
                            bq_next_slot_ = (cand + 1u) & 63u;
                            break;
                        }
                    }
                    if (chosen < 0) {
                        chosen = static_cast<int32_t>(bq_next_slot_ % 3u);
                        bq_next_slot_ = (bq_next_slot_ + 1u) % 3u;
                    }
                    bq_slots_[chosen].dequeued = true;
                    write_u32(static_cast<uint32_t>(chosen));
                    // Flattened Fence::NoFence() (36 bytes)
                    write_u32(1u);
                    write_s64(36);
                    uint32_t fence[9]{};
                    fence[0] = 0u; // num_fences = 0
                    fence[1] = 0xFFFFFFFFu; fence[3] = 0xFFFFFFFFu;
                    fence[5] = 0xFFFFFFFFu; fence[7] = 0xFFFFFFFFu;
                    write_bytes(fence, sizeof(fence));
                } else if (txn_id == 4u || txn_id == 8u) { // DETACH_BUFFER / CANCEL_BUFFER
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    if (slot_idx >= 0 && slot_idx < 64) bq_slots_[slot_idx].dequeued = false;
                } else if (txn_id == 7u) { // QUEUE_BUFFER(slot, QueueBufferInput)
                    const uint64_t req_ns = platform::NowNs();
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    const int64_t qbi_sz = read_s64();
                    uint32_t swap_iv = 1u;
                    uint32_t qb_transform = 0u;
                    if (pin && qbi_sz >= 84 && rpos + 84 <= in_sz) {
                        std::memcpy(&qb_transform, pin + rpos + 32, 4); // offset of NativeWindowTransform
                        int32_t siv = 1;
                        std::memcpy(&siv, pin + rpos + 44, 4); // offset of swap_interval in QueueBufferInput
                        if (siv >= 1 && siv <= 4) swap_iv = static_cast<uint32_t>(siv);
                    }
                    const uint32_t pres_flags = ((qb_transform & 0x02u) != 0u) ? (1u << 18) : 0u;
                    uint32_t pw = bq_w_, ph = bq_h_;
                    uint64_t pres_rt_va = 0ull;
                    if (slot_idx >= 0 && slot_idx < 64) {
                        bq_slots_[slot_idx].dequeued = false;
                        if (bq_slots_[slot_idx].width > 0) pw = bq_slots_[slot_idx].width;
                        if (bq_slots_[slot_idx].height > 0) ph = bq_slots_[slot_idx].height;
                        pres_rt_va = ResolveNvMapGpuVa(bq_slots_[slot_idx].nvmap_handle, bq_slots_[slot_idx].offset);
                    }
                    if (present_count_ < 10) {
                        platform::Log("vi:binder: QueueBuffer #%llu slot=%d %ux%u swap_iv=%u xform=0x%x rt_va=0x%llx",
                                      static_cast<unsigned long long>(present_count_ + 1), slot_idx, pw, ph,
                                      swap_iv, qb_transform, static_cast<unsigned long long>(pres_rt_va));
                    }
                    SubmitPresentLocked(pres_rt_va, swap_iv, 60u,
                                        (pw & 0xFFFFu) | ((ph & 0xFFFFu) << 16), pres_flags,
                                        (swap_iv << 16) | 60u, req_ns);
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                    const uint32_t qbo[4] = {pw, ph, 0u, 0u};
                    write_bytes(qbo, sizeof(qbo));
                } else if (txn_id == 9u) { // QUERY(what)
                    const int32_t what = static_cast<int32_t>(read_u32());
                    int32_t val = 0;
                    switch (what) {
                    case 0: case 6: val = static_cast<int32_t>(bq_w_); break;
                    case 1: case 7: val = static_cast<int32_t>(bq_h_); break;
                    case 2: val = 1; break; // RGBA8888
                    case 3: val = 2; break; // MinUndequeuedBuffers
                    case 4: val = 1; break; // QueuesToWindowComposer
                    case 5: val = 1; break; // ConcreteType
                    default: val = 0; break;
                    }
                    write_u32(static_cast<uint32_t>(val));
                } else if (txn_id == 10u) { // CONNECT
                    const uint32_t qbo[4] = {bq_w_, bq_h_, 0u, 0u};
                    write_bytes(qbo, sizeof(qbo));
                } else if (txn_id == 11u) { // DISCONNECT
                    for (auto& s : bq_slots_) s.dequeued = false;
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 14u) { // SET_PREALLOCATED_BUFFER(slot, NvGraphicBuffer)
                    const int32_t slot_idx = static_cast<int32_t>(read_u32());
                    const uint32_t is_valid = read_u32();
                    if (slot_idx >= 0 && slot_idx < 64) {
                        bq_slots_[slot_idx] = BqSlot{};
                        if (is_valid != 0u) {
                            const int64_t gbsz = read_s64();
                            if (pin && gbsz >= 0x16C && rpos + 0x16C <= in_sz) {
                                auto& s = bq_slots_[slot_idx];
                                s.prealloc = true;
                                std::memcpy(s.raw, pin + rpos, 0x16C);
                                std::memcpy(&s.width, s.raw + 0x04, 4);
                                std::memcpy(&s.height, s.raw + 0x08, 4);
                                std::memcpy(&s.nvmap_handle, s.raw + 0x74, 4);
                                std::memcpy(&s.offset, s.raw + 0x78, 4);
                                if (s.width > 0) bq_w_ = s.width;
                                if (s.height > 0) bq_h_ = s.height;
                                platform::Log("vi:binder: SetPreallocatedBuffer slot=%d %ux%u nvmap=0x%x ofs=0x%x",
                                              slot_idx, s.width, s.height, s.nvmap_handle, s.offset);
                            }
                        }
                    }
                    if (vi_binder_ev_ && signal_event_fn_) signal_event_fn_(signal_event_ctx_, vi_binder_ev_);
                } else if (txn_id == 17u) { // GET_BUFFER_HISTORY
                    write_u32(0u);
                    write_u32(0u);
                }
                write_u32(static_cast<uint32_t>(status));

                if (have_out && out_sz >= 16 && fastmem_base_) {
                    const uint32_t hdr[4] = {
                        static_cast<uint32_t>(pout.size()), 16u, 0u,
                        static_cast<uint32_t>(16u + pout.size())
                    };
                    std::memcpy(fastmem_base_ + out_va, hdr, 16);
                    const size_t body_n = std::min<size_t>(pout.size(), static_cast<size_t>(out_sz) - 16u);
                    if (body_n > 0) std::memcpy(fastmem_base_ + out_va + 16u, pout.data(), body_n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 16u + body_n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
    return kResultSuccess;
}

} // namespace mariachii::kernel

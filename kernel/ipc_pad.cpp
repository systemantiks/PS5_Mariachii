// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle.h"
#include "gpu/debug_server.h"
#include "memory/guest_memory.h"
#include "gpu/parallel_recorder.h"
#include "kernel/frame_pace.h"
#include "kernel/microkernel.h"
#include "platform/hot_config.h"
#include "ui/config.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <algorithm>
#include <cmath>

namespace mariachii::kernel {
namespace {
class InputLock {
    pthread_mutex_t& lock_;

public:
    explicit InputLock(pthread_mutex_t& m) : lock_(m) { pthread_mutex_lock(&m); }
    ~InputLock() { pthread_mutex_unlock(&lock_); }
};
constexpr uint64_t Ms(uint64_t ns) { return ns / 1000000; }
bool Active(const platform::PadSample& pad) {
    auto stick = [](int n) { return std::abs(n - 128) > 32; };
    return pad.buttons || pad.l2 > 45 || pad.r2 > 45 || pad.touch_count || stick(pad.left_x) || stick(pad.left_y) ||
           stick(pad.right_x) || stick(pad.right_y);
}
} // namespace

void IpcHle::SetQuickPreferences(const ui::sol::Preferences& preferences, bool enabled) {
    InputLock lock(hid_mtx_);
    pad_features_.settings = preferences;
    button_map_ = preferences.map;
    quick_enabled_ = enabled;
    shortcuts_.ReleaseGate();
    last_input_ns_.store(platform::NowNs(), std::memory_order_release);
}

uint32_t IpcHle::FilterShortcuts(platform::PadSample& sample, uint64_t now, bool keyboard) {
    if (!sample.connected) {
        // Disconnect is not a deliberate shortcut release. Require a neutral
        // sample from the next controller before accepting held buttons.
        shortcuts_.ReleaseGate();
        hold_speed_.store(false, std::memory_order_relaxed);
        sample = platform::NeutralPadSample();
        return 0;
    }
    if (pad_features_.ShortcutOwnerChanged(pads_)) shortcuts_.ReleaseGate();
    const auto mask = ui::MariachiiConfig::QuitHotkeyButtonMask(quit_hotkey_);
    auto& settings = pad_features_.settings;
    if (Active(sample)) last_input_ns_.store(now, std::memory_order_relaxed);
    const auto buttons = ui::PadMap::WithTriggers(sample.buttons, sample.l2, sample.r2);
    // In mouse mode the physical click belongs to the pointer. A configured
    // touch overlay moves to the stick pair, preserving the menu chord.
    const unsigned overlay = settings.touch == ui::sol::Touch::Mouse && overlay_hotkey_ == 1u
                                 ? 0u : overlay_hotkey_;
    auto hit = shortcuts_.Poll(Ms(now), buttons, quick_enabled_ ? mask : 0, overlay,
                               quick_enabled_ && settings.hold_speed, keyboard || quick_capture_);
    if (hit.open && !quick_request_.load(std::memory_order_relaxed)) {
        // The shortcut belongs to the first connected pad at this poll,
        // even if another controller connects before the display grant.
        pad_features_.MenuController(pads_);
        quick_request_.store(true, std::memory_order_release);
    }
    hold_speed_.store(hit.accelerated, std::memory_order_relaxed);
#ifndef MARIACHII_HOST_BUILD
    if (hit.cycle_overlay && perf_overlay_) perf_overlay_->CycleMode();
#endif
    // Keep the touch click for pointer input. It must not also become Minus.
    sample.buttons &= ~hit.consume;
    if (hit.consume & 0x100u) sample.l2 = 0;
    if (hit.consume & 0x200u) sample.r2 = 0;
    if (quick_capture_ || keyboard || quick_request_.load(std::memory_order_relaxed)) {
        sample = platform::NeutralPadSample();
    }
    return sample.buttons & ~(settings.touch == ui::sol::Touch::Off ? 0u : ui::PadMap::touch);
}

void IpcHle::QuickCapture(bool pause) {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    bool clear = false;
    {
        InputLock lock(hid_mtx_);
        clear = step_input_.Active();
        SetQuickCaptureLocked(pause);
    }
    // Publish the release before the guest can run another instruction.
    if (clear) UpdateHidSharedMemory(hid_shmem_va_.load(std::memory_order_acquire));
#else
    InputLock lock(hid_mtx_);
    SetQuickCaptureLocked(pause);
#endif
}

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void IpcHle::ApplyStepInput(const ui::sol::StepInput& input) {
    {
        InputLock lock(hid_mtx_);
        if (!quick_capture_ || !kern_ || !kern_->Frozen()) return;
        step_input_ = input;
    }
    // Seed even a neutral selection. A one-frame step can sample HID before
    // the next ticker or Present updates the shared page.
    UpdateHidSharedMemory(hid_shmem_va_.load(std::memory_order_acquire));
}
#endif

bool IpcHle::TryReleaseQuickCapture() {
    if (pthread_mutex_trylock(&hid_mtx_)) return false;
    SetQuickCaptureLocked(false);
    pthread_mutex_unlock(&hid_mtx_);
    return true;
}

void IpcHle::SetQuickCaptureLocked(bool pause) {
    quick_capture_ = pause;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    step_input_ = {};
#endif
    if (!pause) pad_features_.EndMenu();
    quick_request_.store(false, std::memory_order_release);
    hold_speed_.store(false, std::memory_order_relaxed);
    shortcuts_.ReleaseGate();
    pad_features_.Quiet();
    last_input_ns_.store(platform::NowNs(), std::memory_order_release);
}

#ifndef MARIACHII_PUBLIC_BUILD
bool IpcHle::PollLaunchButton(bool& armed, uint32_t mask) {
    InputLock lock(hid_mtx_);
    platform::PadSample samples[platform::kMaxControllers]{};
    bool connected[platform::kMaxControllers]{};
    pads_.Refresh(platform::NowNs());
    pads_.ReadAll(samples, connected);
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        if (!connected[i]) continue;
        const bool down = (samples[i].buttons & mask) != 0;
        if (armed && down) {
            // Consume the launch button until release, just like closing the quick menu.
            pad_features_.MenuController(pads_);
            pad_features_.EndMenu();
            return true;
        }
        armed = !down;
        return false;
    }
    armed = false;
    return false;
}
#endif

ui::sol::Input IpcHle::ReadMenuController(ui::sol::Menu& menu, uint64_t now) {
    InputLock lock(hid_mtx_);
    platform::PadSample samples[platform::kMaxControllers]{};
    bool connected[platform::kMaxControllers]{};
    pads_.Refresh(now);
    pads_.ReadAll(samples, connected);
    pad_features_.Track(pads_, Ms(now));
    const unsigned user = pad_features_.MenuController(pads_);
    if (user == platform::kMaxControllers) {
        menu_sample_ = platform::NeutralPadSample();
        menu.motion_available = false;
        menu.tilt = 0;
        return {.connected = false};
    }
    menu_controller_ = user;
    const auto& s = samples[user];
    menu_sample_ = s;
    auto axis = [](int n) { return std::abs(n - 128) < 24 ? 0.f : (n - 128) / 128.f; };
    pad::Quat q{};
    menu.motion_available = pad_features_.sensor[user] && pad::Motion::ReadOrientation(s, q);
    menu.tilt = pad::Motion::Tilt(s, menu.prefs.neutral);
    return {ui::PadMap::WithTriggers(s.buttons, s.l2, s.r2),
            axis(s.left_x),
            axis(s.left_y),
            axis(s.right_x),
            axis(s.right_y),
            s.connected != 0};
}

bool IpcHle::MenuMotion(ui::sol::Menu& menu, bool test) {
    InputLock lock(hid_mtx_);
    if (!test) return menu.motion_available && pad::Motion::ReadOrientation(menu_sample_, menu.prefs.neutral);
    pad_features_.settings.rumble = menu.prefs.rumble;
    return pad_features_.motors[menu_controller_].Test(Ms(platform::NowNs()), menu.prefs.rumble);
}

void IpcHle::RequestLauncher() {
    QuickCapture(false);
    if (!exit_to_menu_requested_.exchange(true, std::memory_order_acq_rel) && on_exit_requested_)
        on_exit_requested_(on_exit_ctx_);
}

void IpcHle::PollPausedExit() {
    if (!dbg_state_) return;
    bool leave = dbg_state_->req_quit.exchange(false, std::memory_order_acq_rel);
#ifndef MARIACHII_PUBLIC_BUILD
    // Menu ownership suspends TickVsync. Consume the launcher request only
    // at a paused poll, outside any synchronous save or restore operation.
    leave |= dbg_state_->req_return_to_menu.exchange(0u, std::memory_order_acq_rel) != 0u;
#endif
    if (leave) {
        RequestLauncher();
    } else if (dbg_state_->req_soft_restart.exchange(false, std::memory_order_acq_rel)) {
        soft_restart_requested_.store(true, std::memory_order_release);
        if (on_exit_requested_) on_exit_requested_(on_exit_ctx_);
    }
}

void IpcHle::OnGuestPresent() {
    auto left = steps_left_.load(std::memory_order_acquire);
    while (left && !steps_left_.compare_exchange_weak(left, left - 1, std::memory_order_acq_rel)) {}
    if (left == 1) {
        // Stop consumption on the next audio grain. Guest parking can
        // span multiple grains. The menu still waits for the final ack.
        (void)audio_out_.TrySetPlayback(0);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        audio_out_.EndGameAudioCapture();
#endif
        if (kern_ && !kern_->StopRequested() && !vsync_stop_.load(std::memory_order_acquire))
            kern_->RequestPause();
    }
}

bool IpcHle::DisplayGrantReadyLocked() const {
    if (gpu_thread_started_) {
        return display_released_ &&
               display_grant_generation_ == display_generation_.load(std::memory_order_acquire);
    }
    // Restored tickets are already retired. A fresh session may stall before
    // creating its first producer, so there is no local owner to acknowledge.
    // A failed launch or unserved local submission must never take this path.
    return !gpu_start_attempted_ && !gpu_busy_ && !parse_busy_ && gpu_queue_.empty() &&
           frame_phase_ == FramePhase::Idle && !preparing_prefix_ && !pending_prefix_.count &&
           (!recorder_ || (!recorder_->AcceptedPresents() && PresentCount() == gpu_present_done_ &&
                           gpu_present_submitted_ == gpu_present_done_ && gpu_present_snapped_ == gpu_present_done_));
}

bool IpcHle::TakeDisplay() {
    if (!kern_ || !kern_->Frozen() || kern_->StopRequested()) return false;
    // The ticker retries each tick. Never park it waiting for an owner that
    // itself needs a vblank to finish a present.
    if (pthread_mutex_trylock(&gpu_mtx_)) return false;
    if (gpu_stop_ || vsync_stop_.load(std::memory_order_acquire) || kern_->StopRequested()) {
        pthread_mutex_unlock(&gpu_mtx_);
        return false;
    }
    display_requested_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&vsync_cv_);
    const bool ready = DisplayGrantReadyLocked();
    if (!ready) pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
    return ready;
}

void IpcHle::CancelDisplayRequest() {
    // Only for an outstanding acquisition. No menu work has touched the
    // renderer. A late grant belongs to this generation and cannot be reused.
    steps_left_.store(0, std::memory_order_release);
    display_requested_.store(false, std::memory_order_release);
    display_generation_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_cond_broadcast(&gpu_cv_);
}

void IpcHle::ReleaseDisplay(unsigned rate, bool uncapped, unsigned steps) {
    pthread_mutex_lock(&gpu_mtx_);
    const bool owned = !gpu_stop_ && !vsync_stop_.load(std::memory_order_acquire) &&
        kern_ && !kern_->StopRequested() && display_requested_.load(std::memory_order_acquire) &&
        DisplayGrantReadyLocked();
    if (owned) {
        presenting_rate_ = std::clamp(rate, 1u, 16u);
        uncapped_ = uncapped;
        // Do not charge a pause against a frame or carry a future pacing debt.
        last_present_pace_vt_ = pace_last_vsync_tick_ = pace_last_deadline_ns_ = 0;
        last_pres_exit_ns_.store(0, std::memory_order_relaxed);
        pres_prev_done_ns_ = 0;
        if (recorder_) recorder_->SetMenuStep(steps != 0);
        // Sets the physical flip cadence for fast forward and the target frame rate.
        ApplyTargetFrameRate();
    }
    steps_left_.store(owned ? steps : 0, std::memory_order_release);
    display_requested_.store(false, std::memory_order_release);
    display_generation_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_cond_broadcast(&gpu_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::SetTargetFrameRate(unsigned fps) {
    pace_request_fps_.store(frame_pace::Sanitize(fps), std::memory_order_release);
}

void IpcHle::ApplyTargetFrameRate() {
    uint32_t fps = pace_request_fps_.load(std::memory_order_acquire);
    // Developer builds can override the menu remotely. Public builds fold this to 0.
    const uint32_t remote = frame_pace::Sanitize(HOT_PARAM(pace_target_fps));
    if (remote != 0u) fps = remote;
    const uint32_t mult = frame_pace::TickMultiplier(fps);
    const bool fast_forward = presenting_rate_ > 1u;
    bool every_vblank = false;
    if (recorder_ != nullptr) {
        // 120 flips on every vblank where the output runs at 119.88 Hz. On a
        // 59.94 Hz output each frame is still rendered in full, and only the
        // physical copy of a frame the display has no refresh for is left out.
        every_vblank = recorder_->SetHighRefreshOutput(mult > 1u && !fast_forward);
        // Paced frames reach the recorder about one tick apart. Allow for
        // their jitter so every second frame is shown, not a random one.
        const bool halve = mult > 1u && !every_vblank && !fast_forward;
        recorder_->SetFastForward(fast_forward || halve, host_vblank_ns_, halve ? host_vblank_ns_ / 4u : 0u);
        recorder_->SetOffscreenReports(mult > 1u);
    }
    pace_tick_mult_.store(mult, std::memory_order_release);
    if (pace_target_fps_.exchange(fps, std::memory_order_acq_rel) != fps) {
        if (fps == 0u) {
            platform::Log("nx2:vi2: target frame rate off, the game sets its own cadence");
        } else {
            platform::Log("nx2:vi2: target frame rate %u FPS (%u ticks per display period, %s)", fps, mult,
                          mult <= 1u ? "every frame shown"
                          : every_vblank ? "119.88 Hz flips"
                                         : "display shows one frame per refresh");
        }
    }
}

uint8_t* IpcHle::PointerMemory(uint32_t h) const {
    uint64_t va = 0, len = 0;
    if (!h || !fastmem_base_ || !tmem_lookup_fn_ || !tmem_lookup_fn_(tmem_lookup_ctx_, h, &va, &len) ||
        len < pad::Pointer::kTransferSize || va < 0x1000 || (va & 0xfff) ||
        va > memory::kFastmemSize - pad::Pointer::kTransferSize)
        return nullptr;
    return fastmem_base_ + va;
}
} // namespace mariachii::kernel

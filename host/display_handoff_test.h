// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"
#include "kernel/microkernel.h"
#include "kernel/ipc_video.h"
#include "video/host1x_video.h"
#include "state/audio_state.h"
#include "state/gpu_state.h"
#include "state/ipc_state.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unistd.h>

extern "C" {
void mariachii_host_reset_mock_pads(void);
void mariachii_host_set_mock_pad(uint32_t slot, int32_t user_id, int32_t port_type, const void*, bool enabled);
}

namespace mariachii::kernel {

class DisplayHandoffTest {
    static void Require(bool ok, int line) {
        if (ok) return;
        std::fprintf(stderr, "Display handoff test failed at line %d\n", line);
        std::exit(1);
    }

    static bool ContendedPause(Microkernel& kernel) {
        auto& main = *const_cast<cpu::CpuState*>(kernel.parked_[Microkernel::kMaxGuestThreads].state);
        kernel.UnfreezeQuiescentAtBoot();
        unsigned blocked = 0;
        auto probe = [&](pthread_mutex_t* held, auto&& operation) {
            std::mutex lock;
            std::condition_variable cv;
            bool ready = false, returned = false;
            std::thread holder([&] {
                pthread_mutex_lock(held);
                std::unique_lock guard(lock);
                ready = true;
                cv.notify_one();
                if (!cv.wait_for(guard, std::chrono::milliseconds(250), [&] { return returned; })) ++blocked;
                pthread_mutex_unlock(held);
            });
            {
                std::unique_lock guard(lock);
                cv.wait(guard, [&] { return ready; });
            }
            operation();
            {
                std::lock_guard guard(lock);
                returned = true;
                cv.notify_one();
            }
            holder.join();
        };
        // A held producer lock must leave the ticker free to cancel the pause.
        for (auto* held : {&kernel.event_mtx_, &kernel.cv_buckets_[0].mtx, &kernel.core_sched_[0].mtx,
                           &kernel.thread_mtx_, &kernel.pause_mtx_}) {
            kernel.RequestPause();
            probe(held, [&] { Require(!kernel.TryFreeze(main) && !kernel.Frozen(), __LINE__); });
            kernel.ResumeGuest();
        }
        std::fprintf(stderr, "Pause ticker blocked on %u/5 held locks\n", blocked);
        auto& ipc = kernel.Ipc();
        kernel.RequestPause();
        const auto tick = ipc.vsync_ticks_.load();
        probe(&ipc.hid_mtx_, [&] { ipc.TickVsync(); });
        Require(ipc.vsync_ticks_.load() == tick + 1, __LINE__);
        kernel.ResumeGuest();
        // The live ticker still services VI while guest dispatchers park.
        // Stall each owner across TryFreeze *and* the following tick. A
        // deferred tick must leave a due release and its waiter intact.
        constexpr uint32_t sp = IpcHle::kVi2ReleaseSyncpt;
        constexpr uint32_t first = 0x50f00u;
        constexpr uint64_t ro = 0x80024000u, rw = 0x80026000u; // Mapped test stack.
        auto event = [&](unsigned i) -> auto& { return kernel.event_signaled_[first - 0x50000u + i]; };
        ipc.vi_vsync_ev_ = first;
        ipc.nx2_vi2_events_[0] = first + 1;
        ipc.nx2_vi2_vsync_mask_ = 1u;
        ipc.syncpt_notify_ev_ = first + 3;
        ipc.syncpt_rw_va_ = rw;
        ipc.syncpt_count_ = sp + 1;
        ipc.syncpt_ro_va_ = ro;
        auto* bits = reinterpret_cast<uint64_t*>(ipc.fastmem_base_ + rw + 0x100);
        bits[sp / 64] = 1ull << (sp % 64);
        auto decoder = std::make_shared<IpcHle::VdecSession>();
        decoder->event_handle = first + 4;
        decoder->engine.running_ = true; // Ready, no worker racing this fixture.
        Require(ipc.vdec_sessions_.emplace(1, decoder).second, __LINE__);
        const unsigned prior = blocked;
        unsigned advanced = 0;
        for (auto* held : {&kernel.event_mtx_, &ipc.vi2_pace_mtx_, &ipc.vsync_mtx_,
                           &ipc.vdec_sessions_mtx_, &ipc.syncpt_mirror_mtx_, &decoder->engine.mtx_}) {
            const auto before = ipc.vsync_ticks_.load();
            const auto target = ipc.syncpoints_[sp] + 1;
            ipc.vi2_pending_flips_.push_back({before + 1, 1, 0, 0, target});
            ipc.vi2_rel_waiters_[0] = {true, target, first + 2};
            ipc.active_vi2_rel_waiters_ = 1;
            for (unsigned i = 0; i < 5; ++i) event(i) = false;
            kernel.RequestPause();
            probe(held, [&] {
                Require(!kernel.TryFreeze(main) && !kernel.Frozen(), __LINE__);
                ipc.TickVsync();
            });
            if (ipc.vsync_ticks_.load() == before) {
                Require(ipc.vi2_pending_flips_.size() == 1 && ipc.vi2_rel_waiters_[0].active &&
                        ipc.active_vi2_rel_waiters_ == 1 && ipc.syncpoints_[sp] == target - 1, __LINE__);
                for (unsigned i = 0; i < 5; ++i) Require(!event(i), __LINE__);
                ipc.TickVsync();
            } else ++advanced;
            Require(ipc.vsync_ticks_.load() == before + 1 && ipc.vi2_pending_flips_.empty() &&
                    !ipc.vi2_rel_waiters_[0].active && !ipc.active_vi2_rel_waiters_ &&
                    ipc.syncpoints_[sp] == target && ipc.syncpt_mirrored_vals_[sp] == target, __LINE__);
            for (unsigned i = 0; i < 5; ++i) Require(event(i).exchange(false), __LINE__);
            kernel.ResumeGuest();
            ipc.TickVsync();
            Require(event(0) && event(1) && !event(2) && !event(3) && event(4), __LINE__);
        }
        std::fprintf(stderr, "Pause VI ticker blocked=%u/6 advanced=%u/6, release and mirror delivered once\n",
                     blocked - prior, advanced);
        decoder->engine.running_ = false;
        ipc.vdec_sessions_.erase(1);
        ipc.vi_vsync_ev_ = ipc.nx2_vi2_events_[0] = ipc.nx2_vi2_vsync_mask_ = 0;
        ipc.syncpt_ro_va_ = ipc.syncpt_rw_va_ = 0;
        ipc.syncpt_count_ = ipc.syncpt_notify_ev_ = 0;
        Require(blocked == prior && !advanced, __LINE__);
        // Incident sampling precedes the pause deadline check. Use the real
        // audio rings without a competing device draining either channel.
        {
            auto output = std::make_unique<platform::Ps5AudioOut>();
            Require(output->RestoreGuestPcm({1, -1, 2, -2, 3, -3}, {4, -4, 5, -5}), __LINE__);
            const auto& counters = *output;
            uint32_t primary = 19, aux = 23;
            bool available = false;
            probe(&output->ring_mtx_, [&] { available = counters.TryBufferedFrames(primary, aux); });
            const bool intact = primary == 19 && aux == 23;
            Require(counters.TryBufferedFrames(primary, aux) && primary == 3 && aux == 2, __LINE__);
            Require(counters.BufferedFrames() == primary && counters.AuxBufferedFrames() == aux, __LINE__);
            std::fprintf(stderr, "Pause audio counters blocked=%u available=%u intact=%u frames=%u/%u\n",
                         blocked - prior, unsigned(available), unsigned(intact), primary, aux);
            Require(blocked == prior && !available && intact, __LINE__);
        }
        unsigned premature = 0;
        for (const bool frozen : {false, true}) {
            for (auto* held : {&ipc.hid_mtx_, &kernel.pause_mtx_}) {
                if (frozen) Require(kernel.FreezeQuiescentAtBoot(main), __LINE__);
                else kernel.RequestPause();
                ipc.QuickCapture(true);
                ipc.SetPlayback(0);
                ipc.CancelDisplayRequest();
                const auto generation = ipc.display_generation_.load();
                probe(held, [&] {
                    for (unsigned retry = 0; retry < 3; ++retry) {
                        if (kernel.TryAbortPause() || !kernel.Pausing() || kernel.Frozen() != frozen)
                            ++premature;
                    }
                });
                Require(ipc.quick_capture_ && kernel.TryAbortPause(), __LINE__);
                Require(!ipc.quick_capture_ && !kernel.Pausing() && !kernel.Frozen(), __LINE__);
                Require(kernel.TryAbortPause() && !ipc.display_requested_.load() &&
                        generation == ipc.display_generation_.load(), __LINE__);
                if (frozen) kernel.UnfreezeQuiescentAtBoot();
            }
        }
        Require(kernel.FreezeQuiescentAtBoot(main), __LINE__);
        std::fprintf(stderr, "Pause abort blocked=%u premature=%u\n", blocked, premature);
        return !blocked && !premature;
    }

    static bool DelayedAudio(bool cancel) {
        using Output = platform::Ps5AudioOut;
        auto output = std::make_unique<Output>();
        struct Probe {
            std::mutex lock;
            std::condition_variable cv;
            bool returned = false, blocked = false;
            unsigned grains = 0;
        } probe;
        Require(output->Init([](uint32_t frames, void* user) {
            auto& p = *static_cast<Probe*>(user);
            Require(frames == Output::kGrainFrames, __LINE__);
            std::unique_lock guard(p.lock);
            ++p.grains;
            p.cv.notify_all();
            if (p.grains == 1)
                p.blocked = !p.cv.wait_for(guard, std::chrono::milliseconds(250), [&] { return p.returned; });
        }, &probe), __LINE__);
        {
            std::unique_lock guard(probe.lock);
            Require(probe.cv.wait_for(guard, std::chrono::seconds(2), [&] { return probe.grains != 0; }), __LINE__);
        }
        auto request = [&](unsigned speed) { return output->TrySetPlayback(speed); };
        const bool premature = request(0);
        if (cancel) request(1);
        {
            std::lock_guard guard(probe.lock);
            probe.returned = true;
            probe.cv.notify_all();
        }
        if (!cancel) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!request(0)) {
                Require(std::chrono::steady_clock::now() < until, __LINE__);
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            Require(output->TotalFramesOutput() == Output::kGrainFrames, __LINE__);
            request(1);
        }
        {
            std::unique_lock guard(probe.lock);
            Require(probe.cv.wait_for(guard, std::chrono::seconds(2), [&] { return probe.grains >= 2; }), __LINE__);
        }
        output->Shutdown();
        Require(output->TotalFramesOutput() == probe.grains * Output::kGrainFrames, __LINE__);
        std::fprintf(stderr, "Delayed audio cancel=%u blocked=%u premature=%u grains=%u\n",
                     unsigned(cancel), unsigned(probe.blocked), unsigned(premature), probe.grains);
        return !probe.blocked && !premature;
    }

    static bool QueuedAudio(IpcHle& ipc) {
        using namespace state;
        ipc.SetPlayback(0);
        const int16_t main[]{12000, -12000, 30000, -30000, 111, -111};
        const int16_t aux[]{1, -1, 5000, -5000};
        ipc.audio_out_.PushStereoS16(main, 3);
        ipc.audio_out_.PushAuxStereoS16(aux, 2);
        ipc.audio_out_.MenuSound(aux, 2);
        // Also exercise a wrapped, partially consumed service mix queue.
        const auto last = IpcHle::kAudSmxMixFrames - 1;
        ipc.audsmx_mix_r_ = last;
        ipc.audsmx_mix_w_ = 1;
        ipc.audsmx_mix_cnt_ = 2;
        ipc.audsmx_mix_ring_[last * 2] = 234;
        ipc.audsmx_mix_ring_[last * 2 + 1] = -234;
        ipc.audsmx_mix_ring_[0] = 567;
        ipc.audsmx_mix_ring_[1] = -567;
        char path[] = "/tmp/mariachii-pcm-XXXXXX";
        Require(mkdtemp(path) != nullptr, __LINE__);
        const auto file = std::string(path) + "/samples.sol";
        constexpr Identity key{1, 2, 3};
        {
            AudioHidSnapshot snap;
            Archive out;
            Require(ipc.CaptureAudioHidSnapshot(snap) && out.Create(file, key, Preview{1234, 56, {1}}) &&
                    AudioHidState::Transfer(out, snap) && out.Finish(), __LINE__);
        }
        AudioHidSnapshot loaded;
        Preview preview;
        Archive in;
        Require(in.Open(file, key, preview) && AudioHidState::Transfer(in, loaded) && in.Finish(), __LINE__);
        Require(unlink(file.c_str()) == 0 && rmdir(path) == 0, __LINE__);
        auto fresh = std::make_unique<IpcHle>();
        std::vector<uint8_t> ram(0x100000);
        fresh->Init(ram.data(), nullptr);
        fresh->SetPlayback(0);
        fresh->audio_out_.PushStereoS16(aux, 2);
        fresh->audio_out_.PushAuxStereoS16(main, 3);
        loaded.audsmx.queued_pcm.push_back(0);
        Require(!ValidateAudioHidSnapshot(loaded), __LINE__);
        loaded.audsmx.queued_pcm.pop_back();
        const auto size = loaded.main_pcm.size();
        loaded.main_pcm.resize(kMaxDeviceFrames * 2);
        Require(ValidateAudioHidSnapshot(loaded), __LINE__);
        loaded.main_pcm.resize(kMaxDeviceFrames * 2 + 2);
        Require(!ValidateAudioHidSnapshot(loaded), __LINE__);
        loaded.main_pcm.resize(size);
        Require(fresh->RestoreAudioHidSnapshot(loaded), __LINE__);
        Require(fresh->audio_out_.BufferedFrames() == 3 &&
                fresh->audio_out_.AuxBufferedFrames() == 2, __LINE__);
        // Stop the hardware clock so each device pop below is deterministic.
        fresh->audio_out_.Shutdown();
        int16_t next[6]{};
        Require(!fresh->audio_out_.PopMixedGrain(next, 3), __LINE__); // no menu cue
        fresh->SetPlayback(1);
        const size_t count = fresh->audio_out_.PopMixedGrain(next, 3);
        const int16_t expected[]{12001, -12001, 32767, -32768, 111, -111};
        const auto read = fresh->audsmx_mix_r_;
        const auto following = (read + 1) % IpcHle::kAudSmxMixFrames;
        const bool match = count == 3 && !std::memcmp(next, expected, sizeof(next)) &&
            fresh->audsmx_mix_cnt_ == 2 && fresh->audsmx_mix_ring_[read * 2] == 234 &&
            fresh->audsmx_mix_ring_[read * 2 + 1] == -234 &&
            fresh->audsmx_mix_ring_[following * 2] == 567 &&
            fresh->audsmx_mix_ring_[following * 2 + 1] == -567;
        std::fprintf(stderr, "Restored PCM frames=%zu first=%d mixer=%zu match=%u\n",
                     count, next[0], fresh->audsmx_mix_cnt_, unsigned(match));
        fresh->Shutdown();
        return match;
    }

    static void RestoredBeforeFirstSubmit(Microkernel& kernel) {
        auto checkpoint = std::make_unique<state::GpuCheckpointSnapshot>();
        std::vector<uint8_t> ram(0x100000);
        {
            auto source = std::make_unique<IpcHle>();
            auto recorder = std::make_unique<gpu::ParallelRecorder>();
            source->Init(ram.data(), nullptr, nullptr, recorder.get());
            source->present_count_.store(41);
            recorder->SetPresentSurface(0x120000, 1280, 720, false);
            Require(source->CaptureGpuMetadata(*checkpoint, recorder.get(), nullptr), __LINE__);
            source->Shutdown();
        }
        auto fresh = std::make_unique<IpcHle>();
        auto recorder = std::make_unique<gpu::ParallelRecorder>();
        fresh->Init(ram.data(), nullptr, nullptr, recorder.get());
        fresh->SetMicrokernel(&kernel);
        Require(fresh->RestoreGpuMetadata(*checkpoint, recorder.get(), nullptr, nullptr), __LINE__);
        Require(kernel.Frozen() && !fresh->gpu_thread_started_ && fresh->PresentCount() == 41 &&
                fresh->gpu_present_done_ == 41 && recorder->PresentRtVa() == 0x120000, __LINE__);
        // The guest may stall before it submits a single command. The prior
        // guest frame is neither a local display owner nor a new presentation.
        const bool granted = fresh->TakeDisplay();
        std::fprintf(stderr, "Restored before first submit: guest=41 accepted=%llu grant=%u\n",
                     static_cast<unsigned long long>(recorder->AcceptedPresents()), unsigned(granted));
        Require(granted && recorder->AcceptedPresents() == 0, __LINE__);
        fresh->CancelDisplayRequest();
        Require(fresh->TakeDisplay(), __LINE__);
        fresh->ReleaseDisplay(1, false, true);
        Require(fresh->StepPending(), __LINE__);
        fresh->CancelDisplayRequest();
        Require(!fresh->StepPending() && fresh->PresentCount() == 41, __LINE__);
        // A failed startup or an already used recorder cannot borrow the
        // pre-submit path, even with the same restored sequence.
        recorder->accepted_presents_.store(1);
        Require(!fresh->TakeDisplay(), __LINE__);
        fresh->CancelDisplayRequest();
        recorder->accepted_presents_.store(0);
        fresh->gpu_start_attempted_ = true;
        Require(!fresh->TakeDisplay(), __LINE__);
        fresh->ReleaseDisplay(1, false, true);
        Require(!fresh->StepPending(), __LINE__);
        fresh->gpu_start_attempted_ = false;
        // A new local reservation without a producer is not a safe handoff.
        pthread_mutex_lock(&fresh->ipc_mtx_);
        const auto next = fresh->ReservePresentLocked();
        pthread_mutex_unlock(&fresh->ipc_mtx_);
        Require(next == 42 && !fresh->TakeDisplay(), __LINE__);
        fresh->CancelDisplayRequest();
        fresh->SignalStop();
        fresh->EnsureGpuThreadStarted();
        Require(!fresh->gpu_thread_started_ && !fresh->gpu_start_attempted_ && !fresh->TakeDisplay(), __LINE__);
        fresh->SetMicrokernel(nullptr);
        fresh->Shutdown();
    }

    // A target frame rate stays a request until the menu hands the display back.
    static void TargetFrameRate(Microkernel& kernel) {
        auto ipc = std::make_unique<IpcHle>();
        auto recorder = std::make_unique<gpu::ParallelRecorder>();
        std::vector<uint8_t> ram(0x100000);
        ipc->Init(ram.data(), nullptr, nullptr, recorder.get());
        ipc->SetMicrokernel(&kernel);
        const auto handoff = [&](unsigned fps, unsigned speed) {
            ipc->SetTargetFrameRate(fps);
            Require(kernel.Frozen() && ipc->TakeDisplay(), __LINE__);
            ipc->ReleaseDisplay(speed, false);
        };
        ipc->SetTargetFrameRate(120);
        Require(!ipc->TargetFrameRate() && ipc->VsyncTickMultiplier() == 1 && !recorder->accelerated_period_ns_,
                __LINE__);
        // Without a 119.88 Hz output every frame is rendered, one per refresh
        // is shown and the others are reported as they complete.
        handoff(120, 1);
        Require(ipc->TargetFrameRate() == 120 && ipc->VsyncTickMultiplier() == 2 &&
                recorder->accelerated_period_ns_ == ipc->host_vblank_ns_ &&
                recorder->physical_flip_early_ns_ == ipc->host_vblank_ns_ / 4 && recorder->offscreen_reports_,
                __LINE__);
        handoff(30, 1);
        Require(ipc->TargetFrameRate() == 30 && ipc->VsyncTickMultiplier() == 1 &&
                !recorder->accelerated_period_ns_ && !recorder->offscreen_reports_, __LINE__);
        // Fast forward keeps its own display cadence under any target.
        handoff(60, 2);
        Require(ipc->TargetFrameRate() == 60 && ipc->VsyncTickMultiplier() == 1 &&
                recorder->accelerated_period_ns_ == ipc->host_vblank_ns_ && !recorder->physical_flip_early_ns_ &&
                !recorder->offscreen_reports_, __LINE__);
        handoff(45, 1);
        Require(!ipc->TargetFrameRate() && ipc->VsyncTickMultiplier() == 1 && !recorder->accelerated_period_ns_ &&
                !recorder->offscreen_reports_, __LINE__);
        std::fprintf(stderr, "Target frame rate: applied at the display handoff only\n");
        ipc->SetMicrokernel(nullptr);
        ipc->Shutdown();
    }

#ifndef MARIACHII_PUBLIC_BUILD
    static void PausedReturn(Microkernel& kernel) {
        auto debug = std::make_unique<gpu::DebugControlState>();
        auto paused = std::make_unique<IpcHle>();
        std::vector<uint8_t> ram(0x100000);
        unsigned exits = 0;
        paused->Init(ram.data(), nullptr);
        paused->SetMicrokernel(&kernel);
        paused->SetDebugState(debug.get());
        paused->SetUiRuntimeConfig({}, 0, 0, nullptr, 0,
            [](void* p) { ++*static_cast<unsigned*>(p); }, &exits);
        Require(kernel.Frozen() && paused->TakeDisplay(), __LINE__);
        paused->QuickCapture(true);
        const auto tick = paused->vsync_ticks_.load();
        paused->PollPausedExit();
        Require(!exits && !paused->ExitToMenuRequested() && paused->quick_capture_, __LINE__);
        // The paused ticker does not call TickVsync. Service the request
        // at the next idle poll without injecting any menu button.
        for (unsigned i = 0; i < 2; ++i) {
            debug->req_return_to_menu.store(1, std::memory_order_release);
            paused->PollPausedExit();
        }
        std::fprintf(stderr, "Paused return: exits=%u pending=%u\n", exits, debug->req_return_to_menu.load());
        Require(exits == 1 && !debug->req_return_to_menu.load() && paused->ExitToMenuRequested() &&
                !paused->quick_capture_ && !paused->SoftRestartRequested() &&
                paused->vsync_ticks_.load() == tick && kernel.Frozen(), __LINE__);
        paused->ReleaseDisplay(1, false);
        paused->SetMicrokernel(nullptr);
        paused->Shutdown();
    }
#endif

    static bool LatePresent() {
        auto ipc = std::make_unique<IpcHle>();
        auto recorder = std::make_unique<gpu::ParallelRecorder>();
        std::vector<uint8_t> ram(0x100000);
        ipc->Init(ram.data(), nullptr, nullptr, recorder.get());
        recorder->present_thread_running_ = true;
        recorder->present_active_ = true;
        std::mutex lock;
        std::condition_variable cv;
        bool returned = false, premature = false;
        std::thread callback([&] {
            std::unique_lock guard(lock);
            premature = cv.wait_for(guard, std::chrono::milliseconds(120), [&] { return returned; });
            pthread_mutex_lock(&recorder->present_mtx_);
            recorder->present_active_ = false;
            pthread_cond_broadcast(&recorder->present_space_cv_);
            pthread_mutex_unlock(&recorder->present_mtx_);
        });
        ipc->Shutdown();
        {
            std::lock_guard guard(lock);
            returned = true;
            cv.notify_one();
        }
        callback.join();
        recorder->present_thread_running_ = false;
        std::fprintf(stderr, "Shutdown before pending presentation retired=%u\n", unsigned(premature));
        return !premature;
    }

    static bool ControllerOwner(IpcHle& ipc) {
        using ui::sol::Action;
        constexpr uint32_t cross = 0x4000;
        mariachii_host_reset_mock_pads();
        ipc.pads_.Shutdown();
        auto set = [](unsigned player, bool connected, unsigned buttons) {
            auto sample = platform::NeutralPadSample();
            sample.connected = connected;
            sample.buttons = buttons;
            mariachii_host_set_mock_pad(player, 10 + player, platform::kPadPortStandard, &sample, true);
        };
        set(0, true, 0);
        set(1, true, cross);
        ipc.pads_.Init();
        ipc.quit_hotkey_ = 0;
        constexpr uint32_t circle = ui::PadMap::masks[1];
#ifndef MARIACHII_PUBLIC_BUILD
        bool armed = false;
        set(0, true, circle);
        Require(!ipc.PollLaunchButton(armed, circle) && !armed, __LINE__);
        set(0, true, 0);
        Require(!ipc.PollLaunchButton(armed, circle) && armed, __LINE__);
        set(0, true, circle);
        Require(ipc.PollLaunchButton(armed, circle) && !(ipc.PollDualSenseButtons() & circle), __LINE__);
        set(0, true, 0);
        ipc.PollDualSenseButtons();
        set(0, true, circle);
        Require((ipc.PollDualSenseButtons() & circle) != 0, __LINE__);
        armed = false;
        set(0, true, cross);
        Require(!ipc.PollLaunchButton(armed, cross | circle) && !armed, __LINE__);
        set(0, true, 0);
        Require(!ipc.PollLaunchButton(armed, cross | circle) && armed, __LINE__);
        set(0, true, cross);
        Require(ipc.PollLaunchButton(armed, cross | circle) && !(ipc.PollDualSenseButtons() & cross), __LINE__);
        set(0, true, 0);
        ipc.PollDualSenseButtons();
#endif
        auto sample = [&](uint64_t ms) {
            platform::PadSample raw[platform::kMaxControllers]{};
            bool connected[platform::kMaxControllers]{};
            ipc.pads_.ReadAll(raw, connected);
            ipc.pad_features_.Track(ipc.pads_, ms);
            ipc.FilterShortcuts(raw[connected[0] ? 0 : 1], ms * 1000000, false);
        };
        sample(1);
        set(0, true, 6);
        set(1, true, 6);
        sample(20);
        sample(369);
        Require(!ipc.HoldSpeed(), __LINE__);
        set(0, false, 0);
        sample(370);
        const bool inherited = ipc.HoldSpeed();
        set(1, true, 0);
        sample(371);
        set(0, true, ui::PadMap::touch | 0x400u);
        sample(372);
        const bool held_open = ipc.QuickRequested();
        std::fprintf(stderr, "Controller takeover hold=%u open=%u\n", unsigned(inherited), unsigned(held_open));
        ipc.QuickCapture(false);
        set(0, true, 0);
        set(1, true, cross);
        ipc.PollDualSenseButtons();
        set(0, true, ui::PadMap::touch | 0x400u);
        ipc.PollDualSenseButtons();
        Require(ipc.QuickRequested(), __LINE__);
        ipc.QuickCapture(true);
        ui::sol::Menu menu;
        menu.Open(1, 0);
        menu.Change(ui::sol::Page::Quit, 1);
        auto tick = [&](uint64_t ms) { return menu.Tick(ms, ipc.ReadMenuController(menu, ms * 1000000)); };
        set(0, true, 0);
        Require(tick(2) == Action::None, __LINE__);
        set(0, true, cross);
        Require(tick(3) == Action::None && tick(902) == Action::None && menu.QuitProgress() > .99f, __LINE__);
        set(0, false, 0);
        const auto disconnected = tick(903);
        const bool cancelled = disconnected == Action::None && menu.disconnected && menu.QuitProgress() == 0;
        std::fprintf(stderr, "Opener disconnect at 900 ms: quit=%u cancelled=%u\n",
                     unsigned(disconnected == Action::Quit), unsigned(cancelled));
        // The remaining user's held Cross requires a release. Once that user
        // takes over, a lower-numbered reconnect must not steal the hold.
        Require(tick(904) == Action::None && tick(1900) == Action::None, __LINE__);
        set(1, true, 0);
        Require(tick(1901) == Action::None, __LINE__);
        set(1, true, cross);
        Require(tick(1902) == Action::None, __LINE__);
        set(0, true, 0);
        const bool retained = tick(2801) == Action::None && tick(2802) == Action::Quit;
        // The former P2 menu owner is still holding Cross when P1 returns.
        constexpr uint64_t va = 0x2f46870000ull;
        Require(ipc.MapSharedMemory(IpcHle::kHidShmemHandle, va, IpcHle::kHidShmemSize) == 0, __LINE__);
        auto p2 = [&] {
            ipc.UpdateHidSharedMemory(va);
            const auto* ring = ipc.fastmem_base_ + va + 0x9a00 + 0x5000 + 0x28;
            uint64_t head = 0, buttons = 0;
            std::memcpy(&head, ring + 0x10, sizeof(head));
            Require(head < 17, __LINE__);
            std::memcpy(&buttons, ring + 0x30 + head * 0x30, sizeof(buttons));
            return buttons;
        };
        const auto step = p2();
        ipc.QuickCapture(false);
        const auto held = p2();
        set(1, true, 0);
        Require(!p2(), __LINE__);
        set(1, true, cross);
        const auto fresh = p2();
        std::fprintf(stderr, "P2 HID step=%u held=%u fresh=%u\n", unsigned(step), unsigned(held), unsigned(fresh));
        // A keyboard may gain focus while a single frame runs. Neither HID
        // poll route may forward the menu selection to the guest applet.
        auto& applet = ipc.keyboard_;
        auto channel = applet.Create(0, {}, {});
        auto cfg = std::make_shared<std::vector<uint8_t>>(0x4c8);
        (*cfg)[0x3ac] = 4;
        applet.Command(channel, 100, std::make_shared<std::vector<uint8_t>>(0x20), 1);
        applet.Command(channel, 100, cfg, 2);
        applet.Command(channel, 10, {}, 3);
        ui::JardinKeyboard keys;
        Require(applet.Snapshot(keys) && keys.text.empty(), __LINE__);
        ipc.PollDualSenseButtons();
        ipc.QuickCapture(true);
        set(0, true, circle);
        ipc.PollDualSenseButtons();
        set(0, true, 0);
        ipc.UpdateHidSharedMemory(va);
        set(0, true, circle);
        ipc.UpdateHidSharedMemory(va);
        Require(applet.Snapshot(keys), __LINE__);
        const auto leaked = keys.text.size();
        ipc.QuickCapture(false);
        set(0, true, 0);
        ipc.PollDualSenseButtons();
        set(0, true, circle);
        ipc.PollDualSenseButtons();
        Require(applet.Snapshot(keys), __LINE__);
        const bool typing = keys.text.size() == leaked + 1;
        std::fprintf(stderr, "Step keyboard leaked=%zu fresh=%u\n", leaked, unsigned(typing));
        applet.Close(channel);
        applet.Reset();
        ipc.pads_.Shutdown();
        mariachii_host_reset_mock_pads();
        return !inherited && !held_open && cancelled && retained && !step && !held && fresh && !leaked && typing;
    }

    static void ConcurrentPresent(IpcHle& ipc) {
        // Drive both real submission routes up to their queue boundary.
        // The test consumes the work instead of starting a GPU device.
        Require(ipc.stage1_ && !ipc.recorder_ && ipc.gpu_queue_.empty(), __LINE__);
        auto recorder = std::make_unique<gpu::ParallelRecorder>();
        ipc.recorder_ = recorder.get();
        ipc.gpu_thread_started_ = true;
        ipc.SetHeadlessFastPresent(true);
        const auto handle = ipc.AllocHandle(ServiceKind::Nx2Vi2);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        auto await = [&](auto ready) {
            while (!ready()) {
                Require(std::chrono::steady_clock::now() < deadline, __LINE__);
                std::this_thread::yield();
            }
        };
        bool matched = true;
        for (unsigned first : {0u, 1u}) {
            const uint64_t before = ipc.PresentCount();
            ipc.gpu_drain_waiters_.store(1);
            auto submit = [&](unsigned route) {
                if (route == 0) {
                    pthread_mutex_lock(&ipc.ipc_mtx_);
                    ipc.SubmitPresentLocked(0x120000, 1, 30, 31, 10, 0, 1);
                    pthread_mutex_unlock(&ipc.ipc_mtx_);
                } else {
                    constexpr uint64_t tls_va = 0x80030000;
                    auto* tls = reinterpret_cast<uint32_t*>(ipc.fastmem_base_ + tls_va);
                    std::memset(tls, 0, 256);
                    tls[0] = 16u + 229u;
                    tls[1] = 17;
                    tls[2 + 5] = 32;
                    tls[2 + 6] = 11;
                    Require(ipc.SendSyncRequest(handle, tls_va) == 0, __LINE__);
                }
            };
            auto requested = [&](uint64_t count) {
                pthread_mutex_lock(&ipc.ipc_mtx_);
                const bool ready = ipc.PresentCount() == count;
                pthread_mutex_unlock(&ipc.ipc_mtx_);
                return ready;
            };
            std::thread a(submit, first);
            await([&] { return requested(before + 1); });
            std::thread b(submit, 1u - first);
            await([&] { return requested(before + 2); });
            pthread_mutex_lock(&ipc.gpu_mtx_);
            ipc.gpu_drain_waiters_.store(0);
            pthread_cond_broadcast(&ipc.gpu_done_cv_);
            pthread_mutex_unlock(&ipc.gpu_mtx_);
            for (unsigned i = 0; i < 2; ++i) {
                await([&] {
                    pthread_mutex_lock(&ipc.gpu_mtx_);
                    if (ipc.gpu_queue_.empty()) {
                        pthread_mutex_unlock(&ipc.gpu_mtx_);
                        return false;
                    }
                    const auto& item = ipc.gpu_queue_.front();
                    const auto route = item.present_flags - 10u;
                    const auto expected = before + (route == first ? 1 : 2);
                    std::fprintf(stderr, "Concurrent VI route %u: ticket=%llu expected=%llu\n", route,
                                 static_cast<unsigned long long>(item.present_seq),
                                 static_cast<unsigned long long>(expected));
                    matched &= item.is_present && route <= 1 && item.present_shown_size == 31u + route &&
                               item.present_seq == expected && item.present_seq == before + i + 1;
                    ipc.gpu_queue_.pop_front();
                    ipc.gpu_present_snapped_ = ipc.gpu_present_done_ = ipc.gpu_present_submitted_;
                    pthread_cond_broadcast(&ipc.gpu_done_cv_);
                    pthread_mutex_unlock(&ipc.gpu_mtx_);
                    return true;
                });
            }
            a.join();
            b.join();
        }
        ipc.SetHeadlessFastPresent(false);
        // Drive the real VI2 reply with an emulated GPU snapshot. The target
        // changes the hold time but must preserve the guest's release distance.
        constexpr uint64_t tls_va = 0x80030000;
        auto* tls = reinterpret_cast<uint32_t*>(ipc.fastmem_base_ + tls_va);
        Require(ipc.vsync_ticks_.load() && !ipc.uncapped_, __LINE__);
        ipc.vi2_layers_.push_back({0x77u, 0, 0, 0});
        for (const unsigned target : {30u, 60u, 0u}) {
            const unsigned interval = target == 60u ? 2u : 1u;
            ipc.pace_target_fps_.store(target);
            ipc.pace_last_vsync_tick_ = ipc.last_present_pace_vt_ = 0;
            std::memset(tls, 0, 256);
            tls[0] = 16u + 229u;
            tls[1] = 17;
            tls[2] = 0x77u;
            tls[12] = (interval << 16) | 60u;
            const auto issued = ipc.vi2_rel_seq_ + 1u;
            std::thread present([&] { Require(ipc.SendSyncRequest(handle, tls_va) == 0, __LINE__); });
            await([&] {
                pthread_mutex_lock(&ipc.gpu_mtx_);
                const bool ready = !ipc.gpu_queue_.empty();
                if (ready) {
                    ipc.gpu_queue_.pop_front();
                    ipc.gpu_present_snapped_ = ipc.gpu_present_done_ = ipc.gpu_present_submitted_;
                    pthread_cond_broadcast(&ipc.gpu_done_cv_);
                }
                pthread_mutex_unlock(&ipc.gpu_mtx_);
                return ready;
            });
            present.join();
            const auto expected = interval == 1u ? issued - 1u : issued;
            Require(ipc.last_swap_interval_.load() == (target == 30u ? 2u : 1u) &&
                    ipc.vi2_rel_seq_ == issued && tls[5] == (expected ? ~IpcHle::kVi2ReleaseSyncpt : 0u) &&
                    tls[7] == expected, __LINE__);
        }
        ipc.vi2_layers_.pop_back();
        Require(matched && ipc.CloseHandle(handle) == 0, __LINE__);
        ipc.gpu_thread_started_ = false;
        ipc.recorder_ = nullptr;
    }

    static void PointerRouting(IpcHle& ipc) {
        ui::sol::Preferences prefs;
        prefs.touch = ui::sol::Touch::Mouse;
        ipc.SetQuickPreferences(prefs, true);
        ipc.overlay_hotkey_ = 1;
        ipc.quit_hotkey_ = 0;
        constexpr uint32_t touch = ui::PadMap::touch;
        alignas(8) std::array<uint8_t, 0x4000> hid{};
        auto poll = [&](uint64_t ms, uint32_t buttons, uint8_t contacts = 1, bool connected = true) {
            auto sample = platform::NeutralPadSample();
            sample.connected = connected;
            sample.buttons = buttons;
            sample.touch_count = contacts;
            const auto guest = ipc.FilterShortcuts(sample, ms * 1000000, false);
            Require(!(guest & touch), __LINE__);
            ipc.pad_features_.pointer.Update(sample, prefs.touch, ms * 1000000, hid.data(), true, nullptr, guest);
            // Read the latest HID mouse record after the sampling guard.
            uint64_t head = 0;
            uint32_t clicks = 0;
            std::memcpy(&head, hid.data() + 0x3410, sizeof(head));
            Require(head < 17, __LINE__);
            std::memcpy(&clicks, hid.data() + 0x3428 + head * 0x30 + 0x20, sizeof(clicks));
            return clicks;
        };
        Require(poll(1, 0) == 0, __LINE__);
        const auto primary = poll(2, touch);
        const auto secondary = poll(3, touch, 2);
        std::fprintf(stderr, "Mouse click with touch overlay: primary=%u secondary=%u\n", primary, secondary);
        Require(primary == 1 && secondary == 2, __LINE__);
        Require(poll(4, 0) == 0, __LINE__);
        Require(poll(5, touch | 0x400u) == 0 && ipc.QuickRequested(), __LINE__);
        ipc.QuickCapture(false);
        Require(poll(6, touch) == 0 && !ipc.QuickRequested(), __LINE__);
        Require(poll(7, 0) == 0 && poll(8, touch) == 1, __LINE__);
        Require(poll(9, 0, 0, false) == 0, __LINE__);
        Require(poll(10, touch | 0x400u) == 0 && !ipc.QuickRequested(), __LINE__);
        Require(poll(11, 0) == 0, __LINE__);
        ipc.quit_hotkey_ = 1;
        Require(poll(12, touch | 0x400u) == 1 && !ipc.QuickRequested(), __LINE__);
        Require(poll(13, touch | 0x800u) == 0 && ipc.QuickRequested(), __LINE__);
        ipc.QuickCapture(false);
        Require(poll(14, 0) == 0, __LINE__);
        poll(20, 6);
        poll(369, 6);
        Require(!ipc.HoldSpeed(), __LINE__);
        poll(370, 6);
        Require(ipc.HoldSpeed(), __LINE__);
        poll(371, 0);
        Require(!ipc.HoldSpeed(), __LINE__);
    }

    template<class Save>
    static void AppletState(IpcHle& ipc, Save save) {
        using namespace state;
        using Bytes = std::vector<uint8_t>;
        using Kind = IpcHle::DomainObjKind;
        constexpr uint32_t base = 701;
        for (unsigned i = 0; i < 7; ++i) {
            Require(!ipc.domain_obj_used_[base + i], __LINE__);
            ipc.domain_obj_used_[base + i] = true;
            ipc.domain_objs_[base + i] = i == 0 ? Kind::AmLibraryAppletAccessor :
                (i == 2 ? Kind::AmStorageAccessor : Kind::AmStorage);
        }
        auto& ap = ipc.am_applets_[base];
        ap.applet_id = 0x11;
        ap.mode = 1;
        ap.state_changed_ev = ipc.AllocEventHandle();
        ap.pop_out_ev = ipc.AllocEventHandle();
        ap.pop_interactive_ev = ipc.AllocEventHandle();
        ap.unknown170_ev = ipc.AllocEventHandle();
        ap.keyboard = ipc.keyboard_.Create(ap.mode, {}, ui::PadMap::Default(false));
        auto calc = [](uint8_t flags) {
            auto data = std::make_shared<Bytes>(0x4a4);
            (*data)[0] = 10;
            (*data)[8] = 0xa0;
            (*data)[9] = 4;
            (*data)[12] = flags;
            (*data)[0x44] = 8;
            (*data)[0x460] = 1;
            return data;
        };
        auto drain = [](SoftwareKeyboard& kb, const SoftwareKeyboard::Channel& ch) {
            while (kb.Command(ch, 104, {}, 1).storage) {}
        };
        auto reject = [&] {
            std::string error;
            IpcSnapshot copy;
            return !save(error) && error.find("keyboard") != std::string::npos &&
                   !ipc.CaptureIpcSnapshot(copy);
        };
        auto& keyboard = ipc.keyboard_;
        auto& ch = ap.keyboard;
        std::string error;
        Require(save(error), __LINE__); // Empty, not started.
        keyboard.Command(ch, 10, {}, 1);
        keyboard.Command(ch, 103, std::make_shared<Bytes>(Bytes{13, 0, 0, 0, 1}), 2);
        keyboard.Command(ch, 103, calc(0x21), 3);
        const bool pending = reject();
        drain(keyboard, ch);
        keyboard.Command(ch, 103, calc(4), 4);
        drain(keyboard, ch);
        Require(keyboard.Visible(), __LINE__);
        const bool active = reject();
        keyboard.Command(ch, 103, calc(0x80), 5);
        drain(keyboard, ch);
        keyboard.Capture(platform::NeutralPadSample(), 6);
        Require(!keyboard.HasFocus() && save(error), __LINE__);

        auto& storage = ipc.am_storages_;
        storage[base + 1] = std::make_shared<Bytes>(1, 17);
        storage[base + 2] = storage.at(base + 1);
        storage[base + 3] = std::make_shared<Bytes>(1, 17);
        char path[] = "/tmp/mariachii-applets-XXXXXX";
        Require(mkdtemp(path) != nullptr, __LINE__);
        const auto file = std::string(path) + "/ipc.sol";
        constexpr Identity key{1, 2, 3};
        {
            IpcSnapshot snapshot;
            Archive out;
            Require(ipc.CaptureIpcSnapshot(snapshot) && out.Create(file, key, Preview{1, 1, {1}}) &&
                    IpcState::Transfer(out, snapshot) && out.Finish(), __LINE__);
        }
        IpcSnapshot loaded;
        Preview preview;
        Archive in;
        Require(in.Open(file, key, preview) && IpcState::Transfer(in, loaded) && in.Finish(), __LINE__);
        Require(unlink(file.c_str()) == 0 && rmdir(path) == 0, __LINE__);
        auto fresh = std::make_unique<IpcHle>();
        Bytes ram(0x100000);
        fresh->Init(ram.data(), nullptr);
        fresh->SetPlayback(0);
        Require(loaded.am_applets.size() == 1, __LINE__);
        auto& binding = loaded.am_applets.front();
        const auto select = binding.keyboard.select;
        binding.keyboard.select = binding.keyboard.back;
        Require(!fresh->RestoreIpcSnapshot(loaded), __LINE__);
        binding.keyboard.select = select;
        const auto event = binding.pop_interactive_ev;
        binding.pop_interactive_ev = binding.pop_out_ev;
        Require(!fresh->RestoreIpcSnapshot(loaded), __LINE__);
        binding.pop_interactive_ev = event;
        unsigned aliases = 0;
        for (auto& st : loaded.am_storages) {
            if (!st.owner) continue;
            ++aliases;
            const auto id = st.owner;
            st.owner = st.dom_id;
            Require(!fresh->RestoreIpcSnapshot(loaded), __LINE__);
            st.owner = id;
            st.data.push_back(1);
            Require(!fresh->RestoreIpcSnapshot(loaded), __LINE__);
            st.data.clear();
        }
        Require(aliases == 1 && fresh->am_storages_.empty() && fresh->am_applets_.empty(), __LINE__);
        Require(fresh->RestoreIpcSnapshot(loaded), __LINE__);
        auto& restored = fresh->am_storages_;
        restored.at(base + 2)->front() = 42;
        const bool alias = restored.at(base + 1)->front() == 42 && restored.at(base + 3)->front() == 17;
        auto next = [&](IpcHle& owner) {
            auto& kb = owner.keyboard_;
            auto& channel = owner.am_applets_.at(base).keyboard;
            if (!channel || kb.HasFocus()) return false;
            kb.Command(channel, 103, calc(4), 7);
            drain(kb, channel);
            auto sample = platform::NeutralPadSample();
            kb.Capture(sample, 8);
            sample.buttons = 0x4000;
            kb.Capture(sample, 9);
            const auto reply = kb.Command(channel, 104, {}, 10).storage;
            return reply && reply->size() >= 8 && (*reply)[4] == 15; // Changed8V2
        };
        Require(next(ipc), __LINE__);
        const bool reopened = next(*fresh);
        fresh->Shutdown();
        keyboard.Command(ch, 103, calc(0x80), 11);
        drain(keyboard, ch);
        keyboard.Capture(platform::NeutralPadSample(), 12);
        const bool retained_text = reject();
        keyboard.Close(ch);
        ipc.am_applets_.erase(base);
        ipc.domain_obj_used_[base] = false;
        for (auto id : {1u, 3u, 4u, 5u}) storage[base + id] = std::make_shared<Bytes>(4u << 20);
        storage[base + 2] = storage.at(base + 1);
        IpcSnapshot bound;
        Require(ipc.CaptureIpcSnapshot(bound), __LINE__);
        const auto captured = bound.am_storages.size();
        storage[base + 6] = std::make_shared<Bytes>(1);
        error.clear();
        const bool byte_limit = !ipc.CaptureIpcSnapshot(bound) && !save(error) && !error.empty();
        for (unsigned i = 1; i < 7; ++i) {
            storage.erase(base + i);
            ipc.domain_obj_used_[base + i] = false;
        }
        auto free = std::move(ipc.free_event_handles_);
        const auto start = ipc.next_event_handle_;
        ipc.free_event_handles_.clear();
        for (size_t i = 0; i < kMaxIpcFreeEvents; ++i) ipc.free_event_handles_.push_back(ipc.next_event_handle_++);
        Require(ipc.CaptureIpcSnapshot(bound) && bound.free_event_handles == ipc.free_event_handles_, __LINE__);
        ipc.free_event_handles_.push_back(ipc.next_event_handle_++);
        error.clear();
        const bool event_limit = !ipc.CaptureIpcSnapshot(bound) && !save(error) && !error.empty();
        ipc.next_event_handle_ = start;
        ipc.free_event_handles_ = std::move(free);
        std::fprintf(stderr, "Keyboard guards pending=%u active=%u hidden-data=%u resumed=%u alias=%u "
                             "records=%zu byte-limit=%u event-limit=%u\n", unsigned(pending), unsigned(active),
                     unsigned(retained_text), unsigned(reopened), unsigned(alias), captured,
                     unsigned(byte_limit), unsigned(event_limit));
        Require(pending && active && retained_text && reopened && alias && captured == 5 &&
                byte_limit && event_limit, __LINE__);
    }

    // The socket model is plain data with no host socket behind it. A state
    // keeps the whole descriptor table, and one written before section
    // version 5 still loads and leaves the table as a fresh session starts it.
    static void SocketTable() {
        using namespace state;
        using Bytes = std::vector<uint8_t>;
        auto model = [](const IpcHle& ipc, bool used) {
            return ipc.bsd_next_fd_ == (used ? 7 : 1) && ipc.bsd_loopback_mask_ == (used ? 0x48u : 0u) &&
                   ipc.bsd_sock_type_[6] == (used ? 2u : 0u) && ipc.bsd_sock_proto_[6] == (used ? 17u : 0u) &&
                   ipc.bsd_fd_flags_[3] == (used ? 0x800u : 0u) && ipc.bsd_nonblock_[3] == used;
        };
        Bytes ram(0x100000);
        auto ipc = std::make_unique<IpcHle>();
        ipc->Init(ram.data(), nullptr);
        Require(model(*ipc, false), __LINE__);
        ipc->bsd_next_fd_ = 7;
        ipc->bsd_loopback_mask_ = 0x48;
        ipc->bsd_sock_type_[6] = 2;
        ipc->bsd_sock_proto_[6] = 17;
        ipc->bsd_fd_flags_[3] = 0x800;
        ipc->bsd_nonblock_[3] = true;

        char path[] = "/tmp/mariachii-sockets-XXXXXX";
        Require(mkdtemp(path) != nullptr, __LINE__);
        const auto file = std::string(path) + "/ipc.sol";
        constexpr Identity key{1, 2, 3};
        constexpr size_t table = sizeof(IpcSnapshot::bsd_next_fd) + sizeof(IpcSnapshot::bsd_loopback_mask) +
                                 sizeof(IpcSnapshot::bsd_sock_type) + sizeof(IpcSnapshot::bsd_sock_proto) +
                                 sizeof(IpcSnapshot::bsd_fd_flags) + sizeof(IpcSnapshot::bsd_nonblock);
        Preview preview;
        Bytes prefix;
        uint8_t fields[table]{};
        {
            IpcSnapshot snapshot;
            Archive out;
            Require(ipc->CaptureIpcSnapshot(snapshot) && out.Create(file, key, Preview{1, 1, {1}}) &&
                    IpcState::Transfer(out, snapshot) && out.Finish(), __LINE__);
            Archive src;
            Require(src.Open(file, key, preview) && src.BeginSection(kTagIpc, 5) && src.Length() > 16 + table,
                    __LINE__);
            prefix.resize(src.Length() - 16 - table);
            Require(src.Bytes(prefix.data(), prefix.size()) && src.Value(fields) && src.EndSection(kTagIpc) &&
                    src.Finish(), __LINE__);
        }
        // Rebuild the section as either version wrote it, under either header schema.
        constexpr uint64_t previous = 0x229b410e55150cdfull; // The host schema of wire revision 6.
        const auto current = Archive::SchemaVersion();
        Require(current != previous, __LINE__);
        auto load = [&](uint32_t version, uint64_t schema, IpcSnapshot& loaded) {
            {
                Archive dst;
                Require(dst.Create(file, key, preview), __LINE__);
                dst.SetFlags(kSecIpc);
                Require(dst.BeginSection(kTagIpc, version) && dst.Bytes(prefix.data(), prefix.size()) &&
                        (version < 5 || dst.Value(fields)) && dst.EndSection(kTagIpc) && dst.Finish(), __LINE__);
            }
            HeaderV2 header;
            std::fstream io(file, std::ios::binary | std::ios::in | std::ios::out);
            Require(bool(io.read(reinterpret_cast<char*>(&header), sizeof(header))), __LINE__);
            header.schema = schema;
            header.header_crc = Crc32(&header, offsetof(HeaderV2, header_crc));
            Require(bool(io.seekp(0).write(reinterpret_cast<const char*>(&header), sizeof(header))), __LINE__);
            io.close();
            Archive in;
            return in.Open(file, key, preview) && IpcState::Transfer(in, loaded) && in.Finish();
        };
        IpcSnapshot kept, older, bad;
        Require(load(5, current, kept) && load(4, previous, older), __LINE__);
        Require(!load(5, previous, bad) && !load(4, current, bad) && !load(4, previous ^ 1, bad), __LINE__);
        const int32_t past_end = kMaxIpcSocketFd + 1;
        std::memcpy(fields, &past_end, sizeof(past_end));
        Require(!load(5, current, bad), __LINE__);
        Require(unlink(file.c_str()) == 0 && rmdir(path) == 0, __LINE__);

        auto fresh = std::make_unique<IpcHle>();
        fresh->Init(ram.data(), nullptr);
        fresh->SetPlayback(0);
        Require(fresh->RestoreIpcSnapshot(kept) && model(*fresh, true), __LINE__);
        Require(fresh->RestoreIpcSnapshot(older) && model(*fresh, false), __LINE__);
        fresh->Shutdown();
        ipc->Shutdown();
    }

public:
#ifdef MARIACHII_SOL_SESSION_TEST
    static bool MatchesCaptureFormat(const gpu::ParallelRecorder& r) {
        const auto& output = r.rt_pool_[0];
        return output.image && output.image == r.rt_image_ && output.vk_fmt == r.ReadbackFormat() &&
               output.width == r.kRtWidth && output.height == r.kRtHeight && output.samples == 1 &&
               (output.vk_fmt == VK_FORMAT_B8G8R8A8_UNORM || output.vk_fmt == VK_FORMAT_R8G8B8A8_UNORM);
    }

    static void PresentFixture(IpcHle& ipc) {
        // The prerecorded renderer supplies the image separately. The VI
        // producer must still consume the actual step and request the pause.
        pthread_mutex_lock(&ipc.ipc_mtx_);
        ipc.SubmitPresentLocked(0x120000, 1, 60, 0, 0, 0, platform::NowNs());
        pthread_mutex_unlock(&ipc.ipc_mtx_);
    }

    static void HeadlessFrameDone(IpcHle& ipc, uint64_t present, uint64_t now_ns) {
        // The headless renderer has no WSI callback. Use the observed time
        // of its completed readback, never a manufactured duration.
        IpcHle::PresentDoneCb(present, now_ns, 0.0, &ipc);
    }
#endif
    static uint32_t PollShortcut(IpcHle& ipc, bool init = false) {
        if (init) {
            ipc.pads_.Shutdown();
            ipc.pads_.Init();
        }
        platform::PadSample raw[platform::kMaxControllers]{};
        bool connected[platform::kMaxControllers]{};
        const auto now = platform::NowNs();
        ipc.pads_.ReadAll(raw, connected);
        ipc.pad_features_.Track(ipc.pads_, now / 1000000);
        return ipc.FilterShortcuts(raw[0], now, false);
    }

    static uint64_t AudioClock(IpcHle& ipc) { return ipc.audio_out_.TotalFramesOutput(); }
    static uint64_t AudioCredits(IpcHle& ipc) {
        return (uint64_t(ipc.audren_tick_credits_.load()) << 32) | ipc.audren_tick_acc_.load();
    }

    template<class Save>
    static void VideoState(IpcHle& ipc, Save save) {
        std::string error;
        const auto handle = ipc.AllocHandle(ServiceKind::Nx2Video);
        Require(handle != 0, __LINE__);
        auto session = ipc.GetOrCreateVdecSession(handle);
        auto& engine = session->engine;
        engine.ResetSession(0);
        Require(save(error), __LINE__); // Opening the service alone is safe.

        engine.Configure("video/avc", 640, 360, 10);
        engine.Start();
        Require(engine.RegisterOrReleaseBuffer(100, false, 1) == 11, __LINE__);
        error.clear();
        const bool decoder_saved = save(error);
        const bool decoder_rejected = !decoder_saved && error.find("video") != std::string::npos;
        std::fprintf(stderr, "Decoder checkpoint saved=%d fence=%u/%u error=%s\n", decoder_saved,
                     engine.CompletedSyncpt(), engine.HandedSyncpt(), error.c_str());
        // Saving must not consume, flush or complete a guest fence.
        Require(engine.CompletedSyncpt() == 10 && engine.HandedSyncpt() == 11, __LINE__);
        engine.Stop();
        Require(engine.CompletedSyncpt() == 11 && ipc.CloseHandle(handle) == 0, __LINE__);
        session.reset();

        using namespace video;
        const uint32_t fd = ipc.next_nvmap_handle_++;
        const auto channel = ipc.host1x_video_->OpenChannel(Host1xChannelKind::Vic, 31);
        Require(channel != 0, __LINE__);
        ipc.nv_fd_kind_[fd] = IpcHle::NvDevKind::Vic;
        ipc.nv_fd_host1x_ch_[fd] = channel;
        ipc.nv_fd_host1x_sp_[fd] = 31;
        // The compositor worker cannot retire until the decoder signals.
        const uint32_t wait[] = {
            MakeHost1xHeader(Host1xSubmissionMode::SetClass, 0, uint32_t(Host1xClassId::Control) << 6),
            MakeHost1xHeader(Host1xSubmissionMode::Incrementing, 0x4e, 1), 15,
            MakeHost1xHeader(Host1xSubmissionMode::Incrementing, 0x50, 1), 9,
        };
        Require(ipc.host1x_video_->Submit(channel, wait, std::size(wait)), __LINE__);
        error.clear();
        const bool channel_saved = save(error);
        const bool channel_rejected = !channel_saved && error.find("video") != std::string::npos;
        std::fprintf(stderr, "Pending compositor checkpoint saved=%d error=%s\n", channel_saved, error.c_str());
        ipc.host1x_video_->CloseChannel(channel);
        ipc.nv_fd_host1x_ch_.erase(fd);
        ipc.nv_fd_host1x_sp_.erase(fd);
        ipc.nv_fd_kind_.erase(fd);
        error.clear();
        Require(save(error), __LINE__);
        Require(decoder_rejected && channel_rejected, __LINE__);
        AppletState(ipc, save);
        SocketTable();
    }

    static void WaitOutput(IpcHle& ipc, IpcHle::VdecSession& session, uint32_t sp) {
        auto& engine = session.engine;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!engine.TestOutputCount() ||
               __atomic_load_n(&ipc.syncpoints_[session.syncpt], __ATOMIC_ACQUIRE) != sp) {
            Require(std::chrono::steady_clock::now() < deadline, __LINE__);
            std::this_thread::yield();
        }
    }

#ifdef MARIACHII_SOL_VIDEO_TEST
    static void VideoCommand(IpcHle& ipc, uint32_t handle, uint32_t command, uint32_t image = 0) {
        constexpr uint64_t tls_va = 0x80030000;
        auto* tls = reinterpret_cast<uint32_t*>(ipc.fastmem_base_ + tls_va);
        std::memset(tls, 0, 256);
        tls[0] = 16u + command;
        if (command == 311) {
            tls[1] = 1;
            tls[2] = image;
        } else if (command == 314) {
            tls[1] = 5;
            tls[2] = image;
            tls[4] = ~31u;
            tls[6] = 2;
        }
        Require(ipc.SendSyncRequest(handle, tls_va) == 0, __LINE__);
    }

    static video::Nx2VideoEngine& PictureStream(IpcHle& ipc, bool restored, uint64_t target,
                                               uint32_t width, uint32_t height, const char* mime) {
        if (!restored) {
            const auto handle = ipc.AllocHandle(ServiceKind::Nx2Video);
            Require(handle != 0, __LINE__);
            auto session = ipc.GetOrCreateVdecSession(handle);
            session->event_handle.store(ipc.AllocEventHandle());
            ipc.native_mems_.push_back({7, target, uint64_t(256 * height * 3 / 2)});
            auto& img = ipc.decoder_imgs_.emplace_back();
            img.id = 99;
            img.mem_id = 7;
            img.size = ipc.native_mems_.back().size;
            img.pref[1] = 1; // pitch-linear NV12
            img.pref[2] = ((height - 1) << 16) | (width - 1);
            session->engine.Configure(mime, width, height, 20);
            VideoCommand(ipc, handle, 6); // Start also enables submission-ready notifications.
            Require(session->ready_running, __LINE__);
        }
        Require(ipc.vdec_sessions_.size() == 1, __LINE__);
        auto& session = ipc.vdec_sessions_.begin()->second;
        Require(session && session->event_handle.load(), __LINE__);
        return session->engine;
    }

    static void PictureReady(IpcHle& ipc, uint32_t fence) {
        WaitOutput(ipc, *ipc.vdec_sessions_.begin()->second, fence);
    }

    static void AdvancePictureFence(IpcHle& ipc, uint32_t value) {
        using namespace video;
        const auto channel = ipc.host1x_video_->OpenChannel(Host1xChannelKind::Vic, 31);
        Require(channel != 0, __LINE__);
        const uint32_t inc = MakeHost1xHeader(Host1xSubmissionMode::Immediate,
                                             uint32_t(Host1xThiMethod::IncSyncpt), 31);
        Require(ipc.host1x_video_->Submit(channel, &inc, 1), __LINE__);
        ipc.host1x_video_->FlushChannel(channel);
        ipc.host1x_video_->CloseChannel(channel);
        Require(__atomic_load_n(&ipc.syncpoints_[31], __ATOMIC_ACQUIRE) == value, __LINE__);
    }

    static void QueueRelease(IpcHle& ipc, bool stopped) {
        const auto handle = ipc.vdec_sessions_.begin()->first;
        if (stopped) VideoCommand(ipc, handle, 207);
        AdvancePictureFence(ipc, 1);
        VideoCommand(ipc, handle, 314, 99);
        if (stopped) return;
        for (uint32_t i = 0; i < 2; ++i) {
            auto image = ipc.decoder_imgs_.front();
            image.id = 100 + i;
            image.mem_id = 8 + i;
            Require(image.size * 2 <= 0x10000, __LINE__);
            ipc.native_mems_.push_back({image.mem_id, 0x80010000ull + i * image.size, image.size});
            ipc.decoder_imgs_.push_back(image);
            VideoCommand(ipc, handle, 311, image.id);
        }
    }

    static void CheckRelease(IpcHle& ipc, bool stopped, uint32_t base) {
        const auto session = ipc.vdec_sessions_.begin()->second;
        auto& engine = session->engine;
        for (unsigned i = 0; !ipc.TrySetPlayback(0); ++i) {
            Require(i < 1000, __LINE__);
            ::usleep(1000);
        }
        Require(__atomic_load_n(&ipc.syncpoints_[31], __ATOMIC_ACQUIRE) == 1, __LINE__);
        const auto completed = base + uint32_t(stopped);
        Require(__atomic_load_n(&ipc.syncpoints_[session->syncpt], __ATOMIC_ACQUIRE) == completed, __LINE__);
        state::IpcSnapshot snap;
        std::string err;
        Require(ipc.CaptureIpcSnapshot(snap, &err) && snap.decoders.size() == 1, __LINE__);
        auto& d = snap.decoders.front().decoder;
        Require(d.active == !stopped && d.completed == completed && d.handed == base + (stopped ? 1 : 3) &&
                d.available.size() == (stopped ? 1u : 3u), __LINE__);
        for (size_t i = 0; i < d.available.size(); ++i) {
            const auto& f = d.available[i];
            Require(f.id == 99 + i && f.fence_done == stopped && f.release == (i == 0) &&
                    f.syncpt == (i ? 0u : 31u) && f.value == (i ? 0u : 2u), __LINE__);
        }
        auto reject = [&](auto& field, auto value) {
            const auto original = field;
            field = value;
            Require(!state::ValidateIpcSnapshot(snap, &err), __LINE__);
            field = original;
        };
        auto& first = d.available.front();
        reject(first.syncpt, IpcHle::kMaxSyncpoints);
        reject(first.id, 102u);
        reject(first.fence_done, !stopped);
        reject(first.release, false);
        reject(d.handed, d.handed + 1);
        if (!stopped) reject(d.available.back().id, first.id);
        Require(state::ValidateIpcSnapshot(snap, &err), __LINE__);
        // A queued image is serializable. A guest waiting on it is not.
        pthread_mutex_lock(&ipc.vdec_wait_mtx_);
        session->waiters[0].active = true;
        pthread_mutex_unlock(&ipc.vdec_wait_mtx_);
        Require(!ipc.CaptureQuiescentVideo(nullptr), __LINE__);
        pthread_mutex_lock(&ipc.vdec_wait_mtx_);
        session->waiters[0].active = false;
        pthread_mutex_unlock(&ipc.vdec_wait_mtx_);
        engine.NotifySyncptWaiter();
        Require(!engine.CaptureQuiescent(), __LINE__);
        pthread_mutex_lock(&engine.mtx_);
        engine.syncpt_waiter_pending_ = false;
        pthread_mutex_unlock(&engine.mtx_);
        Require(ipc.CaptureQuiescentVideo(nullptr), __LINE__);
    }

    static void ConsumeRelease(IpcHle& ipc, bool stopped, uint32_t base, const std::vector<uint8_t>& packet,
                               uint64_t pts, uint64_t submission, const uint8_t* pixels, size_t bytes) {
        const auto& [handle, session] = *ipc.vdec_sessions_.begin();
        auto& engine = session->engine;
        // One decoder per child. Observe the installed wait, including the actual
        // syncpoint on return, so the wait's internal timeout cannot satisfy us.
        struct Probe {
            video::Nx2VideoEngine::WaitFenceFn wait;
            std::atomic<unsigned> entered{0}, returned{0};
            uint32_t observed = 0;
        };
        static Probe probe{};
        probe.wait = engine.wait_fence_fn_;
        Require(probe.wait != nullptr && !probe.entered.load(), __LINE__);
        engine.SetWaitFenceFn([](uint32_t sp, uint32_t value, void* ctx) {
            auto& owner = *static_cast<IpcHle::VdecSession*>(ctx)->owner;
            Require(sp == 31 && value == 2, __LINE__);
            ++probe.entered;
            if (!probe.wait(sp, value, ctx)) return false;
            probe.observed = __atomic_load_n(&owner.syncpoints_[31], __ATOMIC_ACQUIRE);
            ++probe.returned;
            return true;
        });
        if (stopped) VideoCommand(ipc, handle, 6);
        std::vector<uint8_t> before(pixels, pixels + bytes);
        ipc.SetPlayback(1);
        uint64_t id = 0;
        Require(engine.SubmitInput(packet.data(), packet.size(), pts, false, &id) && id == submission, __LINE__);
        for (unsigned i = 0; !probe.entered.load(); ++i) {
            Require(i < 2000, __LINE__);
            ::usleep(1000);
        }
        // A release may span a menu pause or a slow GPU submission. Let the
        // first wait interval expire without signaling permission to write.
        ::usleep(stopped ? 2000 : 135000);
        Require(!probe.returned.load() && !engine.TryQuiescent() && !engine.CaptureQuiescent() &&
                !engine.TestOutputCount() && engine.CompletedSyncpt() == base + uint32_t(stopped), __LINE__);
        pthread_mutex_lock(&ipc.vdec_write_mtx_);
        const bool intact = !std::memcmp(before.data(), pixels, bytes);
        pthread_mutex_unlock(&ipc.vdec_write_mtx_);
        Require(intact, __LINE__);
        if (!stopped) {
            Require(probe.entered > 1, __LINE__);
            for (unsigned i = 0; !ipc.TrySetPlayback(0); ++i) {
                Require(i < 500, __LINE__);
                ::usleep(1000);
            }
            Require(engine.TryQuiescent() && !probe.returned && !engine.TestOutputCount(), __LINE__);
        }
        AdvancePictureFence(ipc, 2);
        if (!stopped) {
            ::usleep(15000);
            Require(!probe.returned && !engine.TestOutputCount(), __LINE__);
            ipc.SetPlayback(1);
        }
        PictureReady(ipc, base + 1);
        Require(probe.entered >= 1 && probe.returned == 1 && probe.observed == 2, __LINE__);
        Require(engine.CompletedSyncpt() == base + 1 && engine.HandedSyncpt() == base + (stopped ? 1 : 3),
                __LINE__);
        pthread_mutex_lock(&engine.mtx_);
        engine.SetWaitFenceFn(probe.wait);
        Require(engine.release_fences_.empty() && engine.free_imgs_.size() == (stopped ? 0u : 2u), __LINE__);
        if (!stopped) Require(engine.free_imgs_[0].id == 100 && engine.free_imgs_[1].id == 101, __LINE__);
        pthread_mutex_unlock(&engine.mtx_);
        std::fprintf(stderr, "Video %s release waited for VIC 31=2 once, intact before signal, completion %u/%u\n",
                     stopped ? "stopped" : "active", engine.CompletedSyncpt(), engine.HandedSyncpt());
    }

    static bool HeldPicture(video::Nx2VideoEngine& engine, const std::vector<uint8_t>& bytes, uint64_t pts) {
        pthread_mutex_lock(&engine.mtx_);
        const bool held = engine.inputs_.size() == video::Nx2VideoEngine::kMaxQueuedInputs &&
                          engine.held_input_ && engine.held_input_->pts_us == pts &&
                          engine.held_input_->data == bytes;
        pthread_mutex_unlock(&engine.mtx_);
        return held;
    }

    static void InterruptPicture(const video::VdecCheckpoint& saved) {
        video::VideoTimeline clock;
        clock.Pause();
        video::Nx2VideoEngine engine;
        engine.SetTimeline(&clock);
        struct Probe {
            video::Nx2VideoEngine& decoder;
            mutable bool interrupted = false;
            unsigned callbacks = 0;
        } probe{engine};
        engine.Init(nullptr, nullptr, [](uint32_t, bool, void* ctx) {
            ++static_cast<Probe*>(ctx)->callbacks;
        }, &probe);
        auto cancel = [](const void* ctx) {
            const auto& p = *static_cast<const Probe*>(ctx);
            if (p.decoder.history_.size() == 3) p.interrupted = true;
            return p.interrupted;
        };
        Require(!engine.RestoreQuiescent(saved, cancel, &probe), __LINE__);
        engine.Shutdown();
        Require(probe.interrupted && !probe.callbacks && !engine.TestOutputCount(), __LINE__);
        Require(clock.Reserve(video::VdecCheckpoint::kMaxHistoryBytes), __LINE__);
        clock.Release(video::VdecCheckpoint::kMaxHistoryBytes);
        std::fprintf(stderr, "Video canceled after three packets, silent, full history budget returned\n");
    }

    static bool PictureBoundaries(Microkernel& kernel, const std::vector<uint8_t>& first) {
        auto& ipc = kernel.Ipc();
        const auto handle = ipc.vdec_sessions_.begin()->first;
        const auto session = ipc.vdec_sessions_.at(handle);
        auto& engine = session->engine;
        // A busy video owner must not defer the pause request to the audio device.
        pthread_mutex_lock(&ipc.vdec_sessions_mtx_);
        const bool waiting = !ipc.TrySetPlayback(0);
        const bool requested = !(ipc.audio_out_.requested_playback_.load() & 255u);
        ::usleep(20000);
        const auto clock = AudioClock(ipc);
        const auto pts = ipc.video_time_->Now();
        ::usleep(20000);
        const bool joint = waiting && requested && AudioClock(ipc) == clock && ipc.video_time_->Now() == pts;
        pthread_mutex_unlock(&ipc.vdec_sessions_mtx_);
        auto pause = [&] {
            for (unsigned i = 0; !ipc.TrySetPlayback(0); ++i) {
                Require(i < 1000, __LINE__);
                ::usleep(1000);
            }
        };
        pause();
        // No ticker or worker can mask a missing event in the restored service.
        auto& event = kernel.event_signaled_[session->event_handle.load() - 0x50000u];
        event = false;
        VideoCommand(ipc, handle, 3);
        const bool signaled = event.exchange(false);
        state::IpcSnapshot snap;
        std::string err;
        Require(ipc.CaptureIpcSnapshot(snap, &err) && snap.decoders.size() == 1, __LINE__);
        const auto& saved = snap.decoders[0].decoder;
        Require(saved.active && !saved.prefix.empty() && saved.pending.empty(), __LINE__);
        InterruptPicture(saved);
        const auto second = ipc.AllocHandle(ServiceKind::Nx2Video);
        auto other = ipc.GetOrCreateVdecSession(second);
        Require(other->engine.RestoreQuiescent(saved), __LINE__);
        // Two valid individual checkpoints. The last byte exceeds their shared budget.
        size_t room = video::VdecCheckpoint::kMaxHistoryBytes / 2;
        for (const auto& packet : saved.prefix) room -= packet.data.size();
        std::vector<uint8_t> opaque(room, 1);
        for (auto* owner : {&engine, &other->engine})
            Require(owner->SubmitInput(opaque.data(), room, 1, false, nullptr), __LINE__);
        Require(ipc.CaptureQuiescentVideo(nullptr), __LINE__);
        Require(engine.SubmitInput(opaque.data(), 1, 2, false, nullptr), __LINE__);
        state::IpcSnapshot excess;
        const bool refused = !ipc.CaptureQuiescentVideo(nullptr);
        const bool bounded = !ipc.CaptureQuiescentVideo(&excess) && excess.decoders.empty();
        // The service always records the release dependency, even after Stop.
        // No guest waiter or write is in flight in either case.
        VideoCommand(ipc, handle, 314, 99);
        Require(engine.HandedSyncpt() == saved.completed + 1 &&
                engine.CompletedSyncpt() == saved.completed, __LINE__);
        const bool active_fence = engine.CaptureQuiescent();
        engine.UnregisterBuffer(99);
        // Discard synthetic pending bytes before either worker resumes.
        other->engine.Stop();
        VideoCommand(ipc, second, 314, 99);
        Require(other->engine.HandedSyncpt() == saved.completed + 1 &&
                other->engine.CompletedSyncpt() == saved.completed + 1, __LINE__);
        const bool stopped_fence = other->engine.CaptureQuiescent();
        std::fprintf(stderr, "Video release TIPC 314 stopped=%d active=%d\n", stopped_fence, active_fence);
        other->engine.UnregisterBuffer(99);
        Require(other->engine.CaptureQuiescent(), __LINE__);
        Require(ipc.CloseHandle(second) == 0, __LINE__);
        VideoCommand(ipc, handle, 115); // Finalize invalidates earlier references.
        VideoCommand(ipc, handle, 6);
        Require(engine.SubmitInput(first.data(), first.size(), 450000, false, nullptr), __LINE__);
        ipc.SetPlayback(1);
        for (unsigned i = 0; engine.DecodedFrames() == saved.decoded || AudioClock(ipc) == clock; ++i) {
            Require(i < 2000, __LINE__);
            ::usleep(1000);
        }
        pause();
        video::VdecCheckpoint after;
        const bool invalidated = !engine.CaptureQuiescent(&after) || after.prefix.size() == 1;
        Require(ipc.CloseHandle(handle) == 0 && ipc.vdec_sessions_.empty(), __LINE__);
        kernel.RequestStop();
        const bool canceled = !ipc.RestoreIpcSnapshot(snap, &err) && ipc.vdec_sessions_.empty();
        std::fprintf(stderr, "Video boundaries event=%d joint=%d budget=%d copied-none=%d "
                             "finalized=%d canceled=%d\n",
                     signaled, joint, refused, bounded, invalidated, canceled);
        return signaled && joint && refused && bounded && stopped_fence && active_fence && invalidated && canceled;
    }
#endif

    // Stop retains unread video output. A restored guest must still see the
    // same EOS buffer, then be able to resume decoding on the same service.
    static void PrepareVideo(IpcHle& ipc) {
        const auto handle = ipc.AllocHandle(ServiceKind::Nx2Video);
        Require(handle != 0, __LINE__);
        auto session = ipc.GetOrCreateVdecSession(handle);
        session->event_handle.store(ipc.AllocEventHandle());
        auto& engine = session->engine;
        engine.Configure("video/avc", 640, 360, 10);
        engine.Start();
        Require(engine.RegisterOrReleaseBuffer(100, false, 1) == 11, __LINE__);
        uint64_t id = 0;
        Require(engine.SubmitInput(nullptr, 0, 7654321, true, &id) && id == 1, __LINE__);
        WaitOutput(ipc, *session, 11);
        engine.Stop();
        Require(engine.RegisterOrReleaseBuffer(100, true, 2) == 12, __LINE__);
        Require(engine.TestFreeImgCount() == 1, __LINE__);

        const uint32_t fd = ipc.next_nvmap_handle_++;
        const auto channel = ipc.host1x_video_->OpenChannel(video::Host1xChannelKind::Vic, 31);
        Require(channel != 0, __LINE__);
        ipc.nv_fd_kind_[fd] = IpcHle::NvDevKind::Vic;
        ipc.nv_fd_host1x_ch_[fd] = channel;
        ipc.nv_fd_host1x_sp_[fd] = 31;
    }

    static void VerifyVideo(IpcHle& ipc) {
        using namespace video;
        Require(ipc.vdec_sessions_.size() == 1, __LINE__);
        const auto [handle, session] = *ipc.vdec_sessions_.begin();
        Require(session && session->event_handle.load() != 0, __LINE__);
        Require(ipc.GetOrCreateVdecSession(handle).get() == session.get(), __LINE__);
        auto& engine = session->engine;
        Require(engine.CompletedSyncpt() == 12 && engine.HandedSyncpt() == 12, __LINE__);
        Require(engine.TestFreeImgCount() == 1, __LINE__);
        VdecOutputInfo info{};
        Require(engine.GetOutputInfo(&info) && info.end && info.image == 100 &&
                info.pts_us == 7654321 && info.width == 640 && info.height == 360, __LINE__);
        Require(!engine.GetOutputInfo(&info), __LINE__);
        engine.Start();
        uint64_t id = 0;
        Require(engine.SubmitInput(nullptr, 0, 8000000, true, &id) && id == 2, __LINE__);
        WaitOutput(ipc, *session, 12);
        Require(engine.GetOutputInfo(&info) && info.end && info.image == 100 &&
                info.pts_us == 8000000 && info.width == 640 && info.height == 360, __LINE__);
        engine.Stop();
        Require(ipc.CloseHandle(handle) == 0, __LINE__);

        Require(ipc.nv_fd_host1x_ch_.size() == 1, __LINE__);
        const auto [fd, channel] = *ipc.nv_fd_host1x_ch_.begin();
        Require(ipc.nv_fd_kind_[fd] == IpcHle::NvDevKind::Vic && ipc.nv_fd_host1x_sp_[fd] == 31, __LINE__);
        const auto before = __atomic_load_n(&ipc.syncpoints_[31], __ATOMIC_ACQUIRE);
        const uint32_t inc = MakeHost1xHeader(Host1xSubmissionMode::Immediate,
                                             uint32_t(Host1xThiMethod::IncSyncpt), 31);
        Require(ipc.host1x_video_->Submit(channel, &inc, 1), __LINE__);
        ipc.host1x_video_->FlushChannel(channel);
        Require(__atomic_load_n(&ipc.syncpoints_[31], __ATOMIC_ACQUIRE) == before + 1, __LINE__);
        ipc.host1x_video_->CloseChannel(channel);
        ipc.nv_fd_host1x_ch_.erase(fd);
        ipc.nv_fd_host1x_sp_.erase(fd);
        ipc.nv_fd_kind_.erase(fd);
        std::fprintf(stderr, "Restored video EOS 7654321/8000000, submission 1/2, VIC +1\n");
    }

    static void Run(Microkernel& kernel) {
        auto& ipc = kernel.Ipc();
        Require(kernel.Frozen() && !ipc.gpu_thread_started_, __LINE__);
        const bool bounded = ContendedPause(kernel);
        RestoredBeforeFirstSubmit(kernel);
        TargetFrameRate(kernel);
#ifndef MARIACHII_PUBLIC_BUILD
        PausedReturn(kernel);
#endif
        Require(ipc.TakeDisplay(), __LINE__);
        ipc.ReleaseDisplay(1, false);
        // Denied ownership, then a delayed acknowledgment racing a cancel.
        // Deliberately retain the producer lock through cancellation.
        ipc.gpu_thread_started_ = true;
        for (unsigned i = 0; i < 100; ++i) Require(!ipc.TakeDisplay(), __LINE__);
        pthread_mutex_lock(&ipc.gpu_mtx_);
        ipc.display_released_ = true;
        ipc.display_grant_generation_ = ipc.display_generation_.load();
        Require(!ipc.TakeDisplay(), __LINE__);
        ipc.CancelDisplayRequest();
        Require(!ipc.display_requested_.load(), __LINE__);
        pthread_mutex_unlock(&ipc.gpu_mtx_);
        Require(!ipc.TakeDisplay(), __LINE__); // stale grant
        ipc.display_released_ = false;
        ipc.gpu_thread_started_ = false;
        ConcurrentPresent(ipc);
        PointerRouting(ipc);
        const bool present = LatePresent();
        const bool queues = QueuedAudio(ipc);
        const bool owner = ControllerOwner(ipc);
        const bool audio = DelayedAudio(false);
        const bool cancelled = DelayedAudio(true);

        // Run the real idle producer. Start with a waiting request and
        // reacquire immediately after each release, including step requests.
        ipc.EnsureGpuThreadStarted();
        Require(ipc.gpu_thread_started_, __LINE__);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (unsigned i = 0; i < 100; ++i) {
            while (!ipc.TakeDisplay()) {
                Require(std::chrono::steady_clock::now() < deadline, __LINE__);
                std::this_thread::yield();
            }
            const bool step = (i & 1u) != 0;
            ipc.ReleaseDisplay(1, false, step);
            Require(ipc.StepPending() == step, __LINE__);
            if (step) {
                if (i & 2u) ipc.OnGuestPresent();
                else ipc.CancelDisplayRequest();
                Require(!ipc.StepPending(), __LINE__);
            }
        }
        Require(!ipc.display_requested_.load() && !ipc.QuickRequested(), __LINE__);
        // Quit after releasing for a step but before its first guest present.
        while (!ipc.TakeDisplay()) {
            Require(std::chrono::steady_clock::now() < deadline, __LINE__);
            std::this_thread::yield();
        }
        ipc.ReleaseDisplay(1, false, true);
        Require(ipc.StepPending(), __LINE__);
        ipc.SignalStop();
        Require(!ipc.TakeDisplay(), __LINE__);
        std::fprintf(stderr, "After stop: step=%u request=%u\n",
                     unsigned(ipc.StepPending()), unsigned(ipc.display_requested_.load()));
        Require(!ipc.StepPending() && !ipc.display_requested_.load(), __LINE__);
        ipc.ReleaseDisplay(1, false, true);
        Require(!ipc.StepPending(), __LINE__);
        // A pending ticker retry after shutdown must not unfreeze the guest.
        kernel.RequestStop();
        Require(kernel.TryAbortPause() && kernel.StopRequested() && kernel.Frozen(), __LINE__);
        Require(bounded && owner && audio && cancelled && queues && present, __LINE__);
        std::fprintf(stderr, "Display handoff: 100 release cycles, stale grant, step and quit passed\n");
    }
};
} // namespace mariachii::kernel

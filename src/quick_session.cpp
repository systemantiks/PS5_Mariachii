// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/quick_session.h"
#ifndef MARIACHII_PUBLIC_BUILD
#include "gpu/debug_server.h"
#endif
#include "gpu/parallel_recorder.h"
#include "kernel/microkernel.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "ui/memories.h"
#include "ui/menu_sounds.h"
#include "ui/perf_overlay.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <unistd.h>

namespace mariachii {
using namespace ui::sol;
namespace {
uint64_t WallMs() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return uint64_t(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}
uint64_t StorageKey(uint64_t id, const std::string& path) {
    if (id) return id;
    uint64_t key = 14695981039346656037ull;
    for (unsigned char byte : path) key = (key ^ byte) * 1099511628211ull;
    return key | (1ull << 63);
}
} // namespace

bool PrepareQuickStorage(kernel::IpcHle& ipc, const ui::MariachiiConfig& cfg) {
#ifdef MARIACHII_PUBLIC_BUILD
    (void)ipc;
    (void)cfg;
    return true;
#else
    if (!cfg.profile_ready || cfg.profile >= ui::MariachiiConfig::kPlayers) return false;
    if (!cfg.profile) return true;
    const auto player = cfg.ProfileRoot();
    struct stat st{};
    if (platform::StatNoFollow((player + "/.sol-disposable").c_str(), &st) != 0)
        return errno == ENOENT;
    if (!DisposableRestoreProfile(cfg.data_root, cfg.profile)) return false;
    const auto sd = player + "/sdmc";
    if (::mkdir(sd.c_str(), 0700) != 0 && errno != EEXIST) return false;
    if (platform::StatNoFollow(sd.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    ipc.SetSdmcDir(sd.c_str());
    return sd == ipc.SdmcDir();
#endif
}

QuickSession::QuickSession(kernel::Microkernel& kernel, cpu::CpuState& main, gpu::ParallelRecorder& recorder,
                           ui::UiRenderer& renderer, ui::PerfOverlay& overlay, const ui::MariachiiConfig& cfg,
                           const std::string& title, const std::string& path)
    : kernel_(kernel), ipc_(kernel.Ipc()), main_(main), recorder_(recorder), renderer_(renderer), overlay_(overlay),
      title_(title), data_root_(cfg.data_root), profile_(cfg.profile_ready ? cfg.profile : 0),
      volume_(std::min(100u, cfg.sound_volume)),
      storage_key_(StorageKey(kernel.ProgramId(), path)) {
    menu_.chord = ui::MariachiiConfig::QuitHotkeyButtonMask(cfg.quit_hotkey);
    menu_.touch_click_overlay = cfg.overlay_hotkey == 1;
    if (cfg.quit_hotkey) menu_.shortcut = ui::MariachiiConfig::QuitHotkeyName(cfg.quit_hotkey);
    menu_.profile = cfg.buttons;
    menu_.prefs.sounds = cfg.sounds;
    ui::PlayDiary diary;
    if (diary.Load(cfg.DiaryPath().c_str())) menu_.earned = ui::Memories::Earned(diary.Playtime());
    for (int i = 0; i < 3; ++i)
        if (cfg.finishes[i] < 8) menu_.prefs.finish[i] = int(cfg.finishes[i]);
    store_.Open(cfg.ProfileRoot(), storage_key_, menu_);
    ipc_.SetQuickPreferences(menu_.prefs, true);
    started_ = platform::NowNs();
}

void QuickSession::SetStateBackend(StateBackend backend) {
    backend_ = backend;
    menu_.states_available = backend_.Valid();
    RefreshSlots();
}

bool QuickSession::RestorePermitted() const {
    if (store_.Directory().empty() || !DisposableRestoreProfile(data_root_, profile_)) return false;
    // Installing a marker after boot cannot turn a shared mount into a disposable one.
    const auto sd = data_root_ + "/profiles/" + std::to_string(profile_) + "/sdmc";
    struct stat st{};
    return sd == ipc_.SdmcDir() && platform::StatNoFollow(sd.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void QuickSession::RefreshSlots() {
    menu_.restore_allowed = deferred_source_.empty() && RestorePermitted();
    if (menu_.states_available) {
        store_.SyncSlots(menu_, storage_key_, backend_.expected_schema, nullptr, nullptr, backend_.identity,
                         backend_.expected_flags);
    } else {
        menu_.slots = {};
        menu_.resume = {};
    }
}

bool QuickSession::ConsumePendingRestore(bool requested, std::string& out_path, bool& rejected) {
    rejected = false;
    if (store_.Directory().empty() || !ClaimQuickRestore(store_, requested, out_path, rejected)) return false;
    if (backend_.Valid() && RestorePermitted()) {
        restore_picture_ = {recorder_.AcceptedPresents()};
        return true;
    }
    (void)store_.FinishPendingLoad(out_path, false);
    rejected = true;
    out_path.clear();
    return false;
}

bool QuickSession::FinishPendingRestore(const std::string& path, bool success, uint64_t restored_game_ms) {
    if (!success) return FinalizeSource(path, false);
    played_ = restored_game_ms;
    started_ = platform::NowNs();
    restore_picture_.started = started_;
    restore_started_ = true;
    // A numbered Load also needs its source protected until a new picture.
    deferred_source_ = path;
    menu_.restore_allowed = false;
    return true;
}

bool QuickSession::FinalizeSource(const std::string& path, bool success) {
    const bool finished = store_.FinishPendingLoad(path, success);
    RefreshSlots();
    if (success) {
        handoff_warning_ = !finished;
        if (!finished)
            handoff_message_ = "Restored. Check storage before the next load.";
        else if (path == store_.ResumePath() || path == store_.Directory() + "/pending_resume.sol")
            handoff_message_ = "Quick Resume restored";
        else
            handoff_message_ = "State loaded";
    }
    return finished;
}

void QuickSession::FinishDisplayedRestore() {
    if (deferred_source_.empty()) return;
    restore_picture_.Observe(recorder_.AcceptedPresents(), platform::LastShownGuestFrame());
    if (!FinishAfterPicture(menu_, deferred_source_, restore_picture_,
                            [this](const std::string& path) { return FinalizeSource(path, true); }))
        platform::Log("quick: restore source cleanup incomplete");
}

state::Preview QuickSession::MakePreview(uint64_t created, uint64_t game_ms) const {
    state::Preview preview{created, game_ms, {}};
    if (!view_.Original().rgba.empty()) (void)Store::PrepareThumbnail(view_.Original(), preview.thumbnail);
    return preview;
}

#ifndef MARIACHII_HOST_BUILD
ui::GameBackdrop QuickSession::PauseSource() const {
    return recorder_.GameSurface(ipc_.PresentCount());
}

bool QuickSession::PresentMenu() {
#ifndef MARIACHII_PUBLIC_BUILD
    const auto request = dbg_state_ ? dbg_state_->screenshot_request.load(std::memory_order_acquire) : 0u;
    if (request) {
        std::vector<uint8_t> ppm;
        const bool ok = renderer_.PresentStandaloneFrame(nullptr, nullptr, &ppm, request & 3u);
        if (ok && !ppm.empty()) dbg_state_->DeliverScreenshot(request, ipc_.PresentCount(), std::move(ppm));
        return ok;
    }
#endif
    return renderer_.PresentStandaloneFrame();
}
#endif

bool QuickSession::CheckResumeOnBoot(uint64_t now) {
    if (!menu_.CanRestore() || !menu_.resume.Occupied() || !backend_.Valid()) return false;
    if (!renderer_.IsReady()) return false;
    const bool was_frozen = kernel_.Frozen();
    if (!was_frozen && !kernel_.FreezeQuiescentAtBoot(main_)) return false;
    const uint64_t started = platform::NowNs();
    for (;;) {
        const auto poll = PollHandoff(started, platform::NowNs(), [&] {
            return !kernel_.StopRequested() && ipc_.TrySetPlayback(0) && ipc_.TakeDisplay();
        });
        if (poll == Handoff::Granted) break;
        if (!kernel_.StopRequested() && poll == Handoff::Pending) {
            ipc_.PollPausedExit();
            timespec wait{0, 16000000L};
            ::nanosleep(&wait, nullptr);
            continue;
        }
        ipc_.CancelDisplayRequest();
        (void)ipc_.TrySetPlayback(1);
        if (!was_frozen) kernel_.UnfreezeQuiescentAtBoot();
        return false;
    }
    ipc_.QuickCapture(true);
    have_display_ = true;
    opening_ = true;
    if (!view_.Open(renderer_, {}, title_)) {
        Close();
        if (!was_frozen) kernel_.UnfreezeQuiescentAtBoot();
        return false;
    }
    visible_ = true;
    menu_.Open(now / 1000000, played_, /*continuing=*/true);
    Feedback();
    // Resume rewinds normal saves. Let the choices appear before the menu's
    // neutral-input gate can arm, even if the first presentation was delayed.
    constexpr uint64_t kPromptRevealNs = 200000000;
    uint64_t first_frame = 0;
    while (have_display_ && !kernel_.StopRequested()) {
        const auto t = platform::NowNs();
        const auto input = ipc_.ReadMenuController(menu_, t);
        if (first_frame && t - first_frame >= kPromptRevealNs)
            Execute(menu_.Tick(t / 1000000, input), t);
        else
            menu_.time = t / 1000000;
        if (!have_display_ || kernel_.StopRequested()) break;
        Feedback();
        view_.Draw(renderer_, menu_, store_);
        if (!PresentMenu()) {
            first_frame = 0;
            menu_.RequireRelease();
            if (++failures_ >= 3) {
                platform::Log("quick: repeated display failure during Quick Resume prompt, booting normally");
                Release(1, false);
                break;
            }
        } else {
            failures_ = 0;
            const uint64_t presented = platform::NowNs();
            if (presented - t >= kPromptRevealNs) menu_.RequireRelease();
            if (!first_frame) first_frame = presented;
        }
        ipc_.PollPausedExit();
        timespec req{0, 16666667L};
        ::nanosleep(&req, nullptr);
    }
    if (kernel_.StopRequested()) Close();
    if (!was_frozen) kernel_.UnfreezeQuiescentAtBoot();
    return true;
}

void QuickSession::Feedback() {
    using Sound = ui::MenuSound;
    constexpr Sound cues[]{Sound::None, Sound::Move,     Sound::Adjust, Sound::Confirm,
                           Sound::Back, Sound::Favorite, Sound::Notice, Sound::Open};
    const auto i = size_t(menu_.cue);
    if (!menu_.prefs.sounds || !volume_ || !i || i >= std::size(cues)) return;
    auto& samples = sounds_[i];
    if (samples.empty()) {
        samples = ui::MakeMenuSound(cues[i]);
        for (auto& x : samples) x = int16_t(int(x) * int(volume_) / 100);
    }
    ipc_.PlayCue(samples.data(), samples.size() / 2);
}

bool QuickSession::Persist() {
    if (!menu_.dirty) return true;
    if (!store_.SavePreferences(menu_.prefs)) return false;
    menu_.dirty = false;
    persist_warned_ = false;
    return true;
}

bool QuickSession::PersistBeforeLeaving() {
    if (Persist()) return true;
    // Keep dirty set so a later write can succeed after storage recovers.
    if (persist_warned_) return true;
    persist_warned_ = true;
    menu_.closing = 0;
    menu_.Toast("Settings not saved. Choose again for this session only.", true);
    return false;
}

bool QuickSession::AbortPause(uint64_t now, const char* reason) {
    if (!aborting_) {
        platform::Log("quick: %s, cancelling pause", reason);
        ipc_.CancelDisplayRequest();
        aborting_ = true;
        abort_warning_ = now + 1'000'000'000ull;
    }
    // A pending owner may hold the input or pause mutex. Never block the
    // ticker or publish a new display grant behind that owner.
    if (!kernel_.TryAbortPause()) {
        if (abort_warning_ && now >= abort_warning_) {
            platform::Log("quick: cancellation still waiting for input or pause ownership");
            abort_warning_ = 0;
        }
        return true;
    }
    aborting_ = false;
    requested_ = display_at_ = step_at_ = 0;
    sleeping_ = opening_ = false;
    // Step may retain a menu texture. Its disposal needs the next display grant.
    return false;
}

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void QuickSession::CaptureIncident(uint64_t now) {
    has_step_input_ = false;
    const auto& out = ipc_.OutputCounters();
    ReportIncident::Audio audio{
        out.TotalFramesOutput(), out.UnderrunGrains(), out.DroppedFrames(), 0, 0, out.IsRunning()};
    audio.levels_available = out.TryBufferedFrames(audio.buffered, audio.aux_buffered);
    const auto& map = menu_.prefs.custom ? menu_.prefs.map : menu_.profile;
    const ReportIncident::Controls controls{
        map.Source(1), map.Source(0), uint32_t(menu_.prefs.touch), menu_.prefs.custom};
    incident_ = ReportIncident::Snapshot(dbg_state_, now, &audio, &controls);
    // Measure only the interval that preceded the request. Reviewing a report
    // for a long time is not a guest stall.
    const auto last = ipc_.LastPresentEntryNs();
    if (last && now >= last && incident_.diagnostics.size() > 2 && incident_.diagnostics.back() == '}') {
        incident_.diagnostics.pop_back();
        incident_.diagnostics += ",\"present_age_at_pause_us\":" + std::to_string((now - last) / 1000) + "}";
    }
}

void QuickSession::SubmitReport(platform::tester::BugReportRequest&& req) {
    auto& client = platform::tester::GlobalTesterClient();
    if (req.screenshot_png.empty() && req.payload_path.empty()) {
        client.ShowCaptureError("No picture was recorded. Reopen Sol to try again.");
        report_config_ = {};
        return;
    }
    // The uploader owns the spool through rejection, cancellation and retry.
    if (!client.SubmitBugReport(report_config_, std::move(req)))
        client.ShowCaptureError("Couldn’t queue report. Check Report Status.");
    report_config_ = {};
}

void QuickSession::RefreshReport(bool check_disk) {
    auto& client = platform::tester::GlobalTesterClient();
    const bool sending = (bug_capture_.IsActive() && !menu_.preparing_replay) || client.Busy();
    if (check_disk || sending || menu_.submitting) {
        menu_.report = client.GetUploadProgress();
        menu_.SetDelivery(sending, sending ? menu_.pending_upload : client.HasPending());
    }
}

void QuickSession::DetachAudio() {
    ipc_.DiscardGameAudio();
    menu_.audio_playing = false;
    menu_.attached_frames = 0;
    std::vector<int16_t>().swap(audio_attachment_);
}

void QuickSession::DropReplay() {
    if (menu_.preparing_replay && bug_capture_.IsActive()) bug_capture_.RequestCancel();
    if (menu_.attached_frames || (menu_.preparing_replay && menu_.AudioReview())) DetachAudio();
    replay_remaining_ = 0;
    menu_.replay_progress = 0;
    menu_.preparing_replay = menu_.replay_ready = false;
    replay_.reset();
}

void QuickSession::PrepareReplay(uint64_t now) {
    RefreshReport(true);
    const auto count = menu_.ReplayFrames();
    auto fail = [this](const char* reason) {
        menu_.Completed(Action::CaptureReplay, false, reason ? reason : "Could not start replay recording");
    };
    if (!count || menu_.page != Page::ReportReview || !have_display_ || !kernel_.Frozen() ||
        menu_.submitting || menu_.pending_upload || menu_.replay_ready || view_.Original().rgba.empty() ||
        bug_capture_.IsActive() || bug_capture_.Canceling()) {
        fail(menu_.pending_upload || menu_.submitting ? "Finish the pending upload before recording" :
             view_.Original().rgba.empty() ? "The paused picture is missing. Reopen Sol." :
             bug_capture_.IsActive() || bug_capture_.Canceling() ? "Wait for the previous capture to close" :
             "Wait for the game to pause before recording");
        return;
    }
    if (menu_.AudioReview()) {
        if (!ipc_.BeginGameAudioCapture()) {
            fail("Game audio is unavailable. Try recording again.");
            return;
        }
    } else {
        auto snapshot = incident_;
        snapshot.AddInputs(menu_.SelectedInputs(), count);
        auto& client = platform::tester::GlobalTesterClient();
        if (!bug_capture_.Start(menu_.report_action, dbg_state_, view_.Original(), title_, kernel_.ProgramId(),
                                client.ReplayDirectory(), now, std::move(snapshot), {}, {},
                                BugCaptureCoordinator::Mode::Replay, count) || !bug_capture_.MframeRequestId() ||
            !bug_capture_.NativeRequestId()) {
            if (bug_capture_.IsActive()) bug_capture_.RequestCancel();
            fail(bug_capture_.StartError());
            return;
        }
    }
    // Recording is local. Only the later Send action can give a draft to the uploader.
    replay_start_ = ipc_.PresentCount();
    replay_remaining_ = count;
    menu_.preparing_replay = true;
    menu_.replay_progress = 0;
    menu_.recording_started_ms = menu_.time = platform::NowNs() / 1'000'000;
    menu_.sample_ms = menu_.pictures_encoded = 0;
    menu_.UpdateRecording(menu_.time, 0, 0);
    view_.Draw(renderer_, menu_, store_);
    if (!PresentMenu()) {
        FinishReplay(false);
        return;
    }
    // Audio runs continuously. A pause between each pair of audio grains
    // would manufacture the very clicks and gaps the tester is reporting.
    Release(1, menu_.AudioReview() ? count : 1u);
}

void QuickSession::FinishReplay(bool valid_step) {
    if (!menu_.preparing_replay) return;
    if (!valid_step && have_display_ && kernel_.Frozen()) ipc_.QuickCapture(true);
    const uint64_t count = menu_.ReplayFrames();
    if (menu_.AudioReview()) {
        if (!valid_step || replay_remaining_ || !have_display_ || !kernel_.Frozen() ||
            ipc_.PresentCount() != replay_start_ + count || !ipc_.OutputCounters().CopyRecentGameAudio(audio_attachment_)) {
            DropReplay();
            menu_.Completed(Action::CaptureReplay, false, "Audio incomplete. Nothing sent.");
            return;
        }
        menu_.attached_frames = uint32_t(audio_attachment_.size() / 2);
        menu_.preparing_replay = false;
        menu_.replay_ready = true;
        menu_.Completed(Action::CaptureReplay, true);
        return;
    }
    if (valid_step && replay_remaining_ && !replay_) return;
    const char* reason = nullptr;
    unsigned frame = std::max(1u, menu_.replay_progress);
    if (replay_ && !replay_->capture_error.empty()) reason = replay_->capture_error.c_str();
    else if (!valid_step || replay_remaining_ || !count || ipc_.PresentCount() != replay_start_ + count) {
        reason = "Game did not advance exactly one frame";
        if (replay_remaining_) frame = menu_.replay_progress + 1;
    } else if (!replay_ || replay_->payload_path.empty() ||
               replay_->payload_type != (count > 1 ? "mseq" : "mframe")) reason = "Replay file missing";
    else if (replay_->paused_png.empty() || replay_->paused_fallback) reason = "Paused picture unavailable";
    else if (replay_->native_frame_ids.size() != count) reason = "Missing a game screenshot";
    else for (unsigned i = 0; i < count; ++i) {
        if (replay_->native_frame_ids[i] != replay_start_ + i + 1) {
            reason = "Screenshot and replay are out of sync";
            frame = i + 1;
            break;
        }
    }
    if (!reason && menu_.report_action == Action::ReportFlicker && count >= Menu::kMinFlickerFrames &&
        (!have_display_ || !kernel_.Frozen() || !view_.InstallLoop(renderer_, bug_capture_.TakeLoop())))
        reason = "Cannot display the flicker preview";
    if (reason) {
        auto message = "Frame " + std::to_string(frame) + "/" + std::to_string(count) + " · " + reason + ". Nothing sent.";
        platform::Log("quick: %s", message.c_str());
        DropReplay();
        menu_.Completed(Action::CaptureReplay, false, message.c_str());
        return;
    }
    incident_.ApplyCounterWarning(*replay_);
    menu_.preparing_replay = false;
    menu_.replay_ready = true;
    menu_.Completed(Action::CaptureReplay, true);
}

void QuickSession::PollReport(uint64_t now) {
    bug_capture_.Poll(now, dbg_state_, [this](platform::tester::BugReportRequest&& req) {
        if (menu_.preparing_replay) {
            replay_ = std::make_unique<platform::tester::BugReportRequest>(std::move(req));
            if (!step_at_) FinishReplay(replay_remaining_ == 0);
        } else {
            SubmitReport(std::move(req));
        }
    });
}
#endif

unsigned QuickSession::Speed() const {
    switch (menu_.speed) {
    case Rate::Normal:
        return ipc_.HoldSpeed() ? 2 : 1;
    case Rate::Twice:
        return 2;
    case Rate::Triple:
        return 3;
    // No Present waits. Bound the timer multiplier so clock-heavy titles
    // cannot starve the display thread by demanding unbounded timer ticks.
    case Rate::Unlimited:
        return 8;
    }
    return 1;
}

void QuickSession::SampleSpeed(uint64_t now) {
    if (!last_sample_) {
        last_sample_ = now;
        last_count_ = ipc_.PresentCount();
    } else if (now >= last_sample_ + 520000000) {
        const auto count = ipc_.PresentCount();
        const float fps = float(count - last_count_) * 1e9f / float(now - last_sample_);
        if (kernel_.GuestRate() == 1 && fps > 8) baseline_ = fps;
        if (menu_.speed == Rate::Unlimited && baseline_ > 0) overlay_.SetSpeedBadge(8, false, fps / baseline_);
        last_sample_ = now;
        last_count_ = count;
    }
}

void QuickSession::Release(unsigned rate, unsigned steps) {
    const bool step = steps != 0;
    if (visible_ && !step) {
        view_.Close(renderer_);
        visible_ = false;
    }
    if (opening_) {
        if (!step) {
            ipc_.SetQuickPreferences(menu_.prefs, true);
            ipc_.QuickCapture(false);
        }
        opening_ = false;
    }
    overlay_.SetSpeedBadge(rate, rate == 2 && menu_.speed == Rate::Normal);
    step_at_ = step ? platform::NowNs() : 0;
    if (step) {
        step_present_ = ipc_.PresentCount();
        step_flip_ = recorder_.AcceptedPresents();
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        // Between consecutive replay frames leave the pad held. Publishing
        // a neutral sample would turn a single hold into repeated presses.
        if (!menu_.preparing_replay || !menu_.replay_progress) ipc_.ApplyStepInput(menu_.SelectedInputs());
#endif
    }
    ipc_.SetTargetFrameRate(menu_.TargetFps());
    ipc_.ReleaseDisplay(rate, !step && menu_.speed == Rate::Unlimited, steps);
    if (step && !ipc_.StepPending()) {
        // An unclaimed step must never turn into an unbounded resume.
        have_display_ = false;
        requested_ = display_at_ = 0;
        return;
    }
    ipc_.SilenceStep(step);
    (void)ipc_.TrySetPlayback(rate);
    requested_ = display_at_ = last_sample_ = 0;
    have_display_ = false;
    started_ = platform::NowNs();
    kernel_.ResumeGuest(rate);
}

void QuickSession::Open() {
    ipc_.SilenceStep(false);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (step_at_ && menu_.preparing_replay) {
        const bool audio = menu_.AudioReview();
        const unsigned steps = audio ? Menu::kAudioFrames : 1;
        const uint64_t expected = step_present_ + steps;
        bool rendered = recorder_.MenuPictures(expected, steps);
#ifdef MARIACHII_SOL_SESSION_TEST
        // The pre-recorded transport fixture has no active GPU. A live
        // guest must satisfy both the GPU and independent marker checks.
        if (!audio) rendered = (rendered || recorded_fixture_) && VerifyReplayOffscreen(expected);
#endif
        const bool verified = replay_remaining_ >= steps && !kernel_.StopRequested() &&
            VerifiedMenuAdvance(step_present_, ipc_.PresentCount(), step_flip_, recorder_.AcceptedPresents(),
                                steps, ipc_.StepPending(), rendered);
        platform::Log("quick: %s step %llu of %u verified=%d", audio ? "audio" : "replay",
                      (unsigned long long)(expected - replay_start_), menu_.ReplayFrames(), verified);
        refresh_picture_ = true;
        has_step_input_ = false;
        step_at_ = 0;
        menu_.time = platform::NowNs() / 1000000;
        if (!verified) {
            FinishReplay(false);
            return;
        }
        replay_remaining_ -= steps;
        menu_.replay_progress += steps;
        if (replay_remaining_) {
            // A renderer failure ends the whole sequence. Stay paused while the
            // writer closes so its precise error reaches the user.
            if (bug_capture_.Encoding() || !bug_capture_.MframeRequestId() ||
                !dbg_state_ || dbg_state_->req_mframe.load() != bug_capture_.MframeRequestId()) {
                ipc_.QuickCapture(true);
                if (bug_capture_.IsActive()) return;
                FinishReplay(false);
                return;
            }
            view_.Draw(renderer_, menu_, store_);
            if (PresentMenu()) Release(1, 1);
            else FinishReplay(false);
            return;
        }
        // The replay encoder can finish asynchronously. The pad release
        // belongs to this guest frame, regardless of encoding latency.
        ipc_.QuickCapture(true);
        if (audio || replay_) FinishReplay(true);
        return;
    }
#endif
    ipc_.QuickCapture(true);
    ui::UiBitmap clean;
    const auto paused_image = PauseSource();
    const bool captured = renderer_.SnapshotGame(paused_image, clean);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (captured) incident_.paused_present_id = ipc_.PresentCount();
    else incident_.paused_present_id.reset();
#endif
    if (visible_)
        view_.Frame(renderer_, std::move(clean), step_at_ == 0);
    else
        visible_ = view_.Open(renderer_, std::move(clean), title_);
    if (!visible_) {
        platform::Log("quick: UI resources unavailable, resuming safely");
        Release(1, false);
        return;
    }
    const auto ms = platform::NowNs() / 1000000;
    if (step_at_) {
        menu_.elapsed = played_;
        menu_.time = ms;
        const auto after = ipc_.PresentCount();
        const auto accepted = recorder_.AcceptedPresents();
        const bool one_frame = VerifiedMenuAdvance(step_present_, after, step_flip_, accepted, 1,
            ipc_.StepPending(), captured && recorder_.MenuPictures(after, 1));
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        has_step_input_ = one_frame;
        last_step_input_ = menu_.SelectedInputs();
#endif
#ifndef MARIACHII_PUBLIC_BUILD
        platform::Log("quick: step guest=%llu..%llu game_flips=%llu exact=%d",
                      static_cast<unsigned long long>(step_present_),
                      static_cast<unsigned long long>(after),
                      static_cast<unsigned long long>(accepted - step_flip_), one_frame);
#endif
        menu_.Completed(Action::Advance, one_frame, "Couldn’t verify a single new frame");
        step_at_ = 0;
    } else {
        persist_warned_ = false;
        FinishDisplayedRestore();
        RefreshSlots();
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        RefreshReport(true);
#endif
        menu_.Open(ms, played_);
        if (!handoff_message_.empty()) {
            menu_.Toast(handoff_message_.c_str(), handoff_warning_);
            handoff_message_.clear();
        }
        if (sleeping_) {
            menu_.sleep = 0;
            menu_.Toast("Sleep timer paused your game");
            sleeping_ = false;
        } else if (!captured)
            menu_.Toast("No game image available yet", true);
        Feedback();
    }
    failures_ = 0;
}

void QuickSession::DrawBusyProgress(const char* title, const char* detail, float progress, bool force) {
    if (!have_display_ || !visible_) return;
    const uint64_t now_ns = platform::NowNs();
    if (!force && last_busy_draw_ns_ != 0 && now_ns - last_busy_draw_ns_ < 150'000'000ull) return;
    last_busy_draw_ns_ = now_ns;
    menu_.time = now_ns / 1'000'000ull;
    menu_.busy = true;
    if (title) menu_.busy_title = title;
    if (detail) menu_.busy_detail = detail;
    menu_.busy_progress = progress;
    view_.Draw(renderer_, menu_, store_);
    (void)PresentMenu();
}

void QuickSession::Execute(Action action, uint64_t now) {
    struct BusyScope {
        QuickSession& self;
        std::string title;
        std::string detail_override;
        float base = 0.f;
        float span = 1.f;
        float last = 0.f;
        bool active = false;

        explicit BusyScope(QuickSession& s) : self(s) {}
        void Begin(std::string t, const char* initial_detail, float start_p = 0.f, float span_p = 1.f,
                   const char* fixed_detail = nullptr) {
            title = std::move(t);
            detail_override = (fixed_detail && *fixed_detail) ? fixed_detail : "";
            base = last = start_p;
            span = span_p;
            active = true;
            if (self.backend_.set_progress) {
                self.backend_.set_progress(self.backend_.user, &OnProgress, this);
            }
            self.DrawBusyProgress(title.c_str(), initial_detail, start_p, /*force=*/true);
        }
        void Phase(const char* detail, float start_p, float span_p, const char* fixed_detail = nullptr) {
            detail_override = (fixed_detail && *fixed_detail) ? fixed_detail : "";
            base = last = start_p;
            span = span_p;
            self.DrawBusyProgress(title.c_str(), detail, start_p, /*force=*/true);
        }
        static void OnProgress(void* u, const char* label, uint64_t done, uint64_t total) {
            auto* b = static_cast<BusyScope*>(u);
            float p = b->last;
            if (total > 0) {
                const float frac = std::clamp(float(done) / float(total), 0.f, 1.f);
                p = b->last = std::clamp(b->base + b->span * frac, b->last, 0.99f);
            }
            const char* shown = !b->detail_override.empty()
                                    ? b->detail_override.c_str()
                                    : ((label && *label) ? label : "Working...");
            b->self.DrawBusyProgress(b->title.c_str(), shown, p,
                                     /*force=*/(total > 0 && done >= total));
        }
        ~BusyScope() {
            if (!active) return;
            if (self.backend_.set_progress) {
                self.backend_.set_progress(self.backend_.user, nullptr, nullptr);
            }
            self.menu_.busy = false;
            self.menu_.busy_progress = -1.f;
            self.menu_.busy_title.clear();
            self.menu_.busy_detail.clear();
        }
    } busy_scope(*this);

    auto slot_label = [](const char* verb, int slot) -> std::string {
        char buf[48]{};
        std::snprintf(buf, sizeof(buf), "%s Slot %02d", verb, slot + 1);
        return buf;
    };

    bool success = true;
    const char* error = nullptr;
    std::string err_msg;
    switch (action) {
    case Action::None:
        return;
    case Action::Resume:
    case Action::Advance:
        if (!PersistBeforeLeaving()) return;
        Release(action == Action::Advance ? 1 : Speed(), action == Action::Advance);
        return;
    case Action::Test:
    case Action::Neutral:
        success = ipc_.MenuMotion(menu_, action == Action::Test);
        error = action == Action::Test ? "Check your controller and rumble level" : "Motion sensor unavailable";
        break;
    case Action::Screenshot: {
        const bool gallery = menu_.page == Page::Gallery;
        const bool shot = menu_.page == Page::Shot;
        const auto selected = shot ? picture_id_ : gallery && menu_.focus < menu_.GallerySize()
                                                     ? store_.Created(menu_.gallery_page * kSlots + menu_.focus)
                                                     : 0;
        success = store_.Capture(view_.PictureFor(menu_), WallMs());
        menu_.shots = store_.Count();
        if (success) {
            if (selected) menu_.FollowPicture(store_.IndexOf(selected));
            else if (gallery) menu_.FollowPicture(0);
            view_.Flash(now / 1000000);
        }
        error = "Couldn’t save a screenshot";
        break;
    }
    case Action::Remove:
        success = Confirmed(menu_, action) && picture_id_ && store_.Remove(menu_.picture, picture_id_);
        if (success) picture_id_ = 0;
        menu_.shots = store_.Count();
        error = "Couldn’t remove this screenshot";
        break;
    case Action::Export:
        success = picture_id_ && store_.Export(menu_.picture, picture_id_);
        error = "Check the screenshot and USB drive";
        break;
    case Action::Quit:
    case Action::QuitWithoutResume: {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        if (bug_capture_.IsActive()) {
            // No save was attempted. Do not offer the failed-save exit.
            menu_.Completed(Action::None, false, "Wait for capture or cancel it in Report Status");
            return;
        }
#endif
        if (!PersistBeforeLeaving()) return;
        if (action == Action::QuitWithoutResume && !menu_.LeavingWithoutResume()) return;
        if (action == Action::Quit && menu_.QuickResume()) {
            if (menu_.RetainsResume()) {
                menu_.Completed(action, false, "An earlier Quick Resume is still stored.");
                return;
            }
            const auto preview = MakePreview(WallMs(), played_);
            busy_scope.Begin("Saving Quick Resume", "Preparing state", 0.f, .75f);
            success = SaveResumeForExit(backend_, store_, menu_, preview, err_msg,
                [&] { return kernel_.Frozen() && have_display_ && !kernel_.StopRequested() && RestorePermitted(); },
                [&] { busy_scope.Phase("Checking your saved session", .75f, .25f); });
            RefreshSlots();
            if (!success) {
                menu_.Completed(action, false, err_msg.empty() ? "Couldn’t save Quick Resume" : err_msg.c_str());
                return;
            }
            if (!menu_.resume.Used() || menu_.resume.created != preview.created) {
                menu_.Completed(action, false, "Quick Resume written. Couldn’t recheck it.");
                return;
            }
        }
        ipc_.RequestLauncher();
        return;
    }
    case Action::Save: {
        const int slot = menu_.slot;
        if (!kernel_.Frozen() || !have_display_ || !backend_.Valid() || slot < 0 || slot >= kSlots ||
            (menu_.slots[slot].Occupied() && !Confirmed(menu_, action)) || !store_.SlotUnchanged(slot)) {
            RefreshSlots();
            success = false;
            error = "Check this slot again before saving";
            break;
        }
        const auto target = store_.SlotPath(slot);
        if (!deferred_source_.empty() && target == deferred_source_) {
            success = false;
            error = "Keep this slot until the restored picture is confirmed";
            break;
        }
        const auto selected = store_.SlotVersion(slot);
        const auto preview = MakePreview(WallMs(), played_);
        busy_scope.Begin(slot_label("Saving", slot), "Preparing state");
        success = !target.empty() && backend_.save(backend_.user, target, preview, selected, &err_msg);
        RefreshSlots();
        if (success && (!menu_.slots[slot].Used() || menu_.slots[slot].created != preview.created)) {
            success = false;
            error = "State written. Couldn’t recheck the slot.";
            break;
        }
        error = err_msg.empty() ? "Couldn’t verify the saved slot" : err_msg.c_str();
        break;
    }
    case Action::Load:
    case Action::Continue: {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        if (bug_capture_.IsActive()) {
            menu_.Completed(Action::None, false, "Wait for capture or cancel it in Report Status");
            return;
        }
#endif
        if (!PersistBeforeLeaving()) return;
        const bool numbered = action == Action::Load;
        busy_scope.Begin(numbered ? slot_label("Checking", menu_.slot) : "Quick Resume",
                         "Checking saved state", 0.f, 0.95f);
        success = StageQuickRestore(backend_, store_, menu_, action, err_msg,
            [&] { return have_display_ && kernel_.Frozen() && !kernel_.StopRequested() && RestorePermitted(); },
            [&](const char* label, float base, float span) { busy_scope.Phase(label, base, span); });
        if (!success) {
            RefreshSlots();
            error = err_msg.empty() ? "Couldn’t prepare restore" : err_msg.c_str();
            break;
        }
        soft_restart_pending_.store(true, std::memory_order_release);
        ipc_.QuickCapture(false);
        kernel_.RequestStop();
        return;
    }
    case Action::DiscardResume:
        success = Confirmed(menu_, action) && RestorePermitted() && store_.SlotUnchanged(-1) &&
                  store_.RemoveResume();
        RefreshSlots();
        error = "Couldn’t discard Quick Resume";
        break;
    case Action::Fresh:
        break;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    case Action::CancelUpload: {
        auto& client = platform::tester::GlobalTesterClient();
        if (bug_capture_.IsActive()) {
            bug_capture_.RequestCancel();
            report_config_ = {};
            client.ClearCapturingToast();
            menu_.Toast("Capture canceled");
        } else {
            client.CancelUpload();
        }
        RefreshReport(true);
        break;
    }
    case Action::RetryUpload:
    case Action::DiscardUpload: {
        auto& client = platform::tester::GlobalTesterClient();
        if (action == Action::DiscardUpload) {
            success = Confirmed(menu_, action) && client.DiscardPending();
            error = menu_.CleanupOnly() ? "Report received. Couldn’t remove the local copy." :
                                         "Couldn’t remove the pending report";
        } else {
            platform::tester::TesterConfig config;
            success = platform::tester::LoadTesterConfig(platform::tester::kDefaultConfigPath, &config) &&
                      client.RetryPending(config);
            error = "Check your tester settings. Your report is still saved.";
        }
        RefreshReport(true);
        break;
    }
    case Action::PreviewAudio:
        if (!menu_.AudioReview() || !menu_.attached_frames || !kernel_.Frozen() || !have_display_) return;
        if (menu_.audio_playing) {
            ipc_.StopGameAudioPreview();
            menu_.audio_playing = false;
        } else if (!(menu_.audio_playing = ipc_.PreviewRecentGameAudio())) {
            menu_.Completed(action, false, "Couldn’t play this clip. Your recording is still attached.");
            return;
        }
        menu_.Completed(action, true);
        return;
    case Action::CaptureReplay:
        PrepareReplay(now);
        return;
    case Action::RemoveReplay:
        DropReplay();
        break;
    case Action::ReportGraphics:
    case Action::ReportFlicker:
    case Action::ReportPerf:
    case Action::ReportAudioSoftlock: {
        auto& client = platform::tester::GlobalTesterClient();
        RefreshReport(true);
        if (bug_capture_.Canceling()) {
            menu_.Completed(action, false, "Finishing canceled capture. Try again shortly.");
            return;
        }
        if (menu_.submitting || menu_.pending_upload) {
            menu_.Completed(action, false, "Finish your previous report first");
            return;
        }
        if (!platform::tester::LoadTesterConfig(platform::tester::kDefaultConfigPath, &report_config_) ||
            !report_config_.valid) {
            client.ShowCaptureError("Check your tester settings");
            menu_.Completed(action, false, "Check your tester settings before sending");
            return;
        }
        if (menu_.Sequence() && !menu_.replay_ready) {
            report_config_ = {};
            menu_.Completed(action, false, "Capture the sequence before sending");
            return;
        }
        if (menu_.preparing_replay || action != menu_.report_action ||
            (menu_.replay_ready && (menu_.AudioReview() ? !menu_.attached_frames : !replay_)) ||
            view_.Original().rgba.empty()) {
            report_config_ = {};
            menu_.Completed(action, false, "Evidence unavailable. Nothing sent.");
            return;
        }
        const auto symptom = action == Action::ReportAudioSoftlock ? Menu::symptoms[menu_.symptom] : "";
        if (menu_.replay_ready && !menu_.AudioReview()) {
            replay_->notes = ui::KeyboardUtf8(menu_.report_note);
            SubmitReport(std::move(*replay_));
            DropReplay();
            RefreshReport(true);
            break;
        }
        auto snapshot = incident_;
        if (menu_.attached_frames && (!menu_.AudioReview() ||
            audio_attachment_.size() != size_t(menu_.attached_frames) * 2 ||
            !snapshot.AttachAudio(audio_attachment_, replay_start_ + 1, ipc_.PresentCount()))) {
            report_config_ = {};
            menu_.Completed(action, false, "Couldn’t attach audio. Nothing sent.");
            return;
        }
        if (menu_.attached_frames) snapshot.AddInputs(menu_.step_input, Menu::kAudioFrames);
        else if (has_step_input_) snapshot.AddInputs(last_step_input_, 1);
        client.SetCapturingToast("Preparing report");
        if (bug_capture_.Start(action, dbg_state_, view_.Original(), title_, kernel_.ProgramId(),
                               client.ReplayDirectory(), platform::NowNs(), std::move(snapshot), symptom,
                               ui::KeyboardUtf8(menu_.report_note),
                               BugCaptureCoordinator::Mode::Paused)) {
            RefreshReport(false);
            break;
        }
        report_config_ = {};
        client.ShowCaptureError("Capture unavailable");
        success = false;
        error = "Couldn’t start capture. Try again.";
        break;
    }
#endif
    }
    menu_.Completed(action, success, error);
}

bool QuickSession::Tick(uint64_t now) {
    if (kernel_.StopRequested()) return false;
    if (RestoreUnconfirmed()) {
        const auto accepted = recorder_.AcceptedPresents();
        restore_picture_.Observe(accepted, platform::LastShownGuestFrame());
        if (restore_picture_.Stalled(now, accepted) && !kernel_.Pausing() && !kernel_.Frozen()) {
            platform::Log("quick: no new frame submitted after restore, keeping source");
            kernel_.RequestStop();
            return true;
        }
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    PollReport(now);
    if (menu_.preparing_replay && !menu_.AudioReview()) {
        if (bug_capture_.IsActive()) {
            menu_.UpdateRecording(now / 1'000'000, bug_capture_.BytesWritten(), bug_capture_.BufferedBytes());
            menu_.pictures_encoded = bug_capture_.PicturesEncoded();
        }
        // A step is offscreen. Present only the existing Sol textures, with
        // an explicit grant at a transfer boundary. No input or new step.
        if (step_at_ && !have_display_ && visible_ && now / 1'000'000 >= menu_.time + 200) {
            bug_capture_.TryRedraw([](void* user) {
                auto& self = *static_cast<QuickSession*>(user);
                self.menu_.time = platform::NowNs() / 1'000'000;
                self.view_.Draw(self.renderer_, self.menu_, self.store_);
                (void)self.PresentMenu();
            }, this);
        }
    }
#endif
    if (aborting_) return AbortPause(now);
    if (!kernel_.Pausing()) {
        if (step_at_) {
            uint64_t timeout = 2'000'000'000ull;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
            if (menu_.preparing_replay && menu_.AudioReview()) timeout = 5'000'000'000ull;
#endif
            if (now < step_at_ + timeout) return false;
        } else {
            SampleSpeed(now);
            if (menu_.sleep) {
                const auto last = ipc_.LastInputNs();
                sleeping_ = now > last && now - last >= 60000000000ull * kSleepMinutes[menu_.sleep];
            }
            if (!ipc_.QuickRequested() && !sleeping_ && Speed() == kernel_.GuestRate()) return false;
        }
        kernel_.RequestPause();
    }
    if (!requested_) {
        requested_ = now;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        if (!step_at_ && (ipc_.QuickRequested() || sleeping_)) CaptureIncident(now);
#endif
    }
    if (!kernel_.Frozen()) {
        const auto poll = PollHandoff(requested_, now, [&] { return kernel_.TryFreeze(main_); });
        if (poll == Handoff::Expired) {
            if (!step_at_) return AbortPause(now, "guest pause timed out");
            // A delayed explicit step can't authorize a normal resume. Keep
            // servicing vblank and poll the outstanding pause until acknowledged.
            requested_ = now;
            ipc_.PollPausedExit();
            return false;
        }
        if (poll == Handoff::Pending) return false;
    }
    ipc_.PollPausedExit();
    if (kernel_.StopRequested()) return true;
    if (!have_display_) {
        if (!display_at_) display_at_ = now;
        // Poll both owners. A delayed audio callback must not block the
        // menu thread, the exit shortcut, or cancellation of the pause.
        const auto poll = PollHandoff(display_at_, now, [&] {
            return ipc_.TrySetPlayback(0) && ipc_.TakeDisplay();
        });
        if (poll == Handoff::Expired) {
            if (!step_at_) return AbortPause(now, "audio or display handoff timed out");
            display_at_ = now;
            return true;
        }
        if (poll == Handoff::Pending) return true;
        display_at_ = 0;
        have_display_ = true;
        if (now > started_) played_ += (now - started_) / 1000000;
        opening_ = ipc_.QuickRequested() || sleeping_ || step_at_;
        if (!opening_) {
            Release(Speed(), false);
            return true;
        }
        Open();
        if (!visible_ || !have_display_) return true;
    }
    // The flip observer can catch up during a pause or after a single Step.
    if (!deferred_source_.empty()) {
        FinishDisplayedRestore();
        if (!handoff_message_.empty() && menu_.message.empty()) {
            menu_.Toast(handoff_message_.c_str(), handoff_warning_);
            handoff_message_.clear();
        }
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    RefreshReport(false);
#endif
    const auto t = platform::NowNs();
    const auto input = ipc_.ReadMenuController(menu_, t);
    const auto previous = menu_.page;
    const auto action = menu_.Tick(t / 1000000, input);
    if (menu_.page == Page::Shot && previous == Page::Gallery) picture_id_ = store_.Created(menu_.picture);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (menu_.attached_frames) {
        if (!menu_.AudioReview() || menu_.closing) DetachAudio();
        else menu_.audio_playing = ipc_.OutputCounters().PreviewingGameAudio();
    }
    if (previous == Page::ReportReview &&
        (menu_.page != Page::ReportReview || menu_.closing))
        DropReplay();
    // Keep the original while a draft uses it. Dropping or failing a
    // recording must rebase the next one on the new frozen picture.
    const bool removing = action == Action::RemoveReplay;
    const bool keep_draft = menu_.page == Page::ReportReview && !removing &&
                            (menu_.preparing_replay || menu_.replay_ready);
    if (refresh_picture_ && !keep_draft && menu_.page != Page::Delivery &&
        !(menu_.page == Page::Confirm && menu_.confirm == Action::DiscardUpload)) {
        ui::UiBitmap current;
        // Keep the original incident. Time spent reviewing or uploading a
        // replay must never be charged to the guest as a stalled present.
        if (renderer_.SnapshotGame(PauseSource(), current)) incident_.paused_present_id = ipc_.PresentCount();
        else incident_.paused_present_id.reset();
        view_.Frame(renderer_, std::move(current), false);
        refresh_picture_ = false;
    }
#endif
    Execute(action, t);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (menu_.attached_frames && !menu_.AudioReview()) DetachAudio();
#endif
    if (!have_display_ || kernel_.StopRequested()) return true;
    Feedback();
    view_.Draw(renderer_, menu_, store_);
    const bool presented = PresentMenu();
    if (!presented || platform::NowNs() - t >= 200'000'000ull) menu_.RequireRelease();
    if (presented)
        failures_ = 0;
    else if (++failures_ >= 3) {
        platform::Log("quick: repeated display failure, resuming");
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        DropReplay();
        refresh_picture_ = false;
#endif
        Release(1, false);
    }
    return true;
}

void QuickSession::Close() {
    FinishDisplayedRestore();
    if (!deferred_source_.empty()) {
        // Retire only the request. The source survives even if the guest quit
        // before presenting, or the quit prompt still protected Quick Resume.
        if (!store_.FinishPendingLoad(deferred_source_, false))
            platform::Log("quick: could not retire an unconfirmed restore request");
        deferred_source_.clear();
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    DropReplay();
    if (bug_capture_.Canceling()) {
        bug_capture_.Cancel(dbg_state_);
    } else if (bug_capture_.IsActive()) {
        // The game can exit after its last present, before the next ticker
        // poll. An explicitly canceled job must never take this path.
        platform::tester::BugReportRequest req;
        if (bug_capture_.FinishOnExit(platform::NowNs(), dbg_state_, req)) {
            SubmitReport(std::move(req));
        } else {
            bug_capture_.Cancel(dbg_state_);
            report_config_ = {};
            platform::tester::GlobalTesterClient().ShowCaptureError("Game closed before capture");
        }
    }
#endif
    if (visible_ && have_display_) view_.Close(renderer_);
    ipc_.SilenceStep(false);
    visible_ = false;
    if (!aborting_) ipc_.QuickCapture(false);
    if (have_display_)
        ipc_.ReleaseDisplay(1, false);
    else if (!aborting_ && (display_at_ || requested_ || step_at_))
        ipc_.CancelDisplayRequest();
    if (!aborting_ && !kernel_.StopRequested()) (void)ipc_.TrySetPlayback(1);
    requested_ = display_at_ = step_at_ = 0;
    aborting_ = false;
    have_display_ = false;
}
} // namespace mariachii

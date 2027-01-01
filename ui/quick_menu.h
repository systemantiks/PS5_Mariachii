// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/pad_map.h"
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/tester_client.h"
#include "ui/jardin_keyboard.h"
#endif

#include <array>
#include <cstdint>
#include <string>

namespace mariachii::ui::sol {

enum class Page {
    Main,
    Tools,
    Save,
    Load,
    Quit,
    Confirm,
    Motion,
    Map,
    Assign,
    Photo,
    Gallery,
    Shot,
    Help,
    Continue
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    ,
    ReportReview, Delivery, ReportBug, StepInputs
#endif
};
enum class Action {
    None,
    Resume,
    Quit,
    Save,
    Load,
    Advance,
    Screenshot,
    Remove,
    Export,
    Test,
    Neutral,
    Continue,
    DiscardResume,
    QuitWithoutResume,
    Fresh
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    ,
    ReportGraphics,
    ReportFlicker,
    ReportPerf,
    ReportAudioSoftlock, RetryUpload, DiscardUpload, CancelUpload,
    CaptureReplay, RemoveReplay, PreviewAudio
#endif
};
inline constexpr const char* kPageTitles[]{
    "Quick Menu",        "Tools",          "Save State",      "Load State",
    "Quit to Launcher?", "Replace state?", "Motion & Rumble", "Button Mapping",
    "Choose a Button",   "Photo Mode",     "Gallery",         "Screenshot",
    "Controls",          "Quick Resume",
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    "Review Report", "Report Status", "Report Bug", "Frame Inputs",
#endif
};
static_assert(std::size(kPageTitles) ==
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
              static_cast<size_t>(Page::StepInputs) + 1u
#else
              static_cast<size_t>(Page::Continue) + 1u
#endif
);
#if defined(MARIACHII_HOST_BUILD) || (defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD))
// Logical player-one actions, independent of the controller used to edit them.
// Each direction is a single choice so contradictory axes are unrepresentable.
struct StepInput {
    static constexpr const char* directions[]{"Off", "Right", "Up right", "Up", "Up left",
                                               "Left", "Down left", "Down", "Down right"};
    static constexpr const char* buttons[]{"A", "B", "X", "Y", "L", "R", "ZL", "ZR", "L3", "R3", "Minus", "Plus"};
    static constexpr unsigned bits[]{0, 1, 2, 3, 6, 7, 8, 9, 4, 5, 11, 10};
    uint8_t dir[3]{}; // D-pad, left stick, right stick
    uint16_t held = 0;

    static int32_t Axis(unsigned d, bool y) {
        constexpr int32_t a = 32767, b = 23170;
        constexpr int32_t axes[][2]{{0,0}, {a,0}, {b,b}, {0,a}, {-b,b}, {-a,0}, {-b,-b}, {0,-a}, {b,-b}};
        return d < std::size(axes) ? axes[d][y] : 0;
    }
    uint64_t Mask() const {
        const auto x = Axis(dir[0], false), y = Axis(dir[0], true);
        return (held & 0xfffu) | (uint64_t(x < 0) << 12) | (uint64_t(y > 0) << 13) |
               (uint64_t(x > 0) << 14) | (uint64_t(y < 0) << 15);
    }
    bool Active() const { return held || dir[0] || dir[1] || dir[2]; }
    bool Pressed(unsigned i) const { return i < std::size(bits) && (held & (1u << bits[i])); }
    std::string Summary(bool compact = false) const;
};
#endif
enum class Cue { None, Move, Switch, Accept, Back, Saved, Error, Open };
enum class Touch : uint8_t { Off, Screen, Mouse };
enum class Rate : uint8_t { Normal, Twice, Triple, Unlimited };
// Frame rate the game is paced at. A benchmark control: it lasts for the
// session and changes pacing only, so some games change speed with it.
enum class Pace : uint8_t { Game, Fps30, Fps60, Fps120 };
enum class Filter : uint8_t { Original, Golden, Dusk, Mono };
constexpr int kSlots = 6;
constexpr unsigned kHoldMs = 900;
constexpr unsigned kHoldSpeedMs = 350;
constexpr unsigned kSleepMinutes[]{0, 15, 30, 60};
constexpr const char* kRates[]{"Off", "2×", "3×", "Uncapped"};
constexpr const char* kPaces[]{"Game default", "30 FPS", "60 FPS", "120 FPS"};
constexpr unsigned kPaceFps[]{0, 30, 60, 120};
constexpr const char* kTouches[]{"Off", "Touchscreen", "Switch 2 Mouse"};
constexpr const char* kFilters[]{"Original", "Golden", "Dusk", "Monochrome"};
constexpr const char* kShakes[]{"Off", "L3", "R3", "Triangle"};
constexpr const char* kModels[]{"DualSense", "Joy-Con", "Pro Controller"};
constexpr const char* kSleep[]{"Off", "15 min", "30 min", "60 min"};
constexpr int kOrder[]{1, 0, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

struct Preferences {
    PadMap map{};
    bool custom = false, hold_speed = true, quick_resume = false, sounds = true;
    int rumble = 60, gyro = 100, shake = 0, model = 0;
    int finish[3]{};
    Touch touch = Touch::Off;
    std::array<float, 4> neutral{0, 0, 0, 1};
};

struct Picture {
    int zoom = 100;
    float u = .5f, v = .5f;
    Filter filter{};
    bool show_controls = true;
};

enum class SlotStatus { Missing, Ready, Corrupt, Incompatible, Unreadable };

struct Stamp {
    uint64_t created = 0;
    uint64_t game_ms = 0;
    SlotStatus status = created ? SlotStatus::Ready : SlotStatus::Missing;
    bool Used() const { return status == SlotStatus::Ready && created != 0; }
    bool Occupied() const { return status != SlotStatus::Missing || created != 0; }
};

struct Input {
    uint32_t held = 0;
    float left_x = 0, left_y = 0, right_x = 0, right_y = 0;
    bool connected = true;
};

struct Route {
    Page page;
    int focus;
};

// One owner, the display ticker. A command only changes the emulated session
// after the runtime has acknowledged it. Timestamps are monotonic host time.
class Menu {
public:
#ifdef MARIACHII_HOST_BUILD
    bool preview_slots = false;
    bool states_available = false;
    bool StatesAvailable() const { return states_available || preview_slots; }
#else
    bool states_available = false;
    bool StatesAvailable() const { return states_available; }
#endif
    bool CanRestore() const { return StatesAvailable() && restore_allowed; }
    bool QuickResume() const { return CanRestore() && prefs.quick_resume; }
    bool RetainsResume() const { return QuickResume() && resume.Occupied(); }
    bool LeavingWithoutResume() const {
        return page == Page::Quit && (RetainsResume() ? focus == 1 : quit_failed && focus == 2);
    }
    int FinishCount() const { return 6 + (earned >= 3) + (earned >= 6); }
    int Finish() const {
        const int color = prefs.finish[prefs.model];
        return color >= 0 && color < FinishCount() ? color : 0;
    }
    void Open(uint64_t now, uint64_t game_ms, bool continuing = false);
    Action Tick(uint64_t now, Input input);
    // A missed redraw must cancel a hold and require a fresh press after recovery.
    void RequireRelease() {
        holding_ = 0;
        release_ = true;
    }
    void Completed(Action action, bool success, const char* detail = nullptr);
    void Toast(const char* message, bool error = false);
    void Change(Page p, int focus = 0, bool back = false);
    int Latest() const;
    int Suggested() const;
    int GallerySize() const;
    bool Enabled(int index) const;
    void FollowPicture(int index);
    bool Mapping() const { return page == Page::Map || page == Page::Assign; }
    bool IsGrid() const { return page == Page::Save || page == Page::Load || page == Page::Gallery; }
    int Target() const { return kOrder[binding]; }
    float QuitProgress() const;
    int Count() const;

    Preferences prefs{};
    unsigned earned = 0;
    PadMap profile{};
    Picture photo{};
    std::array<Stamp, kSlots> slots{};
    Stamp resume{};
    uint32_t chord = 0x100400;
    std::string shortcut = "L1 + Touchpad";
    Page page = Page::Main;
    Action confirm = Action::None;
    int focus = 0, previous = -1, slot = 0, binding = 0, picture = 0, gallery_page = 0, shots = 0;
    Rate speed{};
    Pace pace{};
    unsigned TargetFps() const { return kPaceFps[int(pace)]; }
    int sleep = 0;
    float tilt = 0, yaw = 0, pitch = 0;
    uint64_t time = 0, elapsed = 0, opened = 0, changed = 0, focused = 0, closing = 0, notified = 0;
    bool reverse = false, hidden = false, disconnected = false, motion_available = false, dirty = false;
    bool undo_mapping = false, problem = false, touch_click_overlay = false;
    bool restore_allowed = true, resume_failed = false, quit_failed = false;
    bool busy = false;
    float busy_progress = -1.f;
    std::string busy_title;
    std::string busy_detail;
    std::string message;
    Cue cue = Cue::None;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    static constexpr const char* symptoms[]{"audio", "input", "softlock"};
    static constexpr const char* symptom_names[]{"Audio", "Input", "Softlock"};
    platform::tester::UploadProgress report{};
    bool submitting = false, pending_upload = false;
    bool replay_ready = false, preparing_replay = false;
    uint32_t attached_frames = 0;
    bool audio_playing = false;
    unsigned replay_progress = 0;
    uint64_t recording_started_ms = 0, recording_bytes = 0, memory_bytes = 0;
    uint64_t sample_ms = 0, sample_bytes = 0;
    double recording_mib_s = 0;
    void UpdateRecording(uint64_t ms, uint64_t bytes, uint64_t buffered);
    bool SavingReplay() const {
        return submitting && report.phase == platform::tester::UploadPhase::Saving;
    }
    unsigned pictures_encoded = 0;
    uint64_t loop_start = 0;
    unsigned loop_base = 0;
    bool loop_paused = false;
    StepInput step_input{};
    static constexpr unsigned kMinFlickerFrames = 6, kMaxFlickerFrames = 60,
                              kFlickerFrames = kMinFlickerFrames, kAudioFrames = 60;
    unsigned flicker_frames = kFlickerFrames;
    unsigned FlickerFrames() const {
        return flicker_frames < kMinFlickerFrames ? kMinFlickerFrames :
               flicker_frames > kMaxFlickerFrames ? kMaxFlickerFrames : flicker_frames;
    }
    bool Looping() const {
        return page == Page::ReportReview && report_action == Action::ReportFlicker && replay_ready;
    }
    unsigned LoopIndex() const {
        const auto total = FlickerFrames();
        const auto ticks = loop_paused || time < loop_start ? 0 : (time - loop_start) / 250;
        return unsigned((loop_base + ticks) % total);
    }
    bool Sequence() const { return report_action == Action::ReportFlicker || AudioReview(); }
    bool AudioReview() const {
        return page == Page::ReportReview && report_action == Action::ReportAudioSoftlock &&
               symptom == 0;
    }
    StepInput SelectedInputs() const {
        return page == Page::ReportBug || (page == Page::ReportReview && Sequence()) ? step_input : StepInput{};
    }
    unsigned ReplayFrames() const {
        if (AudioReview()) return kAudioFrames;
        if (report_action == Action::ReportAudioSoftlock) return 0;
        return report_action == Action::ReportFlicker ? FlickerFrames() : 1u;
    }
    bool writing_note = false;
    JardinKeyboard note_editor;
    std::u16string report_note;
    Action report_action = Action::None;
    int symptom = 0;
    bool ReportStatusAvailable() const {
        return submitting || pending_upload || report.state != platform::tester::UploadState::Idle;
    }
    bool Received() const {
        using State = platform::tester::UploadState;
        return report.state == State::Done || report.state == State::Partial;
    }
    bool CleanupOnly() const { return !submitting && pending_upload && Received(); }
    void SetDelivery(bool sending, bool pending);
#endif

private:
    void Select(int index);
    void Push(Page p, int index = 0);
    void Pop();
    void Leave(Action action);
    void Assign(int index);
    void Remember();
    void ChangeColor(int delta);
    bool Adjust(int by);
    void Move(int direction);
    void Activate();
    void Back();
    int Initial(Page p, int index) const;

    std::array<Route, 8> routes_{};
    int depth_ = 0;
    Action command_ = Action::None, leaving_ = Action::None;
    uint32_t last_ = 0;
    uint64_t repeat_at_ = 0, holding_ = 0;
    int repeat_ = -1;
    bool release_ = true, had_map_ = false;
    PadMap last_map_{};
};

// Debounce on real samples, independent of HID service read frequency.
class Shortcuts {
public:
    struct Result {
        bool open = false, cycle_overlay = false, accelerated = false;
        uint32_t consume = 0;
    };
    Result Poll(uint64_t ms, uint32_t raw, uint32_t chord, unsigned overlay, bool allow_hold, bool captured);
    void ReleaseGate() { gated_ = true; }

private:
    bool gated_ = false, chord_down_ = false, pair_down_ = false, pair_blocked_ = false, touch_down_ = false,
         touch_blocked_ = false, accelerated_ = false;
    uint64_t pair_start_ = 0;
};

} // namespace mariachii::ui::sol

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/quick_menu.h"

#include <algorithm>
#include <cmath>

namespace mariachii::ui::sol {
namespace {
constexpr int Wrap(int n, int count) { return (n % count + count) % count; }
constexpr uint32_t Pad(int button) { return PadMap::masks[button]; }
constexpr int kUp = 12, kDown = 13, kLeft = 14, kRight = 15;
} // namespace

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
std::string StepInput::Summary(bool compact) const {
    std::string out;
    unsigned n = 0;
    auto append = [&](const char* label, const char* d = nullptr) {
        if (n++ >= 2) return;
        if (!out.empty()) out += " + ";
        out += label;
        if (d) out += std::string(" ") + d;
    };
    constexpr const char* names[]{"D-pad", "L", "R"};
    for (unsigned i = 0; i != 3; ++i)
        if (dir[i] && dir[i] < std::size(directions)) append(names[i], directions[dir[i]]);
    for (unsigned i = 0; i < std::size(bits); ++i)
        if (Pressed(i)) append(buttons[i]);
    if (compact && n > 1) return std::to_string(n) + " inputs";
    if (n > 2) out += " +" + std::to_string(n - 2);
    return n ? out : "No inputs";
}
#endif

Shortcuts::Result Shortcuts::Poll(uint64_t ms, uint32_t raw, uint32_t chord, unsigned overlay, bool allow_hold,
                                  bool captured) {
    Result result{};
    if (gated_ || captured) {
        gated_ = raw != 0;
        chord_down_ = pair_down_ = pair_blocked_ = accelerated_ = touch_down_ = touch_blocked_ = false;
        result.consume = raw;
        return result;
    }
    const bool menu = chord && (raw & chord) == chord;
    const bool pair = (raw & 6) == 6;
    const bool touch = (raw & PadMap::touch) != 0;
    result.open = menu && !chord_down_;
    chord_down_ = menu;
    if (menu) result.consume |= chord;
    if (pair) {
        if (!pair_down_) pair_start_ = ms;
        pair_blocked_ |= menu;
        accelerated_ = allow_hold && !pair_blocked_ && ms >= pair_start_ && ms - pair_start_ >= kHoldSpeedMs;
        if (allow_hold || overlay == 0) result.consume |= 6;
    } else {
        // A slow frame may leave no held sample at the boundary. Do not
        // mistake that hold for a tap when the next sample is the release.
        if (pair_down_ && !menu && !pair_blocked_ && !accelerated_ && overlay == 0 && ms >= pair_start_ &&
            (!allow_hold || ms - pair_start_ < kHoldSpeedMs)) result.cycle_overlay = true;
        pair_blocked_ = accelerated_ = false;
    }
    pair_down_ = pair;
    result.accelerated = accelerated_;
    if (touch) {
        touch_blocked_ |= menu;
        if (overlay == 1) result.consume |= PadMap::touch;
    } else {
        if (touch_down_ && !menu && !touch_blocked_ && overlay == 1) result.cycle_overlay = true;
        touch_blocked_ = false;
    }
    touch_down_ = touch;
    return result;
}

int Menu::Latest() const {
    int newest = -1;
    for (int i = 0; i < kSlots; ++i)
        if (slots[i].Used() && (newest < 0 || slots[i].created > slots[newest].created)) newest = i;
    return newest;
}

int Menu::Suggested() const {
    int oldest = -1;
    for (int i = 0; i < kSlots; ++i) {
        if (!slots[i].Occupied()) return i;
        if (slots[i].Used() && (oldest < 0 || slots[i].created < slots[oldest].created)) oldest = i;
    }
    return oldest;
}

void Menu::FollowPicture(int index) {
    if (index < 0 || index >= shots) return;
    picture = index;
    gallery_page = picture / kSlots;
    if (page == Page::Gallery) focus = picture % kSlots;
    for (int i = 0; i < depth_; ++i)
        if (routes_[i].page == Page::Gallery) routes_[i].focus = picture % kSlots;
}

int Menu::GallerySize() const { return std::clamp(shots - gallery_page * kSlots, 0, kSlots); }

int Menu::Count() const {
    switch (page) {
    case Page::Main:
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        return 11;
#else
        return 10;
#endif
    case Page::Tools:
        return 9;
    case Page::Save:
    case Page::Load:
        return kSlots;
    case Page::Quit:
        return quit_failed && QuickResume() && !RetainsResume() ? 3 : 2;
    case Page::Continue:
        return 3;
    case Page::Confirm:
        return 2;
    case Page::Motion:
    case Page::Photo:
        return 5;
    case Page::Map:
        return 18;
    case Page::Assign:
        return 16;
    case Page::Gallery:
        return std::max(1, GallerySize() + (shots > kSlots));
    case Page::Shot:
        return 3;
    case Page::Help:
        return 1;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    case Page::StepInputs:
        return 17;
    case Page::ReportBug:
        return ReportStatusAvailable() ? 6 : 5;
    case Page::Delivery:
        if (report.storage_blocked || SavingReplay()) return 1;
        return submitting || CleanupOnly() || report.interrupted_capture || report.needs_review ? 2 :
               pending_upload ? 3 : 1;
    case Page::ReportReview:
        return 5;
#endif
    }
    return 1;
}

bool Menu::Enabled(int index) const {
    if (index < 0 || index >= Count()) return false;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (page == Page::ReportBug && index < 4) return !submitting && !pending_upload;
    if (page == Page::ReportReview) {
        if (preparing_replay) return false;
        if (index == 0)
            return (report_action == Action::ReportAudioSoftlock || report_action == Action::ReportFlicker) &&
                   !replay_ready;
        if (index == 1) return !replay_ready && Sequence();
        if (index == 4 && Sequence() && !replay_ready) return false;
    }
    if (page == Page::ReportReview && index >= 3) return !submitting && !pending_upload && !preparing_replay;
#endif
    if (!StatesAvailable() && page == Page::Main && (index == 1 || index == 2)) return false;
    if (page == Page::Main && index == 2) return CanRestore() && Latest() >= 0;
    if (page == Page::Load) return CanRestore() && slots[index].Used();
    if (page == Page::Continue && index == 0) return CanRestore() && resume.Used();
    if (page == Page::Tools && index == 5) return CanRestore();
    return true;
}

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void Menu::UpdateRecording(uint64_t ms, uint64_t bytes, uint64_t buffered) {
    recording_bytes = bytes;
    memory_bytes = std::min(bytes, buffered);
    if (ms < sample_ms || bytes < sample_bytes || !sample_ms) {
        sample_ms = ms;
        sample_bytes = bytes;
        recording_mib_s = 0;
    } else if (ms - sample_ms >= 1000) {
        recording_mib_s = double(bytes - sample_bytes) / 1048576. * 1000. / double(ms - sample_ms);
        sample_ms = ms;
        sample_bytes = bytes;
    }
}

void Menu::SetDelivery(bool sending, bool pending) {
    if (page == Page::Delivery && SavingReplay() && focus != 0) Select(0);
    if (sending == submitting && pending == pending_upload) return;
    submitting = sending;
    pending_upload = pending;
    // An asynchronous result can change the very same row from Cancel to
    // Retry. Require neutral input before another action is possible.
    if (page == Page::Confirm && confirm == Action::DiscardUpload && (!pending || sending))
        Pop();
    if (page == Page::Delivery || page == Page::ReportBug) {
        Select(page == Page::ReportBug && ReportStatusAvailable() ? 5 : 0);
        holding_ = 0;
        release_ = true;
    }
}
#endif

int Menu::Initial(Page p, int index) const {
    if (p == Page::Save && index < 0) return std::max(0, Suggested());
    if (p == Page::Load && index < 0) return std::max(0, Latest());
    if (p == Page::Assign) return prefs.map.Source(Target());
    return std::max(0, index);
}

void Menu::Open(uint64_t now, uint64_t game_ms, bool continuing) {
    time = opened = now;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    writing_note = false;
    step_input = {};
    loop_start = 0;
    attached_frames = replay_progress = 0;
    audio_playing = false;
    replay_ready = preparing_replay = false;
    flicker_frames = kFlickerFrames;
    report_note.clear();
    note_editor = {};
#endif
    elapsed = game_ms;
    depth_ = 0;
    last_ = 0;
    release_ = true;
    command_ = leaving_ = Action::None;
    closing = 0;
    undo_mapping = disconnected = false;
    message.clear();
    resume_failed = quit_failed = false;
    // The preference controls new saves. A retained session still merits
    // an explicit choice, including after a failed preference write.
    Change(continuing && CanRestore() && resume.Occupied() ? Page::Continue : Page::Main);
    cue = Cue::Open;
}

void Menu::Change(Page p, int index, bool back) {
    if ((!StatesAvailable() && (p == Page::Save || (p == Page::Confirm && confirm == Action::Save))) ||
        (!CanRestore() && (p == Page::Load || p == Page::Continue ||
             (p == Page::Confirm && (confirm == Action::Load || confirm == Action::DiscardResume))))) {
        p = Page::Main;
        index = 0;
    }
    page = p;
    changed = focused = time;
    hidden = false;
    reverse = back;
    holding_ = 0;
    repeat_ = -1;
    previous = -1;
    yaw = pitch = 0;
    focus = std::min(Initial(page, index), Count() - 1);
    if (!Enabled(focus)) {
        for (int i = 0; i < Count(); ++i)
            if (Enabled(i)) {
                focus = i;
                break;
            }
    }
    if (p == Page::Map && focus > 0 && focus <= 16) binding = focus - 1;
    if (p == Page::Save || p == Page::Load) slot = focus;
    cue = back ? Cue::Back : Cue::Accept;
}

void Menu::Push(Page p, int index) {
    if (depth_ >= int(routes_.size())) return;
    routes_[depth_++] = {page, focus};
    Change(p, index);
}
void Menu::Pop() {
    if (!depth_) return;
    const auto route = routes_[--depth_];
    Change(route.page, route.focus, true);
}
void Menu::Select(int index) {
    if (focus == index || !Enabled(index)) return;
    previous = focus;
    focus = index;
    if (page == Page::Map && index > 0 && index <= 16) binding = index - 1;
    if (page == Page::Save || page == Page::Load) slot = index;
    yaw = pitch = 0;
    focused = time;
    holding_ = 0;
    cue = Cue::Move;
}
float Menu::QuitProgress() const { return holding_ ? std::min(1.f, float(time - holding_) / kHoldMs) : 0; }
void Menu::Toast(const char* text, bool error) {
    notified = time;
    message = text;
    problem = error;
    cue = error ? Cue::Error : Cue::Saved;
}
void Menu::Leave(Action action) {
    leaving_ = action;
    closing = time;
    cue = Cue::Back;
}
void Menu::Back() {
    if (hidden) {
        hidden = false;
        return;
    }
    if (depth_) {
        Pop();
        return;
    }
    if (page == Page::Continue) {
        Select(1);
        return;
    }
    if (page != Page::Main)
        Change(Page::Main, 0, true);
    else
        Leave(Action::Resume);
}
void Menu::Remember() {
    last_map_ = prefs.map;
    had_map_ = prefs.custom;
    undo_mapping = true;
    dirty = true;
}
void Menu::Assign(int index) {
    if (index != int(prefs.map.Source(Target()))) {
        Remember();
        prefs.map.Assign(index, Target());
        prefs.custom = prefs.map.target != profile.target;
        Pop();
        Toast("Controls updated");
    } else
        Pop();
}
void Menu::ChangeColor(int delta) {
    int& color = prefs.finish[prefs.model];
    color = Wrap(Finish() + delta, FinishCount());
    dirty = true;
    cue = Cue::Switch;
}

bool Menu::Adjust(int by) {
    bool persist = true;
    switch (page) {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    case Page::StepInputs:
        if (focus >= 3) return false;
        step_input.dir[focus] = uint8_t(Wrap(step_input.dir[focus] + by, int(std::size(StepInput::directions))));
        persist = false;
        break;
    case Page::ReportReview:
        if (!Enabled(focus)) return false;
        if (focus == 0 && report_action == Action::ReportAudioSoftlock) {
            symptom = Wrap(symptom + by, 3);
        } else if (focus == 0 && report_action == Action::ReportFlicker) {
            const unsigned cur = FlickerFrames();
            const unsigned next = unsigned(std::clamp(int(cur) + by, int(kMinFlickerFrames), int(kMaxFlickerFrames)));
            if (next == cur) return false;
            flicker_frames = next;
        } else return false;
        persist = false;
        break;
#endif
    case Page::Main:
        switch (focus) {
        case 3:
            speed = Rate(Wrap(int(speed) + by, 4));
            persist = false;
            break;
        case 4:
            prefs.touch = Touch(Wrap(int(prefs.touch) + by, 3));
            break;
        case 5:
            prefs.rumble = std::clamp(prefs.rumble + 5 * by, 0, 100);
            break;
        case 6:
            prefs.gyro = std::clamp(prefs.gyro + 5 * by, 0, 200);
            break;
        default:
            return false;
        }
        break;
    case Page::Tools:
        switch (focus) {
        case 4:
            prefs.hold_speed = !prefs.hold_speed;
            break;
        case 5:
            if (!CanRestore()) return false;
            prefs.quick_resume = !prefs.quick_resume;
            break;
        case 6:
            sleep = Wrap(sleep + by, 4);
            persist = false;
            break;
        case 7:
            pace = Pace(Wrap(int(pace) + by, 4));
            persist = false;
            break;
        default:
            return false;
        }
        break;
    case Page::Motion:
        if (focus == 0)
            prefs.gyro = std::clamp(prefs.gyro + by * 5, 0, 200);
        else if (focus == 2)
            prefs.shake = Wrap(prefs.shake + by, 4);
        else if (focus == 3)
            prefs.rumble = std::clamp(prefs.rumble + by * 5, 0, 100);
        else
            return false;
        break;
    case Page::Map:
        if (focus != 0) return false;
        prefs.model = Wrap(prefs.model + by, 3);
        yaw = pitch = 0;
        break;
    case Page::Photo:
        if (focus == 0)
            photo.zoom = std::clamp(photo.zoom + by * 5, 100, 220);
        else if (focus == 1)
            photo.filter = Filter(Wrap(int(photo.filter) + by, 4));
        else if (focus == 2)
            photo.show_controls = !photo.show_controls;
        else
            return false;
        persist = false;
        break;
    case Page::Gallery:
        if (shots <= kSlots || focus != GallerySize()) return false;
        gallery_page = Wrap(gallery_page + by, (shots + 5) / 6);
        Change(Page::Gallery, GallerySize(), by < 0);
        persist = false;
        break;
    default:
        return false;
    }
    dirty |= persist;
    cue = Cue::Switch;
    return true;
}

void Menu::Move(int direction) {
    const bool horizontal = direction >= kLeft;
    const int by = direction == kUp || direction == kLeft ? -1 : 1;
    if (horizontal && Adjust(by)) return;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (horizontal && Looping()) {
        loop_base = unsigned(Wrap(int(LoopIndex()) + by, int(FlickerFrames())));
        loop_paused = true;
        cue = Cue::Switch;
        return;
    }
    if (page == Page::StepInputs) {
        if (focus < 3) {
            if (!horizontal) Select(focus == 0 && by < 0 ? 16 : focus + by);
        } else if (focus < 15) {
            const int col = (focus - 3) % 4;
            if (horizontal) Select(focus - col + Wrap(col + by, 4));
            else if (focus < 7 && by < 0) Select(2);
            else if (focus >= 11 && by > 0) Select(15 + int(col >= 2));
            else Select(focus + by * 4);
        } else if (horizontal) Select(31 - focus);
        else Select(by < 0 ? (focus == 15 ? 11 : 13) : 0);
        return;
    }
    if (horizontal && ((page == Page::ReportBug && focus == 4) ||
                       (page == Page::ReportReview && focus == 1 && Sequence() && Enabled(1)))) {
        Push(Page::StepInputs);
        return;
    }
#endif
    if (page == Page::Main) {
        if (horizontal) {
            if (focus == 1 || focus == 2) Select(3 - focus);
            return;
        }
        if (focus == 1 && by > 0) {
            Select(3);
            return;
        }
        if (focus == 2 && by < 0) {
            Select(0);
            return;
        }
        if (focus == 3 && by < 0 && Enabled(1)) {
            Select(1);
            return;
        }
    }
    if (Mapping()) {
        const bool map = page == Page::Map;
        if (map && (focus == 0 || focus == 17)) {
            if (!horizontal) Select(focus == 0 ? (by > 0 ? 1 : 17) : (by > 0 ? 0 : 15));
        } else if (horizontal)
            Select(((focus - int(map)) ^ 1) + int(map));
        else
            Select(map ? std::clamp(focus + 2 * by, 0, 17) : Wrap(focus + 2 * by, 16));
        return;
    }
    if (IsGrid()) {
        const int n = Count();
        if (horizontal) {
            if (Enabled(focus ^ 1) && (page != Page::Gallery || (focus ^ 1) < GallerySize())) Select(focus ^ 1);
            return;
        }
        const int rows = (n + 1) / 2;
        const bool pager = page == Page::Gallery && shots > kSlots;
        const int cards = pager ? n - 1 : n;
        const int total = pager ? (cards + 1) / 2 + 1 : rows;
        int start = focus == cards ? total - 1 : focus / 2;
        for (int i = 1; i <= total; ++i) {
            int row = Wrap(start + i * by, total);
            if (pager && row == total - 1) {
                Select(cards);
                break;
            }
            int cell = row * 2 + (focus & 1);
            if (cell < cards && Enabled(cell)) {
                Select(cell);
                break;
            }
            if ((cell ^ 1) < cards && Enabled(cell ^ 1)) {
                Select(cell ^ 1);
                break;
            }
        }
        return;
    }
    if (horizontal) return;
    for (int i = 1; i <= Count(); ++i) {
        const int next = Wrap(focus + i * by, Count());
        if (Enabled(next)) {
            Select(next);
            break;
        }
    }
}

void Menu::Activate() {
    if (hidden) {
        command_ = Action::Screenshot;
        return;
    }
    if (!Enabled(focus)) return;
    cue = Cue::Accept;
    switch (page) {
    case Page::Main:
        switch (focus) {
        case 0:
            Leave(Action::Resume);
            break;
        case 1:
            Push(Page::Save, -1);
            break;
        case 2:
            Push(Page::Load, -1);
            break;
        case 5:
            Push(Page::Motion, 4);
            break;
        case 6:
            Push(Page::Motion, 1);
            break;
        case 7:
            Push(Page::Map, 1);
            break;
        case 8:
            command_ = Action::Screenshot;
            break;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        case 9:
            Push(Page::ReportBug, submitting || pending_upload ? 5 : 0);
            break;
        case 10:
            Push(Page::Quit);
            break;
#else
        case 9:
            Push(Page::Quit);
            break;
#endif
        default:
            Adjust(1);
            break;
        }
        break;
    case Page::Save:
        if (slots[slot].status == SlotStatus::Unreadable)
            Toast("This slot can’t be read. Choose another slot.", true);
        else if (!slots[slot].Occupied())
            command_ = Action::Save;
        else {
            confirm = Action::Save;
            Push(Page::Confirm);
        }
        break;
    case Page::Load:
        confirm = Action::Load;
        Push(Page::Confirm);
        break;
    case Page::Confirm:
        if (focus == 0)
            Back();
        else
            command_ = confirm;
        break;
    case Page::Tools:
        switch (focus) {
        case 0:
            command_ = Action::Advance;
            break;
        case 1:
            photo = {};
            Push(Page::Photo);
            break;
        case 2:
            gallery_page = 0;
            Push(Page::Gallery);
            break;
        case 3:
            Push(Page::Motion);
            break;
        case 8:
            Push(Page::Help);
            break;
        default:
            Adjust(1);
            break;
        }
        break;
    case Page::Quit:
        if (!focus)
            Leave(Action::Resume);
        else
            holding_ = time;
        break;
    case Page::Motion:
        if (focus < 2)
            command_ = Action::Neutral;
        else if (focus == 2)
            Adjust(1);
        else
            command_ = Action::Test;
        break;
    case Page::Map:
        if (focus == 0)
            Adjust(1);
        else if (focus == 17) {
            Remember();
            prefs.map = profile;
            prefs.custom = false;
            Select(1);
            Toast("Profile controls restored");
        } else
            Push(Page::Assign);
        break;
    case Page::Assign:
        Assign(focus);
        break;
    case Page::Photo:
        if (focus == 4)
            command_ = Action::Screenshot;
        else if (focus == 3)
            photo.u = photo.v = .5f;
        else
            Adjust(1);
        break;
    case Page::Gallery:
        if (!shots)
            command_ = Action::Screenshot;
        else if (focus == GallerySize())
            Adjust(1);
        else {
            picture = gallery_page * kSlots + focus;
            Push(Page::Shot);
        }
        break;
    case Page::Shot:
        if (focus == 0)
            command_ = Action::Export;
        else if (focus == 1)
            Back();
        else {
            confirm = Action::Remove;
            Push(Page::Confirm);
        }
        break;
    case Page::Help:
        Back();
        break;
    case Page::Continue:
        if (focus == 2) {
            confirm = Action::DiscardResume;
            Push(Page::Confirm);
        } else {
            command_ = focus == 0 ? Action::Continue : Action::Fresh;
        }
        break;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    case Page::StepInputs:
        if (focus < 3) Adjust(1);
        else if (focus < 15) {
            step_input.held ^= uint16_t(1u << StepInput::bits[focus - 3]);
            cue = Cue::Switch;
        } else if (focus == 15) {
            step_input = {};
            cue = Cue::Switch;
        } else Pop();
        break;
    case Page::ReportBug:
        if (focus == 4) {
            command_ = Action::Advance;
        } else if (focus == 5) {
            Push(Page::Delivery);
        } else {
            constexpr Action reports[]{Action::ReportGraphics, Action::ReportFlicker,
                                       Action::ReportPerf, Action::ReportAudioSoftlock};
            report_action = reports[focus];
            symptom = 0;
            flicker_frames = kFlickerFrames;
            replay_ready = preparing_replay = false;
            report_note.clear();
            attached_frames = replay_progress = 0;
            audio_playing = false;
            Push(Page::ReportReview, focus == 3 ? 0 : focus == 1 ? 3 : 2);
        }
        break;
    case Page::ReportReview:
        if (!Enabled(focus)) break;
        if (focus == 0 && report_action == Action::ReportFlicker) {
            const unsigned cur = FlickerFrames();
            flicker_frames = cur >= kMaxFlickerFrames ? kMinFlickerFrames
                                                      : std::min(kMaxFlickerFrames, cur + 6u);
            cue = Cue::Switch;
        } else if (focus == 1 && Sequence()) Push(Page::StepInputs);
        else if (focus <= 1) Adjust(1);
        else if (focus == 2) {
            note_editor = {};
            note_editor.Bind(PadMap::Default(false));
            note_editor.maximum = 160;
            note_editor.hint = u"Describe the problem without personal information";
            note_editor.submit_label = u"Add note";
            note_editor.Open(time * 1000000);
            note_editor.SetText(report_note, report_note.size());
            writing_note = true;
        } else if (focus == 3) {
            if (!ReplayFrames()) Back();
            else command_ = replay_ready ? Action::RemoveReplay : Action::CaptureReplay;
        }
        else command_ = report_action;
        break;
    case Page::Delivery:
        if (focus == 0) Back();
        else if (submitting && !SavingReplay()) command_ = Action::CancelUpload;
        else if (focus == 1 && !CleanupOnly() && !report.interrupted_capture && !report.needs_review)
            command_ = Action::RetryUpload;
        else {
            confirm = Action::DiscardUpload;
            Push(Page::Confirm);
        }
        break;
#endif
    }
}

Action Menu::Tick(uint64_t now, Input in) {
    now = std::max(now, time);
    const float dt = std::min(.05f, float(now - time) * .001f);
    time = now;
    cue = Cue::None;
    command_ = Action::None;
    if (closing) return now - closing < 190 ? Action::None : leaving_;
    if (now - notified > (problem ? 6000u : 3300u)) {
        message.clear();
        undo_mapping = false;
    }
    if (!in.connected) {
        holding_ = 0;
        release_ = disconnected = true;
        return Action::None;
    }
    disconnected = false;
    if (release_) {
        release_ = in.held || std::abs(in.left_x) > .45f || std::abs(in.left_y) > .45f;
        last_ = in.held;
        repeat_ = -1;
        return Action::None;
    }
    const uint32_t pressed = in.held & ~last_;
    last_ = in.held;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (page == Page::ReportReview && preparing_replay) {
        release_ = true;
        return Action::None;
    }
    if (page == Page::Delivery && focus >= Count()) Select(0);
    if (writing_note) {
        platform::PadSample pad{};
        pad.connected = 1;
        pad.buttons = in.held;
        pad.left_x = uint8_t(std::clamp(128.f + 127.f * in.left_x, 0.f, 255.f));
        pad.left_y = uint8_t(std::clamp(128.f + 127.f * in.left_y, 0.f, 255.f));
        pad.right_x = pad.right_y = 128;
        const auto key = note_editor.Update(pad, now * 1000000);
        if (key == JardinKeyboard::Action::Submit || key == JardinKeyboard::Action::Cancel) {
            if (key == JardinKeyboard::Action::Submit) report_note = note_editor.text;
            writing_note = false;
            note_editor = {};
            release_ = true;
            cue = Cue::Back;
        } else if (key == JardinKeyboard::Action::Changed) cue = Cue::Accept;
        else if (key == JardinKeyboard::Action::Moved) cue = Cue::Move;
        return Action::None;
    }
#endif
    if (!(in.held & Pad(0))) holding_ = 0;
    const bool chord_pressed = chord && (in.held & chord) == chord && (pressed & chord);
    if (chord_pressed && page != Page::Continue &&
        !(page == Page::Confirm && confirm == Action::DiscardResume)) {
        holding_ = 0;
        Leave(Action::Resume);
        return Action::None;
    }
    if (page == Page::Assign) {
        if (pressed & PadMap::touch)
            Back();
        else
            for (int i = 0; i < 16; ++i)
                if (pressed & Pad(i)) {
                    Assign(i);
                    release_ = true;
                    break;
                }
        return Action::None;
    }
    if (page == Page::Map) {
        yaw += in.right_x * dt * 3.6f;
        pitch = std::clamp(pitch + in.right_y * dt * 2.4f, -1.5f, 1.5f);
    }
    if (page == Page::Photo) {
        photo.u = std::clamp(photo.u + in.right_x * dt * .85f, 0.f, 1.f);
        photo.v = std::clamp(photo.v + in.right_y * dt * .85f, 0.f, 1.f);
    }
    const int direction = in.held & Pad(kUp) || in.left_y < -.62f     ? kUp
                          : in.held & Pad(kDown) || in.left_y > .62f  ? kDown
                          : in.held & Pad(kLeft) || in.left_x < -.62f ? kLeft
                          : in.held & Pad(kRight) || in.left_x > .62f ? kRight
                                                                      : -1;
    if (pressed & Pad(1))
        Back();
    else if (holding_) {
        if (direction != -1 || (pressed & ~Pad(0)))
            holding_ = 0;
        else if (QuitProgress() >= 1.f) {
            command_ = LeavingWithoutResume() ? Action::QuitWithoutResume : Action::Quit;
            holding_ = 0;
            release_ = true;
        }
    } else if (pressed & Pad(0))
        Activate();
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    else if ((pressed & Pad(2)) && ((page == Page::ReportBug && focus == 4) ||
             (page == Page::ReportReview && Sequence() && Enabled(1))))
        Push(Page::StepInputs);
    else if (Looping() && (pressed & Pad(3))) {
        loop_base = LoopIndex();
        loop_start = time;
        loop_paused = !loop_paused;
        cue = Cue::Switch;
    }
    else if (AudioReview() && attached_frames && (pressed & Pad(3)))
        command_ = Action::PreviewAudio;
#endif
    else if (page == Page::Map && (pressed & (Pad(4) | Pad(5))))
        ChangeColor(pressed & Pad(4) ? -1 : 1);
    else if (page == Page::Map && (pressed & Pad(2)) && undo_mapping) {
        prefs.map = last_map_;
        prefs.custom = had_map_;
        dirty = true;
        undo_mapping = false;
        Toast("Previous controls restored");
    } else if (page == Page::Main && (pressed & Pad(5)))
        Push(Page::Tools);
    else if (page == Page::Tools && (pressed & (Pad(4) | Pad(5))))
        Back();
    else if ((pressed & Pad(7)) && page != Page::Confirm && page != Page::Continue)
        command_ = Action::Screenshot;
    else if (page == Page::Photo && (pressed & Pad(2)))
        hidden = !hidden;
    else if (page == Page::Main && (pressed & Pad(3)))
        Push(Page::Help);
    else if (page == Page::Main && (pressed & Pad(2))) {
        prefs.sounds = !prefs.sounds;
        dirty = true;
        Toast(prefs.sounds ? "Menu sounds on" : "Menu sounds off");
    } else if (page == Page::Main && (pressed & Pad(6))) {
        photo = {};
        Push(Page::Photo);
        hidden = true;
    } else if (!hidden && direction != -1 && (direction != repeat_ || now >= repeat_at_)) {
        repeat_at_ = now + (direction == repeat_ ? 108 : 346);
        Move(direction);
    }
    repeat_ = direction;
    return command_;
}

void Menu::Completed(Action action, bool success, const char* detail) {
    release_ = true;
    if (!success) {
        if (page == Page::Confirm) Pop();
        if (page == Page::Quit) {
            quit_failed = action == Action::Quit;
            Select(0);
        }
        if (page == Page::Continue && action == Action::Continue) resume_failed = true;
        Toast(detail && *detail ? detail : "Couldn’t complete this action", true);
        return;
    }
    switch (action) {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    case Action::ReportGraphics:
    case Action::ReportFlicker:
    case Action::ReportPerf:
    case Action::ReportAudioSoftlock:
        // Replace Review in place. Back from a receipt must never land on Send.
        replay_ready = preparing_replay = false;
        report_note.clear();
        Change(Page::Delivery);
        break;
    case Action::PreviewAudio:
        cue = Cue::None;
        break;
    case Action::CaptureReplay:
        Select(4);
        loop_start = time;
        loop_base = 0;
        loop_paused = false;
        Toast(AudioReview() ? "Audio attached · Listen before sending" : "Replay attached · Review before sending");
        break;
    case Action::RemoveReplay:
        replay_ready = false;
        Toast(AudioReview() ? "Recording removed" : "Replay removed");
        break;
    case Action::DiscardUpload:
        // The client may already have dismissed the confirmation when it
        // removed the pending file. Stay on the original receipt.
        if (page == Page::Confirm) Pop();
        Select(0);
        Toast("Local copy removed");
        break;
    case Action::RetryUpload:
    case Action::CancelUpload:
        Select(0);
        break;
#endif
    case Action::Save:
    case Action::Load:
        depth_ = 0;
        Change(Page::Main, action == Action::Save ? 1 : 2, true);
        Toast(action == Action::Save ? "State saved" : "State loaded");
        break;
    case Action::Advance:
        break;
    case Action::Screenshot:
        Toast("Screenshot saved");
        break;
    case Action::Remove:
        Pop();
        Pop();
        gallery_page = std::min(gallery_page, std::max(0, (shots - 1) / kSlots));
        Change(Page::Gallery, 0, true);
        Toast("Screenshot deleted");
        break;
    case Action::Export:
        Toast("PNG copied to USB");
        break;
    case Action::Neutral:
        Toast("Neutral position set");
        dirty = true;
        break;
    case Action::Test:
        Toast("Rumble test");
        break;
    case Action::DiscardResume:
        if (page == Page::Confirm) Pop();
        resume = {};
        Leave(Action::Resume);
        break;
    case Action::Continue:
    case Action::Fresh:
        Leave(Action::Resume);
        break;
    default:
        break;
    }
}
} // namespace mariachii::ui::sol

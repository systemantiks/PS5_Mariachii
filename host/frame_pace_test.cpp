// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/frame_pace.h"
#include "kernel/ipc_hle_internal.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace mariachii::kernel;

namespace {

int g_failures = 0;
int g_checks = 0;

void Check(bool cond, const char* name) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", name);
    }
}

constexpr uint64_t kDisplayNs = 16'683'350ull; // one 59.94 Hz refresh

struct Run {
    double fps = 0;
    uint64_t frames = 0;
    uint64_t longest_ns = 0;
};

// One guest presenting back to back for `span_ns`. Each frame costs `work_ns`
// and is then held with the rule both present paths use: the next frame is due
// `interval` vsync ticks after the last, and a late frame is due at once.
Run Play(uint32_t target_fps, uint32_t guest_interval, uint32_t guest_hz, uint64_t work_ns, uint64_t span_ns) {
    const uint64_t tick_ns = kDisplayNs / frame_pace::TickMultiplier(target_fps);
    const frame_pace::Cadence cadence = frame_pace::Resolve(target_fps, guest_interval, guest_hz);
    const uint32_t interval = cadence.hz == 30u ? cadence.swap_interval * 2u : cadence.swap_interval;
    Run run;
    uint64_t now = tick_ns, last_done = tick_ns, second_done = 0, pace_last = 0;
    while (now < span_ns) {
        now += work_ns;
        uint64_t cur_vt = now / tick_ns;
        uint64_t target_vt = pace_last ? pace_last + interval : cur_vt;
        if (cur_vt > target_vt) target_vt = cur_vt;
        if (cur_vt < target_vt) {
            now = target_vt * tick_ns;
            cur_vt = target_vt;
        }
        pace_last = ipc_internal::NextPaceVsyncTick(target_vt, cur_vt, interval);
        if (now - last_done > run.longest_ns) run.longest_ns = now - last_done;
        last_done = now;
        // The first frame has no predecessor to be paced against.
        if (++run.frames == 2) second_done = now;
    }
    if (run.frames > 2) {
        run.fps = static_cast<double>(run.frames - 2) * 1e9 / static_cast<double>(last_done - second_done);
    }
    return run;
}

bool Near(double value, double want, double slack) { return std::fabs(value - want) <= slack; }

void TestChoices() {
    Check(frame_pace::Sanitize(0) == 0 && frame_pace::Sanitize(30) == 30 && frame_pace::Sanitize(60) == 60 &&
              frame_pace::Sanitize(120) == 120,
          "the four choices are kept");
    for (uint32_t fps = 1; fps < 400; ++fps) {
        if (fps == 30 || fps == 60 || fps == 120) continue;
        Check(frame_pace::Sanitize(fps) == 0, "any other rate means the game's own cadence");
        Check(frame_pace::TickMultiplier(fps) == 1, "only 120 adds vsync ticks");
    }
    Check(frame_pace::TickMultiplier(120) == 2, "120 needs two ticks per display period");
}

void TestGameDefaultIsUntouched() {
    for (uint32_t interval = 1; interval <= 4; ++interval) {
        for (uint32_t hz : {30u, 50u, 60u, 90u, 120u, 240u}) {
            const auto c = frame_pace::Resolve(0, interval, hz);
            Check(c.swap_interval == interval && c.hz == hz, "no target passes the guest request through");
        }
    }
    Check(frame_pace::DropThresholdMs(1, 60, 1) == 18.5, "60 Hz keeps its late-frame allowance");
    Check(frame_pace::DropThresholdMs(1, 120, 1) == 18.5 && frame_pace::DropThresholdMs(1, 240, 1) == 18.5,
          "faster guest requests keep the allowance they had");
    Check(Near(frame_pace::DropThresholdMs(2, 60, 1), 35.33, .01) &&
              Near(frame_pace::DropThresholdMs(1, 30, 1), 35.33, .01),
          "30 FPS allows 2 ms over its interval");
}

void TestTargetsOverrideTheGuest() {
    Check(frame_pace::ReleaseFence(1, 1) == 0, "first single-interval frame has no predecessor");
    Check(frame_pace::ReleaseFence(1, 0) == 0, "no release without an issued fence");
    Check(frame_pace::Resolve(30, 1, 60).swap_interval == 2 && frame_pace::ReleaseFence(1, 7) == 6,
          "forcing 30 preserves single-interval buffer overlap");
    Check(frame_pace::Resolve(60, 2, 60).swap_interval == 1 && frame_pace::ReleaseFence(2, 8) == 8,
          "forcing 60 cannot release a two-interval buffer early");
    for (uint32_t interval = 1; interval <= 4; ++interval) {
        for (uint32_t hz : {30u, 50u, 60u, 90u, 120u, 240u}) {
            for (uint32_t fps : {30u, 60u, 120u}) {
                const auto c = frame_pace::Resolve(fps, interval, hz);
                Check(c.hz == 60u, "a target always paces on vsync ticks");
                Check(frame_pace::MilliHz(c, frame_pace::TickMultiplier(fps)) == fps * 1000u,
                      "a target sets the cadence whatever the guest asked for");
            }
        }
    }
    Check(Near(frame_pace::DropThresholdMs(1, 60, 2), 10.33, .01), "120 FPS allows 2 ms over its interval");
}

void TestCadence() {
    constexpr uint64_t kSpan = 20'000'000'000ull;
    constexpr uint64_t kFast = 3'000'000ull;
    const double refresh = 1e9 / static_cast<double>(kDisplayNs);
    // A guest asking for two refreshes per frame, as 30 FPS titles do.
    Check(Near(Play(0, 2, 60, kFast, kSpan).fps, refresh / 2, .05), "game default keeps 30 FPS");
    Check(Near(Play(30, 2, 60, kFast, kSpan).fps, refresh / 2, .05), "30 holds a 30 FPS title");
    Check(Near(Play(60, 2, 60, kFast, kSpan).fps, refresh, .05), "60 lifts a 30 FPS title to one frame per tick");
    Check(Near(Play(120, 2, 60, kFast, kSpan).fps, refresh * 2, .1), "120 needs the faster tick as well");
    // A guest asking for every refresh.
    Check(Near(Play(0, 1, 60, kFast, kSpan).fps, refresh, .05), "game default keeps 60 FPS");
    Check(Near(Play(30, 1, 60, kFast, kSpan).fps, refresh / 2, .05), "30 holds a 60 FPS title back");
    Check(Near(Play(120, 1, 60, kFast, kSpan).fps, refresh * 2, .1), "120 doubles a 60 FPS title");
    // A guest that states 30 Hz rather than a swap interval of two.
    Check(Near(Play(0, 1, 30, kFast, kSpan).fps, refresh / 2, .05), "a 30 Hz request is two ticks");
    Check(Near(Play(60, 1, 30, kFast, kSpan).fps, refresh, .05), "60 overrides a 30 Hz request");
}

void TestLateFrames() {
    constexpr uint64_t kSpan = 20'000'000'000ull;
    // Work that does not fit the target: every frame is still produced and
    // paced as soon as it is ready. Nothing is skipped to catch up.
    const Run slow120 = Play(120, 2, 60, 12'000'000ull, kSpan);
    Check(Near(slow120.fps, 1000.0 / 12.0, .2), "12 ms of work under a 120 target runs at its own speed");
    Check(slow120.longest_ns <= 12'000'000ull, "a late frame is not held for another tick");
    const Run slow60 = Play(60, 2, 60, 20'000'000ull, kSpan);
    Check(Near(slow60.fps, 50.0, .2) && slow60.longest_ns <= 20'000'000ull, "20 ms of work under a 60 target");
    // One long frame costs its own time only. The cadence resumes on the next tick.
    const Run steady = Play(60, 2, 60, 3'000'000ull, kSpan);
    Check(steady.longest_ns <= kDisplayNs, "a steady 60 never waits more than one tick");
}

// Small deterministic jitter source, in [-range, +range].
struct Jitter {
    uint32_t state = 0x2545F491u;
    int64_t Next(int64_t range) {
        state = state * 1664525u + 1013904223u;
        return static_cast<int64_t>((state >> 4) % static_cast<uint32_t>(2 * range + 1)) - range;
    }
};

void TestDisplayPeriods() {
    constexpr uint64_t kTickNs = kDisplayNs / 2u;
    constexpr uint64_t kEarlyNs = kDisplayNs / 4u;
    constexpr uint64_t kStartNs = 1'000'000'000ull;
    // Fast forward passes no allowance and keeps the strict rule it always had.
    {
        Jitter gaps;
        uint64_t now = kStartNs, next = 0, old_next = 0;
        bool same = true;
        for (int i = 0; i < 20000; ++i) {
            now += static_cast<uint64_t>(15'500'000 + gaps.Next(15'000'000));
            const bool old_offscreen = now < old_next;
            if (!old_offscreen) {
                if (!old_next || now - old_next >= kDisplayNs) old_next = now;
                old_next += kDisplayNs;
            }
            const bool shown = frame_pace::TakeDisplayPeriod(now, kDisplayNs, 0, &next);
            same = same && shown == !old_offscreen && next == old_next;
        }
        Check(same, "no allowance is the fast forward rule");
    }
    // 120 frames per second on a 59.94 Hz display, each up to 2 ms off its tick.
    for (const uint64_t early : {kEarlyNs, uint64_t{0}}) {
        Jitter jitter;
        uint64_t next = 0, shown = 0;
        bool alternates = true, last = false;
        constexpr int kFrames = 12000;
        for (int i = 0; i < kFrames; ++i) {
            const uint64_t now = kStartNs + static_cast<uint64_t>(i) * kTickNs +
                                 static_cast<uint64_t>(2'000'000 + jitter.Next(2'000'000));
            const bool flip = frame_pace::TakeDisplayPeriod(now, kDisplayNs, early, &next);
            if (i != 0 && flip == last) alternates = false;
            last = flip;
            shown += flip;
        }
        if (early != 0) {
            Check(alternates && shown == kFrames / 2, "a 120 target shows exactly every second frame");
        } else {
            Check(!alternates, "the strict rule would pick frames by jitter");
            Check(shown <= kFrames / 2, "and never more than one per display period");
        }
    }
    // Between the display rate and twice it: no more than one flip per period.
    {
        constexpr uint64_t kFrameNs = 13'333'333ull; // 75 frames per second
        constexpr int kFrames = 7500;
        uint64_t next = 0, shown = 0;
        for (int i = 0; i < kFrames; ++i) {
            shown += frame_pace::TakeDisplayPeriod(kStartNs + static_cast<uint64_t>(i) * kFrameNs, kDisplayNs,
                                                   kEarlyNs, &next);
        }
        const uint64_t span = static_cast<uint64_t>(kFrames) * kFrameNs;
        Check(shown <= (span + kEarlyNs) / kDisplayNs + 1u, "flips never outrun the display");
        Check(shown >= span / kDisplayNs - span / kDisplayNs / 20u, "and the display is kept fed");
    }
    // A guest slower than the display has every frame shown.
    {
        uint64_t next = 0;
        bool all = true;
        for (int i = 0; i < 1000; ++i) {
            all = all && frame_pace::TakeDisplayPeriod(kStartNs + static_cast<uint64_t>(i) * 25'000'000ull, kDisplayNs,
                                                       kEarlyNs, &next);
        }
        Check(all, "frames slower than the display are all shown");
    }
}

} // namespace

int main() {
    TestChoices();
    TestGameDefaultIsUntouched();
    TestTargetsOverrideTheGuest();
    TestCadence();
    TestLateFrames();
    TestDisplayPeriods();
    std::printf("frame_pace: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

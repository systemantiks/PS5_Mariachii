// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

// Target frame rate: a benchmark control that replaces the cadence a guest
// asks for with a fixed one. Only the cadence changes. The guest clock, the
// audio rate and the refresh rate the display reports all stay as they are, so
// a title that advances its simulation once per frame runs faster or slower.
namespace mariachii::kernel::frame_pace {

// 0 keeps the guest's own swap interval and refresh request.
constexpr uint32_t Sanitize(uint32_t fps) { return (fps == 30u || fps == 60u || fps == 120u) ? fps : 0u; }

// Guests are paced in vsync ticks. A tick is one 60 Hz display period, and
// 120 needs two per period: no whole number of 60 Hz ticks is that short.
constexpr uint32_t TickMultiplier(uint32_t fps) { return fps == 120u ? 2u : 1u; }

struct Cadence {
    uint32_t swap_interval; // vsync ticks a frame is held for
    uint32_t hz;            // 60: paced on vsync ticks (30: two ticks per interval)
};

// The target controls when a flip completes. The guest's original interval
// controls which completion its buffer acquisition waits for.
constexpr uint32_t ReleaseFence(uint32_t guest_interval, uint32_t issued) {
    return guest_interval == 1u && issued ? issued - 1u : issued;
}

// The cadence a present is paced at. Without a target it is the guest's own.
constexpr Cadence Resolve(uint32_t target_fps, uint32_t guest_interval, uint32_t guest_hz) {
    switch (target_fps) {
    case 30u:
        return {2u, 60u};
    case 60u:
    case 120u:
        return {1u, 60u};
    default:
        return {guest_interval, guest_hz};
    }
}

// Frames per second a cadence asks for, in millihertz.
constexpr uint32_t MilliHz(Cadence c, uint32_t tick_multiplier) {
    return c.swap_interval ? (c.hz * tick_multiplier * 1000u) / c.swap_interval : 0u;
}

// A completed frame counts as late past this interval. The 60 Hz tick keeps
// its long-standing 18.5 ms allowance. A faster tick has no such history and
// gets the same 2 ms slack as every slower cadence.
constexpr double DropThresholdMs(uint32_t swap_interval, uint32_t hz, uint32_t tick_multiplier) {
    const double target_ms =
        (1000.0 * static_cast<double>(swap_interval)) / static_cast<double>(hz * tick_multiplier);
    return (tick_multiplier <= 1u && target_ms <= 17.5) ? 18.5 : (target_ms + 2.0);
}

// Frames can be produced faster than the display refreshes. Each display period
// then takes one physical flip, and the other frames complete without one.
// `next_ns` is the start of the next free period, 0 before the first flip. A
// frame up to `early_ns` ahead of it still takes it, so frames that arrive on
// the edge of a period are not chosen by jitter. Returns whether this frame
// is flipped.
constexpr bool TakeDisplayPeriod(uint64_t now_ns, uint64_t period_ns, uint64_t early_ns, uint64_t* next_ns) {
    if (now_ns + early_ns < *next_ns) return false;
    // A frame that took its period early leaves the period grid in place.
    if (*next_ns == 0u || (now_ns >= *next_ns && now_ns - *next_ns >= period_ns)) *next_ns = now_ns;
    *next_ns += period_ns;
    return true;
}

static_assert(Sanitize(0u) == 0u && Sanitize(30u) == 30u && Sanitize(60u) == 60u && Sanitize(120u) == 120u);
static_assert(Sanitize(1u) == 0u && Sanitize(59u) == 0u && Sanitize(90u) == 0u && Sanitize(240u) == 0u);
static_assert(TickMultiplier(0u) == 1u && TickMultiplier(30u) == 1u && TickMultiplier(60u) == 1u &&
              TickMultiplier(120u) == 2u);
// No target: the guest's request passes through untouched.
static_assert(Resolve(0u, 2u, 60u).swap_interval == 2u && Resolve(0u, 2u, 60u).hz == 60u);
static_assert(Resolve(0u, 1u, 30u).swap_interval == 1u && Resolve(0u, 1u, 30u).hz == 30u);
static_assert(Resolve(0u, 1u, 120u).swap_interval == 1u && Resolve(0u, 1u, 120u).hz == 120u);
// A target overrides every guest request, including ones paced by deadline.
static_assert(MilliHz(Resolve(30u, 1u, 60u), TickMultiplier(30u)) == 30'000u);
static_assert(MilliHz(Resolve(30u, 4u, 120u), TickMultiplier(30u)) == 30'000u);
static_assert(MilliHz(Resolve(60u, 2u, 60u), TickMultiplier(60u)) == 60'000u);
static_assert(MilliHz(Resolve(60u, 1u, 30u), TickMultiplier(60u)) == 60'000u);
static_assert(MilliHz(Resolve(120u, 2u, 60u), TickMultiplier(120u)) == 120'000u);
static_assert(MilliHz(Resolve(120u, 1u, 240u), TickMultiplier(120u)) == 120'000u);
static_assert(DropThresholdMs(1u, 60u, 1u) == 18.5);
static_assert(DropThresholdMs(2u, 60u, 1u) > 35.3 && DropThresholdMs(2u, 60u, 1u) < 35.4);
static_assert(DropThresholdMs(1u, 60u, 2u) > 10.3 && DropThresholdMs(1u, 60u, 2u) < 10.4);

} // namespace mariachii::kernel::frame_pace

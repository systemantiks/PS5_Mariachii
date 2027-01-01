// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/quick_view.h"
#include "ui/assets.h"
#include "ui/controller_finishes.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <utility>

#ifndef MARIACHII_DISPLAY_VERSION
#define MARIACHII_DISPLAY_VERSION "dev"
#endif

namespace mariachii::ui::sol {
namespace {
constexpr int glyphs = UiRenderer::kFirstArt, game = glyphs + 1, soft = game + 1, blur = soft + 1,
              adjusted = blur + 1;
constexpr int slot0 = adjusted + 1, slot_resume = slot0 + kSlots, gallery0 = slot_resume + 1,
              large = gallery0 + kSlots;
static_assert(large < UiRenderer::kHero - 1);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
constexpr int loop0 = large + 1;
static_assert(loop0 + 2 <= UiRenderer::kHero - 1);
#endif
constexpr auto L = TextAlign::Left, M = TextAlign::Center, R = TextAlign::Right;
constexpr auto ink = Color::Hex(0x28203c), muted = Color::Hex(0x664f69), red = Color::Hex(0xd22d24);
constexpr auto white = Color::Hex(0xfffdf6), gold = Color::Hex(0xffcf6b), empty = Color{0, 0, 0, 0};
constexpr float k = 4.f / 3, mid = 1111.f;
constexpr float x0 = 865.1f, y0 = 49.2f, w = 491.7f, h = 711.6f;
constexpr int rowX = 891, rowW = 440;
enum Icon {
    Play,
    Pause,
    Save,
    Load,
    Speed,
    TouchPad,
    Rumble,
    Gyro,
    Pad,
    Camera,
    Exit,
    Right,
    Left,
    Home,
    Clock,
    Check,
    Speaker,
    Mute,
    Full,
    Unfull,
    Cross,
    Help,
    Tools,
    Plus,
    Photo,
    Next,
    Moon,
    Focus,
    Back,
    Reset,
    Trash,
    Leaf,
    Sun,
    Gem
};
struct Sprite {
    float x, y, w, h;
};
constexpr Sprite hat{510, 10, 100, 80}, monarch{238, 4, 243, 228}, crown{214, 235, 126, 62},
    flowers{4, 232, 196, 152}, sprig{355, 242, 84, 77};
const char* Yes(bool on) { return on ? "On" : "Off"; }
const char* Physical(int i) { return i == 8 ? "Create" : PadMap::physical[i]; }
const char* Guest(int i) {
    constexpr const char* names[]{"B",        "A",          "Y",          "X",          "L",       "R",
                                  "ZL",       "ZR",         "Minus",      "Plus",       "L Stick", "R Stick",
                                  "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right"};
    return names[i];
}
std::string Number(const char* prefix, int value) {
    char b[40];
    std::snprintf(b, sizeof(b), "%s%02d", prefix, value);
    return b;
}
std::string Duration(uint64_t ms) {
    const auto sec = ms / 1000;
    return Number("", int(sec / 3600)) + Number(":", int(sec / 60 % 60)) + Number(":", int(sec % 60));
}
std::string Date(uint64_t ms) {
    const auto now = std::time(nullptr);
    std::time_t when = std::time_t(ms / 1000);
    std::tm a{}, b{};
    if (!localtime_r(&now, &a) || !localtime_r(&when, &b)) return "Saved";
    char out[48]{};
    std::strftime(out, sizeof(out),
                  a.tm_year == b.tm_year && a.tm_yday == b.tm_yday ? "Today · %H:%M" : "%b %d · %H:%M", &b);
    return out;
}

const char* SlotLabel(SlotStatus status) {
    switch (status) {
    case SlotStatus::Ready: return "Saved";
    case SlotStatus::Missing: return "Empty";
    case SlotStatus::Corrupt: return "Damaged";
    case SlotStatus::Incompatible: return "Incompatible";
    case SlotStatus::Unreadable: return "Unreadable";
    }
    return "Unavailable";
}

std::string SlotHint(const Menu& menu, bool load, int index) {
    if (!menu.StatesAvailable()) return "Unavailable";
    if (load && !menu.CanRestore()) return "Protected";
    if (index >= 0) return Number("Slot ", index + 1);
    return load ? "No saves" : "Check slots";
}

float Sat(float a) { return std::clamp(a, 0.f, 1.f); }
float Out(float a) {
    float s = 1 - Sat(a);
    return 1 - s * s * s;
}
float Smooth(float a) {
    a = Sat(a);
    return a * a * (3 - 2 * a);
}
Color H(uint32_t rgb, float alpha = 1) { return Color::Hex(rgb, alpha); }

class Painter {
    UiRenderer& r;
    const Menu& m;
    const Store& store;
    const std::string& title;
    float t, age, tab, selection, show, rumble, gyro, zoom;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    float flicker_frames = float(Menu::kFlickerFrames);
    int loop_slot = -1;
    int loop_count = 0;
#endif
    bool active = false;
    size_t mark = 0;
    int current = 0;

    void Box(float x, float y, float width, float height, float a, Color c, Color edge = empty, float thick = 0) {
        r.DrawRect(x * k, y * k, width * k, height * k, a * k, c, edge, thick * k);
    }
    void Line(float x, float y, float X, float Y, float thickness, Color c) {
        r.DrawLine(x * k, y * k, X * k, Y * k, thickness * k, c);
    }
    void Grad(float x, float y, float width, float height, float a, Color top, Color bottom, int d = 0) {
        r.DrawGradientRect(x * k, y * k, width * k, height * k, a * k, top, bottom, float(d));
    }
    void Shadow(float x, float y, float width, float height, float a, Color color, float softness) {
        r.DrawShadow(x * k, y * k, width * k, height * k, a * k, color, softness * k);
    }
    float Measure(const char* s, float px, bool bold = true) { return r.MeasureText(s, px * k, bold) / k; }
    void Text(float x, float y, const std::string& s, float px, Color color = ink, TextAlign align = L,
              float max = 0, bool bold = true) {
        if (max > 0) {
            const float measured = Measure(s.c_str(), px, bold);
            if (measured > max) px *= std::max(.81f, max / measured);
        }
        r.DrawText(x * k, (y - px * .69f) * k, s.c_str(), px * k, color, bold, align, max * k + (max ? 1 : 0));
    }
    size_t LineBreak(const std::string& msg, float px, float width, bool bold = true) {
        if (Measure(msg.c_str(), px, bold) <= width) return std::string::npos;
        const size_t mid = msg.size() / 2;
        const auto left = msg.rfind(' ', mid);
        const auto right = msg.find(' ', mid);
        if (right == std::string::npos) return left;
        return left == std::string::npos || right - mid < mid - left ? right : left;
    }
    void Glyph(int id, float x, float y, float side, Color color, float angle = 0) {
        const float u = (id % 8) * 72.f + 6, v = (id / 8) * 72.f + 6;
        r.DrawRegion(glyphs, (x - side * .5f) * k, (y - side * .5f) * k, side * k, side * k, 0, u / 576, v / 576,
                     (u + 60) / 576, (v + 60) / 576, color, angle);
    }
    void Art(Sprite src, float x, float y, float width, float angle = 0, float stretch = 1, float alpha = 1) {
        const float height = width * src.h / src.w;
        r.DrawRegion(UiRenderer::kOverlayTexId, (x + (1 - stretch) * width * .5f) * k, y * k, width * stretch * k,
                     height * k, 0, src.x / 640, src.y / 384, (src.x + src.w) / 640, (src.y + src.h) / 384,
                     H(0xffffff, alpha), angle);
    }
    void Key(float x, float y, int n, float size = 22) {
        const float a = size * .5f;
        Shadow(x - a, y - a + 1, size, size, a, H(0x4e112e, .16f), 3);
        Box(x - a, y - a, size, size, a, white);
        constexpr uint32_t color[]{0x2268de, 0xf52b42, 0xe45293, 0x008b86};
        r.DrawIcon(UiIcon(n), x * k, y * k, size * .79f * k, H(color[n]));
    }
    void Shoulder(float x, float y, const char* word, Color c, float size = 14) {
        const float width = std::max(size * 2.18f, Measure(word, size) + 7);
        Box(x - width * .5f, y - size * .71f, width, size * 1.42f, 5, empty, c, 1.15f);
        Text(x, y, word, size, c, M, width - 3);
    }
    void Frame(int texture, float x, float y, float width, float height, float rad = 12, bool photo = false) {
        if (r.Aspect(texture) <= 0) {
            Grad(x, y, width, height, rad, H(0x3f304a), H(0x221b39));
            Glyph(Photo, x + width * .5f, y + height * .5f, std::min(38.f, height * .52f), H(0xffedbc, .7f));
            return;
        }
        const float scale = photo ? 100.f / m.photo.zoom : 1.f;
        const float u = photo ? m.photo.u * (1 - scale) : 0, v = photo ? m.photo.v * (1 - scale) : 0;
        r.DrawRegion(texture, x * k, y * k, width * k, height * k, rad * k, u, v, u + scale, v + scale);
    }
    void Rule(float y, bool gem = true) {
        Grad(903, y, 195, 1, 0, empty, H(0xc36f38, .27f), 1);
        Grad(1124, y, 195, 1, 0, H(0xc36f38, .27f), empty, 1);
        if (gem)
            Glyph(Gem, mid, y, 11, H(0xcd713c));
        else
            Box(1098, y, 26, 1, 0, H(0xc36f38, .27f));
    }
    void Hot(float x, float y, float width, float height, float radius, bool card = false) {
        if (!active) {
            if (card) Box(x, y, width, height, radius, H(0xfffff7, .45f), H(0xdc7b53, .33f), 1);
            if (current == m.previous) Box(x, y, width, height, radius, H(0xec6c32, .17f * (1 - selection)));
            return;
        }
        float glow = 1.f - selection;
        Shadow(x, y + 3, width, height, radius, H(0x992323, .25f + glow * .08f), 8);
        Grad(x, y, width, height, radius, H(0xb7243d), H(0xe94c28), 2);
        Grad(x, y, width, height, radius, H(0xffad72, .12f + glow * .17f), H(0xb10f25, 0));
        Box(x + 3, y + 3, width - 6, height - 6, radius - 2, empty, H(0xffda9d, .25f), .9f);
    }
    void Start(int id, float x, float y, float width, float height, float radius = 16, bool card = false) {
        current = id;
        mark = r.Mark();
        active = m.focus == id;
        Hot(x, y, width, height, radius, card);
    }
    void End() {
        float a = Out((age - 72 - std::min(current, 9) * 21) / 233.f);
        if (m.changed != m.opened) a = Out((tab - std::min(current, 9) * 7) / 192.f);
        r.TransformFrom(mark, a * (m.Enabled(current) ? 1.f : .52f),
                        ((1 - a) * 13 + (active ? (1 - selection) * 2 : 0)) * k, 0);
    }
    void Row(int id, float y, int icon, const char* name, const std::string& val = {}, bool choice = false,
             bool arrow = false, float bar = -1, float height = 48, bool danger = false) {
        Start(id, rowX, y - height * .5f, rowW, height);
        const Color label = active ? white : danger ? H(0xb7242b) : ink;
        const Color value = active ? H(0xfff4d6) : muted;
        const bool home = m.page == Page::Main;
        Glyph(icon, 921, y, 25, active ? H(0xfff9db) : red);
        const float size = home && id == 0 ? 20 : 18.35f;
        const float avail = bar >= 0 ? 158 : choice ? 205 : arrow && !val.empty() ? 230 : val.empty() ? 340 : 247;
        Text(951, y, name, size, label, L, avail);
        if (bar >= 0) {
            const float p = 1115 + 129 * bar;
            Box(1112, y - 3, 135, 6, 3, active ? H(0xffedc2, .28f) : H(0xd77c48, .3f));
            Box(1112, y - 3, p - 1109, 6, 3, active ? H(0xffedbf) : H(0xe13d2a));
            Shadow(p - 9, y - 8, 18, 18, 9, H(0x661528, .25f), 3);
            Box(p - 9, y - 9, 18, 18, 9, active ? H(0xffedba) : H(0xd43328), white, 1.6f);
            Text(1313, y, val, 16.4f, value, R, 58);
        } else if (choice) {
            float half = std::max(58.f, Measure(val.c_str(), 16.3f) * .5f + 14);
            half = std::min(76.f, half);
            Glyph(Left, 1307 - 2 * half, y, 18, active ? white : H(0xac3d26));
            Glyph(Right, 1307, y, 18, active ? white : H(0xac3d26));
            Text(1307 - half, y, val, 16.3f, value, M, 2 * half - 22);
        } else {
            if (arrow) Glyph(Right, 1302, y, 18, active ? white : H(0x8e6e6a, .85f));
            if (val == "R2")
                Shoulder(1296, y, "R2", value);
            else if (!val.empty())
                Text(arrow ? 1283 : 1313, y, val, 16.35f, value, R, 130);
        }
        End();
    }
    void Button(int id, float y, int icon, const std::string& title, bool danger = false);
    void Header();
    void Decorations();
    void PausedFrame();
    void Dock();
    void Foot();
    void Main();
    void More();
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    void ReportBug();
    void StepInputs();
    void ReviewReport();
    void Delivery();
#endif
    void Grid();
    void Decision();
    void Framing();
    void Motion();
    void Controls();
    void Bind(float yaw, float pitch);
    void Shot();
    void Preview(int image, const std::string& caption, uint64_t elapsed);
    void Spell(float x, float y, int n, Color color, bool center = false, float px = 14);

public:
    Painter(UiRenderer& renderer, const Menu& menu, const Store& files, const std::string& game_title, float power,
            float sens, float scale
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
            , float flicker = float(Menu::kFlickerFrames), int shown_loop_slot = -1, int shown_loop_count = 0
#endif
            )
        : r(renderer), m(menu), store(files), title(game_title), t(float(m.time - m.opened) * .001f), age(t * 1000),
          tab(float(m.time - m.changed)), selection(Out(float(m.time - m.focused) / 170.f)),
          show(m.closing ? 1 - Smooth(float(m.time - m.closing) / 190.f) : Out(age / 420.f)), rumble(power),
          gyro(sens), zoom(scale)
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
          , flicker_frames(flicker), loop_slot(shown_loop_slot), loop_count(shown_loop_count)
#endif
    {}
    void Paint(float yaw, float pitch, uint64_t flash);
};

void Painter::Header() {
    Shadow(x0 - 2, y0 + 8, w + 4, h, 37, H(0x381223, .43f), 31);
    Box(x0 - 1, y0 - 1, w + 2, h + 2, 37, H(0xffcc73), H(0xb96331), 1.4f);
    Grad(x0, y0, w, h, 36, H(0xffffed), H(0xffdaaa), 2);
    Grad(x0, y0, w, h, 36, H(0xfffde6, .78f), H(0xffdda3, .05f));
    Grad(x0, y0, w, h, 36, H(0xfffdf5, .4f), H(0xffb98c, .1f), 1);
    Box(x0 + 6.5f, y0 + 6.5f, w - 13, h - 13, 30, empty, H(0xbc622e, .55f), 1.1f);
    r.DrawRegion(glyphs, 1145 * k, 57 * k, 208 * k, 193 * k, 19 * k, 300 / 576.f, 318 / 576.f, 550 / 576.f,
                 550 / 576.f, H(0xc97131, .18f));
    Art(hat, 899, 81, 31);
    Text(935, 92, "Mariachii", 17.3f, red);
    const float ver_x = 935.f + Measure("Mariachii", 17.3f) + 10.f;
    const float ver_max = std::max(60.f, (x0 + w - 28.f) - ver_x);
    Text(ver_x, 92, "·  " MARIACHII_DISPLAY_VERSION, 14.5f, H(0xb96331), L, ver_max);
    const char* word = kPageTitles[int(m.page)];
    if (m.page == Page::Confirm) {
        if (m.confirm == Action::Remove) word = "Delete shot?";
        if (m.confirm == Action::Load) word = "Load state?";
        if (m.confirm == Action::DiscardResume) word = "Discard resume?";
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (m.page == Page::Confirm && m.confirm == Action::DiscardUpload)
        word = m.report.interrupted_capture ? "Discard capture?" : "Local copy";
    if (m.page == Page::ReportReview && m.preparing_replay && !m.AudioReview())
        word = m.replay_progress == m.ReplayFrames() ? "Preparing Preview" : "Recording Replay";
#endif
    const float fs = std::min(37.7f, 37.7f * 326 / Measure(word, 37.7f));
    Text(901, 127, word, fs, ink, L, 326);
    const float right = 901 + Measure(word, fs);
    if (right < 1179) {
        Grad(right + 12, 126, 58, 1.2f, 0, empty, H(0xec7230, .69f), 1);
        Glyph(Gem, right + 76, 127, 15, H(0xe87532));
        Glyph(Gem, right + 89, 127, 7, H(0xe87532));
    }
}

void Painter::Decorations() {
    for (int i = 0; i < 14; ++i) {
        const float p = std::fmod(t / (4.9f + std::cos(float(i * 32))) + i * .698f, 1.f);
        const float fx = (i % 2 ? 1381.f : 842.f) + 13 * std::sin(i * 3.3f + p * 6.28f);
        const float fy = 724 - p * 642 + (i % 4 - 2) * 15;
        const float a = std::sin(p * 3.14159f) * .9f;
        if (i % 3)
            Glyph(Gem, fx, fy, 6 + 5 * a, H(0xffdb71, a), t * .45f + i);
        else
            r.DrawPetal(fx * k, fy * k, (8 + 6 * a) * k, t * .5f + i, H(0xffb54d, a), false);
    }
    Art(crown, 875, 27, 106, .02f * std::sin(t * 1.65f));
    Art(flowers, 817, 687, 126, .024f * std::sin(t * .91f));
    Art(sprig, 1295, 700, 83, -.039f * std::sin(t));
    const float flight = 1 - Out((age - 70) / 790.f);
    const float flap = std::pow(std::max(0.f, std::sin(t * 2.f)), 7.f);
    const float flick = .5f - .5f * std::cos(t * (flight > 0 ? 31.f : 22.f));
    const float s = 1 - .46f * flight;
    const float dx = -117 * flight, dy = 75 * flight + 2.1f * std::sin(t * 1.6f);
    Art(monarch, 1224 + dx, 13 + dy, 161 * s, -.84f * flight + .021f * std::sin(2.1f * t),
        1 - (flight * .52f + flap * .20f) * flick, Out(age / 295.f));
}

void Painter::PausedFrame() {
    // Use the clean pre-overlay surface. The low-resolution copies are only
    // for the background and must never become the evidence being reviewed.
    const float aspect = r.Aspect(game);
    if (aspect <= 0) return;
    const float width = std::min(756.f, 467.f * aspect), height = width / aspect;
    const float x = 428.f - width * .5f, y = 398.f - height * .5f;
    const auto mark = r.Mark();
    Shadow(x - 6, y + 2, width + 12, height + 12, 24, H(0x160b25, .56f), 34);
    Box(x - 6, y - 6, width + 12, height + 12, 24, H(0xfff4db), H(0xfffdf4), 1.6f);
    Box(x - 3, y - 3, width + 6, height + 6, 21, H(0x371e32), H(0xe59945), 1.4f);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (m.Looping() && loop_slot >= loop0 && r.Aspect(loop_slot) > 0) {
        const int total = loop_count > 0 ? loop_count : int(m.FlickerFrames());
        const int frame = int(m.LoopIndex()) % std::max(1, total);
        Frame(loop_slot, x, y, width, height, 18);
        const float cy = y + height + 42;
        Box(292, cy - 20, 272, 40, 20, H(0x21132b, .94f), H(0xffd487, .67f), 1);
        Glyph(m.loop_paused ? Pause : Play, 315, cy, 16, gold);
        Text(336, cy, std::to_string(frame + 1) + " / " + std::to_string(total), 16.5f, white, L, 72);
        if (total <= 8) {
            const float gap = 6.f;
            const float dot_w = std::min(16.f, (132.f - gap * float(total - 1)) / float(total));
            const float start_x = 414.f + (132.f - (dot_w * float(total) + gap * float(total - 1))) * .5f;
            for (int i = 0; i < total; ++i)
                Box(start_x + (dot_w + gap) * float(i), cy - 4, dot_w, 8, 4,
                    i == frame ? gold : H(0xfff4dd, .32f));
        } else {
            const float track_x = 416.f, track_w = 130.f;
            const float frac = total > 1 ? float(frame) / float(total - 1) : 1.f;
            Box(track_x, cy - 3.5f, track_w, 7, 3.5f, H(0xfff4dd, .26f));
            Box(track_x, cy - 3.5f, std::max(7.f, track_w * frac), 7, 3.5f, gold);
            const float knob = track_x + (track_w - 10.f) * frac;
            Box(knob, cy - 6.5f, 10, 13, 5, white);
        }
    } else
#endif
    {
        Frame(game, x, y, width, height, 18);
    }
    const float reveal = Out(age / 245.f);
    r.TransformFrom(mark, reveal, 0, (1.f - reveal) * 12.f * k);
}

void Painter::Dock() {
    const float y = 745;
    Box(56, y - 24, 227, 48, 24, H(0x18112a, .90f), H(0xffebc8, .19f), 1);
    Glyph(Pause, 83, y, 17, gold);
    Text(100, y, "Paused", 16.3f, white);
    Box(176, y - 11, 1, 22, 0, H(0xffffff, .24f));
    Text(229, y, Duration(m.elapsed), 16, H(0xfff7e6), M, 92, false);
    const int icons[]{Help, m.prefs.sounds ? Speaker : Mute, Full};
    for (int n = 0; n < 3; ++n) {
        const float x = 315 + n * 56;
        Box(x - 23.5f, y - 23.5f, 47, 47, 24, H(0x171029, .91f), H(0xffefde, .17f), 1);
        Glyph(icons[n], x, y, 21, white);
    }
}

void Painter::Foot() {
    Rule(700, false);
    const float y = 725;
    const bool main = m.page == Page::Main, mapping = m.page == Page::Map;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (m.page == Page::ReportReview && m.preparing_replay) {
        Text(mid, y, "Saved locally until you choose Send Report", 15, ink, M, 424);
        return;
    }
    if (m.page == Page::ReportBug && m.focus == 4) {
        Key(949, y, 0);
        Text(968, y, "Step", 15, ink);
        Key(1043, y, 2);
        Text(1062, y, "Frame inputs", 15, ink);
        Key(1217, y, 1);
        Text(1236, y, "Back", 15, ink);
        return;
    }
#endif
    if (main && m.focus == 4 && m.touch_click_overlay && m.prefs.touch == Touch::Mouse) {
        Text(mid, y, "Mouse click in use · Tap L3 + R3 for overlay", 14.3f, ink, M, 424);
        return;
    }
    if ((main && m.focus == 1 && m.StatesAvailable() && !m.CanRestore()) ||
        (m.page == Page::Tools && m.StatesAvailable() && !m.CanRestore() && m.focus == 5)) {
        Text(mid, y, "Loading is locked to protect your saves", 15, ink, M, 422);
        return;
    }
    if (m.page == Page::Tools && m.focus == 7) {
        Text(mid, y, "For benchmarking · Game speed may change", 15, ink, M, 422);
        return;
    }
    if (m.page == Page::Assign) {
        Text(mid, y, "Press a button   ·   Touchpad to cancel", 14, H(0x6b4441), M);
        return;
    }
    const auto label = mapping                   ? "Remap"
                       : m.page == Page::Save    ? "Save"
                       : m.page == Page::Load    ? "Load"
                       : m.page == Page::Help    ? "Done"
                       : m.page == Page::Gallery ? (m.shots ? "View" : "Capture")
                                                 : "Select";
    const char* side = main                    ? "Tools"
                       : m.page == Page::Tools ? "Menu"
                       : mapping               ? "Color"
                       : m.page == Page::Photo ? "Hide"
                                               : "";
    const float x = side[0] ? main ? 991 : 1003 : 1047;
    auto color = H(0x67413f);
    Key(x, y, 0);
    Text(x + 18, y, label, 14.6f, color);
    if (m.page == Page::Continue) {
        Text(x + 89, y, "Choose", 14.6f, color);
        return;
    }
    Key(x + 96, y, 1);
    Text(x + 114, y, main ? "Resume" : "Back", 14.6f, color);
    if (side[0]) {
        const float end = main ? 1196 : x + 187;
        if (m.page == Page::Photo)
            Key(end, y, 2);
        else
            Shoulder(end, y, m.page == Page::Tools ? "L1" : "R1", color, 13);
        Text(end + 18, y, side, 14.6f, color);
    }
}

void Painter::Main() {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    Row(0, 200, Play, "Resume Game", {}, false, true, -1, 48);
    const int latest = m.Latest();
    for (int i = 0; i < 2; ++i) {
        const int index = i ? latest : m.Suggested();
        const float x = 894 + i * 223;
        Start(1 + i, x, 236, 211, 65, 16, true);
        Frame(i && latest >= 0 ? slot0 + latest : game, x + 9, 244, 77, 49, 10);
        Text(x + 96, 257, i ? "Load State" : "Save State", 17.2f, active ? white : ink, L, 110);
        const Color fg = active ? white : red;
        Glyph(i ? Load : Save, x + 104, 282, 16, fg);
        Text(x + 117, 282, SlotHint(m, i != 0, index), 13.8f, fg, L, 90);
        End();
    }
    Rule(315);
    Row(3, 346, Speed, "Fast Forward", kRates[int(m.speed)], true, false, -1, 42);
    Row(4, 389, TouchPad, "Touchpad Mode", kTouches[int(m.prefs.touch)], true, false, -1, 42);
    Row(5, 432, Rumble, "Rumble", std::to_string(m.prefs.rumble) + "%", false, false, rumble / 100, 42);
    Row(6, 475, Gyro, "Gyroscope", std::to_string(m.prefs.gyro) + "%", false, false, gyro / 200, 42);
    Row(7, 518, Pad, "Controller Mapping", {}, false, true, -1, 42);
    Row(8, 561, Camera, "Screenshot", "R2", false, false, -1, 42);
    Rule(595);
    Row(9, 624, Tools, "Report Bug", m.submitting ? "In progress" : m.CleanupOnly() ? "Uploaded" :
        m.report.needs_review ? "Check receipt" : m.report.interrupted_capture ? "Interrupted" :
        m.pending_upload ? "Retry" : "",
        false, true, -1, 44);
    Row(10, 670, Exit, "Quit to Launcher", {}, false, true, -1, 44, true);
#else
    Row(0, 202, Play, "Resume Game", {}, false, true, -1, 53);
    const int latest = m.Latest();
    for (int i = 0; i < 2; ++i) {
        const int index = i ? latest : m.Suggested();
        const float x = 894 + i * 223;
        Start(1 + i, x, 241, 211, 67, 16, true);
        Frame(i && latest >= 0 ? slot0 + latest : game, x + 9, 249, 77, 51, 10);
        Text(x + 96, 262, i ? "Load State" : "Save State", 17.2f, active ? white : ink, L, 110);
        const Color fg = active ? white : red;
        Glyph(i ? Load : Save, x + 104, 288, 16, fg);
        Text(x + 117, 288, SlotHint(m, i != 0, index), 13.8f, fg, L, 90);
        End();
    }
    Rule(323);
    Row(3, 356, Speed, "Fast Forward", kRates[int(m.speed)], true);
    Row(4, 405, TouchPad, "Touchpad Mode", kTouches[int(m.prefs.touch)], true);
    Row(5, 454, Rumble, "Rumble", std::to_string(m.prefs.rumble) + "%", false, false, rumble / 100);
    Row(6, 503, Gyro, "Gyroscope", std::to_string(m.prefs.gyro) + "%", false, false, gyro / 200);
    Row(7, 552, Pad, "Controller Mapping", {}, false, true);
    Row(8, 601, Camera, "Screenshot", "R2");
    Rule(633);
    Row(9, 666, Exit, "Quit to Launcher", {}, false, true, -1, 48, true);
#endif
}
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void Painter::ReportBug() {
    struct CardSpec {
        int icon;
        const char* title;
        const char* subtitle;
    };
    constexpr CardSpec cards[4]{
        {Photo, "Graphics Issue", "Broken lighting, shadows, colors, missing geometry"},
        {Gem, "Flicker", "Catch flashes or shadows that come and go"},
        {Speed, "Performance / Stutter", "The game slows down, jumps or briefly freezes"},
        {Speaker, "Audio / Input / Softlock", "Record sound, report a control issue or a stuck game"},
    };
    for (int i = 0; i < 4; ++i) {
        const float y = (m.ReportStatusAvailable() ? 162.f : 186.f) +
                        static_cast<float>(i) * (m.ReportStatusAvailable() ? 98.f : 102.f);
        Start(i, rowX, y, rowW, 92.f, 16.f, true);
        const Color label = active ? white : ink;
        const Color sub = active ? H(0xfff4d6) : muted;
        Glyph(cards[i].icon, 922.f, y + 46.f, 26.f, active ? H(0xfff9db) : red);
        Text(952.f, y + 32.f, cards[i].title, 18.5f, label, L, 330.f);
        Text(952.f, y + 61.f, m.Enabled(i) ? cards[i].subtitle : "Finish your pending report first",
             14.0f, sub, L, 335.f, false);
        if (m.Enabled(i)) Glyph(Right, 1304.f, y + 46.f, 18.f, active ? white : H(0x8e6e6a, .85f));
        End();
    }
    Rule(m.ReportStatusAvailable() ? 561.f : 606.f);
    Row(4, m.ReportStatusAvailable() ? 596.f : 650.f, Next, "Step 1 Frame",
        m.step_input.Active() ? m.step_input.Summary(true) : "Set inputs", false, true);
    if (m.ReportStatusAvailable()) {
        using State = platform::tester::UploadState;
        std::string status;
        if (m.Received()) status = m.report.state == State::Done ? "Sent" : "Partially sent";
        else if (m.SavingReplay()) status = "Saving for retry";
        else if (m.submitting) status = m.report.bytes_total && m.report.state == State::Uploading ?
            std::to_string(m.report.percent) + "%" : "In progress";
        else if (m.report.needs_review) status = "Unconfirmed";
        else if (m.report.state == State::Canceled) status = "Canceled";
        else status = "Not sent";
        Row(5, 654, m.Received() ? Check : Gem, "Report Status", status, false, true);
    }
}
void Painter::StepInputs() {
    Text(mid, 178, "Hold these controls on player 1 while advancing.", 16, muted, M, 423, false);
    constexpr const char* labels[]{"D-pad", "Left stick", "Right stick"};
    for (int i = 0; i < 3; ++i)
        Row(i, 229.f + 55.f * i, i == 0 ? Plus : Pad, labels[i],
            StepInput::directions[m.step_input.dir[i]], true);
    Rule(377);
    Text(mid, 404, "Choose any combination of buttons", 16, ink, M);
    for (int i = 0; i < 12; ++i) {
        const float x = 896 + 110.f * (i % 4), y = 428 + 54.f * (i / 4);
        const bool on = m.step_input.Pressed(i);
        Start(i + 3, x, y, 100, 46, 15, true);
        if (on && !active) Box(x, y, 100, 46, 15, H(0xe0f7ea), H(0x209378), 1.25f);
        const auto color = active ? white : on ? H(0x096452) : ink;
        if (on) Glyph(Check, x + 19, y + 23, 18, color);
        Text(x + (on ? 56 : 50), y + 23, StepInput::buttons[i], 18.5f, color, M, 65);
        End();
    }
    Text(mid, 611, m.step_input.Summary(), 16.5f, muted, M, 420);
    for (int i = 0; i < 2; ++i) {
        const float cx = mid + (i ? 111.f : -111.f);
        Start(15 + i, cx - 105, 638, 210, 46, 16, true);
        const auto color = active ? white : i ? H(0x096452) : ink;
        Glyph(i ? Check : Reset, cx - 44, 661, 20, color);
        Text(cx + 10, 661, i ? "Done" : "Clear all", 17, color, M);
        End();
    }
}
void Painter::ReviewReport() {
    const bool other = m.report_action == Action::ReportAudioSoftlock;
    const bool audio = m.AudioReview(), burst = m.report_action == Action::ReportFlicker;
    const auto name = other ? Menu::symptom_names[m.symptom] : burst ? "Flicker" :
                      m.report_action == Action::ReportPerf ? "Performance / Stutter" : "Graphics Issue";
    if (m.preparing_replay && !audio && m.ReplayFrames()) {
        const auto count = m.ReplayFrames();
        const bool finishing = m.replay_progress >= count;
        const auto elapsed = m.time - std::min(m.recording_started_ms, m.time);
        const float left = mid - 193;
        Text(mid, 199, name, 21, ink, M, 409);
        Text(mid, 239, burst ? "Selected inputs  ·  " + m.step_input.Summary() : "Single frame",
             16.5f, muted, M, 407);
        Shadow(left - 16, 288, 418, 213, 22, H(0xa84d17, .13f), 15);
        Box(left - 16, 282, 418, 213, 22, H(0xfffdf3), H(0xf2bd82), 1);
        Glyph(finishing ? Photo : Clock, left + 19, 324, 25, red);
        const auto label = finishing ? "Preparing pictures" :
            "Frame " + std::to_string(m.replay_progress + 1) + " of " + std::to_string(count);
        Text(left + 42, 324, label, 22, ink, L, 228);
        Text(mid + 179, 324, Duration(elapsed), 17, muted, R, 106);
        // Only completed steps are filled. The sweep marks work in progress,
        // since the final compressed size isn't known until recording ends.
        if (count <= 12) {
            const float segment = (360.f - 6.f * (count - 1)) / count;
            for (unsigned i = 0; i < count; ++i) {
                const float x = mid - 180 + i * (segment + 6);
                Box(x, 362, segment, 14, 7, H(0xefdcc0));
                if (i < m.replay_progress) Grad(x, 362, segment, 14, 7, red, H(0xf57329), 1);
                else if (i == m.replay_progress) {
                    const float glow = segment * .44f;
                    const float offset = (segment - glow) * (.5f - .5f * std::cos(t * 3.5f));
                    Grad(x + offset, 362, glow, 14, 7, H(0xff993c), H(0xffcd49), 1);
                }
            }
        } else {
            const float bar_x = mid - 180.f, bar_w = 360.f;
            Box(bar_x, 362, bar_w, 14, 7, H(0xefdcc0));
            const float done_w = bar_w * std::min(1.f, float(m.replay_progress) / float(count));
            if (done_w > 0.f) Grad(bar_x, 362, std::max(14.f, done_w), 14, 7, red, H(0xf57329), 1);
            if (m.replay_progress < count) {
                const float rem_x = bar_x + done_w;
                const float rem_w = std::max(0.f, bar_w - done_w);
                const float glow = std::min(rem_w, 42.f);
                if (glow >= 6.f) {
                    const float offset = (rem_w - glow) * (.5f - .5f * std::cos(t * 3.5f));
                    Grad(rem_x + offset, 362, glow, 14, 7, H(0xff993c), H(0xffcd49), 1);
                }
            }
        }
        char size[64];
        std::snprintf(size, sizeof(size), "%.1f MiB recorded", m.recording_bytes / 1048576.);
        Text(mid, 408, size, 23, red, M, 380);
        const bool overflow = m.recording_bytes > m.memory_bytes;
        if (finishing) {
            Text(mid, 455, std::to_string(m.pictures_encoded) + " of " +
                 std::to_string(count) + " pictures ready", 16, muted, M, 378);
        } else if (!m.recording_bytes) {
            Text(mid, 455, "Reading the game scene…", 16, muted, M, 378);
        } else {
            const char* where = overflow ? "Saving overflow locally" : "Recording in memory";
            if (m.recording_mib_s > 0)
                std::snprintf(size, sizeof(size), "%s  ·  %.1f MiB/s", where, m.recording_mib_s);
            else std::snprintf(size, sizeof(size), "%s…", where);
            Text(mid, 455, size, 16.5f, muted, M, 382);
        }
        Rule(540);
        Text(mid, 582, overflow ? "Large scenes can take longer to save." :
             burst ? "The first frame can take the longest." : "Large scenes can take longer.",
             18, ink, M, 424);
        Text(mid, 622, burst ? "You can review the loop before sending." :
             "You can review the report before sending.", 16.5f, muted, M, 424, false);
        return;
    }
    const unsigned flicker_count = m.FlickerFrames();
    if (other) {
        const auto icon = audio ? Speaker : m.symptom == 1 ? Pad : Pause;
        Row(0, 190, icon, "Problem", name, !m.replay_ready);
    } else if (burst && !m.replay_ready) {
        const float frac = std::clamp(
            (flicker_frames - float(Menu::kMinFlickerFrames)) /
                float(Menu::kMaxFlickerFrames - Menu::kMinFlickerFrames),
            0.f, 1.f);
        Row(0, 190, Gem, "Flicker frames", std::to_string(flicker_count), false, false, frac);
    } else {
        Text(mid, 190, burst ? ("Flicker · " + std::to_string(flicker_count) + " frames") : std::string(name),
             22, ink, M, 416);
    }
    const std::string description = audio ? "Missing sound, crackling or music out of sync" :
        other && m.symptom == 1 ? "A button or stick does the wrong thing or doesn’t respond" :
        other ? "The game is stuck and you can’t continue" :
        burst ? ("Watch " + std::to_string(flicker_count) + " new frames for flashes or disappearing details") :
        m.report_action == Action::ReportPerf ? "Tell us where the game slowed down or stuttered" :
        "Point out missing objects, odd colors or broken shadows";
    Text(mid, 241, description, 16.5f, muted, M, 424, false);
    if (m.Sequence()) {
        if (!m.replay_ready) Row(1, 300, Pad, "Frame inputs", m.step_input.Summary(true), false, true);
        else Text(mid, 300, "Selected inputs  ·  " + m.step_input.Summary(), 17, ink, M, 416);
    } else if (!other) {
        Text(mid, 300, m.replay_ready ? "Paused picture and replay attached" : "Paused picture attached",
             17, ink, M, 416);
    } else {
        Text(mid, 300, m.symptom == 1 ? "Include what you pressed in your note." :
             "Report it here without resuming the game.", 16.5f, ink, M, 414);
    }
    Row(2, 356, Plus, m.report_note.empty() ? "Add an optional note" : "Edit note",
        m.report_note.empty() ? "" : KeyboardUtf8(m.report_note), false, true);
    Rule(397);
    if (m.Looping() || (audio && m.attached_frames)) {
        Key(952, 428, 3);
        if (burst)
            Text(972, 428, m.loop_paused ? "Play loop   ·   Left / Right to step" :
                 "Pause loop   ·   Left / Right to step", 16.2f, ink, L, 340);
        else {
            char label[64];
            std::snprintf(label, sizeof(label), "%s   ·   %.2f s of game audio",
                          m.audio_playing ? "Stop" : "Listen", m.attached_frames / 48000.);
            Text(972, 428, label, 16.2f, ink, L, 340);
        }
    } else {
        const std::string lead = m.preparing_replay ? "Recording game sound…" :
             audio ? "Record game sound for 60 new frames." :
             burst ? ("Advance " + std::to_string(flicker_count) + " frames, then check the loop.") :
             m.replay_ready ? "Check the replay before sending." :
             "Send the picture on the left. Stay paused.";
        Text(mid, 428, lead, 17, ink, M, 421);
    }
    const std::string detail = audio ? "Paused image and game audio. No microphone." :
         burst ? ("Paused image, " + std::to_string(flicker_count) + " frames and a replay.") :
         "Includes your note, title, build, timing and controls.";
    Text(mid, 458, detail, 15, muted, M, 421, false);
    Text(mid, 483, m.Sequence() ? "Includes your note, selected inputs and timing." :
         !m.ReplayFrames() ? "Includes device and game activity at the pause." :
         "A replay may include parts of game memory.", 15, muted, M, 421, false);
    Text(mid, 509, burst ? "Replays sent to the private hub may contain game memory." :
         "Only Send Report shares this with the private tester hub.", 14.5f, muted, M, 425, false);
    if (!m.ReplayFrames()) Button(3, 576, Back, "Cancel");
    else if (m.preparing_replay) Button(3, 576, Clock, "Recording audio…");
    else if (m.replay_ready) Button(3, 576, Trash, audio ? "Remove Recording" : "Remove Replay");
    else Button(3, 576, audio ? Speaker : Next, audio ? "Record Audio · 60 Frames" :
                burst ? ("Capture Flicker · " + std::to_string(flicker_count) + " Frames") :
                "Capture Replay · Advance 1 Frame");
    Button(4, 644, Gem, "Send Report");
}
void Painter::Delivery() {
    using State = platform::tester::UploadState;
    using Phase = platform::tester::UploadPhase;
    const auto& p = m.report;
    const bool sending = m.submitting && !m.Received();
    const bool paused = p.paused_only && p.paused_fallback;
    const auto seconds = [&](uint64_t since) {
        return since && m.time > since / 1000000 ? (m.time - since / 1000000) / 1000 : 0ull;
    };
    const auto size = [](uint64_t bytes) {
        char s[32];
        if (bytes >= 1048576) std::snprintf(s, sizeof(s), "%.1f MB", bytes / 1048576.);
        else if (bytes >= 1024) std::snprintf(s, sizeof(s), "%.1f KB", bytes / 1024.);
        else std::snprintf(s, sizeof(s), "%u B", static_cast<unsigned>(bytes));
        return std::string(s);
    };
    const char* heading = "No report in progress";
    switch (p.state) {
    case State::Idle: break;
    case State::Capturing: heading = "Preparing report"; break;
    case State::Compressing: heading = "Preparing replay"; break;
    case State::Uploading:
        heading = p.phase == Phase::Saving ? "Saving for retry" :
                  p.phase == Phase::Preparing ? "Preparing report" :
                  p.phase == Phase::Connecting ? "Connecting to the hub" :
                  p.phase == Phase::Confirming ? "Confirming delivery" :
                  !p.report_id.empty() ? "Sending replay" : "Sending report";
        break;
    case State::Done: heading = "Report sent"; break;
    case State::Partial: heading = "Report sent · Partial"; break;
    case State::Retryable: heading = "Saved for retry"; break;
    case State::Canceled: heading = "Upload canceled"; break;
    case State::Failed: heading = "Couldn’t send report"; break;
    }
    if (!m.submitting && m.pending_upload && !m.Received()) heading = "Saved for retry";
    if (p.interrupted_capture) heading = "Capture interrupted";
    if (p.storage_blocked) heading = "Check storage";
    if (p.needs_review) heading = "Delivery unconfirmed";
    const bool success = p.state == State::Done;
    const auto tone = success ? H(0x08735d) : p.state == State::Partial ? H(0x994705) : red;
    Box(mid - 27, 166, 54, 54, 27, success ? H(0xdbf5e6) : H(0xffe1bd));
    Glyph(success ? Check : sending ? Gem : Help, mid, 193, 33, tone, sending ? .16f * std::sin(t * 4) : 0);
    Text(mid, 249, heading, 26, success ? tone : ink, M, 419);
    auto receipt = [&](float y) {
        if (p.report_id.empty()) return;
        Text(mid, y, "Report ID", 15, muted, M);
        Text(mid, y + 26, p.report_id, 17, ink, M, 418);
    };
    if (m.Received()) {
        receipt(290);
        std::string detail = p.audio_attached ?
            (paused ? "Paused frame and game audio" : "Game audio and diagnostics") : paused ?
            "Paused frame and diagnostics" : p.paused_fallback ? "Paused image only" :
            std::to_string(p.native_frames) + (p.native_frames == 1 ? " game frame" : " game frames");
        const bool replay = p.payload_type == "mseq" || p.payload_type == "mframe";
        if (!p.paused_fallback && p.attachment_count > int(p.native_frames) + int(replay))
            detail += " + paused image";
        Text(mid, 353, detail + (p.payload_type == "mseq" ? " + sequence" :
             p.payload_type == "mframe" ? " + replay" : ""), 17, ink, M, 416);
        std::string amount;
        if (p.attachment_count > 0)
            amount = std::to_string(p.attachment_count) + (p.attachment_count == 1 ? " file · " : " files · ");
        Text(mid, 381, amount + (replay ? "Replay analysis runs separately." : "Delivery confirmed by the hub."),
             15, muted, M, 416, false);
    } else if (sending) {
        const bool preparing = p.state == State::Compressing;
        const bool confirming = p.phase == Phase::Confirming;
        const bool known = p.bytes_total && (preparing || p.phase == Phase::Sending || confirming || m.SavingReplay());
        const float fraction = known ? std::min(1.f, float(p.bytes_sent) / p.bytes_total) : 0;
        const bool stalled = p.phase == Phase::Sending && seconds(p.advanced_ns) >= 4;
        const auto elapsed = seconds(p.started_ns);
        const std::string percent = fraction > 0 && fraction < .01f ? "<1%" :
            std::to_string(preparing ? int(100 * fraction) : std::min(99u, p.percent)) + "%";
        Text(mid - 198, 294, confirming ? "Waiting for receipt" : stalled ? "Waiting for connection" :
             p.retransmitting ? "Retrying · " + percent : known ? percent : "In progress", 19, stalled ? muted : red, L, 295);
        Text(mid + 198, 294, std::to_string(elapsed) + " s", 17, muted, R);
        Box(mid - 198, 315, 396, 12, 6, H(0xefdbbe));
        const float fill = known ? std::max(fraction * 396, fraction > 0 ? 5.f : 0.f) : 94;
        const float start = known ? 0 : 151 * (1 - std::cos(3.5f * t));
        if (fill > 0) Grad(mid - 198 + start, 315, fill, 12, std::min(fill / 2, 6.f), red, H(0xff9434), 1);
        Text(mid, 352, known ? size(p.bytes_sent) + " of " + size(p.bytes_total) +
             (preparing ? " processed" : m.SavingReplay() ? " saved locally" : " transferred") : "Your game stays paused.", 16, muted, M, 420);
        receipt(384);
        if (p.report_id.empty() && known) Text(mid, 397, "Your game stays paused.", 15, muted, M);
    } else if (p.needs_review || p.connection_lost || !p.report_id.empty()) {
        if (p.connection_lost) Text(mid, 288, "Connection interrupted", 18, ink, M);
        if (!p.report_id.empty()) receipt(322);
        else Text(mid, 324, "No report ID received", 17, muted, M);
        if (p.report_id.empty() && p.bytes_total)
            Text(mid, 354, size(p.bytes_sent) + " of " + size(p.bytes_total) + " transferred", 16, muted, M);
    }
    if (m.CleanupOnly()) Text(mid, 409, "The hub has your report. A local copy remains.", 15.4f, muted, M, 410, false);
    else if (p.needs_review) Text(mid, 403, "Keep this copy. Ask the admin to check delivery.", 15.5f, muted, M, 420);
    else if (!p.error.empty() && !m.submitting) {
        const auto cut = m.Received() ? std::string::npos : LineBreak(p.error, 15.4f, 410, false);
        if (cut == std::string::npos) Text(mid, 409, p.error, 15.4f, muted, M, 410, false);
        else {
            Text(mid, 390, p.error.substr(0, cut), 15.4f, muted, M, 410, false);
            Text(mid, 412, p.error.substr(cut + 1), 15.4f, muted, M, 410, false);
        }
    }
    Rule(438);
    Button(0, 484, Back, "Back");
    if (p.storage_blocked || m.SavingReplay()) return;
    if (m.submitting) Button(1, 546, Back, "Cancel Upload", true);
    else if (m.CleanupOnly()) Button(1, 546, Trash, "Remove Local Copy");
    else if (p.needs_review) Button(1, 546, Trash, "Discard Local Copy", true);
    else if (p.interrupted_capture) Button(1, 546, Trash, "Discard Incomplete Capture", true);
    else if (m.pending_upload) {
        Button(1, 546, Reset, "Retry Upload");
        Button(2, 608, Trash, "Discard Local Copy", true);
    }
}
#endif
void Painter::More() {
    Row(0, 202, Next, "Advance One Frame", "1 frame");
    Rule(237);
    Row(1, 272, Focus, "Photo Mode", {}, false, true);
    Row(2, 326, Photo, "Gallery", std::to_string(m.shots) + (m.shots == 1 ? " shot" : " shots"), false, true);
    Row(3, 380, Gyro, "Motion & Rumble", {}, false, true);
    Rule(415);
    Row(4, 450, Speed, "Hold to Fast Forward", Yes(m.prefs.hold_speed), true);
    Row(5, 504, Play, "Quick Resume", !m.StatesAvailable() ? "Unavailable" :
        m.CanRestore() ? Yes(m.QuickResume()) : "Protected", m.CanRestore());
    Row(6, 558, Moon, "Sleep Timer", kSleep[m.sleep], true);
    Row(7, 612, Clock, "Target Frame Rate", kPaces[int(m.pace)], true);
    Row(8, 666, Help, "Controls & Shortcuts", {}, false, true);
}

void Painter::Button(int id, float y, int icon, const std::string& label, bool danger) {
    Start(id, 895, y - 27, 432, 54, 16, true);
    const float progress = m.page == Page::Quit && id && id == m.focus ? m.QuitProgress() : 0;
    if (progress) Box(895, y - 27, 432 * progress, 54, std::min(16.f, 216 * progress), H(0x6c0616, .42f));
    const auto color = active ? white : danger ? red : ink;
    float x = mid - Measure(label.c_str(), 18) * .5f;
    if (icon == Cross)
        Key(x - 15, y, 0, 25);
    else
        Glyph(icon, x - 15, y, 22, color);
    Text(x + 7, y, label, 18, color);
    End();
}
void Painter::Decision() {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (m.page == Page::Confirm && m.confirm == Action::DiscardUpload) {
        const bool local = m.CleanupOnly();
        Glyph(Trash, mid, 300, 52, red);
        Text(mid, 382, m.report.interrupted_capture ? "Discard this capture?" :
             "Remove the local copy?", 21, ink, M, 416);
        Text(mid, 428, local ? "The uploaded report stays on the hub." : m.report.needs_review ?
             "Only discard if the admin has checked receipt." : m.report.interrupted_capture ?
             "Capture stopped before the report was ready." :
             !m.report.report_id.empty() ? "Files already sent will remain on the hub." :
             "You won’t be able to retry these attachments.", 16, muted, M, 416, false);
        Button(0, 570, Back, local ? "Keep Copy" : "Keep Report");
        Button(1, 640, Trash, local ? "Remove" : "Discard", true);
        return;
    }
#endif
    const bool quit = m.page == Page::Quit, again = m.page == Page::Continue;
    const bool erase = !quit && !again && m.confirm == Action::Remove;
    const bool discard = !quit && !again && m.confirm == Action::DiscardResume;
    const bool load = !quit && !again && m.confirm == Action::Load;
    const auto& stamp = again || discard ? m.resume : m.slots[m.slot];
    const int image = quit ? game : again || discard ? slot_resume : erase ? large : slot0 + m.slot;
    const bool needs_choice = again || (quit && m.Count() == 3);
    const float frame_y = needs_choice ? 170.f : 194.f;
    if (quit || erase || stamp.Used())
        Frame(image, 895, frame_y, 432, 243, 15);
    else {
        Box(895, frame_y, 432, 243, 15, H(0xffd9ae));
        Glyph(Load, mid, frame_y + 98, 44, red);
        Text(mid, frame_y + 151, SlotLabel(stamp.status), 20, ink, M, 410);
    }
    if (!erase && (quit || stamp.Used())) {
        Box(1241, frame_y + 212, 80, 24, 9, H(0x140e29, .82f));
        Text(1281, frame_y + 224, Duration(quit ? m.elapsed : stamp.game_ms), 13, white, M, 74);
    }
    if (quit && m.RetainsResume()) {
        Text(mid, 476, "Your earlier Quick Resume will be kept.", 18, ink, M, 423);
        Text(mid, 504, "Quitting now loses unsaved progress.", 16.5f, muted, M, 425, false);
        Button(0, 570, Play, "Keep Playing");
        Button(1, 640, Cross, "Hold to Quit Without Saving", true);
    } else if (quit && needs_choice) {
        Text(mid, 442, "Quick Resume couldn’t save this moment.", 18, ink, M, 417);
        Text(mid, 468, "Quitting now loses unsaved progress.", 16, muted, M, 414, false);
        Button(0, 526, Play, "Keep Playing");
        Button(1, 592, Cross, "Hold to Retry and Quit");
        Button(2, 658, Cross, "Hold to Quit Without Saving", true);
    } else if (quit) {
        Text(mid, 476, m.QuickResume() ? "Quick Resume will save this moment." : "Return to the launcher?",
             18, ink, M, 423);
        Text(mid, 504, m.QuickResume() ? "You can continue next time." : "You’ll lose unsaved progress.",
             16.5f, muted, M, 425, false);
        Button(0, 570, Play, "Keep Playing");
        Button(1, 640, Cross, "Hold to Quit", true);
    } else if (again) {
        Text(mid, 440, m.resume.Used() ? Date(m.resume.created) : "You can still start the game.", 17, ink, M, 420);
        Text(mid, 468, "Resuming also rewinds normal game saves.", 16, muted, M, 410, false);
        Button(0, 526, Play, m.resume_failed ? "Retry" : "Resume Game");
        Button(1, 592, Home, "Start Normally");
        Button(2, 658, Trash, "Discard Quick Resume", true);
    } else {
        const std::string title = erase ? "Remove this screenshot?" : discard ? "Discard this session?" :
            Number(load ? "Load Slot " : "Replace Slot ", m.slot + 1) + "?";
        Text(mid, 472, title, 19.5f, ink, M, 418);
        Text(mid, 504, load ? "This also rewinds your normal game saves." :
             erase || discard ? "This can’t be undone." : "The previous state will be lost.",
             16.6f, muted, M, 423, false);
        Button(0, 570, Back, "Cancel");
        Button(1, 640, erase || discard ? Trash : load ? Load : Save,
               erase ? "Delete" : discard ? "Discard" : load ? "Load State" : "Replace State", true);
    }
}
void Painter::Preview(int texture, const std::string& caption, uint64_t duration) {
    const auto anchor = r.Mark();
    Shadow(95, 194, 620, 401, 23, H(0x1e0c24, .48f), 29);
    Box(95, 192, 620, 401, 22, H(0x20142e), H(0xffebcf, .85f), 2);
    Frame(texture, 97, 194, 616, 346, 19);
    Box(97, 524, 616, 17, 0, H(0x20142e, .08f));
    Text(116, 565, caption, 19, white, L, 420);
    if (duration) Text(692, 565, Duration(duration), 17, gold, R);
    r.TransformFrom(anchor, .68f + .32f * selection, 0, (1 - selection) * 5 * k);
}
void Painter::Grid() {
    const bool gallery = m.page == Page::Gallery;
    if (!gallery) {
        int slot = m.slot;
        const bool used = m.slots[slot].Used();
        Preview(used ? slot0 + slot : game, used ? Number("Slot ", slot + 1) : "Current frame",
                used ? m.slots[slot].game_ms : m.elapsed);
    } else if (m.shots == 0) {
        Glyph(Photo, mid, 317, 75, red);
        Text(mid, 393, "No screenshots yet", 22, ink, M);
        Text(mid, 427, "Use R2 to capture a frame.", 16, muted, M, 400, false);
        Button(0, 533, Camera, "Take Screenshot");
        return;
    }
    const int cells = gallery ? m.GallerySize() : kSlots;
    const bool pages = gallery && m.shots > kSlots;
    for (int i = 0; i < cells; ++i) {
        const float x = 894 + 225 * (i % 2), y = 178 + (i / 2) * (pages ? 151 : 173);
        float height = pages ? 139 : 160, shotH = gallery ? height - 47 : 96;
        const bool used = gallery || m.slots[i].Used();
        Start(i, x, y, 211, height, 16, true);
        if (used) {
            Frame((gallery ? gallery0 : slot0) + i, x + 8, y + 8, 195, shotH, 11);
            if (!gallery) {
                Box(x + 121, y + 77, 77, 22, 7, H(0x1c1025, .82f));
                Text(x + 159, y + 88, Duration(m.slots[i].game_ms), 13, white, M, 72);
            }
        } else {
            Box(x + 8, y + 8, 195, shotH, 11, active ? H(0xffffff, .14f) : H(0xe88238, .07f),
                active ? H(0xfff0c7, .43f) : H(0xe89754, .36f), 1.1f);
            Glyph(m.slots[i].Occupied() ? Load : Plus, x + 105, y + 56, 37, active ? white : H(0xc8572a));
        }
        if (!gallery) Text(x + 13, y + 122, Number("Slot ", i + 1), 16.8f, active ? white : ink);
        const std::string when =
            gallery ? Date(store.Created(m.gallery_page * 6 + i)) : (used ? Date(m.slots[i].created) : SlotLabel(m.slots[i].status));
        Text(x + 13, y + height - 17, when, 14.2f, active ? white : muted, L, 189, false);
        End();
    }
    if (pages)
        Row(cells, 658, Photo, "Page",
            std::to_string(m.gallery_page + 1) + " / " + std::to_string((m.shots + 5) / 6), true);
}
void Painter::Shot() {
    Preview(large, title, 0);
    Frame(large, 895, 176, 432, 243, 15);
    Text(mid, 445, title, 18, ink, M, 409);
    Text(mid, 471, Date(store.Created(m.picture)) + " · 1920 × 1080", 15.7f, muted, M);
    Button(0, 521, Save, "Copy PNG to USB");
    Button(1, 585, Photo, "All Screenshots");
    Button(2, 649, Trash, "Delete", true);
}
void Painter::Framing() {
    Frame(m.photo.filter == Filter::Original ? game : adjusted, 895, 183, 432, 243, 15, true);
    Row(0, 463, Focus, "Zoom", std::to_string(m.photo.zoom) + "%", false, false, (zoom - 100) / 120);
    Row(1, 514, Sun, "Color", kFilters[int(m.photo.filter)], true);
    Row(2, 565, Pad, "Menu HUD", Yes(m.photo.show_controls), true);
    Row(3, 616, Reset, "Recenter");
    Row(4, 667, Camera, "Take Photo", "R2");
}
void Painter::Motion() {
    Box(895, 183, 432, 190, 20, H(0xffe0a0, .34f), H(0xfca04a, .6f), 1.1f);
    for (int i = 0; i < 26; ++i) Box(938 + i * 13, 270, 8, 2, 1, H(0xee9142, .78f));
    Box(mid - 78, 193, 156, 156, 78, H(0xfff5d8, .85f), H(0xffc076), 1.8f);
    Glyph(Pad, mid, 270, 117, ink, m.tilt * .0174532925f);
    Text(mid, 354, m.motion_available ? std::to_string(int(std::round(m.tilt))) + "°" : "—", 18, red, M);
    Text(mid, 397, m.motion_available ? "Tilt your controller" : "Motion sensor unavailable", 16, muted, M);
    Row(0, 446, Gyro, "Gyroscope", std::to_string(m.prefs.gyro) + "%", false, false, gyro / 200, 53);
    Row(1, 501, Focus, "Set Neutral Position");
    Row(2, 556, Pad, "Shake Button", kShakes[m.prefs.shake], true);
    Row(3, 611, Rumble, "Rumble", std::to_string(m.prefs.rumble) + "%", false, false, rumble / 100, 53);
    Row(4, 666, Rumble, "Test Rumble");
}
void Painter::Controls() {
    const char* action[]{"Quick Menu",         "Navigate",   "Select · Back", "Tools",
                         "Screenshot",         "Full frame", "Menu sounds",   "Fast Forward",
                         "Photo pan · Rotate", "Game A · B"};
    const std::string binding[]{m.shortcut,
                                "D-pad / Left stick",
                                "",
                                "R1",
                                "R2",
                                "L2",
                                "Square",
                                m.prefs.hold_speed ? "Hold L3 + R3" : "Off",
                                "Right stick",
                                std::string(Physical(m.prefs.map.Source(1))) + " · " +
                                    Physical(m.prefs.map.Source(0))};
    for (int i = 0; i < 10; ++i) {
        const float y = 192 + i * 40;
        Text(905, y, action[i], 16, ink);
        if (i != 2)
            Text(1314, y, binding[i], 16, muted, R, 216, false);
        else {
            Key(1262, y, 0);
            Key(1300, y, 1);
        }
        Box(902, y + 20, 415, 1, 0, H(0xd97848, .2f));
    }
    Text(mid, 602, "Triangle for shortcuts", 15, muted, M);
    Button(0, 656, Check, "Got it");
}

void Painter::Spell(float x, float y, int n, Color color, bool center, float px) {
    auto name = Physical(n);
    if (n >= 4 && n < 12) {
        float a = std::max(px * 2.18f, Measure(name, px) + 7);
        Shoulder(x - (center ? 0 : a * .5f), y, name, color, px);
        return;
    }
    float label = Measure(name, px);
    if (center) x += (label + px * 1.75f) * .5f;
    if (n < 4)
        Key(x - label - px * 1.12f, y, n, px * 1.45f);
    else {
        constexpr float angles[]{-1.5707963f, 1.5707963f, 3.1415926f, 0.f};
        Glyph(Right, x - label - px * 1.05f, y, px * 1.3f, color, angles[n - 12]);
    }
    Text(x, y, name, px, color, R);
}

void Painter::Bind(float yaw, float pitch) {
    const bool assign = m.page == Page::Assign;
    const auto& p = m.prefs;
    const int physical = p.map.Source(m.Target());
    const bool linked = assign || (m.focus > 0 && m.focus <= 16);
    const int input = linked ? (p.model ? m.Target() : physical) : -1;
    StudioView v{};
    v.model = p.model;
    v.finish = m.Finish();
    v.dark = true;
    v.center_x = 407 * k;
    v.center_y = 354 * k;
    v.height = (v.model == 1 ? 394 : 348) * k;
    v.yaw = yaw;
    v.pitch = pitch;
    v.backdrop = blur;
    if (r.DrawStudio(v)) {
        if (input >= 0) {
            for (unsigned joint = 0; joint < r.Studio().Buttons(); ++joint) {
                if (r.Studio().InputIndex(joint) != input) continue;
                v.highlight = joint;
                v.pressure[input] = .14f + .09f * std::sin(t * 3.8f);
                r.DrawStudio(v);
                float sx = 0, sy = 0;
                r.Studio().Point(joint, sx, sy);
                float rad = 27 + 1.7f * std::sin(t * 4);
                if (sx < 810 * k && sy > 90 * k && sy < 612 * k) {
                    for (float a : {rad + 5, rad}) {
                        Box(sx / k - a, sy / k - a, 2 * a, 2 * a, a, empty,
                            a > rad ? H(0xffdf87, .5f) : H(0xffbe3d), a > rad ? 2 : 3);
                    }
                }
                break;
            }
        }
    } else {
        Frame(blur, 0, 0, 1440, 810, 0);
        Box(0, 0, 1440, 810, 0, H(0x120d22, .62f));
        Text(407, 364, "Controller preview unavailable", 20, white, M);
    }
    const float label = linked ? Measure(Guest(m.Target()), 23) + Measure(Physical(physical), 22) + 127 : 276;
    Box(407 - label / 2, 89, label, 55, 27, H(0x1f132c, .8f), H(0xffebdd, .25f), 1);
    if (linked) {
        const float x = 407 - label * .5f + 24;
        Text(x, 116, Guest(m.Target()), 22, gold);
        Glyph(Right, x + Measure(Guest(m.Target()), 23) + 23, 116, 20, H(0xffffff, .64f));
        Spell(407 + label * .5f - 23, 116, physical, white, false, 21);
    } else
        Text(407, 116, kModels[p.model], 21, white, M);
    for (int i = 0; i < m.FinishCount(); ++i) {
        const auto& finish = kFinishes[p.model][i];
        const float x = 407 + (i - .5f * (m.FinishCount() - 1)) * 52;
        if (int(v.finish) == i) Box(x - 19, 571, 38, 38, 19, empty, H(0xffedac), 2.3f);
        Shadow(x - 14, 578, 28, 28, 14, H(0x0f0921, .35f), 6);
        Grad(x - 14, 576, 28, 28, 14, H(finish.primary), H(finish.accent ? finish.accent : finish.primary), 2);
        Grad(x - 14, 576, 28, 28, 14, H(0xffffff, .22f), H(0x080016, .23f));
    }
    Text(407, 629, kFinishes[p.model][v.finish].title, 18.7f, white, M);
    Text(407, 662, assign ? "Press a button to swap" : "Right stick to rotate · Select a button to remap", 15,
         white, M, 610, false);
}

void Painter::Paint(float yaw, float pitch, uint64_t flash) {
    r.BeginBuild();
    const bool mapping = m.Mapping(), photo = m.page == Page::Photo;
    const bool deep = m.page == Page::Quit || m.page == Page::Motion || m.page == Page::Confirm ||
                      m.page == Page::Continue || m.page == Page::Shot;
    if (!mapping) {
        // A startup prompt has no live frame. Reuse its checked thumbnail for
        // the backdrop without exposing it as an in-game screenshot source.
        const bool startup = m.page == Page::Continue ||
                             (m.page == Page::Confirm && m.confirm == Action::DiscardResume);
        int base = photo && m.photo.filter != Filter::Original ? adjusted : game;
        if (startup && m.CanRestore() && m.resume.Used() && r.Aspect(game) <= 0)
            base = slot_resume;
        const int tex = deep || !m.IsGrid() ? blur : soft;
        // At rest the same frozen background owns every pixel, including
        // the antialiased edge. Only the inset samples a new step.
        if (photo || startup || show < 1.f) Frame(base, 0, 0, 1440, 810, 0, photo);
        if (!photo) {
            if (r.Aspect(tex) > 0) r.DrawImage(tex, 0, 0, 1920, 1080, 0, H(0xffffff, show));
            Box(0, 0, 1440, 810, 0, H(0x160e29, (deep ? .37f : .275f) * show));
            Grad(0, 0, 1440, 810, 0, H(0x100a28, 0), H(0x100528, .25f * show), 1);
        }
    }
    const auto ui = r.Mark();
    if (mapping) Bind(yaw, pitch);
    if (!m.hidden) {
        if (!photo && !mapping && !m.IsGrid() && m.page != Page::Continue) PausedFrame();
        if (!photo || m.photo.show_controls) Dock();
        const auto card = r.Mark();
        Header();
        const auto inside = r.Mark();
        switch (m.page) {
        case Page::Main:
            Main();
            break;
        case Page::Tools:
            More();
            break;
        case Page::Save:
        case Page::Load:
        case Page::Gallery:
            Grid();
            break;
        case Page::Quit:
        case Page::Continue:
        case Page::Confirm:
            Decision();
            break;
        case Page::Motion:
            Motion();
            break;
        case Page::Photo:
            Framing();
            break;
        case Page::Shot:
            Shot();
            break;
        case Page::Help:
            Controls();
            break;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        case Page::StepInputs:
            StepInputs();
            break;
        case Page::ReportBug:
            ReportBug();
            break;
        case Page::ReportReview:
            ReviewReport();
            break;
        case Page::Delivery:
            Delivery();
            break;
#endif
        case Page::Map:
        case Page::Assign: {
            const bool assign = m.page == Page::Assign;
            if (assign) {
                Text(908, 200, std::string("Game input   ") + Guest(m.Target()), 17, ink);
                Glyph(Right, mid + 38, 200, 18, red);
                Spell(1311, 200, m.prefs.map.Source(m.Target()), muted, false, 17);
            } else
                Row(0, 201, Pad, "Model", kModels[m.prefs.model], true);
            for (int i = 0; i < 16; ++i) {
                int index = assign ? i : i + 1, action = kOrder[i];
                const float x = 892 + 224 * (i % 2), y = 235 + 52 * (i / 2);
                Start(index, x, y, 216, 45, 12, true);
                Color c = active ? white : muted;
                if (assign) {
                    Spell(x + 101, y + 23, i, c, true, 16.5f);
                    if (unsigned(i) == m.prefs.map.Source(m.Target())) Glyph(Check, x + 199, y + 23, 17, c);
                } else {
                    Text(x + 12, y + 23, Guest(action), 16.4f, active ? white : ink, L, 97);
                    const int n = m.prefs.map.Source(action);
                    const float width = Measure(Physical(n), 15) + (n < 4 || n >= 12 ? 30 : 12);
                    Glyph(Right, std::min(x + 159, x + 194 - width), y + 23, 14, c);
                    Spell(x + 205, y + 23, n, c, false, 15);
                }
                End();
            }
            if (assign)
                Text(mid, 672, "Press the new button. Its old action will swap.", 15.5f, muted, M, 420, false);
            else
                Row(17, 671, Reset, "Restore Defaults", "This game");
            break;
        }
        }
        Foot();
        float slide = Out(tab / 270);
        r.TransformFrom(inside, slide, (m.reverse ? -1 : 1) * (1 - slide) * 22, 0);
        Decorations();
        r.TransformFrom(card, 1.f, (1 - show) * 83, (1 - show) * 9);
    } else if (m.photo.show_controls) {
        Box(54, 717, 357, 49, 24, H(0x190f2c, .87f));
        Key(82, 741, 2);
        Text(101, 741, "Controls", 16, white);
        Shoulder(223, 741, "R2", white);
        Text(248, 741, "Take Photo", 16, white);
    }
    r.TransformFrom(ui, show);
    if (flash && m.time >= flash && m.time - flash < 230)
        Box(0, 0, 1440, 810, 0, H(0xffffff, .67f * (1 - Out(float(m.time - flash) / 230))));
    if (!m.message.empty() || m.disconnected) {
        const auto toast = r.Mark();
        std::string msg = m.disconnected ? "Reconnect your controller" : m.message;
        if (m.undo_mapping && m.page == Page::Map) msg += "  ·  Square to undo";
        const auto cut = LineBreak(msg, 17, 609);
        const bool split = cut != std::string::npos;
        const float width = split ? 673.f : std::min(673.f, Measure(msg.c_str(), 17) + 80);
        Box(409 - width / 2, split ? 31 : 42, width, split ? 75 : 53, 26, H(0x20132d, .94f), H(0xffdeaa, .32f), 1);
        Glyph(m.problem || m.disconnected ? Help : Check, 438 - width / 2, 68, 23, m.problem ? H(0xff8376) : gold);
        Text(464 - width / 2, split ? 57 : 68, msg.substr(0, cut), 17, white, L, width - 64);
        if (split) Text(464 - width / 2, 79, msg.substr(cut + 1), 17, white, L, width - 64);
        float a = m.disconnected ? 1.f : Out(float(m.time - m.notified) / 200);
        r.TransformFrom(toast, a, 0, (a - 1) * 17);
    }
    if (m.busy) {
        Box(0, 0, 1440, 810, 0, H(0x11091d, .62f));
        constexpr float cw = 560.f, ch = 188.f;
        constexpr float cx = (1440.f - cw) * .5f, cy = (810.f - ch) * .5f;
        const float pulse = .55f + .45f * std::sin(t * 5.2f);
        Box(cx, cy, cw, ch, 26, H(0x211430, .97f), H(0xffdeaa, .42f + .18f * pulse), 1.6f);
        Glyph(Gem, cx + 44.f, cy + 48.f, 26, Color::Hex(0xffcf6b, .72f + .28f * pulse));
        Text(cx + 72.f, cy + 48.f, m.busy_title.empty() ? "Working..." : m.busy_title, 22, white, L, cw - 104.f);
        const float detail_max_w = (m.busy_progress >= 0.f) ? (cw - 144.f) : (cw - 72.f);
        Text(cx + 36.f, cy + 88.f, m.busy_detail.empty() ? "Please wait..." : m.busy_detail, 16,
             H(0xe8d9f2, .92f), L, detail_max_w);

        constexpr float bx = cx + 36.f, by = cy + 114.f, bw = cw - 72.f, bh = 14.f;
        Box(bx, by, bw, bh, 7, H(0x3a2650, .92f), H(0xffdeaa, .22f), 1.f);
        if (m.busy_progress >= 0.f) {
            const float frac = Sat(m.busy_progress);
            const float fw = std::max(14.f, bw * frac);
            Box(bx, by, fw, bh, 7, gold);
            char pct[16]{};
            std::snprintf(pct, sizeof(pct), "%d%%", int(frac * 100.f + .5f));
            Text(cx + cw - 36.f, cy + 88.f, pct, 16, gold, R, 72.f);
        } else {
            const float sw = bw * .32f;
            const float phase = std::fmod(t * .85f, 1.f);
            const float sx = bx + (bw - sw) * (.5f - .5f * std::cos(phase * 6.2831853f));
            Box(sx, by, sw, bh, 7, Color::Hex(0xffcf6b, .85f));
        }
        Text(cx + 36.f, cy + 154.f, "Do not close Mariachii while state transfer is in progress.", 14,
             H(0xc4b1d4, .82f), L, cw - 72.f);
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (m.writing_note) DrawJardinKeyboard(r, m.note_editor, m.time * 1000000, 0);
#endif
}
} // namespace

bool View::Open(UiRenderer& r, UiBitmap clean, std::string title) {
    UiBitmap icons;
    std::vector<uint8_t> bytes;
    if (!ReadAsset("quick.png", bytes) || !Store::Decode(bytes, icons) || icons.w != 576 || icons.h != 576 ||
        !r.UploadArtwork(glyphs, icons))
        return false;
    title_ = std::move(title);
    slot_revisions_.fill(0);
    Frame(r, std::move(clean));
    return true;
}
void View::Frame(UiRenderer& r, UiBitmap clean, bool new_background) {
    clean_ = std::move(clean);
    filtered_ = {};
    filter_ = Filter::Original;
    r.ReleaseArtwork(game);
    r.ReleaseArtwork(adjusted);
    if (new_background) {
        r.ReleaseArtwork(soft);
        r.ReleaseArtwork(blur);
    }
    if (clean_.rgba.empty()) return;
    if (!r.UploadArtwork(game, clean_)) return;
    if (new_background && clean_.w >= 352 && clean_.h >= 198) {
        r.UploadArtwork(soft, Store::Resize(clean_, 352, 198));
        r.UploadArtwork(blur, Store::Resize(clean_, 96, 54));
    }
}

void View::Thumbnail(UiRenderer& r, int i, const UiBitmap& image) {
    if (i < 0 || i > kSlots) return;
    r.ReleaseArtwork(slot0 + i);
    if (!image.rgba.empty()) r.UploadArtwork(slot0 + i, image);
}

UiBitmap View::PictureFor(const Menu& m) const {
    if (m.page != Page::Photo) return clean_;
    return Store::Crop(m.photo.filter == Filter::Original ? clean_ : filtered_, m.photo);
}

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void View::ClearLoop(UiRenderer& r) {
    if (!loop_loaded_ && loop_frames_.empty()) return;
    r.WaitIdle();
    r.ReleaseArtwork(loop0);
    r.ReleaseArtwork(loop0 + 1);
    loop_frames_.clear();
    loop_frames_.shrink_to_fit();
    loop_shown_ = -1;
    loop_slot_ = -1;
    loop_loaded_ = false;
}
bool View::InstallLoop(UiRenderer& r, std::vector<UiBitmap> frames) {
    ClearLoop(r);
    if (frames.empty() || frames.size() > Menu::kMaxFlickerFrames) return false;
    for (const auto& f : frames) {
        if (!f.w || !f.h || f.rgba.size() != size_t(f.w) * f.h * 4u) return false;
    }
    if (!r.UploadArtwork(loop0, frames[0])) {
        ClearLoop(r);
        return false;
    }
    loop_frames_ = std::move(frames);
    loop_shown_ = 0;
    loop_slot_ = loop0;
    loop_loaded_ = true;
    return true;
}
#endif
void View::Sync(UiRenderer& r, const Menu& m, const Store& store) {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (!m.Looping()) {
        ClearLoop(r);
    } else if (loop_loaded_ && !loop_frames_.empty()) {
        const int target = int(m.LoopIndex() % loop_frames_.size());
        if (target != loop_shown_) {
            const int next_slot = loop_slot_ == loop0 ? loop0 + 1 : loop0;
            r.ReleaseArtwork(next_slot);
            if (r.UploadArtwork(next_slot, loop_frames_[target])) {
                loop_slot_ = next_slot;
                loop_shown_ = target;
            }
        }
    }
#endif
    if (m.page == Page::Photo && filter_ != m.photo.filter) {
        filter_ = m.photo.filter;
        r.ReleaseArtwork(adjusted);
        filtered_ = {};
        if (filter_ != Filter::Original) {
            filtered_ = Store::Filtered(clean_, filter_);
            r.UploadArtwork(adjusted, filtered_);
        }
    }
    if (m.page == Page::Gallery &&
        (m.gallery_page != gallery_page_ || count_ != store.Count() || newest_ != store.Created(0))) {
        gallery_page_ = m.gallery_page;
        count_ = store.Count();
        newest_ = store.Created(0);
        for (int i = 0; i < kSlots; ++i) {
            UiBitmap frame;
            r.ReleaseArtwork(gallery0 + i);
            if (store.Read(gallery_page_ * kSlots + i, frame))
                r.UploadArtwork(gallery0 + i, Store::Resize(frame, 320, 180));
        }
    }
    if (m.page == Page::Shot && viewed_ != store.Created(m.picture)) {
        viewed_ = store.Created(m.picture);
        UiBitmap frame;
        r.ReleaseArtwork(large);
        if (store.Read(m.picture, frame)) r.UploadArtwork(large, frame);
    }
    if (m.StatesAvailable() && !store.Directory().empty()) {
        for (int slot = -1; slot < kSlots; ++slot) {
            const int index = slot < 0 ? kSlots : slot;
            const auto revision = store.SlotRevision(slot);
            if (slot_revisions_[index] == revision) continue;
            slot_revisions_[index] = revision;
            const auto& stamp = slot == -1 ? m.resume : m.slots[slot];
            UiBitmap img;
            if (stamp.Used()) (void)store.ReadSlotThumbnail(slot, img);
            Thumbnail(r, index, img);
        }
    }
}
void View::Draw(UiRenderer& r, const Menu& m, const Store& files) {
    Sync(r, m, files);
    const float amt = updated_ ? 1 - std::exp(-float(m.time - updated_) * .019f) : 1.f;
    updated_ = m.time;
    auto follow = [&](float& v, float target) { v += (target - v) * amt; };
    follow(rumble_, m.prefs.rumble);
    follow(gyro_, m.prefs.gyro);
    follow(zoom_, m.photo.zoom);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    follow(flicker_, float(m.FlickerFrames()));
#endif
    int input = m.prefs.model ? m.Target() : m.prefs.map.Source(m.Target());
    bool shoulder = input >= 4 && input < 8;
    float yaw = input < 4 || input == 5 || input == 7 || input == 9 || input == 11 ? -.16f : .16f;
    if (m.page == Page::Map && (m.focus == 0 || m.focus == 17)) {
        yaw = 0;
        shoulder = false;
    }
    follow(yaw_, m.yaw + (shoulder ? 1.34f : 1.f) * yaw);
    follow(pitch_, m.pitch + (shoulder ? (input >= 6 ? 1.45f : .93f) : .055f));
    Painter(r, m, files, title_, rumble_, gyro_, zoom_
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
            , flicker_, loop_slot_, int(loop_frames_.size())
#endif
            ).Paint(yaw_, pitch_, flash_);
}

void View::Close(UiRenderer& r) {
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    ClearLoop(r);
#endif
    r.WaitIdle();
    r.CloseStudio();
    for (int i = glyphs; i <= large; ++i) r.ReleaseArtwork(i);
    *this = View{};
}
} // namespace mariachii::ui::sol

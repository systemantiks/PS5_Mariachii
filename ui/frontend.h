// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"
#include "platform/ps5/pad_state.h"
#include "ui/config.h"
#include "ui/library.h"
#include "ui/ui_renderer.h"
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "platform/tester_client.h"
#include "ui/theme.h"
#include <cstdio>
#endif

#include <cstdint>
#include <string>

namespace mariachii::ui {

struct LaunchSelection {
    bool launch = false;
    bool record_session = false;
#ifndef MARIACHII_PUBLIC_BUILD
    bool compile_shaders_once = false;
#endif
    int32_t fanart = -1, wheel = -1;
    bool dark = false;
    std::string id_key;
    std::string title;
    std::string exefs_dir;
    uint64_t program_id = 0;
    int32_t cover_tex_id = -1;
    uint32_t quit_hotkey = 0;
    uint32_t interface_language = 0;
    float accent_a[3] = {1.0f, 0.22f, 0.38f};
    float accent_b[3] = {1.0f, 0.56f, 0.18f};
    char monogram[4] = "NX";
};

enum class FrontendMode { Normal, TestLaunch, TestMenu, TestArtwork, TestMotion, TestHome, HomeOnce, TestLanguage };

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
inline bool RequiresTesterStartupGate(FrontendMode /*mode*/, bool gate_already_passed) {
    return !gate_already_passed;
}

// Private builds automatically recover prior incidents. Give the tester an
// opportunity to leave before the first connection, even on a fast link.
struct TesterNotice {
    enum class Choice { Wait, Connect, Exit };
    static constexpr uint64_t duration = 5'000'000'000ull;
    uint64_t shown = 0;
    bool released = false;
    void Presented(uint64_t now) {
        if (!shown) shown = now;
    }
    Choice Poll(uint64_t now, uint32_t held, uint32_t pressed) {
        if (!shown) return Choice::Wait;
        if (pressed & PadMap::masks[1]) return Choice::Exit;
        if (!(held & PadMap::masks[0])) released = true;
        if ((released && (pressed & PadMap::masks[0])) || now - shown >= duration)
            return Choice::Connect;
        return Choice::Wait;
    }
    static void DrawCard(UiRenderer& ren, const ThemeColors& colors) {
        ren.BeginBuild(false);
        ren.DrawGradientRect(0, 0, 1920, 1080, 0, Color::Hex(colors.base), Color::Hex(colors.paper), 2);
        ren.DrawShadow(420, 220, 1080, 620, 32, Color::Hex(0x050914, 0.36f), 28);
        ren.DrawRect(420, 220, 1080, 620, 32, Color::Hex(colors.paper, 0.96f),
                      Color::Hex(colors.accent, 0.42f), 2.0f);
    }
    void DrawContents(UiRenderer& ren, const ThemeColors& colors, uint64_t now) const {
        const auto ink = Color::Hex(colors.ink), muted = Color::Hex(colors.muted);
        ren.DrawText(960, 304, "Mariachii  ·  Private testing", 35, ink, true, TextAlign::Center, 960);
        ren.DrawText(960, 400, "What this build shares automatically", 27, ink, true, TextAlign::Center, 950);
        ren.DrawText(960, 455, "The tester hub receives a hashed console ID for key binding, plus your status, build, game and play time.", 22,
                      muted, false, TextAlign::Center, 960);
        ren.DrawText(960, 505, "On startup, it sends previous crash reports and confirmed interruption details.",
                      22, muted, false, TextAlign::Center, 970);
        ren.DrawText(960, 583, "Report Bug lets you review pictures, replays, game audio and controls before sending.", 22,
                      muted, false, TextAlign::Center, 960);
        const auto ns = shown ? now - shown : 0;
        char countdown[64];
        std::snprintf(countdown, sizeof(countdown), "Connecting in %u…",
                      5u - unsigned(ns / 1'000'000'000ull));
        ren.DrawText(960, 666, countdown, 24, ink, true, TextAlign::Center, 840);
        ren.DrawIcon(UiIcon::Cross, 748, 754, 32, Color::Hex(0x2268de));
        ren.DrawText(779, 737, "Connect now", 22, ink, true, TextAlign::Left, 215);
        ren.DrawIcon(UiIcon::Circle, 1060, 754, 32, Color::Hex(0xf04662));
        ren.DrawText(1090, 737, "Exit", 22, ink, true, TextAlign::Left, 160);
    }
};

enum class TesterGateState : uint8_t {
    Checking = 0,
    Ok = 1,
    OutdatedBuild = 2,
    RevokedKey = 3,
    Offline = 4,
    MissingConfig = 5,
    CrashUpload = 6,
    Ready = 7,
    HardwareMismatch = 8,
};

struct TesterGateModel {
    TesterGateState state = TesterGateState::Checking;
    std::string status_title = "Checking Tester Server...";
    std::string status_detail = "Connecting to closed dev-tester hub";
    std::string required_rev;
    std::string tester_name;
    std::string initial_toast;
    uint32_t crashes_done = 0;
    uint32_t crashes_total = 0;
    uint32_t attempt = 1;
    bool retry_requested = false;
    bool receipt_warning = false;

    bool IsBlocked() const {
        return state == TesterGateState::OutdatedBuild ||
               state == TesterGateState::RevokedKey ||
               state == TesterGateState::Offline ||
               state == TesterGateState::MissingConfig ||
               state == TesterGateState::HardwareMismatch;
    }
    bool IsReady() const { return state == TesterGateState::Ready || state == TesterGateState::Ok; }
    bool CanProceed() const { return state == TesterGateState::Ready; }
    float CrashProgress01() const {
        if (crashes_total == 0u) return 1.0f;
        const float p = static_cast<float>(crashes_done) / static_cast<float>(crashes_total);
        return p < 0.0f ? 0.0f : (p > 1.0f ? 1.0f : p);
    }

    void BeginCheck() {
        state = TesterGateState::Checking;
        status_title = "Checking Tester Server...";
        status_detail = "Validating tester key and build revision";
        required_rev.clear();
        tester_name.clear();
        initial_toast.clear();
        crashes_done = 0;
        crashes_total = 0;
        retry_requested = false;
        receipt_warning = false;
    }

    void ApplyMissingConfig(const char* config_path = platform::tester::kDefaultConfigPath) {
        state = TesterGateState::MissingConfig;
        status_title = "Tester config missing";
        status_detail = std::string("Place tester.ini at ") +
                        ((config_path && *config_path) ? config_path : "/data/mariachii/tester.ini");
        required_rev.clear();
    }

    void MarkReady() {
        state = TesterGateState::Ready;
        status_title = "Ready";
        status_detail = tester_name.empty() ? "Connected to tester server" : ("Signed in as " + tester_name);
    }

    void AdvanceFromOk(uint32_t pending_crashes_found) {
        if (pending_crashes_found > 0u) {
            BeginCrashUpload(pending_crashes_found);
        } else {
            MarkReady();
        }
    }

    void ApplyHandshake(const platform::tester::HandshakeResult& res, bool auto_advance_ok = true) {
        tester_name = res.tester_name;
        required_rev = res.required_rev;
        switch (res.status) {
        case platform::tester::HandshakeStatus::Ok:
            state = TesterGateState::Ok;
            status_title = "Handshake verified";
            status_detail = tester_name.empty() ? "Authorized" : ("Signed in as " + tester_name);
            if (auto_advance_ok) {
                AdvanceFromOk(res.pending_crashes_found);
            }
            break;
        case platform::tester::HandshakeStatus::OutdatedBuild:
            state = TesterGateState::OutdatedBuild;
            status_title = "Build outdated — update required";
            status_detail = !res.server_message.empty() ? res.server_message : "Please update to the required revision.";
            break;
        case platform::tester::HandshakeStatus::RevokedKey:
            state = TesterGateState::RevokedKey;
            status_title = "Tester key revoked or invalid";
            status_detail = !res.server_message.empty() ? res.server_message : "Verify tester_key in tester.ini.";
            break;
        case platform::tester::HandshakeStatus::HardwareMismatch:
            state = TesterGateState::HardwareMismatch;
            status_title = "Key bound to another console";
            status_detail = "This tester key is permanently tied to another PS5. Request a separate key for this console.";
            break;
        case platform::tester::HandshakeStatus::MissingConfig:
            ApplyMissingConfig();
            break;
        case platform::tester::HandshakeStatus::Offline:
        default:
            state = TesterGateState::Offline;
            status_title = "Tester server offline or unreachable";
            status_detail = !res.server_message.empty() ? res.server_message : "Check network connection and server status.";
            break;
        }
    }

    void BeginCrashUpload(uint32_t total) {
        state = TesterGateState::CrashUpload;
        crashes_done = 0;
        crashes_total = total;
        receipt_warning = false;
        initial_toast.clear();
        char buf[96];
        std::snprintf(buf, sizeof(buf), "Sending %u pending %s…", total, total == 1u ? "report" : "reports");
        status_title = buf;
        status_detail = "Sending diagnostics from previous sessions";
    }

    void UpdateCrashProgress(uint32_t done, uint32_t total) {
        crashes_done = done;
        crashes_total = total;
    }

    void FinishCrashUpload(const platform::tester::CrashUploadStats& stats) {
        MarkReady();
        crashes_done = stats.uploaded;
        crashes_total = stats.found;
        receipt_warning = stats.failed || stats.needs_review;
        initial_toast.clear();
        if (!stats.found) return;
        status_title = "Hub acknowledged " + std::to_string(stats.uploaded) + " of " +
                       std::to_string(stats.found) + (stats.found == 1u ? " report" : " reports");
        if (stats.needs_review && !stats.failed) {
            status_detail = "Check local cleanup. Do not resend.";
            initial_toast = status_title + " · " + status_detail;
        } else if (stats.needs_review) {
            status_detail = "Keep local data. Ask the hub admin to check delivery.";
            initial_toast = status_title + " · " + status_detail;
        } else if (stats.failed) {
            status_detail = std::to_string(stats.failed) + " pending · will retry on next launch";
            initial_toast = status_title + " · " + status_detail;
        } else if (stats.unclean_exit_reported) {
            status_detail = "The previous interruption was reported without a crash dump.";
            initial_toast = stats.uploaded == 1u ? "Hub acknowledged the previous interruption" :
                            status_title + ", including the previous interruption";
        } else {
            status_detail = "Crash analysis is separate from delivery.";
            initial_toast = status_title;
        }
    }

    bool Retry() {
        if (!IsBlocked()) return false;
        ++attempt;
        BeginCheck();
        retry_requested = true;
        return true;
    }
};

// Shortcuts have no Home toast. Show recovery results in the gate itself
// when Home is absent or another notice would hide the receipt.
struct TesterReceipt {
    static constexpr uint64_t duration = 4'000'000'000ull;
    uint64_t shown = 0;
    bool released = false;

    static bool UseHomeToast(FrontendMode mode, bool download_notice, const char* error, const char* queued) {
        return mode == FrontendMode::Normal && !download_notice && !(error && *error) && !(queued && *queued);
    }
    void Presented(uint64_t now) {
        if (!shown) shown = now;
    }
    bool CanContinue(const TesterGateModel& gate, bool home_toast, uint64_t now, uint32_t held, uint32_t pressed) {
        if (!gate.CanProceed()) return false;
        if (home_toast || gate.initial_toast.empty()) return true;
        if (!shown) return false;
        if (!(held & PadMap::masks[0])) released = true;
        return (released && (pressed & PadMap::masks[0])) || now - shown >= duration;
    }
};
#endif

class MariachiiFrontend {
public:
    ~MariachiiFrontend() { ShutdownPad(); }
    static FrontendMode ReadMode();
    static bool SkipShortcut();
    LaunchSelection Run(gpu::VkContext* vk_ctx, UiRenderer* ren, MariachiiConfig& cfg,
                        const char* launch_error = nullptr, FrontendMode mode = FrontendMode::Normal,
                        const char* initial_toast = nullptr, const LaunchProblem& problem = {});

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    static bool RunTesterStartupGate(UiRenderer* ren, const MariachiiConfig& cfg, std::string* out_toast = nullptr);
#endif

    static bool BackUpAfterPlay(UiRenderer* renderer, const MariachiiConfig& cfg, uint64_t program);
#ifndef MARIACHII_PUBLIC_BUILD
    static bool PresentShaderReport(UiRenderer* ren, const LaunchSelection& sel,
                                    const struct ShaderLaunchReport& report, unsigned seconds_left);
#endif
    static void PresentLoadingFrame(UiRenderer* ren, const LaunchSelection& sel, const char* stage_text,
                                    float progress_01, float elapsed_sec,
                                    const char* capture_ppm_path = nullptr,
                                    const char* detail_text = nullptr, bool can_cancel = false);

private:
    bool InitPad();
    void ShutdownPad();
    struct MenuInput PollPad(uint64_t now_ns);

    platform::MultiPadSet pads_{};
    bool connected_ = false;
    uint32_t previous_ = 0, repeat_ = 0;
    uint64_t next_repeat_ = 0, retry_at_ = 0;
};

} // namespace mariachii::ui

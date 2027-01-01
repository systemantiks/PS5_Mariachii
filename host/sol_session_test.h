// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"
#include "platform/file_status.h"
#include "src/quick_session.h"
#include "ui/perf_overlay.h"
#include "ui/tests/menu_surface.h"

static_assert(mariachii::platform::SingleFileMetadata(S_IFREG | 0777, 0, true));
static_assert(!mariachii::platform::SingleFileMetadata(S_IFREG | 0777, 0, false));
static_assert(mariachii::platform::SingleFileMetadata(S_IFREG, 1, false));
static_assert(mariachii::platform::SingleFileMetadata(S_IFREG, 1, true));
static_assert(!mariachii::platform::SingleFileMetadata(S_IFREG, 2, true));
static_assert(!mariachii::platform::SingleFileMetadata(S_IFREG, 2, false));
static_assert(!mariachii::platform::SingleFileMetadata(S_IFDIR | 0777, 0, true));
static_assert(!mariachii::platform::SingleFileMetadata(S_IFLNK | 0777, 1, true));

#ifdef MARIACHII_SOL_SESSION_TEST
#include <functional>
#include <sys/resource.h>
#include "loader/nro_loader.h"
#include "shader/compiler_interface.h"
#include <ps5platform/kernel.h>

int RunSolLoopback(int argc, char** argv);
namespace mariachii::sol_test {
void PopulateHistory(gpu::DebugControlState&);
std::vector<uint8_t> SupplyFrames(int, const char*, BugCaptureCoordinator&, gpu::DebugControlState&, bool, uint64_t,
                                  const std::function<void(uint64_t)>&);
} // namespace mariachii::sol_test
#endif

namespace mariachii {
// Offscreen presentation boundary. The ticker, input filter, pause handshake,
// GPU readback, menu commands and state transactions use their normal paths.
ui::GameBackdrop QuickSession::PauseSource() const {
#ifdef MARIACHII_SOL_SESSION_TEST
    // A live headless NRO has a resolved readback but no swapchain. Only
    // copy after the ticker has acquired display ownership.
    if (const auto* pixels = recorder_.ReadbackRgbaPtr()) {
        ui::test::Require(kernel_.Frozen() && have_display_, "pause owns the display");
        ui::UiBitmap image{1920, 1080, {}};
        const auto* base = reinterpret_cast<const uint8_t*>(pixels);
        image.rgba.assign(base, base + 1920 * 1080 * 4);
        const bool bgra = recorder_.ReadbackFormat() == VK_FORMAT_B8G8R8A8_UNORM;
        for (size_t at = 0; at < image.rgba.size(); at += 4) {
            if (bgra) std::swap(image.rgba[at], image.rgba[at + 2]);
            image.rgba[at + 3] = 255;
        }
        gpu::DeviceBumpBuffer staging;
        ui::test::Require(staging.Init(&surface_->vk, image.rgba.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
                          staging.IsCoherent(), "guest frame staging");
        auto* upload = staging.MappedBase();
        std::memcpy(upload, image.rgba.data(), image.rgba.size());
        if (surface_->vk.swapchain_format == VK_FORMAT_B8G8R8A8_UNORM) {
            for (size_t at = 0; at < image.rgba.size(); at += 4) std::swap(upload[at], upload[at + 2]);
        }
        surface_->Submit(renderer_, staging.Handle());
        staging.Shutdown();
        const auto* shown = surface_->readback.MappedBase();
        // The marker has equal red and blue, including the bright and dark
        // edges. No channel conversion or filtering is allowed in this copy.
        ui::test::Require(!std::memcmp(shown, image.rgba.data(), image.rgba.size()), "pause image identity");
        if (!surface_->output.empty()) {
            std::vector<uint8_t> bytes;
            ui::test::Require(ui::sol::Store::Encode(image, bytes), "encode reference guest frame");
            std::ofstream saved(surface_->output + "/initial.png", std::ios::binary);
            saved.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            saved.close();
            ui::test::Require(saved.good(), "save reference guest frame");
            surface_->output.clear();
        }
    }
#endif
    return {surface_->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1920, 1080, false};
}

#ifdef MARIACHII_SOL_SESSION_TEST
// Headless Vulkan has no flip observer. Require the actual VI pause plus the
// selected replay ID and its completed, independently marked native image.
bool QuickSession::VerifyReplayOffscreen(uint64_t expected) const {
    if (!dbg_state_ || !kernel_.Frozen() || !have_display_ || kernel_.StopRequested() ||
        ipc_.StepPending() || ipc_.PresentCount() != expected || expected <= replay_start_) return false;
    const uint64_t i = expected - replay_start_ - 1;
    if (i >= 6 || i + replay_remaining_ != menu_.ReplayFrames()) return false;
    auto& dbg = *dbg_state_;
    pthread_mutex_lock(&dbg.mtx);
    const bool selected = dbg.last_status.present_num == expected && dbg.capture_seq_index == i + 1 &&
                          dbg.paired_present_ids[i] == expected;
    const bool retired = !dbg.paired_native_request && dbg.native_done && dbg.mframe_done && dbg.mframe_ok;
    auto burst = dbg.native_result;
    pthread_mutex_unlock(&dbg.mtx);
    if (!selected) return false;
    if (burst) {
        std::lock_guard<std::mutex> lock(burst->lock);
        if (!burst->pixels || burst->width != 1920 || burst->height != 1080 ||
            burst->count != i + 1 || burst->ids[i] != expected) return false;
        const auto* marker = burst->pixels + ((i * 1080 + 540) * 1920 + 960) * 4;
        return marker[0] == ((i & 1) ? 224 : 32) && marker[1] == 17 + 31 * i && marker[2] == marker[0];
    }
    // PollReport may already have transferred the final pair to the encoder.
    // FinishReplay checks all draft IDs and the receiver checks every pixel.
    return retired && replay_remaining_ == 1 && (bug_capture_.Encoding() ||
        (replay_ && replay_->native_frame_ids.size() == i + 1 && replay_->native_frame_ids.back() == expected));
}
#endif

struct SolSessionTest {
    using Pad = kernel::DisplayHandoffTest;
    static void Buttons(uint32_t mask) {
        auto sample = platform::NeutralPadSample();
        sample.connected = true;
        sample.buttons = mask;
        mariachii_host_set_mock_pad(0, 10, platform::kPadPortStandard, &sample, true);
    }

    enum class Step { SaveThenLoad, Check, Park, Skip, Continue, Resumed, PlainQuit, Report, StalePrompt };
    static inline bool shutter = false;
    static inline bool fail_load_focus = false;
    static inline size_t fail_resume_key = 0;
    static inline std::vector<uint32_t> prompt;
    static inline size_t next_key = 0;

#ifdef MARIACHII_SOL_SESSION_TEST
    static int GuestReport(const char* executable, int method, bool replay);

    template<class Tap, class Input>
    static int Send(QuickSession& quick, gpu::DebugControlState& dbg, int method, const char* frames,
                    bool retry, Tap tap, Input input, bool replay,
                    const std::function<void(uint64_t)>& advance = {}) {
        using ui::sol::Page;
        auto& menu = quick.menu_;
        auto& client = platform::tester::GlobalTesterClient();
        auto& ipc = quick.ipc_;
        const auto start_id = ipc.PresentCount();
        const auto initial_audio = Pad::AudioClock(ipc);
        const auto initial_image = quick.view_.Original().rgba;
        const auto incident = quick.incident_.opened_ns;
        const bool recording = method == 4;
        const unsigned count = recording ? 60 : replay ? (method == 2 ? 6 : 1) : 0;
        const auto frozen = [&](uint64_t expected) {
            return quick.kernel_.Frozen() && !quick.kernel_.StopRequested() && quick.have_display_ &&
                   quick.visible_ && !quick.step_at_ && !ipc.StepPending() && ipc.PresentCount() == expected &&
                   quick.incident_.opened_ns == incident;
        };
        // Generation changes catch even a transient request retired before
        // the next input tick. No capture producer may be installed on Send.
        const auto hooks = [&] {
            pthread_mutex_lock(&dbg.mtx);
            const bool clear = !dbg.req_mframe && !dbg.native_request && !dbg.paired_native_request &&
                               !dbg.capture_chunk_cb && !dbg.native_result;
            const uint64_t generation = (uint64_t(dbg.screenshot_generation) << 32) | dbg.capture_sequence;
            pthread_mutex_unlock(&dbg.mtx);
            ui::test::Require(clear && !quick.bug_capture_.MframeRequestId() &&
                              !quick.bug_capture_.NativeRequestId(), "no live report hooks");
            return generation;
        };
        const auto before = hooks();
        CHECK(frozen(start_id) && incident && !initial_image.empty());
        constexpr unsigned cross = 0, up = 12, down = 13, right = 15;
        tap(up);
        tap(up);
        tap(cross);
        CHECK(menu.page == Page::ReportBug);
        uint64_t send = 0, returned = 0, fixture_ns = 0;
        if (retry) {
            CHECK(menu.focus == 5 && client.HasPending());
            tap(cross);
            CHECK(menu.page == Page::Delivery && menu.focus == 0);
            tap(down);
            CHECK(menu.focus == 1);
        } else {
            for (int i = 1; i < std::min(4, method); ++i) tap(down);
            tap(cross);
            CHECK(menu.page == Page::ReportReview && !client.Busy() && !client.HasPending());
            for (int i = 4; i < method; ++i) tap(right);
            CHECK(menu.symptom == std::max(0, method - 4));
            if (method == 2 || recording) {
                CHECK(!menu.Enabled(4) && menu.step_input.Mask() == 0);
                tap(2);
                CHECK(menu.page == Page::StepInputs && menu.focus == 0);
                for (unsigned i = 0; i < 3; ++i) {
                    tap(right);
                    CHECK(menu.step_input.dir[i] == 1);
                    tap(down);
                }
                tap(cross);
                CHECK(menu.step_input.Mask() == 0x4001);
                tap(1);
                CHECK(menu.page == Page::ReportReview && menu.ReplayFrames() > 0);
            }
            if (menu.focus == 3) tap(up);
            for (int i = 0; i < 2 && menu.focus < 2; ++i) tap(down);
            CHECK(menu.focus == 2);
            tap(cross);
            CHECK(menu.writing_note && menu.note_editor.focus == 10);
            using Key = ui::JardinKeyboard::Shortcut;
            auto key = [&](Key k) { tap(menu.note_editor.Source(k)); };
            key(Key::Shift);
            for (int i = 0; i < 3; ++i) key(Key::Right);
            key(Key::Select);
            key(Key::Up);
            for (int i = 0; i < 4; ++i) key(Key::Left);
            key(Key::Select);
            for (int i = 0; i < method; ++i) key(Key::Right);
            key(Key::Select);
            key(Key::Done);
            CHECK(!menu.writing_note && ui::KeyboardUtf8(menu.report_note) == "R0" + std::to_string(method));
            tap(down);
            CHECK(menu.focus == 3 && menu.ReplayFrames() ==
                  (recording ? 60u : method > 3 ? 0u : method == 2 ? 6u : 1u));
            CHECK(frozen(start_id) && hooks() == before && Pad::AudioClock(ipc) == initial_audio);
            if (replay || recording) {
                const auto receipt = client.GetUploadProgress().report_id;
                const auto begin = platform::NowNs();
                tap(cross);
                CHECK(menu.preparing_replay && !menu.replay_ready && quick.visible_ && !quick.have_display_ &&
                      quick.step_at_ && quick.replay_remaining_ == count && quick.bug_capture_.IsActive() == replay);
                CHECK(!client.Busy() && !client.HasPending());
                if (frames) {
                    CHECK(advance);
                    (void)sol_test::SupplyFrames(method, frames, quick.bug_capture_, dbg, false, 0, advance);
                }
                const auto end = platform::NowNs() + 25000000000ull;
                while (menu.preparing_replay && platform::NowNs() < end) {
                    CHECK(!client.Busy() && !client.HasPending() && !quick.kernel_.StopRequested() &&
                          menu.page == Page::ReportReview && quick.visible_ && ipc.PresentCount() <= start_id + count);
                    input(ui::PadMap::masks[cross]);
                    ::usleep(1500);
                }
                // Holding the original capture button through the return to
                // Review must never activate the newly focused Send button.
                input(ui::PadMap::masks[cross]);
                input(ui::PadMap::masks[cross]);
                CHECK(frozen(start_id + count) && menu.page == Page::ReportReview && menu.replay_ready &&
                      !menu.preparing_replay && !quick.replay_remaining_ && bool(quick.replay_) == replay);
                CHECK(!client.Busy() && !client.HasPending() && client.GetUploadProgress().report_id == receipt);
                if (recording) {
                    CHECK(menu.attached_frames && !menu.audio_playing && hooks() == before &&
                          quick.audio_attachment_.size() == size_t(menu.attached_frames) * 2);
                    CHECK(std::any_of(quick.audio_attachment_.begin(), quick.audio_attachment_.end(),
                                      [](int16_t value) { return value != 0; }));
                    const auto stopped = Pad::AudioClock(ipc);
                    tap(3);
                    CHECK(menu.audio_playing && !client.Busy() && frozen(start_id + count));
                    tap(3);
                    CHECK(!menu.audio_playing && Pad::AudioClock(ipc) == stopped);
                } else {
                    const auto& draft = *quick.replay_;
                    CHECK(!draft.paused_only && !draft.paused_fallback &&
                          draft.native_frame_ids.size() == count && !draft.paused_png.empty() &&
                          !draft.screenshot_png.empty() && draft.extra_screenshots_png.size() == count - 1 &&
                          draft.payload_type == (count == 6 ? "mseq" : "mframe") &&
                          !draft.payload_path.empty() && fs::file_size(draft.payload_path) > 0);
                    for (unsigned i = 0; i < count; ++i) CHECK(draft.native_frame_ids[i] == start_id + i + 1);
                    CHECK(hooks() != before);
                    if (method == 2) {
                        CHECK(menu.Looping());
                        tap(3);
                        CHECK(menu.loop_paused);
                        const auto index = menu.LoopIndex();
                        for (unsigned i = 0; i < count; ++i) {
                            tap(right);
                            CHECK(menu.LoopIndex() == (index + i + 1) % count && frozen(start_id + count));
                        }
                        tap(3);
                        CHECK(!menu.loop_paused);
                    }
                }
                fixture_ns = platform::NowNs() - begin;
            } else {
                tap(down);
                CHECK(!quick.replay_ && !menu.replay_ready && !menu.preparing_replay);
            }
            CHECK(menu.focus == 4 && !quick.bug_capture_.IsActive() && !quick.view_.Original().rgba.empty());
        }
        const auto generation = hooks();
        const auto audio = Pad::AudioClock(ipc);
        CHECK(replay || (generation == before && (recording ? audio > initial_audio : audio == initial_audio)));
        const auto still_paused = [&] {
            return frozen(start_id + count) && generation == hooks() && Pad::AudioClock(ipc) == audio;
        };
        CHECK(still_paused() && quick.view_.Original().rgba == initial_image);
        send = platform::NowNs();
        tap(cross);
        returned = platform::NowNs();
        CHECK(still_paused() && menu.page == Page::Delivery && !quick.replay_ && !menu.preparing_replay);
        if (replay || retry) CHECK(!quick.bug_capture_.IsActive());
        else CHECK(quick.bug_capture_.IsActive() && quick.bug_capture_.Encoding());
        const auto deadline = platform::NowNs() + 25000000000ull;
        uint64_t max_tick = 0;
        while ((quick.bug_capture_.IsActive() || client.Busy()) && platform::NowNs() < deadline) {
            ::usleep(2000);
            const auto start = platform::NowNs();
            input(0);
            CHECK(still_paused() && menu.page == Page::Delivery);
            max_tick = std::max<uint64_t>(max_tick, platform::NowNs() - start);
        }
        input(0);
        CHECK(still_paused() && menu.page == Page::Delivery && quick.view_.Original().rgba == initial_image);
        CHECK(!quick.bug_capture_.IsActive() && !client.Busy());
        std::printf("R0%d delivery frozen retry=%d replay_steps=%u present=%llu audio=%llu\n",
                    method, int(retry), count, static_cast<unsigned long long>(ipc.PresentCount()),
                    static_cast<unsigned long long>(audio));
        const auto completed = platform::NowNs();
        struct rusage usage{};
        CHECK(!::getrusage(RUSAGE_SELF, &usage));
        std::printf("report_cost R0%d retry=%d send_ms=%.3f fixture_ms=%.3f max_tick_ms=%.3f total_ms=%.3f process_rss_kib=%ld\n",
                    method, int(retry), (returned - send) / 1e6, fixture_ns / 1e6, max_tick / 1e6,
                    (completed - send) / 1e6, usage.ru_maxrss);
        return 0;
    }
#endif

    static int Boot(const std::string& root, Step step, int method = 0, const char* frames = nullptr,
                    bool retry = false) {
        using ui::sol::Page;
        constexpr unsigned cross = 0, back = 1, tools = 5, photo = 7, up = 12, down = 13, right = 15;
        const auto mask = [](unsigned key) { return ui::PadMap::masks[key]; };
        const bool first = step == Step::SaveThenLoad || step == Step::Park ||
                           step == Step::PlainQuit || step == Step::Report;
        ui::MariachiiConfig cfg;
        cfg.data_root = root;
        cfg.profile = 2;
        cfg.sounds = false;
        const auto profile = cfg.ProfileRoot();
        if (first && !retry) {
            fs::create_directories(profile);
            std::ofstream(profile + "/.sol-disposable") << "disposable-profile-2\n";
        }
        CHECK(DisposableRestoreProfile(root, 2));
        ui::test::Surface surface(nullptr, true);
        auto renderer = std::make_unique<ui::UiRenderer>();
        CHECK(renderer->Init(&surface.vk));
        ui::PerfOverlay overlay;
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto recorder = std::make_unique<gpu::ParallelRecorder>();
        auto stage = std::make_unique<gpu::Stage1FrontEnd>();
        gpu::DeviceBumpBuffer ubo;
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, profile, 11));
        auto& ipc = kern->Ipc();
        mariachii_host_reset_mock_pads();
        ipc.SetUiRuntimeConfig(cfg.buttons, 0, 0, &overlay, 0,
            [](void* ctx) { static_cast<kernel::Microkernel*>(ctx)->RequestStop(); }, kern.get());
        LiveStateSession backend;
        const auto title = method ? "Sol R0" + std::to_string(method) + " fixture" : "Session test";
        QuickSession quick(*kern, st, *recorder, *renderer, overlay, cfg, title, profile);
        quick.surface_ = &surface;
        // A marker alone must not permit rewinding a session on a shared SD mount.
        CHECK(!quick.RestorePermitted());
        const std::string shared = ipc.SdmcDir();
        const auto marker = profile + "/.sol-disposable";
        const auto sd = profile + "/sdmc";
        // Retry boots the same profile. The first send already established its mount.
        if (retry) CHECK(fs::is_directory(sd) && !fs::is_symlink(sd));
        if (first && !retry) {
            fs::rename(marker, marker + ".parked");
            CHECK(PrepareQuickStorage(ipc, cfg) && shared == ipc.SdmcDir());
            std::ofstream(marker) << "disposable-profile-3\n";
            CHECK(!PrepareQuickStorage(ipc, cfg));
            fs::rename(marker + ".parked", marker);
            fs::create_directory_symlink(fs::absolute(profile), sd);
            CHECK(!PrepareQuickStorage(ipc, cfg) && shared == ipc.SdmcDir());
            fs::remove(sd);
        }
        CHECK(PrepareQuickStorage(ipc, cfg));
        CHECK(sd == ipc.SdmcDir() && quick.RestorePermitted());
        if (first) {
            fs::rename(sd, sd + ".parked");
            fs::create_directory_symlink(fs::absolute(profile), sd);
            CHECK(!quick.RestorePermitted());
            fs::remove(sd);
            fs::rename(sd + ".parked", sd);
        }
        CHECK(backend.Init(*mem, *kern, st, nullptr, stage.get(), profile, 2, 11, 11));
        quick.SetStateBackend(backend.MakeQuickBackend());
        const std::string file = ui::SaveStore(profile, 11).LivePath() + "/progress";
        if (first) fs::create_directories(fs::path(file).parent_path());
        auto& ram = mem->FastmemBase()[0x8002a000ull];
        auto play = [&](char pos) {
            if (kern->Frozen() || kern->Pausing()) return false;
            st.x[7] = ram = pos;
            std::ofstream out(file, std::ios::binary);
            out.put(pos);
            out.close();
            return bool(out);
        };
        auto at = [&](char pos) {
            return st.x[7] == uint64_t(pos) && ram == uint8_t(pos) && std::ifstream(file).get() == pos;
        };
        auto& menu = quick.menu_;
        if (first) {
            CHECK(!quick.CheckResumeOnBoot(platform::NowNs()));
            CHECK(!menu.QuickResume() && !fs::exists(quick.store_.ResumePath()));
            CHECK(play(step == Step::SaveThenLoad ? 'A' : 'C'));
        } else if (step == Step::StalePrompt) {
            CHECK(menu.QuickResume() && menu.resume.Used() && std::ifstream(file).get() == 'D');
            const auto archives = QuickArchives(quick.store_);
            Buttons(0);
            CHECK(!Pad::PollShortcut(ipc, true));
            // Show Start Normally, then lose the redraw that moves back to Resume.
            prompt.assign(22, 0);
            prompt.push_back(mask(down));
            prompt.push_back(0);
            prompt.push_back(mask(up));
            fail_resume_key = prompt.size();
            prompt.insert(prompt.end(), 18, mask(cross));
            // Only a fresh press after recovery may select Start Normally.
            prompt.insert(prompt.end(), {0, 0, mask(back), 0, mask(cross)});
            CHECK(quick.CheckResumeOnBoot(platform::NowNs()));
            CHECK(!fail_resume_key && next_key >= prompt.size() && !kern->Frozen() && !quick.visible_);
            CHECK(!quick.WantsSoftRestart() && !kern->StopRequested() && !fs::exists(quick.store_.PendingPath()));
            CHECK(std::ifstream(file).get() == 'D' && QuickArchives(quick.store_) == archives);
        } else if (step == Step::Skip || step == Step::Continue) {
            CHECK(menu.QuickResume() && menu.resume.Used());
            const bool skip = step == Step::Skip;
            const auto original = ui::sol::handoff::Version(quick.store_.ResumePath());
            Buttons(0);
            CHECK(!Pad::PollShortcut(ipc, true));
            // The launcher can deliver a second button edge just as it yields
            // the display. It must not accept a restore before the choices show.
            prompt.assign(22, skip ? mask(cross) : 0);
            prompt.push_back(0);
            if (skip) {
                prompt.push_back(mask(down));
                prompt.push_back(0);
            }
            prompt.push_back(mask(cross));
            CHECK(quick.CheckResumeOnBoot(platform::NowNs()));
            CHECK(next_key >= prompt.size() && !kern->Frozen() && !quick.visible_);
            CHECK(kern->StopRequested() == !skip && quick.WantsSoftRestart() == !skip);
            CHECK(std::ifstream(file).get() == (skip ? 'C' : 'D'));
            CHECK(ui::sol::handoff::Version(quick.store_.ResumePath()) == original);
            if (skip) CHECK(play('D'));
        } else {
            const bool resume = step == Step::Resumed;
            CHECK(std::ifstream(file).get() == (resume ? 'D' : 'B'));
            const auto archives = QuickArchives(quick.store_);
            std::string source, error;
            bool rejected = false;
            CHECK(quick.ConsumePendingRestore(true, source, rejected) && !rejected);
            CHECK(source == (resume ? quick.store_.ResumePath() : quick.store_.SlotPath(0)));
            auto version = quick.ClaimedVersion(source);
            CHECK(backend.RestoreFromFile(source, &error, &version));
            CHECK(quick.FinishPendingRestore(source, true, backend.RestoredGameMs()));
            CHECK(at(resume ? 'C' : 'A'));
            // Thread release alone is not a successful Load or Quick Resume.
            CHECK(quick.deferred_source_ == source && !quick.handoff_warning_);
            CHECK(!menu.restore_allowed && quick.handoff_message_.empty());
            quick.FinishDisplayedRestore();
            CHECK(quick.deferred_source_ == source && quick.handoff_message_.empty());
            CHECK(ui::sol::handoff::Version(source) == version && QuickArchives(quick.store_) == archives);
            CHECK(quick.RestoreUnconfirmed());
            const auto limit = quick.started_ + RestorePicture::kTimeoutNs;
            if (!resume) {
                // The guest never submits. Stop without marking the load successful.
                quick.Tick(limit - 1);
                CHECK(!kern->StopRequested());
                quick.Tick(limit);
                CHECK(kern->StopRequested() && quick.RestoreUnconfirmed());
            } else {
                // A delayed real flip can arrive while playing. No filesystem
                // mutation is allowed until the next pause or session close.
                auto& pic = quick.restore_picture_;
                pic.Observe(pic.initial + 1, 0);
                CHECK(quick.RestoreUnconfirmed());
                pic.Observe(pic.initial + 1, 1);
                CHECK(!quick.RestoreUnconfirmed() && ui::sol::handoff::Version(source) == version);
                quick.FinishDisplayedRestore();
                CHECK(!fs::exists(source) && quick.handoff_message_ == "Quick Resume restored");
            }
        }
        std::thread guest;
        struct Join {
            kernel::Microkernel& kernel;
            std::thread& guest;
            ~Join() {
                if (!guest.joinable()) return;
                kernel.ResumeGuest(1);
                guest.join();
            }
        } join{*kern, guest};
        auto input = [&](uint32_t buttons) {
            Buttons(buttons);
            quick.Tick(platform::NowNs());
        };
        auto tap = [&](unsigned key) {
            input(0);
            input(mask(key));
        };
        auto open = [&] {
            renderer->BeginBuild();
            renderer->DrawRect(0, 0, 1920, 1080, 0, {0.08f, 0.15f, 0.28f, 1.f});
            renderer->DrawRect(0, ram == 'A' ? 320 : 640, 1920, 240, 0, {1.f, 0.85f, 0.28f, 1.f});
            if (step == Step::Report && !retry) surface.output = root;
            surface.Draw(*renderer, "initial");
            surface.output.clear();
            Buttons(0);
            CHECK(!Pad::PollShortcut(ipc, surface.frame == 1));
            Buttons(ui::MariachiiConfig::QuitHotkeyButtonMask(0));
            CHECK(!Pad::PollShortcut(ipc) && ipc.QuickRequested());
            const auto requested = platform::NowNs();
#ifdef MARIACHII_SOL_SESSION_TEST
            const auto frames_before = ipc.OutputCounters().TotalFramesOutput();
#endif
            quick.Tick(requested);
#ifdef MARIACHII_SOL_SESSION_TEST
            if (step == Step::Report && !retry)
                std::printf("R0%d menu_requested_ns=%llu audio_frames=%llu..%llu\n", method,
                            static_cast<unsigned long long>(requested),
                            static_cast<unsigned long long>(frames_before),
                            static_cast<unsigned long long>(ipc.OutputCounters().TotalFramesOutput()));
#endif
            CHECK(kern->Pausing() && !kern->Frozen());
            guest = std::thread([&] { kern->ParkDispatcher(st); });
            for (int i = 0; i < 1000 && !quick.visible_; ++i) {
                ::usleep(1000);
                input(0);
            }
            CHECK(quick.visible_ && quick.have_display_ && kern->Frozen());
#ifdef MARIACHII_SOL_SESSION_TEST
            if (step == Step::Report)
                std::printf("menu_cost R0%d retry=%d request_to_view_ms=%.3f\n",
                            method, int(retry), (platform::NowNs() - requested) / 1e6);
#endif
            CHECK(quick.view_.Original().rgba.size() == 1920u*1080*4);
            CHECK(menu.page == Page::Main && menu.CanRestore());
            return 0;
        };
        if (step == Step::Report) {
#ifdef MARIACHII_SOL_SESSION_TEST
            quick.recorded_fixture_ = true;
            auto dbg = std::make_unique<gpu::DebugControlState>();
            sol_test::PopulateHistory(*dbg);
            quick.SetDebugState(dbg.get());
            CHECK(!open());
            auto advance = [&](uint64_t id) {
                const auto deadline = platform::NowNs() + 3000000000ull;
                while (!ipc.StepPending() && platform::NowNs() < deadline) {
                    input(ui::PadMap::masks[cross]);
                    ::usleep(500);
                }
                ui::test::Require(ipc.StepPending() && !kern->Frozen() && !kern->Pausing() && !quick.have_display_ &&
                                  ipc.PresentCount() + 1 == id && !platform::tester::GlobalTesterClient().Busy(),
                                  "VI step was not armed");
                guest.join();
                Pad::PresentFixture(ipc);
                ui::test::Require(kern->Pausing() && !ipc.StepPending() && ipc.PresentCount() == id,
                                  "VI step did not request a pause");
                guest = std::thread([&] { kern->ParkDispatcher(st); });
            };
            CHECK(!Send(quick, *dbg, method, frames, retry, tap, input, !retry && method <= 3, advance));
            quick.SetDebugState(nullptr);
#else
            CHECK(false);
#endif
        } else if (step == Step::SaveThenLoad) {
            CHECK(!open());
            input(0);
            shutter = true;
            input(mask(photo));
            CHECK(!shutter);
            ui::UiBitmap preview;
            CHECK(quick.store_.Read(0, preview) && preview.rgba == quick.view_.Original().rgba);
            ::usleep(250000);
            tap(down);
            tap(cross);
            CHECK(menu.page == Page::Save && menu.focus == 0);
            tap(cross);
            CHECK(!menu.problem && menu.page == Page::Main && menu.slots[0].Used());
            CHECK(quick.store_.ReadSlotThumbnail(0, preview, 11, quick.backend_.expected_schema) &&
                  preview.w == 320 && preview.h == 180);
            tap(back);
            for (int i = 0; i < 80 && quick.visible_; ++i) {
                ::usleep(5000);
                input(0);
            }
            CHECK(!quick.visible_ && !kern->Pausing() && !kern->Frozen());
            guest.join();
            CHECK(at('A') && play('B'));
            CHECK(!open());
            CHECK(menu.slots[0].Used());
            tap(down);
            tap(right);
            tap(cross);
            CHECK(menu.page == Page::Load);
        } else if (step == Step::Park || step == Step::PlainQuit) {
            CHECK(!open());
            if (step == Step::Park) {
                tap(tools);
                for (int i = 0; i < 5 && menu.focus != 5; ++i) tap(down);
                CHECK(menu.page == Page::Tools && menu.focus == 5);
                tap(cross);
                CHECK(menu.QuickResume());
                tap(tools);
            }
            CHECK(menu.page == Page::Main && menu.focus == 0);
            tap(up);
            tap(cross);
            CHECK(menu.page == Page::Quit && menu.focus == 0);
#ifdef MARIACHII_SOL_SESSION_TEST
            if (step == Step::Park) {
                using ui::sol::Action;
                tap(down);
                CHECK(quick.bug_capture_.Start(Action::ReportGraphics, nullptr, quick.view_.Original(),
                                               "test", 11, root, platform::NowNs(), {}, {}, {},
                                               BugCaptureCoordinator::Mode::Paused));
                CHECK(menu.focus == 1 && quick.bug_capture_.IsActive());
                quick.Execute(Action::Quit, platform::NowNs());
                CHECK(!kern->StopRequested() && menu.problem && !menu.quit_failed &&
                      menu.focus == 0 && menu.Count() == 2 && menu.QuickResume());
                quick.bug_capture_.Cancel(nullptr);
            }
#endif
            tap(down);
            tap(cross);
            CHECK(!kern->StopRequested());
            ::usleep(910000);
            input(mask(cross));
            CHECK(kern->StopRequested() && !quick.WantsSoftRestart());
            guest.join();
            CHECK(at('C') && menu.resume.Used() == (step == Step::Park));
            CHECK(fs::exists(quick.store_.ResumePath()) == (step == Step::Park));
        }
        if (step == Step::SaveThenLoad) {
            const auto archives = QuickArchives(quick.store_);
            CHECK(archives.size() == 1 && archives.contains("slot_0.sol"));
            tap(cross);
            CHECK(menu.page == Page::Confirm && menu.focus == 0 && menu.confirm == ui::sol::Action::Load);
            // Accepting the default selection must cancel without a restart.
            tap(cross);
            CHECK(menu.page == Page::Load && menu.slot == 0 && kern->Frozen() && at('B'));
            CHECK(!quick.WantsSoftRestart() && !kern->StopRequested() && !fs::exists(quick.store_.PendingPath()));
            CHECK(QuickArchives(quick.store_) == archives);
            // Cancel remains on screen when the redraw selecting Load fails.
            tap(cross);
            input(0);
            CHECK(menu.page == Page::Confirm && menu.focus == 0);
            const auto cancel_frame = surface.frame;
            fail_load_focus = true;
            input(mask(down));
            CHECK(!fail_load_focus && surface.frame == cancel_frame);
            input(mask(cross));
            CHECK(!quick.WantsSoftRestart() && !kern->StopRequested() && !fs::exists(quick.store_.PendingPath()));
            CHECK(surface.frame > cancel_frame);
            ::usleep(220000);
            input(mask(cross));
            CHECK(kern->Frozen() && quick.visible_ && quick.have_display_ && at('B'));
            CHECK(!quick.WantsSoftRestart() && !kern->StopRequested() && !fs::exists(quick.store_.PendingPath()));
            CHECK(QuickArchives(quick.store_) == archives);
            tap(back);
            CHECK(menu.page == Page::Load && menu.slot == 0);
            tap(cross);
            CHECK(menu.page == Page::Confirm && menu.focus == 0);
            tap(down);
            CHECK(Confirmed(menu, ui::sol::Action::Load));
            tap(cross);
            CHECK(quick.WantsSoftRestart() && kern->StopRequested() && fs::exists(quick.store_.PendingPath()));
            guest.join();
            CHECK(at('B') && QuickArchives(quick.store_) == archives);
        }
        quick.Close();
        if (step == Step::Check) {
            CHECK(!fs::exists(quick.store_.Directory() + "/restoring"));
            CHECK(quick.RestoreUnconfirmed() && quick.handoff_message_.empty());
            CHECK(fs::exists(quick.store_.SlotPath(0)) && !fs::exists(quick.store_.PendingPath()));
        }
        if (guest.joinable()) {
            kern->ResumeGuest(1);
            guest.join();
        }
        kern->Shutdown();
        mariachii_host_reset_mock_pads();
        jit->Shutdown();
        mem->Shutdown();
        renderer->Shutdown();
        std::fprintf(stderr, "Sol session %u: disk %c, %u native draws\n",
                     unsigned(step), std::ifstream(file).get(), surface.frame);
        return 0;
    }

    // Exercise the real CMIF waits through both guest SVCs. No host socket is opened.
    static int BsdWaits(const std::string& root) {
        auto mem = std::make_unique<memory::GuestMemory>();
        auto jit = std::make_unique<cpu::A64Jit>();
        auto kern = std::make_unique<kernel::Microkernel>();
        auto stage = std::make_unique<gpu::Stage1FrontEnd>();
        gpu::DeviceBumpBuffer ubo;
        cpu::CpuState st{};
        CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, st, root, 11));
        auto& ipc = kern->Ipc();
        const auto path = root + "/wait.sol";
        state::Checkpoint checkpoint;
        CHECK(checkpoint.Init(*mem, 11, 1) && kern->FreezeQuiescentAtBoot(st));
        {
            state::Archive out;
            CHECK(out.Create(path, checkpoint.Key(), {1, 2, {}}));
            CHECK(checkpoint.Transfer(out, *kern, st) && out.Finish());
        }
        kern->UnfreezeQuiescentAtBoot();
        constexpr uint64_t control = 0x80031000, data = 0x80021000, buffer = 0x80032000;
        auto* msg = reinterpret_cast<uint32_t*>(mem->FastmemBase() + control);
        auto* ready = reinterpret_cast<uint64_t*>(mem->FastmemBase() + data);
        std::strcpy(reinterpret_cast<char*>(msg), "sm:");
        uint32_t sm = 0, name[2]{};
        CHECK(!ipc.ConnectToNamedPort(&sm, control) && sm);
        std::memcpy(name, "bsd:u", 5);
        BuildCmifReq(msg, 1, name, 2);
        CHECK(!ipc.SendSyncRequest(sm, control));
        const auto bsd = ReadCmifResp(msg, false).move_h;
        BuildCmifReq(msg, 12, nullptr, 0); // Accept a loopback descriptor for select.
        CHECK(bsd && !ipc.SendSyncRequest(bsd, control));
        const auto fd = ReadCmifResp(msg, false).words[0];
        CHECK(fd && fd < 63);
        const uint64_t mask = uint64_t{1} << fd;
        enum class End { Write, Timeout, Close, Stop };
        auto probe = [&](bool select, End end) {
            const bool timed = end == End::Timeout;
            const uint64_t va = select ? buffer : st.tpidrro_el0;
            auto* tls = reinterpret_cast<uint32_t*>(mem->FastmemBase() + va);
            const uint32_t args[] = {select ? fd + 1 : 1, timed ? 100u : UINT32_MAX,
                                     0, 0, 100000, 0, timed ? 0u : 1u};
            BuildCmifReq(tls, select ? 5 : 6, args, select ? 7 : 2, false, 0, 0, 0, data, 8);
            const auto input = select ? mask | 1u : uint64_t(fd) | (uint64_t{1} << 32);
            *ready = input;
            st.svc_num = select ? kernel::kSvcSendSyncRequestWithUserBuffer : kernel::kSvcSendSyncRequest;
            st.x[0] = select ? va : bsd;
            st.x[1] = 256;
            st.x[2] = bsd;
            std::atomic<bool> returned{false};
            bool handled = false;
            const auto start = ipc.GuestNowNs();
            std::thread caller([&] { handled = kern->HandleSvc(st); returned.store(true); });
            struct Join {
                kernel::Microkernel& kernel;
                std::thread& caller;
                ~Join() {
                    if (!caller.joinable()) return;
                    kernel.RequestStop();
                    caller.join();
                }
            } join{*kern, caller};
            ::usleep(5000);
            kern->RequestPause();
            for (unsigned i = 0; i < 500 && !returned && !kern->TryFreeze(st); ++i) ::usleep(1000);
            CHECK(kern->Frozen() && !returned && *ready == input);
            if (end == End::Write) {
                // An in-flight writer can finish between releasing the BSD lock
                // and the freeze. Its epoch must survive the pause.
                BuildCmifReq(msg, 24, &fd, 1);
                CHECK(!ipc.SendSyncRequest(bsd, control));
                CHECK(ReadCmifResp(msg, false).words[0] == 8);
                // A save records the unanswered request. This session cannot be
                // replaced while the request is live. Neither may touch guest RAM.
                const auto parked = root + (select ? "/select.sol" : "/poll.sol");
                for (bool reading : {false, true}) {
                    state::Archive ar;
                    state::Preview preview{3, 4, {}};
                    CHECK(reading ? ar.Open(path, checkpoint.Key(), preview)
                                  : ar.Create(parked, checkpoint.Key(), preview));
                    const auto at = ar.Position();
                    if (reading) {
                        CHECK(!checkpoint.Transfer(ar, *kern, st) && ar.Position() == at);
                        CHECK(std::strstr(ar.Error(), "socket"));
                    } else {
                        CHECK(checkpoint.Transfer(ar, *kern, st) && ar.Position() > at && ar.Finish());
                    }
                    CHECK(*ready == input);
                }
            } else if (timed) {
                const auto frozen = ipc.GuestNowNs();
                ::usleep(130000);
                CHECK(ipc.GuestNowNs() == frozen);
            } else if (end == End::Close) {
                BuildCmifReq(msg, 26, &fd, 1);
                CHECK(!ipc.SendSyncRequest(bsd, control));
            }
            CHECK(!returned && *ready == input);
            if (end == End::Stop) kern->RequestStop();
            else kern->ResumeGuest();
            caller.join();
            CHECK(handled && !st.x[0] && returned);
            const auto reply = ReadCmifResp(tls, false);
            CHECK(!reply.rc && !reply.words[1] && reply.words[0] == unsigned(end == End::Write));
            if (timed) CHECK(ipc.GuestNowNs() - start >= 99'000'000);
            if (select) CHECK(*ready == (end == End::Write ? mask : 0));
            else CHECK(*ready == (end == End::Write ? input | (uint64_t{1} << 48) : input));
            return 0;
        };
        for (bool select : {false, true}) {
            CHECK(!probe(select, End::Write));
            CHECK(!probe(select, End::Timeout));
        }
        CHECK(!probe(true, End::Close) && !probe(false, End::Stop));
        kern->Shutdown();
        jit->Shutdown();
        mem->Shutdown();
        std::fprintf(stderr, "BSD pause: poll/select, timed waits, parked checkpoint, close and stop passed\n");
        return 0;
    }

    static int Run(const std::string& root) {
        const auto waits = ::fork();
        CHECK(waits >= 0);
        if (!waits) {
            ::alarm(10);
            ::_exit(BsdWaits(root));
        }
        int result = 0;
        CHECK(::waitpid(waits, &result, 0) == waits && WIFEXITED(result) && WEXITSTATUS(result) == 0);
        for (auto step : {Step::SaveThenLoad, Step::Check, Step::Park,
                          Step::Skip, Step::StalePrompt, Step::Continue, Step::Resumed, Step::PlainQuit}) {
            const auto path = root + (step < Step::Park ? "/slots" : step == Step::PlainQuit ? "/plain" : "/park");
            const auto child = ::fork();
            CHECK(child >= 0);
            if (!child) ::_exit(Boot(path, step));
            int status = 0;
            CHECK(::waitpid(child, &status, 0) == child);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        return 0;
    }
};

#ifdef MARIACHII_SOL_SESSION_TEST
namespace sol_test {
int RunGuestReport(const char* executable, int method, bool replay) {
    return SolSessionTest::GuestReport(executable, method, replay);
}

int RunMenu(int method, const char* frames, bool retry) {
    return SolSessionTest::Boot("native-session-" + std::to_string(method),
                                SolSessionTest::Step::Report, method, frames, retry);
}
} // namespace sol_test
#endif

bool QuickSession::PresentMenu() {
    if (SolSessionTest::fail_load_focus) {
        ui::test::Require(Confirmed(menu_, ui::sol::Action::Load), "failed redraw selecting Load");
        SolSessionTest::fail_load_focus = false;
        return false;
    }
    if (SolSessionTest::fail_resume_key && SolSessionTest::next_key == SolSessionTest::fail_resume_key) {
        ui::test::Require(menu_.page == ui::sol::Page::Continue && menu_.focus == 0, "failed redraw selecting Resume");
        SolSessionTest::fail_resume_key = 0;
        SolSessionTest::Buttons(SolSessionTest::prompt.at(SolSessionTest::next_key++));
        return false;
    }
    if (SolSessionTest::shutter) {
        // A white shutter flash belongs on screen but must never leak into the saved PNG.
        SolSessionTest::shutter = false;
        surface_->Submit(renderer_);
        int lo = 765, hi = 0;
        auto* px = surface_->readback.MappedBase();
        for (int i = 0; i < 1920 * 1080; ++i, px += 4) {
            const int luma = px[0] + px[1] + px[2];
            lo = std::min(lo, luma);
            hi = std::max(hi, luma);
        }
        ui::test::Require(lo > 440 && hi - lo > 100, "shutter flash without clipping the frame");
    } else {
        surface_->Draw(renderer_, "session-" + std::to_string(surface_->frame));
    }
    // Boot prompts run their own blocking event loop. Supply real controller edges
    // between frames, with a hard bound in case the prompt becomes unreachable.
    if (!SolSessionTest::prompt.empty()) {
        const auto i = SolSessionTest::next_key++;
        ui::test::Require(i < 120, "startup prompt closed within 120 frames");
        SolSessionTest::Buttons(i < SolSessionTest::prompt.size() ? SolSessionTest::prompt[i] : 0);
    }
    return true;
}
} // namespace mariachii

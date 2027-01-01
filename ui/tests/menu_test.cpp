// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/ui_renderer.h"
#include "ui/menu.h"
#include "shader/launch_shader_prep.h"
#include "ui/creator.h"
#include "ui/tests/home_preview.h"
#include "ui/tests/menu_surface.h"
#include "ui/menu_audio.h"
#include "ui/perf_overlay.h"
#include "ui/quick_view.h"
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "ui/frontend.h"
#endif
#include "ui/jardin_keyboard.h"
#include "ui/assets.h"
#include "ui/artwork.h"
#include "loader/control_titles.h"
#include "loader/nup_archive.h"
#include "loader/nro_loader.h"
#include "loader/pfs0_romfs.h"
#include <zstd.h>
#include <cstring>
#include <memory>
#include <filesystem>
#include <fstream>
#include <sys/resource.h>
#include <sys/stat.h>
#include <algorithm>
#include <png.h>
#include <cmath>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace mariachii;

void TestArtworkService();

namespace mariachii::ui {
// A retained menu can still own either mapped slot when a guest frame
// replaces it. Instrument the actual fence wait and inspect the old bytes.
struct StandaloneSlotTest {
    static bool Run(UiRenderer& r) {
        auto& vk = *r.ctx_;
        static PFN_vkWaitForFences original;
        static VkFence expected;
        static uint8_t* bytes;
        static uint32_t retired;
        original = vk.WaitForFences;
        vk.WaitForFences = [](VkDevice device, uint32_t count, const VkFence* list, VkBool32 all,
                              uint64_t timeout) -> VkResult {
            if (count == 1 && list[0] == expected && bytes[0] == 0xab) ++retired;
            return original(device, count, list, all, timeout);
        };
        bool ok = true;
        VkSubmitInfo empty{};
        empty.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        for (unsigned slot = 0; slot < UiRenderer::kFrameSlots; ++slot) {
            expected = r.fences_[slot];
            bytes = r.inst_buf_[slot].MappedBase();
            bytes[0] = 0xab;
            vk.ResetFence(expected);
            if (vk.QueueSubmit(vk.graphics_queue, 1, &empty, expected) != VK_SUCCESS) {
                ok = false;
                break;
            }
            r.fence_submitted_[slot] = true;
            r.BeginBuild();
            r.DrawRect(0, 0, 100, 100, 0, {1, 1, 1, 1});
            std::vector<std::pair<int32_t, std::pair<uint32_t, uint32_t>>> runs;
            retired = 0;
            r.FlushInstancesToSlot(slot ^ 1, runs);
            ok &= r.fence_submitted_[slot] && retired == 0;
            r.FlushInstancesToSlot(slot, runs);
            ok &= !runs.empty() && !r.fence_submitted_[slot] && retired == 1 && bytes[0] != 0xab;
            r.FlushInstancesToSlot(slot, runs);
            ok &= retired == 1;
            r.WaitIdle();
        }
        vk.WaitForFences = original;
        r.BeginBuild();
        return ok;
    }
    // Everything queued samples the font atlas alone: one instanced draw, and no artwork or mark.
    static bool FontOnly(const UiRenderer& r) {
        return std::all_of(r.queued_.begin(), r.queued_.end(),
                           [](const auto& quad) { return quad.tex_id == UiRenderer::kFontTexId; });
    }
};
} // namespace mariachii::ui

namespace {

using ui::test::Require;
using ui::test::Surface;

// Sample strokes and gaps inside the projected button caps, away from the
// socket rims. These points distinguish the four outlines from position dots.
void CheckFaceMarks(Surface& surface, ui::UiRenderer& ren) {
    const auto size = surface.vk.swapchain_extent;
    const float scale = size.width / 1920.f;
    const auto* pixels = surface.readback.MappedBase();
    for (int i = 0; i < 4; ++i) {
        auto& model = ren.Studio();
        Require(model.InputIndex(i) == i && std::string_view(model.ButtonName(i)) == ui::PadMap::physical[i],
                "face button matches the physical input");
        float x, y;
        model.Point(i, x, y);
        const auto red = [&](int dx, int dy) {
            const int cx = int((x + dx) * scale), cy = int((y + dy) * scale);
            Require(cx >= 1 && cy >= 1 && cx + 1 < int(size.width) && cy + 1 < int(size.height),
                    "button sample in bounds");
            unsigned value = 255;
            for (int j = cy - 1; j <= cy + 1; ++j)
                for (int k = cx - 1; k <= cx + 1; ++k)
                    value = std::min(value, unsigned(pixels[4 * (j * size.width + k) + 2]));
            return int(value);
        };
        const int gap = i == 0 ? red(0, 15) : red(0, 0);
        const auto ink = [&](int dx, int dy) { return red(dx, dy) + 22 < gap; };
        if (i == 0) Require(ink(0, 0) && ink(-12, 12) && ink(12, 12), "cross strokes");
        if (i == 1) Require(ink(19, 0) && ink(-18, 0) && ink(0, -19) && ink(0, 19), "circle rim");
        if (i == 2) Require(ink(-16, -16) && ink(16, 16) && ink(0, 16) && ink(16, 0), "square corners");
        if (i == 3) Require(ink(0, -19) && ink(0, 14) && ink(-10, -1) && ink(10, -1), "triangle outline");
    }
}

void TestStudio(Surface& surface, ui::UiRenderer& ren) {
    static constexpr uint32_t expected[]{19, 27, 22};
    for (uint32_t i = 0; i < 3; ++i) {
        ui::StudioView view{};
        view.model = i;
        ren.BeginBuild();
        Require(ren.DrawStudio(view), "load model");
        Require(ren.Studio().Buttons() == expected[i], "joint count");
        if (i == 0) {
            Require(ren.Studio().InputIndex(10) == 16 &&
                        std::string_view(ren.Studio().ButtonName(10)) == "Home button",
                    "gamepad home button and input");
            for (unsigned lang = 0; lang < ui::kInterfaceCount; ++lang)
                Require(std::string_view(ui::Translate(lang, ren.Studio().ButtonName(10))) ==
                            ui::Words(lang).home_button, "localized home button");
        }
        for (uint32_t j = 0; j < expected[i]; ++j) {
            float x = 0, y = 0;
            ren.Studio().Point(j, x, y);
            Require(ren.Studio().ButtonName(j)[0] && x > 0 && x < 1920 && y > 0 && y < 1080, "project button");
        }
        auto label = "model" + std::to_string(i);
        const auto front = surface.Draw(ren, label);
        if (i == 0) CheckFaceMarks(surface, ren);
        ren.BeginBuild();
        for (int key = 0; key < (i ? 1 : 4); ++key) view.pressure[key] = 1;
        view.sticks[0] = .85f;
        Require(ren.DrawStudio(view), "pose");
        Require(front != surface.Draw(ren, label + "-press"), "button press and stick motion");
        if (i == 0) {
            CheckFaceMarks(surface, ren);
            const auto size = surface.vk.swapchain_extent;
            for (int pose = 0; pose < 8; ++pose) {
                const float a = pose * .78539816f;
                view.sticks[0] = std::cos(a);
                view.sticks[1] = std::sin(a);
                view.sticks[2] = -view.sticks[0];
                view.sticks[3] = -view.sticks[1];
                view.pressure[10] = view.pressure[11] = float(pose % 2);
                ren.BeginBuild();
                Require(ren.DrawStudio(view), "full stick travel");
                surface.Draw(ren, label + "-tilt-" + std::to_string(pose));
                const auto* pixels = surface.readback.MappedBase();
                for (uint32_t joint = 0; joint < ren.Studio().Buttons(); ++joint) {
                    const int button = ren.Studio().InputIndex(joint);
                    if (button != 10 && button != 11) continue;
                    float cx = 0, cy = 0;
                    ren.Studio().Point(joint, cx, cy);
                    const float scale = size.width / 1920.f;
                    const int x = static_cast<int>(cx * scale), y = static_cast<int>(cy * scale);
                    const int radius = static_cast<int>(69.f * scale);
                    unsigned gaps = 0;
                    for (int dy = -radius; dy <= radius; ++dy) {
                        for (int dx = -radius; dx <= radius; ++dx) {
                            if (dx * dx + dy * dy > radius * radius) continue;
                            const auto* rgb = pixels + 4 * ((y + dy) * size.width + x + dx);
                            gaps += rgb[0] > 200 && rgb[1] > 200 && rgb[2] > 200;
                        }
                    }
                    Require(gaps <= 1, "stick sockets keep their backing while tilted");
                }
            }
        }
        ren.BeginBuild();
        view.yaw = .77f;
        view.pitch = -.22f;
        view.finish = 3;
        Require(ren.DrawStudio(view), "rotate");
        Require(front != surface.Draw(ren, label + "-turn"), "rotation");
    }
    ren.CloseStudio();
    Require(ren.Studio().Buttons() == 0, "unload model");
}

void TestConfiguration() {
    using namespace ui;
    MariachiiConfig cfg{};
    Require(!cfg.dark && cfg.music && cfg.volume == 45 && cfg.sounds,
            "light default, music and navigation sounds");
    Require(cfg.music_track == 0 && std::string(kMenuSongs[0].title) == "Window Seat" && cfg.sound_volume == 70,
            "default song and sound volume");
    const auto standard = cfg.buttons;
    std::array<uint32_t, 16> expect{1, 0, 3, 2, 6, 7, 8, 9, 11, 10, 4, 5, 13, 15, 12, 14};
    for (int i = 0; i < 16; ++i) {
        auto physical = PadMap::masks[i];
        Require(standard.GuestButtons(physical, 0, 0) == (1ull << expect[i]), "legacy input");
        for (int j = 0; j < 16; ++j) {
            auto m = standard;
            m.Assign(i, j);
            Require(m.Source(j) == static_cast<unsigned>(i) &&
                        m.GuestButtons(physical, 0, 0) == (1ull << expect[j]),
                    "mapping");
            Require(m.GuestButtons(0xffff, 0, 0) == 65535, "permutation");
        }
    }
    Require(standard.GuestButtons(0, 64, 65) == (1 << 9) &&
                standard.GuestButtons(PadMap::touch, 0, 0) == (1 << 11),
            "triggers and touchpad");
    char tmp[] = "/tmp/maria-menu-XXXXXX";
    Require(mkdtemp(tmp) != nullptr, "temporary folder");
    const std::string dir = tmp, path = dir + "/menu.ini";
    const auto write = [](const std::string& file, const char* words) {
        FILE* f = std::fopen(file.c_str(), "wb");
        Require(f != nullptr, "temporary file");
        std::fputs(words, f);
        std::fclose(f);
    };
    write(path, "nintendo_ab_layout=0\nbutton_map=0000000000000000\navatar=999\nmusic_volume=1000\n");
    Require(cfg.Load(path.c_str()) && cfg.buttons.target[0] == 1 && cfg.avatar == 0 && cfg.volume == 100 &&
                cfg.sounds && cfg.download_artwork,
            "legacy config");
    Require(cfg.music_track == 0 && cfg.sound_volume == 70, "legacy menu defaults");
    for (const auto& group : kAvatarGroups) {
        std::vector<uint8_t> bytes;
        png_image sheet{};
        sheet.version = PNG_IMAGE_VERSION;
        Require(ReadAsset(group.sheet, bytes) && png_image_begin_read_from_memory(&sheet, bytes.data(), bytes.size()) &&
                    sheet.width == 256 * kAvatarColumns && sheet.height == 256 * kAvatarRows,
                "each avatar collection has a complete sheet of square portraits");
        png_image_free(&sheet);
    }
    write(path, "music_track=missing.ogg\nsound_volume=110\nanimations=0\n");
    Require(cfg.Load(path.c_str()) && cfg.music_track == 0 && cfg.sound_volume == 100, "safe audio settings");
    cfg.music_track = 2;
    cfg.sound_volume = 35;
    cfg.buttons.Assign(6, 3);
    cfg.Remember("entry0");
    cfg.Remember("entry1");
    cfg.Remember("entry0");
    cfg.avatar = 17;
    cfg.finishes[1] = 3;
    cfg.ToggleFavorite("entry0");
    cfg.music = false;
    cfg.sounds = false;
    cfg.vsync_locked_60 = false;
    cfg.download_artwork = false;
    cfg.interface_language = InterfaceIndex("fr");
    cfg.anisotropy_mode = 2;
    cfg.dark = true;
#ifndef MARIACHII_PUBLIC_BUILD
    Require(!cfg.prepare_launch_shaders, "existing preferences keep launch compilation off");
    cfg.prepare_launch_shaders = true;
#endif
    Require(cfg.Save(path.c_str()), "save");
    FILE* saved = std::fopen(path.c_str(), "rb");
    Require(saved != nullptr, "read back preferences");
    char line[256]{};
    while (std::fgets(line, sizeof(line), saved))
        Require(std::strncmp(line, "animations=", 11) != 0, "retire the old motion switch");
    std::fclose(saved);
    MariachiiConfig restored;
    Require(restored.Load(path.c_str()) && restored.avatar == 17 &&
                restored.buttons.target == cfg.buttons.target && restored.recent == cfg.recent &&
                restored.Rank("entry1") == 1 && restored.finishes[1] == 3 && restored.IsFavorite("entry0") &&
                !restored.music && !restored.sounds && restored.dark && !restored.vsync_locked_60 &&
                restored.music_track == 2 && restored.sound_volume == 35 &&
                !restored.download_artwork && restored.interface_language == InterfaceIndex("fr") && restored.CatalogLanguage() == 3 &&
                restored.anisotropy_mode == 2,
            "restore");
#ifndef MARIACHII_PUBLIC_BUILD
    Require(restored.prepare_launch_shaders, "remember launch compilation");
    write(path, "prepare_launch_shaders=1broken\n");
    Require(restored.Load(path.c_str()) && !restored.prepare_launch_shaders, "reject invalid launch setting");
    cfg.prepare_launch_shaders = false;
#endif
    for (uint32_t id = 0; id < kAvatarCount; ++id) {
        cfg.avatar = id;
        Require(cfg.Save(path.c_str()) && restored.Load(path.c_str()) && restored.avatar == id,
                "every avatar survives a restart");
    }
    for (unsigned i = 0; i < kInterfaceCount; ++i) {
        cfg.interface_language = i;
        const auto tag = kInterfaceLanguages[i].tag;
        const auto catalog = loader::LanguageTag(tag);
        Require(cfg.Save(path.c_str()) && restored.Load(path.c_str()) && restored.interface_language == i &&
                    restored.CatalogLanguage() == (catalog == loader::kUnknownLanguage ? 0 : catalog),
                "all locales persist, with an English fallback for unsupported title catalogs");
    }
    cfg.interface_language = InterfaceIndex("fr");
    for (unsigned slot = 0; slot < loader::kControlSlots; ++slot) {
        cfg.game_language = slot;
        Require(cfg.Save(path.c_str()) && restored.Load(path.c_str()) &&
                    restored.game_language == slot && restored.CatalogLanguage() == 3,
                "separate game preference survives a restart");
    }
    write(path, "interface_language=ja\ngame_language=fr-CA\n");
    Require(restored.Load(path.c_str()) && restored.game_language == 9 && restored.CatalogLanguage() == 2,
            "stable regional code independent of interface");
    write(path, "interface_language=unknown\n");
    Require(restored.Load(path.c_str()) && restored.interface_language == 0 && !restored.CatalogLanguage(),
            "unknown language falls back to English");
    Require(!restored.game_language, "earlier profiles keep US English in games");
    write(path, "game_language=sv\n");
    Require(restored.Load(path.c_str()) && !restored.game_language, "interface-only game language rejected");
    TitleEntry demo;
    demo.id_key = "sample.nro";
    const auto logo = dir + "/wheel.png";
    const auto background = dir + "/backgrounds/sample.jpg";
    Require(::mkdir((dir + "/backgrounds").c_str(), 0700) == 0, "artwork folder");
    write(logo, "logo");
    write(background, "art");
    GameLibrary::ResolveArtwork(demo, dir, dir);
    Require(demo.logo_path == logo && demo.background_path == background, "artwork lookup");
    std::remove(logo.c_str());
    std::remove(background.c_str());
    std::remove((dir + "/backgrounds").c_str());
    std::remove(path.c_str());
    std::remove(dir.c_str());
}

void TestGameDB() {
    using namespace ui;
    auto pack = [](std::string_view rows) {
        const uint32_t n = static_cast<uint32_t>(rows.size());
        uLongf bytes = compressBound(n);
        std::vector<uint8_t> out(12 + bytes);
        std::memcpy(out.data(), "MGDBCC02", 8);
        std::memcpy(out.data() + 8, &n, 4);
        Require(compress2(out.data() + 12, &bytes, reinterpret_cast<const Bytef*>(rows.data()), n, 1) == Z_OK,
                "compress title fixture");
        out.resize(12 + bytes);
        return out;
    };
    GameDB db;
    Require(db.LoadSeed() && db.Size() > 100, "load bundled multilingual catalog");
    const std::string rows = "0000000012345000\ten\tCloud Ride\n0000000012345000\tfr\tBalade dans les nuages\n"
                             "0000000012345000\tja\t雲の旅\n";
    auto data = pack(rows);
    Require(db.ParseSeed(data) && db.Size() == 1, "read offline catalog");
    data.push_back(0);
    Require(!db.ParseSeed(data), "reject extended offline catalog");
    data.resize(data.size() - 3);
    Require(!db.ParseSeed(data) && !db.ParseSeed(pack(rows + rows)) &&
                !db.ParseSeed(pack("0000000012345000\tzz\tInvalid\n")) &&
                !db.ParseSeed(pack("0000000012345000\tfr\t\xff\n")) && db.Size() == 1,
            "reject invalid catalog and retain previous records");
    GameNames names;
    db.Resolve(0x12345800, names);
    Require(names.Display(0) == "Cloud Ride" && names.Display(9) == "Balade dans les nuages" &&
                names.Display(2) == "雲の旅" && names.Display(5) == "Cloud Ride", "offline update and dialect lookup");
    names.embedded = {{2, "雲"}, {9, "En plein ciel"}};
    Require(names.Display(2) == "雲" && names.Display(9) == "En plein ciel" &&
                names.CatalogName() == "Cloud Ride", "one-character embedded title and stable artwork identity");
    GameNames other;
    db.Resolve(0x12345001, other);
    Require(other.offline.empty() && other.Display(2).empty(), "never guess a neighboring application");
    const std::string works = "Q000000000000001\tmul\tCloud Ride\nQ000000000000001\tja\t雲の冒険\n";
    Require(db.ParseSeed(pack(rows + works)), "catalog covers works and application IDs");
    other.listed = "Cloud Ride™";
    db.MatchLabels(other);
    Require(other.Display(2) == "雲の冒険" && other.CatalogName() == other.listed,
            "single full-name match fills translation only");
    db.Resolve(0x12345000, other);
    Require(other.Display(2) == "雲の旅", "explicit application record above full-name match");
    other = {};
    other.original = "Cloud Ride Extended";
    db.MatchLabels(other);
    Require(!other.Translation(2), "no false match to another edition");
    Require(db.ParseSeed(pack(rows + works + "Q000000000000002\ten\tCloud Ride\n")), "ambiguous name fixture");
    other.listed = "Cloud Ride";
    db.MatchLabels(other);
    Require(!other.Translation(2), "ignore ambiguous work name");
    Require(names.Display(9999) == "Cloud Ride", "invalid language falls back to the catalog name");
}

void TestControlNames() {
    using namespace loader;
    std::vector<uint8_t> titles(18 * 0x300);
    std::memcpy(titles.data(), "Cloud Ride", 10);
    std::memcpy(titles.data() + 0x200, "Example Studio", 14);
    std::memcpy(titles.data() + 0x300, "Sky Route", 9);
    std::memcpy(titles.data() + 17 * 0x300, "Cloud Road", 10);
    ControlTitles plain;
    plain.Read(titles.data(), 0x3000);
    Require(plain.title == "Cloud Ride" && plain.publisher == "Example Studio" &&
                plain.aliases == std::vector<std::string>{"Sky Route"},
            "primary control title and localized alternatives");
    std::vector<uint8_t> control(0x4000);
    control[0x3215] = 1;
    std::memcpy(control.data() + 0x3060, "1.4.2", 5);
    z_stream stream{};
    Require(deflateInit2(&stream, 6, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) == Z_OK, "control zlib");
    stream.next_in = titles.data();
    stream.avail_in = static_cast<unsigned>(titles.size());
    stream.next_out = control.data() + 2;
    stream.avail_out = 0x2ffe;
    Require(deflate(&stream, Z_FINISH) == Z_STREAM_END, "make compressed control table");
    deflateEnd(&stream);
    const uint16_t length = static_cast<uint16_t>(stream.total_out);
    std::memcpy(control.data(), &length, sizeof(length));

    char path[] = "/tmp/maria-control-XXXXXX";
    const int fd = mkstemp(path);
    FILE* file = fd >= 0 ? fdopen(fd, "wb") : nullptr;
    Require(file, "control scratch file");
    std::vector<uint8_t> data(0x180);
    auto put = [&](size_t at, auto value) { std::memcpy(data.data() + at, &value, sizeof(value)); };
    put(0, 0x0150554eu);
    put(4, 0x80u);
    put(8, uint64_t{0x80});
    put(16, uint64_t{0xf0});
    put(72, 3u);
    put(0x80, 0x01434f54u);
    put(0x84, 3u);
    put(0xb0, uint64_t{0x12345000});
    put(0xd0, uint64_t{0x180});
    auto field = [&](unsigned type, const void* content, unsigned size) {
        const size_t at = data.size();
        data.resize(at + 8 + size);
        put(at, type);
        put(at + 4, size);
        std::memcpy(data.data() + at + 8, content, size);
    };
    field(5, "CR", 2);
    field(2, control.data(), static_cast<unsigned>(control.size()));
    const std::string lang = "AmericanEnglish";
    const std::string alias = "Clouds Above";
    std::string localized(1, static_cast<char>(lang.size()));
    localized += lang;
    const uint32_t size = static_cast<uint32_t>(alias.size());
    localized.append(reinterpret_cast<const char*>(&size), 4);
    localized += alias;
    field(9, localized.data(), static_cast<unsigned>(localized.size()));
    put(0xd8, static_cast<unsigned>(data.size() - 0x180));
    auto add_update = [&](size_t at, uint64_t id, unsigned slot) {
        const uint64_t start = data.size();
        put(at, id);
        put(at + 24, NupArchive::kPkgUpdate);
        put(at + 32, start);
        std::vector<uint8_t> update(16 * 0x300);
        std::memcpy(update.data(), "Changed", 7);
        std::memcpy(update.data() + slot * 0x300, "Skies", 5);
        field(2, update.data(), static_cast<unsigned>(update.size()));
        put(at + 40, static_cast<unsigned>(data.size() - start));
    };
    add_update(0xf0, 0x12345800, 3);
    add_update(0x130, 0x22222800, 4);
    Require(std::fwrite(data.data(), 1, data.size(), file) == data.size() && !std::fclose(file),
            "write synthetic package metadata");
    NupArchive::NupMetadata meta;
    const bool found = NupArchive::ProbeMetadata(path, meta);
    std::remove(path);
    auto has = [&](auto value) {
        const auto& names = meta.alternate_titles;
        return std::find(names.begin(), names.end(), value) != names.end();
    };
    Require(meta.display_version == "1.4.2" && meta.updates == 1, "version and matching updates only");
    Require(found && meta.program_id == 0x12345000 && meta.title == "Cloud Ride" &&
                meta.publisher == "Example Studio" && has("Cloud Road") && has("Clouds Above"),
            "internal localized records supersede a short title even when they follow it");
    const auto& slots = meta.localized_titles;
    Require(NameIn(slots, 0) && *NameIn(slots, 0) == "Cloud Ride" && NameIn(slots, 17) &&
                *NameIn(slots, 17) == "Cloud Road" && NameIn(slots, 3) && *NameIn(slots, 3) == "Skies" &&
                !NameIn(slots, 4), "retain control slots and fill only from the matching update");
    ControlTitles truncated;
    control[0] = control[1] = 0xff;
    truncated.Read(control.data(), control.size());
    Require(truncated.title.empty(), "invalid compressed table never becomes a title");
}

void TestPackageImages(ui::UiRenderer& renderer) {
    using ui::GameLibrary;
    char temp[] = "/tmp/maria-art-XXXXXX";
    Require(mkdtemp(temp) != nullptr, "package folder");
    const auto file = std::string(temp) + "/test.nro";
    std::vector<uint8_t> logo, banner;
    Require(ui::ReadAsset("glyphs.png", logo) && ui::ReadAsset("flags.png", banner), "test images");
    auto romfs =
        loader::RomFsView::BuildFlat({{"unrelated.png", {2}}, {"Wheel.PNG", logo}, {"hero.jpg", banner}});
    loader::NroHeader header{};
    std::memcpy(header.magic, "NRO0", 4);
    header.file_size = sizeof(header);
    const uint64_t base = 0x38;
    std::vector<uint8_t> control(0x4000);
    constexpr uint32_t languages = (1u << 2) | (1u << 16);
    std::memcpy(control.data() + 0x302c, &languages, sizeof(languages));
    uint64_t aset[7]{0x54455341u, base, logo.size(), base + logo.size(), control.size(),
                     base + logo.size() + control.size(), romfs.size()};
    auto save = [&]() {
        FILE* f = std::fopen(file.c_str(), "wb");
        Require(f && std::fwrite(&header, sizeof(header), 1, f) && std::fwrite(aset, sizeof(aset), 1, f) &&
                    std::fwrite(logo.data(), logo.size(), 1, f) &&
                    std::fwrite(control.data(), control.size(), 1, f) &&
                    std::fwrite(romfs.data(), romfs.size(), 1, f) && !std::fclose(f),
                "test package");
    };
    save();
    loader::DisplayImages images;
    loader::NroMetadata meta;
    Require(loader::NroLoader::ProbeMetadata(file.c_str(), &meta, &images) && images.Complete() &&
                meta.icon_bytes == logo,
            "probe image locations and icon");
    Require(meta.supported_languages == languages, "NRO carries its supported game languages");
    const auto exefs = std::string(temp) + "/exefs";
    const auto folder = std::string(temp) + "/control";
    Require(!loader::ControlTitles::ExefsLanguages(exefs), "absent control data keeps the preference");
    std::filesystem::create_directory(folder);
    std::ofstream(folder + "/control.nacp", std::ios::binary)
        .write(reinterpret_cast<const char*>(control.data()), control.size());
    Require(loader::ControlTitles::ExefsLanguages(exefs) == languages, "extracted game language mask");
    std::filesystem::remove(folder + "/control.nacp");
    std::filesystem::remove(folder);
    const auto decoded = GameLibrary::ReadArtwork(file, images.background, {});
    Require(GameLibrary::ReadArtwork(file, images.logo, {}) == logo && decoded == banner &&
                renderer.SetArtwork(ui::UiRenderer::kHero, decoded),
            "load direct from package");
    Require(!renderer.SetArtwork(ui::UiRenderer::kHero, {1, 2, 3}) && !renderer.Aspect(ui::UiRenderer::kHero),
            "invalid image cannot leave previous artwork visible");
    std::string old = "stale";
    std::vector<uint8_t> icon;
    GameLibrary::ResolveCoverForSelection(file, "test", 0, old, icon);
    Require(icon == logo && old.empty(), "in-memory icon");
    aset[5] = UINT64_MAX - 15;
    save();
    Require(loader::NroLoader::ProbeMetadata(file.c_str(), &meta, &images) && !images.logo &&
                !images.background && meta.icon_bytes == logo,
            "invalid RomFS leaves icon available");
    std::vector<uint8_t> compressed(ZSTD_compressBound(logo.size()));
    size_t n = ZSTD_compress(compressed.data(), compressed.size(), logo.data(), logo.size(), 1);
    FILE* f = std::fopen(file.c_str(), "wb");
    Require(!ZSTD_isError(n) && f && std::fwrite(compressed.data(), 1, n, f) == n && !std::fclose(f),
            "compressed image fixture");
    loader::DisplayImage range{0, static_cast<uint32_t>(n), static_cast<uint32_t>(logo.size()), true};
    Require(GameLibrary::ReadArtwork(file, range, {}) == logo, "compressed member");
    --range.size;
    Require(GameLibrary::ReadArtwork(file, range, {}).empty(), "decompressed length mismatch");
    range.offset = UINT64_MAX - 1;
    Require(GameLibrary::ReadArtwork(file, range, {}).empty(), "out of bounds image range");
    range = {0, static_cast<uint32_t>(n), (16u << 20) + 1u, true};
    Require(GameLibrary::ReadArtwork(file, range, {}).empty(), "oversized member");
    Require(!std::remove(file.c_str()) && !std::remove(temp), "no additional files");
}

std::time_t LocalTime(int year, int month, int day, int hour, int minute) {
    std::tm local{};
    local.tm_year = year - 1900;
    local.tm_mon = month - 1;
    local.tm_mday = day;
    local.tm_hour = hour;
    local.tm_min = minute;
    local.tm_isdst = -1;
    return std::mktime(&local);
}

void TestDiaryStorage() {
    using namespace ui;
    const DiaryDate leap{2024, 2, 29}, march{2024, 3, 1};
    Require(DiaryDate::From(20240131).Move(0, 1) == leap && leap.Move(1) == march &&
            march.Move(-1) == leap && leap.Move(0, 12).day == 28, "leap day calendar");
    Require(!DiaryDate::From(21000229).Valid() && !DiaryDate::From(20241301).Valid() &&
            DiaryDate::From(20240101).FirstColumn() == 0, "civil calendar");
    Require(DiaryDate::From(19700101).Move(-1).Number() == 19700101 &&
            DiaryDate::From(99991231).Move(1).Number() == 99991231, "calendar boundaries");
    const auto entry = PlayDiary::Key(43, "first");
    Require(entry == PlayDiary::Key(43, "second") && PlayDiary::Key(0, "one") != PlayDiary::Key(0, "two"),
            "stable diary identity");
    char temp[] = "/tmp/maria-diary-XXXXXX";
    Require(mkdtemp(temp) != nullptr, "private diary folder");
    const auto path = std::string(temp) + "/diary.txt";
    PlayDiary log;
    Require(log.Load(path.c_str()) && !log.Changed(), "empty first diary");
    log.Favorite(entry, leap);
    log.Favorite(entry, leap);
    log.Session(entry, LocalTime(2024, 3, 1, 0, 10), 900);
    log.Session(entry, LocalTime(2024, 3, 1, 1, 0), 60);
    log.Session(entry, LocalTime(2024, 3, 1, 1, 1), 0);
    Require(log.On(leap).size() == 1 && log.On(leap).front().discovered &&
            PlayDiary::Total(log.On(leap)) == 300 && PlayDiary::Total(log.On(march)) == 660,
            "midnight split, favorites and multiple sessions");
    Require(log.Save(path.c_str()) && !log.Changed(), "write diary");
    PlayDiary loaded;
    Require(loaded.Load(path.c_str()) && loaded.On(march).size() == 1 &&
            loaded.On(march).front().key == entry && !loaded.On(march).front().discovered &&
            loaded.On(leap).front().seconds == 300, "restore diary");
    const auto feb = loaded.Recap(2024, 2), mar = loaded.Recap(2024, 3);
    Require(feb.seconds == 300 && mar.seconds == 660 && feb.longest == 900 && mar.longest == 60 &&
            feb.discoveries == 1 && !mar.discoveries && loaded.Recap(2024).seconds == 960,
            "charge a session record once and split playtime across month boundaries");
    const auto legacy = std::string(temp) + "/first.txt";
    std::ofstream(legacy) << "Mariachii Diary 1\n20240229 0000000000000001 900 0\n";
    PlayDiary migrated;
    Require(migrated.Load(legacy.c_str()) && migrated.Playtime() == 900 && !migrated.Recap(2024).longest,
            "legacy day totals are not individual sessions");
    migrated.Session(1, LocalTime(2024, 3, 1, 11, 0), 120);
    Require(migrated.Save(legacy.c_str()) && migrated.Load(legacy.c_str()) && migrated.Playtime() == 1020 &&
            migrated.Recap(2024).longest == 120 && !std::remove(legacy.c_str()), "preserve history on upgrade");
    loaded.Favorite(entry, leap);
    Require(!loaded.Changed(), "favorite is unique per day");
    auto* f = std::fopen(path.c_str(), "ab");
    Require(f != nullptr && std::fputs("20240231 0000000000000001 20 0\n", f) > 0 && !std::fclose(f),
            "malformed diary fixture");
    Require(!loaded.Load(path.c_str()), "reject impossible date");
    loaded.Favorite(entry, march);
    Require(!loaded.Save(path.c_str()) && !std::remove(path.c_str()) && !std::remove(temp),
            "never replace unreadable history");

    Glide glide;
    const TileRect left{0, 0, 200, 200}, right{500, 50, 220, 220};
    Require(glide.Move(left, 0, .2f) == left && glide.Move(right, .15f, .2f) == left, "initial tile pose");
    const auto intermediate = glide.At(.20f, true);
    Require(intermediate.x > 0 && intermediate.x < right.x &&
            glide.Move(left, .20f, .2f, true) == intermediate && glide.At(.50f, true) == left,
            "retarget selection from its visible position");
    MenuMotion motion;
    // Sample both directions at every 60 Hz tick. Cards entering on the second
    // row must stay out of the moving row and its labels.
    auto layout = [&](bool grid, float t) {
        ++motion.frame;
        std::array<MenuMotion::Pose, 10> poses{};
        for (int i = 0; i < (grid ? 10 : 7); ++i) {
            const TileRect dest = grid ? TileRect{104.f + i % 5 * 348, 265.f + i / 5 * 352, 302, 302}
                                       : TileRect{104.f + i * 248, 713, 224, 224};
            poses[i] = motion.Position(std::to_string(i), dest, t, i == 0, grid);
            const auto& a = poses[i].box;
            for (int j = 0; j < i; ++j) {
                if (poses[i].opacity < .2f || poses[j].opacity < .2f) continue;
                const auto& b = poses[j].box;
                Require(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y,
                        "tiles clear one another on layout change");
            }
        }
    };
    layout(false, 0);
    for (unsigned pass = 1; pass <= 2; ++pass) {
        motion.tab = float(pass);
        for (int i = 0; i <= 24; ++i) layout(pass == 1, pass + i / 60.f);
    }
    for (unsigned i = 0; i < 4; ++i) {
        const auto night = Atmosphere::For(1 + 3 * i, 2, {}, false);
        const auto noon = Atmosphere::For(1 + 3 * i, 12, {}, false);
        Require(noon.season == i && night.light.g < noon.light.g, "time and season palette");
    }
}

void TestMusic() {
    using namespace ui;
    MariachiiConfig cfg;
    auto audio = std::make_unique<MenuAudio>();
    constexpr int frames = 48'000;
    std::vector<int16_t> first(frames * 2), next(first.size()), previous;
    auto peak = [&] { return *std::max_element(next.begin(), next.end()); };
    auto silent = [&](int skip = 0) {
        return std::all_of(next.begin() + skip, next.end(), [](int16_t sample) { return sample == 0; });
    };
    for (unsigned track = 0; track < kMenuSongs.size(); ++track) {
        for (unsigned step = 1; step < 5; ++step)
            Require(NavigationPitch(track, step - 1) < NavigationPitch(track, step), "ascending notes");
        Require(NavigationPitch(track, 0) == NavigationPitch(track, 5), "five-note cycle");
    }
    for (unsigned track = 0; track < kMenuSongs.size(); ++track) {
        audio->Update(cfg, MenuSound::TileRight, track);
        audio->Mix(first.data(), frames);
        audio->Update(cfg, MenuSound::TileRight, track);
        audio->Mix(next.data(), frames);
        Require(next != first, "successive tiles sound different");
        previous = next;
        audio->Update(cfg, MenuSound::TileLeft, track);
        audio->Mix(next.data(), frames);
        audio->Update(cfg, MenuSound::TileRight, track);
        audio->Mix(next.data(), frames);
        Require(next == previous, "opposite directions retrace the melody");
    }
    // Sound effects are independent of the packaged music files.
    for (int i = 1; i < static_cast<int>(MenuSound::Count); ++i) {
        audio->Update(cfg, static_cast<MenuSound>(i));
        audio->Mix(next.data(), frames);
        Require(peak() > 1000 && silent(frames) && next != previous, "short distinct sound");
        previous = next;
    }
    audio->Update(cfg, MenuSound::Favorite);
    audio->Mix(next.data(), 1300);
    cfg.sounds = false;
    audio->Update(cfg, MenuSound::Move);
    audio->Mix(next.data(), frames);
    Require(silent(512), "mute stops pending sound and live tails");
    cfg.sounds = true;
    cfg.sound_volume = 0;
    audio->Update(cfg, MenuSound::Confirm);
    audio->Mix(next.data(), frames);
    Require(silent(), "zero sound volume");
    cfg.sound_volume = 70;
    Require(audio->Load(), "Opus tracks");
    // Full loop lengths in stereo frames, excluding encoder pre-roll.
    constexpr std::array lengths{4'608'000, 4'937'143, 4'608'000, 4'430'769};
    static_assert(lengths.size() == kMenuSongs.size());
    for (uint32_t i = 0; i < lengths.size(); ++i) {
        Require(audio->Available(i), "packaged song");
        audio->Update(cfg, MenuSound::None, i);
        audio->Mix(first.data(), frames);
        Require(audio->WasMixed(i) && first != previous, "song selection changes the mix");
        previous = first;
        for (int left = lengths[i] - frames; left > 0; left -= frames)
            audio->Mix(next.data(), std::min(frames, left));
        audio->Mix(next.data(), frames);
        Require(peak() > 250, "song is audible");
        Require(std::equal(first.begin() + 16000, first.end(), next.begin() + 16000),
                "sample aligned loop after crossfade");
    }
    for (unsigned i = 0; i < 160; ++i) {
        audio->Update(cfg, MenuSound::TileRight, i % kMenuSongs.size());
        audio->Mix(next.data(), 800);
        Require(std::none_of(next.begin(), next.begin() + 1600,
                             [](int16_t v) { return v == -32768 || v == 32767; }), "rapid input headroom");
    }
    cfg.music = false;
    audio->Update(cfg);
    audio->Mix(next.data(), frames);
    Require(silent(frames), "mute music and let effects finish");
    audio->Update(cfg, MenuSound::Open);
    audio->Mix(next.data(), frames);
    Require(peak() > 500, "menu sound with music disabled");
}

void TestBackdrop(Surface& surface, ui::UiRenderer& renderer) {
    // A diagonal step would hide phase errors in one direction. Test both axes,
    // with alternating high-frequency stripes to expose undersampling.
    const auto size = surface.vk.swapchain_extent;
    for (int axis = 0; axis < 2; ++axis) {
        renderer.BeginBuild();
        const ui::Color white{1, 1, 1, 1}, black{0, 0, 0, 1};
        renderer.DrawRect(-1, -1, 1922, 1082, 0, black);
        renderer.DrawRect(axis ? -1 : 960, axis ? 540 : -1, 1922, 1082, 0, white);
        for (int x = 96; x < 576; x += 4) renderer.DrawRect(x, 88, 2, 260, 0, white);
        renderer.BlurBackdrop();
        renderer.DrawRect(1440, 812, 280, 144, 0, black);
        surface.Draw(renderer, axis ? "blur-y" : "blur-x");
        const auto* pixels = surface.readback.MappedBase();
        auto value = [&](int x, int y) { return int(pixels[4 * (y * size.width + x)]); };
        auto line = [&](int i) { return axis ? value(size.width / 2, i) : value(i, size.height / 2); };
        int middle = static_cast<int>(axis ? size.height : size.width) / 2;
        float scale = size.width / 1920.f;
        for (int i = -40 * scale; i < 40 * scale; ++i) {
            int current = line(middle + i);
            float ref = 127.5f * (1 + std::erf((i + .5f) / (16 * scale * std::sqrt(2.f))));
            Require(std::abs(current - ref) < 4 && current >= line(middle + i - 1), "smooth Gaussian step");
        }
        for (int x = 152 * scale; x < 520 * scale; ++x)
            Require(std::abs(value(x, 208 * scale) - 128) <= 2, "no aliasing in the underlying menu");
        Require(value(1435 * scale, 850 * scale) == 255 && value(1445 * scale, 850 * scale) == 0,
                "foreground edge remains sharp");
    }
}

void TestImageSelection(ui::UiRenderer& renderer) {
    using namespace ui;
    MariachiiConfig cfg;
    HomeImages decoder;
    TitleEntry a, b, empty;
    a.id_key = "A";
    b.id_key = "B";
    empty.id_key = "blank";
    a.logo_path = b.background_path = "ui/assets/glyphs.png";
    b.logo_path = a.background_path = "ui/assets/flags.png";
    int logo = -1, bg = -1;
    auto finish = [&] {
        for (int i = 0; i < 5000 && decoder.Pending(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            decoder.Pump(renderer, logo, bg);
        }
        Require(!decoder.Pending(), "latest image selection completed");
    };
    for (unsigned i = 0; i < 100; ++i) decoder.Select(i % 2 ? b : a, cfg, logo, bg);
    finish();
    const auto flags = [&](int image) { return std::abs(renderer.Aspect(image) - 1536.f / 576.f) < .01f; };
    const auto glyphs = [&](int image) { return std::abs(renderer.Aspect(image) - 1024.f / 512.f) < .01f; };
    Require(flags(logo) && glyphs(bg), "stale selection discarded");
    const int saved = logo;
    decoder.Select(a, cfg, logo, bg);
    finish();
    Require(glyphs(logo) && flags(bg), "distinct artwork pair");
    decoder.Select(b, cfg, logo, bg);
    Require(!decoder.Pending() && logo == saved, "immediate GPU cache hit");
    cfg.show_logos = false;
    decoder.Select(b, cfg, logo, bg);
    finish();
    Require(logo < 0 && bg >= 0, "hidden slot stays hidden");
    decoder.Select(empty, cfg, logo, bg);
    Require(!decoder.Pending() && logo == -1 && bg == -1, "no previous imagery on an unmatched title");
    decoder.Stop();
    renderer.ClearDynamicTextures();
}

void TestCarousel(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    char temp[] = "/tmp/maria-row-XXXXXX";
    Require(mkdtemp(temp) != nullptr, "artwork fixture directory");
    MariachiiConfig cfg;
    GameLibrary lib;
    auto swatch = [&](int number, const char* suffix, unsigned red) {
        std::string path = std::string(temp) + "/" + std::to_string(number) + suffix + ".png";
        png_image png{};
        png.version = PNG_IMAGE_VERSION;
        png.width = 96;
        png.height = 48;
        png.format = PNG_FORMAT_RGBA;
        std::vector<uint8_t> pixels(4 * png.width * png.height, 255);
        for (size_t j = 0; j < pixels.size(); j += 4) {
            pixels[j] = static_cast<uint8_t>(red);
            pixels[j + 1] = 55;
            pixels[j + 2] = static_cast<uint8_t>(246 - red);
        }
        Require(png_image_write_to_file(&png, path.c_str(), 0, pixels.data(), 0, nullptr), "write test swatch");
        return path;
    };
    constexpr int count = UiRenderer::kArtPairs;
    auto wheel = [](int i) { return 32 + i * 188 / (count - 1); };
    auto view = [](int i) { return 220 - i * 188 / (count - 1); };
    for (int i = 0; i < count; ++i) {
        auto& entry = lib.Entries().emplace_back();
        entry.id_key = std::to_string(i);
        entry.title = "Gallery " + entry.id_key;
        entry.ready_to_launch = true;
        entry.logo_path = swatch(i, "-logo", wheel(i));
        entry.background_path = swatch(i, "-art", view(i));
    }
    cfg.downloads_explained = true;
    Menu menu(lib, cfg);
    menu.SetClock(LocalTime(2024, 1, 8, 12, 0));
    menu.LoadImages(renderer);
    float time = 0;
    auto step = [&](int direction) {
        MenuInput in;
        if (direction) in.held = in.pressed = in.directions = PadMap::masks[direction > 0 ? 15 : 14];
        time += 1.f / 60.f;
        menu.Step(in, time);
        menu.Draw(renderer, time);
    };
    auto warm = [&] {
        for (int i = 0; i < 4000 && menu.PreparingArtwork(); ++i) {
            step(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Require(!menu.PreparingArtwork() && menu.ArtworkReady(), "bounded prefetch completes");
    };
    warm();
    // Remove the fixtures. Every first frame below must now come from GPU residency.
    for (const auto& item : lib.Entries()) {
        std::remove(item.logo_path.c_str());
        std::remove(item.background_path.c_str());
    }
    const auto extent = surface.vk.swapchain_extent;
    const auto red = [&](int x, int y) {
        // A passing snowflake must not change the sampled solid-color swatch.
        std::array<int, 9> samples{};
        size_t at = 0;
        for (int dy : {-14, 0, 14}) for (int dx : {-14, 0, 14}) {
            const auto pos = size_t((y + dy) * extent.height / 1080) * extent.width + (x + dx) * extent.width / 1920;
            samples[at++] = int(surface.readback.MappedBase()[4 * pos + 2]);
        }
        std::sort(samples.begin(), samples.end());
        return samples[4];
    };
    int current = 0;
    for (int direction : {1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1}) {
        const int previous = current;
        current = (current + direction + count) % count;
        step(direction);
        Require(menu.Selected() == &lib.Entries()[current] && menu.ArtworkReady() && !menu.PreparingArtwork(),
                "first frame of navigation uses the selected resident pair");
        // The first frame retains the outgoing scene. The selected GPU pair must
        // already be correct, even though the display intentionally dissolves.
        surface.Draw(renderer, "outgoing" + std::to_string(current));
        Require(std::abs(red(265, 284) - (wheel(previous))) <= 3 &&
                    std::abs(red(1420, 308) - (view(previous))) <= 3,
                "navigation starts on the intact previous scene");
        const auto selected = menu.LaunchImages();
        renderer.BeginBuild();
        renderer.DrawGradientRect(0, 0, 1920, 1080, 0, Color::Hex(0x07142a), Color::Hex(0xf2f7fc));
        renderer.DrawImage(selected.logo, 105, 180, 440, 220, 0);
        renderer.DrawImage(selected.background, 1024, 170, 640, 320, 0);
        surface.Draw(renderer, "pair" + std::to_string(current));
        Require(std::abs(red(265, 284) - (wheel(current))) <= 3 &&
                    std::abs(red(1420, 308) - (view(current))) <= 3,
                "first frame has the correct logo and fanart pixels");
        time += .24f;
        step(0);
        surface.Draw(renderer, "row" + std::to_string(current));
        Require(std::abs(red(265, 284) - (wheel(current))) <= 3 &&
                    std::abs(red(1420, 308) - (view(current))) <= 3,
                "dissolve ends on the exact resident artwork pair");
    }
    for (int i = 0; i < count * 2; ++i) {
        const int direction = i < count + 3 ? 1 : -1;
        current = (current + direction + count) % count;
        step(direction);
        Require(menu.Selected() == &lib.Entries()[current] && menu.ArtworkReady(), "fast input always advances");
        surface.Draw(renderer, "burst" + std::to_string(i));
        Require(red(1420, 308) < 234 && red(1420, 308) > 23, "no neutral flash during a burst");
    }
    for (int i = 0; i < 28; ++i) step(0);
    Require(menu.SceneKey() == menu.Selected()->id_key && menu.Dissolve() == 1, "burst settles on final title");
    menu.ReleaseImages(renderer);

    // Exceed both artwork and icon capacity. Two changing scenes have to
    // survive uploads for unrelated selections, even on wraparound.
    constexpr int large = 83;
    lib.Entries().clear();
    auto shade = [](int i) { return 36 + (i * 43) % 178; };
    for (int i = 0; i < large; ++i) {
        auto& entry = lib.Entries().emplace_back();
        entry.id_key = "tile" + std::to_string(i);
        entry.title = "Harbor " + std::to_string(i);
        entry.ready_to_launch = true;
        entry.logo_path = swatch(i, "-stamp", 248 - shade(i));
        entry.background_path = swatch(i, "-view", shade(i));
        entry.cover_path = entry.background_path;
    }
    menu.Reload();
    menu.LoadImages(renderer);
    warm();
    time += 3;
    step(0);
    for (int turn = 0; turn < 5; ++turn) {
        const int sign = turn % 2 ? -1 : 1;
        for (int i = 0; i < 37; ++i) {
            step(sign);
            Require(menu.Selected()->cover_tex_id >= 0 && !menu.SceneKey().empty(),
                    "visible icon and artwork retained through eviction");
            if (i % 13 == 0) {
                surface.Draw(renderer, "eviction-" + std::to_string(turn) + "-" + std::to_string(i));
                Require(red(1420, 308) >= 30 && red(1420, 308) < 222, "no backdrop flash during eviction");
            }
        }
        warm();
        time += .33f;
        step(0);
        time += .28f;
        step(0);
        const int slot = static_cast<int>(menu.Selected() - lib.Entries().data());
        Require(menu.SceneKey() == menu.Selected()->id_key && menu.Dissolve() == 1, "post-eviction selection");
        surface.Draw(renderer, "residency-" + std::to_string(turn));
        Require(std::abs(red(1420, 308) - shade(slot)) <= 3 &&
                    std::abs(red(265, 284) - (248 - shade(slot))) <= 3,
                "both textures match the final selection after recycling");
        // Advance through fresh icon pages rather than retracing only hot entries.
        if (turn % 2 == 0)
            for (int i = 0; i < 23; ++i) step(sign);
    }
    menu.ReleaseImages(renderer);
    for (const auto& item : lib.Entries()) {
        std::remove(item.logo_path.c_str());
        std::remove(item.background_path.c_str());
    }
    Require(!std::remove(temp), "artwork stress files cleaned up");
}

void TestLocalizedTitles(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    GameLibrary library;
    MariachiiConfig cfg;
    cfg.start_page = 1;
    cfg.interface_language = InterfaceIndex("ja");
    for (auto* name : {"雲の上の旅", "별빛 열차", "繁星之旅", "云端旅行", "Тихое утро",
                       "Podróż wśród chmur", "ท้องฟ้าสีคราม", "Un été au calme", "Nuvens de verão",
                       "رحلة فوق السحاب 12"}) {
        TitleEntry t;
        t.id_key = std::to_string(library.Entries().size());
        t.names.original = "Sky route " + t.id_key;
        t.names.embedded.push_back({2, name});
        t.cover_path = "ui/assets/flags.png";
        Require(t.SelectLanguage(cfg.CatalogLanguage()), "localized library selection");
        library.Entries().push_back(std::move(t));
    }
    cfg.downloads_explained = true;
    Menu menu(library, cfg);
    menu.LoadImages(renderer);
    menu.Draw(renderer, 1.f);
    for (auto code : U"雲旅별繁云Тżท") {
        if (!code) break;
        Require(renderer.HasTitleGlyph(code), "supplemental title glyph");
    }
    for (unsigned n = 0; n < 800 && menu.LoadingArtwork(); ++n) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        menu.Draw(renderer, 1.5f);
    }
    surface.Draw(renderer, "localized_titles");
    Require(renderer.HasGlyphs("رحلة فوق السحاب 12"), "Arabic titles shape even in a Japanese library");
    Require(renderer.HasGlyphs("رحل..."), "shortening an Arabic title preserves the new final letter form");
    cfg.interface_language = InterfaceIndex("ar");
    menu.Reload();
    menu.Draw(renderer, 5.f);
    Require(renderer.RightToLeft() && menu.Selected() == &library.Entries()[0], "Arabic library starts at right");
    auto move = [&](int physical, float now) {
        MenuInput input;
        input.pressed = input.held = input.directions = PadMap::masks[physical];
        menu.Step(input, now);
        menu.Draw(renderer, now + .4f);
    };
    move(14, 5.2f);
    Require(menu.Selected() == &library.Entries()[1], "physical left highlights the next tile in Arabic");
    surface.Draw(renderer, "library_ar");
    move(15, 5.8f);
    Require(menu.Selected() == &library.Entries()[0], "physical right returns to the first tile");
    menu.ReleaseImages(renderer);
}

void TestGameLanguagePicker(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    char temp[] = "/tmp/maria-languages-XXXXXX";
    Require(mkdtemp(temp), "language profiles");
    MariachiiConfig cfg;
    cfg.data_root = temp;
    cfg.downloads_explained = true;
    GameLibrary empty;
    Menu menu(empty, cfg);
    menu.LoadImages(renderer);
    float now = 0;
    auto key = [&](int index) {
        MenuInput input;
        input.pressed = input.held = PadMap::masks[index];
        input.directions = input.pressed & 0xf0u;
        menu.Step(input, now += .1f);
    };
    auto shot = [&](Page expected, const char* name) {
        Require(menu.Current() == expected, name);
        menu.Draw(renderer, now += .45f);
        surface.Draw(renderer, name);
    };
    key(9);
    for (int i = 0; i < 7; ++i) key(13);
    menu.Saved();
    key(0);
    key(14);
    shot(Page::GameLanguage, "game-languages-last");
    for (unsigned i = 0; i < loader::kControlSlots; ++i) {
        Require(kGameGrid[GameLanguageCell(i)] == i, "each game language has a unique cell");
        const auto choice = GameChoice(i);
        Require(renderer.HasGlyphs(choice.native) && renderer.HasGlyphs(choice.english) &&
                    choice.flag < kInterfaceCount &&
                    loader::kTitleLanguages[i].tag == std::string_view(kInterfaceLanguages[choice.flag].tag),
                "game and interface language flags agree");
    }
    key(1);
    Require(!menu.Changed() && !cfg.game_language && !cfg.interface_language, "cancel restores both languages");
    key(0);
    for (unsigned cell = 1; cell < std::size(kGameGrid); ++cell) {
        key(15);
        Require(cfg.game_language == kGameGrid[cell - 1], "moving the cursor never applies a language");
        key(0);
        Require(menu.Changed() && cfg.game_language == kGameGrid[cell] && menu.Current() == Page::Settings,
                "confirm and reopen at the selected game language");
        menu.Saved();
        key(0);
    }
    key(15);
    key(15);
    key(15);
    key(0);
    shot(Page::Settings, "language-settings");
    Require(cfg.game_language == 2 && !cfg.interface_language, "Japanese games with an English interface");
    key(0);
    shot(Page::GameLanguage, "game-languages");
    key(1);
    key(12);
    key(0);
    for (unsigned i = 0; i < InterfaceIndex("fr"); ++i) key(15);
    key(0);
    Require(cfg.CatalogLanguage() == 3 && cfg.game_language == 2, "menu language preserves game choice");
    cfg.dark = true;
    key(13);
    shot(Page::Settings, "language-settings-fr");
    Require(renderer.HasGlyphs(GameChoice(cfg.game_language).native), "selected language after font rebuild");
    key(0);
    key(13);
    shot(Page::GameLanguage, "game-languages-fr");
    key(1);
    key(13);
    key(15);
    Require(cfg.start_page == 1 && cfg.game_language == 2, "startup page stays independent");
    key(12);
    key(12);
    key(0);
    for (unsigned i = InterfaceIndex("fr"); i < InterfaceIndex("ar"); ++i) key(15);
    key(0);
    Require(IsRtl(cfg.interface_language) && cfg.game_language == 2, "Arabic leaves the game choice intact");
    key(13);
    key(0);
    shot(Page::GameLanguage, "game-languages-ar");
    key(15);
    key(0);
    Require(cfg.game_language == kGameGrid[1], "right moves to the previous game language in Arabic");
    key(0);
    key(14);
    key(0);
    Require(cfg.game_language == 2 && IsRtl(cfg.interface_language), "left restores the adjacent game language");
    key(12);
    key(0);
    key(13);
    key(0);
    Require(cfg.interface_language == InterfaceIndex("el") && cfg.game_language == 2,
            "down advances one full four-column row even in a mirrored picker");
    menu.ReleaseImages(renderer);

    Require(Players::Switch(cfg, 1, "Second") && cfg.game_language == 2, "new profile inherits language");
    cfg.game_language = 9;
    Require(Players::Switch(cfg, 0) && cfg.game_language == 2, "first profile keeps Japanese");
    Require(Players::Switch(cfg, 1) && cfg.game_language == 9, "second profile keeps Canadian French");
    std::filesystem::remove_all(temp);
}

void TestPerfOverlay(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    renderer.ClearDynamicTextures();
    Require(std::abs(renderer.Aspect(UiRenderer::kOverlayTexId) - 640.f / 384) < .001f,
            "overlay artwork survives releasing Home images");
    MariachiiConfig cfg;
    Require(cfg.overlay_size_pct == 80 && cfg.overlay_theme == OverlayTheme::Jardin &&
            cfg.overlay_mode == OverlayMode::Full, "default size is independent of detail");
    PerfOverlay overlay;
    overlay.Configure(&renderer, cfg, "");
    overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
    const auto empty = renderer.Mark();
    for (unsigned i = 0; i < PerfOverlay::kHistoryLen + 1; ++i) overlay.PushFrameSample({});
    overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
    Require(renderer.Mark() == empty + 120, "history wraps at 120 individual bars");
    auto prime = [&] {
        overlay.Configure(&renderer, cfg, "");
        PerfFrameSample sample{16.67f, 8.4f, 3.5f, .8f, 1.3f, 2.8f, 5.8f, 2841, 132, 1476, 2908, 416, 0, 0, 1284, 0.f, 1920, 1080};
        for (unsigned i = 0; i < PerfOverlay::kHistoryLen + 12; ++i) {
            sample.frame_dt_ms = i == 44 ? 29.f : i == 79 ? 21.f : 16.67f;
            overlay.PushFrameSample(sample);
        }
        return sample;
    };
    auto draw = [&](const char* name) {
        overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
        Require(renderer.Mark() < UiRenderer::kMaxInstances, "overlay fits in one UI batch");
        return surface.Draw(renderer, name, true);
    };
    prime();
    const auto garden = draw("jardin_ready");
    cfg.overlay_size_pct = MariachiiConfig::kMaxOverlaySize;
    prime();
    Require(draw("jardin_max") != garden, "size affects rendering without changing the mode");
    cfg.overlay_size_pct = MariachiiConfig::kMinOverlaySize;
    cfg.interface_language = InterfaceIndex("fr");
    cfg.game_language = 9;
    prime();
    Require(draw("jardin_french_profile") == garden, "HUD stays in English across interface and game languages");
    cfg.overlay_theme = OverlayTheme::Sol;
    auto sample = prime();
    const auto sun = draw("sol_ready");
    Require(sun != garden, "two distinct palettes for the same history");
    sample.shaders_compiling = 7;
    sample.shaders_compiled_frame = 5;
    sample.shader_compile_ms = 23.4f;
    overlay.PushFrameSample(sample);
    Require(draw("sol_working") != sun, "shader activity is visible");
    sample.shaders_compiling = 0;
    sample.shaders_compiled_frame = 7;
    sample.shaders_cached += 12;
    sample.shader_compile_ms = 39.6f;
    overlay.PushFrameSample(sample);
    draw("sol_completed");
    if (!surface.output.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(760));
        draw("sol_last_batch");
    }
    overlay.CycleMode();
    Require(!overlay.IsVisible() && overlay.Mode() == OverlayMode::Off, "cycle hides all artwork and counters");
    overlay.CycleMode();
    Require(overlay.Mode() == OverlayMode::Minimal, "cycle FPS");
    draw("sol_fps");
    overlay.CycleMode();
    Require(overlay.Mode() == OverlayMode::Compact, "cycle compact");
    draw("sol_compact");
    overlay.CycleMode();
    Require(overlay.Mode() == OverlayMode::Full, "cycle full");
    cfg.overlay_pos = OverlayPos::BottomRight;
    cfg.overlay_size_pct = MariachiiConfig::kMaxOverlaySize;
    cfg.overlay_hotkey = 1;
    cfg.overlay_theme = OverlayTheme::Jardin;
    prime();
    draw("jardin_large");
    overlay.SetMode(OverlayMode::Compact);
    draw("jardin_compact");
    overlay.SetMode(OverlayMode::Minimal);
    draw("jardin_fps");

    // Cristal keeps every counter on one plain translucent panel that covers no more of the game.
    cfg.overlay_pos = OverlayPos::TopLeft;
    cfg.overlay_size_pct = MariachiiConfig::kMinOverlaySize;
    cfg.overlay_hotkey = 0;
    auto area = [&](OverlayTheme theme, OverlayMode mode) {
        cfg.overlay_theme = theme;
        prime();
        overlay.SetMode(mode);
        overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        Require(overlay.LastScreenRect(&x0, &y0, &x1, &y1), "the overlay reports its screen area");
        return (x1 - x0) * (y1 - y0);
    };
    for (auto mode : {OverlayMode::Minimal, OverlayMode::Compact, OverlayMode::Full}) {
        const auto decorated = area(OverlayTheme::Jardin, mode);
        Require(!StandaloneSlotTest::FontOnly(renderer), "the garden themes draw from the sprite sheet");
        Require(area(OverlayTheme::Cristal, mode) < decorated, "Cristal covers less of the game in every mode");
        Require(StandaloneSlotTest::FontOnly(renderer), "Cristal has no logo, artwork or credit mark");
    }
    cfg.overlay_theme = OverlayTheme::Cristal;
    overlay.Configure(&renderer, cfg, "");
    overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
    const auto bare = renderer.Mark();
    for (unsigned i = 0; i < PerfOverlay::kHistoryLen + 1; ++i) overlay.PushFrameSample({});
    overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
    Require(renderer.Mark() == bare + 120, "Cristal keeps the 120 individual bars");
    sample = prime();
    const auto glass = draw("cristal_ready");
    Require(glass != garden && glass != sun, "a third distinct theme");
    sample.shaders_compiling = 7;
    sample.shaders_compiled_frame = 5;
    sample.shader_compile_ms = 23.4f;
    overlay.PushFrameSample(sample);
    Require(draw("cristal_working") != glass, "shader activity is visible in Cristal");
    overlay.SetMode(OverlayMode::Compact);
    draw("cristal_compact");
    overlay.SetMode(OverlayMode::Minimal);
    draw("cristal_fps");

    // Over a white frame the game stays visible through the panel, more so at a lower opacity.
    const auto size = surface.vk.swapchain_extent;
    gpu::DeviceBumpBuffer white;
    Require(white.Init(&surface.vk, size.width * size.height * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
                white.IsCoherent(), "white frame staging");
    std::memset(white.MappedBase(), 255, size.width * size.height * 4);
    auto through = [&](unsigned opacity) {
        cfg.overlay_opacity_pct = opacity;
        prime();
        surface.Submit(renderer, white.Handle(), [&](VkCommandBuffer cb, VkImageView view, uint32_t w, uint32_t h,
                                                     uint32_t slot) { overlay.Render(cb, view, w, h, slot); });
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        Require(overlay.LastScreenRect(&x0, &y0, &x1, &y1), "the composited overlay reports its screen area");
        // The bottom padding of the panel, which holds no text. The area is published with a 16-unit margin.
        const float unit = size.width / 1920.f;
        const auto x = static_cast<uint32_t>((x0 + x1) * .5f * unit), y = static_cast<uint32_t>((y1 - 20) * unit);
        return int(surface.readback.MappedBase()[4 * (y * size.width + x) + 1]);
    };
    const int standard = through(82), faint = through(45);
    Require(standard > 105 && standard < 160, "the default Cristal panel lets about half of the game through");
    Require(faint > standard + 30 && faint < 215, "the opacity setting still applies to Cristal");
    white.Shutdown();
}

// Review pictures of every theme and mode, composited by the in-game overlay pass over a
// synthetic scene or over a 1920x1080 PNG named on the command line.
void PreviewOverlay(Surface& surface, ui::UiRenderer& renderer, const char* picture) {
    using namespace ui;
    const auto size = surface.vk.swapchain_extent;
    const size_t bytes = size_t{size.width} * size.height * 4;
    std::vector<uint8_t> scene(bytes, 255);
    if (picture) {
        png_image png{};
        png.version = PNG_IMAGE_VERSION;
        Require(png_image_begin_read_from_file(&png, picture) != 0 && png.width == size.width &&
                    png.height == size.height, "a 1920x1080 PNG");
        png.format = PNG_FORMAT_BGRA;
        Require(png_image_finish_read(&png, nullptr, scene.data(), 0, nullptr) != 0, "decode the picture");
        for (size_t at = 3; at < bytes; at += 4) scene[at] = 255;
    } else {
        // Masonry top left, bright sky and a white glare top right, dark and striped ground below.
        for (uint32_t y = 0; y < size.height; ++y) {
            for (uint32_t x = 0; x < size.width; ++x) {
                const float v = y / float(size.height);
                float rgb[3]{96 + 230 * v, 158 + 146 * v, 232 + 32 * v};
                if (v > .56f) {
                    const float shade = ((x + y) / 90 % 2 ? .8f : 1.f) * (x < 960 ? .42f : 1.f) * (1.56f - v);
                    rgb[0] = 96 * shade, rgb[1] = 118 * shade, rgb[2] = 88 * shade;
                } else if (x < 800) {
                    const bool joint = y % 34 < 3 || (x + (y / 34 % 2) * 40) % 80 < 3;
                    const float tone = joint ? 84.f : 150.f + 22.f * ((x / 80 + y / 34) % 3);
                    rgb[0] = tone, rgb[1] = tone * .93f, rgb[2] = tone * .86f;
                } else if (x > 1500 && y < 330) {
                    rgb[0] = rgb[1] = rgb[2] = 250;
                }
                auto* out = &scene[4 * (size_t{y} * size.width + x)];
                for (int c = 0; c < 3; ++c) out[2 - c] = static_cast<uint8_t>(std::clamp(rgb[c], 0.f, 255.f));
            }
        }
    }
    gpu::DeviceBumpBuffer staging;
    Require(staging.Init(&surface.vk, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) && staging.IsCoherent(),
            "scene staging");
    std::memcpy(staging.MappedBase(), scene.data(), bytes);
    PerfOverlay overlay;
    MariachiiConfig cfg;
    // Blend one overlay onto the picture so far. A strained sample runs at 30 FPS below 720p while compiling.
    auto layer = [&](OverlayTheme theme, OverlayMode mode, OverlayPos corner, unsigned percent = 80,
                     bool strained = false) {
        cfg.overlay_theme = theme;
        cfg.overlay_mode = mode;
        cfg.overlay_pos = corner;
        cfg.overlay_size_pct = percent;
        cfg.overlay_hotkey = strained;
        overlay.Configure(&renderer, cfg, "");
        PerfFrameSample sample{16.67f, 8.4f, 3.5f, .8f, 1.3f, 2.8f, 5.8f, 2841, 132, 1476, 2908, 416, 0, 0, 1284, 0.f,
                               1920, 1080};
        if (strained) sample = {33.3f, 21.6f, 11.2f, 2.4f, 3.9f, 4.1f, 14.7f, 6126, 126, 2950, 812, 0, 0, 0, 12840, 0.f,
                                1152, 648};
        for (unsigned i = 0; i < PerfOverlay::kHistoryLen + 12; ++i) {
            if (!strained) sample.frame_dt_ms = i == 44 ? 29.f : i == 79 ? 21.f : 16.67f;
            overlay.PushFrameSample(sample);
        }
        if (strained) {
            sample.shaders_compiling = 7;
            sample.shaders_compiled_frame = 5;
            sample.shader_compile_ms = 23.4f;
            overlay.PushFrameSample(sample);
        }
        surface.Submit(renderer, staging.Handle(), [&](VkCommandBuffer cb, VkImageView view, uint32_t w, uint32_t h,
                                                       uint32_t slot) { overlay.Render(cb, view, w, h, slot); });
        std::memcpy(staging.MappedBase(), surface.readback.MappedBase(), bytes);
    };
    auto save = [&](const char* name) {
        surface.Save(name);
        std::memcpy(staging.MappedBase(), scene.data(), bytes);
    };
    const auto full = OverlayMode::Full, compact = OverlayMode::Compact, fps = OverlayMode::Minimal;
    using Corner = OverlayPos;
    const std::pair<OverlayTheme, const char*> themes[]{
        {OverlayTheme::Jardin, "jardin"}, {OverlayTheme::Sol, "sol"}, {OverlayTheme::Cristal, "cristal"}};
    for (const auto& [theme, name] : themes) {
        // Full, Compact and FPS at the default size, then Full at the largest size in the last corner.
        layer(theme, full, Corner::TopLeft);
        layer(theme, compact, Corner::TopRight);
        layer(theme, fps, Corner::BottomLeft);
        layer(theme, full, Corner::BottomRight, MariachiiConfig::kMaxOverlaySize);
        save((std::string(name) + "_modes").c_str());
        // The strained sample in each mode at 100 %, beside a steady Full at the same size.
        layer(theme, full, Corner::TopRight, 100, true);
        layer(theme, compact, Corner::BottomRight, 100, true);
        layer(theme, fps, Corner::BottomLeft, 100, true);
        layer(theme, full, Corner::TopLeft, 100);
        save((std::string(name) + "_strained").c_str());
        // One mode alone in the top right corner, which a capture with its own overlay leaves free.
        layer(theme, full, Corner::TopRight);
        save((std::string(name) + "_full").c_str());
        layer(theme, compact, Corner::TopRight);
        save((std::string(name) + "_compact").c_str());
        layer(theme, fps, Corner::TopRight);
        save((std::string(name) + "_fps").c_str());
    }
    layer(OverlayTheme::Jardin, full, Corner::TopLeft);
    layer(OverlayTheme::Cristal, full, Corner::TopRight);
    layer(OverlayTheme::Jardin, compact, Corner::BottomLeft);
    layer(OverlayTheme::Cristal, compact, Corner::BottomRight);
    save("compare");
    staging.Shutdown();
}

void TestInterfaceLanguages(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    static_assert(kInterfaceColumns == 4 && kInterfaceRows == 8 && kInterfaceCount == 32);
    static_assert(IsRtl(InterfaceIndex("ar")) && !IsRtl(0));
    VisualLine line;
    Require(std::string_view(line.Layout("لا")) == "\ufefb" && line.rtl, "lam and alef form one visible glyph");
    const std::string mixed = line.Layout("اللاعب 12 (PS5) في /data/mariachii/roms");
    Require(line.rtl && mixed.find("12") != std::string::npos && mixed.find("(PS5)") != std::string::npos &&
                mixed.starts_with("/data/mariachii/roms"), "Arabic keeps numbers, paths and bracket pairs intact");
    Require(std::string_view(line.Layout("L3 + R3")) == "L3 + R3" && !line.rtl, "Latin runs stay LTR");
    MariachiiConfig cfg;
    cfg.start_page = 2;
    GameLibrary empty;
    cfg.downloads_explained = true;
    Menu menu(empty, cfg);
    menu.LoadImages(renderer);
    float now = 0;
    auto key = [&](int index) {
        MenuInput input;
        input.pressed = input.held = PadMap::masks[index];
        input.directions = input.pressed & 0xf0u;
        now += .1f;
        return menu.Step(input, now);
    };
    Require(key(0) == MenuAction::Refresh && cfg.start_page == 2, "empty startup still offers setup");
    Require(renderer.Aspect(UiRenderer::kXMarkTexId) == 1.f, "X icon remains available after menu cleanup");
    Require(MariachiiConfig::QuitShortcut(0, InterfaceIndex("de")) == "Touchpad + L1" &&
                MariachiiConfig::QuitShortcut(0, InterfaceIndex("ja")) == "タッチパッド + L1",
            "controller shortcuts use the interface language");
    for (unsigned i = 0; i < kInterfaceCount; ++i) {
        const auto& locale = kInterfaceLanguages[i];
        Require(InterfaceIndex(locale.tag) == i, "interface language tags are unique");
        key(3);
        Require(menu.Current() == Page::Language, "language picker from first launch");
        const bool rtl = IsRtl(cfg.interface_language);
        if (!i || rtl || i == InterfaceIndex("ar") || i == kInterfaceCount - 1) {
            const unsigned saved = cfg.interface_language;
            key(13);
            key(rtl ? 14 : 15);
            menu.Draw(renderer, now += .4f);
            Require(renderer.RightToLeft() == rtl, "picker follows the active interface direction");
            for (const auto& choice : kInterfaceLanguages)
                Require(renderer.HasGlyphs(choice.native), "picker shows every native language name");
            surface.Draw(renderer, std::string("picker_") + kInterfaceLanguages[saved].tag);
            if (rtl || !i) {
                cfg.SetTheme(1);
                cfg.large_text = cfg.clear_hints = true;
                menu.Draw(renderer, now += .4f);
                surface.Draw(renderer, std::string("picker_dark_") + kInterfaceLanguages[saved].tag);
                cfg.SetTheme(0);
                cfg.large_text = cfg.clear_hints = false;
            }
            key(1);
            Require(cfg.interface_language == saved && menu.Current() == Page::Browse,
                    "moving and cancelling never switches the active locale");
            key(3);
        }
        if (i) key(rtl ? 14 : 15);
        key(0);
        Require(menu.Current() == Page::Browse && cfg.interface_language == i, "language applies on confirm");
        menu.Draw(renderer, now);
        auto check = [&](const char* text) {
            if (!text || !*text || !renderer.HasGlyphs(text)) {
                std::fprintf(stderr, "Missing text or glyph in %s: %s\n", locale.tag, text ? text : "(null)");
                Require(false, "all interface glyphs available");
            }
        };
        check(locale.native);
        check(kFFmpegCredit);
        Require(renderer.MeasureText(Words(i).game_language_hint, 18) <= 1518 &&
                renderer.MeasureText(Words(i).game_language, 17, true) <= 465,
                "localized game language controls fit");
        Require(renderer.MeasureText(kFFmpegCredit, 19) <= 440 &&
                    renderer.MeasureText(kFFmpegCredit, 21) <= 814, "FFmpeg credit fits both panels");
        EachLabel(i, check);
        JardinKeyboard typing;
        typing.allow_return = true;
        typing.shift = JardinKeyboard::Shift::Once;
        typing.SetText(u"Jardín", 6);
        renderer.BeginBuild();
        DrawJardinKeyboard(renderer, typing, 1'000'000'000, i);
        surface.Draw(renderer, std::string("keyboard_") + locale.tag);
        if (i) Require(std::strcmp(Words(i).language_hint, Words(0).language_hint) != 0 &&
                       std::strcmp(Words(i).place_games, Words(0).place_games) != 0, "localized first run");
        const auto& words = Words(i);
        const float hintWidth = i ? 870.f : 762.f;
        Require(*words.license_summary && renderer.MeasureText(words.license_summary, 16) <= 814 &&
                    renderer.MeasureText(words.privacy, 16) <= hintWidth &&
                    renderer.MeasureText(words.download_hint, 16) <= hintWidth, locale.tag);
        Require(renderer.MeasureText(words.welcome, 36, true) <= 775 &&
                    renderer.MeasureText(words.place_games, 20) <= 775 &&
                    renderer.MeasureText(words.recommended, 20, true) <= 778 &&
                    renderer.MeasureText(words.homebrew, 19) <= 778 &&
                    renderer.MeasureText(words.system_ready, 20, true) <= 725 &&
                    renderer.MeasureText(words.system_detail, 18) <= 780 &&
                    renderer.MeasureText(words.refresh_library, 18, true) <= 316 &&
                    renderer.MeasureText(words.change_language, 18, true) <= 203, locale.tag);
        menu.Draw(renderer, now += .4f);
        surface.Draw(renderer, std::string("setup_") + locale.tag);
        key(9);
        Require(menu.Current() == Page::Settings, "localized settings");
        menu.Draw(renderer, now);
        if (!surface.output.empty()) {
            auto picture = [&](const char* name) {
                menu.Draw(renderer, now += .4f);
                surface.Draw(renderer, std::string(name) + "_" + locale.tag);
            };
            picture("preferences");
            key(13);
            key(0);
            picture("songs");
            key(1);
            key(13);
            key(13);
            key(0);
            picture("display");
            key(12);
            key(12);
            picture("online");
            key(1);
            key(13);
            key(0);
            picture("buttons");
            if (IsRtl(i)) {
                key(0);
                picture("studio");
                key(2);
                Require(menu.Current() == Page::Mapping, "open controller mapping in RTL");
                picture("mapping");
                key(14);
                picture("mapping_next");
                key(1);
                key(3);
                Require(menu.Current() == Page::Test, "physical input test in RTL");
                MenuInput left;
                left.triggers[0] = .75f;
                left.sticks[0] = -1.f;
                menu.Step(left, now += .1f);
                picture("triggers");
                key(9);
                menu.Step({}, now += .1f);
                Require(menu.Current() == Page::Studio, "return from physical input test");
                key(1);
            }
            key(1);
            key(13);
            key(0);
            picture("profile");
            key(1);
        }
        key(1);
        Require(menu.Current() == Page::Browse, "return from localized settings");
        if (i == 0 || !surface.output.empty()) {
            PerfOverlay overlay;
            cfg.overlay_mode = OverlayMode::Full;
            cfg.overlay_hotkey = i % 3;
            overlay.Configure(&renderer, cfg, "");
            overlay.PushFrameSample({16.66f, 11.7f, 6.4f, 1.5f, .9f, 3.1f, 8.8f, 6543, 145, 2780, 481});
            // Build the overlay and let the offscreen surface submit its queued primitives.
            overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
            Require(!renderer.RightToLeft(), "the English performance overlay resets menu direction");
            const auto full = surface.Draw(renderer, std::string("performance_") + locale.tag);
            if (i == 0) {
                overlay.SetMode(OverlayMode::Compact);
                overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
                const auto compact = surface.Draw(renderer, "perf_compact", true);
                overlay.SetMode(OverlayMode::Minimal);
                overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
                const auto minimal = surface.Draw(renderer, "perf_minimal", true);
                Require(full != compact && full != minimal && compact != minimal,
                        "native telemetry has three distinct layouts");
            }
        }
    }
    menu.ReleaseImages(renderer);
}

void TestMenuMotion(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    GameLibrary lib;
    MariachiiConfig cfg;
    cfg.downloads_explained = true;
    Menu menu(lib, cfg);
    const auto noon = LocalTime(2024, 3, 31, 14, 18);
    const auto today = DiaryDate::Local(noon);
    menu.SetClock(noon);
    Require(menu.Step({}, 80) == MenuAction::None && menu.Current() == Page::Browse, "setup never sleeps");
    for (unsigned i = 0; i < 9; ++i) {
        auto& entry = lib.Entries().emplace_back();
        entry.id_key = "day" + std::to_string(i);
        entry.title = entry.names.original = "Cloud Train " + std::to_string(i);
        entry.program_id = 10 + i;
        entry.ready_to_launch = true;
        if (i != 1) entry.cover_path = "ui/assets/flags.png";
        if (i == 0 || i == 2) entry.background_path = "ui/assets/flags.png";
        if (i == 2) entry.logo_path = "ui/assets/x-mark.png";
        const auto id = PlayDiary::Key(entry.program_id, entry.id_key);
        if (i % 2 == 0) menu.Diary().Session(id, noon, i == 0 ? 4071 : 227 * i);
        if (i) menu.Diary().Session(id, noon - 86400 * (2 + i * 3), 720 * i);
    }
    menu.Reload();
    menu.LoadImages(renderer);
    float now = 84;
    auto advance = [&](float dt, int key = -1, const char* image = nullptr) {
        MenuInput in;
        if (key >= 0) {
            in.held = in.pressed = PadMap::masks[key];
            in.directions = in.pressed & 0xf0u;
        }
        now += dt;
        const auto action = menu.Step(in, now);
        menu.Draw(renderer, now);
        if (image) surface.Draw(renderer, image);
        return action;
    };
    for (unsigned n = 0; n < 4000 && menu.PreparingArtwork(); ++n) {
        advance(0);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Require(menu.ArtworkReady() && !menu.PreparingArtwork(), "menu animation fixtures ready");
    menu.StartIntro(now);
    advance(.49f, -1, "intro");
    advance(.78f);
    const auto selection = menu.Selected()->id_key;
    advance(.1f, 3);
    advance(.28f, -1, "favorite-flight");
    Require(menu.Selected()->favorite && menu.Diary().On(today).front().discovered, "favorite enters diary");
    advance(1, 6);
    advance(.44f, -1, "gallery-full");
    Require(menu.Current() == Page::Art && !menu.Slideshow(), "manual gallery");
    advance(.15f, 15);
    advance(.49f);
    Require(menu.ArtworkTarget()->id_key == "day2" && menu.Selected()->id_key == selection,
            "gallery skips missing artwork and preserves Home");
    advance(65);
    Require(!menu.Slideshow() && menu.Current() == Page::Art, "manual gallery stays in control");
    advance(.1f, 1);
    advance(.44f);
    Require(menu.Current() == Page::Browse && menu.Selected()->id_key == selection &&
                menu.SceneKey() == selection, "restored gallery focus and artwork");
    advance(38.58f, -1, "sleepy");
    advance(20.96f);
    Require(!menu.Slideshow(), "no screensaver before one minute");
    advance(.1f);
    Require(menu.Slideshow() && menu.Sound() == MenuSound::None, "idle enters artwork silently");
    advance(9.1f);
    Require(menu.ArtworkTarget()->id_key == "day2" && menu.Sound() == MenuSound::None, "silent idle slide");
    advance(1.5f, -1, "idle-artwork");
    Require(advance(.1f, 0) == MenuAction::None && menu.Current() == Page::Browse &&
            !menu.Launching() && menu.Selected()->id_key == selection, "wake consumes Cross");
    advance(.48f);
    advance(.25f, 7);
    advance(.35f, -1, "diary");
    Require(menu.Current() == Page::Diary && menu.DiarySelection() == today, "open diary today");
    advance(.1f, 7, "diary-page2");
    Require(menu.Sound() == MenuSound::Move, "more than four entries can be paged");
    advance(.1f, 4, "diary-empty");
    Require(menu.DiarySelection().Number() == 20240229, "move to shorter month");
    advance(.1f, 13);
    Require(menu.DiarySelection().Number() == 20240307, "one week navigation");
    advance(.1f, 0);
    Require(menu.DiarySelection() == today, "return to today");
    advance(.1f, 1);
    Require(menu.Current() == Page::Browse && menu.Selected()->id_key == selection, "diary closes");
    advance(.1f, 5);
    advance(.12f, -1, "shelf-to-grid");
    advance(.10f, -1, "shelf-to-grid2");
    advance(.07f, 4);
    advance(.42f);
    Require(menu.Selected()->id_key == selection, "interrupt tab transition");
    Require(advance(.1f, 0) == MenuAction::Play && menu.StartLaunch(now), "launch starts from shelf");
    advance(.18f, -1, "launch-flight");
    Require(menu.Launching() && !menu.LaunchReady(), "launch still in progress");
    Require(advance(.01f, 1) == MenuAction::None && !menu.Launching(), "Circle cancels launch");
    advance(.2f, 15);
    advance(.31f, 15);
    advance(.5f);
    Require(menu.Selected()->id_key == "day2" && menu.StartLaunch(now), "launch next game");
    advance(.21f, -1, "launch-logo");
    advance(.26f, -1, "launch-ready");
    const auto art = menu.LaunchImages();
    const int cover = menu.Selected()->cover_tex_id;
    Require(menu.LaunchReady() && cover >= 0 && art.logo >= 0 && art.background >= 0, "complete launch art");
    menu.ReleaseImages(renderer, cover, art.logo, art.background);
    Require(renderer.Aspect(cover) > 0 && renderer.Aspect(art.logo) > 0 && renderer.Aspect(art.background) > 0,
            "art survives into loader");
    renderer.ClearDynamicTextures();
    Require(!renderer.Aspect(cover) && !renderer.Aspect(art.logo) && !renderer.Aspect(art.background),
            "no launcher texture survives into gameplay");
}

void TestMenu(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    GameLibrary lib;
    MariachiiConfig cfg{};
    cfg.downloads_explained = true;
    Menu menu(lib, cfg);
    menu.LoadImages(renderer);
    float now = 0;
    auto key = [&](int i) {
        MenuInput in;
        if (i >= 0) {
            in.pressed = in.held = i == 17 ? PadMap::touch : PadMap::masks[i];
            in.directions = in.pressed & 0xf0u;
        }
        now += .05f;
        return menu.Step(in, now);
    };
    auto shot = [&](Page expected, const char* name) {
        Require(menu.Current() == expected, name);
        for (int i = 0; i < 3; ++i) key(-1);
        now += .1f;
        menu.Draw(renderer, now);
        for (unsigned j = 0; j < 4000 && menu.LoadingArtwork(); ++j) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            menu.Draw(renderer, now);
        }
        Require(!menu.LoadingArtwork(), "background decoder completed");
        now += .42f;
        menu.Draw(renderer, now);
        surface.Draw(renderer, name);
    };
    shot(Page::Browse, "setup");
    key(3);
    shot(Page::Language, "interface_languages");
    Require(renderer.HasTitleGlyph(U'語') &&
                renderer.HasTitleGlyph(U'简') && renderer.HasTitleGlyph(U'한') && renderer.HasTitleGlyph(U'ไ'),
            "names in the language grid");
    key(15);
    key(1);
    Require(menu.Current() == Page::Browse && cfg.interface_language == 0, "cancel language selection");
    Require(key(0) == MenuAction::Refresh, "empty gallery");
    for (int i = 0; i < 19; ++i) {
        TitleEntry t;
        t.id_key = "entry" + std::to_string(100 + i);
        t.title = i ? "Skyline " + std::to_string(i) : "The City Above the Clouds™";
        t.names.original = t.title;
        t.names.embedded.push_back({2, "雲の上の街 " + std::to_string(i)});
        t.publisher = "Open Horizon";
        t.details = {"Open Horizon", "2026", "Adventure"};
        t.ready_to_launch = true;
        t.program_id = 1 + i;
        t.cover_path = i % 3 == 1 ? "" : "ui/assets/flags.png";
        if (i == 10) {
            t.background_path = "ui/assets/flags.png";
            t.logo_path = "ui/assets/glyphs.png";
        }
        lib.Entries().push_back(t);
    }
    menu.Reload();
    now += 3;
    shot(Page::Browse, "home");
    menu.UpdateArtwork(false, ArtworkProgress::Bytes(ArtStage::Titles, 46, 100));
    shot(Page::Browse, "downloading_names");
    menu.UpdateArtwork(false, ArtworkProgress::Bytes(ArtStage::Catalog, 63, 100));
    for (int i = 0; i < 40; ++i) key(-1);
    shot(Page::Browse, "fetching");
    menu.UpdateArtwork(false, ArtworkProgress::Images(3, 10));
    shot(Page::Browse, "saving");
    menu.UpdateArtwork(true, {});
    Require(key(0) == MenuAction::Play, "play selected");
    Require(menu.Sound() == MenuSound::Confirm, "play sound");
    key(14);
    Require(menu.Sound() == MenuSound::TileLeft, "left tile");
    key(15);
    key(15);
    Require(menu.Sound() == MenuSound::TileRight, "right tile");
    key(-1);
    Require(menu.Sound() == MenuSound::None, "silent idle");
    key(3);
    Require(menu.Sound() == MenuSound::Favorite, "favorite sound");
    now += 3;
    Require(menu.Selected()->favorite, "favorite");
    shot(Page::Browse, "monogram");
    key(15);
    shot(Page::Browse, "artwork");
    Require(renderer.Aspect(UiRenderer::kHero) > 1 && renderer.Aspect(UiRenderer::kWheel) > 1,
            "selected background and logo loaded");
    const auto* retained = menu.Selected();
    key(5);
    Require(menu.Selected() == retained, "changing layout preserves the highlighted title");
    Require(menu.Sound() == MenuSound::Tab, "tab sound");
    shot(Page::Browse, "gallery");
    for (int i = 0; i < 19 && menu.Selected() != &lib.Entries()[0]; ++i) key(14);
    for (int i = 0; i < 3; ++i) key(13);
    Require(menu.Selected() == &lib.Entries()[15], "scroll");
    key(5);
    Require(menu.Selected()->favorite, "star filter");
    shot(Page::Browse, "stars");
    key(3);
    Require(!menu.Selected(), "empty favorites");
    key(1);
    key(2);
    shot(Page::Options, "options");
    key(1);
    key(12);
    key(12);
    key(15);
    key(0);
    shot(Page::Profile, "avatars");
    constexpr std::array avatar_pages{"avatars_fiesta", "avatars_legends", "avatars_snacks", "avatars_space",
                                      "avatars_friends"};
    static_assert(avatar_pages.size() + 1 == kPermanentGroups);
    for (const char* page : avatar_pages) {
        key(5);
        Require(menu.Sound() == MenuSound::Tab && cfg.avatar == 0, "preview an avatar group without saving");
        shot(Page::Profile, page);
    }
    key(1);
    Require(menu.Current() == Page::Browse && cfg.avatar == 0, "cancel a group change");
    key(0);
    key(14);
    key(4);
    Require(menu.AvatarCandidate() == kArkSama, "Friends opens at install without playtime");
    key(14);
    Require(menu.AvatarCandidate() == kFriendsFirst + kFriendsList.size() - 1 && !cfg.avatar,
            "wrap left to the last available friend without saving");
    key(15);
    Require(menu.AvatarCandidate() == kArkSama, "wrap right back to ArkSama");
    key(4);
    key(2);
    Require(menu.Current() == Page::Rename, "rename during avatar selection");
    key(1);
    key(0);
    Require(cfg.avatar == kAvatarCount - 1, "wrap to last collection, keeping cell across rename");
    cfg.dark = true;
    shot(Page::Browse, "avatar_saved");
    key(0);
    shot(Page::Profile, "avatar_saved_dark");
    cfg.dark = false;
    key(5);
    Require(menu.AvatarCandidate() == kArkSama, "Friends starts on the first tribute");
    key(5);
    key(15);
    key(13);
    key(15);
    key(0);
    Require(cfg.avatar == 7, "new avatar");
    key(14);
    key(14);
    key(14);
    key(0);
    shot(Page::Search, "search");
    const auto item = std::find_if(lib.Entries().begin(), lib.Entries().end(),
                                   [](const auto& t) { return t.id_key == "entry100"; });
    Require(item != lib.Entries().end(), "find sorted search fixture");
    auto& first = *item;
    const auto saved_name = first.title;
    first.title = "雲の旅";
    first.names.offline = {{3, "À bord"}};
    key(0);
    key(5);
    Require(menu.Selected() && menu.Selected()->id_key == "entry100", "accent-insensitive multilingual search");
    first.title = saved_name;
    first.names.offline.clear();
    key(1);
    key(1);
    key(17);
    shot(Page::About, "about");
    key(2);
    shot(Page::Licenses, "licenses");
    key(1);
    Require(menu.Current() == Page::About, "licenses return to About");
    key(1);
    key(9);
    shot(Page::Settings, "settings");
    key(15);
    Require(cfg.dark, "toggle theme");
    key(1);
    shot(Page::Browse, "night");
    key(9);
    key(14);
    key(13);
    key(0);
    Require(menu.Sound() == MenuSound::Open, "open sound");
    shot(Page::Audio, "music");
    key(0);
    key(13);
    Require(menu.PlayingSong() == 1 && cfg.music_track == 0, "preview without saving");
    shot(Page::Songs, "songs");
    key(1);
    Require(menu.Current() == Page::Audio && menu.PlayingSong() == 0 && menu.Sound() == MenuSound::Back,
            "cancel preview restores music");
    key(14);
    Require(cfg.music_track == 3 && menu.Sound() == MenuSound::Adjust, "quick song switch wraps");
    key(0);
    key(12);
    key(0);
    Require(cfg.music_track == 2 && menu.Current() == Page::Audio && menu.Sound() == MenuSound::Confirm,
            "confirm track");
    key(13);
    key(0);
    Require(!cfg.music && menu.Sound() == MenuSound::Disable, "music switch");
    key(13);
    key(15);
    Require(cfg.volume == 50 && cfg.sound_volume == 70, "independent music volume");
    key(13);
    key(0);
    key(0);
    Require(cfg.sounds && menu.Sound() == MenuSound::Enable, "sound switch");
    key(13);
    key(14);
    Require(cfg.sound_volume == 65 && cfg.volume == 50, "independent sound volume");
    cfg.sound_volume = 100;
    key(15);
    Require(menu.Sound() == MenuSound::None, "silent at slider boundary");
    key(13);
    key(0);
    key(13);
    Require(!cfg.music && menu.PlayingSong() == 3, "song preview respects mute");
    key(1);
    key(1);
    key(13);
    key(0);
    shot(Page::Overlay, "overlay");
    key(13);
    key(15);
    Require(cfg.overlay_pos == OverlayPos::TopRight, "overlay corner");
    const auto previous_theme = cfg.Theme();
    key(13);
    key(13);
    key(13);
    key(15);
    Require(cfg.overlay_theme == OverlayTheme::Sol && cfg.Theme() == previous_theme, "independent overlay theme");
    shot(Page::Overlay, "overlay_sol");
    key(0);
    Require(cfg.overlay_theme == OverlayTheme::Cristal && cfg.Theme() == previous_theme, "the plain overlay theme");
    shot(Page::Overlay, "overlay_cristal");
    key(14);
    Require(cfg.overlay_theme == OverlayTheme::Sol, "left returns to the previous overlay theme");
    key(15);
    key(0);
    Require(cfg.overlay_theme == OverlayTheme::Jardin, "three overlay themes in a ring");
    key(13);
    key(14);
    Require(cfg.overlay_size_pct == 80, "overlay size starts at the lower bound");
    key(15);
    Require(cfg.overlay_size_pct == 85, "overlay size can be increased");
    for (int i = 0; i < 10; ++i) key(15);
    Require(cfg.overlay_size_pct == 130, "overlay maximum size");
    shot(Page::Overlay, "overlay_size");
    key(1);
    key(13);
    key(0);
    shot(Page::Display, "display");
    Require(cfg.vsync_locked_60, "VSync default");
    const auto previous_filter = cfg.anisotropy_mode;
    key(15);
    Require(!cfg.vsync_locked_60 && cfg.anisotropy_mode == previous_filter, "VSync off leaves filtering alone");
    shot(Page::Display, "vsync");
    key(0);
    Require(cfg.vsync_locked_60, "VSync on");
    key(13);
    key(15);
    Require(!cfg.background_art && cfg.show_logos, "backgrounds follow VSync");
    key(0);
    key(13);
    key(0);
    Require(cfg.background_art && !cfg.show_logos, "independent logo setting");
    key(15);
    key(13);
    const bool clock = cfg.clock24;
    key(0);
    Require(cfg.clock24 != clock && cfg.vsync_locked_60, "clock leaves VSync unchanged");
    key(0);
    for (int i = 0; i < 4; ++i) key(12);
    key(0);
    Require(menu.Current() == Page::ClearArtwork, "moving up from VSync wraps to clear artwork");
    key(1);
    Require(menu.Current() == Page::Display, "cancel returns to display");
    key(13);
    key(15);
    Require(!cfg.vsync_locked_60, "the row after clear artwork is VSync");
    key(0);
    const auto title_key = menu.Selected()->id_key;
    const auto original_title = menu.Selected()->title;
    key(1);
    for (int i = 0; i < 3; ++i) key(13);
    key(0);
    shot(Page::Language, "language");
    for (unsigned i = 0; i < InterfaceIndex("ja"); ++i) key(15);
    key(0);
    shot(Page::Settings, "settings_ja");
    Require(cfg.CatalogLanguage() == 2 && renderer.HasTitleGlyph(U'日') && renderer.HasTitleGlyph(U'語') &&
                menu.Selected()->id_key == title_key && menu.Selected()->title.starts_with("雲の上の街 "),
            "one language for menu and titles");
    key(0);
    for (unsigned i = 0; i < InterfaceIndex("ja"); ++i) key(14);
    key(0);
    Require(cfg.interface_language == 0 && menu.Selected()->id_key == title_key &&
                menu.Selected()->title == original_title,
            "language switch preserves selection");
    key(13);
    key(0);
    Require(menu.Current() == Page::GameLanguage, "game preference follows interface language");
    key(13);
    key(0);
    Require(cfg.game_language == 3 && cfg.interface_language == 0 &&
            menu.Selected()->id_key == title_key && menu.Selected()->title == original_title,
            "game language leaves the menu and selected title alone");
    key(12);
    for (int i = 0; i < 3; ++i) key(12);
    key(0);
    // Artwork downloads stay at row five in development and public builds.
    for (int i = 0; i < 5; ++i) key(13);
    shot(Page::Display, "downloads");
    key(0);
    Require(!cfg.download_artwork && cfg.show_logos && cfg.background_art, "offline artwork");
    key(15);
    Require(cfg.download_artwork, "resume artwork");
    key(12);
    key(0);
    Require(!cfg.download_events && cfg.download_artwork, "event downloads have an independent switch");
    key(15);
    Require(cfg.download_events, "resume event downloads");
    key(1);
    key(13);
    key(0);
    shot(Page::Controls, "controls");
    key(0);
    shot(Page::Studio, "dual");
    key(2);
    shot(Page::Mapping, "gamepad-cross");
    key(15);
    shot(Page::Mapping, "gamepad-circle");
    key(13);
    shot(Page::Mapping, "gamepad-triangle");
    key(14);
    shot(Page::Mapping, "gamepad-square");
    key(12);
    key(1);
    Require(menu.Current() == Page::Studio, "back from gamepad mapping");
    key(5);
    shot(Page::Studio, "joy");
    key(5);
    shot(Page::Studio, "pro");
    key(15);
    key(0);
    shot(Page::Inspect, "inspect");
    for (int i = 0; i < 5; ++i) key(15);
    shot(Page::Inspect, "paddle");
    key(1);
    key(2);
    shot(Page::Mapping, "mapping");
    key(0);
    shot(Page::Bind, "listening");
    key(17);
    Require(menu.Current() == Page::Mapping && cfg.buttons.target[0] == 0, "cancel bind");
    key(0);
    key(-1);
    key(1);
    Require(cfg.buttons.target[1] == 0 && cfg.buttons.target[0] == 1, "bind circle");
    key(3);
    shot(Page::Test, "test-buttons");
    MenuInput analog;
    analog.held = PadMap::masks[0] | PadMap::masks[7];
    analog.triggers[0] = .28f;
    analog.triggers[1] = .82f;
    analog.sticks[0] = -.78f;
    analog.sticks[1] = .62f;
    analog.sticks[2] = .52f;
    analog.sticks[3] = -.64f;
    for (int i = 0; i < 16; ++i) menu.Step(analog, now += 1.f / 60);
    menu.Draw(renderer, now);
    surface.Draw(renderer, "test-analog");
    key(9);
    Require(menu.Current() == Page::Test, "inspect Options while it is pressed");
    key(-1);
    key(2);
    Require(cfg.buttons.target == PadMap{}.target, "restore defaults");
    key(1);
    key(1);
    key(1);
    key(1);
    shot(Page::Browse, "return");
    Require(renderer.Studio().Buttons() == 0, "controller resources released");
    for (int i = 0; i < 19 && menu.Selected()->cover_tex_id < 0; ++i) {
        key(15);
        key(-1);
        menu.Draw(renderer, now);
    }
    const int id = menu.Selected()->cover_tex_id;
    Require(id >= 2 && renderer.Aspect(id) > 0, "selected cover loaded");
    menu.ReleaseImages(renderer, id);
    Require(renderer.Aspect(id) > 0 && renderer.Aspect(UiRenderer::kHero) == 0, "keep loader image");
    renderer.ClearDynamicTextures();
    Require(renderer.Aspect(id) == 0, "release launch assets");
}

#include "ui/tests/downloads_test.inc"
#include "ui/tests/experience_test.inc"
#include "ui/tests/events_test.inc"

void TestJardin(Surface& surface, ui::UiRenderer& renderer) {
    using namespace ui;
    struct Source final : KeyboardSource {
        JardinKeyboard keys;
        bool Snapshot(JardinKeyboard& out) const override { out = keys; return Visible(); }
        void Show(bool on) { visible_.store(on); }
    } source;
    renderer.PrepareTitles(GameLibrary{}, 0);
    auto& k = source.keys;
    constexpr uint64_t now = 2'000'000'000;
    k.maximum = 12;
    k.SetText(u"Mihawk", 6);
    k.Open(now - 1'000'000'000);
    auto draw = [&](const char* name, uint64_t clock = 0) {
        renderer.BeginBuild();
        DrawJardinKeyboard(renderer, k, clock ? clock : now, 0);
        return surface.Draw(renderer, name);
    };
    const auto normal = draw("jardin");
    auto shortcuts = [&] {
        const auto size = surface.vk.swapchain_extent;
        const auto* data = surface.readback.MappedBase();
        uint64_t hash = 0;
        for (uint32_t y = 1030 * size.height / 1080; y < 1075 * size.height / 1080; ++y)
            for (uint32_t x = size.width / 12; x < 11 * size.width / 12; ++x)
                hash = hash * 1099511628211ULL + data[4u * (y * size.width + x) + 1];
        return hash;
    };
    const auto lower = shortcuts();
    for (unsigned action : {1u, 0u}) {
        std::array<uint64_t, 16> strips{};
        for (unsigned i = 0; i < strips.size(); ++i) {
            PadMap custom;
            custom.Assign(i, action);
            k.Bind(custom);
            const std::string name = std::string("jardin_") + PadMap::actions[action] + "_" + std::to_string(i);
            draw(name.c_str());
            strips[i] = shortcuts();
            Require((strips[i] == lower) == (i == action), "only the stock binding shows the stock shortcuts");
            Require(std::find(strips.begin(), strips.begin() + i, strips[i]) == strips.begin() + i,
                    "each physical assignment of A or B has a distinct shortcut strip");
        }
    }
    PadMap custom;
    custom.Assign(2, 1);
    custom.Assign(3, 0);
    k.Bind(custom);
    draw("jardin_custom");
    Require(shortcuts() != lower, "independent Select and Cancel bindings");
    k.Bind(PadMap{});
    Require(normal == draw("jardin_standard"), "default shortcuts return with the profile");
    Require(normal != draw("jardin_opening", k.opened_ns + 135'000'000), "keyboard slides into view");
    k.shift = JardinKeyboard::Shift::Once;
    draw("jardin_shift");
    const auto once = shortcuts();
    k.shift = JardinKeyboard::Shift::Locked;
    k.bloom = k.pressed = k.focus;
    k.bloom_ns = k.pressed_ns = now - 95'000'000;
    Require(normal != draw("jardin_caps"), "caps lock and pressed key");
    Require(once != lower && shortcuts() != lower && shortcuts() != once, "L2 hint reflects next action");
    k.pressed = k.bloom = -1;
    for (int i = 0; i < JardinKeyboard::Pages; ++i) {
        k.page = i;
        for (auto shift : {JardinKeyboard::Shift::Once, JardinKeyboard::Shift::Off}) {
            k.shift = shift;
            for (int n = 0; n < JardinKeyboard::ShiftKey; ++n) {
                if (!k.Character(n)) continue;
                auto glyph = KeyboardUtf8(std::u16string(1, k.Character(n)));
                Require(renderer.HasGlyphs(glyph.c_str()), glyph.c_str());
            }
        }
        if (i) draw(("jardin_page" + std::to_string(i)).c_str());
    }
    k.page = 0;
    k.maximum = 500;
    k.SetText(std::u16string(500, u'W'), 235);
    draw("jardin_long");
    k.numeric = true;
    k.focus = 0;
    k.maximum = 4;
    k.SetText(u"3210", 4);
    draw("jardin_numeric");
    k.ShowPrompt(JardinKeyboard::Prompt::Confirm, u"Use this number?");
    draw("jardin_confirm");
    const auto confirm = shortcuts();
    k.Bind(PadMap::Default(false));
    draw("jardin_confirm_swapped");
    Require(confirm != shortcuts(), "confirmation uses the same mapped controls");
    k.Bind(PadMap{});

    PerfOverlay overlay;
    MariachiiConfig cfg{};
    cfg.overlay_mode = OverlayMode::Off;
    overlay.Configure(&renderer, cfg, "");
    overlay.SetKeyboard(&source);
    Require(!overlay.IsVisible(), "inactive keyboard leaves HUD disabled");
    source.Show(true);
    Require(overlay.IsVisible(), "keyboard works with performance overlay disabled");
    overlay.Render(VK_NULL_HANDLE, VK_NULL_HANDLE, 0, 0, 0);
    surface.Draw(renderer, "jardin_overlay");
    overlay.SetKeyboard(nullptr);
    Require(!overlay.IsVisible(), "detach keyboard on shutdown");
}

// Measure paused UI work separately from intentional animation delays. Each
// draw here includes GPU idle, full 1080p readback and a host pixel check.
void QuickSoak(Surface& surface, ui::UiRenderer& r) {
    using namespace ui::sol;
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    auto descriptors = [] {
        return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                             std::filesystem::directory_iterator{});
    };
    auto peak = [] {
        rusage ru{};
        Require(getrusage(RUSAGE_SELF, &ru) == 0, "measure menu resident memory");
        return static_cast<long>(ru.ru_maxrss);
    };
    Require(surface.vk.swapchain_extent.width == 1920 && surface.vk.swapchain_extent.height == 1080,
            "measure a full-size render");
    Menu m;
    m.states_available = true;
    m.profile = m.prefs.map = ui::PadMap::Default(false);
    Store files;
    View view;
    uint64_t t = 1000;
    auto tick = [&](unsigned ms, uint32_t held) { return m.Tick(t += ms, Input{held}); };
    auto draw = [&] {
        view.Draw(r, m, files);
        return surface.Draw(r, "quick_soak");
    };
    long initial = 0;
    for (int i = 0; i < 100; ++i) {
        // Vary the captured frame between visits. Match the real session's
        // ownership transfer without charging fixture creation to menu entry.
        ui::UiBitmap clean{1920, 1080, {}};
        clean.rgba.resize(size_t(clean.w) * clean.h * 4, 255);
        clean.rgba[0] = uint8_t(i);
        const auto start = Clock::now();
        Require(view.Open(r, std::move(clean), "Mariachii"), "reopen Sol");
        const double prepare = ms(start);
        Require(!view.Original().rgba.empty() && view.Original().rgba[0] == i, "fresh game image");
        m.Open(t, 0);
        Require(tick(16, ui::PadMap::masks[0]) == Action::None && !m.closing, "no held button leak");
        tick(240, 0);
        const auto entry = draw();
        const double open = ms(start);
        const auto input = Clock::now();
        tick(16, ui::PadMap::masks[13]);
        const double focus = ms(input);
        Require(m.focus == 1 && m.focused == t, "focus advances on first event");
        tick(160, 0);
        Require(draw() != entry, "native menu changes after focus");
        const double focused = ms(input);
        tick(16, ui::PadMap::masks[1]);
        Require(tick(189, 0) == Action::None && tick(1, 0) == Action::Resume, "one resume per close");
        const auto close = Clock::now();
        view.Close(r);
        const double release = ms(close);
        const long fds = descriptors();
        if (!i) initial = fds;
        Require(fds <= initial, "menu open/close leaked descriptors");
        std::printf("sol_soak %d prepare_ms=%.6f open_ms=%.6f focus_ms=%.6f visible_ms=%.6f "
                    "close_ms=%.6f fds=%ld peak_kib=%ld\n",
                    i + 1, prepare, open, focus, focused, release, fds, peak());
    }
}

void TestQuickMenu(Surface& surface, ui::UiRenderer& r, const char* art = nullptr) {
    using namespace ui::sol;
    // The console prepares the library's supplemental alphabet before launch.
    const char* long_title = "مغامرة في حقل الزهور · A long localized sample title for a wide display";
    ui::GameLibrary library;
    library.Entries().emplace_back().title = long_title;
    r.PrepareTitles(library, ui::InterfaceIndex("ar"));
    Require(r.HasGlyphs(long_title), "native overlay has shaped title glyphs");
    ui::UiBitmap frame;
    if (art) {
        std::vector<uint8_t> bytes;
        Require(ui::ReadBytes(art, bytes) && Store::Decode(bytes, frame), "preview input");
    } else {
        r.BeginBuild();
        r.DrawGradientRect(0, 0, 1920, 1080, 0, ui::Color::Hex(0x292158), ui::Color::Hex(0xff9d5d));
        r.DrawRect(410, 282, 262, 262, 131, ui::Color::Hex(0xffe69b));
        r.DrawHills(0, 540, 1920, 540, ui::Color::Hex(0x743056), ui::Color::Hex(0x291531));
        surface.Draw(r, "quick_scene");
        const auto size = surface.vk.swapchain_extent;
        Require(r.SnapshotGame({surface.image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,size.width,size.height,false},frame)
                    && frame.w == 1920 && frame.h == 1080 && frame.rgba[3] == 255, "capture clean frame");
    }
    Store storage;
    View view;
    Menu m;
    m.preview_slots = true;
    Require(view.Open(r, std::move(frame), "Mariachii"), "open Quick Menu");
    auto thumb = Store::Resize(view.Original(), 320, 180);
    view.Thumbnail(r, 0, thumb);
    view.Thumbnail(r, 1, Store::Filtered(thumb, Filter::Dusk));
    m.slots[0] = {10000000, 280000};
    m.slots[1] = {20000000, 533000};
    m.motion_available = true;
    m.Open(1, 765000);
    auto draw = [&](Page page, int row, const char* name, unsigned wait = 1500) {
        m.Change(page, row);
        m.time += wait;
        view.Draw(r, m, storage);
        return surface.Draw(r, name);
    };
    auto opening = draw(Page::Main, 0, "quick_open", 172);
    auto main_frame = draw(Page::Main, 0, "quick_main");
    Require(opening != main_frame, "opening animation");
    Require(draw(Page::Save, 2, "quick_save") != main_frame, "native slot preview");
    m.restore_allowed = false;
    Require(draw(Page::Main, 1, "quick_protected") != main_frame, "visible protected restore");
    m.restore_allowed = true;
    m.slots[2].status = SlotStatus::Incompatible;
    m.slots[3].status = SlotStatus::Corrupt;
    m.slots[4].status = SlotStatus::Unreadable;
    draw(Page::Save, 2, "quick_incompatible");
    m.slot = 0;
    m.confirm = Action::Load;
    draw(Page::Confirm, 0, "quick_rewind");
    m.Toast("State loaded");
    draw(Page::Main, 0, "quick_loaded", 630);
    m.Toast("State changed. Nothing loaded.", true);
    draw(Page::Load, 0, "quick_failed_restore", 630);
    m.message.clear();
    m.resume = {10000000, 284000};
    view.Thumbnail(r, kSlots, thumb);
    m.prefs.quick_resume = m.resume_failed = true;
    draw(Page::Continue, 0, "quick_resume_retry");
    draw(Page::Quit, 0, "quick_resume_retained");
    m.resume = {};
    m.quit_failed = true;
    draw(Page::Quit, 0, "quick_quit_failed");
    m.prefs.quick_resume = m.resume_failed = m.quit_failed = false;
    m.confirm = Action::Save;
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    m.report.state = platform::tester::UploadState::Partial;
    m.report.report_id = "sol-sample";
    m.report.native_frames = 3;
    m.report.attachment_count = 4;
    m.report.error = "Capture timed out";
    draw(Page::Delivery, 0, "quick_partial");
    m.SetDelivery(false, true);
    draw(Page::Delivery, 1, "quick_uploaded_copy");
    m.confirm = Action::DiscardUpload;
    draw(Page::Confirm, 0, "quick_remove_copy");
    m.SetDelivery(false, false);
    m.report.state = platform::tester::UploadState::Done;
    m.report.native_frames = 6;
    m.report.attachment_count = 8;
    m.report.payload_type = "mseq";
    m.report.error.clear();
    draw(Page::Delivery, 0, "quick_received");
    draw(Page::ReportBug, 1, "quick_reports");
    // Hold the UI animation clock still. Replacing the sharp picture must
    // not disturb a single pixel of the backdrop, controls or report panel.
    auto original = view.Original();
    m.step_input.dir[0] = 1;
    m.step_input.dir[1] = 2;
    m.step_input.dir[2] = 5;
    m.step_input.held = 1;
    Require(m.step_input.Summary(true) == "4 inputs", "all selected inputs counted in the step row");
    Require(r.HasGlyphs(StepInput::buttons[10]), "minus button has a supported label");
    draw(Page::StepInputs, 1, "quick_inputs");
    draw(Page::ReportBug, 4, "quick_step_before");
    const auto extent = surface.vk.swapchain_extent;
    const size_t pixels = size_t(extent.width) * extent.height;
    auto* data = surface.readback.MappedBase();
    std::vector<uint8_t> before(data, data + pixels * 4);
    auto picture = [&](uint8_t value) {
        auto frame = thumb;
        for (size_t i = 0; i < frame.rgba.size(); i += 4) {
            frame.rgba[i] = value;
            frame.rgba[i + 1] = 55;
            frame.rgba[i + 2] = 235 - value;
            frame.rgba[i + 3] = 255;
        }
        return frame;
    };
    view.Frame(r, picture(77), false);
    view.Draw(r, m, storage);
    surface.Draw(r, "quick_step_after");
    size_t changed = 0, outside = 0;
    for (size_t i = 0; i < pixels; ++i) {
        if (std::equal(before.data() + 4*i, before.data() + 4*i + 4, data + 4*i)) continue;
        const auto x = (i % extent.width) * 1440 / extent.width;
        const auto y = (i / extent.width) * 810 / extent.height;
        ++changed;
        if (x < 46 || x > 810 || y < 181 || y > 615) ++outside;
    }
    Require(changed > pixels / 6 && outside == 0, "Step affects only the clean game picture");
    view.Frame(r, std::move(original), false);
    m.report_action = Action::ReportAudioSoftlock;
    for (int symptom = 0; symptom < 3; ++symptom) {
        m.symptom = symptom;
        draw(Page::ReportReview, 0, Menu::symptoms[symptom]);
    }
    m.symptom = 0;
    m.replay_ready = true;
    m.attached_frames = 48640;
    draw(Page::ReportReview, 4, "quick_audio_review");
    m.report = {};
    m.report.state = platform::tester::UploadState::Done;
    m.report.report_id = "sample-audio-receipt";
    m.report.attachment_count = 1;
    m.report.paused_only = m.report.paused_fallback = m.report.audio_attached = true;
    draw(Page::Delivery, 0, "quick_audio_receipt");
    m.attached_frames = 0;
    m.report_action = Action::ReportFlicker;
    m.Change(Page::ReportReview, 4);
    m.time += 1500;
    m.loop_paused = true;
    std::vector<ui::UiBitmap> frames(Menu::kFlickerFrames);
    for (unsigned i = 0; i < frames.size(); ++i) frames[i] = picture(20 + i * 40);
    Require(view.InstallLoop(r, std::move(frames)), "load all six review pictures");
    std::array<uint8_t, Menu::kFlickerFrames> colors{};
    const size_t center = 4 * (extent.width * size_t(extent.height / 2) + extent.width / 4);
    for (unsigned i = 0; i <= colors.size(); ++i) {
        m.loop_base = i % colors.size();
        view.Draw(r, m, storage);
        surface.Draw(r, "quick_flicker_" + std::to_string(i));
        if (i == colors.size()) Require(data[center] == colors[0], "loop returns to the first frame");
        else {
            Require(std::find(colors.begin(), colors.begin() + i, data[center]) == colors.begin() + i,
                    "each frame of the loop shows its own picture");
            colors[i] = data[center];
        }
    }
    // Exercise > 8 frame Flicker slider and ping-pong loop scrubber (24 frames).
    m.flicker_frames = 24;
    std::vector<ui::UiBitmap> long_frames(24);
    for (unsigned i = 0; i < long_frames.size(); ++i) long_frames[i] = picture(uint8_t(10 + i * 9));
    Require(view.InstallLoop(r, std::move(long_frames)), "load 24-frame flicker loop");
    m.loop_base = 0;
    view.Draw(r, m, storage);
    const uint8_t first_long_px = data[center];
    m.loop_base = 23;
    view.Draw(r, m, storage);
    surface.Draw(r, "quick_flicker_24");
    Require(data[center] != first_long_px, "24-frame loop updates active frame via ping-pong texture");
    m.loop_paused = m.replay_ready = false;
    m.loop_base = 0;
    m.flicker_frames = 36;
    draw(Page::ReportReview, 0, "quick_flicker_slider");
    m.flicker_frames = Menu::kFlickerFrames;
    draw(Page::ReportReview, 3, "quick_consent");
    m.report_note = u"تظهر الصورة للحظة بعد القفز في المنطقة الثانية مع الأصدقاء 123 · Test";
    Require(r.HasGlyphs(ui::KeyboardUtf8(m.report_note).c_str()), "native tester note has shaped glyphs");
    draw(Page::ReportReview, 2, "quick_note_rtl");
    m.report_note.clear();
#endif
    draw(Page::Map, 1, "quick_map");
    const auto timer_row = draw(Page::Tools, 6, "quick_timer");
    const auto pace_row = draw(Page::Tools, 7, "quick_pace");
    Require(pace_row != timer_row, "target frame rate row with its benchmark note");
    m.pace = Pace::Fps120;
    Require(draw(Page::Tools, 7, "quick_pace_120") != pace_row, "the chosen target frame rate is shown");
    m.pace = Pace::Game;
    if (!surface.output.empty()) {
        draw(Page::Tools, 0, "quick_tools");
        draw(Page::Motion, 1, "quick_motion");
        draw(Page::Quit, 0, "quick_quit");
        draw(Page::Confirm, 0, "quick_replace");
        draw(Page::Load, 1, "quick_load");
        draw(Page::Photo, 0, "quick_photo");
        draw(Page::Gallery, 0, "quick_gallery");
        draw(Page::Help, 0, "quick_help");
        draw(Page::Assign, 1, "quick_assign");
        m.earned = 3;
        m.prefs.model = 1;
        m.prefs.finish[1] = 6;
        draw(Page::Map, 7, "quick_pair");
        m.earned = 6;
        m.prefs.model = 2;
        m.prefs.finish[2] = 7;
        draw(Page::Map, 14, "quick_pro");
    }
    view.Close(r);
    if (art) return;
    for (const bool bright : {false, true}) {
        ui::UiBitmap solid;
        solid.w = 1920;
        solid.h = 1080;
        solid.rgba.resize(4 * solid.w * solid.h, bright ? 255 : 0);
        for (size_t i = 3; i < solid.rgba.size(); i += 4) solid.rgba[i] = 255;
        Require(view.Open(r, std::move(solid), long_title), "open native contrast preview");
        draw(Page::Main, 0, bright ? "quick_bright" : "quick_dark");
        draw(Page::Photo, 0, bright ? "quick_photo_bright" : "quick_photo_dark");
        view.Close(r);
    }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    ui::TesterNotice notice;
    notice.Presented(1);
    auto disclosure = [&](int theme, uint64_t now, const char* name) {
        ui::TesterNotice::DrawCard(r, ui::kPalettes[theme]);
        notice.DrawContents(r, ui::kPalettes[theme], now);
        return surface.Draw(r, name);
    };
    auto first = disclosure(0, 1, "quick_notice");
    Require(first != disclosure(0, ui::TesterNotice::duration, "quick_notice_last"),
            "visible closed tester countdown");
    Require(first != disclosure(1, 1, "quick_notice_dark"), "dark tester disclosure");

    // Verify Offline Mode is completely disabled in closed tester builds.
    {
        namespace fs = std::filesystem;
        char tdir[] = "/tmp/maria-tester-nooffline-XXXXXX";
        Require(::mkdtemp(tdir) != nullptr, "tester offline check dir");
        const fs::path base(tdir);
        std::ofstream(base / "offline.mode") << "1\n";
        ui::MariachiiConfig tcfg;
        tcfg.data_root = tdir;
        Require(!ui::MariachiiConfig::OfflineModeAllowed(), "offline mode disallowed in tester build");
        Require(ui::Players::Open(tcfg) && !tcfg.offline, "existing offline.mode marker ignored in tester build");
        Require(!ui::Players::SetOffline(tcfg, true) && !tcfg.offline, "SetOffline(true) refused in tester build");
        Require(ui::Players::SetOffline(tcfg, false) && !fs::exists(base / "offline.mode"),
                "SetOffline(false) cleans stale marker");
        // First-run download notice: Circle cannot enable offline mode; Settings -> Display omits Offline Mode row.
        ui::GameLibrary empty_lib;
        ui::Menu tmenu(empty_lib, tcfg);
        tmenu.LoadImages(r);
        float tnow = 1.f;
        auto tpress = [&](int k) {
            ui::MenuInput inp{};
            inp.pressed = inp.held = ui::PadMap::masks[k];
            inp.directions = inp.pressed & 0xf0u;
            return tmenu.Step(inp, tnow += .05f);
        };
        tmenu.Draw(r, tnow += .05f);
        surface.Draw(r, "tester_download_notice");
        Require(tcfg.NeedsDownloadNotice(), "download notice shown before acceptance");
        tpress(1); // Circle must not enable offline mode
        Require(!tcfg.offline && tcfg.NeedsDownloadNotice() && !fs::exists(base / "offline.mode"),
                "Circle cannot enter offline mode in closed tester build");
        tpress(0); // Cross accepts
        Require(!tcfg.offline && tcfg.downloads_explained, "Cross accepts notice while staying online");
        // In Settings -> Display, Up from row 0 wraps to Clear Artwork.
        for (int k : {9, 13, 13, 13, 0, 12}) tpress(k);
        Require(tmenu.Current() == ui::Page::Display, "on Display settings page");
        tmenu.Draw(r, tnow += .05f);
        surface.Draw(r, "tester_display_no_offline");
        tpress(0);
        Require(tmenu.Current() == ui::Page::ClearArtwork && !tcfg.offline,
                "Display page omits Offline Mode so last row opens Clear Artwork");
        tmenu.ReleaseImages(r);
        fs::remove_all(base);
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    TestEventRules();
    if (argc == 2 && std::string_view(argv[1]) == "--quick-soak") {
        Surface surface(nullptr, true);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init Quick Menu soak");
        QuickSoak(surface, renderer);
        return 0;
    }
    if ((argc == 2 && std::string_view(argv[1]) == "--quick") ||
        ((argc == 3 || argc == 4) && std::string_view(argv[2]) == "--quick")) {
        Surface surface(argc == 2 ? nullptr : argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init Quick Menu");
        Require(ui::StandaloneSlotTest::Run(renderer), "retire the previous slot before overwriting mapped instances");
        TestQuickMenu(surface, renderer, argc == 4 ? argv[3] : nullptr);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--overlay") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init overlay preview");
        TestPerfOverlay(surface, renderer);
        std::puts("Performance overlay OK");
        return 0;
    }
    if ((argc == 3 || argc == 4) && std::string_view(argv[2]) == "--overlay-preview") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init overlay pictures");
        PreviewOverlay(surface, renderer, argc == 4 ? argv[3] : nullptr);
        std::puts("Performance overlay pictures OK");
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--keyboard") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init keyboard preview");
        TestJardin(surface, renderer);
        std::puts("Jardin keyboard OK");
        return 0;
    }
    if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--events") {
        Surface surface(argc == 4 ? argv[3] : nullptr);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init event preview");
        TestEventPack(surface, renderer, argv[2]);
        std::puts("Events OK");
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--languages") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init language preview");
        TestLocalizedTitles(surface, renderer);
        TestGameLanguagePicker(surface, renderer);
        TestInterfaceLanguages(surface, renderer);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--downloads") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init download preview");
        TestDownloads(surface, renderer);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[2]) == "--experience") {
        Surface surface(argv[1]);
        ui::UiRenderer renderer;
        Require(renderer.Init(&surface.vk), "init experience");
        TestExperience(surface, renderer);
        std::puts("Experience OK");
        return 0;
    }
    TestConfiguration();
    TestArtworkService();
    TestDiaryStorage();
    TestMusic();
    Surface surface(argc > 1 ? argv[1] : nullptr);
    ui::UiRenderer ren;
    Require(ren.Init(&surface.vk), "init UI");
    TestPerfOverlay(surface, ren);
    TestJardin(surface, ren);
    TestQuickMenu(surface, ren);
    TestDownloads(surface, ren);
    TestStudio(surface, ren);
    Require(ren.MeasureText("™", 80, true) > 0 && ren.MeasureText("é", 24) == ren.MeasureText("e", 24) &&
                ren.MeasureText("☂", 22) == ren.MeasureText("?", 22), "UTF-8 title metrics");
    TestGameDB();
    TestControlNames();
    TestPackageImages(ren);
    TestBackdrop(surface, ren);
    TestImageSelection(ren);
    TestCarousel(surface, ren);
    TestLocalizedTitles(surface, ren);
    TestMenuMotion(surface, ren);
    TestMenu(surface, ren);
    TestExperience(surface, ren);
    TestGameLanguagePicker(surface, ren);
    TestInterfaceLanguages(surface, ren);
    std::puts("Native menu OK");
    return 0;
}

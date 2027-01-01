// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/quick_transaction.h"
#include "platform/ps5/flip_observer.h"
#include "ui/quick_menu.h"
#include "ui/quick_store.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace mariachii::state;
using namespace mariachii::ui;
using namespace mariachii::ui::sol;

namespace {
void Check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "Quick Menu: %s\n", why);
        std::exit(1);
    }
}
constexpr uint32_t cross = 0x4000, back = 0x2000, down = 0x40, up = 0x10, right = 0x20, left = 0x80;
constexpr uint32_t menu = 0x100400, tools = 0x800;

bool WriteFakeSol2(const std::string& path, uint64_t title, uint64_t schema, uint64_t created, uint64_t elapsed,
                   const std::vector<uint8_t>& png, uint64_t magic = kMagicV2, uint32_t version = kFormatVersion,
                   bool bad_header_crc = false, bool bad_thumb_crc = false) {
    const std::vector<uint8_t> body{1, 2, 3, 4};
    HeaderV2 h{};
    h.magic = magic;
    h.version = version;
    h.flags = kSecRam | kSecCpu;
    h.schema = schema;
    h.identity = {title, 0xABCDEF01ull, 1ull};
    h.created = created;
    h.elapsed = elapsed;
    h.bytes = 64u;
    h.stored = body.size();
    h.png = static_cast<uint32_t>(png.size());
    h.thumbnail_crc = Crc32(png.data(), png.size()) ^ (bad_thumb_crc ? 0x12345678u : 0u);
    h.body_crc = Crc32(body.data(), body.size());
    h.header_crc = Crc32(&h, offsetof(HeaderV2, header_crc)) ^ (bad_header_crc ? 0x80000001u : 0u);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (!png.empty()) ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    ofs.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
    return ofs.good();
}

void Storage() {
    namespace fs = std::filesystem;
    char temp[] = "/tmp/mariachii-qm-test.XXXXXX";
    Check(mkdtemp(temp), "temporary profile");
    const std::string root(temp);
    fs::create_directory(root + "/usb0");
    Store store;
    Menu m;
    Check(store.Open(root, 1, m, root), "open profile");
    Check(!store.Capture({}, 100), "empty capture rejected");
    UiBitmap frame{320, 180, {}};
    frame.rgba.resize(320 * 180 * 4, 255);
    for (size_t i = 0; i < frame.rgba.size(); i += 4) {
        frame.rgba[i] = (i / 4) % 320;
        frame.rgba[i + 1] = (i / 4) / 320;
    }
    auto mono = Store::Filtered(frame, Filter::Mono);
    Check(mono.rgba[0] == mono.rgba[1] && mono.rgba[0] == mono.rgba[2], "monochrome");
    auto crop = Store::Crop(frame, {200, 1, 1});
    Check(crop.rgba[0] == 160 && crop.rgba[1] == 90 && crop.rgba.size() == frame.rgba.size(), "photo framing");
    Check(store.Capture(frame, 100) && store.Capture(crop, 100) && store.Count() == 2, "timestamp collision");
    UiBitmap image;
    Check(store.Read(0, image) && image.rgba == crop.rgba && store.Read(1, image) && image.rgba == frame.rgba,
          "lossless screenshot roundtrip");
    Check(store.Export(0) && store.Export(0), "USB export and retry");
    Check(store.Remove(1) && !store.Remove(1), "no double deletion");
    m.prefs.rumble = 80;
    m.prefs.finish[0] = 6;
    m.prefs.finish[1] = 7;
    m.prefs.touch = Touch::Mouse;
    m.prefs.custom = true;
    m.prefs.map.Assign(6, 1);
    Check(store.SavePreferences(m.prefs), "player preferences");
    Menu restored;
    Check(store.Open(root, 1, restored, root) && store.Count() == 1 && restored.prefs.map.Source(1) == 6 &&
              restored.prefs.touch == Touch::Mouse && restored.prefs.rumble == 80 &&
              restored.prefs.finish[0] == 6 && restored.prefs.finish[1] == 7,
          "saved controls and gallery");
    std::ofstream(store.Directory() + "/controls") << "Sol1 999 876 8\n";
    std::ofstream(store.Directory() + "/101.png") << "not a PNG";
    Menu bad;
    bad.profile = PadMap::Default(false);
    Check(store.Open(root, 1, bad) && !store.Read(0, image) && bad.prefs.map.target == bad.profile.target &&
              bad.prefs.rumble == 60,
          "invalid files fall back to active profile");
    fs::create_directory(root + "/player");
    Check(store.Open(root + "/player", 1, bad) && !store.Count(), "player isolation");
    Check(store.Open(root, 2, bad) && !store.Count(), "application isolation");
    fs::remove_all(root);
}

void ResumeBeforeExit() {
    namespace fs = std::filesystem;
    char path[] = "/tmp/mariachii-qm-exit.XXXXXX";
    Menu menu;
    Store store;
    Check(mkdtemp(path) && store.Open(path, 7, menu, path), "empty resume destination");
    menu.states_available = true;
    menu.prefs.quick_resume = true;
    menu.Change(Page::Quit, 1);
    struct Probe {
        Preview stored;
        int saves = 0, reads = 0;
        bool mismatch = false;
    } probe;
    mariachii::StateBackend backend{};
    backend.user = &probe;
    backend.prepare_load = [](void*, const std::string&, std::string*) { return false; };
    backend.save = [](void* ptr, const std::string& name, const Preview& preview,
                      const handoff::FileVersion& expected, std::string*) {
        if (expected != handoff::Version(name)) return false;
        auto& p = *static_cast<Probe*>(ptr);
        ++p.saves;
        p.stored = preview;
        return bool(std::ofstream(name) << "checkpoint");
    };
    backend.verify = [](void* ptr, const std::string& name, Preview& preview, std::string*) {
        auto& p = *static_cast<Probe*>(ptr);
        ++p.reads;
        preview = p.stored;
        if (p.mismatch) ++preview.game_ms;
        std::string data;
        return bool(std::ifstream(name) >> data) && data == "checkpoint";
    };
    const Preview preview{123, 456, {1, 2, 3}};
    std::string error;
    auto attempt = [&](bool truncate) {
        error.clear();
        return mariachii::SaveResumeForExit(backend, store, menu, preview, error, [] { return true; }, [&] {
            if (truncate) fs::resize_file(store.ResumePath(), 3);
        });
    };
    Check(!attempt(true) && !error.empty() && probe.reads == 1, "short read keeps the guest alive");
    Check(!attempt(false) && probe.saves == 1, "retry cannot overwrite a damaged resume");
    fs::remove(store.ResumePath());
    probe.mismatch = true;
    Check(!attempt(false) && probe.reads == 2, "reject changed resume timestamp after successful read");
    fs::remove(store.ResumePath());
    probe.mismatch = false;
    Check(attempt(false) && probe.reads == 3, "first resume verified before exit");
    Check(!attempt(false) && probe.saves == 3, "stale empty-slot view cannot overwrite a good resume");
    // Older preferences (e.g. after running out of disk space) can coexist
    // with a complete resume. Offer it before starting a new session.
    menu.prefs.quick_resume = false;
    menu.resume = {123, 456};
    menu.Open(1000, 0, true);
    const bool offered = menu.page == Page::Continue && !menu.QuickResume();

    const auto target = store.SlotPath(0);
    Check(WriteFakeSol2(target, 7, 42, 102, 5, {}) && store.SyncSlots(menu, 7, 42) &&
          menu.slots[0].Used(), "prepare numbered load");
    menu.Change(Page::Confirm, 1);
    menu.confirm = Action::Load;
    backend.prepare_load = [](void*, const std::string&, std::string*) { return true; };
    auto stage = [&](bool replace) {
        error.clear();
        return mariachii::StageQuickRestore(backend, store, menu, Action::Load, error,
            [] { return true; }, [&](const char*, float, float) {
                if (replace) fs::resize_file(target, 2);
            });
    };
    menu.slot = -2;
    Check(!stage(false) && !error.empty() && !fs::exists(store.PendingPath()),
          "an invalid slot cannot start a restore");
    menu.slot = 0;
    Check(!stage(true) && !error.empty() && !fs::exists(store.PendingPath()),
          "reject a numbered state that changed after verification");
    Check(WriteFakeSol2(target, 7, 42, 103, 6, {}) && store.SyncSlots(menu, 7, 42) && stage(false) &&
          probe.saves == 3 && probe.reads == 3 && !fs::exists(store.Directory() + "/undo.sol") &&
          !fs::exists(store.Directory() + "/pre_load.sol"), "restore directly without saving the current session");
    std::ifstream request(store.PendingPath(), std::ios::binary);
    const std::string record{std::istreambuf_iterator<char>(request), std::istreambuf_iterator<char>()};
    Check(record == "SolLoad3\n" + handoff::Version(target).Key() + target,
          "pending request binds only the selected state");
    Check(offered, "preserve access to an existing resume when new automatic saves are off");
    fs::remove_all(path);
}

void Sol2SlotsAndPending() {
    namespace fs = std::filesystem;
    char temp[] = "/tmp/mariachii-qm-sol2.XXXXXX";
    Check(mkdtemp(temp), "temporary sol2 profile");
    const std::string root(temp);
    constexpr uint64_t kTitle = 0x010000000000BEEFull;
    constexpr uint64_t kSchema = 0x9988776655443322ull;

    Store store;
    Menu m;
    Check(store.Open(root, kTitle, m, root), "open sol2 store");

    UiBitmap big_frame{640, 360, {}};
    big_frame.rgba.resize(640u * 360u * 4u, 255u);
    for (size_t i = 0; i < big_frame.rgba.size(); i += 4) {
        big_frame.rgba[i] = static_cast<uint8_t>((i / 4) % 256);
        big_frame.rgba[i + 1] = 80;
        big_frame.rgba[i + 2] = 160;
    }
    std::vector<uint8_t> thumb_png;
    Check(Store::PrepareThumbnail(big_frame, thumb_png) && !thumb_png.empty() &&
              thumb_png.size() <= kMaxPreviewBytes,
          "prepare 320x180 PNG thumbnail");

    // Slot 0 with PNG thumbnail, Slot 1 with empty thumbnail (h.png == 0), and Quick Resume.
    Check(WriteFakeSol2(store.SlotPath(0), kTitle, kSchema, 10001, 500, thumb_png), "write slot 0");
    Check(WriteFakeSol2(store.SlotPath(1), kTitle, kSchema, 10002, 750, {}), "write slot 1 empty thumb");
    Check(WriteFakeSol2(store.ResumePath(), kTitle, kSchema, 10003, 900, thumb_png), "write resume");
    const auto old = store.Directory() + "/undo.sol";
    const auto scratch = store.Directory() + "/pre_load.sol";
    Check(WriteFakeSol2(old, kTitle, kSchema, 10004, 1200, thumb_png) &&
          WriteFakeSol2(scratch, kTitle, kSchema, 10005, 1800, {}), "write unsupported legacy states");
    const auto old_version = handoff::Version(old), scratch_version = handoff::Version(scratch);

    // Slot 2..5 + invalid cases rejected cleanly:
    // Slot 2: SOLSTAT1 magic, Slot 3: version != 2, Slot 4: wrong title, Slot 5: wrong schema.
    Check(WriteFakeSol2(store.SlotPath(2), kTitle, kSchema, 10005, 100, {}, 0x31544154534c4f53ull),
          "write legacy slot 2");
    Check(WriteFakeSol2(store.SlotPath(3), kTitle, kSchema, 10006, 100, {}, kMagicV2, 1u),
          "write wrong version slot 3");
    Check(WriteFakeSol2(store.SlotPath(4), kTitle + 1u, kSchema, 10007, 100, {}), "write wrong title slot 4");
    Check(WriteFakeSol2(store.SlotPath(5), kTitle, kSchema ^ 1ull, 10008, 100, {}), "write wrong schema slot 5");

    Check(store.SyncSlots(m, kTitle, kSchema), "sync slots");
    Check(m.slots[0].Used() && m.slots[0].created == 10001 && m.slots[0].game_ms == 500, "slot 0 metadata");
    Check(m.slots[1].Used() && m.slots[1].created == 10002 && m.slots[1].game_ms == 750, "slot 1 metadata");
    Check(!m.slots[2].Used(), "reject SOLSTAT1 magic");
    Check(!m.slots[3].Used(), "reject version != 2");
    Check(!m.slots[4].Used(), "reject wrong title");
    Check(!m.slots[5].Used(), "reject wrong schema");
    for (int i = 2; i < kSlots; ++i)
        Check(m.slots[i].Occupied() && m.slots[i].status == SlotStatus::Incompatible,
              "incompatible files remain occupied");
    Check(m.resume.Used() && m.resume.created == 10003, "resume metadata");

    UiBitmap decoded;
    Check(store.ReadSlotThumbnail(0, decoded, kTitle, kSchema) && decoded.w == 320 && decoded.h == 180,
          "read slot 0 thumbnail");
    Check(store.ReadSlotThumbnail(1, decoded, kTitle, kSchema) && decoded.rgba.empty(),
          "empty h.png == 0 thumbnail succeeds cleanly");
    Check(store.ReadSlotThumbnail(-1, decoded, kTitle, kSchema) && decoded.w == 320 && decoded.h == 180,
          "read resume thumbnail");
    Check(store.SlotPath(-2).empty() && !store.SlotUnchanged(-2) && store.SlotRevision(-2) == 0 &&
          store.SlotVersion(-2).size == -2 && !store.ReadSlotThumbnail(-2, decoded, kTitle, kSchema),
          "retired slot is never selectable");
    Check(!store.ReadSlotThumbnail(2, decoded, kTitle, kSchema), "reject SOLSTAT1 thumbnail");
    Check(!store.ReadSlotThumbnail(4, decoded, kTitle, kSchema), "reject wrong title thumbnail");

    // Bad header_crc, bad thumbnail_crc, and symlinks must be rejected.
    Check(WriteFakeSol2(store.SlotPath(2), kTitle, kSchema, 20001, 100, thumb_png, kMagicV2, kFormatVersion, true,
                        false),
          "write bad header_crc");
    Check(WriteFakeSol2(store.SlotPath(3), kTitle, kSchema, 20002, 100, thumb_png, kMagicV2, kFormatVersion, false,
                        true),
          "write bad thumbnail_crc");
    fs::remove(store.SlotPath(4));
    fs::create_symlink(store.SlotPath(0), store.SlotPath(4));

    Check(store.SyncSlots(m, kTitle, kSchema), "sync slots after tamper");
    Check(!m.slots[2].Used() && !store.ReadSlotThumbnail(2, decoded, kTitle, kSchema), "reject bad header_crc");
    Check(!m.slots[3].Used() && !store.ReadSlotThumbnail(3, decoded, kTitle, kSchema), "reject bad thumbnail_crc");
    Check(!m.slots[4].Used() && !store.ReadSlotThumbnail(4, decoded, kTitle, kSchema), "reject symlink slot");
    Check(m.slots[2].status == SlotStatus::Corrupt && m.slots[3].status == SlotStatus::Corrupt &&
              m.slots[4].status == SlotStatus::Unreadable && !store.SlotUnchanged(4),
          "damaged and unreadable files must not appear empty");

    Check(store.RemoveResume() && !fs::exists(store.ResumePath()) && store.RemoveResume(), "remove resume");
    Check(store.WritePendingLoad(store.SlotPath(0)), "write pending load");
    std::string pending;
    bool rejected = false;
    Check(!mariachii::ClaimQuickRestore(store, false, pending, rejected) && rejected && pending.empty() &&
              fs::exists(store.SlotPath(0)) && !fs::exists(store.PendingPath()) &&
              !fs::exists(store.Directory() + "/restoring"), "cold boot cannot rewind an interrupted load");
    Check(!mariachii::ClaimQuickRestore(store, false, pending, rejected) && !rejected,
          "a stale request cannot block the next clean launch");
    const auto target = store.SlotPath(0);
    const auto version = handoff::Version(target);
    std::ofstream(store.PendingPath()) << "SolLoad2\n" << scratch_version.Key() << old_version.Key()
                                       << version.Key() << target;
    Check(!mariachii::ClaimQuickRestore(store, true, pending, rejected) && rejected && pending.empty() &&
          !fs::exists(store.PendingPath()) && handoff::Version(target) == version,
          "obsolete restart record cannot authorize a load");
    Check(store.WritePendingLoad(store.SlotPath(1)), "publish a second selection");
    fs::rename(store.SlotPath(1), store.SlotPath(1) + ".old");
    Check(WriteFakeSol2(store.SlotPath(1), kTitle, kSchema, 10002, 750, {}) &&
          !mariachii::ClaimQuickRestore(store, true, pending, rejected) && rejected && pending.empty() &&
          !fs::exists(store.PendingPath()) && fs::exists(store.SlotPath(1)),
          "reject a replaced target even with matching preview metadata");
    Check(store.WritePendingLoad(target) &&
              mariachii::ClaimQuickRestore(store, true, pending, rejected) && !rejected &&
              pending == target && store.ClaimedVersion(pending) == version, "consume the explicitly requested load");
    Check(store.FinishPendingLoad(pending, true) && handoff::Version(target) == version,
          "successful load preserves the numbered state");
    Check(!store.ConsumePendingLoad(pending) && pending.empty(), "pending load consumed once");

    // ConsumePendingLoad containment & symlink rejection.
    {
        const std::string sym_target = store.Directory() + "/pending_sym.sol";
        fs::create_symlink(store.SlotPath(0), sym_target);
        const std::string bad_paths[] = {
            "/tmp/evil.sol",
            "../slot_0.sol",
            "sub/slot_0.sol",
            store.Directory() + "/../slot_0.sol",
            store.Directory() + "/sub/slot_0.sol",
            store.SlotPath(4),
            sym_target,
            old,
            scratch,
        };
        for (const auto& bad_p : bad_paths) {
            Check(!store.WritePendingLoad(bad_p) && !fs::exists(store.PendingPath()),
                  "reject unsafe handoff before publication");
            std::ofstream(store.PendingPath()) << bad_p;
            Check(!store.ConsumePendingLoad(pending) && pending.empty(), "reject unsafe pending load path");
        }
        for (const auto& retired : {old, scratch}) {
            std::ofstream(store.PendingPath()) << "SolLoad3\n" << handoff::Version(retired).Key() << retired;
            Check(!store.ConsumePendingLoad(pending, &rejected) && rejected && pending.empty() &&
                  !fs::exists(store.PendingPath()), "file identity cannot authorize a retired state");
        }
        fs::remove(sym_target);
    }

    // A stale request cannot authorize a retired state. Preserve the old files
    // and recover the separate Quick Resume once the stale request is gone.
    {
        const std::string pending_undo = store.Directory() + "/pending_undo.sol";
        const std::string pending_resume = store.Directory() + "/pending_resume.sol";
        Check(WriteFakeSol2(pending_undo, kTitle, kSchema, 30001, 100, {}), "write pending_undo.sol");
        Check(WriteFakeSol2(pending_resume, kTitle, kSchema, 30002, 100, {}), "write pending_resume.sol");
        const auto pending_version = handoff::Version(pending_undo);
        Check(!store.WritePendingLoad(pending_undo), "unsupported legacy target");
        std::ofstream(store.PendingPath()) << "SolLoad3\n" << pending_version.Key() << pending_undo;
        Store reopen;
        Menu m2;
        Check(reopen.Open(root, kTitle, m2, root), "reopen with pending_load");
        Check(fs::exists(pending_undo) && fs::exists(pending_resume), "pending_* preserved while pending_load exists");
        Check(!reopen.ConsumePendingLoad(pending, &rejected) && rejected && pending.empty(),
              "reject a retired target even in a current record");

        Store reopen_clean;
        Check(reopen_clean.Open(root, kTitle, m2, root), "reopen without pending_load");
        Check(!fs::exists(pending_resume) && m2.resume.Used() && m2.resume.created == 30002,
              "recover the previous resume name after interruption");
        m2.prefs.quick_resume = m2.states_available = true;
        {
            const auto path = reopen_clean.ResumePath();
            Check(reopen_clean.WritePendingLoad(path) && reopen_clean.ConsumePendingLoad(pending),
                  "claim single-use state");
            m2.restore_allowed = false;
            int finished = 0;
            mariachii::RestorePicture picture{29, 123};
            const auto deadline = 123 + picture.kTimeoutNs;
            Check(!picture.Stalled(deadline - 1, 29) && picture.Stalled(deadline, 29) &&
                  !picture.Stalled(deadline, 30), "only stop a restore with no new submissions");
            auto observe = [&](uint64_t accepted, uint64_t shown) {
                picture.Observe(accepted, shown);
                return mariachii::FinishAfterPicture(m2, pending, picture, [&](const std::string& selected) {
                    ++finished;
                    m2.restore_allowed = true;
                    return selected == path && reopen_clean.FinishPendingLoad(selected, true);
                });
            };
            m2.Change(Page::Tools);
            Check(observe(28, 1) && observe(29, 1) && observe(30, 0) && !m2.QuickResume() && fs::exists(path),
                  "unconfirmed handoff protects its source");
            m2.Change(Page::Quit, 1);
            Check(observe(30, 1) && !m2.QuickResume() && !finished && fs::exists(path),
                  "late picture cannot change a quit prompt or consume the prior resume");
            m2.Change(Page::Tools);
            Check(mariachii::VerifiedStep(0, 1, 29, 30, 1, false, true) && observe(30, 1) &&
                      observe(30, 1) && finished == 1 && m2.QuickResume() && !fs::exists(path),
                  "first displayed step unlocks the next resume without reopening the menu");
        }
        Check(handoff::Version(old) == old_version && handoff::Version(scratch) == scratch_version &&
              handoff::Version(pending_undo) == pending_version, "leave unsupported legacy files intact");
    }

    fs::remove_all(root);
}

void Chords() {
    Shortcuts s;
    Check(!s.Poll(100, 6, menu, 0, true, false).cycle_overlay, "wait for release");
    Check(s.Poll(190, 0, menu, 0, true, false).cycle_overlay, "short toggle");
    s.Poll(300, 6, menu, 0, true, false);
    Check(s.Poll(650, 6, menu, 0, true, false).accelerated, "hold speed");
    Check(!s.Poll(720, 0, menu, 0, true, false).cycle_overlay, "hold doesn't toggle");
    s.Poll(730, PadMap::touch, menu, 1, true, false);
    Check(s.Poll(740, menu, menu, 1, true, false).open, "touch then L1");
    Check(!s.Poll(760, menu, menu, 1, true, false).open, "once per press");
    Check(!s.Poll(780, 0, menu, 1, true, false).cycle_overlay, "menu priority");
    s.Poll(800, cross, menu, 0, true, true);
    Check(s.Poll(900, cross, menu, 0, true, false).consume == cross, "no input bleed");
    s.Poll(920, 0, menu, 0, true, false);
    Check(!s.Poll(940, cross, menu, 0, true, false).consume, "resume input");
    s.Poll(1000, 6, menu, 0, true, false);
    Check(!s.Poll(1349, 6, menu, 0, true, false).accelerated &&
              s.Poll(1349, 0, menu, 0, true, false).cycle_overlay, "349 ms is a tap");
    s.Poll(2000, 6, menu, 0, true, false);
    Check(!s.Poll(2350, 6, menu, 0, true, true).accelerated &&
              !s.Poll(2351, 0, menu, 0, true, false).cycle_overlay, "menu capture cancels a pending hold");
    // A display stall can make release the first sample past the threshold.
    for (uint64_t delta : {349u, 350u, 910u}) {
        s.Poll(3000, 6, menu, 0, true, false);
        auto up = s.Poll(3000 + delta, 0, menu, 0, true, false);
        Check(!up.accelerated && up.cycle_overlay == (delta < 350), "classify by release time after a stall");
    }
    s.Poll(4000, 6, menu, 0, false, false);
    Check(s.Poll(4360, 0, menu, 0, false, false).cycle_overlay, "overlay only when hold speed is off");
    s.Poll(5000, 6, menu, 0, true, false);
    Check(!s.Poll(4999, 6, menu, 0, true, false).accelerated, "an earlier sample cannot trigger speed");
    Check(!s.Poll(4999, 0, menu, 0, true, false).cycle_overlay, "a stale release never toggles the overlay");
}

void AllControls() {
    using mariachii::Handoff;
    using mariachii::PollHandoff;
    using mariachii::TickerDiagnosticsDue;
    Check(!TickerDiagnosticsDue(119, false) && !TickerDiagnosticsDue(120, true) &&
              !TickerDiagnosticsDue(121, true) && TickerDiagnosticsDue(240, false),
          "freeze retries cannot enter lock-taking guest diagnostics");
    int grant_calls = 0;
    auto ready = [&] { ++grant_calls; return true; };
    Check(PollHandoff(42, 43, [] { return false; }) == Handoff::Pending &&
              PollHandoff(42, 42 + 2'999'999'999ull, ready) == Handoff::Granted &&
              PollHandoff(42, 42 + 3'000'000'000ull, ready) == Handoff::Expired &&
              PollHandoff(42, 42 + 3'000'000'001ull, ready) == Handoff::Expired &&
              PollHandoff(42, 40, ready) == Handoff::Expired && grant_calls == 1,
          "late readiness never grants stale ownership");
    using mariachii::VerifiedMenuAdvance;
    using mariachii::VerifiedStep;
    for (const auto count : {1u, 6u, 60u}) {
        Check(VerifiedMenuAdvance(40, 40 + count, 22, 22, count, false, true), "offscreen menu advance");
        Check(!VerifiedMenuAdvance(40, 39 + count, 22, 22, count, false, true) &&
              !VerifiedMenuAdvance(40, 41 + count, 22, 22, count, false, true) &&
              !VerifiedMenuAdvance(40, 40 + count, 22, 23, count, false, true) &&
              !VerifiedMenuAdvance(40, 40 + count, 22, 22, count, true, true) &&
              !VerifiedMenuAdvance(40, 40 + count, 22, 22, count, false, false),
              "reject missing frames, overshoot, a visible flip, unfinished work or a stale picture");
    }
    Check(!VerifiedMenuAdvance(UINT64_MAX, 0, 22, 22, 1, false, true) &&
          !VerifiedMenuAdvance(40, 40, 22, 22, 0, false, true), "reject wrap and no progress");
    using mariachii::platform::HasGuestPicture;
    mariachii::platform::FlipObservation observed;
    observed.Publish(17, 42, HasGuestPicture(true, false));
    Check(observed.Read(17).frame == 42 && observed.Read(17).picture == 0,
          "a layout-only flip has timing but does not release a restore");
    observed.Publish(33, 43, HasGuestPicture(true, true));
    Check(observed.Read(33).picture == 43 && !observed.Read(17).picture,
          "a reused marker slot never confirms an older picture");
    observed.Publish(49, 44, HasGuestPicture(false, false));
    Check(observed.Read(49).picture == 44 && !observed.Read(0).picture, "direct swapchain picture");
    Check(VerifiedStep(41, 42, 72, 73, 42, false, true), "one displayed guest step");
    Check(!VerifiedStep(41, 43, 72, 73, 43, false, true) &&
              !VerifiedStep(41, 42, 72, 72, 42, false, true) &&
              !VerifiedStep(41, 42, 72, 73, 0, false, true) &&
              !VerifiedStep(41, 42, 72, 73, 41, false, true) &&
              !VerifiedStep(41, 42, 72, 73, 42, true, true) &&
              !VerifiedStep(41, 42, 72, 73, 42, false, false), "stale or incomplete step cannot succeed");
    Menu m;
    m.profile = m.prefs.map = PadMap::Default(false);
    m.states_available = true;
    uint64_t t = 1000;
    auto tick = [&](uint32_t held, int delta = 16, bool connected = true) {
        t += delta;
        return m.Tick(t, {.held = held, .connected = connected});
    };
    auto tap = [&](uint32_t held) {
        auto action = tick(held);
        tick(0);
        return action;
    };
    auto open = [&] {
        m.Open(t, 9000);
        Check(tick(menu | cross) == Action::None && !m.closing, "held chord cannot trigger a command");
        tick(0);
    };
    for (int i = 0; i < 100; ++i) {
        open();
        Check(m.focus == 0 && m.page == Page::Main, "repeatable entry");
        tick(down);
        Check(m.focus == 1 && m.focused == t, "first sample moves focus");
        tick(0);
        tap(up);
        tick(i % 3 == 0 ? menu : i % 3 == 1 ? cross : back);
        Check(tick(0, 189) == Action::None && tick(0, 1) == Action::Resume,
              "release ownership only after the close animation");
    }
    open();
    m.Change(Page::Main, 3);
    for (int rate = 1; rate <= 4; ++rate) {
        tap(right);
        Check(int(m.speed) == rate % 4, "rate selector");
    }
    tap(down);
    for (int mode = 1; mode <= 3; ++mode) {
        tap(cross);
        Check(int(m.prefs.touch) == mode % 3, "touch mode");
    }
    tap(down);
    tap(right);
    tap(down);
    tap(left);
    Check(m.prefs.gyro == 95 && m.prefs.rumble == 65, "independent motion sliders");
    tap(cross);
    Check(m.page == Page::Motion && tap(cross) == Action::Neutral, "neutral calibration");
    tap(down);
    for (int mode = 1; mode <= 4; ++mode) {
        tap(right);
        Check(m.prefs.shake == mode % 4, "shake binding");
    }
    tap(back);
    tap(down);
    tap(cross);
    Check(m.page == Page::Map && m.focus == 1, "mapping route");
    tap(cross);
    tap(PadMap::touch);
    Check(m.page == Page::Map && !m.prefs.custom, "escape from assignment");
    m.Change(Page::Map, 0);
    for (int model = 0; model < 3; ++model) {
        Check(m.prefs.model == model, "model selector");
        for (unsigned tier : {0u, 3u, 6u}) {
            m.earned = tier;
            const int count = 6 + int(tier) / 3;
            Check(m.FinishCount() == count && !m.Finish(), "same unlock rules as Home");
            for (int i = 0; i < count; ++i) {
                Check(m.Finish() == i, "every earned finish reachable");
                tap(tools);
            }
        }
        tap(0x400);
        m.earned = 0;
        Check(!m.Finish() && m.prefs.finish[model] == 7, "an unreadable diary cannot erase earned choices");
        tap(right);
    }
    open();
    tap(0x8000);
    Check(!m.prefs.sounds && m.dirty, "menu sounds shortcut");
    tap(0x1000);
    Check(m.page == Page::Help, "help shortcut");
    tap(back);
    tap(0x100);
    Check(m.hidden && m.page == Page::Photo && tap(0x200) == Action::Screenshot,
          "full frame and clean capture");
    tap(back);
    tap(right);
    tap(down);
    for (int i = 1; i <= 4; ++i) {
        tap(right);
        Check(int(m.photo.filter) == i % 4, "photo filter");
    }
    t += 33;
    m.Tick(t, {.right_x = .7f, .right_y = -.7f});
    Check(m.photo.zoom == 105 && m.photo.u > .5f && m.photo.v < .5f, "photo crop and pan");
    tap(down);
    tap(cross);
    Check(!m.photo.show_controls, "hide controls");
    tap(down);
    tap(cross);
    Check(m.photo.u == .5f && m.photo.v == .5f, "recenter");
    tap(back);
    m.Change(Page::Main, 8);
    Check(tap(cross) == Action::Screenshot, "main capture row");
    tap(tools);
    Check(m.page == Page::Tools && m.Count() == 9 && tap(cross) == Action::Advance, "one frame from Tools");
    m.shots = 8;
    m.Change(Page::Tools, 2);
    tap(cross);
    tap(cross);
    Check(m.page == Page::Shot && tap(cross) == Action::Export, "gallery USB export");
    m.Change(Page::Tools, 3);
    tap(cross);
    Check(m.page == Page::Motion, "motion from Tools");
    tap(back);
    Check(m.page == Page::Tools && m.focus == 3, "return to motion row");
    tap(down);
    tap(cross);
    tap(down);
    tap(cross);
    Check(!m.prefs.hold_speed && m.QuickResume(), "hold and resume switches");
    tap(down);
    for (int i = 1; i <= 4; ++i) {
        tap(right);
        Check(m.sleep == i % 4, "inactivity timer");
    }
    tap(down);
    Check(m.focus == 7 && m.pace == Pace::Game && !m.TargetFps(), "the game sets its own frame rate by default");
    m.dirty = false;
    for (unsigned fps : {30u, 60u, 120u, 0u}) {
        tap(right);
        Check(m.TargetFps() == fps, "target frame rate choices");
    }
    tap(left);
    Check(m.pace == Pace::Fps120 && m.TargetFps() == 120, "target frame rate wraps backwards");
    tap(cross);
    Check(m.pace == Pace::Game && !m.dirty, "target frame rate lasts for the session only");
    tap(down);
    tap(cross);
    Check(m.page == Page::Help, "Tools help");
    open();
    m.Change(Page::Quit, 1);
    tick(cross);
    Check(tick(cross, 900, false) == Action::None && !m.QuitProgress(), "disconnect on quit boundary");
    tick(cross);
    Check(tick(cross, 1000) == Action::None, "held confirm must be released after reconnect");
    tick(0);
    tick(cross);
    Check(tick(cross, 900) == Action::Quit, "held quit");
    m.Completed(Action::Quit, false);
    tick(0);
    Check(m.Count() == 3 && !m.focus, "failed resume save leaves play selected");
    tap(up);
    tick(cross);
    Check(tick(cross, 899) == Action::None && tick(cross, 1) == Action::QuitWithoutResume,
          "explicit second hold for exit without saving");
    m.restore_allowed = false;
    open();
    Check(m.Enabled(1) && !m.Enabled(2), "restore protection leaves save available");
    m.Change(Page::Tools);
    Check(m.Enabled(1) && !m.Enabled(5) && !m.QuickResume() && m.prefs.quick_resume,
          "no implicit profile setting changes");
}
} // namespace

int main() {
    Chords();
    AllControls();
    Storage();
    ResumeBeforeExit();
    Sol2SlotsAndPending();

    Menu m;
    uint64_t t = 1000;
    auto tick = [&](uint32_t held, int delay = 20, bool connected = true) {
        t += delay;
        Input input{held};
        input.connected = connected;
        return m.Tick(t, input);
    };
    auto tap = [&](uint32_t held) {
        auto a = tick(held);
        tick(0);
        return a;
    };

    // Disabled-state safety: states_available == false && preview_slots == false.
    Check(!m.StatesAvailable(), "states disabled by default");
    m.prefs.quick_resume = true;
    m.resume = m.slots[0] = {100, 200};
    m.Open(t, 0, true);
    Check(m.page == Page::Main && !m.QuickResume() && m.prefs.quick_resume, "ignore unavailable resume without destroying the saved preference");
    Check(!m.Enabled(1) && !m.Enabled(2), "state actions disabled even with old slots");
    tick(0);
    tap(down);
    Check(m.focus == 3, "skip disabled states");
    tap(up);
    Check(m.focus == 0, "return over disabled states");
    tap(tools);
    Check(m.Enabled(1) && !m.Enabled(5), "photo available and quick resume disabled");
    tap(down);
    Check(m.focus == 1, "photo follows frame advance");
    m.Change(Page::Tools, 4);
    tap(down);
    Check(m.focus == 6, "skip disabled quick resume");
    m.Change(Page::Save);
    Check(m.page == Page::Main, "reject direct state routes");
    m.Change(Page::Continue);
    Check(m.page == Page::Main, "reject Continue route when states disabled");

    // Enabled state transitions via runtime states_available = true (preview_slots = false).
    m = Menu{};
    m.states_available = true;
    m.prefs.quick_resume = true;
    m.resume = {100, 200};
    m.slots[0].status = SlotStatus::Incompatible;
    Check(m.Suggested() == 1, "unrecognized state is never suggested as empty");
    m.slots = {};
    Check(m.StatesAvailable() && m.QuickResume(), "states_available enables QuickResume");
    m.Open(t, 0, true);
    Check(m.page == Page::Continue && m.focus == 0, "boot opens Continue page when resume exists");
    tick(0);
    Check(tap(cross) == Action::Continue, "Continue action triggered");
    m.Completed(Action::Continue, false, "Corrupt Quick Resume");
    Check(m.problem && !m.closing && m.resume.Used() && m.Count() == 3, "failed Continue retains choices");
    Check(tick(0, 200) == Action::None && tap(cross) == Action::Continue, "retry is explicit");
    m.Completed(Action::Continue, false, "Unverified resume");
    tick(0);
    tap(up);
    Check(tap(cross) == Action::None && m.page == Page::Confirm && m.focus == 0,
          "a separate choice must confirm resume discard");
    tap(cross);
    Check(m.page == Page::Continue && m.resume.Used(), "cancel protects last resume");

    m.Open(t, 0, true);
    Check(m.page == Page::Continue, "reopen Continue");
    tick(0);
    tap(down);
    Check(m.focus == 1 && tap(cross) == Action::Fresh, "Fresh action triggered");
    m.Completed(Action::Fresh, true);
    Check(tick(0, 200) == Action::Resume && m.resume.Used(), "Fresh leaves prompt and keeps resume");
    // Starting a new session isn't consent to overwrite the earlier resume,
    // even when the previous file cannot be recognized by this build.
    for (auto status : {SlotStatus::Ready, SlotStatus::Corrupt, SlotStatus::Unreadable,
                        SlotStatus::Incompatible}) {
        m.resume = {status == SlotStatus::Ready ? 100ull : 0ull, 200, status};
        m.Open(t, 0);
        tick(0);
        m.Change(Page::Quit, 0);
        Check(m.Count() == 2 && m.focus == 0, "keep playing is the default with a retained resume");
        tap(down);
        tick(cross);
        Check(tick(cross, 899) == Action::None && tick(cross, 1) == Action::QuitWithoutResume,
              "fresh game cannot silently replace a retained resume");
        Check(m.resume.status == status && m.resume.Occupied(), "recovery source is intact");
        tick(0);
    }

    m = Menu{};
    m.preview_slots = true;
    m.Open(t, 0);
    tap(menu);
    Check(m.page == Page::Main && !m.closing, "opening chord is consumed");
    tap(up);
    tap(cross);
    tap(down);
    Check(m.page == Page::Quit && m.focus == 1, "quit confirmation");
    tick(cross);
    Check(m.Tick(t - 1, {.held = cross, .connected = true}) == Action::None && !m.QuitProgress(),
          "stale controller timestamp cannot complete the exit hold");
    Check(tick(cross, 899) == Action::None, "early quit");
    tick(0);
    Check(!m.QuitProgress(), "release cancels");
    tick(cross);
    Check(tick(cross, 990, false) == Action::None, "disconnect cancels");
    tap(cross);
    tick(cross);
    Check(tick(cross, 900) == Action::Quit, "deliberate quit");
    m.Completed(Action::Quit, false, "Could not save");
    Check(!m.focus && m.problem, "failed auto-save stays in menu");
    tick(0);
    tap(back);
    tap(down);
    tap(down);
    Check(m.focus == 1 && m.page == Page::Main, "save row");
    tap(cross);
    Check(tap(cross) == Action::Save && m.slot == 0, "save");
    m.slots[0] = {100, 1234};
    m.Completed(Action::Save, true);
    tick(0);
    tap(cross);
    Check(m.focus == 1 && m.page == Page::Save, "select empty slot");
    tap(left);
    tap(cross);
    Check(m.page == Page::Confirm && m.focus == 0, "overwrite needs consent");
    tap(cross);
    tap(back);
    tap(right);
    tap(cross);
    Check(m.page == Page::Load && tap(cross) == Action::None && m.page == Page::Confirm &&
          m.focus == 0 && m.confirm == Action::Load, "cannot rewind game saves on one press");
    tap(cross);
    Check(m.page == Page::Load && m.slots[0].Used() && m.slots[0].created == 100,
          "cancel retains the selected state");
    tap(cross);
    tap(down);
    Check(tap(cross) == Action::Load, "confirmed load");
    m.Completed(Action::Load, true);
    Check(m.page == Page::Main && m.focus == 2 && m.message.find("Undo") == std::string::npos,
          "load returns to the numbered states without offering recovery");
    tick(0);
    tap(tools);
    Check(tap(cross) == Action::Advance, "frame");
    tap(down);
    Check(m.focus == 1 && tap(cross) == Action::None && m.page == Page::Photo, "photo after load");
    tap(right);
    tap(0x8000);
    Check(m.hidden && m.photo.zoom == 105 && tap(0x200) == Action::Screenshot, "clean photo");
    tap(back);
    tap(back);
    tap(back);
    Check(m.page == Page::Main, "return");
    m.Change(Page::Main, 7);
    tap(cross);
    tap(cross);
    tap(0x8000);
    Check(m.page == Page::Map && m.prefs.map.Source(1) == 2 && m.prefs.map.Source(2) == 1, "reciprocal swap");
    tap(0x8000);
    Check(m.prefs.map.target == m.profile.target, "undo mapping");
    m.Change(Page::Main, 3);
    tap(left);
    Check(m.speed == Rate::Unlimited, "speed cycle");
    tap(down);
    tap(left);
    Check(m.prefs.touch == Touch::Mouse, "touch cycle");
    tap(down);
    tap(left);
    tap(cross);
    Check(m.prefs.rumble == 55 && m.page == Page::Motion && tap(cross) == Action::Test, "rumble");
    m.shots = 7;
    m.Change(Page::Gallery, 6);
    tap(right);
    Check(m.gallery_page == 1 && m.focus == 1, "last gallery page");
    tap(up);
    tap(cross);
    Check(m.picture == 6 && m.page == Page::Shot, "view last screenshot");
    tap(up);
    tap(cross);
    tap(down);
    Check(tap(cross) == Action::Remove, "confirm delete");
    m.shots--;
    m.Completed(Action::Remove, true);
    Check(!m.gallery_page && m.page == Page::Gallery, "return to previous page");
    tick(0);
    m.Open(t, 1234);
    tick(0);
    tap(back);
    Check(tick(0, 200) == Action::Resume, "close animation");
    std::puts("Sol Quick Menu checks passed");
}

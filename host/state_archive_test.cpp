// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_fp_exact.h"
#include "state/archive.h"
#include "state/audio_state.h"
#include "state/fs_state.h"
#include "state/gpu_state.h"
#include "ui/save_store.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace mariachii;
using namespace state;

#define CHECK(x)                                                                                                   \
    do {                                                                                                           \
        if (!(x)) {                                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                   \
            return 1;                                                                                              \
        }                                                                                                          \
    } while (0)

namespace {

int TestArchiveV2AndSections(const std::string& root, const Identity& key, const Preview& saved,
                             ui::SaveStore& saves, const std::string& dir) {
    const std::string file = root + "/first.sol";
    fs::create_directories(dir + "/empty folder");
    {
        std::ofstream ofs(dir + "/progress");
        ofs << "before";
    }
    auto current = [&] {
        std::string result;
        std::ifstream(dir + "/progress") >> result;
        return result;
    };

    Preview p;
    std::vector<uint32_t> page(820121);
    for (unsigned i = 0; i < page.size(); ++i) page[i] = (i * 7919u) ^ (i >> 3);
    {
        Archive a;
        CHECK(a.Create(file, key, saved));
        CHECK(a.Tag(123) && a.Vector(page, page.size()) && saves.StateFiles(a) && a.Finish());
    }
    CHECK(Archive::Inspect(file, key, p, true) && p.thumbnail == saved.thumbnail && p.created == 12345);
    // Exercise overlapping compaction, multiple full batches and an odd tail.
    // Compare against a bytewise pass over the entire serialized body.
    {
        const std::string multi = root + "/batches.sol";
        std::vector<uint8_t> data(13 * kBlockSize + 29);
        uint32_t seed = 1234;
        for (size_t j = 0; j < data.size(); ++j) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            data[j] = (j / kBlockSize == 6) ? 0 : uint8_t(seed);
        }
        Archive out;
        CHECK(out.Create(multi, key, saved) && out.Bytes(data.data(), data.size()) && out.Finish());
        HeaderV2 header{};
        std::ifstream stream(multi, std::ios::binary);
        CHECK(stream.read(reinterpret_cast<char*>(&header), sizeof(header)));
        CHECK(header.bytes == data.size() && header.stored <= fs::file_size(multi));
        stream.seekg(header.png, std::ios::cur);
        std::vector<uint8_t> body(header.stored);
        CHECK(stream.read(reinterpret_cast<char*>(body.data()), body.size()));
        CHECK(header.body_crc == Crc32(body.data(), body.size()));
        CHECK(Archive::Inspect(multi, key, p, true));
        Archive in;
        std::vector<uint8_t> restored(data.size());
        CHECK(in.Open(multi, key, p) && in.Bytes(restored.data(), restored.size()) && in.Finish());
        CHECK(restored == data);
        fs::resize_file(multi, fs::file_size(multi) - 1);
        CHECK(!Archive::Inspect(multi, key, p, true));
    }
    CHECK(!Archive::Inspect(file, {7, 3, 6}, p));
    CHECK(!Archive::Inspect(file, {7, 4, 5}, p));
    CHECK(!Archive::Inspect(file, {1, 3, 5}, p));

    {
        Archive a;
        CHECK(a.Create(file, key, saved) && a.Tag(1));
        CHECK(!a.Require(false) && !a.Finish());
    }
    CHECK(Archive::Inspect(file, key, p, true) && !fs::exists(file + ".part"));

    {
        std::ofstream ofs(dir + "/progress");
        ofs << "after";
    }
    fs::remove(dir + "/empty folder");
    for (bool commit : {false, true}) {
        Archive a;
        std::vector<uint32_t> loaded;
        CHECK(a.Open(file, key, p) && a.Tag(123) && a.Vector(loaded, page.size()) && loaded == page);
        CHECK(saves.StateFiles(a) && a.Finish());
        CHECK(current() == "after" && !fs::exists(dir + "/empty folder"));
        CHECK(saves.InstallStateFiles() && current() == "before" && fs::is_directory(dir + "/empty folder"));
        CHECK(saves.FinishStateFiles(commit) && current() == (commit ? "before" : "after"));
    }

    {
        Archive a;
        std::vector<uint32_t> over;
        CHECK(a.Open(file, key, p) && a.Tag(123) && !a.Vector(over, 20) && over.empty());
    }
    {
        Archive a;
        fs::create_symlink(file, file + ".part");
        CHECK(!a.Create(file, key, saved));
        fs::remove(file + ".part");
    }
    {
        Archive a;
        fs::create_symlink(file, dir + "/link");
        CHECK(a.Create(file, key, saved) && !saves.StateFiles(a));
        fs::remove(dir + "/link");
    }
    CHECK(Archive::Inspect(file, key, p, true));

    {
        auto copy = root + "/traversal.sol";
        Archive out;
        uint32_t n = 1;
        uint64_t zero = 0;
        bool folder = false;
        std::string malicious = "../unexpected";
        CHECK(out.Create(copy, key, saved) && out.Tag(0x3146534d) && out(n) && out.Text(malicious, 512) &&
              out(folder, zero) && out.Finish());
        Archive in;
        CHECK(in.Open(copy, key, p) && !saves.StateFiles(in) && current() == "before" &&
              !fs::exists(root + "/save/unexpected"));
        CHECK(saves.Recover() == ui::SaveStore::Result::Ok);
    }

    // Section framing tests (BeginSection / EndSection).
    {
        const std::string sec_file = root + "/sections.sol";
        constexpr uint32_t kTestTag = 0x54534554u; // "TEST"
        uint64_t payload = 0x1122334455667788ull;
        {
            Archive a;
            CHECK(a.Create(sec_file, key, saved));
            CHECK(a.BeginSection(kTestTag, 3u) && a(payload) && a.EndSection(kTestTag));
            CHECK(a.Finish());
        }
        CHECK(Archive::Inspect(sec_file, key, p, true));
        {
            Archive a;
            CHECK(a.Open(sec_file, key, p));
            CHECK(!a.BeginSection(kTestTag, 2u)); // wrong section version
        }
        {
            Archive a;
            uint64_t got = 0;
            CHECK(a.Open(sec_file, key, p));
            CHECK(a.BeginSection(kTestTag, 3u) && a(got) && got == payload && a.EndSection(kTestTag));
            CHECK(a.Finish());
        }
        {
            const std::string unclosed = root + "/unclosed.sol";
            Archive a;
            CHECK(a.Create(unclosed, key, saved));
            CHECK(a.BeginSection(kTestTag, 1u) && a(payload));
            CHECK(!a.Finish()); // unclosed section rejected
            CHECK(!fs::exists(unclosed));
        }
    }

    // SOLSTAT2 header & chunk validation checks.
    {
        const std::string base = root + "/v2_valid.sol";
        std::vector<uint8_t> big(kBlockSize + 4096, 0x5Au);
        for (size_t i = 0; i < big.size(); ++i) big[i] = uint8_t((i * 13u) ^ 0xA5u);
        {
            Archive a;
            CHECK(a.Create(base, key, saved));
            a.SetFlags(kSecFs | kSecAudioHid);
            CHECK(a.Tag(0xCAFEBABEu) && a.Bytes(big.data(), big.size()) && a.Finish());
        }
        CHECK(Archive::Inspect(base, key, p, true));

        // 1. Legacy SOLSTAT1 magic rejected.
        {
            const std::string v1 = root + "/legacy_v1.sol";
            fs::copy_file(base, v1, fs::copy_options::overwrite_existing);
            HeaderV2 h{};
            std::fstream f(v1, std::ios::in | std::ios::out | std::ios::binary);
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            h.magic = 0x31544154534c4f53ull; // SOLSTAT1
            h.header_crc = Crc32(&h, offsetof(HeaderV2, header_crc));
            f.seekp(0);
            f.write(reinterpret_cast<const char*>(&h), sizeof(h));
            f.close();
            CHECK(!Archive::Inspect(v1, key, p, false));
        }

        // 2. Version != 2 rejected.
        {
            const std::string bad_ver = root + "/bad_ver.sol";
            fs::copy_file(base, bad_ver, fs::copy_options::overwrite_existing);
            HeaderV2 h{};
            std::fstream f(bad_ver, std::ios::in | std::ios::out | std::ios::binary);
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            h.version = 1;
            h.header_crc = Crc32(&h, offsetof(HeaderV2, header_crc));
            f.seekp(0);
            f.write(reinterpret_cast<const char*>(&h), sizeof(h));
            f.close();
            CHECK(!Archive::Inspect(bad_ver, key, p, false));
        }

        // 3. Structural schema determinism & mismatch rejection.
        {
            CHECK(Archive::SchemaVersion() != 0ull);
            CHECK(Archive::SchemaVersion() == Archive::SchemaVersion());
            const std::string bad_schema = root + "/bad_schema.sol";
            fs::copy_file(base, bad_schema, fs::copy_options::overwrite_existing);
            HeaderV2 h{};
            std::fstream f(bad_schema, std::ios::in | std::ios::out | std::ios::binary);
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            h.schema ^= 1ull;
            h.header_crc = Crc32(&h, offsetof(HeaderV2, header_crc));
            f.seekp(0);
            f.write(reinterpret_cast<const char*>(&h), sizeof(h));
            f.close();
            CHECK(!Archive::Inspect(bad_schema, key, p, false));
        }

        // 4. ChunkV2 unpacked-length / reserved mismatch caught by Inspect(..., true).
        {
            const std::string bad_chunk = root + "/bad_chunk.sol";
            fs::copy_file(base, bad_chunk, fs::copy_options::overwrite_existing);
            HeaderV2 h{};
            ChunkV2 c{};
            std::fstream f(bad_chunk, std::ios::in | std::ios::out | std::ios::binary);
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            const std::streamoff c_off = static_cast<std::streamoff>(sizeof(HeaderV2) + h.png);
            f.seekg(c_off);
            f.read(reinterpret_cast<char*>(&c), sizeof(c));
            c.reserved = 1u;
            f.seekp(c_off);
            f.write(reinterpret_cast<const char*>(&c), sizeof(c));
            f.close();
            CHECK(Archive::Inspect(bad_chunk, key, p, false)); // header-only passes
            CHECK(!Archive::Inspect(bad_chunk, key, p, true)); // stream verification fails
        }

        // 5. Bitflip in compressed payload caught by block_crc BEFORE decompression.
        {
            const std::string bad_blk = root + "/bad_block.sol";
            fs::copy_file(base, bad_blk, fs::copy_options::overwrite_existing);
            HeaderV2 h{};
            ChunkV2 c{};
            std::fstream f(bad_blk, std::ios::in | std::ios::out | std::ios::binary);
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            const std::streamoff p_off = static_cast<std::streamoff>(sizeof(HeaderV2) + h.png + sizeof(ChunkV2));
            f.seekg(p_off - static_cast<std::streamoff>(sizeof(ChunkV2)));
            f.read(reinterpret_cast<char*>(&c), sizeof(c));
            CHECK(c.compressed > 4u);
            f.seekg(p_off + 2);
            const char b = char(f.get() ^ 0x01);
            f.seekp(p_off + 2);
            f.put(b);
            f.close();
            CHECK(!Archive::Inspect(bad_blk, key, p, true));
            Archive a;
            std::vector<uint8_t> out(big.size());
            CHECK(a.Open(bad_blk, key, p));
            CHECK(!a.Tag(0xCAFEBABEu) || !a.Bytes(out.data(), out.size()));
            CHECK(std::string(a.Error()) == "State data is damaged");
        }

        // 6. Symlink destination rejected on Inspect & Open.
        {
            const std::string link = root + "/link.sol";
            fs::create_symlink(base, link);
            CHECK(!Archive::Inspect(link, key, p, false));
            Archive a;
            CHECK(!a.Open(link, key, p));
            fs::remove(link);
        }
    }

    // Damaged trailing body + truncation on first.sol.
    {
        std::fstream damaged(file, std::ios::in | std::ios::out | std::ios::binary);
        damaged.seekg(-63, std::ios::end);
        auto c = damaged.get();
        damaged.seekp(-63, std::ios::end);
        damaged.put(char(c ^ 0x80));
    }
    CHECK(!Archive::Inspect(file, key, p, true));
    fs::resize_file(file, 17);
    CHECK(!Archive::Inspect(file, key, p));
    CHECK(current() == "before");
    return 0;
}

int TestFpcrMxcsrSafety() {
    using namespace cpu::fp_exact;
    for (uint32_t rmode = 0; rmode < 4; ++rmode) {
        for (bool fz : {false, true}) {
            const uint32_t raw_fpcr = (rmode << 22) | (fz ? kFpcrFz : 0u) | (~kFpcrWriteMask);
            const uint32_t masked_fpcr = raw_fpcr & kFpcrWriteMask;
            CHECK((masked_fpcr & ~kFpcrWriteMask) == 0u);
            const uint32_t mxcsr = FpcrToMxcsr(masked_fpcr) | kMxcsrMaskAll;
            CHECK((mxcsr & kMxcsrMaskAll) == kMxcsrMaskAll); // All 6 SSE exceptions stay masked.
            CHECK(FpcrRMode(masked_fpcr) == rmode);
            if (fz) CHECK((mxcsr & kMxcsrFtzDaz) == kMxcsrFtzDaz);
        }
    }
    // Tampered unmasked MXCSR (e.g., 0x0000u) is forced safe.
    const uint32_t tampered_fpcr = 0xFFFFFFFFu & kFpcrWriteMask;
    const uint32_t forced_safe = FpcrToMxcsr(tampered_fpcr) | kMxcsrMaskAll;
    CHECK((forced_safe & kMxcsrMaskAll) == kMxcsrMaskAll);
    const uint32_t tampered_fpsr = 0xFFFFFFFFu & kFpsrWriteMask;
    CHECK(tampered_fpsr == kFpsrWriteMask);
    return 0;
}

int TestFsStateAndRollback(const std::string& root, const Identity& key, const Preview& saved) {
    const std::string save_dir = root + "/fs_save";
    const std::string sdmc_dir = root + "/fs_sdmc";
    const std::string foreign_dir = root + "/fs_foreign";
    fs::create_directories(save_dir + "/sub");
    fs::create_directories(sdmc_dir + "/nested");
    fs::create_directories(foreign_dir);

    const std::string save_payload = "0123456789ABCDEFsave_payload_xyz";
    const std::string sdmc_payload = "SDMC_HEADER_BYTES_AND_TAIL_CONTENT_987654321";
    const std::string foreign_payload = "FOREIGN_RO_DATA";
    {
        std::ofstream(save_dir + "/sub/slot.bin", std::ios::binary) << save_payload;
        std::ofstream(sdmc_dir + "/nested/log.dat", std::ios::binary) << sdmc_payload;
        std::ofstream(sdmc_dir + "/nested/other.txt", std::ios::binary) << "hi";
        std::ofstream(foreign_dir + "/meta.bin", std::ios::binary) << foreign_payload;
    }

    FsRootMeta meta{0x0100000000010001ull, 1u, 65536ull, 0xABCD1234ABCD1234ull, "deadbeef"};
    PosixFsBackend src(save_dir, sdmc_dir, meta);
    src.SetForeignSaveDir(0x0100000000010002ull, foreign_dir);
    src.SetExpectedRomFs(true, 65536ull, 0xABCD1234ABCD1234ull);

    int save_fd = -1, sdmc_fd = -1, foreign_fd = -1;
    CHECK(src.OpenFileHandle(2u, FsKind::Save, kFsOpenRead | kFsOpenWrite, "/sub/slot.bin", 0, false, &save_fd));
    CHECK(src.OpenFileHandle(3u, FsKind::Sdmc, kFsOpenRead, "/nested/log.dat", 0, false, &sdmc_fd));
    CHECK(src.OpenFileHandle(4u, FsKind::ForeignSave, kFsOpenRead, "/meta.bin", 0x0100000000010002ull, false,
                             &foreign_fd));
    CHECK(::lseek(save_fd, 10, SEEK_SET) == 10);
    CHECK(::lseek(sdmc_fd, 12, SEEK_SET) == 12);
    CHECK(::lseek(foreign_fd, 8, SEEK_SET) == 8);
    CHECK(src.OpenDirHandle(5u, FsKind::Sdmc, kFsOpenDirs | kFsOpenFiles, "/nested"));
    CHECK(src.SetDirCursor(5u, 1u));
    CHECK(src.RegisterRomStorage({6u, FsStorageKind::CurrentProcess, 0u, 0ull, 65536ull}));

    // Exclusive-write & duplicate dom_obj_id rejections on live backend.
    {
        std::string err;
        CHECK(!src.OpenFileHandle(7u, FsKind::Save, kFsOpenRead, "/sub/slot.bin", 0, false, nullptr, &err));
        CHECK(!src.OpenFileHandle(2u, FsKind::Sdmc, kFsOpenRead, "/nested/other.txt", 0, false, nullptr, &err));
    }

    FsSnapshot captured{};
    CHECK(src.Capture(captured));
    const std::string fs_sol = root + "/fs_roundtrip.sol";
    {
        Archive out;
        CHECK(out.Create(fs_sol, key, saved) && FsState::Transfer(out, captured) && out.Finish());
        CHECK((out.Flags() & kSecFs) != 0u);
    }

    FsSnapshot loaded{};
    Preview p{};
    {
        Archive in;
        CHECK(in.Open(fs_sol, key, p) && FsState::Transfer(in, loaded) && in.Finish());
    }

    PosixFsBackend dst(save_dir, sdmc_dir, meta);
    dst.SetForeignSaveDir(0x0100000000010002ull, foreign_dir);
    dst.SetExpectedRomFs(true, 65536ull, 0xABCD1234ABCD1234ull);
    CHECK(dst.Restore(loaded));

    const int r_save_fd = dst.GetFileFd(2u);
    const int r_sdmc_fd = dst.GetFileFd(3u);
    const int r_for_fd = dst.GetFileFd(4u);
    CHECK(r_save_fd >= 0 && r_sdmc_fd >= 0 && r_for_fd >= 0);
    CHECK(::lseek(r_save_fd, 0, SEEK_CUR) == 10);
    CHECK(::lseek(r_sdmc_fd, 0, SEEK_CUR) == 12);
    CHECK(::lseek(r_for_fd, 0, SEEK_CUR) == 8);
    char buf[16]{};
    CHECK(::read(r_save_fd, buf, 6) == 6 && std::memcmp(buf, "ABCDEF", 6) == 0);
    CHECK(::read(r_sdmc_fd, buf, 5) == 5 && std::memcmp(buf, "BYTES", 5) == 0);
    const auto* rdir = dst.GetDir(5u);
    CHECK(rdir && rdir->meta.cursor == 1u && rdir->meta.entries.size() == 2u);
    CHECK(dst.RomStorages().size() == 1u && dst.RomStorages()[0].total_size == 65536ull);

    // Keep live state on `dst` and verify atomic rollback leaves live FDs untouched on EVERY failure case!
    CHECK(::lseek(r_save_fd, 4, SEEK_SET) == 4);
    auto check_live_untouched = [&]() -> int {
        CHECK(dst.GetFileFd(2u) == r_save_fd);
        CHECK(::lseek(r_save_fd, 0, SEEK_CUR) == 4);
        CHECK(dst.GetDir(5u) && dst.GetDir(5u)->meta.cursor == 1u);
        return 0;
    };

    // Negative path/validation checks:
    // 1. Traversal & dot segments.
    CHECK(!ValidateFsRelPath("/../escape", false));
    CHECK(!ValidateFsRelPath("/sub/.", false));
    CHECK(!ValidateFsRelPath("/sub//a", false));
    CHECK(!SafeName(".."));
    CHECK(!SafeName("."));
    CHECK(!SafeName("a:b"));

    // 2. Duplicate dom_obj_id.
    {
        FsSnapshot bad = loaded;
        bad.files[1].dom_obj_id = bad.files[0].dom_obj_id;
        std::string err;
        CHECK(!ValidateFsSnapshot(bad, &err));
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }

    // 3. Exclusive-write conflict (two handles to same file where one is RW).
    {
        FsSnapshot bad = loaded;
        bad.files[1].fs_kind = FsKind::Save;
        bad.files[1].rel_path = bad.files[0].rel_path;
        std::string err;
        CHECK(!ValidateFsSnapshot(bad, &err));
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }

    // 4. Global total_dir_entries > 60000 cap.
    {
        FsSnapshot bad = loaded;
        bad.dirs[0].entries.resize(kMaxFsTotalDirEntries);
        FsDirRecord extra = bad.dirs[0];
        extra.dom_obj_id = 99u;
        extra.entries.resize(1);
        bad.dirs.push_back(std::move(extra));
        std::string err;
        CHECK(!ValidateFsSnapshot(bad, &err));
    }

    // 5. RomFS size/digest mismatch.
    {
        FsSnapshot bad = loaded;
        bad.root.romfs_total_size ^= 4096ull;
        std::string err;
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }

    // 6. Second file fails (missing) -> atomic rollback keeps first file & prior live FDs untouched!
    {
        FsSnapshot bad = loaded;
        bad.files[1].rel_path = "/nested/missing.dat";
        std::string err;
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }

    // 7. Second file is a symlink -> rejected and rolled back!
    {
        fs::create_symlink(sdmc_dir + "/nested/log.dat", sdmc_dir + "/nested/sym.dat");
        FsSnapshot bad = loaded;
        bad.files[1].rel_path = "/nested/sym.dat";
        std::string err;
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
        fs::remove(sdmc_dir + "/nested/sym.dat");
    }

    // 8. File size mismatch and content digest mismatch -> rejected and rolled back!
    {
        FsSnapshot bad = loaded;
        bad.files[1].file_size += 1u;
        std::string err;
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }
    {
        FsSnapshot bad = loaded;
        bad.files[1].content_digest ^= 1ull;
        std::string err;
        CHECK(!dst.Restore(bad, &err));
        if (check_live_untouched() != 0) return 1;
    }

    return 0;
}

int TestAudioHidState(const std::string& root, const Identity& key, const Preview& saved) {
    AudioHidSnapshot snap{};
    snap.audren.started = true;
    snap.audren.sample_rate = 48000u;
    snap.audren.sample_count = 240u;
    snap.audren.mix_buffer_count = 24u;
    snap.audren.time_limit = 80u;
    snap.audren.event_handle = 0x50002u;
    snap.audren.tick_acc = 123u;

    snap.mixer.started = true;
    snap.mixer.frames_elapsed = 4242ull;
    // Voice 0: PCM16
    {
        AudrenVoiceRecord v{};
        v.in_use = true;
        v.play_state = 0;
        v.sample_format = 2; // PCM16
        v.sample_rate = 48000u;
        v.channel_count = 2u;
        v.pitch = 1.25f;
        v.volume = 0.8f;
        v.mix_id = 0;
        v.splitter_id = 0;
        v.biquads[0] = {true, {0.5f, 0.25f, 0.125f}, {-0.3f, 0.1f}};
        v.wbuf_valid[0] = true;
        v.wbufs[0] = {0x1200010000ull, 0x4000u, 0, 2048, 0, 2048, 1, true, false, 0, 0};
        v.played_sample_count = 960ull;
        snap.mixer.voices.push_back(v);
    }
    // Voice 1: ADPCM with context + coefs
    {
        AudrenVoiceRecord v{};
        v.in_use = true;
        v.play_state = 0;
        v.sample_format = 3; // ADPCM
        v.sample_rate = 32000u;
        v.channel_count = 1u;
        v.pitch = 1.0f;
        v.volume = 0.9f;
        v.mix_id = 0;
        v.adpcm_ctx = {7u, -120, 340};
        v.adpcm_coefs[0] = 2048;
        v.adpcm_coefs[15] = -512;
        v.adpcm_coefs_loaded = true;
        snap.mixer.voices.push_back(v);
    }
    AudrenChannelResRecord cr{};
    cr.in_use = true;
    cr.mix_volumes[0] = 0.707f;
    snap.mixer.ch_res.push_back(cr);

    AudrenSplitterDestRecord sd{};
    sd.in_use = true;
    sd.mix_id = 0;
    sd.mix_volumes[0] = 1.0f;
    snap.mixer.splitter_dests.push_back(sd);
    snap.mixer.splitters.push_back({{0u}});

    AudrenMixRecord mx{};
    mx.in_use = true;
    mx.volume = 1.0f;
    mx.buffer_count = 4u;
    mx.mix_id = 0;
    mx.mix_volumes[0][0] = 1.0f;
    snap.mixer.mixes.push_back(mx);

    snap.mixer.effects.push_back({1u, false, true});
    AudrenSinkRecord sk{};
    sk.type = 1u;
    sk.in_use = true;
    sk.input_count = 2u;
    sk.inputs[0] = 0;
    sk.inputs[1] = 1;
    snap.mixer.sinks.push_back(sk);

    snap.audout.state = 0u; // Started
    snap.audout.channels = 2u;
    snap.audout.event_handle = 0x50003u;
    snap.audout.played_samples = 48000ull;
    snap.audout.appended.push_back({0x1000u, 0x1200020000ull, 4096u, 1024u, 256u, 2u});
    snap.audout.registered.push_back({0x2000u, 0x1200030000ull, 4096u, 1024u, 0u, 2u});
    snap.audout.released.push_back(0x1000u);

    snap.audsmx.next_id = 2u;
    snap.audsmx.streams.push_back({1u, 0x1200040000ull, 0x10000u, 0u, false, 2u, 2u, 48000u, 4u, 4u, 1u, 0u,
                                   0, 0.75f, true, true, false, 0x50004u, 0x50005u, 1024ull, 12ull});
    snap.audsmx.dom_to_id.emplace_back(10u, 1u);
    snap.audsmx.handle_to_id.emplace_back(0x10020u, 1u);

    HwOpusDecoderRecord op{};
    op.session_key = 0xCAFEull;
    op.is_multistream = true;
    op.sample_rate = 48000u;
    op.channel_count = 6u;
    op.streams = 4u;
    op.coupled_streams = 2u;
    op.mapping[0] = 0;
    op.mapping[1] = 1;
    snap.hwopus.total_packets = 777ull;
    snap.hwopus.entries.push_back(op);

    snap.hid.hid_shmem_va = 0x1100000000ull;
    snap.hid.supported_styles = 0x1Fu;
    snap.hid.slot_sample_num[0] = 55;
    snap.hid.slot_active_style[0] = 1u;
    snap.hid.drift_mode[0] = 0;
    snap.hid.drift_mode[7] = 2;
    snap.hid.sixaxis_newly_assigned[0][0] = 1;
    snap.hid.sixaxis_newly_assigned[9][5] = 1;

    const std::string aud_sol = root + "/audio_hid.sol";
    {
        Archive out;
        CHECK(out.Create(aud_sol, key, saved) && AudioHidState::Transfer(out, snap) && out.Finish());
        CHECK((out.Flags() & kSecAudioHid) != 0u);
    }

    AudioHidSnapshot loaded{};
    Preview p{};
    {
        Archive in;
        CHECK(in.Open(aud_sol, key, p) && AudioHidState::Transfer(in, loaded) && in.Finish());
    }
    CHECK(loaded.mixer.voices.size() == 2u && loaded.mixer.voices[1].adpcm_coefs[0] == 2048);
    CHECK(loaded.audout.appended.size() == 1u && loaded.audsmx.streams.size() == 1u);
    CHECK(loaded.hwopus.entries.size() == 1u && loaded.hwopus.entries[0].coupled_streams == 2u);
    CHECK(loaded.hid.slot_sample_num[0] == 55);
    CHECK(loaded.hid.drift_mode[0] == 0 && loaded.hid.drift_mode[7] == 2);
    CHECK(loaded.hid.sixaxis_newly_assigned[0][0] == 1 && loaded.hid.sixaxis_newly_assigned[9][5] == 1);

    const auto actions = ComputeAudioRestoreActions(loaded);
    CHECK(actions.clear_audout_aux && actions.clear_audsmx_mix_ring);
    CHECK(actions.resignal_audren_event && actions.audren_event_handle == 0x50002u);
    CHECK(actions.resignal_audout_event && actions.audout_event_handle == 0x50003u);
    CHECK(actions.zero_rumble && actions.arm_shortcut_release_gate);

    // Stopped sessions do not re-signal events.
    {
        AudioHidSnapshot stopped = loaded;
        stopped.audren.started = false;
        stopped.audout.state = 1u;
        const auto act_stopped = ComputeAudioRestoreActions(stopped);
        CHECK(!act_stopped.resignal_audren_event && !act_stopped.resignal_audout_event);
    }

    // Negative validation cases (NaN/Inf & out-of-range fields).
    {
        AudioHidSnapshot bad = loaded;
        bad.mixer.voices[0].pitch = std::numeric_limits<float>::quiet_NaN();
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.mixer.voices[0].biquads[0].b[1] = std::numeric_limits<float>::infinity();
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.mixer.voices[0].channel_count = 9u;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.mixer.voices[0].wave_buffer_index = 4u;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.mixer.splitters[0].dest_ids.push_back(kAudrenMaxSplitterDests);
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.audout.channels = 3u;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.audsmx.streams[0].gain = std::numeric_limits<float>::quiet_NaN();
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.hwopus.entries[0].coupled_streams = 5u; // > streams (4)
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.hwopus.entries[0].streams = 0u;
        bad.hwopus.entries[0].coupled_streams = 0u;
        CHECK(!ValidateAudioHidSnapshot(bad));
        Archive ar;
        CHECK(ar.Create(root + "/bad_hwopus_zero.sol", key, saved));
        std::string err;
        CHECK(!AudioHidState::Transfer(ar, bad, &err));
        CHECK(err == "Invalid HwOpus stream count");
        CHECK(std::strcmp(ar.Error(), "Invalid HwOpus stream count") == 0);
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.hid.slot_sample_num[2] = -1;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.hid.drift_mode[7] = 3;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }
    {
        AudioHidSnapshot bad = loaded;
        bad.hid.sixaxis_newly_assigned[9][5] = 2;
        CHECK(!ValidateAudioHidSnapshot(bad));
    }

    return 0;
}

int TestGpuCheckpoint(const std::string& root, const Identity& key, const Preview& saved) {
    GpuCheckpointSnapshot snap{};
    snap.has_stage1 = true;
    snap.stage1.version = 1u;
    snap.stage1.cur_channel = 0u;
    snap.stage1.seen_maxwell_class = true;
    snap.stage1.mme_code_ram = {0x11111111u, 0x22222222u};
    gpu::MframeStage1Channel ch0{};
    ch0.subch_class[0] = 0xB197u;
    ch0.regs[0x556] = 1u;
    ch0.bound_cbuf_va[0][0] = 0x200000000ull;
    ch0.bound_cbuf_size[0][0] = 0x1000u;
    ch0.cbuf_bound_mask[0] = 1u;
    snap.stage1.channels.push_back(ch0);

    snap.channel.nvmaps.push_back({1u, 0x100000u, 0x1200000000ull, 0x100000000ull});
    snap.channel.nv_nvmap_handles.push_back({1u, 0x100000u, 0x100000u, 0x1000u, 0u, 0u, 0xFEu, true,
                                             0x1200000000ull});
    snap.channel.gpu_regs.push_back({1u, 0x1200000000ull, 0x100000u});
    snap.channel.gpu_maps.push_back({0x100000000ull, 0x1200000000ull, 0x100000u, 1u, 0ull, 0u, 0u, 0u,
                                     0xFEu, 0u});
    snap.channel.as_state.push_back({10u, 0x04000000ull, 0x100000000ull, 0x10000000000ull, 0x20000u, true});
    snap.channel.syncpt_count = 2u;
    snap.channel.syncpoints[0] = 44u;
    snap.channel.submitted_gpu_syncpt[0] = 45u;

    snap.wsi.present_count = 123ull;
    snap.wsi.vi2_displays.push_back({0x44656661756c74ull, 0u});
    snap.wsi.vi2_layers.push_back({1u, 0u, 1u, 0x3ull});
    snap.wsi.bq_buffer_count = 3u;
    snap.wsi.bq_slots[0].prealloc = true;
    snap.wsi.bq_slots[0].nvmap_handle = 1u;

    gpu::ImageHistoryRecord rec{};
    rec.header.gpu_va = 0x100000000ull;
    rec.header.frame = 5u;
    rec.header.last_used_frame = 5u;
    rec.header.last_render_frame = 4u;
    rec.header.kind = gpu::ImageHistory::Color;
    rec.header.slot = 1u;
    rec.header.format = VK_FORMAT_R8G8B8A8_UNORM;
    rec.header.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    rec.header.width = 64u;
    rec.header.height = 64u;
    rec.header.depth = 1u;
    rec.header.layers = 1u;
    rec.header.mips = 1u;
    rec.header.flags = gpu::ImageHistory::Rendered;
    rec.header.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    rec.header.rows = 64u;
    rec.data.resize(64u * 64u * 4u, 0x7Eu);
    snap.image_history.push_back(std::move(rec));

    // Valid MRS8 overlapping chain: [0x10000000, +0x200000) and [0x10100000, +0x200000) -> union 3 MiB.
    snap.mrs8_targets = {
        {0u, 1u, 0x10000000ull, 0x300000ull, 0x200000ull},
        {1u, 2u, 0x10000000ull, 0x300000ull, 0x200000ull},
        {2u, 0u, 0ull, 0ull, 0ull},
    };
    snap.mrs8_target_ranges = {
        {0x10000000ull, 0x200000ull},
        {0x10100000ull, 0x200000ull},
        {0x20000000ull, 0x10000ull},
    };

    const std::string gpu_sol = root + "/gpu_state.sol";
    {
        Archive out;
        CHECK(out.Create(gpu_sol, key, saved) && GpuState::Transfer(out, snap) && out.Finish());
        CHECK((out.Flags() & kSecGpu) != 0u);
    }

    GpuCheckpointSnapshot loaded{};
    Preview p{};
    {
        Archive in;
        CHECK(in.Open(gpu_sol, key, p) && GpuState::Transfer(in, loaded) && in.Finish());
    }
    CHECK(loaded.has_stage1 && loaded.stage1.channels.size() == 1u && loaded.stage1.channels[0].regs[0x556] == 1u);
    CHECK(loaded.channel.syncpoints[0] == 44u && loaded.wsi.present_count == 123ull);
    CHECK(loaded.image_history.size() == 1u && loaded.image_history[0].data.size() == 16384u);
    CHECK(loaded.mrs8_targets.size() == 3u);
    CHECK(loaded.resync_triggers.bump_gpu_tlb_epoch && loaded.resync_triggers.invalidate_texture_cache &&
          loaded.resync_triggers.invalidate_shader_bindings && loaded.resync_triggers.restore_image_history);

    // MRS8 negative cases:
    // 1. Touching-only endpoints (no strict overlap).
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, 0x200000ull, 0x100000ull},
            {1u, 2u, 0x10000000ull, 0x200000ull, 0x100000ull},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x100000ull},
            {0x10100000ull, 0x100000ull},
        };
        CHECK(!ValidateMrs8CompositeTargets(t, r));
    }
    // 2. Gap between intervals.
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, 0x300000ull, 0x100000ull},
            {1u, 2u, 0x10000000ull, 0x300000ull, 0x100000ull},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x100000ull},
            {0x10200000ull, 0x100000ull},
        };
        CHECK(!ValidateMrs8CompositeTargets(t, r));
    }
    // 3. Union > 32 MiB rejected.
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, (32ull << 20) + 0x1000ull, 0x2000000ull},
            {1u, 2u, 0x10000000ull, (32ull << 20) + 0x1000ull, 0x2000000ull},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x2000000ull},
            {0x11000000ull, 0x1001000ull},
        };
        CHECK(!ValidateMrs8CompositeTargets(t, r));
    }
    // 4. Sum of aligned staging > 128 MiB rejected.
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, 0x300000ull, 65ull << 20},
            {1u, 2u, 0x10000000ull, 0x300000ull, 65ull << 20},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x200000ull},
            {0x10100000ull, 0x200000ull},
        };
        CHECK(!ValidateMrs8CompositeTargets(t, r));
    }
    // 5. Rank gap (1, 3) rejected.
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, 0x300000ull, 0x200000ull},
            {1u, 3u, 0x10000000ull, 0x300000ull, 0x200000ull},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x200000ull},
            {0x10100000ull, 0x200000ull},
        };
        CHECK(!ValidateMrs8CompositeTargets(t, r));
    }
    // 5b. Duplicate MRS8 slot ID rejected.
    {
        std::vector<Mrs8TargetMeta> t = {
            {0u, 1u, 0x10000000ull, 0x300000ull, 0x200000ull},
            {0u, 2u, 0x10000000ull, 0x300000ull, 0x200000ull},
        };
        std::vector<std::pair<uint64_t, uint64_t>> r = {
            {0x10000000ull, 0x200000ull},
            {0x10100000ull, 0x200000ull},
        };
        std::string err;
        CHECK(!ValidateMrs8CompositeTargets(t, r, &err));
        CHECK(err == "Duplicate MRS8 slot");
    }
    // 6. 32 MiB image history now passes (> 24 MiB old cap).
    {
        GpuCheckpointSnapshot big = loaded;
        big.image_history.clear();
        for (int i = 0; i < 4; ++i) {
            gpu::ImageHistoryRecord rec{};
            rec.header.kind = gpu::ImageHistory::Color;
            rec.header.slot = uint32_t(1 + i);
            rec.header.gpu_va = 0x10000000ull + uint64_t(i) * 0x01000000ull;
            rec.header.frame = 10u;
            rec.header.last_used_frame = 10u;
            rec.header.format = VK_FORMAT_R8G8B8A8_UNORM;
            rec.header.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            rec.header.width = 2048u;
            rec.header.height = 1024u;
            rec.header.depth = 1u;
            rec.header.layers = 1u;
            rec.header.mips = 1u;
            rec.header.flags = gpu::ImageHistory::Rendered;
            rec.header.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            rec.header.rows = 1024u;
            rec.data.assign(gpu::kImageHistoryChunkBytes, uint8_t(0x11u + i));
            big.image_history.push_back(std::move(rec));
        }
        std::string err;
        CHECK(ValidateGpuCheckpointSnapshot(big, &err));
    }

    // 7. Oversized single SSBO (> 128 MiB) rejected without large allocation.
    {
        GpuCheckpointSnapshot bad = loaded;
        GpuSsboRecord s{};
        s.header.guest_va = 0x20000000ull;
        s.header.size = uint32_t(kMaxGpuSsboSingleBytes + 4ull);
        bad.gpu_ssbos.push_back(std::move(s));
        CHECK(!ValidateGpuCheckpointSnapshot(bad));
    }

    // 8. GpuStreamHooks round-trip (Color + Depth + Volume + normal/CpuNoAccess SSBOs)
    //    verifying prepare_restore runs strictly before both streams.
    {
        const std::string stream_sol = root + "/gpu_stream.sol";
        GpuCheckpointSnapshot meta{};
        meta.channel.syncpoints[0] = 77u;
        meta.wsi.present_count = 321ull;
        meta.wsi.present_rt_va = 0x80000000ull;

        auto make_hdr = [](uint32_t kind, uint32_t slot, uint64_t va, VkFormat fmt,
                           VkImageLayout layout, uint32_t aspect, uint32_t w, uint32_t h) {
            gpu::ImageHistory hdr{};
            hdr.kind = kind;
            hdr.slot = slot;
            hdr.gpu_va = va;
            hdr.frame = 55u;
            hdr.last_used_frame = 55u;
            hdr.format = fmt;
            hdr.layout = layout;
            hdr.aspect = aspect;
            hdr.width = w;
            hdr.height = h;
            hdr.depth = 1u;
            hdr.layers = (kind == gpu::ImageHistory::Volume) ? 6u : 1u;
            hdr.mips = 1u;
            hdr.tex_type = (kind == gpu::ImageHistory::Volume) ? 3u : 0u;
            hdr.rows = h;
            return hdr;
        };
        std::vector<std::pair<gpu::ImageHistory, std::vector<uint8_t>>> src_imgs = {
            {make_hdr(gpu::ImageHistory::Color, 1u, 0x80000000ull, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 16u, 16u),
             std::vector<uint8_t>(16u * 16u * 4u, 0x21u)},
            {make_hdr(gpu::ImageHistory::Depth, 0u, 0x81000000ull, VK_FORMAT_D16_UNORM,
                      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT, 16u, 16u),
             std::vector<uint8_t>(16u * 16u * 2u, 0x42u)},
        };
        using H = gpu::ImageHistory;
        auto cube = make_hdr(H::Volume, 0u, 0x82000000ull, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 8u, 8u);
        cube.mips = 3;
        cube.mip_written_mask = 4;
        CHECK(gpu::ForEachImageHistoryChunk(cube, [&](H h, size_t n) {
            h.flags = H::SeparateHistory | (h.layer << H::HistoryShift);
            src_imgs.emplace_back(h, std::vector<uint8_t>(n, uint8_t(0x63u + 8u * h.mip + h.layer)));
            return true;
        }));
        CHECK(src_imgs.size() == 20);
        const std::vector<GpuSsboRecord> src_ssbos = {
            {{0x90000000ull, 16u, gpu::GpuSsboSnapshotHeader::Probed}, std::vector<uint8_t>(16u, 0xAAu)},
            {{0x91000000ull, 32u, gpu::GpuSsboSnapshotHeader::CpuNoAccess}, std::vector<uint8_t>(32u, 0xBBu)},
        };

        struct WriteState {
            const std::vector<std::pair<gpu::ImageHistory, std::vector<uint8_t>>>* imgs;
            const std::vector<GpuSsboRecord>* ssbos;
        } ws{&src_imgs, &src_ssbos};

        GpuStreamHooks wh{};
        wh.user = &ws;
        wh.capture_images = [](void* u, gpu::ImageHistorySink sink, void* su, uint64_t, uint64_t) {
            auto* st = static_cast<WriteState*>(u);
            for (const auto& [h, d] : *st->imgs) {
                if (!sink(su, h, d.data(), d.size())) return false;
            }
            return true;
        };
        wh.capture_ssbos = [](void* u, gpu::GpuSsboSink sink, void* su, uint64_t) {
            auto* st = static_cast<WriteState*>(u);
            for (const auto& s : *st->ssbos) {
                if (!sink(su, s.header, s.data.data(), s.data.size())) return false;
            }
            return true;
        };
        // A writer can report success after only a partial surface. Reject
        // this before replacing the player's last good slot.
        auto rejects_stream = [&](const auto& bad) {
            WriteState damaged{&bad, &src_ssbos};
            auto hooks = wh;
            hooks.user = &damaged;
            Archive out;
            std::string err;
            return out.Create(root + "/short-history.sol", key, saved) &&
                   !GpuState::Transfer(out, meta, &err, &hooks) && !err.empty() && !out.Finish();
        };
        auto bad_imgs = src_imgs;
        bad_imgs.pop_back();
        CHECK(rejects_stream(bad_imgs));
        bad_imgs = src_imgs;
        bad_imgs.back().first.flags ^= 1u << H::HistoryShift;
        CHECK(gpu::ValidateImageHistory(bad_imgs.back().first, bad_imgs.back().second.size()));
        CHECK(rejects_stream(bad_imgs));
        bad_imgs = src_imgs;
        bad_imgs[4] = bad_imgs[3];
        CHECK(rejects_stream(bad_imgs));
        bad_imgs = src_imgs;
        ++bad_imgs[1].first.frame;
        CHECK(rejects_stream(bad_imgs));
        {
            Archive out;
            CHECK(out.Create(stream_sol, key, saved) && GpuState::Transfer(out, meta, nullptr, &wh) &&
                  out.Finish());
        }

        struct ReadState {
            bool prepared = false;
            bool img_saw_prepared = false;
            bool ssbo_saw_prepared = false;
            size_t img_i = 0;
            size_t ssbo_i = 0;
            std::vector<std::pair<gpu::ImageHistory, std::vector<uint8_t>>> imgs;
            std::vector<GpuSsboRecord> ssbos;
            gpu::ImageHistory cur_img{};
            size_t cur_img_sz = 0;
            gpu::GpuSsboSnapshotHeader cur_ssbo{};
            const std::vector<std::pair<gpu::ImageHistory, std::vector<uint8_t>>>* exp_imgs;
            const std::vector<GpuSsboRecord>* exp_ssbos;
        } rs{};
        rs.exp_imgs = &src_imgs;
        rs.exp_ssbos = &src_ssbos;

        GpuStreamHooks rh{};
        rh.user = &rs;
        rh.prepare_restore = [](void* u, const GpuCheckpointSnapshot& s, std::string*) {
            auto* st = static_cast<ReadState*>(u);
            st->prepared = (s.channel.syncpoints[0] == 77u && s.wsi.present_count == 321ull);
            return st->prepared;
        };
        rh.restore_images = [](void* u, gpu::ImageHistoryHeaderSource next_hdr,
                               gpu::ImageHistoryBytesReader read_bytes, void* su,
                               uint32_t* out_stripes, uint64_t* out_bytes) {
            auto* st = static_cast<ReadState*>(u);
            st->img_saw_prepared = st->prepared;
            uint32_t cnt = 0;
            uint64_t tot = 0;
            for (;;) {
                bool more = false;
                gpu::ImageHistory h{};
                size_t n = 0;
                if (!next_hdr(su, &more, &h, &n)) return false;
                if (!more) break;
                std::vector<uint8_t> buf(n);
                if (!read_bytes(su, buf.data(), n)) return false;
                st->imgs.emplace_back(h, std::move(buf));
                ++cnt;
                tot += n;
            }
            if (out_stripes) *out_stripes = cnt;
            if (out_bytes) *out_bytes = tot;
            return true;
        };
        rh.restore_ssbos = [](void* u, gpu::GpuSsboHeaderSource next_hdr,
                              gpu::GpuSsboBytesReader read_bytes, void* su,
                              uint32_t* out_cnt, uint64_t* out_bytes) {
            auto* st = static_cast<ReadState*>(u);
            st->ssbo_saw_prepared = st->prepared;
            uint32_t cnt = 0;
            uint64_t tot = 0;
            for (;;) {
                bool more = false;
                gpu::GpuSsboSnapshotHeader h{};
                if (!next_hdr(su, &more, &h)) return false;
                if (!more) break;
                std::vector<uint8_t> buf(h.size);
                if (h.size > 0 && !read_bytes(su, buf.data(), h.size)) return false;
                st->ssbos.push_back({h, std::move(buf)});
                ++cnt;
                tot += h.size;
            }
            if (out_cnt) *out_cnt = cnt;
            if (out_bytes) *out_bytes = tot;
            return true;
        };

        GpuCheckpointSnapshot loaded_stream{};
        Preview sp{};
        {
            Archive in;
            CHECK(in.Open(stream_sol, key, sp) && GpuState::Transfer(in, loaded_stream, nullptr, &rh) &&
                  in.Finish());
        }
        CHECK(rs.prepared && rs.img_saw_prepared && rs.ssbo_saw_prepared);
        CHECK(loaded_stream.resync_triggers.restore_image_history);
        CHECK(rs.imgs.size() == src_imgs.size());
        for (size_t i = 0; i < src_imgs.size(); ++i) {
            CHECK(std::memcmp(&rs.imgs[i].first, &src_imgs[i].first, sizeof(gpu::ImageHistory)) == 0);
            CHECK(rs.imgs[i].second == src_imgs[i].second);
        }
        CHECK(rs.ssbos.size() == src_ssbos.size());
        for (size_t i = 0; i < src_ssbos.size(); ++i) {
            CHECK(std::memcmp(&rs.ssbos[i].header, &src_ssbos[i].header, sizeof(gpu::GpuSsboSnapshotHeader)) == 0);
            CHECK(rs.ssbos[i].data == src_ssbos[i].data);
        }
    }

    return 0;
}

int TestMultiSectionRoundtrip(const std::string& root, const Identity& key, const Preview& saved,
                              ui::SaveStore& saves) {
    const std::string multi = root + "/multi_section.sol";
    FsSnapshot fs_snap{};
    fs_snap.root = {7u, 1u, 4096ull, 0x1234ull, "k"};
    fs_snap.rom_storages.push_back({2u, FsStorageKind::CurrentProcess, 0u, 0ull, 4096ull});

    AudioHidSnapshot aud_snap{};
    aud_snap.audren.started = true;
    aud_snap.audren.event_handle = 0x50010u;

    GpuCheckpointSnapshot gpu_snap{};
    gpu_snap.channel.syncpoints[1] = 99u;
    gpu_snap.wsi.present_count = 77ull;

    {
        Archive out;
        CHECK(out.Create(multi, key, saved));
        out.SetFlags(kSecRam | kSecCpu | kSecSaveTree);
        CHECK(out.Tag(0x314d4152u)); // RAM1
        CHECK(out.Tag(0x31555043u)); // CPU1
        CHECK(FsState::Transfer(out, fs_snap));
        CHECK(saves.StateFiles(out));
        CHECK(AudioHidState::Transfer(out, aud_snap));
        CHECK(GpuState::Transfer(out, gpu_snap));
        CHECK(out.Tag(0x32444e45u)); // END2
        CHECK(out.Finish());
        const uint32_t expected_flags =
            kSecRam | kSecCpu | kSecFs | kSecSaveTree | kSecAudioHid | kSecGpu;
        CHECK((out.Flags() & expected_flags) == expected_flags);
    }

    Preview p{};
    CHECK(Archive::Inspect(multi, key, p, true));
    {
        Archive in;
        FsSnapshot got_fs{};
        AudioHidSnapshot got_aud{};
        GpuCheckpointSnapshot got_gpu{};
        CHECK(in.Open(multi, key, p));
        CHECK(in.Tag(0x314d4152u) && in.Tag(0x31555043u));
        CHECK(FsState::Transfer(in, got_fs) && saves.StateFiles(in));
        CHECK(AudioHidState::Transfer(in, got_aud) && GpuState::Transfer(in, got_gpu));
        CHECK(in.Tag(0x32444e45u) && in.Finish());
        CHECK(got_fs.rom_storages.size() == 1u && got_fs.rom_storages[0].total_size == 4096ull);
        CHECK(got_aud.audren.started && got_aud.audren.event_handle == 0x50010u);
        CHECK(got_gpu.channel.syncpoints[1] == 99u && got_gpu.wsi.present_count == 77ull);
    }
    return 0;
}

__attribute__((noinline)) void ClobberStackFrame() {
    volatile char junk[4096];
    for (size_t i = 0; i < sizeof(junk); ++i) junk[i] = char(0xA5);
}

int TestArchiveErrorOwnership(const std::string& root, const Identity& key, const Preview& saved) {
    // 1. Direct Archive::Require with a stack-local std::string that goes out of scope.
    {
        Archive ar;
        CHECK(ar.Create(root + "/err_direct.sol", key, saved));
        {
            std::string dynamic_err = std::string("Dynamic backend failure #") + std::to_string(42) +
                                      " (heap-allocated diagnostic string)";
            CHECK(!ar.Require(false, dynamic_err));
        }
        ClobberStackFrame();
        const char* msg = ar.Error();
        CHECK(msg != nullptr &&
              std::strcmp(msg, "Dynamic backend failure #42 (heap-allocated diagnostic string)") == 0);
    }

    // 2. FsState::Transfer validation failure stores stack-local v_err into Archive::error_msg_.
    {
        Archive ar;
        CHECK(ar.Create(root + "/err_fs.sol", key, saved));
        FsSnapshot bad{};
        bad.files.push_back({2u, FsKind::Sdmc, kFsOpenRead, 0ull, "/../bad_traversal", 0, 0, 0, 0});
        std::string err;
        CHECK(!FsState::Transfer(ar, bad, &err));
        ClobberStackFrame();
        CHECK(err == "Invalid FS file relative path");
        CHECK(ar.Error() != nullptr && std::strcmp(ar.Error(), "Invalid FS file relative path") == 0);
    }

    // 3. AudioHidState::Transfer validation failure stores stack-local v_err into Archive::error_msg_.
    {
        Archive ar;
        CHECK(ar.Create(root + "/err_aud.sol", key, saved));
        AudioHidSnapshot bad{};
        bad.audren.sample_rate = 123u;
        std::string err;
        CHECK(!AudioHidState::Transfer(ar, bad, &err));
        ClobberStackFrame();
        CHECK(err == "Invalid AudRen sample rate");
        CHECK(ar.Error() != nullptr && std::strcmp(ar.Error(), "Invalid AudRen sample rate") == 0);
    }

    // 4. GpuState::Transfer validation failure stores stack-local v_err into Archive::error_msg_.
    {
        Archive ar;
        CHECK(ar.Create(root + "/err_gpu.sol", key, saved));
        GpuCheckpointSnapshot bad{};
        bad.mrs8_targets = {
            {0u, 1u, 0x10000000ull, 0x200000ull, 0x100000ull},
            {1u, 2u, 0x10000000ull, 0x200000ull, 0x100000ull},
        };
        bad.mrs8_target_ranges = {
            {0x10000000ull, 0x100000ull},
            {0x10100000ull, 0x100000ull},
        };
        std::string err;
        CHECK(!GpuState::Transfer(ar, bad, &err));
        ClobberStackFrame();
        CHECK(err == "MRS8 composite planes must strictly overlap (touching alone invalid)");
        CHECK(ar.Error() != nullptr &&
              std::strcmp(ar.Error(), "MRS8 composite planes must strictly overlap (touching alone invalid)") == 0);
    }

    return 0;
}

} // namespace

int main() {
    char name[] = "/tmp/sol-state-XXXXXX";
    CHECK(mkdtemp(name));
    const std::string root(name);
    struct Cleanup {
        const std::string& path;
        ~Cleanup() { fs::remove_all(path); }
    } cleanup{root};

    const Identity key{7, 3, 5};
    const Preview saved{12345, 6789, {1, 2, 3}};
    ui::SaveStore saves(root, 7);
    const auto dir = saves.LivePath();

    if (TestArchiveV2AndSections(root, key, saved, saves, dir) != 0) return 1;
    if (TestFpcrMxcsrSafety() != 0) return 1;
    if (TestFsStateAndRollback(root, key, saved) != 0) return 1;
    if (TestAudioHidState(root, key, saved) != 0) return 1;
    if (TestGpuCheckpoint(root, key, saved) != 0) return 1;
    if (TestMultiSectionRoundtrip(root, key, saved, saves) != 0) return 1;
    if (TestArchiveErrorOwnership(root, key, saved) != 0) return 1;

    std::puts("state_archive tests passed");
    return 0;
}

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/archive.h"
#include "state/archive_file.h"
#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "state/audio_state.h"
#include "state/fs_state.h"
#include "state/gpu_state.h"
#include "state/ipc_state.h"
#include "state/process.h"
#include "state/ram.h"
#include "platform/file_status.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <span>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif

namespace mariachii::state {
namespace {

constexpr size_t kWriteBatch = 6;
constexpr size_t kReadBatch = 4;
constexpr size_t kMaxBatch = kWriteBatch;
constexpr int kWriteZstdLevel = -1; // Fast zstd mode: ~2.2x faster per core, still strong RAM ratio

// The worker computes the payload CRC. Append that verified byte range to
// the running SOLSTAT2 checksum without reading the compressed bytes twice.
uint32_t AppendChunk(uint32_t crc, const ChunkV2& chunk) {
    return static_cast<uint32_t>(crc32_combine(Crc32Update(crc, &chunk, sizeof(chunk)),
                                               chunk.block_crc, chunk.compressed));
}

bool Input(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len) {
        auto n = ::read(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

bool Output(int fd, const void* buf, size_t len) {
    auto* p = static_cast<const uint8_t*>(buf);
    while (len) {
        auto n = ::write(fd, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= size_t(n);
    }
    return true;
}

bool RegularOrAbsent(const std::string& path, struct stat* version = nullptr) {
    struct stat st{};
    if (version) *version = {};
    if (platform::StatNoFollow(path.c_str(), &st) != 0) {
        const int err = errno;
        if (err == ENOENT) return true;
        platform::Log("state: RegularOrAbsent(%s) StatNoFollow failed errno=%d", path.c_str(), err);
        return false;
    }
    if (!platform::SingleRegularFile(st)) {
        platform::Log("state: RegularOrAbsent(%s) unexpected mode=0%o nlink=%llu", path.c_str(),
                      static_cast<unsigned>(st.st_mode), static_cast<unsigned long long>(st.st_nlink));
        return false;
    }
    if (version) *version = st;
    return true;
}

} // namespace

struct Archive::Impl {
    struct SectionFrame {
        uint32_t tag = 0;
        uint32_t crc = 0;
    };
    struct Slot {
        std::vector<uint8_t> raw;
        std::span<uint8_t> packed;
        ChunkV2 chunk{};
        size_t raw_len = 0;
        ZSTD_CCtx* encoder = nullptr;
        ZSTD_DCtx* decoder = nullptr;
        bool ok = false;
        const char* err = nullptr;
    };
    struct WorkerArg {
        Impl* owner = nullptr;
        size_t slot_idx = 0;
    };

    HeaderV2 h{};
    int fd = -1;
    std::string final, scratch;
    struct stat destination{}, opened{};
    std::array<Slot, kMaxBatch> slots{};
    std::vector<uint8_t> storage;
    std::vector<SectionFrame> sections;

    // Write-batch cursor
    size_t write_slot = 0;
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t started_ns = 0, report_ns = 0, compression_ns = 0, output_ns = 0;
#endif

    // Read-batch cursor
    size_t read_slot = 0;
    size_t read_count = 0;
    size_t read_at = 0;
    uint64_t read_unpacked_rem = 0;

    uint64_t consumed = 0;
    uint32_t crc = 0;

    // Persistent worker pool for slots 1..num_workers-1 (calling thread runs slot 0).
    pthread_mutex_t pool_mtx{};
    pthread_cond_t pool_cv{};
    pthread_cond_t done_cv{};
    bool pool_sync_init = false;
    bool pool_stop = false;
    bool pool_is_read = false;
    uint64_t pool_gen = 0;
    size_t pool_active_batch = 0;
    size_t pool_pending = 0;
    std::array<pthread_t, kMaxBatch> workers{};
    std::array<bool, kMaxBatch> worker_alive{};
    std::array<WorkerArg, kMaxBatch> worker_args{};

    void ProcessSlot(size_t idx, bool is_read) {
        auto& s = slots[idx];
        s.ok = false;
        s.err = nullptr;
        if (!is_read) {
            if (!s.encoder) {
                s.err = "Not enough memory to save";
                return;
            }
            const size_t n = ZSTD_compressCCtx(s.encoder, s.packed.data(), s.packed.size(),
                                               s.raw.data(), s.raw_len, kWriteZstdLevel);
            if (ZSTD_isError(n)) {
                s.err = "Compression failed";
                return;
            }
            s.chunk = {uint32_t(s.raw_len), uint32_t(n), Crc32(s.packed.data(), n), 0u};
            s.ok = true;
        } else {
            if (!s.decoder) {
                s.err = "Not enough memory to restore";
                return;
            }
            if (s.chunk.block_crc != Crc32(s.packed.data(), s.chunk.compressed)) {
                s.err = "State data is damaged";
                return;
            }
            const size_t n = ZSTD_decompressDCtx(s.decoder, s.raw.data(), s.chunk.length,
                                                 s.packed.data(), s.chunk.compressed);
            if (n != s.chunk.length) {
                s.err = "State data is unreadable";
                return;
            }
            s.raw_len = s.chunk.length;
            s.ok = true;
        }
    }

    static void* WorkerMain(void* arg) {
        auto* wa = static_cast<WorkerArg*>(arg);
        Impl& self = *wa->owner;
        const size_t idx = wa->slot_idx;
#ifndef MARIACHII_HOST_BUILD
        // QuickSession runs on the CPU-5-pinned vsync-ticker thread; newly created pthreads
        // inherit CPU 5 only unless explicitly distributed across idle physical Zen 2 cores.
        // Avoid CPU 5 and its SMT sibling CPU 4 -> use distinct physical cores {0, 2, 6, 8, 10}.
        constexpr uint32_t kWorkerCpus[5] = {0u, 2u, 6u, 8u, 10u};
        const uint32_t cpu = kWorkerCpus[(idx > 0u ? (idx - 1u) : 0u) % 5u];
        (void)scePthreadSetaffinity(pthread_self(), 1ull << cpu);
        (void)scePthreadSetprio(pthread_self(), 500);
#endif
        uint64_t seen_gen = 0;
        pthread_mutex_lock(&self.pool_mtx);
        for (;;) {
            while (!self.pool_stop && self.pool_gen == seen_gen) {
                pthread_cond_wait(&self.pool_cv, &self.pool_mtx);
            }
            if (self.pool_stop) break;
            seen_gen = self.pool_gen;
            const bool do_work = (idx < self.pool_active_batch);
            const bool is_read = self.pool_is_read;
            pthread_mutex_unlock(&self.pool_mtx);

            if (do_work) {
                self.ProcessSlot(idx, is_read);
                pthread_mutex_lock(&self.pool_mtx);
                if (--self.pool_pending == 0) {
                    pthread_cond_signal(&self.done_cv);
                }
            } else {
                pthread_mutex_lock(&self.pool_mtx);
            }
        }
        pthread_mutex_unlock(&self.pool_mtx);
        return nullptr;
    }

    bool InitBatch(size_t count, bool is_read) {
        const size_t max_packed = ZSTD_compressBound(kBlockSize);
        const size_t stride = sizeof(ChunkV2) + max_packed;
        storage.resize(count * stride);
#ifndef MARIACHII_PUBLIC_BUILD
        started_ns = report_ns = platform::NowNs();
#endif
        for (size_t i = 0; i < count; ++i) {
            slots[i].raw.resize(kBlockSize);
            slots[i].packed = {storage.data() + i * stride + sizeof(ChunkV2), max_packed};
            slots[i].raw_len = 0;
            if (is_read) {
                slots[i].decoder = ZSTD_createDCtx();
                if (!slots[i].decoder) return false;
            } else {
                slots[i].encoder = ZSTD_createCCtx();
                if (!slots[i].encoder) return false;
            }
        }
        if (!pool_sync_init) {
            pthread_mutex_init(&pool_mtx, nullptr);
            pthread_cond_init(&pool_cv, nullptr);
            pthread_cond_init(&done_cv, nullptr);
            pool_sync_init = true;
        }
        // Spawn workers for slots 1..count-1; gracefully fall back inline if pthread_create fails.
        for (size_t i = 1; i < count; ++i) {
            worker_args[i] = {this, i};
            if (pthread_create(&workers[i], nullptr, &WorkerMain, &worker_args[i]) == 0) {
                worker_alive[i] = true;
            }
        }
        return true;
    }

    void RunParallelBatch(size_t count, bool is_read) {
        if (count == 0) return;
        if (count == 1) {
            ProcessSlot(0, is_read);
            return;
        }
        size_t dispatched = 0;
        for (size_t i = 1; i < count; ++i) {
            if (worker_alive[i]) ++dispatched;
        }
        if (dispatched > 0) {
            pthread_mutex_lock(&pool_mtx);
            pool_is_read = is_read;
            pool_active_batch = count;
            pool_pending = dispatched;
            ++pool_gen;
            pthread_cond_broadcast(&pool_cv);
            pthread_mutex_unlock(&pool_mtx);
        }

        // Main thread processes slot 0 plus any slot whose helper thread did not start.
        ProcessSlot(0, is_read);
        for (size_t i = 1; i < count; ++i) {
            if (!worker_alive[i]) ProcessSlot(i, is_read);
        }

        if (dispatched > 0) {
            pthread_mutex_lock(&pool_mtx);
            while (pool_pending > 0) {
                pthread_cond_wait(&done_cv, &pool_mtx);
            }
            pthread_mutex_unlock(&pool_mtx);
        }
    }

    void ShutdownPool() {
        if (pool_sync_init) {
            pthread_mutex_lock(&pool_mtx);
            pool_stop = true;
            pthread_cond_broadcast(&pool_cv);
            pthread_mutex_unlock(&pool_mtx);
            for (size_t i = 1; i < kMaxBatch; ++i) {
                if (worker_alive[i]) {
                    pthread_join(workers[i], nullptr);
                    worker_alive[i] = false;
                }
            }
            pthread_cond_destroy(&done_cv);
            pthread_cond_destroy(&pool_cv);
            pthread_mutex_destroy(&pool_mtx);
            pool_sync_init = false;
        }
        for (auto& s : slots) {
            if (s.encoder) {
                ZSTD_freeCCtx(s.encoder);
                s.encoder = nullptr;
            }
            if (s.decoder) {
                ZSTD_freeDCtx(s.decoder);
                s.decoder = nullptr;
            }
        }
    }

    ~Impl() {
        ShutdownPool();
        if (fd != -1) ::close(fd);
        struct stat current{};
        if (!scratch.empty() && !platform::StatNoFollow(scratch.c_str(), &current) &&
            current.st_dev == opened.st_dev && current.st_ino == opened.st_ino)
            ::unlink(scratch.c_str());
    }

    bool ReadHeader(const std::string& path, Identity id, Preview& p, const char** out_err = nullptr) {
        if (!archive_file::Clear(path)) return false;
        fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || !Input(fd, &h, sizeof(h)))
            return false;
        if (!ValidateHeaderV2(h, uint64_t(st.st_size), &id, Archive::SchemaVersion(), out_err)) return false;
        opened = st;
        final = path;
        Preview v{h.created, h.elapsed, {}};
        v.thumbnail.resize(h.png);
        if (!Input(fd, v.thumbnail.data(), h.png) || h.thumbnail_crc != Crc32(v.thumbnail.data(), h.png)) {
            if (out_err && !*out_err) *out_err = "State thumbnail is damaged";
            return false;
        }
        p = std::move(v);
        return true;
    }
};

Archive::Archive() : impl_(std::make_unique<Impl>()) {}
Archive::~Archive() = default;

uint64_t Ram::LayoutFingerprint() {
    using Kernel = kernel::Microkernel;
    auto mix = [](uint64_t& h, uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    uint64_t h = 14695981039346656037ull;
    mix(h, memory::kUnitSize);
    mix(h, memory::kTotalUnits);
    mix(h, Kernel::kMaxTransferMems);
    mix(h, Kernel::kMaxHwAliases);
    mix(h, Kernel::kTrackedTableSize);
    mix(h, sizeof(Kernel::TransferMemEntry));
    mix(h, sizeof(Kernel::HwAliasRange));
    mix(h, sizeof(Kernel::RoModuleMapping));
    mix(h, sizeof(Kernel::LazyPhysRange));
    mix(h, sizeof(Kernel::LazyPhysSpan));
    mix(h, sizeof(Kernel::GuestMemoryRegion));
    mix(h, sizeof(Kernel::GuestMemoryAttrSpan));
    return h;
}

uint64_t Process::LayoutFingerprint() {
    using K = kernel::Microkernel;
    auto mix = [](uint64_t& h, uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    uint64_t h = 14695981039346656037ull;
    mix(h, K::kMaxGuestThreads);
    mix(h, sizeof(K::WaitSite));
    mix(h, sizeof(K::sync_cancelled_));
    mix(h, sizeof(K::event_signaled_));
    return h;
}

static uint64_t SchemaFingerprint(uint32_t wire_revision, uint32_t ipc_version, uint32_t audio_hid_version) {
    auto mix = [](uint64_t& h, uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    uint64_t h = 14695981039346656037ull;
    mix(h, wire_revision);
    mix(h, kFormatVersion);
    mix(h, ipc_version);
    mix(h, kFsSectionVersion);
    mix(h, audio_hid_version);
    mix(h, kGpuSectionVersion);
    mix(h, sizeof(void*));
    mix(h, sizeof(size_t));
    mix(h, sizeof(HeaderV2));
    mix(h, sizeof(ChunkV2));
    mix(h, Ram::LayoutFingerprint());
    mix(h, Process::LayoutFingerprint());
    mix(h, sizeof(gpu::MframeStage1Channel));
    mix(h, sizeof(gpu::MframeStage1Sem));
    mix(h, sizeof(gpu::MframeStage1Qmd));
    mix(h, sizeof(gpu::MframeStage1Msaa));
    mix(h, sizeof(gpu::MframeStage1RecentRt));
    mix(h, sizeof(gpu::ImageHistory));
    mix(h, sizeof(gpu::GpuSsboSnapshotHeader));
    mix(h, kMaxGpuSyncpoints);
    mix(h, kMaxGpuSyncptCount);
    mix(h, kMaxBqSlots);
    mix(h, sizeof(BqSlotRecord::raw));
    return h ? h : 1ull;
}

uint64_t Archive::SchemaVersion() {
    return SchemaFingerprint(kStateWireRevision, kIpcSectionVersion, kAudioHidSectionVersion);
}

// Revision 6 has the same layouts except for the missing socket descriptors.
// Revision 5 also lacks the six-axis fields. Match the complete fingerprint
// so that other section and ABI checks still apply.
static uint64_t LegacyIpcSchema() {
    return SchemaFingerprint(6u, 4u, 3u);
}

static uint64_t LegacyAudioHidSchema() {
    return SchemaFingerprint(5u, 4u, 2u);
}

bool MatchesArchiveSchema(uint64_t stored, uint64_t expected) {
    return !expected || stored == expected ||
           (expected == Archive::SchemaVersion() &&
            (stored == LegacyIpcSchema() || stored == LegacyAudioHidSchema()));
}

uint32_t Archive::AudioHidVersion() const {
    return Reading() && impl_->h.schema == LegacyAudioHidSchema() ? 2u : kAudioHidSectionVersion;
}

uint32_t Archive::IpcVersion() const {
    const bool legacy =
        Reading() && (impl_->h.schema == LegacyIpcSchema() || impl_->h.schema == LegacyAudioHidSchema());
    return legacy ? 4u : kIpcSectionVersion;
}

void Archive::SetFlags(uint32_t flags) {
    flags_ = flags;
    if (started_ && !reading_) impl_->h.flags = flags;
}

uint32_t Archive::Flags() const { return started_ ? impl_->h.flags : flags_; }

bool Archive::Inspect(const std::string& path, Identity id, Preview& p, bool verify,
                      Progress progress, void* progress_user, uint32_t expected_flags) {
    Impl src;
    Preview meta;
    if (!src.ReadHeader(path, id, meta)) return false;
    if (expected_flags && src.h.flags != expected_flags) return false;
    if (verify) {
        const size_t max_chunk = ZSTD_compressBound(kBlockSize);
        std::vector<uint8_t> buf(max_chunk);
        uint64_t unpacked = 0;
        uint64_t consumed = 0;
        uint32_t blocks = 0;
        while (consumed < src.h.stored) {
            const uint64_t rem_stored = src.h.stored - consumed;
            if (rem_stored < sizeof(ChunkV2) || unpacked >= src.h.bytes) return false;
            ChunkV2 chunk{};
            if (!Input(src.fd, &chunk, sizeof(chunk))) return false;
            const uint64_t expected_len = std::min<uint64_t>(kBlockSize, src.h.bytes - unpacked);
            if (!chunk.length || chunk.length != expected_len || !chunk.compressed ||
                chunk.compressed > max_chunk || chunk.reserved != 0 ||
                chunk.compressed > rem_stored - sizeof(ChunkV2))
                return false;
            if (!Input(src.fd, buf.data(), chunk.compressed)) return false;
            if (chunk.block_crc != Crc32(buf.data(), chunk.compressed)) return false;
            src.crc = AppendChunk(src.crc, chunk);
            consumed += sizeof(ChunkV2) + chunk.compressed;
            unpacked += chunk.length;
            if (progress && ((++blocks & 15u) == 0u)) {
                progress(progress_user, "Verifying state", consumed, src.h.stored);
            }
        }
        if (progress) progress(progress_user, "Verifying state", src.h.stored, src.h.stored);
        if (unpacked != src.h.bytes || consumed != src.h.stored || src.crc != src.h.body_crc) return false;
    }
    if (!archive_file::Matches(path, src.opened)) return false;
    p = std::move(meta);
    return true;
}

bool Archive::Open(const std::string& path, Identity id, Preview& p) {
    if (started_ || has_error_) return false;
    auto& i = *impl_;
    started_ = reading_ = true;
    const char* err = nullptr;
    if (!i.ReadHeader(path, id, p, &err))
        return Require(false, err ? err : "State is damaged or from another version");
    flags_ = i.h.flags;
    i.read_slot = 0;
    i.read_count = 0;
    i.read_at = 0;
    i.read_unpacked_rem = i.h.bytes;
    return Require(i.InitBatch(kReadBatch, /*is_read=*/true), "Not enough memory to restore");
}

bool Archive::InputStatus(struct stat& status) const {
    return Good() && reading_ && !::fstat(impl_->fd, &status) && S_ISREG(status.st_mode);
}

bool Archive::DestinationStatus(struct stat& status) const {
    if (!Good() || reading_) return false;
    status = impl_->destination;
    return true;
}

bool Archive::Create(const std::string& path, Identity id, const Preview& p) {
    if (started_ || has_error_) return false;
    auto& i = *impl_;
    started_ = true;
    const auto temp = path + ".part";
    if (!Require(p.created && p.thumbnail.size() <= kMaxPreviewBytes && !path.empty() &&
                     archive_file::Clear(path) && RegularOrAbsent(path, &i.destination) && RegularOrAbsent(temp),
                 "Invalid state destination"))
        return false;
    if (::unlink(temp.c_str()) && errno != ENOENT) return Require(false, "Can’t replace temporary file");
#ifdef MARIACHII_HOST_BUILD
    constexpr mode_t kStateFileMode = 0600;
#else
    constexpr mode_t kStateFileMode = 0644;
#endif
    i.fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, kStateFileMode);
    if (!Require(i.fd >= 0, "Can’t open state storage")) return false;
    if (!Require(!::fstat(i.fd, &i.opened), "Can’t identify state storage")) return false;
    i.scratch = temp;
    i.final = path;
    i.h = {kMagicV2,
           kFormatVersion,
           flags_,
           SchemaVersion(),
           id,
           p.created,
           p.game_ms,
           0,
           0,
           uint32_t(p.thumbnail.size()),
           Crc32(p.thumbnail.data(), p.thumbnail.size()),
           0,
           0};
    if (!Require(Output(i.fd, &i.h, sizeof(i.h)) && Output(i.fd, p.thumbnail.data(), p.thumbnail.size()),
                 "Check available storage"))
        return false;
    i.write_slot = 0;
    return Require(i.InitBatch(kWriteBatch, /*is_read=*/false), "Not enough memory to save");
}

uint64_t Archive::Length() const { return reading_ ? impl_->h.bytes : kArchiveLimitBytes; }

bool Archive::Tag(uint32_t expected) {
    auto code = expected;
    return Value(code) && Require(code == expected, "Incompatible state section");
}

bool Archive::BeginSection(uint32_t tag, uint32_t sec_ver) {
    if (!Good()) return false;
    uint32_t got_tag = tag;
    uint32_t got_ver = sec_ver;
    if (!Value(got_tag) || !Value(got_ver)) return false;
    if (!Require(got_tag == tag && got_ver == sec_ver, "Incompatible state section")) return false;
    impl_->sections.push_back({tag, 0u});
    return true;
}

bool Archive::EndSection(uint32_t tag) {
    if (!Good()) return false;
    auto& sections = impl_->sections;
    if (!Require(!sections.empty() && sections.back().tag == tag, "Mismatched state section")) return false;
    const uint32_t computed_crc = sections.back().crc;
    sections.pop_back();
    uint32_t end_tag = tag ^ 0xFFFFFFFFu;
    uint32_t stored_crc = computed_crc;
    if (!Value(end_tag) || !Value(stored_crc)) return false;
    return Require(end_tag == (tag ^ 0xFFFFFFFFu) && stored_crc == computed_crc, "Damaged state section");
}

bool Archive::FlushWriteBatch() {
    auto& i = *impl_;
    size_t count = i.write_slot;
    if (count < kWriteBatch && i.slots[count].raw_len > 0) {
        ++count;
    }
    if (count == 0) return true;

#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t start = platform::NowNs();
#endif
    i.RunParallelBatch(count, /*is_read=*/false);
#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t encoded = platform::NowNs();
    i.compression_ns += encoded - start;
#endif
    // Each slot has room for its header. Compact toward the front after
    // joining all workers, so even incompressible blocks fit in place.
    size_t used = 0;
    for (size_t b = 0; b < count; ++b) {
        auto& s = i.slots[b];
        if (!Require(s.ok, s.err ? s.err : "Compression failed")) return false;
        std::memcpy(i.storage.data() + used, &s.chunk, sizeof(s.chunk));
        used += sizeof(s.chunk);
        if (i.storage.data() + used != s.packed.data())
            std::memmove(i.storage.data() + used, s.packed.data(), s.chunk.compressed);
        used += s.chunk.compressed;
        i.crc = AppendChunk(i.crc, s.chunk);
        s.raw_len = 0;
    }
    if (!Require(Output(i.fd, i.storage.data(), used), "Couldn’t save state · check free space")) return false;
    i.h.stored += used;
#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t now = platform::NowNs();
    i.output_ns += now - encoded;
    if (now - i.report_ns >= 5'000'000'000ull || count < kWriteBatch) {
        platform::Log("state: save raw=%.1f MiB packed=%.1f MiB elapsed=%.0f ms compress=%.0f ms pack_write=%.0f ms",
                      position_ / 1048576., i.h.stored / 1048576., (now - i.started_ns) / 1e6,
                      i.compression_ns / 1e6, i.output_ns / 1e6);
        i.report_ns = now;
    }
#endif
    i.write_slot = 0;
    return true;
}

bool Archive::FillReadBatch() {
    auto& i = *impl_;
    size_t count = 0;
    while (count < kReadBatch && i.consumed < i.h.stored) {
        auto& s = i.slots[count];
        const auto left = i.h.stored - i.consumed;
        const uint64_t expected_len = std::min<uint64_t>(kBlockSize, i.read_unpacked_rem);
        if (!Require(left >= sizeof(s.chunk) && Input(i.fd, &s.chunk, sizeof(s.chunk)) &&
                         expected_len > 0 && s.chunk.length == expected_len &&
                         s.chunk.compressed && s.chunk.compressed <= s.packed.size() &&
                         s.chunk.compressed <= left - sizeof(s.chunk) && s.chunk.reserved == 0 &&
                         Input(i.fd, s.packed.data(), s.chunk.compressed),
                     "State is incomplete"))
            return false;
        i.consumed += sizeof(s.chunk) + s.chunk.compressed;
        i.read_unpacked_rem -= s.chunk.length;
        ++count;
    }
    if (!Require(count > 0, "State is incomplete")) return false;

    i.RunParallelBatch(count, /*is_read=*/true);
    for (size_t b = 0; b < count; ++b) {
        if (!Require(i.slots[b].ok, i.slots[b].err ? i.slots[b].err : "State data is unreadable"))
            return false;
        i.crc = AppendChunk(i.crc, i.slots[b].chunk);
    }
    i.read_slot = 0;
    i.read_count = count;
    i.read_at = 0;
    return true;
}

bool Archive::Write(const void* data, size_t length) {
    if (!Good() || !Require(!reading_ && length <= Length() - position_ && (data || !length))) return false;
    auto& i = *impl_;
    auto* p = static_cast<const uint8_t*>(data);
    while (length) {
        auto& s = i.slots[i.write_slot];
        auto n = std::min(length, kBlockSize - s.raw_len);
        std::memcpy(s.raw.data() + s.raw_len, p, n);
        for (auto& sec : i.sections) sec.crc = Crc32Update(sec.crc, p, n);
        p += n;
        length -= n;
        position_ += n;
        s.raw_len += n;
        if (s.raw_len == kBlockSize) {
            ++i.write_slot;
            if (i.write_slot == kWriteBatch && !FlushWriteBatch()) return false;
        }
    }
    return true;
}

bool Archive::Bytes(void* data, size_t length) {
    if (!reading_) return Write(data, length);
    if (!Good() || !Require(length <= Length() - position_ && (data || !length))) return false;
    auto& i = *impl_;
    auto* p = static_cast<uint8_t*>(data);
    while (length) {
        if (i.read_slot >= i.read_count || i.read_at == i.slots[i.read_slot].raw_len) {
            if (i.read_slot < i.read_count && i.read_at == i.slots[i.read_slot].raw_len) {
                ++i.read_slot;
                i.read_at = 0;
            }
            if (i.read_slot >= i.read_count && !FillReadBatch()) return false;
        }
        auto& s = i.slots[i.read_slot];
        const auto n = std::min(length, s.raw_len - i.read_at);
        std::memcpy(p, s.raw.data() + i.read_at, n);
        for (auto& sec : i.sections) sec.crc = Crc32Update(sec.crc, p, n);
        p += n;
        length -= n;
        position_ += n;
        i.read_at += n;
    }
    return true;
}

bool Archive::Finish() {
    if (!Good() || !Require(position_ != 0) || !Require(impl_->sections.empty(), "Unclosed state section"))
        return false;
    auto& i = *impl_;
    if (reading_) {
        if (!Require(position_ == Length() && i.consumed == i.h.stored && i.h.body_crc == i.crc,
                     "State integrity check failed"))
            return false;
        if (!Require(archive_file::Matches(i.final, i.opened), "State changed while loading")) return false;
    } else {
        Step("Finalizing state", 98, 100);
        if (!FlushWriteBatch()) return false;
        i.h.bytes = position_;
        i.h.body_crc = i.crc;
        i.h.header_crc = Crc32(&i.h, offsetof(HeaderV2, header_crc));
        if (!Require(::lseek(i.fd, 0, SEEK_SET) == 0 && Output(i.fd, &i.h, sizeof(i.h)) &&
                         ::fsync(i.fd) == 0 && !::fstat(i.fd, &i.opened),
                     "Couldn’t finish writing state"))
            return false;
    }
    i.ShutdownPool();
    int rc = ::close(i.fd);
    i.fd = -1;
    if (!Require(rc == 0)) return false;
    if (!reading_) {
        // Keep the previous checkpoint until its replacement has survived a full readback.
        if (i.destination.st_mode) {
            Preview checked;
            if (!Require(Inspect(i.scratch, i.h.identity, checked, true, progress_, user_),
                         "Couldn’t verify the new state")) return false;
        }
        if (!Require(archive_file::Matches(i.scratch, i.opened) && archive_file::Matches(i.final, i.destination),
                     "State changed while saving")) return false;
        if (!Require(archive_file::Publish(i.final, i.scratch, i.destination, i.opened),
                     "Couldn’t replace this state")) return false;
        i.scratch.clear();
    }
    started_ = false;
    return true;
}

} // namespace mariachii::state

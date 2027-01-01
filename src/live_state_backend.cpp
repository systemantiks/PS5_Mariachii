// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/live_state_backend.h"

#include "gpu/stage1_front.h"
#include "kernel/ipc_hle.h"
#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"
#include "state/fs_state.h"

#include <sys/stat.h>
#include <unistd.h>

namespace mariachii {

class LiveStateSession::LiveIpcBackend final : public state::IpcBackend {
public:
    LiveIpcBackend(kernel::IpcHle& ipc, bool has_gpu) : ipc_(ipc), has_gpu_(has_gpu) {}
    bool Capture(state::IpcSnapshot& out, std::string* err) override {
        return ipc_.CaptureIpcSnapshot(out, err) && CheckVideoSyncpoints(out, err);
    }
    bool Restore(const state::IpcSnapshot& snap, std::string* err) override {
        return CheckVideoSyncpoints(snap, err) && ipc_.RestoreIpcSnapshot(snap, err);
    }

private:
    bool CheckVideoSyncpoints(const state::IpcSnapshot& snap, std::string* err) const {
        // Release and completion fences refer to counters stored in the GPU section.
        if (has_gpu_ || snap.decoders.empty()) return true;
        if (err) *err = "Video playback requires graphics state";
        return false;
    }
    kernel::IpcHle& ipc_;
    bool has_gpu_;
};

class LiveStateSession::LiveFsBackend final : public state::FsBackend {
public:
    explicit LiveFsBackend(kernel::IpcHle& ipc) : ipc_(ipc) {}
    bool Capture(state::FsSnapshot& out, std::string* err) override {
        return ipc_.CaptureFsSnapshot(out, err);
    }
    bool Restore(const state::FsSnapshot& snap, std::string* err) override {
        return ipc_.RestoreFsSnapshot(snap, err);
    }

private:
    kernel::IpcHle& ipc_;
};

class LiveStateSession::LiveAudioHidBackend final : public state::AudioHidBackend {
public:
    explicit LiveAudioHidBackend(kernel::IpcHle& ipc) : ipc_(ipc) {}
    bool Capture(state::AudioHidSnapshot& out, std::string* err) override {
        return ipc_.CaptureAudioHidSnapshot(out, err);
    }
    bool Restore(const state::AudioHidSnapshot& snap, std::string* err) override {
        return ipc_.RestoreAudioHidSnapshot(snap, err);
    }

private:
    kernel::IpcHle& ipc_;
};

class LiveStateSession::LiveGpuBackend final : public state::GpuBackend {
public:
    explicit LiveGpuBackend(kernel::IpcHle& ipc) : ipc_(ipc) {}
    bool Capture(state::GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                 gpu::Stage1FrontEnd* stage1, std::string* err) override {
        return ipc_.CaptureGpuSnapshot(out, recorder, stage1, err);
    }
    bool Restore(const state::GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                 gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                 std::string* err) override {
        return ipc_.RestoreGpuSnapshot(snap, recorder, stage1, out_triggers, err);
    }
    bool TransferStream(state::Archive& ar, gpu::ParallelRecorder* recorder,
                        gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                        std::string* err) override {
        return ipc_.TransferGpuStream(ar, recorder, stage1, out_triggers, err);
    }

private:
    kernel::IpcHle& ipc_;
};

namespace {

bool SaveTreeTransferCb(void* user, state::Archive& ar) {
    auto* store = static_cast<ui::SaveStore*>(user);
    return store != nullptr && store->StateFiles(ar);
}

} // namespace

LiveStateSession::LiveStateSession() = default;
LiveStateSession::~LiveStateSession() = default;

bool LiveStateSession::Init(memory::GuestMemory& mem, kernel::Microkernel& kernel,
                            cpu::CpuState& main_state, gpu::ParallelRecorder* recorder,
                            gpu::Stage1FrontEnd* stage1, const std::string& profile_root,
                            uint64_t profile_id, uint64_t storage_key, uint64_t program_id) {
    ready_ = false;
    restored_game_ms_ = 0;
    last_verified_path_.clear();
    mem_ = &mem;
    kernel_ = &kernel;
    main_state_ = &main_state;
    recorder_ = recorder;
    stage1_ = stage1;
    program_id_ = program_id;
    profile_root_ = profile_root;
    sd_root_ = kernel.Ipc().SdmcDir();

    if (!storage_key || !profile_id || (program_id && profile_root.empty()) || (recorder && !stage1))
        return false;
    save_store_.reset();
    save_tree_backend_ = {};
    if (program_id) {
        save_store_ = std::make_unique<ui::SaveStore>(profile_root, program_id);
        if (!CheckStorage(nullptr, true)) return false;
        save_tree_backend_.user = save_store_.get();
        save_tree_backend_.transfer = &SaveTreeTransferCb;
    }
    if (!checkpoint_.Init(mem, storage_key, profile_id)) {
        platform::Log("state: Checkpoint::Init failed for title=%016llX",
                      static_cast<unsigned long long>(storage_key));
        return false;
    }

    auto& ipc = kernel.Ipc();
    ipc_backend_ = std::make_unique<LiveIpcBackend>(ipc, (ExpectedFlags() & state::kSecGpu) != 0);
    fs_backend_ = std::make_unique<LiveFsBackend>(ipc);
    audio_hid_backend_ = std::make_unique<LiveAudioHidBackend>(ipc);
    gpu_backend_ = std::make_unique<LiveGpuBackend>(ipc);

    ready_ = true;
    platform::Log("state: live backend ready (title=%016llX img=%016llX profile=%llu save_tree=%d gpu=%d)",
                  static_cast<unsigned long long>(checkpoint_.Key().title),
                  static_cast<unsigned long long>(checkpoint_.Key().image),
                  static_cast<unsigned long long>(checkpoint_.Key().player),
                  save_store_ ? 1 : 0, (recorder_ && stage1_) ? 1 : 0);
    return true;
}

bool LiveStateSession::CheckStorage(std::string* err, bool recover) const {
    if (!save_store_) return true;
    if (recover) {
        const auto result = save_store_->Recover();
        if (result == ui::SaveStore::Result::Ok || result == ui::SaveStore::Result::Recovered) return true;
    } else if (save_store_->StorageAvailable()) {
        return true;
    }
    if (err) *err = "Save storage is not ready";
    return false;
}

uint32_t LiveStateSession::ExpectedFlags() const {
    uint32_t mask = state::kSecRam | state::kSecCpu | state::kSecIpc | state::kSecFs | state::kSecAudioHid;
    if (!profile_root_.empty()) {
        mask |= state::kSecExternalTrees;
        if (sd_root_ == profile_root_ + "/sdmc") mask |= state::kUsesProfileSd;
    }
    if (save_store_ && save_tree_backend_.transfer != nullptr) {
        mask |= state::kSecSaveTree;
    }
    if (stage1_) mask |= state::kSecGpu | state::kUsesStage1;
    if (recorder_) mask |= state::kSecGpu | state::kUsesRecorder;
    return mask;
}

// An open-handle list misses writes followed by a close. Check a small prefix
// before transferring RAM. Only the main save is rewound.
static bool StopExternalScan(const void* ctx) {
    return static_cast<const kernel::Microkernel*>(ctx)->StopRequested();
}

static bool ScanExternalTrees(const std::string& profile, uint64_t program, const std::string& sd,
                              kernel::Microkernel& kernel, uint64_t& digest, [[maybe_unused]] const char* phase,
                              std::string* err) {
    const bool same_mount = sd == kernel.Ipc().SdmcDir();
    if (same_mount && state::ExternalTreeDigest(profile, program, sd, digest, StopExternalScan, &kernel))
        return true;
#if defined(__PROSPERO__) && !defined(MARIACHII_PUBLIC_BUILD)
    platform::Log("state: external phase=%s stage=%s", phase, same_mount ? "scan" : "mount-changed");
#endif
    if (err) *err = "Couldn’t check related files.";
    return false;
}

bool LiveStateSession::CheckExternalTrees(uint64_t expected, std::string* err) const {
    if (profile_root_.empty()) return true;
    uint64_t live = 0;
    if (!ScanExternalTrees(profile_root_, program_id_, sd_root_, *kernel_, live, "verify", err)) return false;
    if (live == expected) return true;
#if defined(__PROSPERO__) && !defined(MARIACHII_PUBLIC_BUILD)
    platform::Log("state: external phase=verify stage=changed");
#endif
    if (err) *err = "Related save or SD files have changed.";
    return false;
}

bool LiveStateSession::TransferExternalTrees(state::Archive& ar, uint64_t& digest, std::string* err) const {
    if (profile_root_.empty()) return true;
    constexpr uint32_t tag = 0x31545845u; // EXT1
    if (!ar.Reading() && !ScanExternalTrees(profile_root_, program_id_, sd_root_, *kernel_, digest, "save", err))
        return false;
    if (!ar.BeginSection(tag) || !ar.Value(digest) || !ar.EndSection(tag)) {
        if (err) *err = ar.Error();
        return false;
    }
    return !ar.Reading() || CheckExternalTrees(digest, err);
}

state::CheckpointOptions LiveStateSession::BuildOptions() {
    state::CheckpointOptions opts{};
    opts.sections_mask = ExpectedFlags();
    opts.ipc = ipc_backend_.get();
    opts.fs = fs_backend_.get();
    opts.audio_hid = audio_hid_backend_.get();
    opts.gpu = (stage1_ != nullptr || recorder_ != nullptr) ? gpu_backend_.get() : nullptr;
    opts.save_tree = save_store_ ? &save_tree_backend_ : nullptr;
    opts.stage1 = stage1_;
    opts.recorder = recorder_;
    return opts;
}

StateBackend LiveStateSession::MakeQuickBackend() {
    if (!ready_) return {};
    StateBackend b{};
    b.user = this;
    b.expected_schema = state::Archive::SchemaVersion();
    b.expected_flags = ExpectedFlags();
    b.identity = checkpoint_.Key();
    b.save = [](void* u, const std::string& path, const state::Preview& preview,
                const ui::sol::handoff::FileVersion& selected, std::string* err) -> bool {
        return static_cast<LiveStateSession*>(u)->SaveToFile(path, preview, err, &selected);
    };
    b.verify = [](void* u, const std::string& path, state::Preview& preview, std::string* err) -> bool {
        return static_cast<LiveStateSession*>(u)->VerifyFile(path, preview, err);
    };
    b.prepare_load = [](void* u, const std::string& path, std::string* err) -> bool {
        return static_cast<LiveStateSession*>(u)->PrepareLoad(path, err);
    };
    b.set_progress = [](void* u, state::Archive::Progress cb, void* cb_user) {
        static_cast<LiveStateSession*>(u)->SetProgress(cb, cb_user);
    };
    return b;
}

bool LiveStateSession::SaveToFile(const std::string& path, const state::Preview& preview,
                                  std::string* err, const ui::sol::handoff::FileVersion* selected) {
    if (!ready_ || !kernel_ || !main_state_) {
        if (err) *err = "Save states are unavailable";
        return false;
    }
    const auto expected = selected ? *selected : ui::sol::handoff::Version(path);
    if (expected.size < -1) {
        if (err) *err = "Check the save slot and storage.";
        return false;
    }
    if (!CheckStorage(err)) return false;
    const uint64_t t0 = platform::NowNs();
    if (progress_cb_) progress_cb_(progress_user_, "Syncing GPU state", 0, 100);
    // Drain all pending GPU work & GPU-written SSBOs into guest RAM BEFORE Ram::Transfer reads memory.
    if (!kernel_->Ipc().QuiesceGpuForStateSave(err)) return false;
    const uint64_t t1 = platform::NowNs();

    state::Archive ar;
    if (progress_cb_) ar.Observe(progress_cb_, progress_user_);
    if (!ar.Create(path, checkpoint_.Key(), preview)) {
        if (err) *err = ar.Error();
        platform::Log("state: SaveToFile create failed (%s): %s", path.c_str(), ar.Error());
        return false;
    }
    // Bind the player-approved version to the archive's own snapshot, which
    // Finish rechecks at publication. Quiescing the GPU can take a while.
    struct stat destination{};
    if (!ar.DestinationStatus(destination) ||
        (destination.st_mode ? ui::sol::handoff::Version(destination) : ui::sol::handoff::FileVersion{}) != expected) {
        if (err) *err = "State changed while preparing. Check the slot again.";
        return false;
    }
    const auto opts = BuildOptions();
    ar.SetFlags(opts.sections_mask & (state::kUsesStage1 | state::kUsesRecorder |
                                      state::kUsesProfileSd | state::kSecExternalTrees));
    uint64_t external = 0;
    if (!TransferExternalTrees(ar, external, err)) return false;
    const bool transfer_ok = checkpoint_.Transfer(ar, *kernel_, *main_state_, opts);
    const uint64_t t2 = platform::NowNs();
    if (transfer_ok && !CheckExternalTrees(external, err)) return false;
    const bool ok = transfer_ok && ar.Require(ar.Flags() == opts.sections_mask, "Incomplete state") &&
                    ar.Require(!save_store_ || save_store_->StorageAvailable(), "Save storage changed") &&
                    ar.Finish();
    const uint64_t t3 = platform::NowNs();
    if (!ok) {
        if (err) *err = ar.Error();
        platform::Log("state: SaveToFile failed (%s) at %llu: %s", path.c_str(),
                      static_cast<unsigned long long>(ar.Position()), ar.Error());
        return false;
    }
    struct stat st{};
    const uint64_t file_bytes = (::stat(path.c_str(), &st) == 0 && st.st_size > 0)
                                    ? static_cast<uint64_t>(st.st_size)
                                    : 0ull;
    platform::Log("state: saved in %.1f ms (quiesce=%.1f transfer=%.1f finish=%.1f, %.2f MiB, flags=0x%x)",
                  static_cast<double>(t3 - t0) / 1e6,
                  static_cast<double>(t1 - t0) / 1e6, static_cast<double>(t2 - t1) / 1e6,
                  static_cast<double>(t3 - t2) / 1e6,
                  static_cast<double>(file_bytes) / (1024.0 * 1024.0), ar.Flags());
    return true;
}

bool LiveStateSession::VerifyFile(const std::string& path, state::Preview& preview,
                                  std::string* err) const {
    if (!ready_) {
        if (err) *err = "Save states are unavailable";
        return false;
    }
    last_verified_path_.clear();
    if (!CheckStorage(err)) return false;
    const auto version = ui::sol::handoff::Version(path);
    if (version.size <= 0 ||
        !state::Archive::Inspect(path, checkpoint_.Key(), preview, true, progress_cb_, progress_user_,
                                 ExpectedFlags()) || version != ui::sol::handoff::Version(path)) {
        if (err) *err = "State is damaged or incompatible";
        return false;
    }
    last_verified_path_ = path;
    last_verified_ = version;
    return true;
}

bool LiveStateSession::PrepareLoad(const std::string& path, std::string* err) const {
    if (!ready_) {
        if (err) *err = "Save states are unavailable";
        return false;
    }
    const auto version = ui::sol::handoff::Version(path);
#ifndef MARIACHII_PUBLIC_BUILD
    const auto check_start = platform::NowNs();
#endif
    const bool already_verified = version.size > 0 && path == last_verified_path_ && version == last_verified_;
    state::Preview preview{};
    if (already_verified) {
        if (!state::Archive::Inspect(path, checkpoint_.Key(), preview, false, nullptr, nullptr,
                                     ExpectedFlags()) || version != ui::sol::handoff::Version(path)) {
            if (err) *err = "State is damaged or incompatible";
            return false;
        }
    } else if (!VerifyFile(path, preview, err)) {
        return false;
    }
    if (!profile_root_.empty()) {
        state::Archive ar;
        struct stat input{};
        if (!ar.Open(path, checkpoint_.Key(), preview) || ar.Flags() != ExpectedFlags() ||
            !ar.InputStatus(input) || ui::sol::handoff::Version(input) != version) {
            if (err) *err = "Selected state changed";
            return false;
        }
        uint64_t external = 0;
        if (!TransferExternalTrees(ar, external, err)) return false;
        if (version != ui::sol::handoff::Version(path)) {
            if (err) *err = "Selected state changed";
            return false;
        }
    }
    if (!CheckStorage(err, true)) return false;
#ifndef MARIACHII_PUBLIC_BUILD
    platform::Log("state: preflight %.1f ms verified_cache=%u", double(platform::NowNs() - check_start) / 1e6,
                  unsigned(already_verified));
#endif
    return true;
}

bool LiveStateSession::RestoreFromFile(const std::string& path, std::string* err,
                                       const ui::sol::handoff::FileVersion* selected) {
    restored_game_ms_ = 0;
    if (!ready_ || !kernel_ || !main_state_) {
        if (err) *err = "Save states are unavailable";
        return false;
    }
    if (kernel_->FrozenInBsdWait()) {
        if (err) *err = "A socket operation is pending. Resume and try again.";
        return false;
    }
    const uint64_t t0 = platform::NowNs();
    state::Preview preview{};
    state::Archive ar;
    if (progress_cb_) ar.Observe(progress_cb_, progress_user_);
    if (!ar.Open(path, checkpoint_.Key(), preview)) {
        if (err) *err = ar.Error();
        platform::Log("state: RestoreFromFile open failed (%s): %s", path.c_str(), ar.Error());
        return false;
    }
    // A compatible replacement is still a different choice. Check the actual
    // descriptor, even if the pathname changes while the archive is open.
    auto same_input = [&] {
#if defined(MARIACHII_HOST_BUILD)
        if (!selected) return true; // Direct offline fixtures have no UI selection.
#endif
        struct stat input{};
        return selected && selected->size > 0 && ar.InputStatus(input) &&
               ui::sol::handoff::Version(input) == *selected;
    };
    if (!same_input()) {
        if (err) *err = "Selected state changed";
        return false;
    }
    const uint64_t t1 = platform::NowNs();

    auto opts = BuildOptions();
    if (ar.Flags() != opts.sections_mask) {
        if (err) *err = "State does not match the current session";
        return false;
    }
    uint64_t external = 0;
    if (!TransferExternalTrees(ar, external, err) || !CheckStorage(err, true)) return false;
    state::FsSnapshot files;
    opts.deferred_fs = &files;
    // Wait out any consumption callback before restoring AudRen credits and
    // AudOut queues. A failed candidate stays paused until it is torn down.
    kernel_->Ipc().SetPlayback(0);
    const bool transfer_ok = checkpoint_.Transfer(ar, *kernel_, *main_state_, opts);
    const uint64_t t2 = platform::NowNs();
    const bool finish_ok = transfer_ok && ar.Require(same_input(), "Selected state changed") && ar.Finish();
    const uint64_t t3 = platform::NowNs();
    auto fail = [&](std::string reason) {
        // The partially restored guest must be torn down, never resumed.
        kernel_->RequestStop();
        if (save_store_ && !save_store_->FinishStateFiles(false))
            reason = "Save recovery is pending. Check storage before retrying.";
        if (err) *err = reason;
        platform::Log("state: RestoreFromFile failed (%s) at %llu: %s", path.c_str(),
                      static_cast<unsigned long long>(ar.Position()), reason.c_str());
        return false;
    };
    if (!finish_ok) return fail(ar.Error());
    if (kernel_->StopRequested()) return fail("State load canceled");
    std::string related_error;
    if (!CheckExternalTrees(external, &related_error)) return fail(related_error);
    if (save_store_ && !save_store_->InstallStateFiles()) return fail("Could not install checkpoint saves");
    ar.Step("Reopening files");
    std::string file_error;
    if (!opts.fs->Restore(files, &file_error))
        return fail(file_error.empty() ? "Could not reopen saved files" : file_error);
    ar.Step("Preparing threads");
    if (!checkpoint_.Prepare(*kernel_, *main_state_)) return fail("Could not prepare guest threads");
    ar.Step("Starting guest");
    if (kernel_->StopRequested()) return fail("State load canceled");
    if (!CheckExternalTrees(external, &related_error)) return fail(related_error);
    if (selected && (*selected != ui::sol::handoff::Version(path) || !state::archive_file::Clear(path)))
        return fail("Selected state changed");

    // Commit only when every guest thread is parked. Start is the non-failing
    // release of that barrier. Pending quick states belong to the coordinator.
    if (save_store_ && !save_store_->FinishStateFiles(true, path))
        return fail("Could not commit checkpoint saves");
    const uint64_t t4 = platform::NowNs();
    checkpoint_.Start(*kernel_, *main_state_);
    kernel_->Ipc().SetPlayback(kernel_->GuestRate());
    restored_game_ms_ = preview.game_ms;

    platform::Log("state: restored in %.1f ms (open=%.1f transfer=%.1f finish=%.1f prep=%.1f, flags=0x%x, pc=0x%llx)",
                  static_cast<double>(t4 - t0) / 1e6,
                  static_cast<double>(t1 - t0) / 1e6, static_cast<double>(t2 - t1) / 1e6,
                  static_cast<double>(t3 - t2) / 1e6, static_cast<double>(t4 - t3) / 1e6,
                  ar.Flags(), static_cast<unsigned long long>(main_state_->pc));
    return true;
}

} // namespace mariachii

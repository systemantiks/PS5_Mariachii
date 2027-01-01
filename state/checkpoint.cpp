// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/checkpoint.h"

#include "kernel/microkernel.h"

#include <memory>

namespace mariachii::state {

bool Checkpoint::InspectAndVerify(const std::string& path, Identity id, Preview& out,
                                  Archive::Progress progress, void* progress_user) {
    return Archive::Inspect(path, id, out, true, progress, progress_user);
}

bool Checkpoint::Init(memory::GuestMemory& mem, uint64_t title, uint64_t profile) {
    id_ = {title, ram_.Baseline(mem), profile};
    return id_.image != 0;
}

bool Checkpoint::Transfer(Archive& ar, kernel::Microkernel& kernel, cpu::CpuState& main) {
    CheckpointOptions opts{};
    return Transfer(ar, kernel, main, opts);
}

bool Checkpoint::Transfer(Archive& ar, kernel::Microkernel& kernel, cpu::CpuState& main,
                          const CheckpointOptions& opts) {
    if (!ar.Require(id_.image && !kernel.StopRequested() && (ar.Reading() || kernel.Frozen())))
        return false;

    // A parked socket request still owns its native stack and pending reply.
    // This session cannot be replaced underneath it. Saving is safe: the
    // request is unanswered in guest memory, so Process records the wait and
    // the restored thread sends it again.
    const bool reading = ar.Reading();
    if (!ar.Require(!reading || !kernel.FrozenInBsdWait(), "A socket operation is pending. Resume and try again."))
        return false;
    const uint32_t present_flags = reading ? ar.Flags() : opts.sections_mask;
    last_audio_actions_ = {};
    last_gpu_resync_ = {};

    // A progress callback may observe a quit while returning from the UI.
    // Check before touching the next subsystem, including the first RAM page.
    // Inspect the error only after the backend has finished writing it.
    auto require_backend = [&](bool ok, const std::string& err, const char* fallback) {
        return ar.Require(ok, err.empty() ? fallback : err.c_str());
    };
    auto step = [&](const char* label) {
        if (reading)
            ar.Step(label, ar.Position(), ar.Length());
        else
            ar.Step(label);
        return ar.Require(!kernel.StopRequested(), reading ? "State load canceled" : "State save canceled");
    };
    if (!step("Guest memory")) return false;
    if (!ram_.Transfer(ar, kernel)) return false;

    if (!step("Threads and clocks")) return false;
    if (!process_.Transfer(ar, kernel, main)) return false;

    if (reading ? ((present_flags & kSecIpc) != 0u)
                : ((opts.sections_mask & kSecIpc) != 0u && opts.ipc != nullptr)) {
        if (!step("Service handles")) return false;
        IpcSnapshot ipc_snap{};
        std::string err;
        if (!reading && !require_backend(opts.ipc->Capture(ipc_snap, &err), err, "Failed to capture IPC state"))
            return false;
        if (!IpcState::Transfer(ar, ipc_snap, &err)) return false;
        if (reading && (opts.sections_mask & kSecIpc) != 0u && opts.ipc != nullptr) {
            if (!require_backend(opts.ipc->Restore(ipc_snap, &err), err, "Failed to restore IPC state"))
                return false;
        }
    }

    if (reading ? ((present_flags & kSecFs) != 0u)
                : ((opts.sections_mask & kSecFs) != 0u && opts.fs != nullptr)) {
        if (!step("File handles")) return false;
        FsSnapshot fs_snap{};
        std::string err;
        if (!reading && !require_backend(opts.fs->Capture(fs_snap, &err), err, "Failed to capture FS state"))
            return false;
        if (!FsState::Transfer(ar, fs_snap, &err)) return false;
        if (reading && (opts.sections_mask & kSecFs) != 0u && opts.fs != nullptr) {
            if (opts.deferred_fs) {
                *opts.deferred_fs = std::move(fs_snap);
            } else if (present_flags & kSecSaveTree) {
                return ar.Require(false, "Save restoration needs a restart");
            } else if (!require_backend(opts.fs->Restore(fs_snap, &err), err, "Failed to restore FS state")) {
                return false;
            }
        }
    }

    if (reading ? ((present_flags & kSecSaveTree) != 0u)
                : ((opts.sections_mask & kSecSaveTree) != 0u && opts.save_tree != nullptr &&
                   opts.save_tree->transfer != nullptr)) {
        if (!step("Save files")) return false;
        if (!reading) ar.SetFlags(ar.Flags() | kSecSaveTree);
        if (!ar.Require(opts.save_tree != nullptr && opts.save_tree->transfer != nullptr,
                        "Save tree handler unavailable"))
            return false;
        if (!opts.save_tree->transfer(opts.save_tree->user, ar)) return false;
    }

    if (reading ? ((present_flags & kSecAudioHid) != 0u)
                : ((opts.sections_mask & kSecAudioHid) != 0u && opts.audio_hid != nullptr)) {
        if (!step("Audio and input")) return false;
        AudioHidSnapshot audio_snap{};
        std::string err;
        if (!reading && !require_backend(opts.audio_hid->Capture(audio_snap, &err), err,
                                        "Failed to capture audio/HID state"))
            return false;
        if (!AudioHidState::Transfer(ar, audio_snap, &err)) return false;
        if (reading) {
            last_audio_actions_ = ComputeAudioRestoreActions(audio_snap);
            if ((opts.sections_mask & kSecAudioHid) != 0u && opts.audio_hid != nullptr) {
                if (!require_backend(opts.audio_hid->Restore(audio_snap, &err), err,
                                     "Failed to restore audio/HID state"))
                    return false;
            }
        }
    }

    if (reading ? ((present_flags & kSecGpu) != 0u)
                : ((opts.sections_mask & kSecGpu) != 0u && opts.gpu != nullptr)) {
        if (!step("Graphics state")) return false;
        std::string err;
        if (opts.gpu != nullptr && (!reading || (opts.sections_mask & kSecGpu) != 0u)) {
            if (!require_backend(opts.gpu->TransferStream(ar, opts.recorder, opts.stage1,
                                                          &last_gpu_resync_, &err),
                                 err, "Failed to transfer GPU state"))
                return false;
        } else {
            auto gpu_snap = std::make_unique<GpuCheckpointSnapshot>();
            if (!GpuState::Transfer(ar, *gpu_snap, &err)) return false;
            if (reading) last_gpu_resync_ = gpu_snap->resync_triggers;
        }
    }

    return ar.Tag(0x32444e45u);
}

bool Checkpoint::Prepare(kernel::Microkernel& kernel, cpu::CpuState& main) {
    return process_.Prepare(kernel, main);
}

void Checkpoint::Start(kernel::Microkernel& kernel, cpu::CpuState& main) {
    process_.Start(kernel, main);
}

} // namespace mariachii::state

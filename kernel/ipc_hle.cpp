// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle.h"
#include "kernel/ipc_video.h"
#include "audio/audren_mixer.h"
#include "gpu/debug_server.h"
#include "gpu/geometry_plan.h"
#include "kernel/mboot.h"
#include "kernel/vertex_preflight.h"
#include "loader/pfs0_romfs.h"
#include "loader/virtual_romfs.h"
#include "memory/guest_memory.h"
#include "platform/ps5/video_out.h"
#include "video/host1x_video.h"
#include "kernel/clock_domains.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/ipc_hid.h"
#include "kernel/ipc_gpu_va.h"
#include "kernel/ipc_save_fs.h"
#include "kernel/ipc_audio.h"
#include "kernel/ipc_nvdrv.h"
#include "kernel/ipc_vi.h"
#include "kernel/ipc_video.h"
#include "kernel/ipc_fs.h"
#include "kernel/ipc_am.h"
#include "kernel/ipc_sys.h"
#include "kernel/ipc_account_net.h"
#include "kernel/ipc_gpu_submit.h"
#include "platform/sigaltstack_guard.h"
#include "kernel/microkernel.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/mcrash.h"
#include "platform/hot_loader.h"
#include "platform/file_status.h"
#include "platform/ps5/pad_state.h"
#include "cpu/cpu_state.h"
#include "cpu/a64_jit.h"
#include "gpu/mframe.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "kernel/frame_timeline.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "loader/nup_archive.h"
#include "loader/system_archive.h"
#include "loader/title_language.h"
#include "shader/compiler_interface.h"
#include "ui/assets.h"
#include "ui/config.h"
#include <zstd.h>
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <immintrin.h>
#include <map>
#include <string>
#ifdef MARIACHII_HOST_BUILD
#include <sys/random.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {

using namespace ipc_internal;

std::atomic<uint32_t> g_ipc_session_gen{0};

namespace {


// VSync schedules the host flip one tick after the guest. A zero target removes
// this extra wait, without changing guest swap intervals, fences or vblank events.
static_assert(NextPaceVsyncTick(10, 10, 1) == 10);
static_assert(NextPaceVsyncTick(10, 11, 1) == 10);
static_assert(NextPaceVsyncTick(10, 15, 1) == 14);
static_assert(NextPaceVsyncTick(10, 11, 2) == 10);
static_assert(NextPaceVsyncTick(10, 12, 2) == 10);
static_assert(NextPaceVsyncTick(10, 16, 2) == 14);

// Normalises a guest save path and joins it onto `root`. Drops repeated '/' and '.' components,
// and refuses '..' or '\\' so no guest path can escape the save root.
} // namespace

namespace ipc_internal {

std::atomic<bool> g_ounce_tipc_move_handles{false};

// JoinSavePath and RemoveSaveTree live in kernel/ipc_save_fs.cpp.

void WriteCmifResponse(uint32_t* tls, uint64_t result, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       bool is_domain, uint32_t domain_obj_id,
                       uint32_t copy_handle, uint32_t copy_handle2) {
    std::memset(tls, 0, 192);
    const uint32_t has_move = (move_handle != 0) ? 1u : 0u;
    const uint32_t num_copy = (copy_handle != 0 ? 1u : 0u) + (copy_handle2 != 0 ? 1u : 0u);
    const uint32_t has_special = (has_move || num_copy != 0u) ? 1u : 0u;
    const uint32_t num_domain_objs = (is_domain && domain_obj_id != 0) ? 1u : 0u;
    uint32_t w = 2;
    if (has_special) {
        tls[w++] = (num_copy << 1) | (has_move << 5);
        if (copy_handle != 0) tls[w++] = copy_handle;
        if (copy_handle2 != 0) tls[w++] = copy_handle2;
        if (has_move) tls[w++] = move_handle;
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    if (is_domain) {
        tls[w++] = num_domain_objs; // CmifDomainOutHeader: num_out_objects
        tls[w++] = 0;
        tls[w++] = 0;
        tls[w++] = 0;
    }
    tls[w++] = kSfcoMagic;
    tls[w++] = 0;
    tls[w++] = static_cast<uint32_t>(result & 0xFFFFFFFFu);
    tls[w++] = static_cast<uint32_t>(result >> 32);
    for (uint32_t i = 0; i < extra_count; ++i) {
        tls[w++] = extra_words[i];
    }
    if (num_domain_objs != 0) {
        tls[w++] = domain_obj_id;
    }
    const uint32_t raw_words = (w - raw_start) + 4u;
    tls[0] = 0u;
    tls[1] = (raw_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
}

void WriteCmifResponseMultiCopy(uint32_t* tls, uint64_t result,
                                const uint32_t* extra_words, uint32_t extra_count,
                                bool is_domain, const uint32_t* copy_handles,
                                uint32_t num_copy) {
    uint32_t saved[48]{};
    const uint32_t n = extra_count < 48 ? extra_count : 48;
    if (extra_words != nullptr && n > 0) {
        std::memcpy(saved, extra_words, n * sizeof(uint32_t));
    }
    uint32_t saved_copy[8]{};
    const uint32_t nc = num_copy < 8 ? num_copy : 8;
    if (copy_handles != nullptr && nc > 0) {
        std::memcpy(saved_copy, copy_handles, nc * sizeof(uint32_t));
    }
    std::memset(tls, 0, 256);
    const bool has_special = (nc != 0);
    uint32_t w = 2;
    if (has_special) {
        tls[w++] = (nc << 1);
        for (uint32_t i = 0; i < nc; ++i) {
            tls[w++] = saved_copy[i];
        }
    }
    const uint32_t raw_start = w;
    while ((w & 3u) != 0) ++w;
    if (is_domain) {
        tls[w++] = 0u;
        tls[w++] = 0u;
        tls[w++] = 0u;
        tls[w++] = 0u;
    }
    tls[w++] = kSfcoMagic;
    tls[w++] = 0u;
    tls[w++] = static_cast<uint32_t>(result & 0xFFFFFFFFu);
    tls[w++] = static_cast<uint32_t>(result >> 32);
    for (uint32_t i = 0; i < n; ++i) {
        tls[w++] = saved[i];
    }
    const uint32_t raw_words = (w - raw_start) + 4u;
    tls[0] = 0u;
    tls[1] = (raw_words & 0x3FFu) | (has_special ? (1u << 31) : 0u);
}

void WriteTipcResponse(uint32_t* tls, uint32_t msg_type, uint32_t result32, uint32_t move_handle,
                       const uint32_t* extra_words, uint32_t extra_count,
                       uint32_t copy_handle, uint32_t copy_handle2) {
    if (g_ounce_tipc_move_handles.load(std::memory_order_relaxed) &&
        move_handle == 0u && copy_handle != 0u && copy_handle2 == 0u) {
        move_handle = copy_handle;
        copy_handle = 0u;
    }
    uint32_t saved[48]{};
    const uint32_t n = extra_count < 48 ? extra_count : 48;
    if (extra_words != nullptr && n > 0) {
        std::memcpy(saved, extra_words, n * sizeof(uint32_t));
    }
    std::memset(tls, 0, 256);
    const uint32_t has_move = move_handle != 0 ? 1u : 0u;
    const uint32_t num_copy = (copy_handle != 0 ? 1u : 0u) + (copy_handle2 != 0 ? 1u : 0u);
    const uint32_t has_handle = (has_move || num_copy) ? 1u : 0u;
    const uint32_t raw_words = 1u + n;
    tls[0] = msg_type & 0xFFFFu;
    tls[1] = (raw_words & 0x3FFu) | (has_handle ? (1u << 31) : 0u);
    uint32_t w = 2;
    if (has_handle) {
        tls[w++] = (num_copy << 1) | (has_move << 5);
        if (copy_handle != 0) tls[w++] = copy_handle;
        if (copy_handle2 != 0) tls[w++] = copy_handle2;
        if (has_move) tls[w++] = move_handle;
    }
    tls[w++] = result32;
    for (uint32_t i = 0; i < n; ++i) {
        tls[w++] = saved[i];
    }
}

bool GetCmifSendBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size) {
    *out_addr = 0;
    *out_size = 0;
    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
    uint32_t dw = 2;
    if ((tls[1] >> 31) & 1u) {
        const uint32_t sh = tls[dw++];
        if (sh & 1u) dw += 2;
        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
    }
    const uint32_t a_start = dw + num_x * 2u;
    if (idx < num_a) {
        const uint32_t w0 = tls[a_start + idx * 3u];
        const uint32_t w1 = tls[a_start + idx * 3u + 1u];
        const uint32_t w2 = tls[a_start + idx * 3u + 2u];
        const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    if (idx < num_x) {
        const uint32_t w0 = tls[dw + idx * 2u];
        const uint32_t w1 = tls[dw + idx * 2u + 1u];
        const uint64_t sz = (w0 >> 16) & 0xFFFFu;
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    return false;
}

bool GetCmifRecvBuffer(const uint32_t* tls, uint32_t idx, uint64_t* out_addr, uint64_t* out_size) {
    *out_addr = 0;
    *out_size = 0;
    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
    const uint32_t num_b = (tls[0] >> 24) & 0xFu;
    const uint32_t num_w = (tls[0] >> 28) & 0xFu;
    const uint32_t raw_words = tls[1] & 0x3FFu;
    const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
    const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
    uint32_t dw = 2;
    if ((tls[1] >> 31) & 1u) {
        const uint32_t sh = tls[dw++];
        if (sh & 1u) dw += 2;
        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
    }
    const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
    if (idx < num_b) {
        const uint32_t w0 = tls[b_start + idx * 3u];
        const uint32_t w1 = tls[b_start + idx * 3u + 1u];
        const uint32_t w2 = tls[b_start + idx * 3u + 2u];
        const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
        const uint64_t addr = static_cast<uint64_t>(w1) |
                              (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                              (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
    if (idx < num_c) {
        const uint32_t w0 = tls[c_start + idx * 2u];
        const uint32_t w1 = tls[c_start + idx * 2u + 1u];
        const uint64_t addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
        const uint64_t sz = (w1 >> 16) & 0xFFFFu;
        if (addr != 0 && sz != 0) {
            *out_addr = addr;
            *out_size = sz;
            return true;
        }
    }
    return false;
}

uint32_t GetCmifCopyHandle(const uint32_t* tls, uint32_t idx) {
    if (((tls[1] >> 31) & 1u) == 0u) return 0u;
    const uint32_t sh = tls[2];
    const uint32_t num_copy = (sh >> 1) & 0xFu;
    if (idx >= num_copy) return 0u;
    const uint32_t off = 3u + ((sh & 1u) ? 2u : 0u);
    return tls[off + idx];
}

void EnsureDirHierarchy(const char* path) {
    if (path == nullptr || path[0] == '\0') return;
    char tmp[256]{};
    std::snprintf(tmp, sizeof(tmp), "%s", path);
    for (char* p = tmp + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0777);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0777);
    (void)chmod(tmp, 0777);
}

} // namespace ipc_internal

namespace {

using platform::PadSample;


} // namespace

// EnsureDirHierarchy lives in ipc_internal.
uint32_t IpcHle::AllocDomainObj(DomainObjKind kind) {
    for (size_t step = 0; step < kMaxDomainObjs - 2u; ++step) {
        const uint32_t id = 2u + static_cast<uint32_t>((next_domain_obj_id_ - 2u + step) % (kMaxDomainObjs - 2u));
        if (!domain_obj_used_[id]) {
            domain_obj_used_[id] = true;
            domain_objs_[id] = kind;
            next_domain_obj_id_ = 2u + ((id - 1u) % static_cast<uint32_t>(kMaxDomainObjs - 2u));
            return id;
        }
    }
    return 0;
}

void IpcHle::ReplyDomainObj(uint32_t* tls, DomainObjKind kind, const uint32_t* extra, uint32_t extra_cnt) {
    const uint32_t dom_id = AllocDomainObj(kind);
    if (dom_id < 2u || dom_id >= kMaxDomainObjs) {
        WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
        return;
    }
    WriteCmifResponse(tls, kResultSuccess, 0, extra, extra_cnt, true, dom_id);
}

void IpcHle::SetProgramId(uint64_t program_id) {
    program_id_ = program_id;
    std::snprintf(save_dir_, sizeof(save_dir_), "/data/mariachii/save/%016llX",
                  static_cast<unsigned long long>(program_id));
}

// SetSaveDirectory lives in kernel/ipc_save_fs.cpp.
void IpcHle::SetSdmcDir(const char* path) {
    if (path == nullptr || path[0] == '\0') return;
    std::snprintf(sdmc_dir_, sizeof(sdmc_dir_), "%s", path);
    size_t len = std::strlen(sdmc_dir_);
    while (len > 1 && sdmc_dir_[len - 1] == '/') {
        sdmc_dir_[--len] = '\0';
    }
}

void IpcHle::SetOunceHomebrewMode(bool enabled) {
    g_ounce_tipc_move_handles.store(enabled, std::memory_order_relaxed);
}

void IpcHle::Init(uint8_t* fastmem_base, platform::VideoOut* video_out,
                  gpu::Stage1FrontEnd* stage1, gpu::ParallelRecorder* recorder,
                  memory::GuestMemory* guest_mem) {
    if (!save_dir_[0]) SetProgramId(program_id_);
    read_stages_.reset(new (std::nothrow) ReadStage[4]);
    overwritten_units_ = 0;
    g_ounce_tipc_move_handles.store(false, std::memory_order_relaxed);
    g_ipc_session_gen.fetch_add(1u, std::memory_order_acq_rel);
    auto init_pi = [](pthread_mutex_t* mtx) {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(mtx, &attr) != 0) {
            pthread_mutex_init(mtx, nullptr);
        }
        pthread_mutexattr_destroy(&attr);
    };
    init_pi(&ipc_mtx_);
    init_pi(&gpfifo_submit_mtx_);
    init_pi(&save_fs_mtx_);
    init_pi(&audren_mtx_);
    init_pi(&audren_pace_mtx_);
    init_pi(&audout_mtx_);
    init_pi(&audsmx_mtx_);
    init_pi(&hwopus_mtx_);
    init_pi(&hid_mtx_);
    init_pi(&gpu_mtx_);
    init_pi(&syncpt_mirror_mtx_);
    init_pi(&bsd_mtx_);
    init_pi(&vsync_mtx_);
    init_pi(&vi2_pace_mtx_);
    init_pi(&vdec_sessions_mtx_);
    init_pi(&vdec_wait_mtx_);
    init_pi(&vdec_img_mtx_);
    init_pi(&vdec_write_mtx_);
    init_pi(&host1x_sp_mtx_);
    init_pi(&pres_stat_mtx_);
    init_pi(&remap_inval_mtx_);
    init_pi(&fence_watch_mtx_);
    fence_watch_stop_ = false;
    fence_watch_gen_[0] = fence_watch_gen_[1] = 0ull;
    fence_watch_armed_[0] = fence_watch_armed_[1] = false;
    quit_requested_ns_ = 0ull;
    quit_resignaled_ = false;
    bsd_write_epoch_ = 0;
    bsd_close_epoch_ = 0;
    bsd_next_fd_ = 1;
    std::memset(bsd_sock_type_, 0, sizeof(bsd_sock_type_));
    std::memset(bsd_sock_proto_, 0, sizeof(bsd_sock_proto_));
    std::memset(bsd_fd_flags_, 0, sizeof(bsd_fd_flags_));
    std::memset(bsd_nonblock_, 0, sizeof(bsd_nonblock_));
    bsd_shutdown_ = false;
    steady_internal_offset_ = 0;
    steady_test_offset_ = 0;
    apm_perf_cfg_[0] = 0x00020003u;
    apm_perf_cfg_[1] = 0x00030000u;
    bcat_progress_ev_ = 0;
    am_hdcp_ev_ = 0;
    hid_npad_comm_mode_ = 3u;
    gpu_start_attempted_ = false;
    gpu_stop_ = false;
    gpu_busy_ = false;
    parse_busy_ = false;
    frame_phase_ = FramePhase::Idle;
    pending_prefix_ = {};
    preparing_prefix_ = false;
    cancel_prefix_ = false;
    preflight_.reset();
    overlap_ns_ = overlap_frames_ = overlap_windows_ = 0;
    parallel_parse_ns_ = parallel_parse_end_ns_ = parallel_parse_cur_begin_ns_ = 0;
    overlap_gen_ = 0;
    gpu_queue_.clear();
    present_count_.store(0, std::memory_order_relaxed);
    gpu_present_submitted_ = 0;
    gpu_present_snapped_ = 0;
    gpu_present_done_ = 0;
    timeline::Reset();
    parse_timing_ = {};
    *previous_faults_ = guest_mem ? guest_mem->GetFaultStats() : memory::FaultStats{};
    previous_jit_ns_ = previous_wait_ns_ = 0;
    std::fill_n(previous_core_jit_, 6, 0);
    std::fill_n(previous_core_wait_, 6, 0);
    renderer_mask_ = 0;
    for (auto& core : guest_timing_) {
        core.jit_ns.store(0, std::memory_order_relaxed);
        core.peak_run.store(0, std::memory_order_relaxed);
        core.peak_wait_ns.store(0, std::memory_order_relaxed);
        core.wait_ns.store(0, std::memory_order_relaxed);
    }
    vsync_stop_.store(false, std::memory_order_release);
    scene_transitions_detected_.store(0u, std::memory_order_relaxed);
    exit_to_menu_requested_.store(false, std::memory_order_release);
    quick_enabled_ = quick_capture_ = false;
    uncapped_ = display_released_ = false;
    presenting_rate_ = 1;
    display_requested_.store(false, std::memory_order_relaxed);
    steps_left_.store(0, std::memory_order_relaxed);
    quick_request_.store(false, std::memory_order_relaxed);
    shortcuts_ = {};
    fastmem_base_ = fastmem_base;
    video_out_ = video_out;
    stage1_ = stage1;
    recorder_ = recorder;
    guest_mem_ = guest_mem;
    if (recorder_ != nullptr) {
        recorder_->SetQueryMapMetaCallback(
            [](uint64_t gpu_va, gpu::GpuMapMeta* out_meta, void* user) -> bool {
                return static_cast<const IpcHle*>(user)->QueryGpuVaMapMeta(gpu_va, out_meta);
            },
            this);
        recorder_->SetSafeReadGuestCpu(
            [](uint64_t cpu_va, void* dst, size_t bytes, void* user) -> bool {
                const auto* self = static_cast<const IpcHle*>(user);
                if (self->guest_mem_ == nullptr || self->fastmem_base_ == nullptr ||
                    cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull ||
                    bytes > 0x4000000000ull - cpu_va) {
                    return false;
                }
                return self->guest_mem_->ReadFastmemSnapshotNoUnpack(
                    self->fastmem_base_ + cpu_va, bytes, static_cast<uint8_t*>(dst), bytes);
            },
            this, /*worker_safe=*/true);
    }
    if (stage1_ != nullptr) {
        stage1_->SetGpuTlbEpochPtr(&gpu_tlb_epoch_);
        stage1_->SetGuestClock(
            [](void* user) -> uint64_t {
                return static_cast<const IpcHle*>(user)->GuestNowNs();
            },
            this);
        stage1_->SetSemaphoreCallback(
            [](uint64_t gpu_va, uint32_t payload, bool long_rep, gpu::ReleasePoint point, void* user) {
                static_cast<IpcHle*>(user)->WriteGpuSemaphore(gpu_va, payload, long_rep, point);
            },
            this);
        stage1_->SetSemaphoreExCallback(
            [](uint64_t gpu_va, uint32_t payload, bool long_rep, gpu::ReleasePoint point,
               uint8_t producer_mask, int32_t channel_id, void* user) {
                static_cast<IpcHle*>(user)->WriteGpuSemaphore(gpu_va, payload, long_rep, point,
                                                              producer_mask, channel_id);
            },
            this);
        stage1_->SetSemFirstPageCallback(
            [](uint64_t gpu_va, void* user) -> bool {
                const auto* self = static_cast<const IpcHle*>(user);
                const uint64_t mapped = self->TranslateGpuVaLockFree(gpu_va);
                const uint64_t cpu_va =
                    (mapped != 0ull)
                        ? mapped
                        : (self->gpu_map_count_.load(std::memory_order_acquire) == 0u ? gpu_va : 0ull);
                return cpu_va != 0ull && self->IsSemRegionFirstPage(cpu_va);
            },
            this);
        stage1_->SetGpuVaMapper(
            [](uint64_t gpu_va, void* user) -> uint8_t* {
                auto* self = static_cast<IpcHle*>(user);
                const uint64_t cpu_va = self->TranslateGpuVaMapped(gpu_va);
                if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) return nullptr;
                return self->fastmem_base_ + cpu_va;
            },
            this);
        stage1_->SetGpuVaSpanMapper(
            [](uint64_t gpu_va, uint64_t* out_contig, void* user) -> uint8_t* {
                auto* self = static_cast<IpcHle*>(user);
                uint64_t contig = 0;
                const uint64_t cpu_va = self->TranslateGpuVaSpan(gpu_va, &contig);
                if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) {
                    if (out_contig) *out_contig = 0;
                    return nullptr;
                }
                if (out_contig) *out_contig = contig;
                return self->fastmem_base_ + cpu_va;
            },
            this);
        if (recorder_ != nullptr) {
            stage1_->SetTryParallelFor(
                [](uint32_t count, uint32_t max_workers,
                   void (*body)(uint32_t, uint32_t, uint32_t, void*), void* body_user, void* pctx) -> bool {
                    return static_cast<gpu::ParallelRecorder*>(pctx)->TryRunParallelForExact(
                        count, max_workers, body, body_user);
                },
                recorder_);
        }
    }
    std::memset(handles_, 0, sizeof(handles_));
    std::memset(handle_is_domain_, 0, sizeof(handle_is_domain_));
    std::memset(handle_name_, 0, sizeof(handle_name_));
    std::memset(domain_objs_, 0, sizeof(domain_objs_));
    next_domain_obj_id_ = 2;
    next_event_handle_ = 0x50001u;
#ifndef MARIACHII_PUBLIC_BUILD
    std::memset(dev_event_names_, 0, sizeof(dev_event_names_));
#endif
    free_event_handles_.clear();
    am_focus_msg_sent_ = false;
    std::fill(std::begin(nvmaps_), std::end(nvmaps_), NvMapEntry{});
    std::memset(syncpoints_, 0, sizeof(syncpoints_));
    std::memset(syncpt_mirrored_vals_, 0, sizeof(syncpt_mirrored_vals_));
    syncpt_rw_va_.store(0, std::memory_order_relaxed);
    syncpt_ro_va_.store(0, std::memory_order_relaxed);
    syncpt_count_.store(0, std::memory_order_relaxed);
    syncpt_req_ev_.store(0, std::memory_order_relaxed);
    syncpt_notify_ev_.store(0, std::memory_order_relaxed);
    nv_ch_syncpt_.clear();
    nv_query_events_.clear();
    nv_ch_syncpt_rr_ = 0;
    std::memset(submitted_gpu_syncpt_, 0, sizeof(submitted_gpu_syncpt_));
    std::memset(frame_max_gpu_syncpt_, 0, sizeof(frame_max_gpu_syncpt_));
    std::memset(slot_gpu_syncpt_, 0, sizeof(slot_gpu_syncpt_));
    std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
    pending_sems_.clear();
    recording_frame_.sems.clear();
    flushed_work_ = {};
    slot_pending_sems_[0].clear();
    slot_pending_sems_[1].clear();
    slot_ts_start_ns_[0] = slot_ts_start_ns_[1] = 0ull;
    slot_ts_end_ns_[0] = slot_ts_end_ns_[1] = 0ull;
    slot_ts_total_work_[0] = slot_ts_total_work_[1] = 0u;
    slot_total_passes_[0] = slot_total_passes_[1] = 0u;
    slot_total_computes_[0] = slot_total_computes_[1] = 0u;
    last_gpu_ts_end_ns_ = 0ull;
    slot_timing_seq_[0] = slot_timing_seq_[1] = 0;
    gpu_wait_armed_ns_.store(0, std::memory_order_relaxed);
    gpu_wait_mask_.store(0, std::memory_order_relaxed);
    slot_has_dma_rb_[0] = false;
    slot_has_dma_rb_[1] = false;
    slot_cpu_rb_woken_[0].store(false, std::memory_order_relaxed);
    slot_cpu_rb_woken_[1].store(false, std::memory_order_relaxed);
    slot_rb_sp_mask_[0] = 0u;
    slot_rb_sp_mask_[1] = 0u;
    std::memset(frame_sp_prod_mask_, 0, sizeof(frame_sp_prod_mask_));
    cur_parse_syncpt_id_ = 1u;
    cur_parse_pre_syncpt_ = 0u;
    cur_parse_post_syncpt_ = 0u;
    submit_seq_counter_ = 0u;
    sync_wake_pending_.store(false, std::memory_order_relaxed);
    for (auto& e : sem_region_table_) e.store(0ull, std::memory_order_relaxed);
    for (auto& e : sem_direct_words_) e.store(0ull, std::memory_order_relaxed);
    sem_region_count_ = 0;
    std::fill(std::begin(syncpt1_waiters_), std::end(syncpt1_waiters_), Syncpt1Waiter{});
    active_syncpt1_waiters_ = 0;
    nv_ctrl_event_alloc_mask_ = 0;
    syncpt_mem_armed_mask_.store(0u, std::memory_order_relaxed);
    syncpt1_poll_req_.store(false, std::memory_order_relaxed);
    native_mems_.clear();
    native_imgs_.clear();
    decoder_imgs_.clear();
    next_decoder_alias_va_ = 0xB000000000ull;
    active_decoder_aliases_ = 0;
    audren_mixer_->Reset();
    hwopus_pool_->Shutdown();
    hwacod_managers_.clear();
    hwacod_next_tag_ = 1u;
    pthread_mutex_lock(&audout_mtx_);
    audout_sessions_.clear();
    audout_last_channels_ = 2u;
    pthread_mutex_unlock(&audout_mtx_);
    nv_as_state_.clear();
    nv_is_ounce_d8_ = false;
    jcms_tmem_handle_ = 0;
    am_launchable_ev_ = 0;
    am_disp_res_change_ev_ = 0;
    am_sleep_lock_ev_ = 0;
    am_susp_tick_ev_ = 0;
    am_gpu_err_ev_ = 0;
    am_friend_invite_ev_ = 0;
    am_notif_channel_ev_ = 0;
    am_health_warning_ev_ = 0;
    am_op_mode_refresh_ev_ = 0;
    am_license_upgrade_ev_ = 0;
    am_preselected_user_popped_ = false;
    auddev_event_handle_ = 0;
    auddev_notif_event_handle_ = 0;
    auddmg_state_ev_ = 0;
    bt_ble_event_ = 0;
    btm_ble_event_ = 0;
    audsmx_streams_.clear();
    audsmx_dom_to_id_.clear();
    audsmx_handle_to_id_.clear();
    audsmx_next_id_ = 1;
    audsmx_mix_r_ = audsmx_mix_w_ = audsmx_mix_cnt_ = 0;
    audren_event_handle_.store(0, std::memory_order_relaxed);
    audren_tick_acc_.store(0, std::memory_order_relaxed);
    audren_tick_credits_.store(0, std::memory_order_relaxed);
    audren_started_.store(false, std::memory_order_release);
    audren_has_updated_.store(false, std::memory_order_release);
    audren_grains_since_update_.store(0u, std::memory_order_release);
    for (auto& latch : remote_pad_latches_) latch = {};
    pthread_mutex_lock(&vdec_sessions_mtx_);
    vdec_sessions_.clear();
    vdec_next_syncpt_rr_ = 0;
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    vdec_total_completed_.store(0, std::memory_order_relaxed);
    next_nvmap_handle_ = 1;
    next_gpu_iova_ = 0x100000000ull;
    romfs_ = nullptr;
    hid_shmem_va_.store(0, std::memory_order_relaxed);
    hid_supported_styles_ = 0x1Fu;
    hid_supported_npad_ids_ = 0x3FFu;
    hid_joy_hold_type_ = 1;
    hid_handheld_mode_ = 0;
    hid_mouse_active_ = false;
    hid_keyboard_active_ = false;
    for (int64_t& sn : hid_slot_sample_num_) sn = 1;
    std::memset(hid_slot_active_style_, 0, sizeof(hid_slot_active_style_));
    std::memset(hid_sixaxis_newly_assigned_, 0, sizeof(hid_sixaxis_newly_assigned_));
    hid_connected_player_mask_ = 0x1u;
    std::memset(hid_style_update_ev_, 0, sizeof(hid_style_update_ev_));
    for (auto& m : hid_mappings_) m = {};
    hid_mapping_count_ = 0;
    hid_aliased_initialized_ = false;
    nx2_vi2_vsync_mask_.store(0, std::memory_order_relaxed);
    nx2_vi2_bound_mask_.store(0, std::memory_order_relaxed);
    for (uint32_t i = 0; i < 16u; ++i) nx2_vi2_events_[i].store(0, std::memory_order_relaxed);
    nx2_vi2_notif_ev_.store(0, std::memory_order_relaxed);
    pthread_mutex_lock(&vi2_pace_mtx_);
    std::memset(vi2_notif_bits_, 0, sizeof(vi2_notif_bits_));
    vi2_displays_.clear();
    vi2_layers_.clear();
    vi2_pending_flips_.clear();
    vi2_rel_seq_ = 0;
    vi2_rel_overflow_count_ = 0;
    vi2_rel_issued_.store(0, std::memory_order_relaxed);
    vi2_rel_wait_seen_.store(false, std::memory_order_relaxed);
    std::fill(std::begin(vi2_rel_waiters_), std::end(vi2_rel_waiters_), Vi2RelWaiter{});
    active_vi2_rel_waiters_ = 0;
    pthread_mutex_unlock(&vi2_pace_mtx_);
    std::memset(vi2_recorded_ticks_, 0, sizeof(vi2_recorded_ticks_));
    std::memset(vi2_recorded_valid_, 0, sizeof(vi2_recorded_valid_));
    nv_ch_user_data_.clear();
    nv_zbc_colors_.clear();
    nv_zbc_depths_.clear();
    nv_zbc_stencils_.clear();
    pthread_mutex_lock(&save_fs_mtx_);
    save_dirs_initialized_.clear();
    pthread_mutex_unlock(&save_fs_mtx_);
    aoc_changed_ev_ = 0;
    aoc_purchased_ev_ = 0;
    nv_fd_host1x_ch_.clear();
    nv_fd_host1x_sp_.clear();
    host1x_next_sp_ = 30u;
    std::memset(host1x_submitted_syncpt_, 0, sizeof(host1x_submitted_syncpt_));
    pending_host1x_cpu_invals_.clear();
    {
        video::Host1xCallbacks h1x_cbs{};
        h1x_cbs.on_inc_syncpt = [](uint32_t sp_id, uint32_t delta, void* user) {
            auto* self = static_cast<IpcHle*>(user);
            if (!self || delta == 0u) return;
            const uint32_t slot = sp_id % kMaxSyncpoints;
            const uint32_t new_val = __atomic_add_fetch(&self->syncpoints_[slot], delta, __ATOMIC_RELEASE);
            self->MirrorSyncptValue(slot, new_val);
            pthread_mutex_lock(&self->host1x_sp_mtx_);
            pthread_cond_broadcast(&self->host1x_sp_cv_);
            pthread_mutex_unlock(&self->host1x_sp_mtx_);
        };
        h1x_cbs.on_guest_write = [](uint64_t dst_cpu_va, size_t bytes_written, void* user) {
            auto* self = static_cast<IpcHle*>(user);
            if (!self || bytes_written == 0u) return;
            cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), dst_cpu_va, bytes_written);
            pthread_mutex_lock(&self->remap_inval_mtx_);
            if (self->pending_host1x_cpu_invals_.size() < 1024u) {
                self->pending_host1x_cpu_invals_.push_back({dst_cpu_va, static_cast<uint64_t>(bytes_written)});
            }
            pthread_mutex_unlock(&self->remap_inval_mtx_);
        };
        h1x_cbs.user = this;
        host1x_video_->Init(fastmem_base_, h1x_cbs);
    }
    mm_sessions_.clear();
    mm_next_request_id_ = 1u;
    handle_high_water_warned_ = false;
    ipc_calls_ = 0;
    gpfifo_submits_ = 0;
    last_gpu_rec_ms_ = 0.0;
    last_gpu_busy_ms_ = 0.0;
    for (size_t i = 0; i < kGpuRegHashSize; ++i) gpu_reg_hash_[i] = -1;
    for (size_t i = 0; i < kGpuMapBuckets; ++i) gpu_map_buckets_[i].store(-1, std::memory_order_relaxed);
    gpu_map_nodes_.resize(kMaxGpuMapNodes);
    gpu_map_node_used_ = 0;
    gpu_big_map_count_.store(0, std::memory_order_relaxed);
    gpu_map_index_overflow_.store(false, std::memory_order_relaxed);
    gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    std::fill_n(generic_stub_stats_, std::size(generic_stub_stats_), GenericStubStat{});
#ifndef MARIACHII_PUBLIC_BUILD
    hid_defaults_ = {};
    std::memset(prepo_logs_, 0, sizeof(prepo_logs_));
    prepo_log_count_ = 0u;
#endif
    for (size_t i = 0; i < kVi2CmdStatsCap; ++i) vi2_cmd_counts_[i].store(0u, std::memory_order_relaxed);
    vi2_cmd_other_count_.store(0u, std::memory_order_relaxed);
    vi2_log_107_ = 0;
    vi2_log_301_ = 0;
    vi2_log_354_ = 0;
    gpu_reg_count_ = 0;
    gpu_map_count_.store(0, std::memory_order_relaxed);
    gpu_only_region_count_.store(0, std::memory_order_relaxed);
    indexed_map_count_.store(0, std::memory_order_relaxed);
    for (size_t i = 0; i < kMaxDomainObjs; ++i) {
        domain_objs_[i] = DomainObjKind::Root;
        domain_obj_used_[i] = (i < 2u);
        save_fds_[i] = -1;
        save_open_paths_[i].clear();
        save_open_write_[i] = false;
        save_open_mode_[i] = 0u;
        save_file_sizes_[i] = 0ull;
        save_file_size_valid_[i] = false;
    }
    save_open_ids_.clear();
    save_dirs_.clear();
    domain_save_roots_.clear();
    save_info_readers_.clear();
    frame_open_ = false;
    InitDualSense();
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    audio_out_.EnableGameAudioHistory();
#endif
    audio_out_.Init(
        [](uint32_t stereo_frames, void* u) {
            static_cast<IpcHle*>(u)->OnAudioGrainConsumed(stereo_frames);
        },
        this);
}




void IpcHle::SignalStop() {
    pthread_mutex_lock(&vsync_mtx_);
    vsync_stop_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&vsync_cv_);
    pthread_mutex_unlock(&vsync_mtx_);
    {
        bool wake_vi2 = false;
        uint32_t stop_rel = 0;
        pthread_mutex_lock(&vi2_pace_mtx_);
        vi2_pending_flips_.clear();
        stop_rel = vi2_rel_seq_;
        for (auto& l : vi2_layers_) {
            l.held_slots = 0ull;
            if (l.avail_notif < 1024u) {
                vi2_notif_bits_[l.avail_notif >> 5] |= (1u << (l.avail_notif & 31u));
                wake_vi2 = true;
            }
        }
        pthread_mutex_unlock(&vi2_pace_mtx_);
        if (stop_rel != 0u) AdvanceVi2ReleaseSyncpt(stop_rel);
        const uint32_t nev = nx2_vi2_notif_ev_.load(std::memory_order_acquire);
        if (wake_vi2 && nev != 0u && signal_event_fn_) {
            signal_event_fn_(signal_event_ctx_, nev);
        }
    }
    pthread_mutex_lock(&bsd_mtx_);
    bsd_shutdown_ = true;
    pthread_cond_broadcast(&bsd_cv_);
    pthread_mutex_unlock(&bsd_mtx_);
    pthread_mutex_lock(&gpu_mtx_);
    gpu_stop_ = true;
    CancelDisplayRequest();
    pthread_cond_broadcast(&render_cv_);
    pthread_cond_broadcast(&gpu_done_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
    pthread_mutex_lock(&fence_watch_mtx_);
    fence_watch_stop_ = true;
    pthread_cond_broadcast(&fence_watch_cv_);
    pthread_mutex_unlock(&fence_watch_mtx_);
    pthread_mutex_lock(&host1x_sp_mtx_);
    pthread_cond_broadcast(&host1x_sp_cv_);
    pthread_mutex_unlock(&host1x_sp_mtx_);
}

void IpcHle::Shutdown() {
    if (dbg_state_ != nullptr) {
        dbg_state_->hot_wake_fn = nullptr;
        dbg_state_->hot_wake_user = nullptr;
    }
    SignalStop();
    if (gpu_thread_started_) {
        pthread_join(gpu_thread_, nullptr);
        gpu_thread_started_ = false;
    }
    if (render_started_) {
        pthread_join(render_thread_, nullptr);
        render_started_ = false;
        stage1_->SetDrawPrefixCallback(nullptr, nullptr);
    }
    if (fence_watch_started_) {
        pthread_join(fence_watch_thread_, nullptr);
        fence_watch_started_ = false;
    }
    // A final present can still use the IPC hooks and flip observer after the renderer exits.
    if (recorder_ != nullptr) {
        recorder_->ShutdownPresentation();
        recorder_ = nullptr;
    }
    platform::StopFlipObserver();
    keyboard_.Reset();
    if (guest_mem_ != nullptr) {
        guest_mem_->EndSceneTransitionReclaim();
    }
#ifndef MARIACHII_PUBLIC_BUILD
    mboot_recorder_->Stop();
    if (dbg_state_ != nullptr) {
        pthread_mutex_lock(&dbg_state_->mtx);
        if (dbg_state_->mboot_user == this) {
            dbg_state_->mboot_user = nullptr;
            dbg_state_->mboot_export_fn = nullptr;
            dbg_state_->mboot_status_fn = nullptr;
            dbg_state_->mboot_stop_fn = nullptr;
        }
        pthread_mutex_unlock(&dbg_state_->mtx);
    }
#endif
    {
        std::unordered_map<uint32_t, std::shared_ptr<VdecSession>> sessions;
        pthread_mutex_lock(&vdec_sessions_mtx_);
        sessions.swap(vdec_sessions_);
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        for (auto& kv : sessions) {
            if (kv.second) kv.second->engine.Shutdown();
        }
    }
    host1x_video_->Shutdown();
    nv_fd_host1x_ch_.clear();
    nv_fd_host1x_sp_.clear();
    audio_out_.Shutdown();
    pthread_mutex_lock(&audsmx_mtx_);
    audsmx_streams_.clear();
    audsmx_dom_to_id_.clear();
    audsmx_handle_to_id_.clear();
    audsmx_mix_r_ = audsmx_mix_w_ = audsmx_mix_cnt_ = 0;
    pthread_mutex_unlock(&audsmx_mtx_);
    hwopus_pool_->Shutdown();
    hwacod_managers_.clear();
    pthread_mutex_lock(&audout_mtx_);
    audout_sessions_.clear();
    audout_last_channels_ = 2u;
    pthread_mutex_unlock(&audout_mtx_);
    ShutdownHid();
    mounted_data_romfs_.clear();
    std::memset(domain_romfs_, 0, sizeof(domain_romfs_));
    std::fill_n(domain_romfs_meta_, kMaxDomainObjs, DomainRomFsMeta{});
    nup_ = nullptr;
    display_version_ = "1.0.0";
    system_language_ = 0;
    supported_languages_ = 0;
    nv_fd_kind_.clear();
    nv_as_state_.clear();
    nv_is_ounce_d8_ = false;
    nv_nvmap_handles_.clear();
    nv_as_mappings_.clear();
    bt_ble_event_ = 0;
    btm_ble_event_ = 0;
    bcat_progress_ev_ = 0;
    am_hdcp_ev_ = 0;
    // All guest threads have joined. A session can end without domain
    // closes, including after an interrupted restore. Only opened slots own
    // a path and a descriptor (the fd array is zero before the first Init).
    for (size_t i = 2; i < kMaxDomainObjs; ++i) {
        if (!save_open_paths_[i].empty() && save_fds_[i] >= 0) ::close(save_fds_[i]);
        save_fds_[i] = -1;
        save_open_paths_[i].clear();
        save_open_write_[i] = false;
        save_open_mode_[i] = 0u;
        save_file_sizes_[i] = 0ull;
        save_file_size_valid_[i] = false;
    }
    save_open_ids_.clear();
    save_dirs_.clear();
    domain_save_roots_.clear();
    save_info_readers_.clear();
    vi_vsync_ev_.store(0u, std::memory_order_release);
}



void IpcHle::PopulateSharedMemory(uint32_t handle, uint64_t guest_va, size_t size) {
    if (!fastmem_base_ || guest_va == 0 || size == 0) return;
    if (handle == kHidShmemHandle) {
        PopulateHidSharedMemory(guest_va, size);
    } else if (handle == kTimeShmemHandle && size >= 0x1000) {
        auto* base = fastmem_base_ + guest_va;
        std::memset(base, 0, 0x1000);
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        const int64_t epoch = static_cast<int64_t>(ts.tv_sec);
        const uint64_t up_ns = platform::NowNs();
        const int64_t up_s = static_cast<int64_t>(up_ns / 1'000'000'000ull);
        const int64_t clk_ofs = epoch - up_s;
        const uint32_t even_cnt = 2u;
        // 0x00: steady_time_points (counter + 2 x 24B SteadyClockTimePoint; time_point in ns)
        std::memcpy(base + 0x00, &even_cnt, 4);
        std::memcpy(base + 0x08, &up_ns, 8);
        base[0x08 + 8] = 1; // source_id[0] = 1 (slot 0)
        std::memcpy(base + 0x20, &up_ns, 8);
        base[0x20 + 8] = 1; // source_id[0] = 1 (slot 1)
        // 0x38: local_system_clock_contexts (counter + 2 x 32B SystemClockContext; offset/tp in s)
        std::memcpy(base + 0x38, &even_cnt, 4);
        std::memcpy(base + 0x40, &clk_ofs, 8);
        std::memcpy(base + 0x48, &up_s, 8);
        base[0x40 + 16] = 1;
        std::memcpy(base + 0x60, &clk_ofs, 8);
        std::memcpy(base + 0x68, &up_s, 8);
        base[0x60 + 16] = 1;
        // 0x80: network_system_clock_contexts
        std::memcpy(base + 0x80, &even_cnt, 4);
        std::memcpy(base + 0x88, &clk_ofs, 8);
        std::memcpy(base + 0x90, &up_s, 8);
        base[0x88 + 16] = 1;
        std::memcpy(base + 0xA8, &clk_ofs, 8);
        std::memcpy(base + 0xB0, &up_s, 8);
        base[0xA8 + 16] = 1;
        // 0xC8: automatic_corrections, 0xD0: continuous_adjustment_time_points (counter + 2 x 0x38B)
        std::memcpy(base + 0xC8, &even_cnt, 4);
        std::memcpy(base + 0xD0, &even_cnt, 4);
        // ContinuousAdjustmentTimePoint: {rtc_offset(+0), diff_scale(+8), shift_amount(+16), lower(+24), upper(+32), clock_source_id(+40)}
        base[0xD8 + 0x28] = 1;  // clock_source_id[0] = 1 (slot 0)
        base[0x110 + 0x28] = 1; // clock_source_id[0] = 1 (slot 1)
        platform::Log("time: populated 4 KiB time shared memory at 0x%llx (epoch=%lld)",
                      static_cast<unsigned long long>(guest_va), static_cast<long long>(epoch));
    } else if (handle == kPlBuiltInFontShmemHandle) {
        ScopedLock lock(ipc_mtx_);
        EnsurePlFontsLoaded();
        auto* base = fastmem_base_ + guest_va;
        const size_t copy_n = std::min(size, pl_font_bytes_.size());
        if (copy_n > 0) std::memcpy(base, pl_font_bytes_.data(), copy_n);
        if (size > copy_n) std::memset(base + copy_n, 0, size - copy_n);
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), guest_va, size);
        platform::Log("pl: populated built-in font shared memory at 0x%llx (%zu bytes, font=%zu bytes)",
                      static_cast<unsigned long long>(guest_va), size, copy_n);
    } else if (handle == kPlSharedFontShmemHandle && size > 8u) {
        ScopedLock lock(ipc_mtx_);
        EnsurePlFontsLoaded();
        auto* base = fastmem_base_ + guest_va;
        const size_t font_n = std::min(size - 8u, pl_font_bytes_.size());
        const uint32_t expected_result = 0x7F9A0218u;
        const uint32_t expected_magic = 0x36F81A1Eu;
        const uint32_t key = expected_result ^ expected_magic;
        auto bswap32 = [](uint32_t v) -> uint32_t {
            return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | ((v >> 24) & 0xFFu);
        };
        const uint32_t hdr[2] = {
            bswap32(expected_result),
            bswap32(static_cast<uint32_t>(font_n)) ^ key,
        };
        std::memcpy(base, hdr, 8);
        if (font_n > 0) std::memcpy(base + 8, pl_font_bytes_.data(), font_n);
        const size_t zero_end = std::min(size, font_n + 8u + 0x1000u);
        if (zero_end > font_n + 8u) std::memset(base + font_n + 8u, 0, zero_end - (font_n + 8u));
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), guest_va, zero_end);
        platform::Log("pl: populated Switch 1 shared font memory at 0x%llx (%zu bytes, font=%zu bytes)",
                      static_cast<unsigned long long>(guest_va), size, font_n);
    } else if (handle == kIrsShmemHandle) {
        const size_t clr = size < kIrsShmemSize ? size : kIrsShmemSize;
        std::memset(fastmem_base_ + guest_va, 0, clr);
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), guest_va, clr);
        platform::Log("irs: populated shared memory at 0x%llx (%zu bytes)",
                      static_cast<unsigned long long>(guest_va), clr);
    }
}




const loader::VirtualRomFs* IpcHle::GetOrMountDataRomFs(uint64_t data_id) {
    if (auto it = mounted_data_romfs_.find(data_id); it != mounted_data_romfs_.end()) {
        return it->second.get();
    }
    if (data_id == program_id_ && vromfs_ != nullptr && vromfs_->IsMounted()) {
        return vromfs_;
    }
    if (nup_ != nullptr && nup_->IsOpen()) {
        auto collect_layers = [&](uint64_t target_tid) -> std::vector<uint32_t> {
            uint32_t best_base_dir = loader::NupArchive::kNoDir;
            uint32_t best_base_ver = 0;
            uint32_t best_upd_dir = loader::NupArchive::kNoDir;
            uint32_t best_upd_ver = 0;
            for (const auto& p : nup_->Packages()) {
                if (p.title_id != target_tid || p.romfs_dir == loader::NupArchive::kNoDir) continue;
                if (p.kind == loader::NupArchive::kPkgUpdate) {
                    if (best_upd_dir == loader::NupArchive::kNoDir || p.version >= best_upd_ver) {
                        best_upd_dir = p.romfs_dir;
                        best_upd_ver = p.version;
                    }
                } else {
                    if (best_base_dir == loader::NupArchive::kNoDir || p.version >= best_base_ver) {
                        best_base_dir = p.romfs_dir;
                        best_base_ver = p.version;
                    }
                }
            }
            std::vector<uint32_t> layers;
            if (best_base_dir != loader::NupArchive::kNoDir) layers.push_back(best_base_dir);
            if (best_upd_dir != loader::NupArchive::kNoDir) layers.push_back(best_upd_dir);
            return layers;
        };
        std::vector<uint32_t> layers = collect_layers(data_id);
        if (layers.empty() && ((data_id >> 56) & 0xFFu) == 0x04u) {
            const uint64_t sw1_id = (data_id & 0x00FFFFFFFFFFFFFFull) | 0x0100000000000000ull;
            layers = collect_layers(sw1_id);
        }
        if (!layers.empty()) {
            auto fs = std::make_unique<loader::VirtualRomFs>();
            if (fs->MountNupLayers(nup_, layers)) {
                const loader::VirtualRomFs* ptr = fs.get();
                platform::Log("fsp: mounted data storage %016llX (%zu layers, %zu files, %.1f MiB)",
                              static_cast<unsigned long long>(data_id), layers.size(), ptr->FileCount(),
                              static_cast<double>(ptr->TotalSize()) / (1024.0 * 1024.0));
                mounted_data_romfs_.emplace(data_id, std::move(fs));
                return ptr;
            }
        }
    }
    if (auto synth = loader::SynthesizeSystemArchive(data_id)) {
        const loader::VirtualRomFs* ptr = synth.get();
        platform::Log("fsp: mounted synthetic system data %016llX (%zu files, %llu bytes)",
                      static_cast<unsigned long long>(data_id), ptr->FileCount(),
                      static_cast<unsigned long long>(ptr->TotalSize()));
        mounted_data_romfs_.emplace(data_id, std::move(synth));
        return ptr;
    }
    return nullptr;
}

const loader::VirtualRomFs* IpcHle::GetOrMountProgramIndexRomFs(uint8_t program_index) {
    const uint64_t key = 0xFF00000000000000ull | static_cast<uint64_t>(program_index);
    if (auto it = mounted_data_romfs_.find(key); it != mounted_data_romfs_.end()) {
        return it->second.get();
    }
    if (nup_ == nullptr || !nup_->IsOpen()) return nullptr;
    const std::vector<uint32_t> layers = nup_->FindProgramRomFsLayers(program_index);
    if (layers.empty()) return nullptr;
    if (layers == nup_->Selected().romfs_layers && vromfs_ != nullptr && vromfs_->IsMounted()) {
        return vromfs_;
    }
    auto fs = std::make_unique<loader::VirtualRomFs>();
    if (!fs->MountNupLayers(nup_, layers)) return nullptr;
    const loader::VirtualRomFs* ptr = fs.get();
    platform::Log("fsp: mounted program-index=%u storage (%zu layers, %zu files, %.1f MiB)",
                  static_cast<unsigned>(program_index), layers.size(), ptr->FileCount(),
                  static_cast<double>(ptr->TotalSize()) / (1024.0 * 1024.0));
    mounted_data_romfs_.emplace(key, std::move(fs));
    return ptr;
}




uint32_t IpcHle::AllocHandle(ServiceKind kind) {
    uint32_t free_idx = 0;
    uint32_t active = 0;
    for (uint32_t i = 1; i < kMaxHandles; ++i) {
        if (handles_[i] == ServiceKind::None) {
            if (free_idx == 0) free_idx = i;
        } else {
            ++active;
        }
    }
    if (free_idx != 0) {
        handles_[free_idx] = kind;
        handle_is_domain_[free_idx] = false;
        handle_name_[free_idx][0] = '\0';
        if (!handle_high_water_warned_ && active + 1u > 512u) {
            handle_high_water_warned_ = true;
            platform::Log("ipc: WARNING active handle count reached %u/%zu (kind=%u)",
                          active + 1u, kMaxHandles, static_cast<unsigned>(kind));
        }
        return 0x10000u + free_idx;
    }
    static bool s_exhaust_logged = false;
    if (!s_exhaust_logged) {
        s_exhaust_logged = true;
        uint32_t by_kind[32]{};
        for (uint32_t i = 1; i < kMaxHandles; ++i) {
            const uint32_t k = static_cast<uint32_t>(handles_[i]);
            if (k < 32u) ++by_kind[k];
        }
        platform::Log("ipc: ERROR handle table exhausted (%zu handles)! hid=%u nv=%u fsp=%u am=%u gsv=%u vdec=%u pctl=%u gen=%u",
                      kMaxHandles,
                      by_kind[static_cast<uint32_t>(ServiceKind::Hid)],
                      by_kind[static_cast<uint32_t>(ServiceKind::NvDrv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::FspSrv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Am)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Nx2Gsv)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Nx2Video)],
                      by_kind[static_cast<uint32_t>(ServiceKind::Pctl)],
                      by_kind[static_cast<uint32_t>(ServiceKind::GenericStub)]);
    }
    return 0;
}

ServiceKind IpcHle::LookupHandle(uint32_t handle) const {
    if (handle <= 0x10000u || handle >= 0x10000u + kMaxHandles) {
        return ServiceKind::None;
    }
    return handles_[handle - 0x10000u];
}

uint64_t IpcHle::ConnectToNamedPort(uint32_t* out_handle, uint64_t name_guest_va) {
    ScopedLock lock(ipc_mtx_);
    char name[32]{};
    std::memcpy(name, fastmem_base_ + name_guest_va, sizeof(name) - 1);
    if (std::strcmp(name, "sm:") == 0) {
        const uint32_t h = AllocHandle(ServiceKind::Sm);
        if (h == 0) return kResultInvalidHandle;
        *out_handle = h;
        platform::Log("ipc: ConnectToNamedPort(\"sm:\") -> handle 0x%x", h);
#ifndef MARIACHII_PUBLIC_BUILD
        if (mboot_recorder_->IsRecording()) {
            mboot_recorder_->RecordConnectPort(name, kResultSuccess, h);
        }
#endif
        return kResultSuccess;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    if (mboot_recorder_->IsRecording()) {
        mboot_recorder_->RecordConnectPort(name, kResultNotFound, 0u);
    }
#endif
    return kResultNotFound;
}

uint64_t IpcHle::CloseHandle(uint32_t handle) {
    ScopedLock lock(ipc_mtx_);
    if (handle >= 0x20000u && handle < 0x60000u) return kResultSuccess; // shmem, thread, tmem, event
    if (handle <= 0x10000u || handle >= 0x10000u + kMaxHandles) {
        return kResultInvalidHandle;
    }
    if (handles_[handle - 0x10000u] == ServiceKind::AudSmx) {
        pthread_mutex_lock(&audsmx_mtx_);
        auto it = audsmx_handle_to_id_.find(handle);
        if (it != audsmx_handle_to_id_.end()) {
            const uint32_t sid = it->second;
            audsmx_handle_to_id_.erase(it);
            auto sit = audsmx_streams_.find(sid);
            if (sit != audsmx_streams_.end()) {
                sit->second->open = false;
                sit->second->engaged = false;
                audsmx_streams_.erase(sit);
            }
        }
        pthread_mutex_unlock(&audsmx_mtx_);
    }
    if (handles_[handle - 0x10000u] == ServiceKind::AudOut) {
        uint32_t dead_ev = 0u;
        pthread_mutex_lock(&audout_mtx_);
        auto ait = audout_sessions_.find(static_cast<uint64_t>(handle));
        if (ait != audout_sessions_.end()) {
            dead_ev = ait->second->event_handle;
            audout_sessions_.erase(ait);
        }
        for (auto it = audout_sessions_.begin(); it != audout_sessions_.end(); ) {
            if ((it->first >> 32) == static_cast<uint64_t>(handle)) {
                if (it->second->event_handle != 0u && clear_event_fn_) {
                    clear_event_fn_(signal_event_ctx_, it->second->event_handle);
                }
                it = audout_sessions_.erase(it);
            } else {
                ++it;
            }
        }
        pthread_mutex_unlock(&audout_mtx_);
        if (dead_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, dead_ev);
    }
    if (handles_[handle - 0x10000u] == ServiceKind::AudRen &&
        std::strcmp(handle_name_[handle - 0x10000u], "audren:s") == 0) {
        audren_started_.store(false, std::memory_order_release);
        audren_has_updated_.store(false, std::memory_order_release);
        audren_grains_since_update_.store(0u, std::memory_order_release);
        const uint32_t old_ev = audren_event_handle_.exchange(0u, std::memory_order_acq_rel);
        if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
        pthread_mutex_lock(&audren_mtx_);
        audren_mixer_->SetStarted(false);
        audio_out_.ClearAux();
        pthread_mutex_unlock(&audren_mtx_);
    }
    if (handles_[handle - 0x10000u] == ServiceKind::Nx2Video) {
        std::shared_ptr<VdecSession> dead;
        pthread_mutex_lock(&vdec_sessions_mtx_);
        auto vit = vdec_sessions_.find(handle);
        if (vit != vdec_sessions_.end()) {
            dead = std::move(vit->second);
            vdec_sessions_.erase(vit);
        }
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        if (dead) {
            pthread_mutex_lock(&dead->ready_mtx);
            dead->ready_running = false;
            const uint32_t vev = dead->event_handle.load(std::memory_order_acquire);
            if (vev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, vev);
            pthread_mutex_unlock(&dead->ready_mtx);
            dead->engine.Shutdown();
        }
    }
    if (handles_[handle - 0x10000u] == ServiceKind::GenericStub &&
        std::strcmp(handle_name_[handle - 0x10000u], "nifm:req") == 0) {
        if (auto it = nifm_requests_.find(handle); it != nifm_requests_.end()) {
            FreeEventHandle(it->second.ev0);
            FreeEventHandle(it->second.ev1);
            nifm_requests_.erase(it);
        }
    }
    handles_[handle - 0x10000u] = ServiceKind::None;
    handle_is_domain_[handle - 0x10000u] = false;
    handle_name_[handle - 0x10000u][0] = '\0';
#ifndef MARIACHII_PUBLIC_BUILD
    if (mboot_recorder_->IsRecording()) {
        mboot_recorder_->RecordCloseHandle(handle, kResultSuccess);
    }
#endif
    return kResultSuccess;
}


uint64_t IpcHle::SendSyncRequest(uint32_t session_handle, uint64_t tls_guest_va,
                                 uint32_t caller_core_id, uint32_t caller_thread_handle,
                                 cpu::CpuState* caller_state) {
    ScopedLock lock(ipc_mtx_);
    ++ipc_calls_;
    const ServiceKind svc = LookupHandle(session_handle);
    if (svc == ServiceKind::None) {
        return kResultInvalidHandle;
    }
    const uint32_t svc_idx = static_cast<uint32_t>(svc);
    if (svc_idx < 32u) ++svc_counts_[svc_idx];
    const uint32_t slot = session_handle - 0x10000u;
    const bool is_aoc = svc == ServiceKind::Aoc || svc == ServiceKind::AocPurchaseEvent;
    const bool is_domain = handle_is_domain_[slot];

    auto* tls = reinterpret_cast<uint32_t*>(fastmem_base_ + tls_guest_va);
    const uint32_t msg_type = tls[0] & 0xFFFFu;
#ifdef MARIACHII_PUBLIC_BUILD
    (void)caller_core_id;
    (void)caller_thread_handle;
#else
    ipc_call_was_stub_ = false;
    struct IpcMcrashGuard {
        const uint32_t* tls;
        bool& was_stub;
        uint32_t msg_type;
        uint32_t core_id;
        uint32_t th;
        platform::mcrash::RecordKind kind;
        uint32_t cmd_id;
        uint32_t handle_or_obj;
        uint64_t in_args[4];
        char svc_name[16];
        ~IpcMcrashGuard() {
            uint32_t res = 0u;
            uint64_t out_args[2]{0ull, 0ull};
            if (msg_type >= 16u) {
                uint32_t w = 2u;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[w++];
                    if (sh & 1u) w += 2u;
                    w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                if (w < 64u) res = tls[w];
                if (w + 1u < 64u) out_args[0] = tls[w + 1u];
                if (w + 2u < 64u) out_args[1] = tls[w + 2u];
            } else {
                for (uint32_t w = 2u; w < 48u; ++w) {
                    if (tls[w] == kSfcoMagic) {
                        res = tls[w + 2u];
                        if (w + 4u < 64u) out_args[0] = tls[w + 4u];
                        if (w + 5u < 64u) out_args[1] = tls[w + 5u];
                        break;
                    }
                }
            }
            uint16_t fl = was_stub ? platform::mcrash::kRecordFlagStub : 0u;
            if (res != 0u) fl |= platform::mcrash::kRecordFlagFailed;
            platform::mcrash::RecordSvcIpc(kind, core_id, th, cmd_id, handle_or_obj, res, fl,
                                           in_args, out_args, svc_name);
        }
    } mcrash_ipc_guard{tls, ipc_call_was_stub_, msg_type, caller_core_id, caller_thread_handle,
                       platform::mcrash::RecordKind::Cmif, 0u, session_handle, {0, 0, 0, 0}, {}};
    {
        const char* sname = handle_name_[slot][0] ? handle_name_[slot] : "?";
        std::strncpy(mcrash_ipc_guard.svc_name, sname, sizeof(mcrash_ipc_guard.svc_name) - 1u);
        mcrash_ipc_guard.svc_name[sizeof(mcrash_ipc_guard.svc_name) - 1u] = '\0';
        if (msg_type >= 16u) {
            mcrash_ipc_guard.kind = platform::mcrash::RecordKind::Tipc;
            mcrash_ipc_guard.cmd_id = msg_type - 16u;
            uint32_t tw = 2u;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[tw++];
                if (sh & 1u) tw += 2u;
                tw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t nss = (tls[0] >> 16) & 0xFu;
            const uint32_t nsb = (tls[0] >> 20) & 0xFu;
            const uint32_t nrb = (tls[0] >> 24) & 0xFu;
            const uint32_t neb = (tls[0] >> 28) & 0xFu;
            tw += nss * 2u + (nsb + nrb + neb) * 3u;
            for (uint32_t i = 0u; i < 4u && tw + i < 64u; ++i) mcrash_ipc_guard.in_args[i] = tls[tw + i];
        } else if (msg_type == 2u || msg_type == 15u) {
            mcrash_ipc_guard.kind = platform::mcrash::RecordKind::Control;
            mcrash_ipc_guard.cmd_id = msg_type;
        } else {
            uint32_t sp = 0u;
            for (uint32_t w = 2u; w < 48u; ++w) {
                if (tls[w] == kSfciMagic) {
                    sp = w;
                    break;
                }
            }
            if (sp != 0u) {
                mcrash_ipc_guard.cmd_id = tls[sp + 2u];
                for (uint32_t i = 0u; i < 4u && sp + 4u + i < 64u; ++i) {
                    mcrash_ipc_guard.in_args[i] = tls[sp + 4u + i];
                }
                if (msg_type == 5u || msg_type == 7u) {
                    mcrash_ipc_guard.kind = platform::mcrash::RecordKind::Control;
                } else if (svc == ServiceKind::NvDrv &&
                           (mcrash_ipc_guard.cmd_id == 1u || mcrash_ipc_guard.cmd_id == 11u || mcrash_ipc_guard.cmd_id == 12u)) {
                    mcrash_ipc_guard.kind = platform::mcrash::RecordKind::NvIoctl;
                } else if (is_domain) {
                    mcrash_ipc_guard.kind = platform::mcrash::RecordKind::Domain;
                    if (sp >= 4u) mcrash_ipc_guard.handle_or_obj = tls[sp - 3u];
                }
            } else if (is_domain) {
                mcrash_ipc_guard.kind = platform::mcrash::RecordKind::Domain;
                mcrash_ipc_guard.cmd_id = 0xFFFF0002u;
            }
        }
    }
#endif

#ifndef MARIACHII_PUBLIC_BUILD
    struct MbootSyncGuard {
        IpcHle* self = nullptr;
        const uint32_t* tls = nullptr;
        ServiceKind svc = ServiceKind::None;
        bool active = false;
        bool is_domain = false;
        bool is_tipc = false;
        uint32_t msg_type = 0u;
        uint32_t session_handle = 0u;
        uint32_t cmd_id = 0u;
        uint32_t dom_obj_id = 0u;
        uint32_t nv_ioctl_code = 0u;
        uint32_t nv_fd = 0u;
        uint64_t b_out_addr = 0ull;
        uint64_t b_out_sz = 0ull;
        uint64_t b_inl_addr = 0ull;
        uint64_t b_inl_sz = 0ull;
        MbootEvent ev{};

        static uint64_t DecodeBufAddr(uint32_t lo, uint32_t hi_word) {
            const uint64_t hi32 = static_cast<uint64_t>((hi_word >> 28) & 0xFu);
            const uint64_t mid3 = static_cast<uint64_t>((hi_word >> 2) & 0x7u);
            return static_cast<uint64_t>(lo) | (hi32 << 32) | (mid3 << 36);
        }
        static uint64_t DecodeBufSize(uint32_t sz_lo, uint32_t hi_word) {
            const uint64_t sz_hi = static_cast<uint64_t>((hi_word >> 24) & 0xFu);
            return static_cast<uint64_t>(sz_lo) | (sz_hi << 32);
        }
        static uint64_t DecodeXAddr(uint32_t w0, uint32_t lo) {
            const uint64_t hi32 = static_cast<uint64_t>((w0 >> 12) & 0xFu);
            const uint64_t hi36 = static_cast<uint64_t>((w0 >> 6) & 0x7u);
            return static_cast<uint64_t>(lo) | (hi32 << 32) | (hi36 << 36);
        }

        void Begin(IpcHle* s, uint32_t sh, const uint32_t* t, ServiceKind k, bool dom, uint32_t mt) {
            if (!s->mboot_recorder_->IsRecording()) return;
            if (mt == 15u) return;
            // Filter strictly to deterministic boot-choreography services (zero ROM/save/audio bulk data).
            switch (k) {
            case ServiceKind::Sm:
            case ServiceKind::NvDrv:
            case ServiceKind::Nx2Gpu:
            case ServiceKind::Nx2Gsv:
            case ServiceKind::Am:
            case ServiceKind::AudOut:
            case ServiceKind::AudRen:
            case ServiceKind::Set:
            case ServiceKind::Apm:
            case ServiceKind::Account:
            case ServiceKind::Pctl:
            case ServiceKind::Hid:
            case ServiceKind::Vi:
            case ServiceKind::Nx2Vi2:
            case ServiceKind::FspSrv:
                break;
            default:
                return;
            }

            self = s;
            tls = t;
            svc = k;
            is_domain = dom;
            is_tipc = (mt >= 16u);
            msg_type = mt;
            session_handle = sh;

            const uint32_t num_x = (t[0] >> 16) & 0xFu;
            const uint32_t num_a = (t[0] >> 20) & 0xFu;
            const uint32_t num_b = (t[0] >> 24) & 0xFu;
            const uint32_t num_w = (t[0] >> 28) & 0xFu;

            uint32_t w = 2u;
            if ((t[1] >> 31) & 1u) {
                const uint32_t hdr = t[w++];
                if (hdr & 1u) w += 2u;
                w += ((hdr >> 1) & 0xFu) + ((hdr >> 5) & 0xFu);
            }
            const uint32_t x_off = w;
            w += num_x * 2u;
            const uint32_t a_off = w;
            w += num_a * 3u;
            const uint32_t b_off = w;
            w += num_b * 3u + num_w * 3u;

            if (is_tipc) {
                cmd_id = mt - 16u;
                if (k == ServiceKind::Nx2Vi2 && (cmd_id == 228u || cmd_id == 229u || cmd_id == 212u)) return;
            } else if (mt == 5u || mt == 2u || mt == 7u) {
                // Control (ConvertCurrentObjectToDomain / QueryPointerBufferSize / CloneCurrentObject)
                cmd_id = 0u;
                for (uint32_t i = w; i + 3u < 64u; ++i) {
                    if (t[i] == kSfciMagic) { cmd_id = t[i + 2u]; break; }
                }
            } else {
                uint32_t sp = 0u;
                for (uint32_t i = w; i + 3u < 64u; ++i) {
                    if (t[i] == kSfciMagic) { sp = i; break; }
                }
                if (sp == 0u) {
                    if (dom && k == ServiceKind::FspSrv) return;
                } else {
                    cmd_id = t[sp + 2u];
                    if (dom && sp >= 4u) dom_obj_id = t[sp - 3u];
                }
                if (k == ServiceKind::FspSrv) return; // only domain-control calls recorded for fsp-srv
                if (k == ServiceKind::Vi && dom && dom_obj_id > 1u && cmd_id <= 3u) return; // binder TransactParcel
                if (k == ServiceKind::AudOut &&
                    (std::strcmp(s->handle_name_[sh - 0x10000u], "audout:s") == 0 || (dom && dom_obj_id > 1u)) &&
                    (cmd_id == 3u || cmd_id == 4u || cmd_id == 7u || cmd_id == 8u)) return;
                // Filter renderer updates and repeated state polling only on those interfaces.
                // Other objects reuse the same command IDs to open sessions and storage accessors.
                if (k == ServiceKind::AudRen && (cmd_id == 4u || cmd_id == 10u) &&
                    std::strcmp(s->handle_name_[sh - 0x10000u], "audren:s") == 0) return;
                if (k == ServiceKind::Am && dom && dom_obj_id < kMaxDomainObjs &&
                    s->domain_objs_[dom_obj_id] == DomainObjKind::AmCommonStateGetter &&
                    (cmd_id == 0u || cmd_id == 1u || cmd_id == 9u)) {
                    if (s->mboot_am_poll_count_ >= 8u) return;
                    ++s->mboot_am_poll_count_;
                }
                if (k == ServiceKind::NvDrv && (cmd_id == 1u || cmd_id == 11u || cmd_id == 12u) && sp != 0u && sp + 6u < 64u) {
                    nv_fd = t[sp + 4u];
                    nv_ioctl_code = t[sp + 5u] & 0xFFFFu;
                    // SubmitGpfifo is recorded as GpfifoValidate; skip blocking syncpt waits & host1x video submits.
                    if (nv_ioctl_code == 0x4808u || nv_ioctl_code == 0x481Bu ||
                        nv_ioctl_code == 0x001Du || nv_ioctl_code == 0x001Eu || nv_ioctl_code == 0x0001u) {
                        return;
                    }
                }
            }

            ev = {};
            ev.session_handle = sh;
            ev.aux0 = dom ? dom_obj_id : static_cast<uint32_t>(k);
            ev.aux1 = (k == ServiceKind::NvDrv && nv_ioctl_code != 0u) ? nv_ioctl_code : cmd_id;
            ev.flags = (dom ? kMbootEvDomain : 0u) | (is_tipc ? kMbootEvTipc : 0u) |
                       ((k == ServiceKind::NvDrv && (nv_ioctl_code != 0u || cmd_id == 2u || cmd_id == 4u)) ? kMbootEvNvIoctl : 0u);
            if (mt == 2u) ev.expected_rc = kResultSessionClosed;

            uint32_t last_nz = 0u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                if (t[i] != 0u) last_nz = i + 1u;
            }
            ev.tls_in.assign(t, t + last_nz);

            // Capture bounded A (send) and X (static send) input buffers before SendSyncRequest mutates TLS.
            for (uint32_t i = 0u; i < num_a && a_off + i * 3u + 2u < 64u; ++i) {
                const uint32_t sz_lo = t[a_off + i * 3u + 0u];
                const uint32_t addr_lo = t[a_off + i * 3u + 1u];
                const uint32_t hi = t[a_off + i * 3u + 2u];
                const uint64_t addr = DecodeBufAddr(addr_lo, hi);
                const uint64_t sz = DecodeBufSize(sz_lo, hi);
                if (addr >= 0x100000ull && sz > 0ull && sz <= kMbootMaxInBufBytes) {
                    MbootInBuf b{};
                    b.desc_type = 0u;
                    b.desc_idx = static_cast<uint8_t>(i);
                    b.data.resize(static_cast<size_t>(sz));
                    std::memcpy(b.data.data(), s->fastmem_base_ + addr, static_cast<size_t>(sz));
                    ev.in_bufs.push_back(std::move(b));
                }
            }
            for (uint32_t i = 0u; i < num_x && x_off + i * 2u + 1u < 64u; ++i) {
                const uint32_t w0 = t[x_off + i * 2u + 0u];
                const uint32_t lo = t[x_off + i * 2u + 1u];
                const uint64_t addr = DecodeXAddr(w0, lo);
                const uint64_t sz = static_cast<uint64_t>((w0 >> 16) & 0xFFFFu);
                if (addr >= 0x100000ull && sz > 0ull && sz <= kMbootMaxInBufBytes) {
                    MbootInBuf b{};
                    b.desc_type = 1u;
                    b.desc_idx = static_cast<uint8_t>(i);
                    b.data.resize(static_cast<size_t>(sz));
                    std::memcpy(b.data.data(), s->fastmem_base_ + addr, static_cast<size_t>(sz));
                    ev.in_bufs.push_back(std::move(b));
                }
            }
            // Remember B / C (receive) buffer locations for NVDRV post-condition extraction.
            if (num_b >= 1u && b_off + 2u < 64u) {
                b_out_sz = DecodeBufSize(t[b_off + 0u], t[b_off + 2u]);
                b_out_addr = DecodeBufAddr(t[b_off + 1u], t[b_off + 2u]);
            }
            // Only Ioctl3 writes an inline receive buffer.
            if (k == ServiceKind::NvDrv && cmd_id == 12u && num_b >= 2u && b_off + 5u < 64u) {
                b_inl_sz = DecodeBufSize(t[b_off + 3u], t[b_off + 5u]);
                b_inl_addr = DecodeBufAddr(t[b_off + 4u], t[b_off + 5u]);
            }
            const uint32_t c_flags = (t[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            const uint32_t raw_words = t[1] & 0x3FFu;
            const uint32_t c_off = b_off + num_b * 3u + num_w * 3u + raw_words;
            auto decode_c = [&](uint32_t idx, uint64_t* oa, uint64_t* osz) {
                const uint32_t p = c_off + idx * 2u;
                if (p + 1u < 64u) {
                    *oa = static_cast<uint64_t>(t[p]) | (static_cast<uint64_t>(t[p + 1u] & 0xFFFFu) << 32);
                    *osz = static_cast<uint64_t>((t[p + 1u] >> 16) & 0xFFFFu);
                }
            };
            if (k == ServiceKind::NvDrv && cmd_id == 12u) {
                if (b_out_sz == 0u && num_c > 0u) decode_c(0u, &b_out_addr, &b_out_sz);
                if (b_inl_sz == 0u && num_c > 1u) decode_c(1u, &b_inl_addr, &b_inl_sz);
                if (b_inl_sz == 0u && num_c == 1u && b_out_sz != 0u && num_b > 0u) decode_c(0u, &b_inl_addr, &b_inl_sz);
            } else if (b_out_sz == 0u && num_c > 0u) {
                decode_c(0u, &b_out_addr, &b_out_sz);
            }
            active = true;
        }

        ~MbootSyncGuard() {
            if (!active || self == nullptr || tls == nullptr) return;
            if (!self->mboot_recorder_->IsRecording()) return;

            // Extract returned copy/move handles from outgoing TLS descriptor header.
            uint32_t w = 2u;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[w++];
                if (sh & 1u) w += 2u;
                const uint32_t nc = (sh >> 1) & 0xFu;
                const uint32_t nm = (sh >> 5) & 0xFu;
                for (uint32_t i = 0u; i < nc && w + i < 64u; ++i) ev.rec_out_handles.push_back(tls[w + i]);
                w += nc;
                for (uint32_t i = 0u; i < nm && w + i < 64u; ++i) ev.rec_out_handles.push_back(tls[w + i]);
                w += nm;
            }

            if (is_tipc) {
                if (w < 64u) ev.expected_ipc_res = tls[w];
                if (svc == ServiceKind::Nx2Gpu && cmd_id == 101u && w + 1u < 64u) {
                    ev.post.kind = MbootPostKind::Nx2GpuReg;
                    ev.post.rec_id = tls[w + 1u];
                } else if (svc == ServiceKind::Nx2Gsv &&
                           (cmd_id == 111u || cmd_id == 429u || cmd_id == 911u) && w + 1u < 64u) {
                    ev.post.kind = MbootPostKind::Nx2GsvObj;
                    ev.post.rec_id = tls[w + 1u];
                    ev.post.aux0 = cmd_id;
                }
            } else {
                uint32_t sf = 0u;
                for (uint32_t i = 2u; i + 3u < 64u; ++i) {
                    if (tls[i] == kSfcoMagic) { sf = i; break; }
                }
                if (sf != 0u) {
                    ev.expected_ipc_res = tls[sf + 2u];
                    if (is_domain && (msg_type == 4u || msg_type == 6u) && sf >= 4u) {
                        const uint32_t out_objs = tls[sf - 4u] & 0xFFu;
                        const uint32_t raw_words = tls[1] & 0x3FFu;
                        const uint32_t payload_end = (raw_words >= 4u) ? (w + raw_words - 4u) : 0u;
                        if (out_objs > 0u && out_objs <= 8u && payload_end <= 64u && payload_end >= sf + 4u + out_objs) {
                            const uint32_t obj_start = payload_end - out_objs;
                            for (uint32_t i = 0u; i < out_objs; ++i) {
                                ev.rec_out_domain_objs.push_back(tls[obj_start + i]);
                            }
                        }
                    } else if ((msg_type == 5u || msg_type == 7u) && cmd_id == 0u && sf + 4u < 64u) {
                        // ConvertCurrentObjectToDomain returns root domain object ID in data[0].
                        ev.rec_out_domain_objs.push_back(tls[sf + 4u]);
                    }
                    if (svc == ServiceKind::NvDrv && cmd_id == 0u && sf + 5u < 64u) {
                        ev.post.kind = MbootPostKind::NvOpen;
                        ev.post.rec_id = tls[sf + 4u];
                        ev.post.aux0 = tls[sf + 5u];
                    } else if (svc == ServiceKind::NvDrv && (cmd_id == 1u || cmd_id == 11u || cmd_id == 12u) && sf + 4u < 64u) {
                        ev.post.kind = MbootPostKind::NvIoctl;
                        ev.post.aux0 = tls[sf + 4u]; // nv_err
                        ev.post.aux1 = nv_ioctl_code;
                        if (nv_ioctl_code == 0x0101u && b_out_addr >= 0x100000ull && b_out_sz >= 8u) {
                            uint32_t nh = 0u;
                            std::memcpy(&nh, self->fastmem_base_ + b_out_addr + 4u, 4u);
                            ev.post.rec_id = nh;
                        } else if (nv_ioctl_code == 0x4705u) {
                            if (b_out_addr >= 0x100000ull && b_out_sz >= 16u) {
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(b_out_sz, 232ull));
                                ev.post.out_prefix.resize(take);
                                std::memcpy(ev.post.out_prefix.data(), self->fastmem_base_ + b_out_addr, take);
                            }
                            if (b_inl_addr >= 0x100000ull && b_inl_sz > 0u) {
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(b_inl_sz, 216ull));
                                ev.post.inl_prefix.resize(take);
                                std::memcpy(ev.post.inl_prefix.data(), self->fastmem_base_ + b_inl_addr, take);
                            }
                        } else if (nv_ioctl_code == 0x4108u) {
                            if (b_out_addr >= 0x100000ull && b_out_sz >= 12u) {
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(b_out_sz, 64ull));
                                ev.post.out_prefix.resize(take);
                                std::memcpy(ev.post.out_prefix.data(), self->fastmem_base_ + b_out_addr, take);
                            }
                            if (b_inl_addr >= 0x100000ull && b_inl_sz > 0u) {
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(b_inl_sz, 48ull));
                                ev.post.inl_prefix.resize(take);
                                std::memcpy(ev.post.inl_prefix.data(), self->fastmem_base_ + b_inl_addr, take);
                            }
                        } else if (nv_ioctl_code == 0x410Bu && b_out_addr >= 0x100000ull && b_out_sz >= 16u) {
                            ev.post.out_prefix.resize(16u);
                            std::memcpy(ev.post.out_prefix.data(), self->fastmem_base_ + b_out_addr, 16u);
                        } else if (nv_ioctl_code == 0x4102u && b_out_addr >= 0x100000ull && b_out_sz >= 24u) {
                            ev.post.out_prefix.resize(24u);
                            std::memcpy(ev.post.out_prefix.data(), self->fastmem_base_ + b_out_addr, 24u);
                        } else if (nv_ioctl_code == 0x4106u && b_out_addr >= 0x100000ull && b_out_sz >= 40u) {
                            uint64_t gva = 0ull;
                            std::memcpy(&gva, self->fastmem_base_ + b_out_addr + 32u, 8u);
                            ev.post.gpu_va = gva;
                            ev.post.expected_cva = (gva != 0ull) ? self->TranslateGpuVaLockFree(gva) : 0ull;
                        }
                    } else if (svc == ServiceKind::AudOut && (cmd_id == 1u || cmd_id == 3u)) {
                        ev.post.kind = MbootPostKind::AudOutOpen;
                        ev.post.aux0 = self->audout_last_channels_;
                    }
                }
            }
            self->mboot_recorder_->RecordSendSyncRequest(std::move(ev), svc, tls);
        }
    } mboot_sync_guard;
    mboot_sync_guard.Begin(this, session_handle, tls, svc, is_domain, msg_type);
#endif

    // Horizon TIPC (used by Switch 12.0+ / Switch 2 sm: and newer system services)
    if (msg_type == 15u) { // TIPC_Close
        WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
        return kResultSessionClosed;
    }
    if (msg_type >= 16u) {
        if (is_aoc) {
            WriteTipcResponse(tls, msg_type, kResultHipcNotSupported, 0, nullptr, 0);
            return kResultSuccess;
        }
        const uint32_t tipc_cmd = msg_type - 16u;
        const uint32_t num_ss = (tls[0] >> 16) & 0xFu;
        const uint32_t num_sb = (tls[0] >> 20) & 0xFu;
        const uint32_t num_rb = (tls[0] >> 24) & 0xFu;
        const uint32_t num_eb = (tls[0] >> 28) & 0xFu;
        uint32_t w = 2;
        uint32_t copy_handles[15]{};
        uint32_t num_copy_handles = 0;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[w++];
            if (sh & 1u) w += 2;            // send_pid
            const uint32_t ncopy = (sh >> 1) & 0xFu;
            for (uint32_t ci = 0; ci < ncopy; ++ci) {
                copy_handles[ci] = tls[w++];
            }
            num_copy_handles = ncopy;
            w += ((sh >> 5) & 0xFu);        // move handles
        }
        w += num_ss * 2u + (num_sb + num_rb + num_eb) * 3u;
        const uint32_t* tipc_args = &tls[w];
                        
        if (svc == ServiceKind::Set && std::strcmp(handle_name_[slot], "set") == 0 &&
            ReplyLanguageQuery(tls, tipc_cmd, tipc_args, false))
            return kResultSuccess;

        if (svc == ServiceKind::Sm) {
            if (tipc_cmd == 0) { // sm::RegisterClient
                platform::Log("ipc: [TIPC] sm::RegisterClient() -> OK");
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 1) { // sm::GetService
                char svc_name[9]{};
                std::memcpy(svc_name, tipc_args, 8);
                if (std::strcmp(svc_name, "bsd:s") == 0 || std::strcmp(svc_name, "bsd:a") == 0) {
                    constexpr uint32_t kResultSmNotAllowed = (8u << 9) | 21u; // Module::SM, Desc 8
                    platform::Log("ipc: [TIPC] sm::GetService(\"%s\") -> ResultNotAllowed (0x%x)",
                                  svc_name, kResultSmNotAllowed);
                    // Horizon TIPC sm::GetService ALWAYS includes 1 move-handle slot (0 on error);
                    // omitting the handle descriptor makes nnSdk abort with Kernel::InvalidHandle (0xE401).
                    std::memset(tls, 0, 256);
                    tls[0] = msg_type & 0xFFFFu;
                    tls[1] = 1u | (1u << 31);
                    tls[2] = (1u << 5); // num_move = 1
                    tls[3] = 0u;        // null handle
                    tls[4] = kResultSmNotAllowed;
                    return kResultSuccess;
                }
                ServiceKind target = ServiceKind::GenericStub;
                if (std::strcmp(svc_name, "vi:u") == 0 || std::strcmp(svc_name, "vi:s") == 0 ||
                    std::strcmp(svc_name, "vi:m") == 0) target = ServiceKind::Vi;
                else if (std::strcmp(svc_name, "hid") == 0) target = ServiceKind::Hid;
                else if (std::strcmp(svc_name, "nvdrv") == 0 || std::strcmp(svc_name, "nvdrv:a") == 0 ||
                         std::strcmp(svc_name, "nvdrv:s") == 0 || std::strcmp(svc_name, "nvdrv:t") == 0) target = ServiceKind::NvDrv;
                else if (std::strcmp(svc_name, "fsp-srv") == 0) target = ServiceKind::FspSrv;
                else if (std::strcmp(svc_name, "appletOE") == 0 || std::strcmp(svc_name, "appletAE") == 0) target = ServiceKind::Am;
                else if (std::strncmp(svc_name, "time:", 5) == 0) target = ServiceKind::Time;
                else if (std::strcmp(svc_name, "set") == 0 || std::strcmp(svc_name, "set:sys") == 0) target = ServiceKind::Set;
                else if (std::strcmp(svc_name, "audout:u") == 0) target = ServiceKind::AudOut;
                else if (std::strcmp(svc_name, "apm") == 0 || std::strncmp(svc_name, "apm:", 4) == 0) target = ServiceKind::Apm;
                else if (std::strncmp(svc_name, "acc:", 4) == 0) target = ServiceKind::Account;
                else if (std::strncmp(svc_name, "pctl", 4) == 0) target = ServiceKind::Pctl;
                else if (std::strcmp(svc_name, "audren:u") == 0 || std::strcmp(svc_name, "aud:u") == 0) target = ServiceKind::AudRen;
                else if (std::strcmp(svc_name, "auddmg:u") == 0) target = ServiceKind::AudDmg;
                else if (std::strcmp(svc_name, "audsmx:u") == 0) target = ServiceKind::AudSmx;
                else if (std::strcmp(svc_name, "ldr:ro") == 0 || std::strcmp(svc_name, "ro:1") == 0) target = ServiceKind::LdrRo;
                else if (std::strcmp(svc_name, "pl:u") == 0 || std::strcmp(svc_name, "pl:s") == 0) target = ServiceKind::Pl;
                else if (std::strcmp(svc_name, "aoc:u") == 0) target = ServiceKind::Aoc;
                else if (std::strncmp(svc_name, "friend:", 7) == 0) target = ServiceKind::Friend;
                else if (std::strcmp(svc_name, "mm:u") == 0) target = ServiceKind::Mm;
                else if (std::strncmp(svc_name, "bcat:", 5) == 0) target = ServiceKind::Bcat;
                else if (std::strncmp(svc_name, "ns:", 3) == 0) target = ServiceKind::Ns;
                else if (std::strncmp(svc_name, "mii:", 4) == 0) target = ServiceKind::Mii;
                else if (std::strcmp(svc_name, "irs") == 0 || std::strcmp(svc_name, "irs:sys") == 0) target = ServiceKind::Irs;

                const uint32_t h = AllocHandle(target);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], svc_name, 9);
                    platform::Log("ipc: [TIPC] sm::GetService(\"%s\") -> handle 0x%x (kind=%u)",
                                  svc_name, h, static_cast<unsigned>(target));
                    WriteTipcResponse(tls, msg_type, 0, h, nullptr, 0);
                    return kResultSuccess;
                }
                WriteTipcResponse(tls, msg_type, static_cast<uint32_t>(kResultNotFound), 0, nullptr, 0);
                return kResultSuccess;
            }
        }
        if (svc == ServiceKind::Nx2Gsv) {
            return HandleNx2GsvRequest(session_handle, svc, tls, msg_type, tipc_cmd, tipc_args, num_copy_handles, copy_handles);
        }
        if (svc == ServiceKind::Nx2Video) {
            return HandleNx2VideoRequest(session_handle, slot, tls, msg_type, tipc_cmd, tipc_args);
        }
        if (svc == ServiceKind::Nx2Syncpt) {
            return HandleNx2SyncptRequest(session_handle, slot, svc, tls, msg_type, tipc_cmd, tipc_args);
        }
        if (svc == ServiceKind::Nx2Gpu) {
            return HandleNx2GpuRequest(session_handle, slot, svc, tls, msg_type, tipc_cmd, tipc_args);
        }
        if (svc == ServiceKind::Nx2Vi2) {
            return HandleNx2Vi2Request(session_handle, slot, svc, tls, msg_type, tipc_cmd, tipc_args);
        }
        if (std::strcmp(handle_name_[slot], "nx2:gpu_time") == 0) {
            if (tipc_cmd == 0) { // Handshake: echo 64-bit token
                WriteTipcResponse(tls, msg_type, 0, 0, tipc_args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 11) { // QueryApplicationGpuTimeSpan -> ResultNotSupported (HIPC=11, desc=1)
                WriteTipcResponse(tls, msg_type, kResultHipcNotSupported, 0, nullptr, 0);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "nx2:chat") == 0) {
            // nn::chat::gsv (gsv 1202): cmd 1 returns a u32 id (<= 0x3ff); cmd 11(id) returns an event handle
            // that NX2 applications attach as a system event at boot.
            if (tipc_cmd == 1) {
                const uint32_t id[1] = {0};
                WriteTipcResponse(tls, msg_type, 0, 0, id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 11) {
                uint32_t& ev = nx2_chat_events_[tipc_args[0] & 7u];
                if (ev == 0) ev = next_event_handle_++;
                TagEventName(ev, "nx2:chat");
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { // OpenVirtualDisplay -> empty ResultSuccess
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
#ifndef MARIACHII_PUBLIC_BUILD
            const uint32_t num_move_handles = ((tls[1] >> 31) & 1u) ? ((tls[2] >> 5) & 0xFu) : 0u;
            platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u msg_type=%u tls1=0x%08x args=[0x%08x 0x%08x 0x%08x 0x%08x 0x%08x] h=%u/%u -> zero32",
                          handle_name_[slot], session_handle, tipc_cmd, msg_type, tls[1],
                          tipc_args[0], tipc_args[1], tipc_args[2], tipc_args[3], tipc_args[4],
                          num_copy_handles, num_move_handles);
#endif
            uint32_t zero[32]{};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 32);
            return kResultSuccess;
        }
#ifndef MARIACHII_PUBLIC_BUILD
        ipc_call_was_stub_ = true;
#endif
        platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u -> stub OK", handle_name_[slot], session_handle, tipc_cmd);
        WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
        return kResultSuccess;
    }

    // CMIF Close (type 2)
    if (msg_type == 2u) {
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
        return kResultSessionClosed;
    }

    // CMIF Domain CloseVirtualHandle (CmifDomainInHeader.command == 2) carries NO "SFCI" magic.
    if (is_domain && (msg_type == 4u || msg_type == 6u)) {
        const uint32_t num_x = (tls[0] >> 16) & 0xFu;
        const uint32_t num_a = (tls[0] >> 20) & 0xFu;
        const uint32_t num_b = (tls[0] >> 24) & 0xFu;
        const uint32_t num_w = (tls[0] >> 28) & 0xFu;
        uint32_t dw = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[dw++];
            if (sh & 1u) dw += 2u;
            dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        dw += num_x * 2u + (num_a + num_b + num_w) * 3u;
        dw = (dw + 3u) & ~3u;
        if (dw + 4u <= 64u && (tls[dw] & 0xFFu) == 2u) {
            const uint32_t close_id = tls[dw + 1u];
            const bool is_save_obj = (close_id < kMaxDomainObjs) &&
                                     (domain_objs_[close_id] == DomainObjKind::FspSaveFile ||
                                      domain_objs_[close_id] == DomainObjKind::FspSaveDir);
            if (auto it = am_applets_.find(close_id); it != am_applets_.end()) {
                if (it->second.keyboard) keyboard_.Close(it->second.keyboard);
                FreeEventHandle(it->second.state_changed_ev);
                FreeEventHandle(it->second.pop_out_ev);
                FreeEventHandle(it->second.pop_interactive_ev);
                FreeEventHandle(it->second.unknown170_ev);
                am_applets_.erase(it);
            }
            if (auto it = nifm_requests_.find(close_id); it != nifm_requests_.end()) {
                FreeEventHandle(it->second.ev0);
                FreeEventHandle(it->second.ev1);
                nifm_requests_.erase(it);
            }
            am_storages_.erase(close_id);
            if (close_id < kMaxDomainObjs && domain_objs_[close_id] == DomainObjKind::AudSmxStream) {
                pthread_mutex_lock(&audsmx_mtx_);
                auto it = audsmx_dom_to_id_.find(close_id);
                if (it != audsmx_dom_to_id_.end()) {
                    const uint32_t sid = it->second;
                    audsmx_dom_to_id_.erase(it);
                    auto sit = audsmx_streams_.find(sid);
                    if (sit != audsmx_streams_.end()) {
                        sit->second->open = false;
                        sit->second->engaged = false;
                        audsmx_streams_.erase(sit);
                    }
                }
                pthread_mutex_unlock(&audsmx_mtx_);
            }
            if (is_save_obj) {
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&save_fs_mtx_);
                if (save_fds_[close_id] >= 0) {
                    close(save_fds_[close_id]);
                    save_fds_[close_id] = -1;
                }
                save_open_paths_[close_id].clear();
                save_open_write_[close_id] = false;
                save_open_mode_[close_id] = 0u;
                save_file_sizes_[close_id] = 0ull;
                save_file_size_valid_[close_id] = false;
                UntrackSaveOpenIdLocked(close_id);
                save_dirs_.erase(close_id);
                pthread_mutex_unlock(&save_fs_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
            }
            if (close_id < kMaxDomainObjs && close_id >= 2u) {
                if (domain_objs_[close_id] == DomainObjKind::AudOutSession) {
                    const uint64_t akey = (static_cast<uint64_t>(session_handle) << 32) | close_id;
                    uint32_t dead_ev = 0u;
                    pthread_mutex_lock(&audout_mtx_);
                    auto ait = audout_sessions_.find(akey);
                    if (ait != audout_sessions_.end()) {
                        dead_ev = ait->second->event_handle;
                        audout_sessions_.erase(ait);
                    }
                    pthread_mutex_unlock(&audout_mtx_);
                    if (dead_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, dead_ev);
                }
                domain_objs_[close_id] = DomainObjKind::Root;
                domain_romfs_[close_id] = nullptr;
            domain_romfs_meta_[close_id] = {};
                domain_obj_used_[close_id] = false;
                domain_save_roots_.erase(close_id);
                save_info_readers_.erase(close_id);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
    }

    uint32_t sfci_pos = 0;
    for (uint32_t w = 2; w < 48; ++w) {
        if (tls[w] == kSfciMagic) {
            sfci_pos = w;
            break;
        }
    }
    if (sfci_pos == 0) {
        if (msg_type != 6u) {
            platform::Log("ipc: [RAW] svc=%s(0x%x) type=%u hdr=[%08x %08x %08x %08x]",
                          handle_name_[slot], session_handle, msg_type, tls[0], tls[1], tls[2], tls[3]);
        }
        WriteCmifResponse(tls, is_aoc ? kResultHipcNotSupported : kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
    }

    const uint32_t cmd_id = tls[sfci_pos + 2];
    const uint32_t* args = &tls[sfci_pos + 4];

    // CMIF Control (type 5 / 7): ConvertCurrentObjectToDomain, CloneCurrentObject, QueryPointerBufferSize
    if (msg_type == 5u || msg_type == 7u) {
        if (cmd_id == 0) { // ConvertCurrentObjectToDomain
            handle_is_domain_[slot] = true;
            const uint32_t out[2] = {1u, 0u};
            platform::Log("ipc: [CTRL] ConvertCurrentObjectToDomain(%s 0x%x) -> id=1", handle_name_[slot], session_handle);
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
            return kResultSuccess;
        }
        if (cmd_id == 2 || cmd_id == 4) { // CloneCurrentObject / CloneCurrentObjectEx
            const uint32_t h = AllocHandle(svc);
            if (h != 0) {
                handle_is_domain_[h - 0x10000u] = handle_is_domain_[slot];
                std::memcpy(handle_name_[h - 0x10000u], handle_name_[slot], 16);
            }
            WriteCmifResponse(tls, h != 0 ? kResultSuccess : kResultInvalidHandle, h, nullptr, 0, false);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // QueryPointerBufferSize
            const uint32_t out[2] = {0x8000u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, false);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, is_aoc ? kResultHipcNotSupported : kResultSuccess, 0, nullptr, 0, false);
        return kResultSuccess;
    }

    const uint32_t in_dom_obj_id = (is_domain && sfci_pos >= 4) ? tls[sfci_pos - 3] : 1u;
    const DomainObjKind dom_kind =
        (is_domain && in_dom_obj_id < kMaxDomainObjs) ? domain_objs_[in_dom_obj_id] : DomainObjKind::Root;

#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::HleServiceHook)) {
        uint32_t hargs[4] = {
            (sfci_pos + 4u < 64u) ? args[0] : 0u,
            (sfci_pos + 5u < 64u) ? args[1] : 0u,
            (sfci_pos + 6u < 64u) ? args[2] : 0u,
            (sfci_pos + 7u < 64u) ? args[3] : 0u,
        };
        int32_t out_rc = 0;
        bool hot_ok = false;
        bool hot_handled = false;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::HleServiceHook, hot::HotHleOps, UINT32_MAX, on_service_call,
            hot_ok, hot_handled,
            handle_name_[slot], cmd_id, static_cast<uint32_t>(dom_kind), hargs, &out_rc);
        hot::GlobalHotConfig().RecordHleHookCall();
        if (hot_ok && hot_handled) {
            WriteCmifResponse(tls, static_cast<uint32_t>(out_rc), 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
    }
#endif


    if (svc == ServiceKind::FspSrv &&
        !(dom_kind == DomainObjKind::FspRomFsStorage && cmd_id == 0 && vromfs_reads_ > 8) &&
        dom_kind != DomainObjKind::FspSaveFile) {
        static int s_fsp_log = 0;
        if (s_fsp_log < 120) {
            ++s_fsp_log;
            platform::Log("ipc: [FSP%s] obj=%u/%u cmd=%u args=[0x%x 0x%x]",
                          is_domain ? "/DOM" : "", in_dom_obj_id, static_cast<unsigned>(dom_kind),
                          cmd_id, args[0], args[1]);
        }
    }
    const uint32_t log_lvl = HOT_PARAM(hle_log_level);
    static int s_early_cmif = 0;
    static int s_late_cmif = 0;
    if (log_lvl >= hot::kHleTraceLevel &&
        svc != ServiceKind::Sm && svc != ServiceKind::NvDrv && svc != ServiceKind::FspSrv &&
        svc != ServiceKind::AudRen && svc != ServiceKind::AudOut && svc != ServiceKind::Time &&
        !(svc == ServiceKind::Hid && cmd_id == 214) &&
        !(svc == ServiceKind::Am && dom_kind == DomainObjKind::AmCommonStateGetter && cmd_id == 1) &&
        ((ipc_calls_ <= 500 && s_early_cmif < 250) ||
         (ipc_calls_ > 500 && ipc_calls_ <= 4000) ||
         (ipc_calls_ > 4000 && s_late_cmif < 80))) {
        if (ipc_calls_ <= 500) ++s_early_cmif;
        else if (ipc_calls_ > 4000) ++s_late_cmif;
        platform::Log("ipc: [CMIF%s] svc=%s(0x%x obj=%u/%u) cmd=%u args=[0x%x 0x%x]",
                      is_domain ? "/DOM" : "", handle_name_[slot], session_handle,
                      in_dom_obj_id, static_cast<unsigned>(dom_kind), cmd_id, args[0], args[1]);
    }
    if (log_lvl >= 1u) {
        static std::atomic<uint64_t> s_hl2{0u}, s_hl3{0u}, s_hl4{0u};
        if ((ipc_calls_ % 2000u) == 1u) {
            platform::Log("ipc: [HOT_LOG L1] calls=%llu svc=%s cmd=%u",
                          static_cast<unsigned long long>(ipc_calls_), handle_name_[slot], cmd_id);
        }
        if (log_lvl >= hot::kHleTraceLevel) {
            if ((s_hl4.fetch_add(1u, std::memory_order_relaxed) % 8u) == 0u) {
                platform::Log("ipc: [HOT_LOG L4] svc=%s(0x%x obj=%u/%u) cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], session_handle, in_dom_obj_id,
                              static_cast<unsigned>(dom_kind), cmd_id, args[0], args[1]);
            }
        } else if (log_lvl >= 3u && (svc == ServiceKind::FspSrv || svc == ServiceKind::NvDrv)) {
            if ((s_hl3.fetch_add(1u, std::memory_order_relaxed) % 32u) == 0u) {
                platform::Log("ipc: [HOT_LOG L3] svc=%s obj=%u/%u cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], in_dom_obj_id, static_cast<unsigned>(dom_kind),
                              cmd_id, args[0], args[1]);
            }
        } else if (log_lvl >= 2u && svc != ServiceKind::Hid) {
            if ((s_hl2.fetch_add(1u, std::memory_order_relaxed) % 64u) == 0u) {
                platform::Log("ipc: [HOT_LOG L2] svc=%s obj=%u cmd=%u args=[0x%x 0x%x]",
                              handle_name_[slot], in_dom_obj_id, cmd_id, args[0], args[1]);
            }
        }
    }

    if (svc == ServiceKind::Sm) {
        if (cmd_id == 0) {
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            char svc_name[9]{};
            std::memcpy(svc_name, args, 8);
            if (std::strcmp(svc_name, "bsd:s") == 0 || std::strcmp(svc_name, "bsd:a") == 0) {
                constexpr uint64_t kResultSmNotAllowed = (8ull << 9) | 21ull; // Module::SM, Desc 8
                platform::Log("ipc: sm::GetService(\"%s\") -> ResultNotAllowed (0x%llx)",
                              svc_name, static_cast<unsigned long long>(kResultSmNotAllowed));
                WriteCmifResponse(tls, kResultSmNotAllowed, 0, nullptr, 0);
                return kResultSuccess;
            }
            ServiceKind target = ServiceKind::GenericStub;
            if (std::strcmp(svc_name, "vi:u") == 0 || std::strcmp(svc_name, "vi:s") == 0 ||
                std::strcmp(svc_name, "vi:m") == 0) {
                target = ServiceKind::Vi;
            } else if (std::strcmp(svc_name, "hid") == 0) {
                target = ServiceKind::Hid;
            } else if (std::strcmp(svc_name, "nvdrv") == 0 || std::strcmp(svc_name, "nvdrv:a") == 0 ||
                       std::strcmp(svc_name, "nvdrv:s") == 0 || std::strcmp(svc_name, "nvdrv:t") == 0) {
                target = ServiceKind::NvDrv;
            } else if (std::strcmp(svc_name, "fsp-srv") == 0) {
                target = ServiceKind::FspSrv;
            } else if (std::strcmp(svc_name, "appletOE") == 0 || std::strcmp(svc_name, "appletAE") == 0) {
                target = ServiceKind::Am;
            } else if (std::strncmp(svc_name, "time:", 5) == 0) {
                target = ServiceKind::Time;
            } else if (std::strcmp(svc_name, "set") == 0 || std::strcmp(svc_name, "set:sys") == 0) {
                target = ServiceKind::Set;
            } else if (std::strcmp(svc_name, "audout:u") == 0) {
                target = ServiceKind::AudOut;
            } else if (std::strcmp(svc_name, "apm") == 0 || std::strncmp(svc_name, "apm:", 4) == 0) {
                target = ServiceKind::Apm;
            } else if (std::strncmp(svc_name, "acc:", 4) == 0) {
                target = ServiceKind::Account;
            } else if (std::strncmp(svc_name, "pctl", 4) == 0) {
                target = ServiceKind::Pctl;
            } else if (std::strcmp(svc_name, "audren:u") == 0 || std::strcmp(svc_name, "aud:u") == 0) {
                target = ServiceKind::AudRen;
            } else if (std::strcmp(svc_name, "auddmg:u") == 0) {
                target = ServiceKind::AudDmg;
            } else if (std::strcmp(svc_name, "audsmx:u") == 0) {
                target = ServiceKind::AudSmx;
            } else if (std::strcmp(svc_name, "ldr:ro") == 0 || std::strcmp(svc_name, "ro:1") == 0) {
                target = ServiceKind::LdrRo;
            } else if (std::strcmp(svc_name, "pl:u") == 0 || std::strcmp(svc_name, "pl:s") == 0) {
                target = ServiceKind::Pl;
            } else if (std::strcmp(svc_name, "aoc:u") == 0) {
                target = ServiceKind::Aoc;
            } else if (std::strncmp(svc_name, "friend:", 7) == 0) {
                target = ServiceKind::Friend;
            } else if (std::strcmp(svc_name, "mm:u") == 0) {
                target = ServiceKind::Mm;
            } else if (std::strncmp(svc_name, "bcat:", 5) == 0) {
                target = ServiceKind::Bcat;
            } else if (std::strncmp(svc_name, "ns:", 3) == 0) {
                target = ServiceKind::Ns;
            } else if (std::strncmp(svc_name, "mii:", 4) == 0) {
                target = ServiceKind::Mii;
            } else if (std::strcmp(svc_name, "irs") == 0 || std::strcmp(svc_name, "irs:sys") == 0) {
                target = ServiceKind::Irs;
            }
            const uint32_t h = AllocHandle(target);
            if (h != 0) {
                handle_is_domain_[h - 0x10000u] = false;
                std::memcpy(handle_name_[h - 0x10000u], svc_name, 9);
                platform::Log("ipc: sm::GetService(\"%s\") -> handle 0x%x", svc_name, h);
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
    } else if (svc == ServiceKind::Vi) {
        return HandleViRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Hid) {
        return HandleHidRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::FspSrv) {
        return HandleFspSrvRequest(in_dom_obj_id, tls, sfci_pos, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Apm) {
        return HandleApmRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Account) {
        return HandleAccountRequest(slot, tls, cmd_id, is_domain, dom_kind);
    } else if (svc == ServiceKind::Pctl) {
        return HandlePctlRequest(slot, svc, tls, cmd_id, is_domain, dom_kind);
    } else if (svc == ServiceKind::AudRen) {
        return HandleAudRenRequest(session_handle, slot, svc, tls, sfci_pos, cmd_id, args, is_domain);
    } else if (svc == ServiceKind::AudDmg) {
        return HandleAudDmgRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::AudSmx) {
        return HandleAudSmxRequest(session_handle, slot, in_dom_obj_id, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Am) {
        return HandleAmRequest(in_dom_obj_id, tls, sfci_pos, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Time) {
        return HandleTimeRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Set) {
        return HandleSetRequest(session_handle, slot, in_dom_obj_id, svc, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::AudOut) {
        return HandleAudOutRequest(session_handle, slot, in_dom_obj_id, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::NvDrv) {
        return HandleNvDrvRequest(slot, tls, cmd_id, args, is_domain);
    } else if (svc == ServiceKind::LdrRo) {
        return HandleLdrRoRequest(tls, cmd_id, args, is_domain);
    } else if (svc == ServiceKind::Pl) {
        return HandlePlRequest(slot, in_dom_obj_id, svc, tls, cmd_id, args, is_domain, dom_kind);
    } else if (is_aoc) {
        return HandleAocRequest(in_dom_obj_id, svc, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Friend) {
        return HandleFriendRequest(slot, svc, tls, cmd_id, is_domain, dom_kind);
    } else if (svc == ServiceKind::Mm) {
        return HandleMmRequest(tls, cmd_id, args, is_domain);
    } else if (svc == ServiceKind::Bcat) {
        return HandleBcatRequest(slot, svc, tls, cmd_id, is_domain, dom_kind);
    } else if (svc == ServiceKind::Ns) {
        return HandleNsRequest(slot, tls, sfci_pos, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::Irs) {
        return HandleIrsRequest(slot, tls, cmd_id, args, is_domain);
    } else if (svc == ServiceKind::Mii) {
        return HandleMiiRequest(slot, tls, cmd_id, args, is_domain, dom_kind);
    } else if (svc == ServiceKind::GenericStub) {
        return HandleGenericStubRequest(session_handle, slot, in_dom_obj_id, tls, sfci_pos, cmd_id, args, is_domain, dom_kind, caller_state);
    }

#ifndef MARIACHII_PUBLIC_BUILD
    ipc_call_was_stub_ = true;
#endif
    WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0, is_domain);
    return kResultSuccess;
}

void IpcHle::LogServiceCounts() const {
    platform::Log("ipc: counts sm=%llu hid=%llu nv=%llu fsp=%llu am=%llu gsv=%llu gpu=%llu vi2=%llu syncpt=%llu acc=%llu aud=%llu audout=%llu gen=%llu | dma_cp=%llu i2m=%llu",
                  static_cast<unsigned long long>(svc_counts_[1]),
                  static_cast<unsigned long long>(svc_counts_[3]),
                  static_cast<unsigned long long>(svc_counts_[4]),
                  static_cast<unsigned long long>(svc_counts_[5]),
                  static_cast<unsigned long long>(svc_counts_[6]),
                  static_cast<unsigned long long>(svc_counts_[15]),
                  static_cast<unsigned long long>(svc_counts_[16]),
                  static_cast<unsigned long long>(svc_counts_[17]),
                  static_cast<unsigned long long>(svc_counts_[18]),
                  static_cast<unsigned long long>(svc_counts_[11]),
                  static_cast<unsigned long long>(svc_counts_[13]),
                  static_cast<unsigned long long>(svc_counts_[9]),
                  static_cast<unsigned long long>(svc_counts_[14]),
                  static_cast<unsigned long long>(dma_copies_executed_ + (stage1_ ? stage1_->DmaCopiesExecuted() : 0ull)),
                  static_cast<unsigned long long>(i2m_uploads_executed_ + (stage1_ ? stage1_->I2mUploadsExecuted() : 0ull)));

    // Compact non-zero line for all remaining ServiceKind counters (including audio/aoc/mm/pl/friend/ldr_ro/video).
    struct ExtraSvc {
        uint32_t idx;
        const char* label;
    };
    static constexpr ExtraSvc kExtraSvcs[] = {
        {static_cast<uint32_t>(ServiceKind::Vi), "vi"},
        {static_cast<uint32_t>(ServiceKind::Time), "time"},
        {static_cast<uint32_t>(ServiceKind::Set), "set"},
        {static_cast<uint32_t>(ServiceKind::Apm), "apm"},
        {static_cast<uint32_t>(ServiceKind::Pctl), "pctl"},
        {static_cast<uint32_t>(ServiceKind::Nx2Video), "nx2video"},
        {static_cast<uint32_t>(ServiceKind::LdrRo), "ldrro"},
        {static_cast<uint32_t>(ServiceKind::Pl), "pl"},
        {static_cast<uint32_t>(ServiceKind::Aoc), "aoc"},
        {static_cast<uint32_t>(ServiceKind::Friend), "friend"},
        {static_cast<uint32_t>(ServiceKind::AudDmg), "auddmg"},
        {static_cast<uint32_t>(ServiceKind::AudSmx), "audsmx"},
        {static_cast<uint32_t>(ServiceKind::Mm), "mm"},
        {static_cast<uint32_t>(ServiceKind::AocPurchaseEvent), "aoc_pe"},
    };
    char extra_buf[320]{};
    size_t epos = 0;
    for (const auto& s : kExtraSvcs) {
        const uint64_t v = svc_counts_[s.idx];
        if (v == 0ull) continue;
        const int n = std::snprintf(extra_buf + epos, sizeof(extra_buf) - epos,
                                    "%s%s=%llu", (epos > 0u) ? " " : "", s.label,
                                    static_cast<unsigned long long>(v));
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(extra_buf) - epos) break;
        epos += static_cast<size_t>(n);
    }
    if (epos > 0u) {
        platform::Log("ipc: counts_extra %s", extra_buf);
    }

    // Emit top-12 nx2:vi2 tipc_cmd counts split into <= 300 B lines so vi2 polling loops
    // immediately reveal the spinning command ID even when GenericStub stats are empty.
    {
        size_t vi2_nonzero = 0u;
        for (size_t i = 0; i < kVi2CmdStatsCap; ++i) {
            if (vi2_cmd_counts_[i].load(std::memory_order_relaxed) > 0u) ++vi2_nonzero;
        }
        const uint64_t vi2_other = vi2_cmd_other_count_.load(std::memory_order_relaxed);
        if (vi2_other > 0u) ++vi2_nonzero;
        if (vi2_nonzero > 0u) {
            static constexpr size_t kVi2TopLimit = 12u;
            bool vused[kVi2CmdStatsCap]{};
            bool other_used = (vi2_other == 0u);
            char vbuf[320]{};
            size_t vpos = 0u;
            size_t vstart = 1u;
            size_t vemitted = 0u;
            const size_t vwant = (vi2_nonzero < kVi2TopLimit) ? vi2_nonzero : kVi2TopLimit;
            for (size_t rank = 0; rank < vwant; ++rank) {
                size_t best_i = kVi2CmdStatsCap;
                uint64_t best_c = 0u;
                bool pick_other = false;
                for (size_t i = 0; i < kVi2CmdStatsCap; ++i) {
                    const uint64_t c = vi2_cmd_counts_[i].load(std::memory_order_relaxed);
                    if (!vused[i] && c > best_c) {
                        best_c = c;
                        best_i = i;
                        pick_other = false;
                    }
                }
                if (!other_used && vi2_other > best_c) {
                    best_c = vi2_other;
                    pick_other = true;
                }
                if (best_c == 0u) break;
                char entry[64]{};
                int en = 0;
                if (pick_other) {
                    other_used = true;
                    en = std::snprintf(entry, sizeof(entry), "other=%llu",
                                       static_cast<unsigned long long>(best_c));
                } else {
                    vused[best_i] = true;
                    en = std::snprintf(entry, sizeof(entry), "cmd#%zu=%llu", best_i,
                                       static_cast<unsigned long long>(best_c));
                }
                if (en <= 0) continue;
                const size_t elen = (static_cast<size_t>(en) < sizeof(entry))
                                        ? static_cast<size_t>(en)
                                        : (sizeof(entry) - 1u);
                const size_t need = ((vpos > 0u) ? 1u : 0u) + elen;
                if (vpos > 0u && vpos + need >= sizeof(vbuf)) {
                    platform::Log("ipc: vi2_top[%zu..%zu/%zu] %s",
                                  vstart, vemitted, vi2_nonzero, vbuf);
                    vpos = 0u;
                    vstart = vemitted + 1u;
                }
                const int wr = std::snprintf(vbuf + vpos, sizeof(vbuf) - vpos,
                                             "%s%s", (vpos > 0u) ? " " : "", entry);
                if (wr > 0 && static_cast<size_t>(wr) < sizeof(vbuf) - vpos) {
                    vpos += static_cast<size_t>(wr);
                    ++vemitted;
                }
            }
            if (vpos > 0u) {
                platform::Log("ipc: vi2_top[%zu..%zu/%zu] %s",
                              vstart, vemitted, vi2_nonzero, vbuf);
            }
        }
    }

    // Emit up to top-24 GenericStub (service, cmd, count) entries split into <= 300 B lines
    // so platform::Log's 384 B ring buffer never truncates low-count stubs during triage.
#ifndef MARIACHII_PUBLIC_BUILD
    for (uint32_t pi = 0u; pi < prepo_log_count_ && pi < kPrepoLogCap; ++pi) {
        platform::Log("ipc: prepo_saved[%u] %s", pi, prepo_logs_[pi]);
    }
#endif
    size_t nonzero_total = 0u;
    for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
        if (generic_stub_stats_[i].count > 0u) ++nonzero_total;
    }
    if (nonzero_total == 0u) return;

    static constexpr size_t kTopLimit = 24u;
    bool used[kGenericStubStatsCap]{};
    char line_buf[320]{};
    size_t lpos = 0;
    size_t chunk_start = 1u;
    size_t emitted = 0u;
    const size_t want = (nonzero_total < kTopLimit) ? nonzero_total : kTopLimit;
    for (size_t rank = 0; rank < want; ++rank) {
        size_t best_i = kGenericStubStatsCap;
        uint32_t best_c = 0u;
        for (size_t i = 0; i < kGenericStubStatsCap; ++i) {
            if (!used[i] && generic_stub_stats_[i].count > best_c) {
                best_c = generic_stub_stats_[i].count;
                best_i = i;
            }
        }
        if (best_i == kGenericStubStatsCap) break;
        used[best_i] = true;
        char entry[80]{};
        const int en = std::snprintf(entry, sizeof(entry), "%s#%u=%u",
                                     generic_stub_stats_[best_i].name,
                                     generic_stub_stats_[best_i].cmd_id,
                                     best_c);
        if (en <= 0) continue;
        const size_t entry_len = (static_cast<size_t>(en) < sizeof(entry))
                                     ? static_cast<size_t>(en)
                                     : (sizeof(entry) - 1u);
        const size_t need = ((lpos > 0u) ? 1u : 0u) + entry_len;
        if (lpos > 0u && lpos + need >= sizeof(line_buf)) {
            platform::Log("ipc: gen_top[%zu..%zu/%zu] %s",
                          chunk_start, emitted, nonzero_total, line_buf);
            lpos = 0u;
            chunk_start = emitted + 1u;
        }
        const int wr = std::snprintf(line_buf + lpos, sizeof(line_buf) - lpos,
                                     "%s%s", (lpos > 0u) ? " " : "", entry);
        if (wr > 0 && static_cast<size_t>(wr) < sizeof(line_buf) - lpos) {
            lpos += static_cast<size_t>(wr);
            ++emitted;
        }
    }
    if (lpos > 0u) {
        platform::Log("ipc: gen_top[%zu..%zu/%zu] %s",
                      chunk_start, emitted, nonzero_total, line_buf);
    }
}



} // namespace mariachii::kernel

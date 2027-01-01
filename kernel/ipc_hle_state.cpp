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
#include "memory/guest_memory.h"
#include "video/host1x_video.h"

#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "kernel/microkernel.h"
#include "loader/virtual_romfs.h"
#include "platform/file_status.h"
#include "platform/ps5/log.h"
#include "state/audio_state.h"
#include "state/fs_state.h"
#include "state/gpu_state.h"
#include "state/ipc_state.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>

namespace mariachii::kernel {
namespace {

bool SetErr(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

bool StateCanceled(const void* context) {
    return context && static_cast<const Microkernel*>(context)->StopRequested();
}

void RestoreWrittenRanges(gpu::ParallelRecorder* recorder, gpu::Stage1FrontEnd* stage1) {
    if (!recorder || !stage1) return;
    uint64_t bloom[gpu::ParallelRecorder::kGwBloomWords]{};
    bool all = false;
    uint64_t begin = 0, end = 0;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    recorder->CopyGpuWrittenFilter(bloom, &all, &begin, &end, ranges);
    stage1->SetGpuWrittenFilter(bloom, all, begin, end, ranges.data(), ranges.size());
}

std::string ParentDir(const std::string& p) {
    const size_t sl = p.rfind('/');
    if (sl == std::string::npos || sl == 0u) return {};
    return p.substr(0, sl);
}

bool ParseHex64Exact(std::string_view sv, uint64_t& out) {
    if (sv.size() != 16u) return false;
    uint64_t v = 0;
    auto r = std::from_chars(sv.data(), sv.data() + sv.size(), v, 16);
    if (r.ec != std::errc{} || r.ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool StripPrefixPath(std::string_view full, std::string_view root, std::string& out_rel) {
    if (root.empty() || full.size() < root.size()) return false;
    if (full.compare(0, root.size(), root) != 0) return false;
    if (full.size() == root.size()) {
        out_rel = "/";
        return true;
    }
    if (full[root.size()] != '/') return false;
    out_rel.assign(full.substr(root.size()));
    while (out_rel.size() > 1u && out_rel.back() == '/') out_rel.pop_back();
    return true;
}

bool ClassifyFullPath(const std::string& full, const std::string& save_dir, const std::string& sdmc_dir,
                      state::FsKind& out_kind, uint64_t& out_foreign_pid, std::string& out_rel) {
    if (StripPrefixPath(full, save_dir, out_rel)) {
        out_kind = state::FsKind::Save;
        out_foreign_pid = 0ull;
        return true;
    }
    if (StripPrefixPath(full, sdmc_dir, out_rel)) {
        out_kind = state::FsKind::Sdmc;
        out_foreign_pid = 0ull;
        return true;
    }
    const std::string parent = ParentDir(save_dir);
    std::string under_parent;
    if (!parent.empty() && StripPrefixPath(full, parent, under_parent) && under_parent.size() >= 17u &&
        under_parent[0] == '/') {
        const size_t slash2 = under_parent.find('/', 1u);
        const std::string_view dir_seg = (slash2 == std::string::npos)
                                             ? std::string_view(under_parent).substr(1u)
                                             : std::string_view(under_parent).substr(1u, slash2 - 1u);
        uint64_t pid = 0;
        if (ParseHex64Exact(dir_seg, pid) && pid) {
            out_kind = state::FsKind::ForeignSave;
            out_foreign_pid = pid;
            out_rel = (slash2 == std::string::npos) ? "/" : under_parent.substr(slash2);
            while (out_rel.size() > 1u && out_rel.back() == '/') out_rel.pop_back();
            return true;
        }
    }
    return false;
}

std::string ResolveFsRootDir(state::FsKind kind, uint64_t foreign_pid, const std::string& save_dir,
                             const std::string& sdmc_dir) {
    if (kind == state::FsKind::Save) return save_dir;
    if (kind == state::FsKind::Sdmc) return sdmc_dir;
    if (kind == state::FsKind::ForeignSave && foreign_pid != 0ull) {
        const std::string parent = ParentDir(save_dir);
        char buf[320]{};
        if (parent.empty()) return {};
        std::snprintf(buf, sizeof(buf), "%s/%016llX", parent.c_str(),
                      static_cast<unsigned long long>(foreign_pid));
        return buf;
    }
    return {};
}

bool ClassifySaveRootPath(const std::string& root_path, const std::string& save_dir,
                          uint64_t cur_program_id, state::IpcSaveRootRecord& out) {
    if (root_path == save_dir) {
        out.kind = state::IpcSaveRootKind::LiveSave;
        out.id = cur_program_id;
        out.index = 0u;
        return true;
    }
    const std::string parent = ParentDir(save_dir);
    std::string rel;
    if (parent.empty() || !StripPrefixPath(root_path, parent, rel) || rel.size() <= 1u || rel[0] != '/') {
        return false;
    }
    const std::string_view leaf = std::string_view(rel).substr(1u);
    if (leaf.find('/') != std::string_view::npos) return false;
    uint64_t id = 0;
    if (ParseHex64Exact(leaf, id)) {
        out.kind = state::IpcSaveRootKind::ForeignSave;
        out.id = id;
        out.index = 0u;
        return true;
    }
    if (leaf.starts_with("sys_") && ParseHex64Exact(leaf.substr(4u), id)) {
        out.kind = state::IpcSaveRootKind::SystemSave;
        out.id = id;
        out.index = 0u;
        return true;
    }
    if (leaf.starts_with("tmp_") && ParseHex64Exact(leaf.substr(4u), id)) {
        out.kind = state::IpcSaveRootKind::TempSave;
        out.id = id;
        out.index = 0u;
        return true;
    }
    if (leaf.starts_with("cache_") && leaf.size() > 23u && leaf[22] == '_' &&
        ParseHex64Exact(leaf.substr(6u, 16u), id)) {
        uint32_t idx = 0;
        const auto tail = leaf.substr(23u);
        auto r = std::from_chars(tail.data(), tail.data() + tail.size(), idx, 10);
        if (r.ec == std::errc{} && r.ptr == tail.data() + tail.size()) {
            out.kind = state::IpcSaveRootKind::CacheSave;
            out.id = id;
            out.index = idx;
            return true;
        }
    }
    return false;
}

std::string RebuildSaveRootPath(const state::IpcSaveRootRecord& rec, const std::string& save_dir,
                                uint64_t program_id) {
    if (rec.kind != state::IpcSaveRootKind::CacheSave && rec.index) return {};
    if (rec.kind == state::IpcSaveRootKind::LiveSave)
        return rec.id == program_id ? save_dir : std::string{};
    const std::string base = ParentDir(save_dir);
    if (base.empty()) return {};
    char buf[320]{};
    switch (rec.kind) {
    case state::IpcSaveRootKind::ForeignSave:
        if (!rec.id || rec.id == program_id) return {};
        return ResolveFsRootDir(state::FsKind::ForeignSave, rec.id, save_dir, {});
    case state::IpcSaveRootKind::SystemSave:
        std::snprintf(buf, sizeof(buf), "%s/sys_%016llX", base.c_str(),
                      static_cast<unsigned long long>(rec.id));
        return buf;
    case state::IpcSaveRootKind::TempSave:
        if (rec.id != program_id) return {};
        std::snprintf(buf, sizeof(buf), "%s/tmp_%016llX", base.c_str(),
                      static_cast<unsigned long long>(rec.id));
        return buf;
    case state::IpcSaveRootKind::CacheSave:
        if (rec.id != program_id || rec.index > UINT16_MAX) return {};
        std::snprintf(buf, sizeof(buf), "%s/cache_%016llX_%u", base.c_str(),
                      static_cast<unsigned long long>(rec.id), rec.index);
        return buf;
    default:
        return {};
    }
}

int OpenSafeRelativeFile(const std::string& root, const std::string& rel_path, int flags) {
    if (root.empty() || !state::ValidateFsRelPath(rel_path, false)) return -1;
    // The open SDK tracks the parent of relative lookups through openat.
    int cur = ::openat(AT_FDCWD, root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (cur < 0) return -1;
    size_t pos = 1u;
    while (pos < rel_path.size()) {
        const size_t next = rel_path.find('/', pos);
        if (next == std::string::npos) {
            const std::string leaf = rel_path.substr(pos);
            const int fd = ::openat(cur, leaf.c_str(), flags | O_NOFOLLOW);
            const int saved_err = errno;
            ::close(cur);
            errno = saved_err;
            return fd;
        }
        const std::string seg = rel_path.substr(pos, next - pos);
        const int next_fd = ::openat(cur, seg.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        const int saved_err = errno;
        ::close(cur);
        if (next_fd < 0) {
            errno = saved_err;
            return -1;
        }
        cur = next_fd;
        pos = next + 1u;
    }
    ::close(cur);
    return -1;
}

} // namespace

void IpcHle::SetPlayback(unsigned speed) {
    if (speed) video_time_->Resume();
    else video_time_->Pause();
    audio_out_.SetPlayback(speed);
}

bool IpcHle::TrySetPlayback(unsigned speed) {
    if (speed) {
        video_time_->Resume();
        return audio_out_.TrySetPlayback(speed);
    }
    // Stop both clocks on the first request, even if the decoder is
    // finishing an image or the audio device is inside its callback.
    video_time_->Pause();
    const bool audio_idle = audio_out_.TrySetPlayback(0);
    if (pthread_mutex_trylock(&vdec_sessions_mtx_)) return false;
    bool idle = true;
    for (const auto& [_, session] : vdec_sessions_)
        if (session && !session->engine.TryQuiescent()) idle = false;
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    return audio_idle && idle;
}

bool IpcHle::CaptureQuiescentVideo(state::IpcSnapshot* out) {
    static_assert(state::kVideoService == static_cast<uint32_t>(ServiceKind::Nx2Video));
    static_assert(state::kVideoSyncptBase == kVdecSyncptBase && state::kMaxIpcDecoders == kVdecSyncptCount);
    static_assert(video::VdecCheckpoint::kMaxSyncpoints == kMaxSyncpoints &&
                  state::kMaxGpuSyncpoints == kMaxSyncpoints);
    pthread_mutex_lock(&vdec_sessions_mtx_);
    bool ready = vdec_sessions_.size() <= state::kMaxIpcDecoders;
    // Prefix storage is already shared. Include queued and held packets
    // from every session before copying any of them into the archive.
    size_t budget = video::VdecCheckpoint::kMaxHistoryBytes;
    for (const auto& [_, session] : vdec_sessions_) {
        if (!ready || !session || !session->engine.CaptureQuiescent(nullptr, &budget)) {
            ready = false;
            break;
        }
        pthread_mutex_lock(&vdec_wait_mtx_);
        for (const auto& waiter : session->waiters) ready &= !waiter.active;
        pthread_mutex_unlock(&vdec_wait_mtx_);
    }
    if (ready && out) {
        budget = video::VdecCheckpoint::kMaxHistoryBytes;
        out->next_decoder_syncpt = vdec_next_syncpt_rr_;
        for (const auto& [handle, session] : vdec_sessions_) {
            state::IpcDecoderRecord rec;
            if (!session->engine.CaptureQuiescent(&rec.decoder, &budget)) {
                ready = false;
                break;
            }
            rec.handle = handle;
            rec.syncpt = session->syncpt;
            rec.event = session->event_handle.load(std::memory_order_acquire);
            out->decoders.push_back(std::move(rec));
        }
    }
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    return ready;
}

bool IpcHle::CaptureAppletsLocked(state::IpcSnapshot* out, std::string* err) {
    static_assert(static_cast<uint32_t>(DomainObjKind::AmLibraryAppletAccessor) == state::kAmAppletAccessor);
    static_assert(static_cast<uint32_t>(DomainObjKind::AmStorage) == state::kAmStorage);
    static_assert(static_cast<uint32_t>(DomainObjKind::AmStorageAccessor) == state::kAmStorageAccessor);
    if (free_event_handles_.size() > state::kMaxIpcFreeEvents)
        return SetErr(err, "Too many recycled events to save");
    if (am_applets_.size() > state::kMaxIpcAmApplets || am_storages_.size() > state::kMaxIpcAmStorages)
        return SetErr(err, "Too many applet objects to save");
    if (keyboard_.Visible()) return SetErr(err, "Close the keyboard before saving");
    if (keyboard_.HasFocus()) return SetErr(err, "Release keyboard controls before saving");
    for (const auto& [dom_id, ap] : am_applets_) {
        if (dom_id < 2u || dom_id >= kMaxDomainObjs || !domain_obj_used_[dom_id] ||
            domain_objs_[dom_id] != DomainObjKind::AmLibraryAppletAccessor)
            return SetErr(err, "Invalid applet binding");
        state::IpcAmAppletRecord rec{dom_id, ap.applet_id, ap.mode, ap.mii_applet_mode,
                                     ap.state_changed_ev, ap.pop_out_ev, ap.pop_interactive_ev,
                                     ap.unknown170_ev, ap.completed, ap.out_data_popped,
                                     ap.ctrl_min_players, ap.ctrl_max_players, ap.ctrl_single_mode,
                                     ap.ctrl_has_user_arg, ap.web_lib_version, ap.web_shim_kind};
        if (bool(ap.keyboard) != (ap.applet_id == state::kKeyboardApplet) ||
            (ap.keyboard && !keyboard_.CaptureIdle(ap.keyboard, rec.keyboard)))
            return SetErr(err, "Finish keyboard input and close it before saving");
        if (out) out->am_applets.push_back(rec);
    }

    // An accessor and its storage share one mutable buffer. Serialize the
    // first domain's bytes once and refer to that domain from later aliases.
    std::unordered_map<const std::vector<uint8_t>*, uint32_t> owners;
    size_t total = 0;
    for (const auto& [dom_id, buf] : am_storages_) {
        if (!buf || dom_id < 2u || dom_id >= kMaxDomainObjs || !domain_obj_used_[dom_id] ||
            (domain_objs_[dom_id] != DomainObjKind::AmStorage &&
             domain_objs_[dom_id] != DomainObjKind::AmStorageAccessor))
            return SetErr(err, "Invalid applet storage binding");
        const auto [owner, first] = owners.emplace(buf.get(), dom_id);
        if (!first) {
            if (out) out->am_storages.push_back({dom_id, {}, owner->second});
            continue;
        }
        if (buf->size() > state::kMaxIpcAmStorageTotalBytes - total)
            return SetErr(err, "Applet storage exceeds the 16 MiB state limit");
        total += buf->size();
        if (out) out->am_storages.push_back({dom_id, *buf});
    }
    return true;
}

bool IpcHle::QuiesceGpuForStateSave(std::string* err) {
    pthread_mutex_lock(&ipc_mtx_);
    const bool ready = CaptureAppletsLocked(nullptr, err);
    pthread_mutex_unlock(&ipc_mtx_);
    if (!ready) return false;

    // Guest and renderer are parked, but a decoder or compositor can still
    // write guest RAM. Never wait for guest-owned fences or flush away work.
    if (!CaptureQuiescentVideo(nullptr) || !host1x_video_->CaptureIdle())
        return SetErr(err, "Finish video playback before saving");

    if (recorder_ != nullptr) {
        recorder_->WaitAllInFlight();
        for (uint32_t s = 0u; s < 2u; ++s) {
            recorder_->CompleteSlotFence(s);
            DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/false,
                               /*priority_only=*/false, /*allow_parallel=*/false);
        }
    }
    FlushPendingSemaphores();
    return true;
}

bool IpcHle::CaptureIpcSnapshot(state::IpcSnapshot& out, std::string* err) {
    out = {};
    if (!CaptureQuiescentVideo(&out)) return SetErr(err, "Finish video playback before saving");
    pthread_mutex_lock(&ipc_mtx_);
    if (!CaptureAppletsLocked(&out, err)) {
        pthread_mutex_unlock(&ipc_mtx_);
        return false;
    }

    for (uint32_t i = 0; i < kMaxHandles; ++i) {
        if (handles_[i] == ServiceKind::None && !handle_is_domain_[i] && handle_name_[i][0] == '\0') continue;
        state::IpcHandleRecord rec{};
        rec.slot = i;
        rec.service_kind = static_cast<uint32_t>(handles_[i]);
        rec.is_domain = handle_is_domain_[i];
        std::memcpy(rec.name, handle_name_[i], sizeof(rec.name));
        out.handles.push_back(rec);
    }

    const std::string cur_save_dir(save_dir_);
    for (uint32_t id = 2u; id < kMaxDomainObjs; ++id) {
        if (!domain_obj_used_[id]) continue;
        out.domain_objs.push_back({id, static_cast<uint32_t>(domain_objs_[id])});
        if (domain_objs_[id] != DomainObjKind::FspSaveFs) continue;
        // A missing root would silently redirect this mount to the live save.
        const auto root = domain_save_roots_.find(id);
        state::IpcSaveRootRecord rec{};
        rec.dom_id = id;
        if (root == domain_save_roots_.end() ||
            !ClassifySaveRootPath(root->second, cur_save_dir, program_id_, rec) ||
            RebuildSaveRootPath(rec, cur_save_dir, program_id_) != root->second) {
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Cannot identify the mounted save directory");
        }
        out.domain_save_roots.push_back(rec);
    }
    out.next_domain_obj_id = std::clamp<uint32_t>(next_domain_obj_id_, 2u, static_cast<uint32_t>(kMaxDomainObjs));
    out.next_event_handle = std::max<uint32_t>(next_event_handle_, 0x50001u);
    out.free_event_handles = free_event_handles_;

    pthread_mutex_lock(&hid_mtx_);
    const uint32_t hmc = std::min<uint32_t>(hid_mapping_count_, static_cast<uint32_t>(kMaxHidMappings));
    for (uint32_t i = 0; i < hmc; ++i) {
        out.hid_mappings.push_back({hid_mappings_[i].va, static_cast<uint64_t>(hid_mappings_[i].size),
                                    hid_mappings_[i].aliased});
    }
    out.hid_aliased_initialized = hid_aliased_initialized_;
    out.hid_npad_comm_mode = hid_npad_comm_mode_;
    pthread_mutex_unlock(&hid_mtx_);

    for (const auto& [dom_id, info] : save_info_readers_) {
        if (dom_id < 2u || dom_id >= kMaxDomainObjs) continue;
        out.save_info_readers.push_back({dom_id, info.space_id, info.only_cache, info.unfiltered, info.done});
    }

    pthread_mutex_lock(&vdec_img_mtx_);
    for (const auto& m : native_mems_) {
        out.native_mems.push_back({m.id, m.addr, m.size, m.parent, m.parent_offset, m.is_gpu_va});
    }
    for (const auto& im : native_imgs_) {
        state::IpcNativeImgRecord rec{};
        rec.id = im.id;
        rec.mem_id = im.mem_id;
        rec.offset = im.offset;
        rec.size = im.size;
        std::memcpy(rec.pref, im.pref, sizeof(rec.pref));
        rec.gpu_maps = im.gpu_maps;
        rec.mapped_here = im.mapped_here;
        rec.primary_mapped = im.primary_mapped;
        rec.alias_gpu_vas = im.alias_gpu_vas;
        out.native_imgs.push_back(std::move(rec));
    }
    for (const auto& im : decoder_imgs_) {
        state::IpcDecoderImgRecord rec{};
        rec.id = im.id;
        rec.mem_id = im.mem_id;
        rec.offset = im.offset;
        rec.size = im.size;
        std::memcpy(rec.pref, im.pref, sizeof(rec.pref));
        rec.gpu_read = im.gpu_read;
        rec.pitch_frame = im.pitch_frame;
        rec.is_chat_camera = im.is_chat_camera;
        rec.gpu_maps = im.gpu_maps;
        rec.mapped_here = im.mapped_here;
        rec.primary_mapped = im.primary_mapped;
        rec.alias_gpu_vas = im.alias_gpu_vas;
        out.decoder_imgs.push_back(std::move(rec));
    }
    out.next_decoder_alias_va = next_decoder_alias_va_;
    out.active_decoder_aliases = active_decoder_aliases_;
    pthread_mutex_unlock(&vdec_img_mtx_);

    for (const auto& [va, m] : nv_as_mappings_) {
        (void)va;
        out.nv_as_mappings.push_back({m.gpu_va, m.size, m.handle});
    }
    for (const auto& kv : nv_ch_user_data_) out.nv_ch_user_data.push_back(kv);
    for (const auto& kv : nv_query_events_) out.nv_query_events.push_back(kv);
    for (const auto& z : nv_zbc_colors_) {
        state::IpcZbcColorRecord rec{};
        std::memcpy(rec.color_ds, z.color_ds, sizeof(rec.color_ds));
        std::memcpy(rec.color_l2, z.color_l2, sizeof(rec.color_l2));
        rec.format = z.format;
        rec.ref_cnt = z.ref_cnt;
        out.nv_zbc_colors.push_back(rec);
    }
    for (const auto& z : nv_zbc_depths_) out.nv_zbc_depths.push_back({z.depth, z.format, z.ref_cnt});
    for (const auto& z : nv_zbc_stencils_) out.nv_zbc_stencils.push_back({z.depth, z.format, z.ref_cnt});

    std::memcpy(out.subch_class, subch_class_, sizeof(out.subch_class));
    out.dma_sem_addr = dma_sem_addr_;
    out.dma_sem_payload = dma_sem_payload_;
    out.dma_src_addr = dma_src_addr_;
    out.dma_dst_addr = dma_dst_addr_;
    out.dma_pitch_in = dma_pitch_in_;
    out.dma_pitch_out = dma_pitch_out_;
    out.dma_line_len = dma_line_len_;
    out.dma_line_count = dma_line_count_;
    out.i2m_line_len = i2m_line_len_;
    out.i2m_line_count = i2m_line_count_;
    out.i2m_dst_addr = i2m_dst_addr_;
    out.i2m_dst_pitch = i2m_dst_pitch_;
    out.i2m_offset = i2m_offset_;
    out.i2m_linear = i2m_linear_;
    out.i2m_active = i2m_active_;

    out.nx2_vi2_vsync_mask = nx2_vi2_vsync_mask_.load(std::memory_order_acquire);
    out.nx2_vi2_bound_mask = nx2_vi2_bound_mask_.load(std::memory_order_acquire);
    std::memcpy(out.vi2_recorded_ticks, vi2_recorded_ticks_, sizeof(out.vi2_recorded_ticks));
    std::memcpy(out.vi2_recorded_valid, vi2_recorded_valid_, sizeof(out.vi2_recorded_valid));
    out.last_swap_word = last_swap_word_;
    out.last_swap_interval = last_swap_interval_.load(std::memory_order_acquire);
    out.last_req_hz = last_req_hz_.load(std::memory_order_acquire);

    pthread_mutex_lock(&audout_mtx_);
    out.audout_last_channels = (audout_last_channels_ == 6u) ? 6u : 2u;
    for (const auto& [key, sess] : audout_sessions_) {
        if (!sess) continue;
        state::IpcAudOutEntry ent{};
        ent.key = key;
        ent.state.state = (sess->state == 0u) ? 0u : 1u;
        ent.state.channels = (sess->channels == 6u) ? 6u : 2u;
        ent.state.event_handle = sess->event_handle;
        ent.state.played_samples = sess->played_samples;
        for (const auto& b : sess->appended) {
            ent.state.appended.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                          static_cast<uint64_t>(b.frames_total),
                                          static_cast<uint64_t>(std::min(b.frames_consumed, b.frames_total)),
                                          (b.channels == 6u) ? 6u : 2u});
        }
        for (const auto& b : sess->registered) {
            ent.state.registered.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                            static_cast<uint64_t>(b.frames_total),
                                            static_cast<uint64_t>(std::min(b.frames_consumed, b.frames_total)),
                                            (b.channels == 6u) ? 6u : 2u});
        }
        for (uint64_t rel : sess->released) ent.state.released.push_back(rel);
        out.audout_sessions.push_back(std::move(ent));
    }
    pthread_mutex_unlock(&audout_mtx_);

    for (const auto& [key, mgr] : hwacod_managers_) {
        state::IpcHwacodManagerRecord rec{};
        rec.key = key;
        rec.tag = mgr.tag;
        rec.event_handle = mgr.event_handle;
        rec.process_address = mgr.process_address;
        rec.process_size = mgr.process_size;
        rec.ring = mgr.ring;
        rec.io_offset = mgr.io_offset;
        rec.io_size = mgr.io_size;
        rec.instance_count = mgr.instance_count;
        rec.input_stride = mgr.input_stride;
        rec.output_stride = mgr.output_stride;
        rec.io_count = mgr.io_count;
        rec.write_index = mgr.write_index;
        for (const auto& inst : mgr.instances) {
            rec.instances.push_back({inst.live, inst.kind, inst.rate, inst.channels,
                                     inst.frame_samples, inst.pool_key});
        }
        out.hwacod_managers.push_back(std::move(rec));
    }
    out.hwacod_next_tag = hwacod_next_tag_;

    out.steady_internal_offset = steady_internal_offset_;
    out.steady_test_offset = steady_test_offset_;
    std::memcpy(out.apm_perf_cfg, apm_perf_cfg_, sizeof(out.apm_perf_cfg));
    out.aoc_changed_ev = aoc_changed_ev_;
    out.aoc_purchased_ev = aoc_purchased_ev_;
    out.friend_notify_ev = friend_notify_ev_;
    out.friend_completion_ev = friend_completion_ev_;
    out.bcat_progress_ev = bcat_progress_ev_;
    out.am_hdcp_ev = am_hdcp_ev_;
    out.am_launchable_ev = am_launchable_ev_;
    out.am_disp_res_change_ev = am_disp_res_change_ev_;
    out.am_sleep_lock_ev = am_sleep_lock_ev_;
    out.am_susp_tick_ev = am_susp_tick_ev_;
    out.am_gpu_err_ev = am_gpu_err_ev_;
    out.am_friend_invite_ev = am_friend_invite_ev_;
    out.am_notif_channel_ev = am_notif_channel_ev_;
    out.am_health_warning_ev = am_health_warning_ev_;
    out.am_op_mode_refresh_ev = am_op_mode_refresh_ev_;
    out.am_license_upgrade_ev = am_license_upgrade_ev_;
    out.am_focus_msg_sent = am_focus_msg_sent_.load(std::memory_order_acquire);
    out.am_preselected_user_popped = am_preselected_user_popped_;
    std::memcpy(out.nx2_chat_events, nx2_chat_events_, sizeof(out.nx2_chat_events));
    out.nx2_camera_event = nx2_camera_event_;
    std::memcpy(out.chat_session_events, chat_session_events_, sizeof(out.chat_session_events));

    for (const auto& [dom_id, nr] : nifm_requests_) {
        if (dom_id < 2u || dom_id >= kMaxDomainObjs) continue;
        out.nifm_requests.push_back({dom_id, nr.ev0, nr.ev1, nr.state, nr.failed_after_submit});
    }
    for (const auto& ms : mm_sessions_) {
        out.mm_sessions.push_back({ms.module, ms.request_id, ms.min, ms.max, ms.auto_clear});
    }
    out.mm_next_request_id = mm_next_request_id_;

    // Requests change these under ipc_mtx_. A parked poll or select holds neither lock.
    static_assert(sizeof(out.bsd_sock_type) == sizeof(bsd_sock_type_) &&
                  sizeof(out.bsd_sock_proto) == sizeof(bsd_sock_proto_) &&
                  sizeof(out.bsd_fd_flags) == sizeof(bsd_fd_flags_) &&
                  sizeof(out.bsd_nonblock) == sizeof(bsd_nonblock_));
    out.bsd_next_fd = bsd_next_fd_;
    out.bsd_loopback_mask = bsd_loopback_mask_;
    std::memcpy(out.bsd_sock_type, bsd_sock_type_, sizeof(out.bsd_sock_type));
    std::memcpy(out.bsd_sock_proto, bsd_sock_proto_, sizeof(out.bsd_sock_proto));
    std::memcpy(out.bsd_fd_flags, bsd_fd_flags_, sizeof(out.bsd_fd_flags));
    for (size_t fd = 0; fd < state::kIpcSockets; ++fd) out.bsd_nonblock[fd] = bsd_nonblock_[fd] ? 1u : 0u;

    pthread_mutex_unlock(&ipc_mtx_);
    return state::ValidateIpcSnapshot(out, err);
}

bool IpcHle::RestoreIpcSnapshot(const state::IpcSnapshot& snap, std::string* err) {
    if (!state::ValidateIpcSnapshot(snap, err)) return false;

    // Require exactly one canonical root for each mounted save before replacing
    // any service handles. The active save tree is installed later in the load.
    decltype(domain_save_roots_) roots;
    for (const auto& rec : snap.domain_save_roots) {
        auto path = RebuildSaveRootPath(rec, save_dir_, program_id_);
        if (path.empty() || !roots.emplace(rec.dom_id, std::move(path)).second)
            return SetErr(err, "Invalid or duplicate save mount");
    }
    size_t mounts = 0;
    for (const auto& obj : snap.domain_objs) {
        if (obj.kind != static_cast<uint32_t>(DomainObjKind::FspSaveFs)) continue;
        if (!roots.contains(obj.dom_id)) return SetErr(err, "Missing save mount");
        ++mounts;
    }
    if (mounts != roots.size()) return SetErr(err, "Unexpected save mount");

    // Rebuild decoder reference pictures without guest writes or callbacks.
    decltype(vdec_sessions_) restored;
    for (const auto& rec : snap.decoders) {
        auto session = std::make_shared<VdecSession>();
        session->owner = this;
        session->syncpt = rec.syncpt;
        session->event_handle.store(rec.event, std::memory_order_release);
        InitVdecEngine(session.get());
        if (!session->engine.RestoreQuiescent(rec.decoder, StateCanceled, kern_))
            return SetErr(err, StateCanceled(kern_) ? "State load canceled" : "Could not reopen video decoder");
        session->ready_running = rec.decoder.active;
        restored.emplace(rec.handle, std::move(session));
    }
    pthread_mutex_lock(&ipc_mtx_);
    if (keyboard_.HasFocus() || std::any_of(am_applets_.begin(), am_applets_.end(),
            [](const auto& item) { return bool(item.second.keyboard); })) {
        pthread_mutex_unlock(&ipc_mtx_);
        return SetErr(err, "Close the keyboard before restoring");
    }
    pthread_mutex_lock(&vdec_sessions_mtx_);
    const bool stopped = StateCanceled(kern_);
    if (stopped || !vdec_sessions_.empty()) {
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        pthread_mutex_unlock(&ipc_mtx_);
        return SetErr(err, stopped ? "State load canceled" : "Video decoder still open");
    }
    vdec_sessions_.swap(restored);
    vdec_next_syncpt_rr_ = snap.next_decoder_syncpt;
    pthread_mutex_unlock(&vdec_sessions_mtx_);

    for (size_t i = 0; i < kMaxHandles; ++i) {
        handles_[i] = ServiceKind::None;
        handle_is_domain_[i] = false;
        std::memset(handle_name_[i], 0, sizeof(handle_name_[i]));
    }
    for (const auto& h : snap.handles) {
        handles_[h.slot] = static_cast<ServiceKind>(h.service_kind);
        handle_is_domain_[h.slot] = h.is_domain;
        std::memcpy(handle_name_[h.slot], h.name, sizeof(handle_name_[h.slot]));
        handle_name_[h.slot][sizeof(handle_name_[h.slot]) - 1u] = '\0';
    }

    for (size_t id = 0; id < kMaxDomainObjs; ++id) {
        domain_objs_[id] = DomainObjKind::Root;
        domain_obj_used_[id] = false;
        domain_romfs_[id] = nullptr;
        domain_romfs_meta_[id] = {};
    }
    for (const auto& d : snap.domain_objs) {
        domain_objs_[d.dom_id] = static_cast<DomainObjKind>(d.kind);
        domain_obj_used_[d.dom_id] = true;
    }
    next_domain_obj_id_ = snap.next_domain_obj_id;
    next_event_handle_ = snap.next_event_handle;
    free_event_handles_ = snap.free_event_handles;

    pthread_mutex_lock(&hid_mtx_);
    std::fill_n(hid_mappings_, kMaxHidMappings, HidShmemMapping{});
    hid_mapping_count_ = static_cast<uint32_t>(std::min(snap.hid_mappings.size(), kMaxHidMappings));
    HidShmemMapping remap[kMaxHidMappings]{};
    const uint32_t remap_cnt = hid_mapping_count_;
    for (uint32_t i = 0; i < hid_mapping_count_; ++i) {
        hid_mappings_[i] = {snap.hid_mappings[i].va, static_cast<size_t>(snap.hid_mappings[i].size),
                            snap.hid_mappings[i].aliased};
        remap[i] = hid_mappings_[i];
    }
    hid_aliased_initialized_ = snap.hid_aliased_initialized;
    hid_npad_comm_mode_ = snap.hid_npad_comm_mode;
    pthread_mutex_unlock(&hid_mtx_);
    hid_shmem_va_.store(remap_cnt > 0u ? remap[0].va : 0ull, std::memory_order_release);
    if (guest_mem_ != nullptr) {
        for (uint32_t i = 0u; i < remap_cnt; ++i) {
            if (!remap[i].aliased) continue;
            if (remap[i].va == 0ull || remap[i].size == 0u ||
                (remap[i].va & (memory::kUnitSize - 1u)) != 0ull) {
                pthread_mutex_unlock(&ipc_mtx_);
                return SetErr(err, "Invalid HID shared memory mapping");
            }
            const size_t units = (remap[i].size + memory::kUnitSize - 1u) / memory::kUnitSize;
            if (units < 1u || units > 8u ||
                remap[i].va > memory::kFastmemSize - units * memory::kUnitSize) {
                pthread_mutex_unlock(&ipc_mtx_);
                return SetErr(err, "Invalid HID shared memory size");
            }
            for (size_t u = 0u; u < units; ++u) {
                const size_t uid = kHidShmemFirstUnit + u;
                if (!guest_mem_->IsUnitPinned(uid)) guest_mem_->PinUnit(uid);
                if (!guest_mem_->MapFastmemUnit(remap[i].va + u * memory::kUnitSize, uid)) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    return SetErr(err, "Failed to remap HID shared memory");
                }
            }
            platform::Log("state: remapped HID shared memory va=0x%llx (%zu units, aliased=1)",
                          static_cast<unsigned long long>(remap[i].va), units);
        }
    }

    domain_save_roots_.swap(roots);

    save_info_readers_.clear();
    for (const auto& r : snap.save_info_readers) {
        save_info_readers_[r.dom_id] = {r.space_id, r.only_cache, r.unfiltered, r.done};
    }

    pthread_mutex_lock(&vdec_img_mtx_);
    native_mems_.clear();
    for (const auto& m : snap.native_mems) {
        native_mems_.push_back({m.id, m.addr, m.size, m.parent, m.parent_offset, m.is_gpu_va});
    }
    native_imgs_.clear();
    for (const auto& im : snap.native_imgs) {
        NativeImgEntry e{};
        e.id = im.id;
        e.mem_id = im.mem_id;
        e.offset = im.offset;
        e.size = im.size;
        std::memcpy(e.pref, im.pref, sizeof(e.pref));
        e.gpu_maps = im.gpu_maps;
        e.mapped_here = im.mapped_here;
        e.primary_mapped = im.primary_mapped;
        e.alias_gpu_vas = im.alias_gpu_vas;
        native_imgs_.push_back(std::move(e));
    }
    decoder_imgs_.clear();
    for (const auto& im : snap.decoder_imgs) {
        DecoderImgEntry e{};
        e.id = im.id;
        e.mem_id = im.mem_id;
        e.offset = im.offset;
        e.size = im.size;
        std::memcpy(e.pref, im.pref, sizeof(e.pref));
        e.gpu_read = im.gpu_read;
        e.pitch_frame = im.pitch_frame;
        e.is_chat_camera = im.is_chat_camera;
        e.gpu_maps = im.gpu_maps;
        e.mapped_here = im.mapped_here;
        e.primary_mapped = im.primary_mapped;
        e.alias_gpu_vas = im.alias_gpu_vas;
        decoder_imgs_.push_back(std::move(e));
    }
    next_decoder_alias_va_ = snap.next_decoder_alias_va;
    active_decoder_aliases_ = snap.active_decoder_aliases;
    pthread_mutex_unlock(&vdec_img_mtx_);

    nv_as_mappings_.clear();
    for (const auto& m : snap.nv_as_mappings) {
        nv_as_mappings_[m.gpu_va] = {m.gpu_va, m.size, m.handle};
    }
    nv_ch_user_data_.clear();
    for (const auto& kv : snap.nv_ch_user_data) nv_ch_user_data_[kv.first] = kv.second;
    nv_query_events_.clear();
    for (const auto& kv : snap.nv_query_events) nv_query_events_[kv.first] = kv.second;
    nv_zbc_colors_.clear();
    for (const auto& z : snap.nv_zbc_colors) {
        NvZbcColorEntry e{};
        std::memcpy(e.color_ds, z.color_ds, sizeof(e.color_ds));
        std::memcpy(e.color_l2, z.color_l2, sizeof(e.color_l2));
        e.format = z.format;
        e.ref_cnt = z.ref_cnt;
        nv_zbc_colors_.push_back(e);
    }
    nv_zbc_depths_.clear();
    for (const auto& z : snap.nv_zbc_depths) nv_zbc_depths_.push_back({z.depth, z.format, z.ref_cnt});
    nv_zbc_stencils_.clear();
    for (const auto& z : snap.nv_zbc_stencils) nv_zbc_stencils_.push_back({z.depth, z.format, z.ref_cnt});

    std::memcpy(subch_class_, snap.subch_class, sizeof(subch_class_));
    dma_sem_addr_ = snap.dma_sem_addr;
    dma_sem_payload_ = snap.dma_sem_payload;
    dma_src_addr_ = snap.dma_src_addr;
    dma_dst_addr_ = snap.dma_dst_addr;
    dma_pitch_in_ = snap.dma_pitch_in;
    dma_pitch_out_ = snap.dma_pitch_out;
    dma_line_len_ = snap.dma_line_len;
    dma_line_count_ = snap.dma_line_count;
    i2m_line_len_ = snap.i2m_line_len;
    i2m_line_count_ = snap.i2m_line_count;
    i2m_dst_addr_ = snap.i2m_dst_addr;
    i2m_dst_pitch_ = snap.i2m_dst_pitch;
    i2m_offset_ = snap.i2m_offset;
    i2m_linear_ = snap.i2m_linear;
    i2m_active_ = snap.i2m_active;

    nx2_vi2_vsync_mask_.store(snap.nx2_vi2_vsync_mask, std::memory_order_release);
    nx2_vi2_bound_mask_.store(snap.nx2_vi2_bound_mask, std::memory_order_release);
    std::memcpy(vi2_recorded_ticks_, snap.vi2_recorded_ticks, sizeof(vi2_recorded_ticks_));
    std::memcpy(vi2_recorded_valid_, snap.vi2_recorded_valid, sizeof(vi2_recorded_valid_));
    last_swap_word_ = snap.last_swap_word;
    last_swap_interval_.store(snap.last_swap_interval, std::memory_order_release);
    last_req_hz_.store(snap.last_req_hz, std::memory_order_release);

    pthread_mutex_lock(&audout_mtx_);
    audout_sessions_.clear();
    audout_last_channels_ = snap.audout_last_channels;
    for (const auto& ent : snap.audout_sessions) {
        auto s = std::make_shared<AudOutSessionState>();
        s->state = ent.state.state;
        s->channels = ent.state.channels;
        s->event_handle = ent.state.event_handle;
        s->played_samples = ent.state.played_samples;
        for (const auto& b : ent.state.appended) {
            s->appended.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                   static_cast<size_t>(b.frames_total),
                                   static_cast<size_t>(b.frames_consumed), b.channels});
        }
        for (const auto& b : ent.state.registered) {
            s->registered.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                     static_cast<size_t>(b.frames_total),
                                     static_cast<size_t>(b.frames_consumed), b.channels});
        }
        for (uint64_t rel : ent.state.released) s->released.push_back(rel);
        audout_sessions_[ent.key] = std::move(s);
    }
    pthread_mutex_unlock(&audout_mtx_);

    hwacod_managers_.clear();
    for (const auto& hm : snap.hwacod_managers) {
        HwacodManagerState m{};
        m.tag = hm.tag;
        m.event_handle = hm.event_handle;
        m.process_address = hm.process_address;
        m.process_size = hm.process_size;
        m.ring = hm.ring;
        m.io_offset = hm.io_offset;
        m.io_size = hm.io_size;
        m.instance_count = hm.instance_count;
        m.input_stride = hm.input_stride;
        m.output_stride = hm.output_stride;
        m.io_count = hm.io_count;
        m.write_index = hm.write_index;
        for (const auto& inst : hm.instances) {
            m.instances.push_back({inst.live, inst.kind, inst.rate, inst.channels,
                                   inst.frame_samples, inst.pool_key});
        }
        hwacod_managers_[hm.key] = std::move(m);
    }
    hwacod_next_tag_ = snap.hwacod_next_tag;

    steady_internal_offset_ = snap.steady_internal_offset;
    steady_test_offset_ = snap.steady_test_offset;
    std::memcpy(apm_perf_cfg_, snap.apm_perf_cfg, sizeof(apm_perf_cfg_));
    aoc_changed_ev_ = snap.aoc_changed_ev;
    aoc_purchased_ev_ = snap.aoc_purchased_ev;
    friend_notify_ev_ = snap.friend_notify_ev;
    friend_completion_ev_ = snap.friend_completion_ev;
    bcat_progress_ev_ = snap.bcat_progress_ev;
    am_hdcp_ev_ = snap.am_hdcp_ev;
    am_launchable_ev_ = snap.am_launchable_ev;
    am_disp_res_change_ev_ = snap.am_disp_res_change_ev;
    am_sleep_lock_ev_ = snap.am_sleep_lock_ev;
    am_susp_tick_ev_ = snap.am_susp_tick_ev;
    am_gpu_err_ev_ = snap.am_gpu_err_ev;
    am_friend_invite_ev_ = snap.am_friend_invite_ev;
    am_notif_channel_ev_ = snap.am_notif_channel_ev;
    am_health_warning_ev_ = snap.am_health_warning_ev;
    am_op_mode_refresh_ev_ = snap.am_op_mode_refresh_ev;
    am_license_upgrade_ev_ = snap.am_license_upgrade_ev;
    am_focus_msg_sent_.store(snap.am_focus_msg_sent, std::memory_order_release);
    am_preselected_user_popped_ = snap.am_preselected_user_popped;
    std::memcpy(nx2_chat_events_, snap.nx2_chat_events, sizeof(nx2_chat_events_));
    nx2_camera_event_ = snap.nx2_camera_event;
    std::memcpy(chat_session_events_, snap.chat_session_events, sizeof(chat_session_events_));

    am_storages_.clear();
    for (const auto& st : snap.am_storages) {
        am_storages_[st.dom_id] = st.owner ? am_storages_.at(st.owner) :
            std::make_shared<std::vector<uint8_t>>(st.data);
    }
    am_applets_.clear();
    for (const auto& ap : snap.am_applets) {
        LibraryAppletState ls{};
        ls.applet_id = ap.applet_id;
        ls.mode = ap.mode;
        ls.mii_applet_mode = ap.mii_applet_mode;
        ls.state_changed_ev = ap.state_changed_ev;
        ls.pop_out_ev = ap.pop_out_ev;
        ls.pop_interactive_ev = ap.pop_interactive_ev;
        ls.unknown170_ev = ap.unknown170_ev;
        ls.completed = ap.completed;
        ls.out_data_popped = ap.out_data_popped;
        ls.ctrl_min_players = ap.ctrl_min_players;
        ls.ctrl_max_players = ap.ctrl_max_players;
        ls.ctrl_single_mode = ap.ctrl_single_mode;
        ls.ctrl_has_user_arg = ap.ctrl_has_user_arg;
        ls.web_lib_version = ap.web_lib_version;
        ls.web_shim_kind = ap.web_shim_kind;
        if (ap.applet_id == state::kKeyboardApplet) {
            ls.keyboard = keyboard_.RestoreIdle(ap.mode, {
                ap.state_changed_ev, ap.pop_out_ev, ap.pop_interactive_ev,
                signal_event_ctx_, signal_event_fn_, clear_event_fn_, &am_focus_msg_sent_}, ap.keyboard);
        }
        am_applets_[ap.dom_id] = std::move(ls);
    }
    nifm_requests_.clear();
    for (const auto& nr : snap.nifm_requests) {
        nifm_requests_[nr.dom_id] = {nr.ev0, nr.ev1, nr.state, nr.failed_after_submit};
    }
    mm_sessions_.clear();
    for (const auto& ms : snap.mm_sessions) {
        mm_sessions_.push_back({ms.module, ms.request_id, ms.min, ms.max, ms.auto_clear});
    }
    mm_next_request_id_ = snap.mm_next_request_id;

    bsd_next_fd_ = snap.bsd_next_fd;
    bsd_loopback_mask_ = snap.bsd_loopback_mask;
    std::memcpy(bsd_sock_type_, snap.bsd_sock_type, sizeof(bsd_sock_type_));
    std::memcpy(bsd_sock_proto_, snap.bsd_sock_proto, sizeof(bsd_sock_proto_));
    std::memcpy(bsd_fd_flags_, snap.bsd_fd_flags, sizeof(bsd_fd_flags_));
    for (size_t fd = 0; fd < state::kIpcSockets; ++fd) bsd_nonblock_[fd] = snap.bsd_nonblock[fd] != 0u;

    pthread_mutex_unlock(&ipc_mtx_);
    return true;
}

bool IpcHle::CaptureFsSnapshot(state::FsSnapshot& out, std::string* err) {
    out = {};
    pthread_mutex_lock(&ipc_mtx_);
    pthread_mutex_lock(&save_fs_mtx_);

    out.root.program_id = program_id_;
    if (vromfs_ != nullptr) {
        out.root.romfs_mode = 2u;
        out.root.romfs_total_size = vromfs_->TotalSize();
    } else if (romfs_ != nullptr) {
        out.root.romfs_mode = 1u;
        out.root.romfs_total_size = romfs_->RawSize();
    }
    char pid_hex[20]{};
    std::snprintf(pid_hex, sizeof(pid_hex), "%016llX", static_cast<unsigned long long>(program_id_));
    out.root.save_key_hex = pid_hex;

    for (uint32_t id = 2u; id < kMaxDomainObjs; ++id) {
        if (!domain_obj_used_[id] || domain_objs_[id] != DomainObjKind::FspRomFsStorage) continue;
        if (out.rom_storages.size() >= state::kMaxFsRomStorages) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Too many open RomFS storage handles");
        }
        state::FsRomStorageRecord rec{};
        rec.dom_obj_id = id;
        const auto& meta = domain_romfs_meta_[id];
        rec.storage_kind = static_cast<state::FsStorageKind>(
            meta.kind <= static_cast<uint8_t>(state::FsStorageKind::ProgramIndex) ? meta.kind : 0u);
        rec.program_index = meta.program_index;
        rec.data_id = meta.data_id;
        rec.total_size = domain_romfs_[id] ? domain_romfs_[id]->TotalSize()
                                           : (vromfs_ ? vromfs_->TotalSize() : (romfs_ ? romfs_->RawSize() : 0ull));
        out.rom_storages.push_back(rec);
    }

    const std::string cur_save_dir(save_dir_);
    const std::string cur_sdmc_dir(sdmc_dir_);

    state::FsDigestBatch digests(StateCanceled, kern_);
    for (uint32_t id = 2u; id < kMaxDomainObjs; ++id) {
        const int fd = save_fds_[id];
        if (fd < 0) continue;
        if (out.files.size() >= state::kMaxFsFiles) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Too many open FS file handles");
        }
        state::FsKind kind = state::FsKind::Save;
        uint64_t foreign_pid = 0;
        std::string rel;
        if (!ClassifyFullPath(save_open_paths_[id], cur_save_dir, cur_sdmc_dir, kind, foreign_pid, rel)) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Open file lies outside managed save/SDMC roots");
        }
        struct stat st{};
        const off_t cur_off = ::lseek(fd, 0, SEEK_CUR);
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || cur_off < 0) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Failed to inspect open file descriptor");
        }
        uint64_t digest = 0;
        const std::string root = ResolveFsRootDir(kind, foreign_pid, cur_save_dir, cur_sdmc_dir);
        if (!digests.Compute(root, rel, fd, static_cast<uint64_t>(st.st_size), digest)) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, StateCanceled(kern_) ? "State save canceled" : "Failed to verify open file contents");
        }
        const uint32_t flags = save_open_mode_[id] & (state::kFsOpenRead | state::kFsOpenWrite);

        state::FsFileRecord rec{};
        rec.dom_obj_id = id;
        rec.fs_kind = kind;
        rec.open_flags = flags;
        rec.foreign_program_id = foreign_pid;
        rec.rel_path = std::move(rel);
        rec.cursor_offset = static_cast<uint64_t>(cur_off);
        rec.file_size = static_cast<uint64_t>(st.st_size);
        rec.content_digest = digest;
        rec.digest_bytes = rec.file_size;
        out.files.push_back(std::move(rec));
    }

    for (const auto& [dom_id, ds] : save_dirs_) {
        if (dom_id < 2u || dom_id >= kMaxDomainObjs) continue;
        if (out.dirs.size() >= state::kMaxFsDirs) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Too many open FS directory handles");
        }
        state::FsKind kind = state::FsKind::Save;
        uint64_t foreign_pid = 0;
        std::string rel;
        if (!ClassifyFullPath(ds.full_path, cur_save_dir, cur_sdmc_dir, kind, foreign_pid, rel) ||
            !state::CheckFsDirectory(ResolveFsRootDir(kind, foreign_pid, cur_save_dir, cur_sdmc_dir), rel)) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Open directory is unavailable or outside supported save/SDMC roots");
        }
        state::FsDirRecord rec{};
        rec.dom_obj_id = dom_id;
        rec.fs_kind = kind;
        rec.open_mode = (ds.open_mode & (state::kFsOpenDirs | state::kFsOpenFiles))
                            ? (ds.open_mode & (state::kFsOpenDirs | state::kFsOpenFiles))
                            : (state::kFsOpenDirs | state::kFsOpenFiles);
        rec.foreign_program_id = foreign_pid;
        rec.rel_path = std::move(rel);
        rec.cursor = std::min<uint64_t>(ds.cursor, ds.entries.size());
        rec.entries.reserve(ds.entries.size());
        for (const auto& e : ds.entries) {
            state::FsDirEntry de{};
            std::memcpy(de.name, e.name, sizeof(de.name));
            de.name[sizeof(de.name) - 1u] = '\0';
            de.type = e.type > 1u ? 1u : e.type;
            de.size = e.size < 0 ? 0 : e.size;
            rec.entries.push_back(de);
        }
        out.dirs.push_back(std::move(rec));
    }

    pthread_mutex_unlock(&save_fs_mtx_);
    pthread_mutex_unlock(&ipc_mtx_);
    return state::ValidateFsSnapshot(out, err);
}

bool IpcHle::RestoreFsSnapshot(const state::FsSnapshot& snap, std::string* err) {
    if (!state::ValidateFsSnapshot(snap, err)) return false;
    if (snap.root.program_id != program_id_) return SetErr(err, "Files belong to a different program");

    const std::string cur_save_dir(save_dir_);
    const std::string cur_sdmc_dir(sdmc_dir_);
    for (const auto& dir : snap.dirs) {
        const auto root = ResolveFsRootDir(dir.fs_kind, dir.foreign_program_id, cur_save_dir, cur_sdmc_dir);
        if (!state::CheckFsDirectory(root, dir.rel_path))
            return SetErr(err, "Could not reopen checkpoint directory");
    }

    struct StagedFile {
        uint32_t dom_id = 0;
        int fd = -1;
        std::string full_path;
        bool write = false;
        uint32_t open_mode = 0;
    };
    std::vector<StagedFile> staged;
    staged.reserve(snap.files.size());
    auto close_staged = [&]() {
        for (auto& sf : staged) {
            if (sf.fd >= 0) ::close(sf.fd);
        }
        staged.clear();
    };

    state::FsDigestBatch digests(StateCanceled, kern_);
    for (const auto& f : snap.files) {
        const std::string root = ResolveFsRootDir(f.fs_kind, f.foreign_program_id, cur_save_dir, cur_sdmc_dir);
        if (root.empty()) {
            close_staged();
            return SetErr(err, "FS root directory unavailable for restored file");
        }
        const bool want_read = (f.open_flags & state::kFsOpenRead) != 0u;
        const bool want_write = (f.open_flags & state::kFsOpenWrite) != 0u;
        const int posix_flags = want_write ? (want_read ? O_RDWR : O_WRONLY) : O_RDONLY;
        const int fd = OpenSafeRelativeFile(root, f.rel_path, posix_flags | O_NONBLOCK);
        if (fd < 0) {
            close_staged();
            return SetErr(err, "Could not reopen checkpoint file handle");
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
            static_cast<uint64_t>(st.st_size) != f.file_size) {
            ::close(fd);
            close_staged();
            return SetErr(err, "Restored file size does not match checkpoint");
        }
        uint64_t digest = 0;
        if (!digests.Compute(root, f.rel_path, fd, f.file_size, digest) || digest != f.content_digest) {
            ::close(fd);
            close_staged();
            return SetErr(err, StateCanceled(kern_) ? "State load canceled" :
                                                     "Restored file contents do not match checkpoint");
        }
        if (::lseek(fd, static_cast<off_t>(f.cursor_offset), SEEK_SET) != static_cast<off_t>(f.cursor_offset)) {
            ::close(fd);
            close_staged();
            return SetErr(err, "Failed to restore file offset");
        }
        staged.push_back({f.dom_obj_id, fd, root + f.rel_path, want_write, f.open_flags});
    }

    pthread_mutex_lock(&ipc_mtx_);
    pthread_mutex_lock(&save_fs_mtx_);

    // Rebind open RomFS storages cleanly.
    for (uint32_t id = 2u; id < kMaxDomainObjs; ++id) {
        domain_romfs_[id] = nullptr;
        domain_romfs_meta_[id] = {};
    }
    for (const auto& r : snap.rom_storages) {
        const loader::VirtualRomFs* target = vromfs_;
        if (r.storage_kind == state::FsStorageKind::DataId) {
            target = GetOrMountDataRomFs(r.data_id);
        } else if (r.storage_kind == state::FsStorageKind::ProgramIndex) {
            target = GetOrMountProgramIndexRomFs(r.program_index);
        }
        if (target == nullptr && r.storage_kind != state::FsStorageKind::CurrentProcess) {
            pthread_mutex_unlock(&save_fs_mtx_);
            pthread_mutex_unlock(&ipc_mtx_);
            close_staged();
            return SetErr(err, "Failed to remount RomFS storage handle");
        }
        domain_objs_[r.dom_obj_id] = DomainObjKind::FspRomFsStorage;
        domain_obj_used_[r.dom_obj_id] = true;
        domain_romfs_[r.dom_obj_id] = target;
        domain_romfs_meta_[r.dom_obj_id] = {static_cast<uint8_t>(r.storage_kind), r.program_index, r.data_id};
    }

    // Commit staged file descriptors atomically (closing any previous FDs).
    for (size_t i = 0; i < kMaxDomainObjs; ++i) {
        if (save_fds_[i] >= 0) {
            ::close(save_fds_[i]);
            save_fds_[i] = -1;
        }
        save_open_paths_[i].clear();
        save_open_write_[i] = false;
        save_open_mode_[i] = 0u;
        save_file_sizes_[i] = 0ull;
        save_file_size_valid_[i] = false;
    }
    save_open_ids_.clear();
    for (auto& sf : staged) {
        domain_objs_[sf.dom_id] = DomainObjKind::FspSaveFile;
        domain_obj_used_[sf.dom_id] = true;
        save_fds_[sf.dom_id] = sf.fd;
        save_open_paths_[sf.dom_id] = std::move(sf.full_path);
        save_open_write_[sf.dom_id] = sf.write;
        save_open_mode_[sf.dom_id] = sf.open_mode;
        save_file_sizes_[sf.dom_id] = 0ull;
        save_file_size_valid_[sf.dom_id] = false;
        TrackSaveOpenIdLocked(sf.dom_id);
        sf.fd = -1;
    }

    // Commit open directory iterators.
    save_dirs_.clear();
    for (const auto& d : snap.dirs) {
        domain_objs_[d.dom_obj_id] = DomainObjKind::FspSaveDir;
        domain_obj_used_[d.dom_obj_id] = true;
        SaveDirState ds{};
        const std::string root = ResolveFsRootDir(d.fs_kind, d.foreign_program_id, cur_save_dir, cur_sdmc_dir);
        ds.full_path = (d.rel_path == "/") ? root : (root + d.rel_path);
        ds.open_mode = d.open_mode;
        ds.cursor = static_cast<size_t>(d.cursor);
        ds.entries.reserve(d.entries.size());
        for (const auto& e : d.entries) {
            SaveDirEntry sde{};
            std::memcpy(sde.name, e.name, sizeof(sde.name));
            sde.name[sizeof(sde.name) - 1u] = '\0';
            sde.type = e.type;
            sde.size = e.size;
            ds.entries.push_back(sde);
        }
        save_dirs_[d.dom_obj_id] = std::move(ds);
    }

    pthread_mutex_unlock(&save_fs_mtx_);
    pthread_mutex_unlock(&ipc_mtx_);
    return true;
}

bool IpcHle::CaptureAudioHidSnapshot(state::AudioHidSnapshot& out, std::string* err) {
    out = {};

    pthread_mutex_lock(&audren_mtx_);
    out.audren.started = audren_started_.load(std::memory_order_acquire);
    out.audren.sample_rate = std::clamp(audren_sample_rate_, 8000u, 192000u);
    out.audren.sample_count = std::clamp(audren_sample_count_, 32u, 2048u);
    out.audren.mix_buffer_count = std::clamp(audren_mix_buffer_count_, 1u, 256u);
    out.audren.time_limit = std::clamp(audren_time_limit_, 1u, 100u);
    out.audren.voice_drop_param = audren_voice_drop_param_;
    out.audren.event_handle = audren_event_handle_.load(std::memory_order_acquire);
    out.audren.tick_acc = audren_tick_acc_.load(std::memory_order_acquire);
    out.audren.tick_credits = audren_tick_credits_.load(std::memory_order_acquire);
    out.audren.auddev_event_handle = auddev_event_handle_;
    out.audren.auddev_notif_event_handle = auddev_notif_event_handle_;
    out.audren.auddmg_state_ev = auddmg_state_ev_;
    audren_mixer_->CaptureSnapshot(out.mixer);
    pthread_mutex_unlock(&audren_mtx_);

    pthread_mutex_lock(&audout_mtx_);
    out.audout.state = 1u;
    out.audout.channels = (audout_last_channels_ == 6u) ? 6u : 2u;
    if (!audout_sessions_.empty()) {
        // Store the primary (preferring started) audout session in AudioHidSnapshot::audout;
        // full multi-session keyed table is preserved in IpcSnapshot::audout_sessions.
        std::shared_ptr<AudOutSessionState> pick;
        for (const auto& [k, s] : audout_sessions_) {
            (void)k;
            if (!s) continue;
            if (!pick || (s->state == 0u && pick->state != 0u)) pick = s;
        }
        if (pick) {
            out.audout.state = (pick->state == 0u) ? 0u : 1u;
            out.audout.channels = (pick->channels == 6u) ? 6u : 2u;
            out.audout.event_handle = pick->event_handle;
            out.audout.played_samples = pick->played_samples;
            for (const auto& b : pick->appended) {
                out.audout.appended.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                               static_cast<uint64_t>(b.frames_total),
                                               static_cast<uint64_t>(std::min(b.frames_consumed, b.frames_total)),
                                               (b.channels == 6u) ? 6u : 2u});
            }
            for (const auto& b : pick->registered) {
                out.audout.registered.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                                 static_cast<uint64_t>(b.frames_total),
                                                 static_cast<uint64_t>(std::min(b.frames_consumed, b.frames_total)),
                                                 (b.channels == 6u) ? 6u : 2u});
            }
            for (uint64_t rel : pick->released) out.audout.released.push_back(rel);
        }
    }
    pthread_mutex_unlock(&audout_mtx_);

    pthread_mutex_lock(&audsmx_mtx_);
    out.audsmx.next_id = audsmx_next_id_;
    out.audsmx.clear_mix_ring = true;
    static_assert(kAudSmxMixFrames == state::kMaxServiceMixFrames);
    static_assert(platform::Ps5AudioOut::kRingFrames == state::kMaxDeviceFrames);
    out.audsmx.queued_pcm.resize(audsmx_mix_cnt_ * 2u);
    for (size_t i = 0; i < audsmx_mix_cnt_; ++i) {
        const size_t src = (audsmx_mix_r_ + i) % kAudSmxMixFrames;
        out.audsmx.queued_pcm[i * 2u] = audsmx_mix_ring_[src * 2u];
        out.audsmx.queued_pcm[i * 2u + 1u] = audsmx_mix_ring_[src * 2u + 1u];
    }
    for (const auto& [id, st] : audsmx_streams_) {
        if (!st) continue;
        state::AudSmxStreamRecord r{};
        r.id = st->id;
        r.buffer = st->buffer;
        r.size = st->size;
        r.creation_flags = st->creation_flags;
        r.input_stream = st->input_stream;
        r.sample_type = st->sample_type;
        r.channels = std::clamp(st->channels, 1u, 6u);
        r.sample_rate = std::clamp(st->sample_rate, 8000u, 192000u);
        r.frame_bytes = st->frame_bytes;
        r.slots = std::max(2u, st->slots);
        r.consumer = std::min(st->consumer, r.slots - 1u);
        r.data_mode = st->data_mode;
        r.threshold = st->threshold;
        r.gain = (std::isfinite(st->gain) && st->gain >= 0.0f) ? st->gain : 1.0f;
        r.open = st->open;
        r.engaged = st->engaged;
        r.faulted = st->faulted;
        r.state_event = st->state_event;
        r.data_event = st->data_event;
        r.copied_frames = st->copied_frames;
        r.ticks = st->ticks;
        out.audsmx.streams.push_back(r);
    }
    for (const auto& kv : audsmx_dom_to_id_) out.audsmx.dom_to_id.push_back(kv);
    for (const auto& kv : audsmx_handle_to_id_) out.audsmx.handle_to_id.push_back(kv);
    pthread_mutex_unlock(&audsmx_mtx_);

    audio_out_.CaptureGuestPcm(out.main_pcm, out.aux_pcm);

    pthread_mutex_lock(&hwopus_mtx_);
    const bool opus_ok = hwopus_pool_->CaptureSnapshot(out.hwopus);
    pthread_mutex_unlock(&hwopus_mtx_);
    if (!opus_ok) return SetErr(err, "Cannot preserve complete HwOpus decoder history");

    pthread_mutex_lock(&hid_mtx_);
    out.hid.hid_shmem_va = hid_shmem_va_.load(std::memory_order_acquire);
    out.hid.supported_styles = hid_supported_styles_;
    out.hid.supported_npad_ids = hid_supported_npad_ids_;
    out.hid.joy_hold_type = hid_joy_hold_type_;
    out.hid.handheld_mode = hid_handheld_mode_;
    out.hid.mouse_active = hid_mouse_active_;
    out.hid.keyboard_active = hid_keyboard_active_;
    static_assert(sizeof(out.hid.drift_mode) == sizeof(pad_features_.drift_mode));
    static_assert(sizeof(out.hid.sixaxis_newly_assigned) == sizeof(hid_sixaxis_newly_assigned_));
    std::memcpy(out.hid.drift_mode, pad_features_.drift_mode, sizeof(out.hid.drift_mode));
    std::memcpy(out.hid.sixaxis_newly_assigned, hid_sixaxis_newly_assigned_, sizeof(out.hid.sixaxis_newly_assigned));
    for (int i = 0; i < 10; ++i) {
        out.hid.slot_sample_num[i] = std::max<int64_t>(0, hid_slot_sample_num_[i]);
        out.hid.slot_active_style[i] = hid_slot_active_style_[i];
        out.hid.slot_style_update_ev[i] = hid_style_update_ev_[i];
    }
    out.hid.connected_player_mask = hid_connected_player_mask_;
    out.hid.nfp_activate_ev = nfp_activate_ev_;
    out.hid.nfp_deactivate_ev = nfp_deactivate_ev_;
    out.hid.nfp_avail_ev = nfp_avail_ev_;
    out.hid.bt_ble_event = bt_ble_event_;
    out.hid.btm_ble_event = btm_ble_event_;
    out.hid.zero_rumble_on_restore = true;
    out.hid.arm_release_gate_on_restore = true;
    pthread_mutex_unlock(&hid_mtx_);

    return state::ValidateAudioHidSnapshot(out, err);
}

bool IpcHle::RestoreAudioHidSnapshot(const state::AudioHidSnapshot& snap, std::string* err) {
    if (!state::ValidateAudioHidSnapshot(snap, err)) return false;

    pthread_mutex_lock(&hwopus_mtx_);
    const bool opus_ok = hwopus_pool_->RestoreSnapshot(snap.hwopus);
    pthread_mutex_unlock(&hwopus_mtx_);
    if (!opus_ok) return SetErr(err, "Failed to restore HwOpus decoder history");

    pthread_mutex_lock(&audren_mtx_);
    audren_started_.store(snap.audren.started, std::memory_order_release);
    audren_has_updated_.store(snap.audren.started, std::memory_order_release);
    audren_grains_since_update_.store(0u, std::memory_order_release);
    audren_sample_rate_ = snap.audren.sample_rate;
    audren_sample_count_ = snap.audren.sample_count;
    audren_mix_buffer_count_ = snap.audren.mix_buffer_count;
    audren_time_limit_ = snap.audren.time_limit;
    audren_voice_drop_param_ = snap.audren.voice_drop_param;
    audren_event_handle_.store(snap.audren.event_handle, std::memory_order_release);
    audren_tick_acc_.store(snap.audren.tick_acc, std::memory_order_release);
    audren_tick_credits_.store(snap.audren.tick_credits, std::memory_order_release);
    auddev_event_handle_ = snap.audren.auddev_event_handle;
    auddev_notif_event_handle_ = snap.audren.auddev_notif_event_handle;
    auddmg_state_ev_ = snap.audren.auddmg_state_ev;
    audren_mixer_->RestoreSnapshot(snap.mixer);
    pthread_mutex_unlock(&audren_mtx_);

    // Note: if RestoreIpcSnapshot already populated multi-session audout_sessions_, preserve it;
    // otherwise restore the single primary session if active.
    pthread_mutex_lock(&audout_mtx_);
    audout_last_channels_ = snap.audout.channels;
    if (audout_sessions_.empty() &&
        (snap.audout.state == 0u || snap.audout.event_handle != 0u ||
         !snap.audout.appended.empty() || !snap.audout.registered.empty())) {
        auto s = std::make_shared<AudOutSessionState>();
        s->state = snap.audout.state;
        s->channels = snap.audout.channels;
        s->event_handle = snap.audout.event_handle;
        s->played_samples = snap.audout.played_samples;
        for (const auto& b : snap.audout.appended) {
            s->appended.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                   static_cast<size_t>(b.frames_total),
                                   static_cast<size_t>(b.frames_consumed), b.channels});
        }
        for (const auto& b : snap.audout.registered) {
            s->registered.push_back({b.client_ptr, b.samples_va, b.data_sz,
                                     static_cast<size_t>(b.frames_total),
                                     static_cast<size_t>(b.frames_consumed), b.channels});
        }
        for (uint64_t rel : snap.audout.released) s->released.push_back(rel);
        audout_sessions_[0ull] = std::move(s);
    }
    pthread_mutex_unlock(&audout_mtx_);

    pthread_mutex_lock(&audsmx_mtx_);
    audsmx_streams_.clear();
    audsmx_dom_to_id_.clear();
    audsmx_handle_to_id_.clear();
    audsmx_next_id_ = snap.audsmx.next_id;
    for (const auto& r : snap.audsmx.streams) {
        auto st = std::make_shared<AudSmxStream>();
        st->id = r.id;
        st->buffer = r.buffer;
        st->size = r.size;
        st->creation_flags = r.creation_flags;
        st->input_stream = r.input_stream;
        st->sample_type = r.sample_type;
        st->channels = r.channels;
        st->sample_rate = r.sample_rate;
        st->frame_bytes = r.frame_bytes;
        st->slots = r.slots;
        st->consumer = r.consumer;
        st->data_mode = r.data_mode;
        st->threshold = r.threshold;
        st->gain = r.gain;
        st->open = r.open;
        st->engaged = r.engaged;
        st->faulted = r.faulted;
        st->state_event = r.state_event;
        st->data_event = r.data_event;
        st->copied_frames = r.copied_frames;
        st->ticks = r.ticks;
        audsmx_streams_[r.id] = std::move(st);
    }
    for (const auto& kv : snap.audsmx.dom_to_id) audsmx_dom_to_id_[kv.first] = kv.second;
    for (const auto& kv : snap.audsmx.handle_to_id) audsmx_handle_to_id_[kv.first] = kv.second;
    const auto actions = state::ComputeAudioRestoreActions(snap);
    if (actions.clear_audsmx_mix_ring || !snap.audsmx.queued_pcm.empty()) {
        std::memset(audsmx_mix_ring_, 0, sizeof(audsmx_mix_ring_));
        std::copy(snap.audsmx.queued_pcm.begin(), snap.audsmx.queued_pcm.end(), audsmx_mix_ring_);
        audsmx_mix_r_ = 0u;
        audsmx_mix_cnt_ = snap.audsmx.queued_pcm.size() / 2u;
        audsmx_mix_w_ = audsmx_mix_cnt_ % kAudSmxMixFrames;
    }
    pthread_mutex_unlock(&audsmx_mtx_);

    pthread_mutex_lock(&hid_mtx_);
    hid_shmem_va_.store(snap.hid.hid_shmem_va, std::memory_order_release);
    hid_supported_styles_ = snap.hid.supported_styles;
    hid_supported_npad_ids_ = snap.hid.supported_npad_ids;
    hid_joy_hold_type_ = snap.hid.joy_hold_type;
    hid_handheld_mode_ = snap.hid.handheld_mode;
    hid_mouse_active_ = snap.hid.mouse_active;
    hid_keyboard_active_ = snap.hid.keyboard_active;
    std::memcpy(pad_features_.drift_mode, snap.hid.drift_mode, sizeof(pad_features_.drift_mode));
    std::memcpy(hid_sixaxis_newly_assigned_, snap.hid.sixaxis_newly_assigned, sizeof(hid_sixaxis_newly_assigned_));
    for (int i = 0; i < 10; ++i) {
        hid_slot_sample_num_[i] = snap.hid.slot_sample_num[i];
        hid_slot_active_style_[i] = snap.hid.slot_active_style[i];
        hid_style_update_ev_[i] = snap.hid.slot_style_update_ev[i];
    }
    hid_connected_player_mask_ = snap.hid.connected_player_mask;
    nfp_activate_ev_ = snap.hid.nfp_activate_ev;
    nfp_deactivate_ev_ = snap.hid.nfp_deactivate_ev;
    nfp_avail_ev_ = snap.hid.nfp_avail_ev;
    bt_ble_event_ = snap.hid.bt_ble_event;
    btm_ble_event_ = snap.hid.btm_ble_event;
    if (actions.zero_rumble) pad_features_.Quiet();
    if (actions.arm_shortcut_release_gate) shortcuts_.ReleaseGate();
    uint64_t refresh_hid_va = 0ull;
    if (snap.hid.hid_shmem_va != 0ull && fastmem_base_ != nullptr) {
        for (uint32_t i = 0u; i < hid_mapping_count_; ++i) {
            if (hid_mappings_[i].va == snap.hid.hid_shmem_va) {
                if (!hid_mappings_[i].aliased || guest_mem_ != nullptr) {
                    refresh_hid_va = snap.hid.hid_shmem_va;
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(&hid_mtx_);
    if (refresh_hid_va != 0ull) {
        UpdateHidSharedMemory(refresh_hid_va);
    }

    if (!audio_out_.RestoreGuestPcm(snap.main_pcm, snap.aux_pcm))
        return SetErr(err, "Could not restore queued audio");
    if (signal_event_fn_ != nullptr) {
        if (actions.resignal_audren_event && actions.audren_event_handle != 0u) {
            signal_event_fn_(signal_event_ctx_, actions.audren_event_handle);
        }
        if (actions.resignal_audout_event && actions.audout_event_handle != 0u) {
            signal_event_fn_(signal_event_ctx_, actions.audout_event_handle);
        }
    }
    return true;
}

bool IpcHle::CaptureGpuMetadata(state::GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, std::string* err) {
    out = {};
    out.has_recorder = recorder != nullptr;
    static_assert(state::kNvDecFd == static_cast<uint8_t>(NvDevKind::NvDec) &&
                  state::kVicFd == static_cast<uint8_t>(NvDevKind::Vic));
    if (!host1x_video_->CaptureIdle(&out.channel.host1x_syncpoints))
        return SetErr(err, "Finish video playback before saving");

    if (stage1 != nullptr) {
        stage1->CaptureStateSnapshot(out.stage1);
        out.has_stage1 = true;
    }

    pthread_mutex_lock(&ipc_mtx_);
    auto& ch = out.channel;
    ch.next_nvmap_handle = next_nvmap_handle_;
    ch.next_gpu_iova = next_gpu_iova_;
    ch.as_va_start = as_va_start_;
    ch.as_va_split = as_va_split_;
    ch.as_va_end = as_va_end_;
    ch.as_big_page_size = as_big_page_size_;
    ch.as_has_big_pages = as_has_big_pages_;
    ch.nv_ch_syncpt_rr = nv_ch_syncpt_rr_;
    ch.syncpt_rw_va = syncpt_rw_va_.load(std::memory_order_acquire);
    ch.syncpt_ro_va = syncpt_ro_va_.load(std::memory_order_acquire);
    ch.syncpt_count = std::min<uint32_t>(syncpt_count_.load(std::memory_order_acquire),
                                         state::kMaxGpuSyncpoints);
    ch.syncpt_req_ev = syncpt_req_ev_.load(std::memory_order_acquire);
    ch.syncpt_notify_ev = syncpt_notify_ev_.load(std::memory_order_acquire);

    for (size_t i = 0; i < kMaxNvMaps; ++i) {
        if (nvmaps_[i].handle == 0u) continue;
        ch.nvmaps.push_back({nvmaps_[i].handle, nvmaps_[i].size, nvmaps_[i].guest_va, nvmaps_[i].gpu_iova});
    }
    for (const auto& [handle, obj] : nv_nvmap_handles_) {
        ch.nv_nvmap_handles.push_back({handle, obj.orig_size, obj.size, obj.align, obj.heap_mask,
                                       obj.alloc_flags, obj.kind, obj.allocated, obj.cpu_addr});
    }
    for (size_t i = 0; i < gpu_reg_count_ && i < kMaxGpuRegs; ++i) {
        ch.gpu_regs.push_back({gpu_regs_[i].handle, gpu_regs_[i].cpu_va, gpu_regs_[i].size});
    }
    const size_t map_cnt = std::min<size_t>(gpu_map_count_.load(std::memory_order_acquire), kMaxGpuMaps);
    ch.gpu_maps.reserve(map_cnt);
    for (size_t i = 0; i < map_cnt; ++i) {
        if (gpu_map_overlapped_[i].load(std::memory_order_relaxed) != 0u) continue;
        const auto& m = gpu_maps_[i];
        if (m.size == 0ull) continue;
        ch.gpu_maps.push_back({m.gpu_va, m.cpu_va, m.size, m.handle, m.mem_offset, m.alloc_flags,
                               m.map_flags, m.heap_mask, m.nvmap_kind, m.is_implicit});
    }
    const size_t go_cnt = std::min<size_t>(gpu_only_region_count_.load(std::memory_order_acquire), kMaxGpuOnlyRegions);
    for (size_t i = 0; i < go_cnt; ++i) {
        if (gpu_only_regions_[i].end_va >= gpu_only_regions_[i].gpu_va) {
            ch.gpu_only_regions.push_back({gpu_only_regions_[i].gpu_va, gpu_only_regions_[i].end_va});
        }
    }
    for (const auto& [fd, st] : nv_as_state_) {
        ch.as_state.push_back({fd, st.va_start, st.va_split, st.va_end, st.big_page_size, st.has_big_pages});
    }
    for (uint32_t i = 0; i < state::kMaxGpuSyncpoints; ++i) {
        ch.syncpoints[i] = __atomic_load_n(&syncpoints_[i], __ATOMIC_ACQUIRE);
        ch.host1x_submitted[i] = __atomic_load_n(&host1x_submitted_syncpt_[i], __ATOMIC_ACQUIRE);
    }
    for (uint32_t i = 0; i < state::kMaxGpuSyncptCount; ++i) {
        ch.submitted_gpu_syncpt[i] = submitted_gpu_syncpt_[kGpuSyncptBase + i];
    }
    for (const auto& [fd, kind] : nv_fd_kind_) {
        ch.nv_fd_kind.emplace_back(fd, static_cast<uint8_t>(kind));
    }
    for (const auto& kv : nv_ch_syncpt_) ch.nv_ch_syncpt.push_back(kv);
    ch.host1x_next_sp = host1x_next_sp_;
    for (const auto& kv : nv_fd_host1x_sp_) ch.host1x_channels.push_back(kv);
    std::memcpy(ch.nx2_gpu_events, nx2_gpu_events_, sizeof(ch.nx2_gpu_events));
    std::memcpy(ch.nx2_syncpt_events, nx2_syncpt_events_, sizeof(ch.nx2_syncpt_events));

    auto& w = out.wsi;
    w.present_count = present_count_;
    w.vi2_rel_seq = vi2_rel_seq_;
    w.vi2_rel_issued = vi2_rel_issued_.load(std::memory_order_acquire);
    for (const auto& d : vi2_displays_) w.vi2_displays.push_back({d.name, d.notif_idx});
    for (const auto& l : vi2_layers_) w.vi2_layers.push_back({l.token, l.destroy_notif, l.avail_notif, l.held_slots});
    std::memcpy(w.vi2_notif_bits, vi2_notif_bits_, sizeof(w.vi2_notif_bits));
    for (size_t i = 0; i < 16u; ++i) w.nx2_vi2_events[i] = nx2_vi2_events_[i].load(std::memory_order_acquire);
    w.nx2_vi2_notif_ev = nx2_vi2_notif_ev_.load(std::memory_order_acquire);
    w.vi_vsync_ev = vi_vsync_ev_.load(std::memory_order_acquire);
    w.vi_binder_ev = vi_binder_ev_;
    for (size_t i = 0; i < state::kMaxBqSlots; ++i) {
        auto& dst = w.bq_slots[i];
        const auto& src = bq_slots_[i];
        dst.prealloc = src.prealloc;
        dst.dequeued = src.dequeued;
        dst.width = std::min(src.width, 16384u);
        dst.height = std::min(src.height, 16384u);
        dst.nvmap_handle = src.nvmap_handle;
        dst.offset = src.offset;
        std::memcpy(dst.raw, src.raw, sizeof(dst.raw));
    }
    w.bq_w = bq_w_;
    w.bq_h = bq_h_;
    w.bq_next_slot = std::min<uint32_t>(bq_next_slot_, static_cast<uint32_t>(state::kMaxBqSlots - 1u));
    w.bq_buffer_count = std::min<uint32_t>(bq_buffer_count_, static_cast<uint32_t>(state::kMaxBqSlots));
    if (recorder != nullptr) {
        w.present_rt_va = recorder->PresentRtVa();
        w.present_crop_w = recorder->PresentCropW() ? recorder->PresentCropW() : 1920u;
        w.present_crop_h = recorder->PresentCropH() ? recorder->PresentCropH() : 1080u;
        w.present_flip_v = recorder->PresentFlipV();
    }
    pthread_mutex_unlock(&ipc_mtx_);

    out.resync_triggers = state::ComputeGpuResyncTriggers(out);
    return state::ValidateGpuCheckpointSnapshot(out, err);
}

bool IpcHle::CaptureGpuSnapshot(state::GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, std::string* err) {
    if (!CaptureGpuMetadata(out, recorder, stage1, err)) return false;

    if (recorder != nullptr) {
        recorder->WaitAllInFlight();
        struct HistSinkCtx {
            std::vector<gpu::ImageHistoryRecord>* records = nullptr;
            size_t total_bytes = 0;
        } sink_ctx{&out.image_history, 0u};
        const bool ok = recorder->CaptureImageHistory(
            [](void* u, const gpu::ImageHistory& hdr, const uint8_t* data, size_t bytes) -> bool {
                auto* ctx = static_cast<HistSinkCtx*>(u);
                if (!ctx || !ctx->records || bytes > gpu::kImageHistoryChunkBytes ||
                    bytes > state::kMaxImageHistoryTotalBytes - ctx->total_bytes) {
                    return false;
                }
                gpu::ImageHistoryRecord rec{};
                rec.header = hdr;
                rec.data.assign(data, data + bytes);
                ctx->total_bytes += bytes;
                ctx->records->push_back(std::move(rec));
                return true;
            },
            &sink_ctx, state::kMaxImageHistoryTotalBytes, out.wsi.present_rt_va,
            gpu::ParallelRecorder::HistoryMode::Checkpoint);
        if (!ok) return SetErr(err, "Could not preserve all GPU image history");
        if (!recorder->CaptureGpuWrittenSsbos(
                [](void* user, const gpu::GpuSsboSnapshotHeader& hdr, const uint8_t* data, size_t n) {
                    auto& buffers = static_cast<state::GpuCheckpointSnapshot*>(user)->gpu_ssbos;
                    if (buffers.size() >= state::kMaxGpuSsboCount || n > state::kMaxGpuSsboSingleBytes)
                        return false;
                    buffers.push_back({hdr, std::vector<uint8_t>(data, data + n)});
                    return true;
                }, &out, state::kMaxGpuSsboTotalBytes, nullptr, nullptr, fastmem_base_,
                [](uint64_t va, uint64_t* contig, uint32_t worker, void* user) {
                    return static_cast<IpcHle*>(user)->TranslateGpuVaSpanTS(va, contig, worker);
                }, this))
            return SetErr(err, "Could not preserve all GPU storage buffers");
    }

    out.resync_triggers = state::ComputeGpuResyncTriggers(out);
    return state::ValidateGpuCheckpointSnapshot(out, err);
}

bool IpcHle::RestoreGpuMetadata(const state::GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                                std::string* err) {
    if (!state::ValidateGpuCheckpointSnapshot(snap, err)) return false;
    if (snap.has_stage1 != (stage1 != nullptr) || snap.has_recorder != (recorder != nullptr) ||
        (!recorder && (!snap.image_history.empty() || !snap.gpu_ssbos.empty())))
        return SetErr(err, "Incompatible GPU backend for this state");

    pthread_mutex_lock(&ipc_mtx_);
    const auto& ch = snap.channel;
    if (!nv_fd_host1x_ch_.empty() || !host1x_video_->RestoreIdle(ch.host1x_syncpoints)) {
        pthread_mutex_unlock(&ipc_mtx_);
        return SetErr(err, "Video channels still open");
    }
    for (const auto& [fd, sp] : ch.host1x_channels) {
        const auto dev = std::find_if(ch.nv_fd_kind.begin(), ch.nv_fd_kind.end(),
                                      [fd](const auto& kv) { return kv.first == fd; });
        const auto kind = dev->second == state::kNvDecFd
            ? video::Host1xChannelKind::NvDec : video::Host1xChannelKind::Vic;
        const auto id = host1x_video_->OpenChannel(kind, sp);
        if (!id) {
            for (const auto& kv : nv_fd_host1x_ch_) host1x_video_->CloseChannel(kv.second);
            nv_fd_host1x_ch_.clear();
            nv_fd_host1x_sp_.clear();
            pthread_mutex_unlock(&ipc_mtx_);
            return SetErr(err, "Could not reopen video channel");
        }
        nv_fd_host1x_ch_[fd] = id;
        nv_fd_host1x_sp_[fd] = sp;
    }
    host1x_next_sp_ = ch.host1x_next_sp;
    next_nvmap_handle_ = ch.next_nvmap_handle;
    next_gpu_iova_ = ch.next_gpu_iova;
    as_va_start_ = ch.as_va_start;
    as_va_split_ = ch.as_va_split;
    as_va_end_ = ch.as_va_end;
    as_big_page_size_ = ch.as_big_page_size;
    as_has_big_pages_ = ch.as_has_big_pages;
    nv_ch_syncpt_rr_ = ch.nv_ch_syncpt_rr;
    syncpt_rw_va_.store(ch.syncpt_rw_va, std::memory_order_release);
    syncpt_ro_va_.store(ch.syncpt_ro_va, std::memory_order_release);
    syncpt_count_.store(ch.syncpt_count, std::memory_order_release);
    syncpt_req_ev_.store(ch.syncpt_req_ev, std::memory_order_release);
    syncpt_notify_ev_.store(ch.syncpt_notify_ev, std::memory_order_release);

    std::fill_n(nvmaps_, kMaxNvMaps, NvMapEntry{});
    for (size_t i = 0; i < ch.nvmaps.size() && i < kMaxNvMaps; ++i) {
        nvmaps_[i] = {ch.nvmaps[i].handle, ch.nvmaps[i].size, ch.nvmaps[i].guest_va, ch.nvmaps[i].gpu_iova};
    }
    nv_nvmap_handles_.clear();
    for (const auto& h : ch.nv_nvmap_handles) {
        nv_nvmap_handles_[h.handle] = {h.orig_size, h.size, h.align, h.heap_mask,
                                       h.alloc_flags, h.kind, h.allocated, h.cpu_addr};
    }

    gpu_reg_count_ = 0u;
    std::fill_n(gpu_reg_hash_, kGpuRegHashSize, -1);
    for (const auto& r : ch.gpu_regs) {
        AddGpuReg(r.handle, r.cpu_va, r.size);
    }

    gpu_map_count_.store(0u, std::memory_order_relaxed);
    indexed_map_count_.store(0u, std::memory_order_relaxed);
    gpu_big_map_count_.store(0u, std::memory_order_relaxed);
    gpu_map_node_used_ = 0u;
    gpu_map_index_overflow_.store(false, std::memory_order_relaxed);
    for (size_t i = 0; i < kGpuMapBuckets; ++i) gpu_map_buckets_[i].store(-1, std::memory_order_relaxed);
    for (size_t i = 0; i < kMaxGpuMaps; ++i) gpu_map_overlapped_[i].store(0u, std::memory_order_relaxed);
    for (const auto& m : ch.gpu_maps) {
        GpuVaMap gm{};
        gm.gpu_va = m.gpu_va;
        gm.cpu_va = m.cpu_va;
        gm.size = m.size;
        gm.handle = m.handle;
        gm.mem_offset = m.mem_offset;
        gm.alloc_flags = m.alloc_flags;
        gm.map_flags = m.map_flags;
        gm.heap_mask = m.heap_mask;
        gm.nvmap_kind = m.nvmap_kind;
        gm.is_implicit = m.is_implicit;
        AddGpuMap(gm, /*bump_tlb=*/false);
    }

    const size_t go_cnt = std::min(ch.gpu_only_regions.size(), kMaxGpuOnlyRegions);
    for (size_t i = 0; i < go_cnt; ++i) {
        gpu_only_regions_[i] = {ch.gpu_only_regions[i].gpu_va, ch.gpu_only_regions[i].end_va};
    }
    gpu_only_region_count_.store(go_cnt, std::memory_order_release);

    nv_as_state_.clear();
    for (const auto& s : ch.as_state) {
        nv_as_state_[s.fd] = {s.va_start, s.va_split, s.va_end, s.big_page_size, s.has_big_pages};
    }

    for (uint32_t i = 0; i < state::kMaxGpuSyncpoints; ++i) {
        __atomic_store_n(&syncpoints_[i], ch.syncpoints[i], __ATOMIC_RELEASE);
        host1x_submitted_syncpt_[i] = ch.host1x_submitted[i];
        syncpt_mirrored_vals_[i] = ch.syncpoints[i];
    }
    for (uint32_t i = 0; i < state::kMaxGpuSyncptCount; ++i) {
        submitted_gpu_syncpt_[kGpuSyncptBase + i] = ch.submitted_gpu_syncpt[i];
        frame_max_gpu_syncpt_[kGpuSyncptBase + i] = ch.syncpoints[kGpuSyncptBase + i];
    }
    nv_fd_kind_.clear();
    for (const auto& [fd, k] : ch.nv_fd_kind) nv_fd_kind_[fd] = static_cast<NvDevKind>(k);
    nv_ch_syncpt_.clear();
    for (const auto& kv : ch.nv_ch_syncpt) nv_ch_syncpt_[kv.first] = kv.second;
    std::memcpy(nx2_gpu_events_, ch.nx2_gpu_events, sizeof(nx2_gpu_events_));
    std::memcpy(nx2_syncpt_events_, ch.nx2_syncpt_events, sizeof(nx2_syncpt_events_));

    const auto& w = snap.wsi;
    present_count_ = w.present_count;
    gpu_present_submitted_ = w.present_count;
    gpu_present_snapped_ = w.present_count;
    gpu_present_done_ = w.present_count;
    vi2_rel_seq_ = w.vi2_rel_seq;
    vi2_rel_issued_.store(w.vi2_rel_issued, std::memory_order_release);
    vi2_displays_.clear();
    for (const auto& d : w.vi2_displays) vi2_displays_.push_back({d.name, d.notif_idx});
    vi2_layers_.clear();
    for (const auto& l : w.vi2_layers) vi2_layers_.push_back({l.token, l.destroy_notif, l.avail_notif, l.held_slots});
    std::memcpy(vi2_notif_bits_, w.vi2_notif_bits, sizeof(vi2_notif_bits_));
    for (size_t i = 0; i < 16u; ++i) nx2_vi2_events_[i].store(w.nx2_vi2_events[i], std::memory_order_release);
    nx2_vi2_notif_ev_.store(w.nx2_vi2_notif_ev, std::memory_order_release);
    vi_vsync_ev_.store(w.vi_vsync_ev, std::memory_order_release);
    vi_binder_ev_ = w.vi_binder_ev;
    for (size_t i = 0; i < state::kMaxBqSlots; ++i) {
        auto& dst = bq_slots_[i];
        const auto& src = w.bq_slots[i];
        dst.prealloc = src.prealloc;
        dst.dequeued = src.dequeued;
        dst.width = src.width;
        dst.height = src.height;
        dst.nvmap_handle = src.nvmap_handle;
        dst.offset = src.offset;
        std::memcpy(dst.raw, src.raw, sizeof(dst.raw));
    }
    bq_w_ = w.bq_w;
    bq_h_ = w.bq_h;
    bq_next_slot_ = w.bq_next_slot;
    bq_buffer_count_ = w.bq_buffer_count;

    const uint64_t new_tlb_epoch = gpu_tlb_epoch_.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
    pthread_mutex_unlock(&ipc_mtx_);

    if (snap.has_stage1 && !stage1->RestoreStateSnapshot(snap.stage1))
        return SetErr(err, "Failed to restore Stage 1 synchronization state");

    const auto triggers = state::ComputeGpuResyncTriggers(snap);
    if (recorder != nullptr) {
        recorder->SetGpuTlbEpoch(new_tlb_epoch);
        recorder->SetPresentSurface(w.present_rt_va, w.present_crop_w, w.present_crop_h, w.present_flip_v);
    }
    if (out_triggers) *out_triggers = triggers;
    return true;
}

bool IpcHle::RestoreGpuSnapshot(const state::GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                                std::string* err) {
    if (!RestoreGpuMetadata(snap, recorder, stage1, out_triggers, err)) return false;
    const auto triggers = state::ComputeGpuResyncTriggers(snap);
    if (recorder && triggers.restore_image_history && !recorder->RestoreImageHistory(snap.image_history))
        return SetErr(err, "Failed to restore GPU image history");
    if (recorder && !snap.gpu_ssbos.empty()) {
        struct Reader {
            const std::vector<state::GpuSsboRecord>& records;
            size_t index = 0;
        } reader{snap.gpu_ssbos};
        const bool ok = recorder->RestoreGpuWrittenSsbosStream(
            [](void* user, bool* more, gpu::GpuSsboSnapshotHeader* hdr) {
                auto& r = *static_cast<Reader*>(user);
                *more = r.index < r.records.size();
                if (*more) *hdr = r.records[r.index].header;
                return true;
            },
            [](void* user, uint8_t* dst, size_t bytes) {
                auto& r = *static_cast<Reader*>(user);
                if (r.index >= r.records.size() || r.records[r.index].data.size() != bytes) return false;
                std::memcpy(dst, r.records[r.index++].data.data(), bytes);
                return true;
            },
            &reader, fastmem_base_,
            [](uint64_t va, uint64_t* contig, uint32_t worker, void* user) {
                return static_cast<IpcHle*>(user)->TranslateGpuVaSpanTS(va, contig, worker);
            }, this);
        if (!ok || reader.index != snap.gpu_ssbos.size())
            return SetErr(err, "Failed to restore GPU storage buffers");
    }
    RestoreWrittenRanges(recorder, stage1);
    if (out_triggers) *out_triggers = triggers;
    return true;
}

bool IpcHle::TransferGpuStream(state::Archive& ar, gpu::ParallelRecorder* recorder,
                               gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                               std::string* err) {
    struct StreamCtx {
        IpcHle* ipc = nullptr;
        gpu::ParallelRecorder* recorder = nullptr;
        gpu::Stage1FrontEnd* stage1 = nullptr;
        state::GpuResyncTriggers* out_triggers = nullptr;
        uint32_t img_stripes = 0u;
        uint64_t img_bytes = 0ull;
        uint32_t ssbo_count = 0u;
        uint64_t ssbo_bytes = 0ull;
        gpu::ImageHistorySink active_img_sink = nullptr;
        void* active_img_user = nullptr;
        gpu::GpuSsboSink active_ssbo_sink = nullptr;
        void* active_ssbo_user = nullptr;
    } ctx{this, recorder, stage1, out_triggers};

    state::GpuStreamHooks hooks{};
    hooks.user = &ctx;

    if (!ar.Reading()) {
        auto snap = std::make_unique<state::GpuCheckpointSnapshot>();
        if (!CaptureGpuMetadata(*snap, recorder, stage1, err)) return false;
        if (recorder != nullptr) {
            recorder->WaitAllInFlight();
            hooks.capture_images = [](void* u, gpu::ImageHistorySink sink, void* sink_user,
                                      uint64_t max_total_bytes, uint64_t priority_rt_va) -> bool {
                auto* c = static_cast<StreamCtx*>(u);
                if (!c || !c->recorder) return true;
                c->active_img_sink = sink;
                c->active_img_user = sink_user;
                const bool ok = c->recorder->CaptureImageHistory(
                    [](void* cu, const gpu::ImageHistory& hdr, const uint8_t* data, size_t n) -> bool {
                        auto* sc = static_cast<StreamCtx*>(cu);
                        if (!sc || !sc->active_img_sink(sc->active_img_user, hdr, data, n)) return false;
                        ++sc->img_stripes;
                        sc->img_bytes += n;
                        return true;
                    },
                    c, static_cast<size_t>(max_total_bytes), priority_rt_va,
                    gpu::ParallelRecorder::HistoryMode::Checkpoint);
                c->active_img_sink = nullptr;
                c->active_img_user = nullptr;
                return ok;
            };
            hooks.capture_ssbos = [](void* u, gpu::GpuSsboSink sink, void* sink_user,
                                     uint64_t max_total_bytes) -> bool {
                auto* c = static_cast<StreamCtx*>(u);
                if (!c || !c->recorder) return true;
                c->active_ssbo_sink = sink;
                c->active_ssbo_user = sink_user;
                const bool ok = c->recorder->CaptureGpuWrittenSsbos(
                    [](void* cu, const gpu::GpuSsboSnapshotHeader& hdr, const uint8_t* data, size_t n) -> bool {
                        auto* sc = static_cast<StreamCtx*>(cu);
                        if (!sc || !sc->active_ssbo_sink(sc->active_ssbo_user, hdr, data, n)) return false;
                        ++sc->ssbo_count;
                        sc->ssbo_bytes += n;
                        return true;
                    },
                    c, static_cast<size_t>(max_total_bytes), nullptr, nullptr, c->ipc->fastmem_base_,
                    [](uint64_t va, uint64_t* contig, uint32_t worker, void* user) {
                        return static_cast<IpcHle*>(user)->TranslateGpuVaSpanTS(va, contig, worker);
                    }, c->ipc);
                c->active_ssbo_sink = nullptr;
                c->active_ssbo_user = nullptr;
                return ok;
            };
        }
        if (!state::GpuState::Transfer(ar, *snap, err, &hooks)) return false;
        platform::Log("state: GPU stream saved (images=%u stripes / %.2f MiB, ssbos=%u / %.2f MiB)",
                      ctx.img_stripes, static_cast<double>(ctx.img_bytes) / (1024.0 * 1024.0),
                      ctx.ssbo_count, static_cast<double>(ctx.ssbo_bytes) / (1024.0 * 1024.0));
        return true;
    }

    hooks.prepare_restore = [](void* u, const state::GpuCheckpointSnapshot& snap, std::string* e) -> bool {
        auto* c = static_cast<StreamCtx*>(u);
        return c->ipc->RestoreGpuMetadata(snap, c->recorder, c->stage1, c->out_triggers, e);
    };
    if (recorder != nullptr) {
        hooks.restore_images = [](void* u, gpu::ImageHistoryHeaderSource next_hdr,
                                  gpu::ImageHistoryBytesReader read_bytes, void* src_user,
                                  uint32_t* out_stripes, uint64_t* out_bytes) -> bool {
            auto* c = static_cast<StreamCtx*>(u);
            const bool ok = c->recorder->RestoreImageHistoryStream(
                next_hdr, read_bytes, src_user, out_stripes, out_bytes);
            if (ok) {
                c->img_stripes = out_stripes ? *out_stripes : 0u;
                c->img_bytes = out_bytes ? *out_bytes : 0ull;
            }
            return ok;
        };
        hooks.restore_ssbos = [](void* u, gpu::GpuSsboHeaderSource next_hdr,
                                 gpu::GpuSsboBytesReader read_bytes, void* src_user,
                                 uint32_t* out_count, uint64_t* out_bytes) -> bool {
            auto* c = static_cast<StreamCtx*>(u);
            const bool ok = c->recorder->RestoreGpuWrittenSsbosStream(
                next_hdr, read_bytes, src_user, c->ipc->fastmem_base_,
                [](uint64_t gva, uint64_t* out_contig, uint32_t wid, void* tu) -> uint64_t {
                    return static_cast<IpcHle*>(tu)->TranslateGpuVaSpanTS(gva, out_contig, wid);
                },
                c->ipc, out_count, out_bytes);
            if (ok) {
                c->ssbo_count = out_count ? *out_count : 0u;
                c->ssbo_bytes = out_bytes ? *out_bytes : 0ull;
            }
            return ok;
        };
    }

    auto snap = std::make_unique<state::GpuCheckpointSnapshot>();
    if (!state::GpuState::Transfer(ar, *snap, err, &hooks)) return false;

    if (!recorder && (!snap->image_history.empty() || !snap->gpu_ssbos.empty()))
        return SetErr(err, "Missing GPU recorder for saved resources");
    RestoreWrittenRanges(recorder, stage1);
    if (out_triggers) *out_triggers = snap->resync_triggers;
    platform::Log("state: GPU stream restored (images=%u stripes / %.2f MiB, ssbos=%u / %.2f MiB)",
                  ctx.img_stripes, static_cast<double>(ctx.img_bytes) / (1024.0 * 1024.0),
                  ctx.ssbo_count, static_cast<double>(ctx.ssbo_bytes) / (1024.0 * 1024.0));
    return true;
}


IpcHleServiceState::IpcHleServiceState() = default;
IpcHleServiceState::~IpcHleServiceState() = default;
IpcHleGpuState::IpcHleGpuState() = default;
IpcHleGpuState::~IpcHleGpuState() = default;

IpcHle::IpcHle() {
    host1x_video_ = std::make_unique<video::Host1xEngine>();
    audren_mixer_ = std::make_unique<audio::AudrenMixer>();
    hwopus_pool_ = std::make_unique<audio::HwOpusPool>();
    video_time_ = std::make_unique<video::VideoTimeline>();
#ifndef MARIACHII_PUBLIC_BUILD
    mboot_recorder_ = std::make_unique<MbootRecorder>();
#endif
    previous_faults_ = std::make_unique<memory::FaultStats>();
}

IpcHle::~IpcHle() = default;

void IpcHle::SetDebugState(gpu::DebugControlState* dbg) {
#ifndef MARIACHII_PUBLIC_BUILD
    if (dbg_state_ != nullptr && dbg_state_ != dbg) {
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
    dbg_state_ = dbg;
    if (dbg != nullptr) {
        dbg->hot_wake_user = this;
        dbg->hot_wake_fn = &IpcHle::HotWakeThunk;
#ifndef MARIACHII_PUBLIC_BUILD
        pthread_mutex_lock(&dbg->mtx);
        dbg->mboot_user = this;
        dbg->mboot_export_fn = [](void* u, std::vector<uint8_t>& out, std::string* err) {
            return static_cast<IpcHle*>(u)->ExportMbootCompressed(out, err);
        };
        dbg->mboot_status_fn = [](void* u, uint32_t armed) {
            return static_cast<IpcHle*>(u)->MbootStatusJson(armed);
        };
        dbg->mboot_stop_fn = [](void* u) {
            static_cast<IpcHle*>(u)->StopMbootRecording();
        };
        pthread_mutex_unlock(&dbg->mtx);
#endif
    }
    if (stage1_ != nullptr) stage1_->SetDebugState(dbg);
}


uint32_t IpcHle::ActiveSyncMode() const {
    return dbg_state_ != nullptr ? dbg_state_->flag_sync_mode.load(std::memory_order_relaxed) : 1u;
}

#ifndef MARIACHII_PUBLIC_BUILD
void IpcHle::StartMbootRecording(uint32_t max_presents, const char* build_rev) {
    mboot_am_poll_count_ = 0u;
    mboot_recorder_->Start(program_id_, max_presents, build_rev);
}
void IpcHle::StopMbootRecording() { mboot_recorder_->Stop(); }
bool IpcHle::IsMbootRecording() const { return mboot_recorder_->IsRecording(); }
bool IpcHle::ExportMbootCompressed(std::vector<uint8_t>& out, std::string* err) {
    return mboot_recorder_->ExportCompressed(out, err);
}
std::string IpcHle::MbootStatusJson(uint32_t armed_presents) const {
    return mboot_recorder_->StatusJson(armed_presents);
}
#endif

} // namespace mariachii::kernel

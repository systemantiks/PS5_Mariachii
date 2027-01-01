// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/ipc_state.h"

#include <algorithm>
#include <unordered_set>

namespace mariachii::state {
namespace {

bool SetErr(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

bool TransferAudOutBufRec(Archive& ar, AudOutBufRecord& b) {
    return ar(b.client_ptr, b.samples_va, b.data_sz, b.frames_total, b.frames_consumed, b.channels);
}

bool TransferAudOutSnap(Archive& ar, AudOutSnapshot& ao) {
    if (!ar(ao.state, ao.channels, ao.event_handle, ao.played_samples)) return false;
    uint32_t app_cnt = 0, reg_cnt = 0;
    if (!ar.Count(ao.appended, kMaxAudOutBuffers, app_cnt)) return false;
    if (ar.Reading()) ao.appended.resize(app_cnt);
    for (auto& b : ao.appended)
        if (!TransferAudOutBufRec(ar, b)) return false;
    if (!ar.Count(ao.registered, kMaxAudOutBuffers, reg_cnt)) return false;
    if (ar.Reading()) ao.registered.resize(reg_cnt);
    for (auto& b : ao.registered)
        if (!TransferAudOutBufRec(ar, b)) return false;
    return ar.Vector(ao.released, kMaxAudOutBuffers);
}

} // namespace

bool ValidateIpcSnapshot(const IpcSnapshot& snap, std::string* err) {
    if (snap.handles.size() > kMaxIpcHandles || snap.domain_objs.size() > kMaxIpcDomainObjs ||
        snap.free_event_handles.size() > kMaxIpcFreeEvents ||
        snap.hid_mappings.size() > kMaxIpcHidMappings ||
        snap.domain_save_roots.size() > kMaxIpcSaveRoots ||
        snap.save_info_readers.size() > kMaxIpcSaveRoots ||
        snap.native_mems.size() > kMaxIpcNativeMems ||
        snap.native_imgs.size() > kMaxIpcNativeImgs ||
        snap.decoder_imgs.size() > kMaxIpcDecoderImgs ||
        snap.decoders.size() > kMaxIpcDecoders ||
        snap.nv_as_mappings.size() > kMaxIpcNvAsMaps ||
        snap.nv_ch_user_data.size() > kMaxIpcHandles ||
        snap.nv_query_events.size() > kMaxIpcHandles ||
        snap.nv_zbc_colors.size() > kMaxIpcZbcEntries ||
        snap.nv_zbc_depths.size() > kMaxIpcZbcEntries ||
        snap.nv_zbc_stencils.size() > kMaxIpcZbcEntries ||
        snap.audout_sessions.size() > kMaxIpcAudOutSessions ||
        snap.hwacod_managers.size() > kMaxIpcHwacodManagers ||
        snap.am_storages.size() > kMaxIpcAmStorages ||
        snap.am_applets.size() > kMaxIpcAmApplets ||
        snap.nifm_requests.size() > kMaxIpcNifmRequests ||
        snap.mm_sessions.size() > kMaxIpcMmSessions) {
        return SetErr(err, "IPC state table exceeds capacity");
    }

    if (snap.next_domain_obj_id < 2u || snap.next_domain_obj_id > kMaxIpcDomainObjs)
        return SetErr(err, "Invalid IPC next domain object ID");
    if (snap.next_event_handle < 0x50001u)
        return SetErr(err, "Invalid IPC next event handle");

    std::unordered_set<uint32_t> seen_slots;
    seen_slots.reserve(snap.handles.size());
    for (const auto& h : snap.handles) {
        if (h.slot >= kMaxIpcHandles || !seen_slots.insert(h.slot).second)
            return SetErr(err, "Invalid or duplicate IPC handle slot");
    }

    std::unordered_set<uint32_t> seen_doms;
    seen_doms.reserve(snap.domain_objs.size());
    for (const auto& d : snap.domain_objs) {
        if (d.dom_id < 2u || d.dom_id >= kMaxIpcDomainObjs || !seen_doms.insert(d.dom_id).second)
            return SetErr(err, "Invalid or duplicate IPC domain object ID");
    }

    for (const auto& m : snap.hid_mappings) {
        if ((m.va & 0xFFFull) != 0ull || m.va >= (1ull << 48) || m.size > (64ull << 20))
            return SetErr(err, "Invalid IPC HID shared memory mapping");
    }

    for (const auto& r : snap.domain_save_roots) {
        if (r.dom_id < 2u || r.dom_id >= kMaxIpcDomainObjs ||
            uint8_t(r.kind) > uint8_t(IpcSaveRootKind::TempSave))
            return SetErr(err, "Invalid IPC save root record");
    }

    for (const auto& im : snap.native_imgs) {
        if (im.alias_gpu_vas.size() > kMaxIpcImgAliases)
            return SetErr(err, "Native image alias list exceeds capacity");
    }
    for (const auto& im : snap.decoder_imgs) {
        if (im.alias_gpu_vas.size() > kMaxIpcImgAliases)
            return SetErr(err, "Decoder image alias list exceeds capacity");
    }

    std::unordered_set<uint32_t> video_handles, video_syncpts, video_events;
    size_t history_budget = video::VdecCheckpoint::kMaxHistoryBytes;
    for (const auto& session : snap.decoders) {
        const auto& d = session.decoder;
        const auto event = session.event;
        if (session.handle < 0x10000u ||
            std::none_of(snap.handles.begin(), snap.handles.end(), [&](const auto& h) {
                return h.slot == session.handle - 0x10000u && h.service_kind == kVideoService;
            }) || !video_handles.insert(session.handle).second ||
            session.syncpt < kVideoSyncptBase || session.syncpt >= kVideoSyncptBase + kMaxIpcDecoders ||
            !video_syncpts.insert(session.syncpt).second ||
            (event && (event < 0x50001u || event >= snap.next_event_handle ||
                       !video_events.insert(event).second ||
                       std::find(snap.free_event_handles.begin(), snap.free_event_handles.end(), event) !=
                           snap.free_event_handles.end())))
            return SetErr(err, "Invalid video service binding");
        if (!d.width || !d.height || d.width > 4096 || d.height > 4096 ||
            d.mime.size() > 63 || d.mime.find('\0') != std::string::npos ||
            d.config.size() > video::VdecCheckpoint::kMaxConfig ||
            d.registered.size() > video::VdecCheckpoint::kMaxImages ||
            d.available.size() > video::VdecCheckpoint::kMaxImages ||
            d.outputs.size() > video::VdecCheckpoint::kMaxImages ||
            !d.ValidHistory(history_budget) ||
            (!d.configured && (!d.mime.empty() || !d.config.empty() || !d.outputs.empty())))
            return SetErr(err, "Invalid video checkpoint");
        for (const auto& out : d.outputs) {
            if (!out.width || !out.height || out.width > 4096 || out.height > 4096)
                return SetErr(err, "Invalid video output dimensions");
        }
    }

    for (const auto& ao : snap.audout_sessions) {
        if (ao.state.state > 1u || (ao.state.channels != 2u && ao.state.channels != 6u))
            return SetErr(err, "Invalid IPC AudOut session");
        if (ao.state.appended.size() > kMaxAudOutBuffers ||
            ao.state.registered.size() > kMaxAudOutBuffers ||
            ao.state.released.size() > kMaxAudOutBuffers)
            return SetErr(err, "IPC AudOut buffer queue exceeds capacity");
    }
    if (snap.audout_last_channels != 2u && snap.audout_last_channels != 6u)
        return SetErr(err, "Invalid IPC AudOut channel count");

    for (const auto& hm : snap.hwacod_managers) {
        if (hm.instances.size() > kMaxIpcHwacodInstances)
            return SetErr(err, "IPC Hwacod instance list exceeds capacity");
    }

    auto kind = [&](uint32_t id) {
        for (const auto& obj : snap.domain_objs) {
            if (obj.dom_id == id) return obj.kind;
        }
        return 0u;
    };
    std::unordered_set<uint32_t> storage_ids, owners, applet_ids;
    size_t total_am_bytes = 0;
    for (const auto& st : snap.am_storages) {
        const auto service = kind(st.dom_id);
        if ((service != kAmStorage && service != kAmStorageAccessor) || !storage_ids.insert(st.dom_id).second)
            return SetErr(err, "Invalid IPC AM storage domain ID");
        if (st.owner) {
            if (!st.data.empty() || !owners.count(st.owner))
                return SetErr(err, "Invalid IPC AM storage owner");
        } else {
            owners.insert(st.dom_id);
        }
        if (st.data.size() > kMaxIpcAmStorageTotalBytes - total_am_bytes)
            return SetErr(err, "IPC AM storage total exceeds 16 MiB budget");
        total_am_bytes += st.data.size();
    }
    std::unordered_set<uint32_t> keyboard_events;
    for (const auto& ap : snap.am_applets) {
        if (kind(ap.dom_id) != kAmAppletAccessor || !applet_ids.insert(ap.dom_id).second)
            return SetErr(err, "Invalid IPC applet domain ID");
        if (ap.applet_id != kKeyboardApplet) continue;
        const auto& kb = ap.keyboard;
        const bool is_inline = ap.mode == 1 || ap.mode == 3;
        if (kb.maximum == 0 || kb.maximum > 500 || kb.minimum > kb.maximum ||
            kb.select >= 16 || kb.back >= 16 || kb.select == kb.back ||
            (kb.hidden && (!kb.started || kb.completed || !is_inline)) ||
            (!is_inline && kb.started && !kb.completed))
            return SetErr(err, "Invalid idle keyboard state");
        for (auto event : {ap.state_changed_ev, ap.pop_out_ev, ap.pop_interactive_ev, ap.unknown170_ev}) {
            if (event < 0x50001u || event >= snap.next_event_handle ||
                !keyboard_events.insert(event).second ||
                std::find(snap.free_event_handles.begin(), snap.free_event_handles.end(), event) !=
                    snap.free_event_handles.end())
                return SetErr(err, "Invalid keyboard event binding");
        }
    }

    if (snap.bsd_next_fd < 1 || snap.bsd_next_fd > kMaxIpcSocketFd ||
        std::any_of(std::begin(snap.bsd_nonblock), std::end(snap.bsd_nonblock), [](uint8_t v) { return v > 1u; }))
        return SetErr(err, "Invalid IPC socket table");

    return true;
}

bool IpcState::Transfer(Archive& ar, IpcSnapshot& snap, std::string* err) {
    const uint32_t version = ar.IpcVersion();
    if (!ar.BeginSection(kTagIpc, version)) return SetErr(err, ar.Error());
    if (!ar.Reading()) {
        std::string v_err;
        if (!ValidateIpcSnapshot(snap, &v_err)) {
            ar.Require(false, v_err.c_str());
            return SetErr(err, v_err.c_str());
        }
        ar.SetFlags(ar.Flags() | kSecIpc);
    } else {
        snap = {};
    }

    uint32_t cnt = 0;
    if (!ar.Count(snap.handles, kMaxIpcHandles, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.handles.resize(cnt);
    for (auto& h : snap.handles) {
        if (!ar(h.slot, h.service_kind, h.is_domain, h.name)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.domain_objs, kMaxIpcDomainObjs, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.domain_objs.resize(cnt);
    for (auto& d : snap.domain_objs) {
        if (!ar(d.dom_id, d.kind)) return SetErr(err, ar.Error());
    }

    if (!ar(snap.next_domain_obj_id, snap.next_event_handle) ||
        !ar.Vector(snap.free_event_handles, kMaxIpcFreeEvents))
        return SetErr(err, ar.Error());

    if (!ar.Count(snap.hid_mappings, kMaxIpcHidMappings, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.hid_mappings.resize(cnt);
    for (auto& m : snap.hid_mappings) {
        if (!ar(m.va, m.size, m.aliased)) return SetErr(err, ar.Error());
    }
    if (!ar(snap.hid_aliased_initialized, snap.hid_npad_comm_mode)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.domain_save_roots, kMaxIpcSaveRoots, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.domain_save_roots.resize(cnt);
    for (auto& r : snap.domain_save_roots) {
        if (!ar(r.dom_id, r.kind, r.id, r.index)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.save_info_readers, kMaxIpcSaveRoots, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.save_info_readers.resize(cnt);
    for (auto& r : snap.save_info_readers) {
        if (!ar(r.dom_id, r.space_id, r.only_cache, r.unfiltered, r.done)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.native_mems, kMaxIpcNativeMems, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.native_mems.resize(cnt);
    for (auto& m : snap.native_mems) {
        if (!ar(m.id, m.addr, m.size, m.parent, m.parent_offset, m.is_gpu_va)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.native_imgs, kMaxIpcNativeImgs, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.native_imgs.resize(cnt);
    for (auto& im : snap.native_imgs) {
        if (!ar(im.id, im.mem_id, im.offset, im.size, im.pref, im.gpu_maps, im.mapped_here, im.primary_mapped) ||
            !ar.Vector(im.alias_gpu_vas, kMaxIpcImgAliases))
            return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.decoder_imgs, kMaxIpcDecoderImgs, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.decoder_imgs.resize(cnt);
    for (auto& im : snap.decoder_imgs) {
        if (!ar(im.id, im.mem_id, im.offset, im.size, im.pref, im.gpu_read, im.pitch_frame, im.is_chat_camera,
                im.gpu_maps, im.mapped_here, im.primary_mapped) ||
            !ar.Vector(im.alias_gpu_vas, kMaxIpcImgAliases))
            return SetErr(err, ar.Error());
    }
    if (!ar(snap.next_decoder_alias_va, snap.active_decoder_aliases, snap.next_decoder_syncpt) ||
        !ar.Count(snap.decoders, kMaxIpcDecoders, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.decoders.resize(cnt);
    size_t history_budget = video::VdecCheckpoint::kMaxHistoryBytes;
    for (auto& session : snap.decoders) {
        auto& d = session.decoder;
        uint32_t n = 0;
        if (!ar(session.handle, session.syncpt, session.event, d.configured, d.width, d.height,
                d.completed, d.handed, d.submitted, d.decoded, d.last_pts) ||
            !ar.Text(d.mime, 63) || !ar.Vector(d.config, video::VdecCheckpoint::kMaxConfig) ||
            !ar.Vector(d.registered, video::VdecCheckpoint::kMaxImages) ||
            !ar.Count(d.available, video::VdecCheckpoint::kMaxImages, n))
            return SetErr(err, ar.Error());
        if (ar.Reading()) d.available.resize(n);
        for (auto& image : d.available) {
            if (!ar(image.id, image.fence_done, image.release, image.syncpt, image.value))
                return SetErr(err, ar.Error());
        }
        if (!ar.Count(d.outputs, video::VdecCheckpoint::kMaxImages, n)) return SetErr(err, ar.Error());
        if (ar.Reading()) d.outputs.resize(n);
        for (auto& out : d.outputs) {
            if (!ar(out.image, out.width, out.height, out.pts_us, out.frame_interval_us, out.end))
                return SetErr(err, ar.Error());
        }
        if (!ar(d.active, d.clock, d.acquired, d.has_decoded_pts, d.acquired_image, d.clock_age, d.clock_pts,
                d.acquired_age, d.acquired_pts, d.acquired_presents, d.acquired_interval, d.last_decoded_pts) ||
            !ar.Count(d.prefix, video::VdecCheckpoint::kMaxPackets, n)) return SetErr(err, ar.Error());
        if (ar.Reading()) d.prefix.resize(n);
        for (auto& pkt : d.prefix) {
            if (!ar(pkt.pts_us, pkt.pictures) || !ar.Vector(pkt.data, history_budget))
                return SetErr(err, ar.Error());
            history_budget -= pkt.data.size();
        }
        if (!ar(d.held) || !ar.Count(d.pending, video::Nx2VideoEngine::kMaxQueuedInputs + size_t(d.held), n))
            return SetErr(err, ar.Error());
        if (ar.Reading()) d.pending.resize(n);
        for (auto& pkt : d.pending) {
            if (!ar(pkt.pts_us) || !ar.Vector(pkt.data, history_budget)) return SetErr(err, ar.Error());
            history_budget -= pkt.data.size();
        }
        if (!ar.Count(d.ready, video::Nx2VideoEngine::kMaxDecodedAhead, n)) return SetErr(err, ar.Error());
        if (ar.Reading()) d.ready.resize(n);
        for (auto& p : d.ready)
            if (!ar(p.width, p.height, p.pts_us, p.interval_us)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.nv_as_mappings, kMaxIpcNvAsMaps, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_as_mappings.resize(cnt);
    for (auto& m : snap.nv_as_mappings) {
        if (!ar(m.gpu_va, m.size, m.handle)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.nv_ch_user_data, kMaxIpcHandles, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_ch_user_data.resize(cnt);
    for (auto& kv : snap.nv_ch_user_data)
        if (!ar(kv.first, kv.second)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.nv_query_events, kMaxIpcHandles, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_query_events.resize(cnt);
    for (auto& kv : snap.nv_query_events)
        if (!ar(kv.first, kv.second)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.nv_zbc_colors, kMaxIpcZbcEntries, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_zbc_colors.resize(cnt);
    for (auto& z : snap.nv_zbc_colors)
        if (!ar(z.color_ds, z.color_l2, z.format, z.ref_cnt)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.nv_zbc_depths, kMaxIpcZbcEntries, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_zbc_depths.resize(cnt);
    for (auto& z : snap.nv_zbc_depths)
        if (!ar(z.depth, z.format, z.ref_cnt)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.nv_zbc_stencils, kMaxIpcZbcEntries, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nv_zbc_stencils.resize(cnt);
    for (auto& z : snap.nv_zbc_stencils)
        if (!ar(z.depth, z.format, z.ref_cnt)) return SetErr(err, ar.Error());

    if (!ar(snap.subch_class, snap.dma_sem_addr, snap.dma_sem_payload, snap.dma_src_addr, snap.dma_dst_addr,
            snap.dma_pitch_in, snap.dma_pitch_out, snap.dma_line_len, snap.dma_line_count,
            snap.i2m_line_len, snap.i2m_line_count, snap.i2m_dst_addr, snap.i2m_dst_pitch, snap.i2m_offset,
            snap.i2m_linear, snap.i2m_active, snap.nx2_vi2_vsync_mask, snap.nx2_vi2_bound_mask,
            snap.vi2_recorded_ticks, snap.vi2_recorded_valid, snap.last_swap_word, snap.last_swap_interval,
            snap.last_req_hz))
        return SetErr(err, ar.Error());

    if (!ar.Count(snap.audout_sessions, kMaxIpcAudOutSessions, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.audout_sessions.resize(cnt);
    for (auto& ao : snap.audout_sessions) {
        if (!ar(ao.key) || !TransferAudOutSnap(ar, ao.state)) return SetErr(err, ar.Error());
    }
    if (!ar(snap.audout_last_channels)) return SetErr(err, ar.Error());

    if (!ar.Count(snap.hwacod_managers, kMaxIpcHwacodManagers, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.hwacod_managers.resize(cnt);
    for (auto& hm : snap.hwacod_managers) {
        if (!ar(hm.key, hm.tag, hm.event_handle, hm.process_address, hm.process_size, hm.ring,
                hm.io_offset, hm.io_size, hm.instance_count, hm.input_stride, hm.output_stride,
                hm.io_count, hm.write_index))
            return SetErr(err, ar.Error());
        uint32_t icnt = 0;
        if (!ar.Count(hm.instances, kMaxIpcHwacodInstances, icnt)) return SetErr(err, ar.Error());
        if (ar.Reading()) hm.instances.resize(icnt);
        for (auto& inst : hm.instances) {
            if (!ar(inst.live, inst.kind, inst.rate, inst.channels, inst.frame_samples, inst.pool_key))
                return SetErr(err, ar.Error());
        }
    }
    if (!ar(snap.hwacod_next_tag)) return SetErr(err, ar.Error());

    if (!ar(snap.steady_internal_offset, snap.steady_test_offset, snap.apm_perf_cfg,
            snap.aoc_changed_ev, snap.aoc_purchased_ev, snap.friend_notify_ev, snap.friend_completion_ev,
            snap.bcat_progress_ev, snap.am_hdcp_ev, snap.am_launchable_ev, snap.am_disp_res_change_ev,
            snap.am_sleep_lock_ev, snap.am_susp_tick_ev, snap.am_gpu_err_ev, snap.am_friend_invite_ev,
            snap.am_notif_channel_ev, snap.am_health_warning_ev, snap.am_op_mode_refresh_ev,
            snap.am_license_upgrade_ev, snap.am_focus_msg_sent, snap.am_preselected_user_popped,
            snap.nx2_chat_events, snap.nx2_camera_event, snap.chat_session_events))
        return SetErr(err, ar.Error());

    if (!ar.Count(snap.am_storages, kMaxIpcAmStorages, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.am_storages.resize(cnt);
    size_t total_am = 0;
    for (auto& st : snap.am_storages) {
        if (!ar(st.dom_id, st.owner)) return SetErr(err, ar.Error());
        const size_t rem = kMaxIpcAmStorageTotalBytes - total_am;
        if (!ar.Vector(st.data, rem)) return SetErr(err, ar.Error());
        total_am += st.data.size();
    }

    if (!ar.Count(snap.am_applets, kMaxIpcAmApplets, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.am_applets.resize(cnt);
    for (auto& ap : snap.am_applets) {
        if (!ar(ap.dom_id, ap.applet_id, ap.mode, ap.mii_applet_mode, ap.state_changed_ev, ap.pop_out_ev,
                ap.pop_interactive_ev, ap.unknown170_ev, ap.completed, ap.out_data_popped,
                ap.ctrl_min_players, ap.ctrl_max_players, ap.ctrl_single_mode, ap.ctrl_has_user_arg,
                ap.web_lib_version, ap.web_shim_kind))
            return SetErr(err, ar.Error());
        if (ap.applet_id == kKeyboardApplet) {
            auto& kb = ap.keyboard;
            if (!ar(kb.minimum, kb.maximum, kb.back, kb.select, kb.started, kb.completed, kb.hidden,
                    kb.utf8, kb.allow_delete, kb.changed_v2, kb.moved_v2))
                return SetErr(err, ar.Error());
        }
    }

    if (!ar.Count(snap.nifm_requests, kMaxIpcNifmRequests, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.nifm_requests.resize(cnt);
    for (auto& nr : snap.nifm_requests) {
        if (!ar(nr.dom_id, nr.ev0, nr.ev1, nr.state, nr.failed_after_submit)) return SetErr(err, ar.Error());
    }

    if (!ar.Count(snap.mm_sessions, kMaxIpcMmSessions, cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) snap.mm_sessions.resize(cnt);
    for (auto& ms : snap.mm_sessions) {
        if (!ar(ms.module, ms.request_id, ms.min, ms.max, ms.auto_clear)) return SetErr(err, ar.Error());
    }
    if (!ar(snap.mm_next_request_id)) return SetErr(err, ar.Error());

    // An older state leaves the socket model as a fresh session starts it.
    if (version >= 5u && !ar(snap.bsd_next_fd, snap.bsd_loopback_mask, snap.bsd_sock_type, snap.bsd_sock_proto,
                             snap.bsd_fd_flags, snap.bsd_nonblock))
        return SetErr(err, ar.Error());

    if (!ar.EndSection(kTagIpc)) return SetErr(err, ar.Error());
    std::string v_err;
    if (!ValidateIpcSnapshot(snap, &v_err)) {
        ar.Require(false, v_err.c_str());
        return SetErr(err, v_err.c_str());
    }
    return true;
}

} // namespace mariachii::state

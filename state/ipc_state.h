// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive.h"
#include "state/audio_state.h"
#include "video/nx2_vdec.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::state {

inline constexpr uint32_t kTagIpc = 0x31435049u; // "IPC1" LE
inline constexpr uint32_t kIpcSectionVersion = 5u;

inline constexpr size_t kMaxIpcHandles = 1024u;
inline constexpr size_t kMaxIpcDomainObjs = 8192u;
inline constexpr size_t kMaxIpcFreeEvents = 4096u;
inline constexpr size_t kMaxIpcHidMappings = 16u;
inline constexpr size_t kMaxIpcSaveRoots = 512u;
inline constexpr size_t kMaxIpcNativeMems = 4096u;
inline constexpr size_t kMaxIpcNativeImgs = 4096u;
inline constexpr size_t kMaxIpcDecoderImgs = 1024u;
inline constexpr uint32_t kVideoService = 19u;
inline constexpr uint32_t kVideoSyncptBase = 172u;
inline constexpr size_t kMaxIpcDecoders = 16u;
inline constexpr size_t kMaxIpcImgAliases = 64u;
inline constexpr size_t kMaxIpcNvAsMaps = 32768u;
inline constexpr size_t kMaxIpcZbcEntries = 256u;
inline constexpr size_t kMaxIpcAudOutSessions = 32u;
inline constexpr size_t kMaxIpcHwacodManagers = 16u;
inline constexpr size_t kMaxIpcHwacodInstances = 64u;
inline constexpr size_t kMaxIpcAmStorages = 256u;
inline constexpr size_t kMaxIpcAmStorageTotalBytes = 16u << 20;
inline constexpr size_t kMaxIpcAmApplets = 64u;
inline constexpr uint32_t kKeyboardApplet = 0x11u;
inline constexpr uint32_t kAmAppletAccessor = 10u, kAmStorage = 11u, kAmStorageAccessor = 12u;
inline constexpr size_t kMaxIpcNifmRequests = 64u;
inline constexpr size_t kMaxIpcMmSessions = 64u;
inline constexpr size_t kIpcSockets = 128u;
inline constexpr int32_t kMaxIpcSocketFd = 120;

struct IpcHandleRecord {
    uint32_t slot = 0;
    uint32_t service_kind = 0;
    bool is_domain = false;
    char name[16]{};
};

struct IpcDomainObjRecord {
    uint32_t dom_id = 0;
    uint32_t kind = 0;
};

struct IpcHidMappingRecord {
    uint64_t va = 0;
    uint64_t size = 0;
    bool aliased = false;
};

enum class IpcSaveRootKind : uint8_t {
    LiveSave = 0,
    ForeignSave = 1,
    SystemSave = 2,
    CacheSave = 3,
    TempSave = 4,
};

struct IpcSaveRootRecord {
    uint32_t dom_id = 0;
    IpcSaveRootKind kind = IpcSaveRootKind::LiveSave;
    uint64_t id = 0;
    uint32_t index = 0;
};

struct IpcSaveInfoReaderRecord {
    uint32_t dom_id = 0;
    uint8_t space_id = 1;
    bool only_cache = false;
    bool unfiltered = true;
    bool done = false;
};

struct IpcNativeMemRecord {
    uint32_t id = 0;
    uint64_t addr = 0;
    uint64_t size = 0;
    uint32_t parent = 0;
    uint64_t parent_offset = 0;
    bool is_gpu_va = false;
};

struct IpcNativeImgRecord {
    uint32_t id = 0;
    uint32_t mem_id = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t pref[16]{};
    uint32_t gpu_maps = 0;
    bool mapped_here = false;
    bool primary_mapped = false;
    std::vector<uint64_t> alias_gpu_vas;
};

struct IpcDecoderImgRecord {
    uint32_t id = 0;
    uint32_t mem_id = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t pref[16]{};
    bool gpu_read = false;
    bool pitch_frame = false;
    bool is_chat_camera = false;
    uint32_t gpu_maps = 0;
    bool mapped_here = false;
    bool primary_mapped = false;
    std::vector<uint64_t> alias_gpu_vas;
};

struct IpcDecoderRecord {
    uint32_t handle = 0, syncpt = 0, event = 0;
    video::VdecCheckpoint decoder;
};

struct IpcNvAsMappingRecord {
    uint64_t gpu_va = 0;
    uint64_t size = 0;
    uint32_t handle = 0;
};

struct IpcZbcColorRecord {
    uint32_t color_ds[4]{};
    uint32_t color_l2[4]{};
    uint32_t format = 0;
    uint32_t ref_cnt = 0;
};

struct IpcZbcDepthRecord {
    uint32_t depth = 0;
    uint32_t format = 0;
    uint32_t ref_cnt = 0;
};

struct IpcAudOutEntry {
    uint64_t key = 0;
    AudOutSnapshot state{};
};

struct IpcHwacodInstanceRecord {
    bool live = false;
    uint32_t kind = 1;
    uint32_t rate = 48000;
    uint32_t channels = 2;
    uint32_t frame_samples = 960;
    uint64_t pool_key = 0;
};

struct IpcHwacodManagerRecord {
    uint64_t key = 0;
    uint16_t tag = 0;
    uint32_t event_handle = 0;
    uint64_t process_address = 0;
    uint64_t process_size = 0;
    uint64_t ring = 0;
    uint32_t io_offset = 0;
    uint32_t io_size = 0;
    uint32_t instance_count = 0;
    uint32_t input_stride = 0;
    uint32_t output_stride = 0;
    uint32_t io_count = 0;
    uint32_t write_index = 0;
    std::vector<IpcHwacodInstanceRecord> instances;
};

struct IpcAmStorageRecord {
    uint32_t dom_id = 0;
    std::vector<uint8_t> data;
    uint32_t owner = 0; // Earlier storage with the same backing bytes.
};

// Only idle applets without text, pending input, replies or output are eligible.
struct IpcKeyboardRecord {
    uint16_t minimum = 0, maximum = 500;
    uint8_t back = 0, select = 1;
    bool started = false, completed = false, hidden = false;
    bool utf8 = false, allow_delete = true, changed_v2 = false, moved_v2 = false;
};

struct IpcAmAppletRecord {
    uint32_t dom_id = 0;
    uint32_t applet_id = 0;
    uint32_t mode = 0;
    uint32_t mii_applet_mode = 0;
    uint32_t state_changed_ev = 0;
    uint32_t pop_out_ev = 0;
    uint32_t pop_interactive_ev = 0;
    uint32_t unknown170_ev = 0;
    bool completed = false;
    bool out_data_popped = false;
    int8_t ctrl_min_players = 1;
    int8_t ctrl_max_players = 8;
    bool ctrl_single_mode = false;
    bool ctrl_has_user_arg = false;
    uint32_t web_lib_version = 0;
    uint32_t web_shim_kind = 0;
    IpcKeyboardRecord keyboard{};
};

struct IpcNifmRequestRecord {
    uint32_t dom_id = 0;
    uint32_t ev0 = 0;
    uint32_t ev1 = 0;
    uint32_t state = 1u;
    bool failed_after_submit = false;
};

struct IpcMmSessionRecord {
    uint32_t module = 0;
    uint32_t request_id = 0;
    uint32_t min = 0;
    int32_t max = -1;
    bool auto_clear = false;
};

struct IpcSnapshot {
    std::vector<IpcHandleRecord> handles;
    std::vector<IpcDomainObjRecord> domain_objs;
    uint32_t next_domain_obj_id = 2u;
    uint32_t next_event_handle = 0x50001u;
    std::vector<uint32_t> free_event_handles;

    std::vector<IpcHidMappingRecord> hid_mappings;
    bool hid_aliased_initialized = false;
    uint32_t hid_npad_comm_mode = 3u;

    std::vector<IpcSaveRootRecord> domain_save_roots;
    std::vector<IpcSaveInfoReaderRecord> save_info_readers;

    std::vector<IpcNativeMemRecord> native_mems;
    std::vector<IpcNativeImgRecord> native_imgs;
    std::vector<IpcDecoderImgRecord> decoder_imgs;
    uint64_t next_decoder_alias_va = 0xB000000000ull;
    uint32_t active_decoder_aliases = 0u;
    uint32_t next_decoder_syncpt = 0u;
    std::vector<IpcDecoderRecord> decoders;

    std::vector<IpcNvAsMappingRecord> nv_as_mappings;
    std::vector<std::pair<uint32_t, uint64_t>> nv_ch_user_data;
    std::vector<std::pair<uint64_t, uint32_t>> nv_query_events;
    std::vector<IpcZbcColorRecord> nv_zbc_colors;
    std::vector<IpcZbcDepthRecord> nv_zbc_depths;
    std::vector<IpcZbcDepthRecord> nv_zbc_stencils;

    uint32_t subch_class[8]{};
    uint64_t dma_sem_addr = 0;
    uint32_t dma_sem_payload = 0;
    uint64_t dma_src_addr = 0;
    uint64_t dma_dst_addr = 0;
    uint32_t dma_pitch_in = 0;
    uint32_t dma_pitch_out = 0;
    uint32_t dma_line_len = 0;
    uint32_t dma_line_count = 0;
    uint32_t i2m_line_len = 0;
    uint32_t i2m_line_count = 0;
    uint64_t i2m_dst_addr = 0;
    uint32_t i2m_dst_pitch = 0;
    uint32_t i2m_offset = 0;
    bool i2m_linear = false;
    bool i2m_active = false;

    uint32_t nx2_vi2_vsync_mask = 0;
    uint32_t nx2_vi2_bound_mask = 0;
    uint64_t vi2_recorded_ticks[15]{};
    bool vi2_recorded_valid[15]{};
    uint32_t last_swap_word = 0xFFFFFFFFu;
    uint32_t last_swap_interval = 1u;
    uint32_t last_req_hz = 60u;

    std::vector<IpcAudOutEntry> audout_sessions;
    uint32_t audout_last_channels = 2u;
    std::vector<IpcHwacodManagerRecord> hwacod_managers;
    uint16_t hwacod_next_tag = 1u;

    int64_t steady_internal_offset = 0;
    int64_t steady_test_offset = 0;
    uint32_t apm_perf_cfg[2]{0x00020003u, 0x00030000u};
    uint32_t aoc_changed_ev = 0;
    uint32_t aoc_purchased_ev = 0;
    uint32_t friend_notify_ev = 0;
    uint32_t friend_completion_ev = 0;
    uint32_t bcat_progress_ev = 0;
    uint32_t am_hdcp_ev = 0;
    uint32_t am_launchable_ev = 0;
    uint32_t am_disp_res_change_ev = 0;
    uint32_t am_sleep_lock_ev = 0;
    uint32_t am_susp_tick_ev = 0;
    uint32_t am_gpu_err_ev = 0;
    uint32_t am_friend_invite_ev = 0;
    uint32_t am_notif_channel_ev = 0;
    uint32_t am_health_warning_ev = 0;
    uint32_t am_op_mode_refresh_ev = 0;
    uint32_t am_license_upgrade_ev = 0;
    bool am_focus_msg_sent = false;
    bool am_preselected_user_popped = false;
    uint32_t nx2_chat_events[8]{};
    uint32_t nx2_camera_event = 0;
    uint32_t chat_session_events[4]{};

    std::vector<IpcAmStorageRecord> am_storages;
    std::vector<IpcAmAppletRecord> am_applets;
    std::vector<IpcNifmRequestRecord> nifm_requests;
    std::vector<IpcMmSessionRecord> mm_sessions;
    uint32_t mm_next_request_id = 1u;

    // The offline socket model. No descriptor is backed by a host socket, so
    // the whole table survives a restore. Absent before section version 5.
    int32_t bsd_next_fd = 1;
    uint64_t bsd_loopback_mask = 0;
    uint32_t bsd_sock_type[kIpcSockets]{};
    uint32_t bsd_sock_proto[kIpcSockets]{};
    uint32_t bsd_fd_flags[kIpcSockets]{};
    uint8_t bsd_nonblock[kIpcSockets]{};
};

bool ValidateIpcSnapshot(const IpcSnapshot& snap, std::string* err = nullptr);

class IpcBackend {
public:
    virtual ~IpcBackend() = default;
    virtual bool Capture(IpcSnapshot& out, std::string* err = nullptr) = 0;
    virtual bool Restore(const IpcSnapshot& snap, std::string* err = nullptr) = 0;
};

class IpcState {
public:
    static bool Transfer(Archive& ar, IpcSnapshot& snap, std::string* err = nullptr);
};

} // namespace mariachii::state

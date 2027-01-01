// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "kernel/ipc_hid.h"
#include "kernel/software_keyboard.h"
#include "kernel/pad_features.h"
#include "platform/ps5/audio_out.h"
#include "platform/ps5/pad_state.h"
#include "ui/pad_map.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mariachii::audio {
class AudrenMixer;
class HwOpusPool;
}

namespace mariachii::gpu {
struct DebugControlState;
class ParallelRecorder;
class Stage1FrontEnd;
}

namespace mariachii::ui { class PerfOverlay; }

namespace mariachii::cpu {
class A64Jit;
struct CpuState;
}

namespace mariachii::loader {
class NupArchive;
class RomFsView;
class VirtualRomFs;
}

namespace mariachii::memory {
class GuestMemory;
}

namespace mariachii::platform {
class VideoOut;
}

namespace mariachii::video {
class Host1xEngine;
class VideoTimeline;
}

namespace mariachii::kernel {

class IpcHle;
class MbootRecorder;
class Microkernel;

enum class ServiceKind : uint32_t {
    None = 0,
    Sm = 1,
    Vi = 2,
    Hid = 3,
    NvDrv = 4,
    FspSrv = 5,
    Am = 6,
    Time = 7,
    Set = 8,
    AudOut = 9,
    Apm = 10,
    Account = 11,
    Pctl = 12,
    AudRen = 13,
    GenericStub = 14,
    Nx2Gsv = 15,
    Nx2Gpu = 16,
    Nx2Vi2 = 17,
    Nx2Syncpt = 18,
    Nx2Video = 19,
    LdrRo = 20,
    Pl = 21,
    Aoc = 22,
    Friend = 23,
    AudDmg = 24,
    AudSmx = 25,
    Mm = 26,
    AocPurchaseEvent = 27,
    Bcat = 28,
    Ns = 29,
    Mii = 30,
    Irs = 31,
};


struct IpcHleServiceState {
    IpcHleServiceState();
    ~IpcHleServiceState();
    IpcHleServiceState(const IpcHleServiceState&) = delete;
    IpcHleServiceState& operator=(const IpcHleServiceState&) = delete;

    // "HOMEBREW" is used only until a loader supplies an application ID.
    static constexpr uint64_t kHomebrewProgramId = 0x484F4D4542524557ull;
    static constexpr size_t kMaxHandles = 8192;

    char save_dir_[256]{};
    char sdmc_dir_[256] = "/data/mariachii/sdmc";
    bool headless_fast_present_ = false;
    bool uncapped_ = false;
    unsigned presenting_rate_ = 1;
    std::atomic<bool> display_requested_{false};
    std::atomic<unsigned> steps_left_{0};
    std::atomic<uint64_t> display_generation_{0};
    uint64_t display_grant_generation_ = 0; // gpu_mtx_
    bool display_released_ = false;
    bool presentation_vsync_ = true;
    std::atomic<uint32_t> scene_transitions_detected_{0};

    uint8_t* fastmem_base_ = nullptr;
    uint8_t* dirty_pages_ = nullptr;
    uint8_t* dirty_ring_[4]{};
    std::atomic<uint8_t*>* dirty_pages_ptr_ = nullptr;
    std::atomic<uint32_t>* dirty_idx_ptr_ = nullptr;
    platform::VideoOut* video_out_ = nullptr;
    gpu::Stage1FrontEnd* stage1_ = nullptr;
    gpu::ParallelRecorder* recorder_ = nullptr;
    memory::GuestMemory* guest_mem_ = nullptr;
    const loader::RomFsView* romfs_ = nullptr;
    const loader::VirtualRomFs* vromfs_ = nullptr;
    const loader::NupArchive* nup_ = nullptr;
    std::string display_version_ = "1.0.0";
    uint32_t supported_languages_ = 0u;
    unsigned system_language_ = 0;
    uint64_t program_id_ = kHomebrewProgramId;
    uint64_t vromfs_reads_ = 0;
    uint64_t overwritten_units_ = 0;
    std::atomic<uint64_t> storage_pace_until_ns_{0};


    // A reader borrows one scratch area when overwriting packed units or tagging clean RO pages.
    static constexpr size_t kReadStageBytes = 2u << 20;
    struct ReadStage {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        alignas(64) uint8_t bytes[kReadStageBytes];
    };
    std::unique_ptr<ReadStage[]> read_stages_;
    enum class DomainObjKind : uint32_t {
        Root = 0,
        AmProxy,
        AmCommonStateGetter,
        AmSelfController,
        AmWindowController,
        AmAudioController,
        AmDisplayController,
        AmAppFunctions,
        AmGraphicsScaleController,
        AmLibraryAppletCreator,
        AmLibraryAppletAccessor,
        AmStorage,
        AmStorageAccessor,
        AmGeneric,
        FspGeneric,
        FspRomFsStorage,
        FspSaveFs,
        FspSdmcFs,
        FspSaveFile,
        FspSaveDir,
        FspSaveDataInfoReader,
        TimeZone,
        TimeClock,
        TimeSteadyClock,
        HidAppletResource,
        AccProfile,
        AccManager,
        AccLicenseAsync,
        Generic,
        ChatSession, // chat:u 0/1 session
        HwOpusDecoder,
        NifmGeneral,
        NifmRequest,
        NtcTask,
        NfpUser,
        BtmUserCore,
        PlNx2Font,
        ViAppDisplay,
        ViSysDisplay,
        ViMgrDisplay,
        ViBinder,
        FriendService,
        FriendNotification,
        AudDmgMgr,
        AudSmxSession,
        AudSmxStream,
        AudOutSession,
        HwacodClient,
        HwacodManager,
        SslContext,
        SslConnection,
        AocPurchaseEvent,
        ApmSession,
        AmAppletCommonFunctions,
        BcatService,
        BcatProgress,
        BcatStorage,
        BcatDir,
        BcatFile,
        NsAppManager,
        NsReadOnlyAppControl,
        NsECommerce,
        NsDownloadTask,
        NsContentManagement,
        NsDocument,
        NsGeneric,
        MiiDatabase,
    };

    ServiceKind handles_[kMaxHandles]{};
    bool handle_is_domain_[kMaxHandles]{};
    char handle_name_[kMaxHandles][16]{};
    static constexpr size_t kMaxDomainObjs = 8192;
    DomainObjKind domain_objs_[kMaxDomainObjs]{};
    const loader::VirtualRomFs* domain_romfs_[kMaxDomainObjs]{};
    struct DomainRomFsMeta {
        uint8_t kind = 0; // 0=CurrentProcess, 1=DataId, 2=ProgramIndex
        uint8_t program_index = 0;
        uint64_t data_id = 0;
    };
    DomainRomFsMeta domain_romfs_meta_[kMaxDomainObjs]{};
    bool domain_obj_used_[kMaxDomainObjs]{};
    std::unordered_map<uint64_t, std::unique_ptr<loader::VirtualRomFs>> mounted_data_romfs_;
    std::vector<uint8_t> pl_font_bytes_;
    ui::PadMap pl_font_map_{};
    uint32_t pl_builtin_font_mem_size_ = 0;
    uint32_t aoc_changed_ev_ = 0;
    uint32_t aoc_purchased_ev_ = 0;
    uint32_t friend_notify_ev_ = 0;
    uint32_t friend_completion_ev_ = 0;
    std::atomic<uint32_t> vi_vsync_ev_{0};
    uint32_t vi_binder_ev_ = 0;
    struct BqSlot {
        bool prealloc = false;
        bool dequeued = false;
        uint32_t width = 1280;
        uint32_t height = 720;
        uint32_t nvmap_handle = 0;
        uint32_t offset = 0;
        uint8_t raw[0x16C]{};
    };
    BqSlot bq_slots_[64]{};
    uint32_t bq_w_ = 1280;
    uint32_t bq_h_ = 720;
    uint32_t bq_next_slot_ = 0;
    uint32_t bq_buffer_count_ = 0;
    enum class NvDevKind : uint8_t { Unknown = 0, NvMap, AsGpu, CtrlGpu, Ctrl, HostGpu, Tsg, NvDec, Vic };
    std::unordered_map<uint32_t, NvDevKind> nv_fd_kind_;
    std::unique_ptr<video::Host1xEngine> host1x_video_;
    std::unordered_map<uint32_t, uint32_t> nv_fd_host1x_ch_;
    std::unordered_map<uint32_t, uint32_t> nv_fd_host1x_sp_;
    uint32_t host1x_next_sp_ = 30u;
    pthread_mutex_t host1x_sp_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t host1x_sp_cv_ = PTHREAD_COND_INITIALIZER;
    struct MmSession {
        uint32_t module = 0;
        uint32_t request_id = 0;
        uint32_t min = 0;
        int32_t max = -1;
        bool auto_clear = false;
    };
    std::vector<MmSession> mm_sessions_;
    uint32_t mm_next_request_id_ = 1u;
    bool handle_high_water_warned_ = false;


    struct NvMapHandleObj {
        uint32_t orig_size = 0;
        uint32_t size = 0;
        uint32_t align = 0x1000u;
        uint32_t heap_mask = 0u;
        uint32_t alloc_flags = 0u;
        uint8_t kind = 0;
        bool allocated = false;
        uint64_t cpu_addr = 0;
    };
    std::unordered_map<uint32_t, NvMapHandleObj> nv_nvmap_handles_;
    struct NvAsMapping {
        uint64_t gpu_va = 0;
        uint64_t size = 0;
        uint32_t handle = 0;
    };
    std::unordered_map<uint64_t, NvAsMapping> nv_as_mappings_;
    uint32_t as_big_page_size_ = 0x20000u;


    int save_fds_[kMaxDomainObjs]{};
    std::string save_open_paths_[kMaxDomainObjs];
    bool save_open_write_[kMaxDomainObjs]{};
    uint32_t save_open_mode_[kMaxDomainObjs]{};
    uint64_t save_file_sizes_[kMaxDomainObjs]{};
    bool save_file_size_valid_[kMaxDomainObjs]{};
    std::vector<uint32_t> save_open_ids_;
    void TrackSaveOpenIdLocked(uint32_t dom_id) {
        for (uint32_t id : save_open_ids_) {
            if (id == dom_id) return;
        }
        save_open_ids_.push_back(dom_id);
    }
    void UntrackSaveOpenIdLocked(uint32_t dom_id) {
        for (size_t i = 0; i < save_open_ids_.size(); ++i) {
            if (save_open_ids_[i] == dom_id) {
                save_open_ids_[i] = save_open_ids_.back();
                save_open_ids_.pop_back();
                return;
            }
        }
    }
    struct SaveDirEntry {
        char name[256]{};
        uint8_t type = 0; // 0 = Dir, 1 = File
        int64_t size = 0;
    };
    struct SaveDirState {
        std::vector<SaveDirEntry> entries;
        size_t cursor = 0;
        std::string full_path;
        uint32_t open_mode = 3u;
    };
    struct SaveInfoReaderState {
        uint8_t space_id = 1;
        bool only_cache = false;
        bool unfiltered = true;
        bool done = false;
    };
    uint32_t hid_npad_comm_mode_ = 3u;
    std::unordered_map<uint32_t, SaveDirState> save_dirs_;
    std::unordered_map<uint32_t, std::string> domain_save_roots_;
    std::unordered_map<uint32_t, SaveInfoReaderState> save_info_readers_;
    int64_t steady_internal_offset_ = 0;
    int64_t steady_test_offset_ = 0;
    uint32_t apm_perf_cfg_[2]{0x00020003u, 0x00030000u};
    uint32_t bcat_progress_ev_ = 0;
    uint32_t am_hdcp_ev_ = 0;
    struct LibraryAppletState {
        SoftwareKeyboard::Channel keyboard;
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
    };
    std::unordered_map<uint32_t, LibraryAppletState> am_applets_;
    struct NifmRequestState {
        uint32_t ev0 = 0;
        uint32_t ev1 = 0;
        uint32_t state = 1u; // RequestState: 1=NotSubmitted/Invalid, 2=OnHold, 3=Accepted
        bool failed_after_submit = false;
    };
    std::unordered_map<uint32_t, NifmRequestState> nifm_requests_;
    std::unordered_map<uint32_t, std::shared_ptr<std::vector<uint8_t>>> am_storages_;
    uint32_t am_launchable_ev_ = 0;
    uint32_t am_disp_res_change_ev_ = 0;
    uint32_t am_sleep_lock_ev_ = 0;
    uint32_t am_susp_tick_ev_ = 0;
    uint32_t am_gpu_err_ev_ = 0;
    uint32_t am_friend_invite_ev_ = 0;
    uint32_t am_notif_channel_ev_ = 0;
    uint32_t am_health_warning_ev_ = 0;
    uint32_t am_op_mode_refresh_ev_ = 0;
    uint32_t am_license_upgrade_ev_ = 0;
    bool am_preselected_user_popped_ = false;
    uint32_t auddev_event_handle_ = 0;
    uint32_t auddev_notif_event_handle_ = 0;
    uint32_t auddmg_state_ev_ = 0;
    struct AudSmxStream {
        uint32_t id = 0;
        uint64_t buffer = 0;
        uint64_t size = 0;
        uint32_t creation_flags = 0;
        bool input_stream = false;
        uint32_t sample_type = 2; // 2=PcmInt16, 5=PcmFloat
        uint32_t channels = 2;
        uint32_t sample_rate = 48000;
        uint32_t frame_bytes = 4;
        uint32_t slots = 0;
        uint32_t consumer = 0;
        uint32_t data_mode = 0;
        int32_t threshold = 0;
        float gain = 1.0f;
        bool open = false;
        bool engaged = false;
        bool faulted = false;
        uint32_t state_event = 0;
        uint32_t data_event = 0;
        uint64_t copied_frames = 0;
        uint64_t ticks = 0;
    };
    pthread_mutex_t audsmx_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint32_t, std::shared_ptr<AudSmxStream>> audsmx_streams_;
    std::unordered_map<uint32_t, uint32_t> audsmx_dom_to_id_;
    std::unordered_map<uint32_t, uint32_t> audsmx_handle_to_id_;
    uint32_t audsmx_next_id_ = 1;
    static constexpr size_t kAudSmxMixFrames = 4096u;
    int16_t audsmx_mix_ring_[kAudSmxMixFrames * 2u]{};
    size_t audsmx_mix_r_ = 0;
    size_t audsmx_mix_w_ = 0;
    size_t audsmx_mix_cnt_ = 0;
    uint32_t nfp_activate_ev_ = 0;
    uint32_t nfp_deactivate_ev_ = 0;
    uint32_t nfp_avail_ev_ = 0;
    uint32_t bt_ble_event_ = 0;
    uint32_t btm_ble_event_ = 0;
    uint32_t hid_supported_styles_ = 0x1Fu;
    uint32_t hid_supported_npad_ids_ = 0x3FFu;
    uint64_t hid_joy_hold_type_ = 1; // Horizontal default (matches Horizon OS)
    uint64_t hid_handheld_mode_ = 0;
    bool hid_mouse_active_ = false;
    bool hid_keyboard_active_ = false;
    int64_t hid_slot_sample_num_[10]{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint32_t hid_slot_active_style_[10]{};
    uint8_t hid_sixaxis_newly_assigned_[10][6]{};
    uint32_t hid_connected_player_mask_ = 0x1u;
    uint32_t hid_style_update_ev_[10]{};
    struct HidShmemMapping {
        uint64_t va = 0;
        size_t size = 0;
        bool aliased = false;
    };
    static constexpr size_t kMaxHidMappings = 16u;
    HidShmemMapping hid_mappings_[kMaxHidMappings]{};
    uint32_t hid_mapping_count_ = 0;
    bool hid_aliased_initialized_ = false;
    uint32_t next_domain_obj_id_ = 2;
    uint32_t next_event_handle_ = 0x50001u;


    std::atomic<uint32_t> nx2_vi2_events_[16]{};
    std::atomic<uint32_t> nx2_vi2_notif_ev_{0};
    uint32_t vi2_notif_bits_[32]{};
    struct Vi2DisplayNotif {
        uint64_t name = 0;
        uint32_t notif_idx = 0;
    };
    struct Vi2LayerNotif {
        uint64_t token = 0;
        uint32_t destroy_notif = 0;
        uint32_t avail_notif = 0;
        uint64_t held_slots = 0;
    };
    std::vector<Vi2DisplayNotif> vi2_displays_;
    std::vector<Vi2LayerNotif> vi2_layers_;
    uint64_t vi2_recorded_ticks_[15]{};
    bool vi2_recorded_valid_[15]{};
    std::unordered_map<uint32_t, uint64_t> nv_ch_user_data_;
    struct NvZbcColorEntry {
        uint32_t color_ds[4]{};
        uint32_t color_l2[4]{};
        uint32_t format = 0;
        uint32_t ref_cnt = 0;
    };
    struct NvZbcDepthEntry {
        uint32_t depth = 0;
        uint32_t format = 0;
        uint32_t ref_cnt = 0;
    };
    std::vector<NvZbcColorEntry> nv_zbc_colors_;
    std::vector<NvZbcDepthEntry> nv_zbc_depths_;
    std::vector<NvZbcDepthEntry> nv_zbc_stencils_;
    uint32_t nx2_chat_events_[8]{}; // nx2:chat (nn::chat::gsv) TIPC 11 events, by id
    uint32_t nx2_camera_event_ = 0; // nx2:camera (gsv 602) CMIF 21 camera system event
    uint32_t chat_session_events_[4]{}; // chat:u session commands 1-4 (never signalled outside a chat room)
    std::atomic<uint32_t> nx2_vi2_vsync_mask_{0};
    std::atomic<uint32_t> nx2_vi2_bound_mask_{0};
    std::atomic<uint32_t> audren_event_handle_{0};
    std::atomic<uint32_t> audren_tick_acc_{0};
    std::atomic<uint32_t> audren_tick_credits_{0};
    std::atomic<bool> audren_started_{false};
    std::atomic<bool> audren_has_updated_{false};
    std::atomic<uint32_t> audren_grains_since_update_{0};
    uint32_t audren_sample_rate_ = 48000u;
    uint32_t audren_sample_count_ = 240u;
    uint32_t audren_mix_buffer_count_ = 24u;
    uint32_t audren_time_limit_ = 100u;
    uint32_t audren_voice_drop_param_ = 0x3f800000u;
    platform::Ps5AudioOut audio_out_{};
    std::unique_ptr<audio::AudrenMixer> audren_mixer_;
    std::unique_ptr<audio::HwOpusPool> hwopus_pool_;
    struct AudOutBuf {
        uint64_t client_ptr = 0;
        uint64_t samples_va = 0;
        uint64_t data_sz = 0;
        size_t frames_total = 0;
        size_t frames_consumed = 0;
        uint32_t channels = 2;
    };
    struct AudOutSessionState {
        std::deque<AudOutBuf> appended;
        std::deque<AudOutBuf> registered;
        std::deque<uint64_t> released;
        uint64_t played_samples = 0;
        uint32_t state = 1; // 0=Started, 1=Stopped
        uint32_t channels = 2; // 2 (stereo) or 6 (5.1 surround)
        uint32_t event_handle = 0;
    };
    mutable pthread_mutex_t audout_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint64_t, std::shared_ptr<AudOutSessionState>> audout_sessions_;
    uint32_t audout_last_channels_ = 2;
    struct HwacodInstance {
        bool live = false;
        uint32_t kind = 1;
        uint32_t rate = 48000;
        uint32_t channels = 2;
        uint32_t frame_samples = 960;
        uint64_t pool_key = 0;
    };
    struct HwacodManagerState {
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
        std::vector<HwacodInstance> instances;
    };
    std::unordered_map<uint64_t, HwacodManagerState> hwacod_managers_;
    uint16_t hwacod_next_tag_ = 1u;
    static constexpr uint32_t kVdecSyncptBase = 172u;
    static constexpr uint32_t kVdecSyncptCount = 16u;


    struct VdecSession;
    std::unique_ptr<video::VideoTimeline> video_time_;
    mutable pthread_mutex_t vdec_sessions_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint32_t, std::shared_ptr<VdecSession>> vdec_sessions_;
    uint32_t vdec_next_syncpt_rr_ = 0;
    std::atomic<uint32_t> vdec_total_completed_{0};
    pthread_mutex_t vdec_wait_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable pthread_mutex_t vdec_img_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable pthread_mutex_t vdec_write_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    struct NativeMemEntry {
        uint32_t id = 0;
        uint64_t addr = 0;
        uint64_t size = 0;
        uint32_t parent = 0;
        uint64_t parent_offset = 0;
        bool is_gpu_va = false;
    };
    struct NativeImgEntry {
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
    struct DecoderImgEntry {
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
    std::vector<NativeMemEntry> native_mems_;
    std::vector<NativeImgEntry> native_imgs_;
    std::vector<DecoderImgEntry> decoder_imgs_;
    uint64_t next_decoder_alias_va_ = 0xB000000000ull;
    uint32_t active_decoder_aliases_ = 0;


    std::atomic<uint64_t> present_count_{0};
#ifndef MARIACHII_PUBLIC_BUILD
    bool ipc_call_was_stub_ = false;
    std::unique_ptr<MbootRecorder> mboot_recorder_;
    uint32_t mboot_am_poll_count_ = 0u;
#endif

    std::atomic<bool> am_focus_msg_sent_{false};
    SoftwareKeyboard keyboard_;
#ifndef MARIACHII_HOST_BUILD
    bool keyboard_tick_active_ = false;
    bool keyboard_redraw_ = false, keyboard_standalone_ = false; // gpu_mtx_
    uint64_t keyboard_idle_after_ = 0;
#endif
    pthread_mutex_t ipc_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t gpfifo_submit_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t save_fs_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_set<std::string> save_dirs_initialized_;
    pthread_mutex_t audren_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t audren_pace_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t hwopus_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t hid_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t bsd_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t bsd_cv_ = PTHREAD_COND_INITIALIZER;
    uint64_t bsd_write_epoch_ = 0;
    uint64_t bsd_close_epoch_ = 0;
    int32_t bsd_next_fd_ = 1;
    uint64_t bsd_loopback_mask_ = 0;
    uint32_t bsd_sock_type_[128]{};
    uint32_t bsd_sock_proto_[128]{};
    uint32_t bsd_fd_flags_[128]{};
    bool bsd_nonblock_[128]{};
    bool bsd_shutdown_ = false;
    std::atomic<uint64_t> vsync_ticks_{0};
    std::atomic<bool> vsync_stop_{false};
    pthread_mutex_t vsync_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t vsync_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t vi2_pace_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    struct Vi2PendingFlip {
        uint64_t target_vt = 0;
        uint64_t layer_token = 0;
        uint32_t slot = 0;
        uint32_t avail_notif = 0xFFFFFFFFu;
        uint32_t rel_val = 0;
    };
    std::deque<Vi2PendingFlip> vi2_pending_flips_;
    uint32_t vi2_rel_seq_ = 0;
    uint32_t vi2_rel_overflow_count_ = 0;
    std::atomic<uint32_t> vi2_rel_issued_{0};
    std::atomic<bool> vi2_rel_wait_seen_{false};
    struct Vi2RelWaiter {
        bool active = false;
        uint32_t target = 0;
        uint32_t event_handle = 0;
    };
    Vi2RelWaiter vi2_rel_waiters_[32]{};
    uint32_t active_vi2_rel_waiters_ = 0;
    uint64_t pace_last_vsync_tick_ = 0;
    uint64_t last_present_pace_vt_ = 0;
    pthread_mutex_t pres_stat_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint64_t pres_prev_done_ns_ = 0;
    uint64_t pres_win_start_ns_ = 0;
    double pres_last_dt_ms_ = 16.67;
    double pres_last_qp_ms_ = 0.0;
    double pres_cur_p99_ms_ = 16.67;
    double pres_win_max_dt_ = 0.0;
    uint32_t pres_win_drops_ = 0;
    uint32_t pres_win_cnt_ = 0;
    float pres_fdt_ring_[300]{};
    uint32_t pres_fdt_pos_ = 0;
    uint32_t pres_fdt_filled_ = 0;
    float pres_done_dt_ring_[16]{};
    uint32_t pres_done_dt_head_ = 0;
    uint32_t pres_done_dt_tail_ = 0;
    std::atomic<uint64_t> last_pres_enter_ns_{0};
    std::atomic<uint64_t> last_pres_queued_ns_{0};
    std::atomic<uint64_t> last_pres_tail_ns_{0}; // Present queued -> seal start (parsing still ahead of it)
    std::atomic<uint64_t> last_pres_exit_ns_{0};
    std::atomic<uint64_t> last_guest_cpu_ns_{0};
    std::atomic<uint64_t> last_pres_wait_ns_{0};
    std::atomic<uint64_t> last_pres_snap_ns_{0};
    std::atomic<uint64_t> last_pres_pace_ns_{0};
    std::atomic<uint64_t> acc_guest_sp_wait_ns_{0};
    uint64_t host_vblank_ns_ = 16'683'350ull;
    uint64_t pace_last_deadline_ns_ = 0;
    uint32_t last_swap_word_ = 0xFFFFFFFFu;
    std::atomic<uint32_t> last_swap_interval_{1};
    std::atomic<uint32_t> last_req_hz_{60};
    // Target frame rate (kernel/frame_pace.h). The request waits for the
    // display handoff. The active rate and its tick multiplier change together.
    std::atomic<uint32_t> pace_request_fps_{0};
    std::atomic<uint32_t> pace_target_fps_{0};
    std::atomic<uint32_t> pace_tick_mult_{1};


    platform::MultiPadSet pads_{};
    pad::Pads pad_features_{};
    uint32_t jcms_tmem_handle_ = 0;
    ui::sol::Shortcuts shortcuts_{};
    std::atomic<bool> quick_request_{false}, hold_speed_{false};
    std::atomic<uint64_t> last_input_ns_{0};
    bool quick_enabled_ = false, quick_capture_ = false;
#if defined(MARIACHII_HOST_BUILD) || (defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD))
    ui::sol::StepInput step_input_{}; // hid_mtx_
#endif
    unsigned menu_controller_ = 0;
    platform::PadSample menu_sample_{};
    struct RemotePadLatch {
        uint64_t last_until_ns = 0;
        uint64_t until_ns = 0;
        uint64_t start_present = 0;
        uint64_t max_until_ns = 0;
        uint64_t btns = 0;
        int32_t lx = 0;
        int32_t ly = 0;
        int32_t rx = 0;
        int32_t ry = 0;
        bool active = false;
    };
    RemotePadLatch remote_pad_latches_[platform::kMaxControllers]{};
    ui::PadMap button_map_{};
    uint32_t stick_deadzone_pct_ = 10u;
    uint32_t overlay_hotkey_ = 0u;
    uint32_t quit_hotkey_ = 0u;
    std::atomic<bool> exit_to_menu_requested_{false};
    std::atomic<bool> soft_restart_requested_{false};
    ui::PerfOverlay* perf_overlay_ = nullptr;
    gpu::DebugControlState* dbg_state_ = nullptr;
    cpu::A64Jit* jit_ = nullptr;
    Microkernel* kern_ = nullptr;
    uint32_t cached_dm_free_mib_ = 0;
    std::atomic<uint64_t> hid_shmem_va_{0};
    uint64_t ipc_calls_ = 0;
    uint64_t svc_counts_[32]{};
    struct GenericStubStat {
        char name[16]{};
        uint32_t cmd_id = 0;
        uint32_t count = 0;
    };
    static constexpr size_t kGenericStubStatsCap = 64u;
    GenericStubStat generic_stub_stats_[kGenericStubStatsCap]{};
#ifndef MARIACHII_PUBLIC_BUILD
    static constexpr size_t kPrepoLogCap = 4u;
    char prepo_logs_[kPrepoLogCap][256]{};
    uint32_t prepo_log_count_ = 0u;
#endif
    uint32_t vi2_log_107_ = 0;
    uint32_t vi2_log_301_ = 0;
    uint32_t vi2_log_354_ = 0;
    static constexpr size_t kVi2CmdStatsCap = 512u;
    std::atomic<uint64_t> vi2_cmd_counts_[kVi2CmdStatsCap]{};
    std::atomic<uint64_t> vi2_cmd_other_count_{0};
    uint64_t gpfifo_submits_ = 0;
    double last_vb_ms_ = 0.0;
    double last_tex_ms_ = 0.0;
    double last_gpu_rec_ms_ = 0.0;
    double last_gpu_wait_ms_ = 0.0;
    double last_gpu_busy_ms_ = 0.0;
    double last_acq_ms_ = 0.0;
    double last_pres_ms_ = 0.0;
    double last_slot_ms_ = 0.0;
    std::atomic<uint64_t> async_drain_ns_{0ull};
    double acc_guest_wait_ms_ = 0.0;
    double acc_sp_wait_ms_ = 0.0;
    struct MseqCaptureState {
        uint32_t request = 0u;
        uint32_t total_frames = 0u;
        uint32_t captured_frames = 0u;
        uint64_t frames_hash = 0xcbf29ce484222325ull;
        bool ok = true;
        std::unordered_map<uint64_t, uint64_t> sent_page_hashes;
        std::unordered_set<uint64_t> captured_tex_keys;
        std::vector<std::vector<uint8_t>> host_chunks;
        void Clear() {
            request = 0u;
            total_frames = 0u;
            captured_frames = 0u;
            frames_hash = 0xcbf29ce484222325ull;
            ok = true;
            sent_page_hashes.clear();
            captured_tex_keys.clear();
            host_chunks.clear();
        }
    };
    MseqCaptureState mseq_capture_{};
    bool frame_open_ = false;

};

} // namespace mariachii::kernel

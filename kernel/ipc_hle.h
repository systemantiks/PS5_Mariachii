// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "kernel/ipc_audio.h"
#include "kernel/ipc_hle_service_state.h"
#include "kernel/ipc_hle_gpu_state.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mariachii::gpu {
struct GpuMapMeta;
class ParallelRecorder;
}

namespace mariachii::state {
class Archive;
struct AudioHidSnapshot;
struct FsSnapshot;
struct GpuCheckpointSnapshot;
struct GpuResyncTriggers;
struct IpcSnapshot;
} // namespace mariachii::state

namespace mariachii::kernel {

// Horizon OS CMIF IPC dispatcher & HLE services:
// - sm: (Service Manager)
// - vi:u / vi:m (Display presenter)
// - hid (Live DualSense controller + 256 KiB Horizon Npad shared-memory ring)
// - nvdrv (Maxwell3D GPFIFO Submit -> Stage1FrontEnd -> 4-Worker CCX-1 RADV GPU -> VideoOut)
// - fsp-srv, appletOE/AE (am), time:u, set, audout:u
class IpcHle : private IpcHleServiceState, private IpcHleGpuState {
public:
    IpcHle();
    ~IpcHle();
    IpcHle(const IpcHle&) = delete;
    IpcHle& operator=(const IpcHle&) = delete;
    using IpcHleServiceState::kHomebrewProgramId;
    using IpcHleServiceState::kMaxHandles;
    static constexpr uint32_t kHidShmemHandle = 0x20001u;
    static constexpr uint32_t kTimeShmemHandle = 0x20002u;
    static constexpr uint32_t kPlBuiltInFontShmemHandle = 0x20004u;
    static constexpr uint32_t kPlSharedFontShmemHandle = 0x20005u;
    static constexpr uint32_t kIrsShmemHandle = 0x20006u;
    static constexpr size_t kIrsShmemSize = 0x8000u;
    static constexpr size_t kHidShmemSize = 0x40000; // 256 KiB (4 x 64 KiB units)
    static constexpr size_t kHidShmemFirstUnit = 28672;


    using AudioRendererParameterInternal = mariachii::kernel::AudioRendererParameterInternal;
    static inline uint64_t ComputeAudioRendererWorkBufferSize(
        const AudioRendererParameterInternal& params) {
        return mariachii::kernel::ComputeAudioRendererWorkBufferSize(params);
    }

    void Init(uint8_t* fastmem_base, platform::VideoOut* video_out,
              gpu::Stage1FrontEnd* stage1 = nullptr, gpu::ParallelRecorder* recorder = nullptr,
              memory::GuestMemory* guest_mem = nullptr);
    void MountRomFs(const loader::RomFsView* romfs) { romfs_ = romfs; }
    void MountVirtualRomFs(const loader::VirtualRomFs* vromfs) { vromfs_ = vromfs; }
    void MountNupArchive(const loader::NupArchive* nup);
    void SetDisplayVersion(const std::string& ver) {
        if (!ver.empty()) display_version_ = ver;
    }
    void SetSupportedLanguages(uint32_t mask) { supported_languages_ = mask; }
    void SetSystemLanguage(unsigned slot);
    static uint64_t ResolveDesiredLanguageCode(uint32_t supported_languages, unsigned preferred = 0);
    void SetProgramId(uint64_t program_id);
    void SetSdmcDir(const char* path);
    const char* SdmcDir() const { return sdmc_dir_; }
    bool SetSaveDirectory(const char* directory);
    void SetHeadlessFastPresent(bool fast) { headless_fast_present_ = fast; }
    void SetOunceHomebrewMode(bool enabled);
    uint32_t SceneTransitionsDetected() const { return scene_transitions_detected_.load(std::memory_order_acquire); }
    using EventSignalFn = void (*)(void* ctx, uint32_t event_handle);
    using TmemLookupFn = bool (*)(void* ctx, uint32_t handle, uint64_t* out_va, uint64_t* out_size);
    using RoMapFn = uint64_t (*)(void* ctx, uint64_t nro_addr, uint64_t nro_size,
                                 uint64_t bss_addr, uint64_t bss_size, uint64_t* out_load_addr);
    using RoUnmapFn = uint64_t (*)(void* ctx, uint64_t load_addr);
    using CpuMemMetaLookupFn = void (*)(void* ctx, uint64_t cpu_va, uint8_t* out_perm,
                                        uint32_t* out_attr, uint32_t* out_svc80);
    void SetEventSignaler(EventSignalFn fn, void* ctx) { signal_event_fn_ = fn; signal_event_ctx_ = ctx; }
    // Guest time in nanoseconds (the clock CNTVCT_EL0 counts). GPU timestamps must be in it: titles compare
    // them with their own clock to pace frames.
    using GuestClockFn = uint64_t (*)(void* ctx);
    void SetGuestClock(GuestClockFn fn, void* ctx) { guest_clock_fn_ = fn; guest_clock_ctx_ = ctx; }
    void SetGuestTickClock(GuestClockFn fn, void* ctx) { guest_tick_fn_ = fn; guest_tick_ctx_ = ctx; }
    uint64_t GuestNowNs() const;
    uint64_t GuestNowTicks() const;
    void RegisterGpuSyncptEvent(uint32_t handle) {
        if (handle >= 0x50000u && handle < 0x50400u) {
            const uint32_t bit = handle - 0x50000u;
            gpu_syncpt_ev_bits_[bit >> 6].fetch_or(1ull << (bit & 63u), std::memory_order_release);
        }
    }
    bool IsGpuSyncptEventHandle(uint32_t handle) const {
        if (handle < 0x50000u) return false;
        if (handle < 0x50400u) {
            const uint32_t bit = handle - 0x50000u;
            if ((gpu_syncpt_ev_bits_[bit >> 6].load(std::memory_order_acquire) & (1ull << (bit & 63u))) != 0ull) {
                return true;
            }
        }
        for (uint32_t i = 0u; i < 32u; ++i) {
            if (__atomic_load_n(&nx2_syncpt_events_[i], __ATOMIC_ACQUIRE) == handle ||
                __atomic_load_n(&nx2_gpu_events_[i], __ATOMIC_ACQUIRE) == handle) {
                return true;
            }
        }
        return false;
    }
    // CoreSched serializes JIT ownership and protects its own waiter updates.
    // The GPU thread only samples these monotonically increasing counters.
    void RecordGuestJit(uint32_t core, uint64_t ns, [[maybe_unused]] uint64_t tls) {
        auto& value = guest_timing_[core & 7u].jit_ns;
        value.store(value.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        auto& peak = guest_timing_[core & 7u].peak_run;
        // Atomically sample the duration, guest core and a TLS-page tag together.
        if (ns > (peak.load(std::memory_order_relaxed) >> 16)) {
            const uint64_t tag = ((core & 7u) << 12) | ((tls >> 12) & 0xfffu);
            peak.store((ns << 16) | tag, std::memory_order_relaxed);
        }
#endif
    }
    void RecordSchedulerWait(uint32_t core, uint64_t ns) {
        auto& value = guest_timing_[core & 7u].wait_ns;
        value.store(value.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        auto& peak = guest_timing_[core & 7u].peak_wait_ns;
        if (ns > peak.load(std::memory_order_relaxed)) peak.store(ns, std::memory_order_relaxed);
#endif
    }
    void SetEventClearer(EventSignalFn fn) { clear_event_fn_ = fn; }
    void SetTmemLookup(TmemLookupFn fn, void* ctx) { tmem_lookup_fn_ = fn; tmem_lookup_ctx_ = ctx; }
    void SetRoMapper(RoMapFn map_fn, RoUnmapFn unmap_fn, void* ctx) {
        ro_map_fn_ = map_fn;
        ro_unmap_fn_ = unmap_fn;
        ro_ctx_ = ctx;
    }
    void SetCpuMemMetaLookup(CpuMemMetaLookupFn fn, void* ctx) {
        cpu_mem_meta_fn_ = fn;
        cpu_mem_meta_ctx_ = ctx;
    }
    void NotifyCpuMemMetaChanged() {
        gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);
    }
    void OnSyncptRequestEvent(uint32_t event_handle);
    bool TryNotifyBsdPause();
    // A blocked poll or select returns once either counter leaves the value it
    // started from. A checkpoint stores which ones already had, and the
    // restored request starts from counters rebased to the new session.
    struct BsdWaitStart {
        uint64_t write = 0;
        uint64_t close = 0;
    };
    static constexpr uint32_t kBsdWakeWrite = 1u << 0;
    static constexpr uint32_t kBsdWakeClose = 1u << 1;
    uint32_t BsdWakeSince(const BsdWaitStart& start);
    BsdWaitStart RebaseBsdWait(uint32_t wake);
    void SignalStop();
    void Shutdown();

    uint64_t ConnectToNamedPort(uint32_t* out_handle, uint64_t name_guest_va);
    uint64_t SendSyncRequest(uint32_t session_handle, uint64_t tls_guest_va,
                             uint32_t caller_core_id = 0u, uint32_t caller_thread_handle = 0u,
                             cpu::CpuState* caller_state = nullptr);
    uint64_t CloseHandle(uint32_t handle);
    uint64_t MapSharedMemory(uint32_t handle, uint64_t guest_va, size_t size);
    void UnmapSharedMemory(uint32_t handle, uint64_t guest_va);
    void PopulateSharedMemory(uint32_t handle, uint64_t guest_va, size_t size);

    uint64_t IpcCallCount() const { return ipc_calls_; }
    uint32_t VsyncEventHandle() const { return nx2_vi2_events_[0].load(std::memory_order_acquire); }
#ifndef MARIACHII_PUBLIC_BUILD
    const char* DebugEventName(uint32_t h) const {
        if (h < 0x50000u || h >= 0x50400u) return "?";
        const char* s = __atomic_load_n(&dev_event_names_[h - 0x50000u], __ATOMIC_ACQUIRE);
        return s ? s : "?";
    }
#endif
    uint64_t GpfifoSubmits() const { return gpfifo_submits_; }
    uint64_t PresentCount() const { return present_count_.load(std::memory_order_acquire); }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    uint64_t LastPresentEntryNs() const { return last_pres_enter_ns_.load(std::memory_order_relaxed); }
#endif
    using ExitRequestFn = void (*)(void* ctx);
    void SetQuickPreferences(const ui::sol::Preferences& preferences, bool enabled);
    bool QuickRequested() const { return quick_request_.load(std::memory_order_acquire); }
    bool HoldSpeed() const { return hold_speed_.load(std::memory_order_relaxed); }
    uint64_t LastInputNs() const { return last_input_ns_.load(std::memory_order_relaxed); }
    void QuickCapture(bool pause);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    void ApplyStepInput(const ui::sol::StepInput& input);
#endif
    bool TryReleaseQuickCapture();
    void PlayCue(const int16_t* samples, size_t frames) { audio_out_.MenuSound(samples, frames); }
    void SetPlayback(unsigned speed);
    bool TrySetPlayback(unsigned speed);
    void SilenceStep(bool active) { audio_out_.SilenceStep(active); }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    bool BeginGameAudioCapture() { return audio_out_.BeginGameAudioCapture(); }
    void DiscardGameAudio() { audio_out_.DiscardGameAudio(); }
    const platform::Ps5AudioOut& OutputCounters() const { return audio_out_; }
    bool PreviewRecentGameAudio() { return audio_out_.PreviewRecentGameAudio(); }
    void StopGameAudioPreview() { audio_out_.StopGameAudioPreview(); }
#endif
    bool TakeDisplay();
    void CancelDisplayRequest();
    void ReleaseDisplay(unsigned speed, bool uncapped, unsigned steps = 0);
    // Benchmark pacing: 0 keeps the game's own cadence, otherwise 30, 60 or 120
    // frames per second. A request takes effect with the next ReleaseDisplay.
    void SetTargetFrameRate(unsigned fps);
    unsigned TargetFrameRate() const { return pace_target_fps_.load(std::memory_order_acquire); }
    unsigned VsyncTickMultiplier() const { return pace_tick_mult_.load(std::memory_order_acquire); }
    bool StepPending() const { return steps_left_.load(std::memory_order_acquire) != 0; }
    void PollPausedExit();
    ui::sol::Input ReadMenuController(ui::sol::Menu& menu, uint64_t now);
#ifndef MARIACHII_PUBLIC_BUILD
    bool PollLaunchButton(bool& armed, uint32_t mask);
#endif
    bool MenuMotion(ui::sol::Menu& menu, bool test);
    void RequestLauncher();
    void SetUiRuntimeConfig(const ui::PadMap& buttons, uint32_t deadzone_pct, uint32_t overlay_hotkey,
                            ui::PerfOverlay* perf_overlay, uint32_t quit_hotkey = 0u,
                            ExitRequestFn on_exit_requested = nullptr, void* on_exit_ctx = nullptr) {
        pl_font_bytes_.clear();
        pl_builtin_font_mem_size_ = 0;
        button_map_ = buttons;
        stick_deadzone_pct_ = deadzone_pct;
        overlay_hotkey_ = overlay_hotkey;
        perf_overlay_ = perf_overlay;
        quit_hotkey_ = quit_hotkey;
        on_exit_requested_ = on_exit_requested;
        on_exit_ctx_ = on_exit_ctx;
    }
    bool ExitToMenuRequested() const { return exit_to_menu_requested_.load(std::memory_order_acquire); }
    const ui::KeyboardSource& Keyboard() const { return keyboard_; }
    bool SoftRestartRequested() const { return soft_restart_requested_.load(std::memory_order_acquire); }
    using JitStatsFn = void (*)(void* ctx, uint64_t* out_compiles, uint32_t* out_reclaims);
    void SetJitStatsCallback(JitStatsFn fn, void* ctx) {
        jit_stats_fn_ = fn;
        jit_stats_ctx_ = ctx;
    }

    void SetDebugState(gpu::DebugControlState* dbg);
#ifndef MARIACHII_PUBLIC_BUILD
    struct HidDefaultStats {
        struct Entry {
            uint64_t calls = 0;
            uint64_t first_call = 0;
            uint32_t command = 0;
            uint32_t object_kind = 0;
            uint16_t message_type = 0;
            uint8_t inputs = 0;
            uint8_t outputs = 0;
            bool domain = false;
        };
        static constexpr uint32_t kCapacity = 32;
        Entry entries[kCapacity]{};
        uint32_t used = 0;
        uint64_t calls = 0;
        uint64_t overflow_calls = 0;
    };
    HidDefaultStats SnapshotHidDefaults();

    void StartMbootRecording(uint32_t max_presents, const char* build_rev);
    void StopMbootRecording();
    bool IsMbootRecording() const;
    bool ExportMbootCompressed(std::vector<uint8_t>& out, std::string* err = nullptr);
    std::string MbootStatusJson(uint32_t armed_presents) const;
#endif
    void SetJit(cpu::A64Jit* jit) { jit_ = jit; }
    void SetMicrokernel(Microkernel* kern) { kern_ = kern; }
    void SetDirtyPageTable(uint8_t* dirty_pages) { dirty_pages_ = dirty_pages; }
    void SetDirtyPageRing(uint8_t* const tables[4], std::atomic<uint8_t*>* active_ptr,
                          std::atomic<uint32_t>* active_idx) {
        for (int i = 0; i < 4; ++i) dirty_ring_[i] = tables[i];
        dirty_pages_ptr_ = active_ptr;
        dirty_idx_ptr_ = active_idx;
        dirty_pages_ = tables[0];
    }
    void SetHostVblankNs(uint64_t ns) { if (ns > 0) host_vblank_ns_ = ns; }
    void SetPresentationVsync(bool enabled) { presentation_vsync_ = enabled; }
    uint64_t RomFsReads() const { return vromfs_reads_; }
    void TickVsync();
    void LogServiceCounts() const;
    double LastGpuRecordMs() const { return last_gpu_rec_ms_; }
    double LastGpuBusyMs() const { return last_gpu_busy_ms_; }
    // Forgets every GPU mapping of the byte range before the caller releases it. No frame that could
    // still read the range is running when this returns.
    void OnCpuMemoryUnmap(uint64_t cpu_va, uint64_t size);
    bool QuiesceGpuForStateSave(std::string* err = nullptr);
    bool CaptureIpcSnapshot(state::IpcSnapshot& out, std::string* err = nullptr);
    bool RestoreIpcSnapshot(const state::IpcSnapshot& snap, std::string* err = nullptr);
    bool CaptureFsSnapshot(state::FsSnapshot& out, std::string* err = nullptr);
    bool RestoreFsSnapshot(const state::FsSnapshot& snap, std::string* err = nullptr);
    bool CaptureAudioHidSnapshot(state::AudioHidSnapshot& out, std::string* err = nullptr);
    bool RestoreAudioHidSnapshot(const state::AudioHidSnapshot& snap, std::string* err = nullptr);
    bool CaptureGpuMetadata(state::GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                            gpu::Stage1FrontEnd* stage1, std::string* err = nullptr);
    bool RestoreGpuMetadata(const state::GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                            gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                            std::string* err = nullptr);
    bool TransferGpuStream(state::Archive& ar, gpu::ParallelRecorder* recorder,
                           gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                           std::string* err = nullptr);
    bool CaptureGpuSnapshot(state::GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                            gpu::Stage1FrontEnd* stage1, std::string* err = nullptr);
    bool RestoreGpuSnapshot(const state::GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                            gpu::Stage1FrontEnd* stage1, state::GpuResyncTriggers* out_triggers,
                            std::string* err = nullptr);
#ifdef MARIACHII_HOST_BUILD
    friend class DisplayHandoffTest;
    uint64_t TestTranslateGpuVa(uint64_t gpu_va) const { return TranslateGpuVaMapped(gpu_va); }
    uint64_t TestTranslateGpuVaSpanIpc(uint64_t gpu_va, uint64_t* out_contig) const {
        return TranslateGpuVaSpanIpc(gpu_va, out_contig);
    }
    uint64_t TestGpuWorkerSpan(uint64_t va, uint64_t* span, uint32_t lane) const {
        return TranslateGpuVaSpanTS(va, span, lane);
    }
    bool TestGpuMapOverflow() const { return gpu_map_index_overflow_.load(std::memory_order_acquire); }
    uint64_t TestGpuTlbEpoch() const { return gpu_tlb_epoch_.load(std::memory_order_acquire); }
    size_t TestCompactGpuMaps() { return CompactGpuMaps(); }
    void TestPumpAudOut(uint32_t stereo_frames) { PumpAudOut(stereo_frames); }
    uint32_t TestAudOutChannels() const { return audout_last_channels_; }
    void TestAdvanceGpuSyncpt(uint32_t sp, uint32_t val) { AdvanceCompletedGpuSyncpt(sp, val); }
#endif

private:
    friend struct GpuUnmapTest;

    bool DisplayGrantReadyLocked() const;
    void OnGuestPresent();
    uint32_t AllocHandle(ServiceKind kind);
    ServiceKind LookupHandle(uint32_t handle) const;
    void InitDualSense();
    void SetQuickCaptureLocked(bool pause);
    uint32_t PollDualSenseButtons(bool try_only = false);
    uint32_t FilterShortcuts(platform::PadSample& sample, uint64_t now, bool keyboard);
    uint8_t* PointerMemory(uint32_t handle) const;
    void UpdateHidSharedMemory(uint64_t guest_va, bool try_only = false);
    inline uint8_t* ActiveDirtyPages() const {
        return (dirty_pages_ptr_ != nullptr) ? dirty_pages_ptr_->load(std::memory_order_acquire) : dirty_pages_;
    }
    JitStatsFn jit_stats_fn_ = nullptr;
    void* jit_stats_ctx_ = nullptr;
    bool ReplyLanguageQuery(uint32_t* tls, uint32_t cmd, const uint32_t* args, bool domain);
    ExitRequestFn on_exit_requested_ = nullptr;
    void* on_exit_ctx_ = nullptr;
    void EnsurePlFontsLoaded();
    const loader::VirtualRomFs* GetOrMountDataRomFs(uint64_t data_id);
    const loader::VirtualRomFs* GetOrMountProgramIndexRomFs(uint8_t program_index);
    uint64_t ResolveNvMapGpuVa(uint32_t nvmap_handle, uint32_t offset) const;
    void SubmitPresentLocked(uint64_t pres_rt_va, uint32_t swap_interval, uint32_t req_hz,
                             uint32_t shown_size, uint32_t flags, uint32_t swap_word,
                             uint64_t request_ns);

    void OnAudioGrainConsumed(uint32_t stereo_frames);
    void PumpAudSmxStreams(uint32_t stereo_frames = 256u, EventSignalFn signal = nullptr);
    void PumpAudOut(uint32_t stereo_frames);
    bool CaptureKeyboardInput(const platform::PadSample& sample, uint32_t player, uint64_t now);
    uint32_t GetOrAllocGpuChannelSyncpt(uint32_t fd);
#ifndef MARIACHII_PUBLIC_BUILD
    const char* dev_event_names_[1024]{};
    void TagEventName(uint32_t h, const char* name) {
        if (h >= 0x50000u && h < 0x50400u) {
            __atomic_store_n(&dev_event_names_[h - 0x50000u], name, __ATOMIC_RELEASE);
        }
    }
#else
    void TagEventName(uint32_t, const char*) {}
#endif
    uint32_t mii_create_id_seq_ = 0u;
    std::vector<uint32_t> free_event_handles_;
    uint32_t AllocEventHandle() {
        if (!free_event_handles_.empty()) {
            const uint32_t h = free_event_handles_.back();
            free_event_handles_.pop_back();
            if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, h);
            return h;
        }
        return next_event_handle_++;
    }
    void FreeEventHandle(uint32_t& h) {
        if (h >= 0x50001u) {
            if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, h);
            free_event_handles_.push_back(h);
            h = 0u;
        }
    }

    EventSignalFn signal_event_fn_ = nullptr;
    GuestClockFn guest_clock_fn_ = nullptr;
    void* guest_clock_ctx_ = nullptr;
    GuestClockFn guest_tick_fn_ = nullptr;
    void* guest_tick_ctx_ = nullptr;
    EventSignalFn clear_event_fn_ = nullptr;
    void* signal_event_ctx_ = nullptr;
    TmemLookupFn tmem_lookup_fn_ = nullptr;
    void* tmem_lookup_ctx_ = nullptr;
    RoMapFn ro_map_fn_ = nullptr;
    RoUnmapFn ro_unmap_fn_ = nullptr;
    void* ro_ctx_ = nullptr;
    CpuMemMetaLookupFn cpu_mem_meta_fn_ = nullptr;
    void* cpu_mem_meta_ctx_ = nullptr;

    std::shared_ptr<VdecSession> GetOrCreateVdecSession(uint32_t session_handle);
    void InitVdecEngine(VdecSession* sess);
    bool CaptureQuiescentVideo(state::IpcSnapshot* out);
    bool CaptureAppletsLocked(state::IpcSnapshot* out, std::string* err);

    uint64_t ReservePresentLocked() {
        const uint64_t seq = present_count_.load(std::memory_order_relaxed) + 1u;
        present_count_.store(seq, std::memory_order_release);
        return seq;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    HidDefaultStats hid_defaults_{};
    void RecordHidDefault(const uint32_t* tls, uint32_t command, bool domain, DomainObjKind kind);
#endif
    friend HidCommandDisposition ClassifyHidCommand(uint32_t cmd_id, bool is_domain,
                                                    uint32_t object_kind,
                                                    const char* handle_name) noexcept;
    uint32_t AllocDomainObj(DomainObjKind kind);
    void ReplyDomainObj(uint32_t* tls, DomainObjKind kind, const uint32_t* extra = nullptr, uint32_t extra_cnt = 0u);
    void ShutdownHid();
    void PopulateHidSharedMemory(uint64_t guest_va, size_t size);
    bool HandleFspSaveRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain, DomainObjKind dom_kind,
                              uint64_t* out_result);
    uint64_t HandleHidRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAudRenRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                 uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                                 const uint32_t* args, bool is_domain);
    uint64_t HandleAudDmgRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                 const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAudSmxRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                 uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                 bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAudOutRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                 uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                 bool is_domain, DomainObjKind dom_kind);
    bool HandleHwOpusRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                             uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                             const uint32_t* args, bool is_domain, DomainObjKind dom_kind,
                             uint64_t* out_result);
    uint64_t HandleNx2GsvRequest(uint32_t session_handle, ServiceKind svc,
                                 uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                 const uint32_t* args, uint32_t num_copy_handles,
                                 const uint32_t* copy_handles);
    uint64_t HandleNx2SyncptRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                    uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                    const uint32_t* args);
    uint64_t HandleNx2GpuRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                 uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                 const uint32_t* args);
    uint64_t HandleNvDrvRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                const uint32_t* args, bool is_domain);
    uint64_t HandleMmRequest(uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                             bool is_domain);
    uint64_t HandleNx2Vi2Request(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                 uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                 const uint32_t* args);
    uint64_t HandleViRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                             const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleNx2VideoRequest(uint32_t session_handle, uint32_t slot,
                                   uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                   const uint32_t* args);
    uint64_t HandleFspSrvRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                                 uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                 DomainObjKind dom_kind);
    uint64_t HandleLdrRoRequest(uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                bool is_domain);
    uint64_t HandleBcatRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                               bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleNsRequest(uint32_t slot, uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                             const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAmRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                             uint32_t cmd_id, const uint32_t* args, bool is_domain,
                             DomainObjKind dom_kind);
    uint64_t HandleApmRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleTimeRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                               const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleSetRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                              ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandlePlRequest(uint32_t slot, uint32_t in_dom_obj_id, ServiceKind svc,
                             uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                             bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAccountRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                  bool is_domain, DomainObjKind dom_kind);
    uint64_t HandlePctlRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                               bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleAocRequest(uint32_t in_dom_obj_id, ServiceKind svc, uint32_t* tls,
                              uint32_t cmd_id, const uint32_t* args, bool is_domain,
                              DomainObjKind dom_kind);
    uint64_t HandleFriendRequest(uint32_t slot, ServiceKind svc, uint32_t* tls, uint32_t cmd_id,
                                 bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleIrsRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain);
    uint64_t HandleMiiRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                              const uint32_t* args, bool is_domain, DomainObjKind dom_kind);
    uint64_t HandleGenericStubRequest(uint32_t session_handle, uint32_t slot,
                                      uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                                      uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                      DomainObjKind dom_kind, cpu::CpuState* caller_state);

    void AddSemRegion(uint64_t start);
    void RemoveSemRegion(uint64_t start);
    bool IsSemRegionFirstPage(uint64_t cpu_va) const;
    bool IsSemRegionSecondPage(uint64_t cpu_va) const;
    void AddSemDirectWord(uint64_t cpu_va);
    bool IsSemDirectWord(uint64_t cpu_va) const;

    void AddGpuReg(uint32_t handle, uint64_t cpu_va, uint64_t size);
    const GpuMemReg* FindGpuReg(uint32_t handle) const;
    bool RemoveGpuReg(uint32_t handle, GpuMemReg* out_removed = nullptr);
    void AddGpuMap(const GpuVaMap& m, bool bump_tlb = true);
    size_t CompactGpuMaps();
    size_t CompactGpuMapsImpl(const GpuVaMap* extra_unmap);
    const GpuVaMap* FindGpuMapLockFree(uint64_t gpu_va) const;
    GpuVaMap MakeGpuTlbEntry(const GpuVaMap* m, uint64_t gpu_va) const;
    template<size_t N>
    GpuTlbEntry LookupGpuTlb(uint64_t gpu_va, GpuTlbEntry (&cache)[N]) const;
    uint64_t TranslateGpuVa(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaMapped(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaLockFree(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaSpan(uint64_t gpu_va, uint64_t* out_contig) const;
    uint64_t TranslateGpuVaSpanIpc(uint64_t gpu_va, uint64_t* out_contig) const;
    bool TranslateGpuVaFullSpanIpc(uint64_t gpu_va, uint64_t* out_base, uint64_t* out_end, uint64_t* out_cva) const;
    uint64_t TranslateGpuVaSpanTS(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id) const;
    bool QueryGpuVaMapMeta(uint64_t gpu_va, gpu::GpuMapMeta* out_meta) const;
    uint32_t ActiveSyncMode() const;
    inline bool MidRbOccSatisfied(uint32_t slot, bool has_dma) const;
    uint64_t ResolveNativeImageGpuVa(uint32_t image_id) const;
    void MirrorSyncptValue(uint32_t id, uint32_t val);
    void PollSyncptMemory(bool force_ack, int32_t changed_id = -1, uint32_t* locked_notify = nullptr);
    void AdvanceCompletedGpuSyncpt(uint32_t sp, uint32_t val);
    uint32_t NvCtrlEventHandle(uint32_t fd, uint32_t slot);
    uint32_t PickNvCtrlEventSlotLocked(uint32_t sp);
    void DisarmNvCtrlEvent(uint32_t slot);
    void AdvanceVi2ReleaseSyncpt(uint32_t val);
    void PollCompletedSlotSyncpt();
    void DrainSlotReadbacks(uint32_t slot, bool prof_log, double fence_ms,
                            bool drain_ssbos = true, bool concurrent_guest = false,
                            bool priority_only = false, bool allow_parallel = true);
    void WriteGpuSemaphore(uint64_t gpu_va, uint32_t payload, bool long_report,
                           gpu::ReleasePoint point = gpu::ReleasePoint::Completion,
                           uint8_t producer_mask = gpu::kProdNone,
                           int32_t channel_id = 0);
    void PublishFrameSemaphores(uint32_t slot, bool dma, bool snapshot_ready, uint64_t seq);
    uint64_t AnchorSlotGpuTimestamps(uint32_t slot, uint64_t t_end_ns,
                                     uint64_t* out_t_start = nullptr,
                                     uint32_t* out_total_work = nullptr);
    void WriteGpuSemaphoreImmediate(uint64_t gpu_va, uint32_t payload, bool long_report,
                                    uint64_t override_ts_ns = 0ull);
    void FlushPendingSemaphores();
    void FlushSlotSemaphores(uint32_t slot, uint64_t override_ts_start_ns = 0ull,
                             uint64_t override_ts_end_ns = 0ull, uint32_t total_work = 0u);
    bool HasSlotPendingSems(uint32_t slot);
    bool HasSlotPendingSyncpt(uint32_t slot);
    bool Stage1HasPendingReadback() const;
    void ExecuteGpfifoEntry(uint64_t gpu_va, uint32_t num_words);
    void ExecuteGpfifoWords(const uint32_t* w, uint32_t num_words, uint64_t base_gpu_va = 0, uint32_t next_hdr = 0);
    static void WaitForVsyncTickCb(uint64_t target_tick, void* user);
    static void PresentDoneCb(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user);
    // Caller owns the recorder: the display handoff, or the GPU thread between frames.
    void ApplyTargetFrameRate();
    void EnsureGpuThreadStarted();
    void DrainGpuThread();
    static void HotWakeThunk(void* user);
    void NotifyHotPending();
    bool HasPendingHotState() const noexcept;
    void CommitHotStateAtQuiescentBoundary(uint64_t pres_num);
    static void* GpuThreadEntry(void* arg);
    void GpuThreadLoop();
    void NotifyFenceWatch(uint32_t slot, uint64_t gen);
    static void* FenceWatchThreadEntry(void* arg);
    void FenceWatchLoop();

    void ParseSubmission(GpuWorkItem& item, bool can_retire);

    void PublishParseTiming(uint64_t seq);
    void SampleMemoryTiming(uint64_t seq);

    static void PublishDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input, void* user);
    bool PrepareDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input);
    static void ValidateIndices(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    template<bool Early>
    static void PrepareVertices(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    static void* RenderThreadEntry(void* arg);
    void SealFrame(GpuWorkItem&& request);
    struct SealedFrameMetricsExtra;
    struct SealedFrameMetricsCtx;
    void DetectSealedSceneResolution(uint64_t pres_num, uint64_t present_rt_va,
                                     uint32_t shown_w, uint32_t shown_h,
                                     uint32_t& scene_res_w, uint32_t& scene_res_h) const;
    void FinalizeSealedFrameMetrics(const SealedFrameMetricsCtx& ctx,
                                    const SealedFrameMetricsExtra& extra);
    void UpdateSealedFrameTransition(uint32_t cur_pres_gen, uint64_t pres_num,
                                     size_t n_passes, size_t n_draws, size_t n_computes,
                                     bool& reset_static_vb_on_next_draw);
    void RenderSealedFrame();
    void CompletePresent();
    bool ScheduleGeometry();
    void JoinGeometry(uint64_t seq);
    void ServiceRenderer(); // enters and returns with gpu_mtx_ held

};

} // namespace mariachii::kernel

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_device.h"
#include "gpu/recorder_storage.h"
#include "gpu/recorder_images.h"
#include "gpu/recorder_pipelines.h"
#include "gpu/recorder_workers.h"
#include "gpu/bindless_demand.h"
#include "gpu/image_history.h"
#include "platform/hot_config.h"
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef MARIACHII_HOST_BUILD
namespace mariachii::kernel { class DisplayHandoffTest; }
#endif

namespace mariachii::gpu {

// Four workers record secondary command buffers with per-worker pools.
// Stage 2 uses VK_EXT_descriptor_buffer and VK_KHR_dynamic_rendering.
// The private bases group the recorder's storage in layout and construction
// order. Keep each group in place when changing the resource lifecycle.
class ParallelRecorder : private recorder::DeviceResources,
                         private recorder::StorageResources,
                         private recorder::ImagePools,
                         private recorder::SurfaceCache,
                         private recorder::PipelineResources,
                         private recorder::WorkerTransfers,
                         private recorder::WorkerState {
public:
    static constexpr uint32_t kMaxWorkers = recorder::kMaxWorkers;
    static constexpr uint32_t kFramesInFlight = recorder::kFramesInFlight;
    static constexpr uint32_t kMaxPassesPerFrame = recorder::kMaxPassesPerFrame;
    static constexpr uint32_t kMaxSecChunksPerFrame = recorder::kMaxSecChunksPerFrame;
    static constexpr uint32_t kMaxSecCbsPerWorker = recorder::kMaxSecCbsPerWorker;
    static constexpr uint32_t kSecCbAllocBatch = recorder::kSecCbAllocBatch;
    static constexpr uint32_t kRtWidth = recorder::kRtWidth;
    static constexpr uint32_t kRtHeight = recorder::kRtHeight;
    static constexpr uint32_t kDefaultRtDimW = recorder::kDefaultRtDimW;
    static constexpr uint32_t kDefaultRtDimH = recorder::kDefaultRtDimH;
    static constexpr uint32_t kMaxRtDimW = recorder::kMaxRtDimW;
    static constexpr uint32_t kMaxRtDimH = recorder::kMaxRtDimH;
    static constexpr uint32_t kBindlessTicSlots = recorder::kBindlessTicSlots;
    static constexpr uint32_t kBindlessTscSlots = recorder::kBindlessTscSlots;

    ParallelRecorder() = default;
    ~ParallelRecorder() { Shutdown(); }

    bool Init(VkContext* ctx, uint64_t program_id = 0);
#ifdef MARIACHII_HOST_BUILD
    friend struct MipFeedbackTest;
    friend struct PresentShutdownTest;
    friend struct CubemapCopyTest;
    friend struct IndexedVbTest;
    friend struct DeferredGwGrowthTest;
    friend class mariachii::kernel::DisplayHandoffTest;
    using recorder::DeviceResources::replay_staging_bytes;
    using recorder::DeviceResources::replay_compare_targets;
    using recorder::DeviceResources::replay_mesh_reserve;
    using recorder::DeviceResources::HostPresent;
    using recorder::DeviceResources::host_present;
    using recorder::DeviceResources::host_present_context;
    using recorder::DeviceResources::DepthWindow;
    using recorder::DeviceResources::replay_depth;
    using recorder::DeviceResources::TestInlineResolve;
    using recorder::DeviceResources::test_inline_resolve_;
    using recorder::DeviceResources::last_frame_render_splits_;
    uint32_t LastFrameRenderSplits() const { return last_frame_render_splits_; }
    void ResetReplayState(const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*), void* user);
    struct AliasingTortureInfo {
        uint64_t rt_alias_va = 0ull;
        uint64_t ssbo_alias_va = 0ull;
        bool injected_rt = false;
        bool injected_ssbo = false;
    };
    AliasingTortureInfo InjectReplayAliasingTorture(
        const struct MframeData& mf, const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*),
        void* user, uint64_t (*translate_span)(uint64_t, uint64_t*, void*));
#endif
    void Shutdown();

    DeviceBumpBuffer& UboRing() { return ubo_ring_; }
    DeviceBumpBuffer& VtxRing() { return vtx_ring_; }
    const DeviceBumpBuffer& VtxRing() const { return vtx_ring_; }
    size_t DescriptorStride() const { return desc_stride_; }
    uint32_t LastFrameClampedIndirectCount() const { return last_ind_clamped_count_; }
    void SetStaticVtxBankUsage(size_t bank_size, size_t used0, size_t used1);

    // Records and executes one frame on a single primary CB (baseline comparison).
    FrameTimings RenderFrameSingleThread(const std::vector<PassBatch>& passes,
                                         const std::vector<DrawPacket>& draws);

    // Records and executes one frame across `worker_count` (1..4) CCX-1 workers
    // writing into parallel Secondary Command Buffers + shared VK_EXT_descriptor_buffer.
    // If `ctx_->has_swapchain` and `present_wsi` is true, renders ZERO-COPY directly into
    // VK_KHR_swapchain and calls vkQueuePresentKHR (zero CPU readback / zero CPU swizzle!).
    FrameTimings RenderFrameParallel(const std::vector<PassBatch>& passes,
                                     const std::vector<DrawPacket>& draws,
                                     uint32_t worker_count = kMaxWorkers,
                                     platform::VideoOut* present_out = nullptr,
                                     bool present_wsi = false,
                                     const std::vector<DrawResources>* draw_res = nullptr,
                                     const std::vector<ComputeDispatchPacket>* computes = nullptr,
                                     const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                                     const std::vector<uint8_t>* inline_copy_data = nullptr,
                                     const OccQueryFrame* occ_queries = nullptr);

    using TranslateSpanFn = recorder::TranslateSpanFn;
    using TranslateSpanWorkerFn = recorder::TranslateSpanWorkerFn;
    using VbAssignRangeFn = recorder::VbAssignRangeFn;
    void SetPendingVbAssign(VbAssignRangeFn fn, void* user);

    void SetCaptureReads(CaptureReads* reads) { capture_reads_ = reads; }
    using SafeReadGuestCpuFn = recorder::SafeReadGuestCpuFn;
    // Only a worker-safe reader can take concurrent, 64 KiB-bounded shader snapshots.
    void SetSafeReadGuestCpu(SafeReadGuestCpuFn fn, void* user, bool worker_safe = false);
    void CollectCaptureInputs(struct MframeCaptureInput& input);
    void SetOpenSourceDriver(bool v) { open_source_driver_ = v; }
    bool OpenSourceDriver() const { return open_source_driver_; }
    enum class HistoryMode { Diagnostic, Checkpoint };
    bool CaptureImageHistory(ImageHistorySink sink, void* user,
                             size_t max_total_bytes = SIZE_MAX,
                             uint64_t priority_rt_va = 0ull,
                             HistoryMode mode = HistoryMode::Diagnostic);
    bool TransferTextureHistory(VkImage image, const ImageHistory& descriptor, TextureHistoryTransfer transfer,
                                void* user, bool upload, const uint8_t* resident);
    bool CaptureTextures(class MframeStream& stream, std::unordered_set<uint64_t>* seen_tex_keys = nullptr);
    bool RestoreTextures(const struct MframeData& frame, bool incremental = false);
    bool RestoreStorage(const struct MframeData& frame,
                        const uint8_t* fastmem_base = nullptr,
                        TranslateSpanWorkerFn translate_span_ts = nullptr,
                        void* translate_user = nullptr);
#ifdef MARIACHII_HOST_BUILD
    bool ApplyReplayImageInputs(const std::vector<ImageHistoryRecord>& records);
    void ApplyReplayStorageInputs(const struct MframeData& frame, const uint8_t* fastmem,
                                  TranslateSpanWorkerFn translate, void* user);
    uint32_t ApplyReplayCpuSsboPatches(const struct MframeData& frame);
#endif
    void CollectBindings(const std::vector<DrawPacket>& draws, const std::vector<ComputeDispatchPacket>& computes,
                         std::vector<struct MframeBinding>& bindings,
                         const std::vector<PassBatch>* passes = nullptr) const;
    void SetFrameProbes(std::vector<struct MframeProbe>* probes) { frame_probes_ = probes; }
    bool RestoreImageHistory(const std::vector<ImageHistoryRecord>& records);
    bool RestoreImageHistoryStream(ImageHistoryHeaderSource next_hdr,
                                   ImageHistoryBytesReader read_bytes,
                                   void* user,
                                   uint32_t* out_stripes = nullptr,
                                   uint64_t* out_bytes = nullptr);
    bool CaptureGpuWrittenSsbos(GpuSsboSink sink, void* user,
                                size_t max_total_bytes = SIZE_MAX,
                                uint32_t* out_count = nullptr,
                                uint64_t* out_bytes = nullptr,
                                const uint8_t* fastmem_base = nullptr,
                                TranslateSpanWorkerFn translate_span_ts = nullptr,
                                void* translate_user = nullptr);
    bool RestoreGpuWrittenSsbosStream(GpuSsboHeaderSource next_hdr,
                                      GpuSsboBytesReader read_bytes,
                                      void* user,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanWorkerFn translate_span_ts,
                                      void* translate_user,
                                      uint32_t* out_count = nullptr,
                                      uint64_t* out_bytes = nullptr);
    static constexpr size_t kGwBloomWords = 512;
    static constexpr size_t kRecGwBloomWords = recorder::kRecGwBloomWords;
    static inline void GwBloomInsert(uint64_t bloom[kRecGwBloomWords], uint64_t va);
    static inline bool GwBloomMayContain(const uint64_t bloom[kRecGwBloomWords], uint64_t va);

    void CopyGpuWrittenFilter(uint64_t out_bloom[kGwBloomWords], bool* out_all,
                              uint64_t* out_min_g, uint64_t* out_max_e,
                              std::vector<std::pair<uint64_t, uint64_t>>& out_ranges, bool next_frame = false);

    bool MayPointHitGpuWrittenFast(uint64_t gva) const noexcept;

    bool IsActiveGpuWrittenVbRange(uint64_t gva, uint32_t bytes) const;
    void NoteSkippedGwVbThisFrame(size_t draw, uint32_t stream) noexcept;
    void ResetSkippedGwVbThisFrame(size_t count) { skipped_vbs_.Begin(count); }

    uint64_t WsiFramesPresented() const { return wsi_frames_presented_; }
    // Counts successful guest QueuePresent calls, excluding enqueued work, offscreen frames and menu flips.
    uint64_t AcceptedPresents() const { return accepted_presents_.load(std::memory_order_acquire); }
    void SetGpuTlbEpoch(uint64_t ep) { cur_tlb_epoch_ = ep; }
    void SetPresentSurface(uint64_t rt_va, uint32_t shown_w, uint32_t shown_h, bool flip_v);
    uint64_t PresentRtVa() const { return present_rt_va_; }
    uint32_t PresentCropW() const { return present_crop_w_; }
    uint32_t PresentCropH() const { return present_crop_h_; }
    bool PresentFlipV() const { return present_flip_v_; }
    void SetPresentCrop(uint32_t shown_w, uint32_t shown_h, bool flip_v);
    enum class SlotFenceWaitResult : uint8_t {
        Timeout = 0,
        Signaled = 1,
        StaleOrCompleted = 2,
    };
    static constexpr uint32_t kUboSlots = DeviceBumpBuffer::kMaxSlots;
    void BeginFrameSlot(uint32_t slot, uint32_t ubo_slot = UINT32_MAX);
    bool PollSlotFence(uint32_t slot);
    bool IsSlotFenceSubmitted(uint32_t s) const;
    uint64_t SlotFenceGen(uint32_t s) const;
    SlotFenceWaitResult WaitSlotFenceHandle(uint32_t s, uint64_t expected_gen, uint64_t timeout_ns);
    bool HasPendingOccQueries(uint32_t slot) const { return slot < kFramesInFlight && !pending_occ_queries_[slot].empty(); }
    bool HasSameFrameOccRead(uint32_t slot) const { return slot < kFramesInFlight && slot_has_same_frame_occ_[slot]; }
    bool HasPrevFrameOccRead(uint32_t slot) const { return slot < kFramesInFlight && slot_has_prev_frame_occ_[slot]; }
    bool HasPendingSsboReadbacks(uint32_t slot) const { return slot < kFramesInFlight && !pending_ssbo_readback_[slot].empty(); }
    bool HasCpuVisibleSsboReadbacks(uint32_t slot) const;
    bool HasPendingDmaSsboReadbacks(uint32_t slot) const;
    bool HasPrevFrameSsboReadbacks(uint32_t slot) const;
    void NoteFrameCpuProdMs(double cpu_prod_ms, double gpu_busy_ms = 0.0);
    void ResetPassiveOverlapState();
    bool PassiveOverlapActive() const { return passive_overlap_active_; }
    void TestSetPassiveOverlap(bool on) { passive_overlap_active_ = on; }
    double EmaCpuProdMs() const { return ema_cpu_prod_ms_; }
    bool FrameCpuReadSsboComputeBound(uint32_t slot, uint32_t* out_first_cs, uint32_t* out_last_cs) const;
    // Guest-visible writes can finish before the WSI tail. This does not
    // release a command buffer, an allocation, or a swapchain image.
    bool GuestWritesReady(uint32_t slot, uint64_t generation);
    bool CpuRbEventReady(uint32_t slot) const;
    // Waits for the mid-frame CPU-readback VkEvent (or full slot fence if already complete /
    // after max_event_wait_ns fallback) so on_guest_snap_done never blocks for the full-frame
    // GPU tail when an early mid-frame cut-point is armed.
    bool WaitMidFrameCpuRbOrFence(uint32_t slot, uint64_t max_event_wait_ns = 6'000'000ull);
    bool HasMidFrameCpuRb(uint32_t slot) const;
    bool SlotOccReadyAtMidRb(uint32_t slot) const;
    void ClearCpuRbEventArmed(uint32_t slot);
    uint64_t LastKnownGpuBusyNs() const;
    uint64_t SlotGpuBusyNs(uint32_t slot) const;
    uint64_t LastKnownGameGpuBusyNs() const;
    uint64_t SlotGameGpuBusyNs(uint32_t slot) const;
    bool PollSlotReadbacks(uint32_t slot);
    bool HasPendingCopyReadbacks(uint32_t slot) const;
    bool HasExplicitCopyReadbacks(uint32_t slot) const;
    bool HasGwDmaReadback(uint32_t slot) const;
    void TrimIdleUboChunks();
    void SetDeferPostSubmitMaintenance(bool defer) { defer_post_submit_maint_ = defer; }
    void RunPostSubmitMaintenance(bool allow_ubo_trim);
    using QueryMapMetaFn = recorder::QueryMapMetaFn;
    void SetQueryMapMetaCallback(QueryMapMetaFn fn, void* user);
    void SetReadWatcher(SsboReadWatcher* watcher) { read_watcher_ = watcher; }
    bool HasActiveReadWatcher() const { return read_watcher_ != nullptr && !read_watcher_->Overflowed(); }
    MemoryVersionTable& MemoryVersions() { return mem_versions_; }
    const MemoryVersionTable& MemoryVersions() const { return mem_versions_; }
    bool HasStagedSsboDeltas() const;
    void ReclaimCompletedSlotMemory(uint32_t slot);
    void CompleteSlotFence(uint32_t slot);
    void FlushDeferredPrevDrain();
    uint64_t LastResolveFenceWaitNs() const { return last_resolve_fence_wait_ns_; }
    void WaitAllInFlight();
    void DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                            const uint8_t* fastmem_base,
                                            uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                            void* user,
                                            TranslateSpanWorkerFn translate_span_ts = nullptr,
                                            bool prof_log = false,
                                            double fence_ms = 0.0,
                                            uint64_t guest_now_ns = 0ull,
                                            bool drain_ssbos = true,
                                            bool concurrent_guest = false,
                                            bool priority_only = false,
                                            bool allow_parallel = true);
    void DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                     uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                     void* user,
                                     TranslateSpanWorkerFn translate_span_ts = nullptr,
                                     bool prof_log = false,
                                     double fence_ms = 0.0,
                                     uint64_t guest_now_ns = 0ull);
    // Commits staged 4 KiB page deltas for single-buffered large RO SSBOs into ssbo_pool_.
    // Must be called after CompleteSlotFence(prev_slot) so in-flight GPU reads of Frame F-1 finish first.
    void CommitStagedSsboDeltas();
    size_t UboSliceSize() const;
    uint64_t DefaultUboVa() const;
    uint32_t CurrentSlot() const { return cur_slot_; }
    uint32_t CurrentUboSlot() const { return cur_ubo_slot_; }
    void WaitIdle();
    void PurgeForSceneTransition(const uint8_t* fastmem_base,
                                 uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                 void* user);

    // Resolves or compiles a real Switch 2 (VS, FS) pair into a RADV ACO VkPipeline ID (0 on fallback/async pending).
    uint32_t ResolveSwitch2Pipeline(const uint8_t* fastmem_base,
                                    uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                    void* user,
                                    const uint32_t* vtx_attrib_regs = nullptr,
                                    const uint32_t* vb_stride = nullptr,
                                    uint32_t topology = 4u,
                                    uint32_t draw_flags = 0u,
                                    bool is_swapchain = false,
                                    const DrawResources* dr = nullptr,
                                    uint32_t color_att_count = 1u,
                                    VkFormat color_fmt_override = VK_FORMAT_UNDEFINED,
                                    const VkFormat* color_fmts = nullptr,
                                    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                    bool allow_async = false,
                                    uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr,
                                    uint8_t msaa_samples = 1u,
                                    bool zeta_has_stencil = true);

    struct AsyncPublishedPipe {
        uint32_t pipe_id = 0;
        uint64_t vs_key = 0;
        uint64_t gs_key = 0;
        uint64_t fs_va = 0;
    };
    enum class AsyncDrainMode : uint8_t { PollOnly = 0, WaitSync = 1, WaitAll = 2 };
    size_t DrainCompletedAsyncPipelines(std::vector<AsyncPublishedPipe>* out_published = nullptr,
                                        AsyncDrainMode mode = AsyncDrainMode::WaitSync);
    void BeginPendingPipelineBuilds();
    void FinalizePendingPipelines(uint32_t frame_draws = 0u);
    void DrainCompletedBgAco();
    using TranslateVaFn = uint64_t (*)(uint64_t, void*);
    uint32_t InvalidateShaderByVa(uint64_t gpu_va, uint32_t* out_gfx_evicted = nullptr);
    void MarkShaderCacheInvalidated() { shader_cache_inval_requested_ = true; }
    void RecordShaderCodeStamp(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* fastmem_base,
                               TranslateVaFn translate_va = nullptr, void* user = nullptr,
                               bool is_compute = false, bool is_maxwell = false);
    uint32_t VerifyCachedShaders(const uint8_t* fastmem_base, TranslateVaFn translate_va, void* user,
                                 bool force_check = false, uint32_t* out_gfx_evicted = nullptr);
    void SetBgAsyncAcoEnabled(bool enabled);
    size_t BgAcoPendingCount() const;

    VkFormat ResolvePassRtFormat(const PassBatch& pass, uint32_t rt_idx, bool is_swapchain) const;
    VkFormat ResolvePassDepthFormat(const PassBatch& pass) const;

    const shader::CompiledPipeline* FindPipelineById(uint32_t pid) const;
#ifdef MARIACHII_HOST_BUILD
    shader::PipelineCache& TestPipelineCache() { return pipe_cache_; }
    const TextureCache& TestTexCache() const { return tex_cache_; }
    uint32_t TestRtPoolActive() const { return rt_pool_active_; }
    bool TestBindlessHeapReady() const { return bindless_heap_ready_; }
    VkDescriptorSetLayout TestEmptySetDsl() const { return empty_set_dsl_; }
    VkDescriptorSetLayout TestBindlessHeapDsl() const { return bindless_heap_dsl_; }
    bool TestResolveBindlessCbufTableSpan(uint64_t tbl_gva, uint64_t tbl_sz_hint,
                                          const uint8_t* fastmem_base,
                                          TranslateSpanFn translate_span,
                                          uint64_t (*translate_va)(uint64_t, void*), void* user,
                                          uint64_t* out_base, uint32_t* out_size,
                                          uint32_t* out_tbl_size = nullptr);
    void TestSyncBindlessTicTscHeap(uint64_t tic_pool_va, uint64_t tsc_pool_va,
                                    const uint8_t* fastmem_base, TranslateSpanFn translate_span,
                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                    VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*),
                                    void* cb_user, uint64_t cur_rt_frame,
                                    const BindlessDemand* demand = nullptr,
                                    bool is_maxwell_gob = false);
    bool TestBindlessTicActive(uint32_t idx) const;
    bool TestVolCubeMipSubrangeView(uint64_t gpu_va, uint32_t alloc_mips,
                                    uint32_t tic_base_mip, uint32_t tic_mip_count,
                                    VkImageView* out_full_view, VkImageView* out_sub_view);
#endif

    static inline void DecodeTicMipRange(const uint32_t tic[8], uint32_t tex_type,
                                         uint32_t& out_base_mip, uint32_t& out_mip_count);

    using ParallelForFn = recorder::ParallelForFn;
    void RunParallelFor(uint32_t count, ParallelForFn fn, void* user);
    void RunParallelExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user);
    bool TryRunParallelForExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user);
    // Brackets the work the presenting guest thread waits for. Scheduling only.
    void OpenSnapshotWindow() { snap_window_.Open(HOT_PARAM(snapshot_spin_steps)); }
    void CloseSnapshotWindow() { snap_window_.Close(); }
    // The caller may reserve vertex spans between these calls. Keep pipeline IDs,
    // the uniform ring and guest mappings stable until all readers have joined.
    void BeginConstantSnapshot(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources,
                               const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user);
    void FinishConstantSnapshot();

    void ClearPendingVtxCopies() { pending_vtx_copies_.clear(); }
    void QueuePendingVtxCopy(uint8_t* dst, const uint8_t* src, size_t sz);
    void QueuePendingVtxZero(uint8_t* dst, size_t sz);

    using recorder::ImagePools::ResolveTiming;
    ResolveTiming LastResolveTiming() const { return resolve_timing_; }
    using recorder::ImagePools::StorageTiming;
    StorageTiming LastStorageTiming() const { return storage_timing_; }
    uint64_t CollectCompileTime() { return pipe_cache_.CollectCompileTime(); }
    uint32_t PendingShaderCompileCount() const;
    uint32_t CachedPipelineCount() const;
    const TextureCache::FrameUploadStats GetTexUploadStats() const { return tex_cache_.GetFrameUploadStats(); }
    void SetSteadyRendering(bool steady) { steady_rendering_ = steady; tex_cache_.SetSteadyRendering(steady); }
    void SetPerfOverlay(ui::PerfOverlay* ov) { perf_overlay_ = ov; }
#ifndef MARIACHII_HOST_BUILD
    void PresentIdleKeyboard(bool entering, uint64_t tick);
    ui::GameBackdrop GameSurface(uint64_t expected_seq = 0) const;
#endif
    void AcquireMenuDisplay();
    // Only read or reset at the display handoff, after the GPU owner drains.
    void SetMenuStep(bool active);
    bool MenuStepping() const { return menu_step_; }
    bool MenuPictures(uint64_t last, unsigned count) const;
    // Physical flips at most once per display period. A frame up to
    // early_ns ahead of its period still takes it.
    void SetFastForward(bool enabled, uint64_t display_period_ns, uint64_t early_ns = 0);
    // Report frames kept off the display as complete, in order with the flips.
    void SetOffscreenReports(bool enabled);
    // Flip on every vblank of a 119.88 Hz output. Returns whether that is active.
    bool SetHighRefreshOutput(bool enabled);
    void SetDebugState(DebugControlState* dbg) { dbg_state_ = dbg; }
    using PresentPaceFn = recorder::PresentPaceFn;
    using PresentDoneFn = recorder::PresentDoneFn;
    void SetPresentPaceHook(PresentPaceFn fn, void* user);
    void SetPresentDoneHook(PresentDoneFn fn, void* user);
    void SetNextPresentPaceTick(uint64_t tick, uint64_t pres_seq = 0);
    void FlushPendingPresents();
    // Drain queued presents and detach their callbacks after the last producer exits.
    void ShutdownPresentation();
    void SetForcePassDump(bool en) { force_pass_dump_ = en; }
    void SetForceReadback(bool en) { force_readback_ = en; }
    void SetForceSsboBlockHash(bool en) { force_ssbo_block_hash_ = en; }
    static constexpr uint32_t kLargeShadowFullRangeMaxBytes = 2097152u;

    inline bool IsValidSsboHostRange(uint64_t host_va, uint64_t bytes) const;

    inline const uint8_t* TryMapCbufHostPtr(uint64_t host_va, uint32_t offset, uint32_t bytes) const;

    uint64_t LastRbHashSkippedBlocks() const { return last_rb_hash_skipped_blocks_; }
    uint64_t LastRbHashCheckedBlocks() const { return last_rb_hash_checked_blocks_; }
#ifdef MARIACHII_HOST_BUILD
    uint64_t TestEnsureGwSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false);
    uint64_t TestEnsureRoSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false);
    uint32_t TestCountGwSsbosCovering(uint64_t gva) const;
    uint32_t TestReadSsboPoolU32(uint64_t hva) const;
    bool TestWasCpuRangeDirtySince(uint64_t cpu_va, uint64_t sz, uint32_t since_frame) const;
    bool TestShrinkReplaySsbo(uint64_t gva, uint32_t bytes);
    void TestSeedGwSsboGpuWord(uint64_t gva, uint32_t word_idx, uint32_t val);
    bool TestGetSsboWordShadow(uint64_t gva, uint32_t word_idx,
                               uint32_t* out_shadow, uint32_t* out_gpu, uint8_t* out_flags) const;
    size_t TestGetSsboHostOff(uint64_t gva) const;
    bool TestPreSyncGuardedLargePage0(uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      TranslateSpanFn translate_span,
                                      TranslateSpanWorkerFn translate_span_ts,
                                      uint32_t* out_pool_val, bool* out_emitted_zero_patch,
                                      uint32_t* out_created_frame);
    bool TestPreSyncGuardedLargeCrossFramePage(uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t, void*), void* user,
                                               TranslateSpanFn translate_span,
                                               TranslateSpanWorkerFn translate_span_ts,
                                               uint32_t* out_pool_val, bool* out_emitted_zero_patch,
                                               uint8_t* out_shadow_flag);
    uint32_t TestCountLiveRtSlotsForVa(uint64_t rva) const;
    uint16_t TestGetSsboDrainCount(uint64_t gva) const;
    void TestSetSsboDrainCount(uint64_t gva, uint16_t count);
    void TestSetSsboDeferred(uint64_t gva, uint8_t deferred, uint32_t age_frames = 0u,
                             bool drop_pending_rb = false);
    void TestEnqueueDeferredReadbacks(uint32_t slot);
    void TestSetSsboCpuNoAccess(uint64_t gva, bool enabled);
    bool TestIsSsboCpuNoAccess(uint64_t gva) const;
    struct TestPreSyncPatch {
        uint64_t guest_va = 0ull;
        uint32_t word_idx = 0u;
        uint32_t value = 0u;
    };
    void TestRunPreSyncFrame(const uint8_t* fastmem_base,
                             uint64_t (*translate_va)(uint64_t, void*), void* user,
                             TranslateSpanFn translate_span,
                             TranslateSpanWorkerFn translate_span_ts,
                             std::vector<TestPreSyncPatch>* out_patches);
#endif
    // The presented pass renders into a pool target in its own format and is blitted to the output (the WSI
    // image, or the readback image when headless); otherwise it draws straight into the output image.
    // Largest pass target `pass_image` can return; the host tools also want 2560x1440 16-bit float targets.
#ifdef MARIACHII_HOST_BUILD
    static constexpr size_t kPassImageBytes = 1ull << 30; // room for every pass target of a frame (pass_image all)
#else
    static constexpr size_t kPassImageBytes = static_cast<size_t>(kRtWidth) * kRtHeight * 4u;
#endif
    using recorder::WorkerState::PassImageEntry;
    const std::vector<PassImageEntry>& AllPassImages() const { return all_pass_images_; }
    const uint8_t* ReadbackBytes() const { return readback_buf_.MappedBase(); }
    bool BlitsPresent() const;
    bool HasRenderedSurface(uint64_t va) const;
    const uint32_t* ReadbackRgbaPtr() const;
    VkFormat ReadbackFormat() const { return rt_format_; }
    void SetTextureDetail(uint32_t mode) { tex_cache_.SetTextureDetail(mode); }
    void SetTextureVramBudgetMiB(uint32_t mib) { tex_cache_.SetSoftVramBudgetMiB(mib); }
    uint32_t TextureVramMiB() const { return static_cast<uint32_t>(tex_cache_.VramBytes() / (1024ull * 1024ull)); }
    bool HasVk13DynState() const { return ctx_ != nullptr && ctx_->has_vk13_dyn_state; }
    bool HasDynVertexInput() const { return ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state; }
    uint32_t Eds3DynMask() const { return ctx_ != nullptr ? ctx_->Eds3DynMask() : 0u; }

    void NotifySparseTextureMaps(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void MarkNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void ClearNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    bool IsNativeOrderRange(uint64_t gva, uint64_t size = 1u) const;

    struct LazyGpuOnlyState {
        bool read_watcher_active = false;
        bool allow_passive_ovl = false;
        bool capture_active = false;
        uint32_t sync_mode = 0;
        uint32_t readback_preempt = 0;
        bool gpu_written = false;
        uint64_t host_va0 = 0;
        bool cpu_no_access = false;
        bool last_eff_vis_cpu_visible = false;
        bool feedback_osc_locked = false;
        uint8_t cpu_read_tier = 0;
        bool tex_alias_sync = false;
        uint32_t last_dma_copy_rb_frame = 0;
        uint32_t size = 0;
        uint16_t gw_drain_count = 0;
        uint32_t last_cpu_write_frame = 0;
        uint32_t cur_frame = 0;
    };
    static inline bool IsLazyGpuOnlyPageSkipEligible(const LazyGpuOnlyState& s);
    struct WarmupProbeState {
        bool horizon_gpu_only = false;
        bool allow_passive_ovl = false;
        bool use_read_watch = false;
        bool steady_rendering = false;
        bool has_compute_writer = false;
        bool feedback_osc_locked = false;
        bool tex_alias_sync = false;
        bool is_dma_copy_rb = false;
        uint8_t cpu_read_tier = 0;
        uint16_t gw_drain_count = 0;
        uint32_t size = 0;
        uint32_t rb_df = 0;
        bool valid_cpu_va = false;
    };
    static inline bool ShouldWarmupProbeWrite(const WarmupProbeState& s);
    static inline bool IsLazyGpuOnlyReadbackEligible(const LazyGpuOnlyState& s);
    static inline bool TestLazyGpuOnlyEntryEligibility(bool read_watcher_active,
                                                       uint32_t size,
                                                       uint16_t gw_drain_count,
                                                       uint32_t last_cpu_write_frame,
                                                       uint32_t cur_frame,
                                                       bool tex_alias_sync = false);
    static inline void AddMergedShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                           uint64_t lo, uint64_t hi);

    static inline void AddExactShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                          uint64_t lo, uint64_t hi);

    inline bool OverlapsExactShaderSpan(uint64_t lo, uint64_t hi) const;

    static inline bool HasShaderSpanOverlap(const std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                            uint64_t min_gva, uint64_t max_gva,
                                            const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void InvalidateTextureRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                                 bool unlink_stale_rts = false, bool evict_ssbos = false);
    bool EvictRemappedSsbos(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void SetDirtyPageTable(uint8_t* dirty_pages) { guest_dirty_pages_ = dirty_pages; }
    void SetDirtyPageRing(uint8_t* const tables[4]);
    void SetCurrentDirtyTableIndex(uint32_t idx, bool scrub_retired = true);
    void BeginDirtyPageSnapshot();
    uint64_t ReadbackRevision() const { return readback_revision_.load(std::memory_order_acquire); }
    template<class Fn>
    bool TryReadGuestVersion(uint64_t revision, Fn fn) {
        std::unique_lock<std::mutex> lk(ssbo_drain_mtx_, std::try_to_lock);
        if (!lk || revision != ReadbackRevision()) return false;
        fn();
        return true;
    }
    inline bool HasDirtyPageTracking() const;
    static inline bool AnyNonZeroBytes(const uint8_t* p, uint32_t n);
    static inline bool AnyNonZeroBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n);
    // CPU-write-only dirty page scan (tests bits 0..1; ignores bit 2 = GPU SSBO readback).
    static inline bool AnyCpuDirtyBytes(const uint8_t* p, uint32_t n);
    static inline bool AnyCpuDirtyBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n);
    inline bool IsCpuDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const;
    inline bool IsDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const;
    inline bool IsCpuDirtyPageRange(uint64_t cpu_va, uint64_t sz) const;
    inline bool IsDirtyPageRange(uint64_t cpu_va, uint64_t sz) const;
    inline bool IsDirtyPageRangeCurFrame(uint64_t cpu_va, uint64_t sz) const;
    void AddHwAliasRange(uint64_t dst, uint64_t src, uint64_t size);
    void RemoveHwAliasRange(uint64_t dst, uint64_t size);

    // Decodes Switch 2 TIC entries for all draws in a frame, uploading any new textures to RADV.
    using GuestSnapDoneFn = void (*)(void* user);
    void ResolveDrawTextures(const uint8_t* fastmem_base,
                             std::vector<PassBatch>& passes,
                             const std::vector<DrawPacket>& draws,
                             std::vector<DrawResources>& draw_res,
                             uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                             void* user,
                             std::vector<ComputeDispatchPacket>* computes = nullptr,
                             TranslateSpanFn translate_span = nullptr,
                             TranslateSpanWorkerFn translate_span_ts = nullptr,
                             GuestSnapDoneFn on_guest_snap_done = nullptr,
                             const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                             const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals = nullptr,
                             void (*publish_geometry)(void*) = nullptr,
                             struct ConstantPlan* constants = nullptr,
                             GuestSnapDoneFn on_post_snap_drain = nullptr,
                             GuestSnapDoneFn on_post_drain_ready = nullptr,
                             const std::vector<OcclusionQueryOp>* occ_queries = nullptr);

    // Compiles and resolves resources (UBOs, SSBOs, SampledImages, StorageImages) for KeplerCompute dispatches.
    void ResolveComputeDispatches(const uint8_t* fastmem_base,
                                  std::vector<ComputeDispatchPacket>& computes,
                                  uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                  void* user,
                                  bool* io_cb_open = nullptr,
                                  TranslateSpanFn translate_span = nullptr,
                                  bool defer_gw_sync = false,
                                  TranslateSpanWorkerFn translate_span_ts = nullptr,
                                  const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                                  const std::vector<PassBatch>* passes = nullptr);

    template <typename RangeT>
    static void CollectOverlappingSortedRanges(const std::vector<RangeT>& ranges,
                                               uint64_t min_g, uint64_t max_e,
                                               uint64_t gva, uint32_t min_bytes,
                                               std::vector<const RangeT*>& out) {
        out.clear();
        if (ranges.empty() || min_bytes == 0u) return;
        const uint64_t end = gva + min_bytes;
        if (end <= min_g || gva >= max_e) return;
        size_t lo = 0u, hi = ranges.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (ranges[mid].prefix_max_end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        for (size_t idx = lo; idx < ranges.size(); ++idx) {
            const auto& r = ranges[idx];
            if (r.gva >= end) break;
            if (r.end > gva && !r.xfb_only) {
                out.push_back(&r);
            }
        }
    }

private:
    using Worker = recorder::Worker;
    struct ResolveSurface;
    inline void EnsureTextureUpload(bool& cb_open);
    bool PromoteArrayTexture(const ResolveSurface& surface);
    bool PromoteMipTexture(const ResolveSurface& surface);
    bool PromoteCubeTexture(const ResolveSurface& surface);
    struct ResolveFrameState;
    inline void WaitTextureUploadOverflow();
    inline void FlushTextureUpload(bool& cb_open, bool allow_overlap = false);
    void PreSyncDrawResources(ResolveFrameState& frame);
    void ResolveSerialBindings(ResolveFrameState& frame);
    void RelocateDrawBindings(ResolveFrameState& frame);
    void ResolveDrawBuffers(ResolveFrameState& frame);
    void PrepareDrawReadbacks(ResolveFrameState& frame);
    void CompleteDrawSnapshot(ResolveFrameState& frame, uint64_t t_snap, uint64_t t_after_wake,
                              GuestSnapDoneFn on_post_snap_drain, GuestSnapDoneFn on_post_drain_ready);
    struct FrameCopyState;
    bool EmitFrameCopies(FrameCopyState& copies, uint32_t pass_limit, uint32_t compute_limit);
    void EmitFrameSplices(FrameCopyState& copies, uint32_t pass_limit, uint32_t compute_limit);
    bool EmitFrameFills(FrameCopyState& copies, uint32_t pass_limit, uint32_t cs_limit);
    bool EnqueueImageReadback(VkImage img, VkImageLayout& cur_layout,
                              VkImageSubresourceRange full_range, VkFormat vk_fmt,
                              uint32_t layer, bool is_3d,
                              int32_t sx0, int32_t sy0, uint32_t sw, uint32_t sh,
                              uint64_t dst_gva, int32_t dst_pitch, int32_t dx0, int32_t dy0,
                              bool already_transfer_src,
                              uint8_t bl_bh = 0u, bool bl_maxwell_gob = false,
                              bool gpu_rb_mark_only = false,
                              VkImageAspectFlags copy_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                              bool d24_from_f32 = false);
    struct FrameRecordState;
    inline void InitializeFrameRt(RtSlot& rt, bool opaque);
    void EmitFrameMidReadback(FrameRecordState& frame);
    void EmitFrameComputes(FrameRecordState& frame, uint32_t pass_limit);
    void RecordMeshPass(FrameRecordState& frame, uint32_t p, const PassBatch& pass, bool& any_mesh_pass_emitted);
    void WriteFrameSsbo(FrameRecordState& frame, uint8_t* dst, uint64_t va, uint64_t range);
    void ScanFrameImage(FrameRecordState& frame, bool is_compute, uint32_t idx, uint32_t sub_idx,
                         uint64_t surface_va, uint64_t sh0, uint64_t sh1,
                         VkImage img, VkImageLayout cur_layout, VkFormat fmt,
                         uint32_t w, uint32_t h, uint32_t d,
                         uint32_t mip, uint32_t layer, uint32_t total_mips, uint32_t total_layers,
                         bool is_3d, int32_t pool_slot = -1);
    struct FramePassState;
    void RecordGraphicsPasses(FrameRecordState& frame, const FramePassState& graphics);
    struct ComputeResolveState;
    struct ComputeWorkerBatch;
    struct ComputeBindingState;
    struct ComputeBindingPacket;
    inline void ApplyComputeWriter(ComputeResolveState& frame, PersistentSsboEntry& ge, uint32_t gidx, uint32_t cs_idx);
    inline int32_t MarkComputeWrite(ComputeResolveState& frame, uint64_t gva, uint32_t cs_idx, int32_t hint_idx);
    void ResolveComputeWorkers(ComputeResolveState& frame, ComputeWorkerBatch& batch);
    void ResolveComputeBindings(ComputeResolveState& frame, ComputeBindingState& bindings,
                                const ComputeBindingPacket& packet);
    void FlushPendingUpload();
    void RestoreUnsubmittedLayouts(const struct FrameLayoutSnapshot& snap);
    FrameTimings FinalizeAndSubmitFrame(struct FrameSubmitState& st);
    void DispatchWorkers(WorkerJobKind kind, uint32_t worker_count = kMaxWorkers);
    void DispatchCustomFor(uint32_t count, uint32_t worker_count, ParallelForFn fn, void* user);
    void BeginWorkerJob(WorkerJobKind kind, uint32_t worker_count);
    void JoinWorkerJob(uint32_t worker_count);
    void PrepareDeferredConstants(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources);
    void CopyDeferredConstants(uint32_t wid);
    void BeginBgSsboRefresh(const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user, uint32_t cur_frame,
                            const std::vector<DrawPacket>* chain_draws = nullptr,
                            std::vector<DrawResources>* chain_resources = nullptr,
                            struct ConstantPlan* chain_constants = nullptr);
    void JoinBgSsboRefresh();
    void RunWorkerBgRefreshSsbos(Worker& w);
    void CopyVertexTransfers();
    void RunWorkerCopyAndRefresh(Worker& w);
    void RunWorkerResolveTextures(Worker& w);
    bool CreateRenderTarget();
    bool EnsureRtSlotSize(uint32_t s, uint32_t w, uint32_t h,
                          VkFormat want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                          bool allow_pool_evict = true,
                          uint8_t want_samples = 1u);
    bool PrepareMipFeedback(const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws);
    size_t ReapCompletedSparse(bool include_ubo);
    bool EnsureDepthSlot(uint32_t s, uint32_t w, uint32_t h, uint32_t layers,
                         VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                         DepthReservation* reservation = nullptr,
                         uint8_t want_samples = 1u);
    VolumeTarget FindVolumeTarget(uint64_t va, const PassBatch& pass, uint32_t attachment) const;
    int FindOrAllocVolSlot(uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                           uint32_t tex_type, VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                           uint64_t stride = 0, uint32_t req_mips = 0u,
                           uint32_t z_block_depth = 0u);
    int CreateVolSlot(uint32_t s, uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                      uint32_t tex_type, VkFormat fmt, uint32_t req_mips = 0u,
                      uint32_t z_block_depth = 0u, uint64_t stride = 0ull);
    int CreateDepthArraySlot(uint32_t s, uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers,
                             uint32_t mips, uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    void DestroyVolSlot(uint32_t s);
    void DestroyDepthSlot(uint32_t s);
    void DestroyRtSlotImmediate(uint32_t s);
    void RetireRtSlot(uint32_t s, uint64_t retire_frame);
    void RetireDepthSlot(uint32_t s, uint64_t cur_frame);
    void RetireVolSlot(uint32_t s, uint64_t cur_frame);
    void SyncRtArenaMemoryAccount() const;
    bool AllocRtMemory(uint64_t size, uint64_t align, uint32_t mem_type,
                       VkDeviceMemory* out_mem, int32_t* out_arena_id,
                       uint64_t* out_arena_off, uint64_t* out_arena_sz,
                       bool persistent_hint = false);
    void FreeRtMemory(VkDeviceMemory mem, int32_t arena_id, uint64_t arena_off, uint64_t arena_sz);
    void ReapQuiescentRtArenaImages(uint64_t cur_rt_frame);
    uint64_t ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                                   bool is_written, uint64_t (*translate_va)(uint64_t, void*), void* user,
                                   uint32_t* out_sz, TranslateSpanFn translate_span = nullptr,
                                   bool defer_gw_sync = false, bool exact_size = false,
                                   bool is_xfb = false, bool explicit_nvn = false,
                                   bool mark_clamped_ro = false, uint32_t write_pass = 0u);
    void SyncLargeShadowSubRange(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                 const uint8_t* fastmem_base, uint64_t (*translate_va)(uint64_t, void*),
                                 void* user, TranslateSpanFn translate_span = nullptr,
                                 uint32_t cur_frame = 0u);
    bool EnsureLargeShadowRangeSafe(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                    uint32_t cur_frame, const uint8_t* fastmem_base,
                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                    TranslateSpanFn translate_span = nullptr);
    bool EnsureLargeShadowPageSafe(uint32_t eidx, uint32_t page_idx, uint32_t cur_frame,
                                   const uint8_t* fastmem_base,
                                   uint64_t (*translate_va)(uint64_t, void*), void* user,
                                   TranslateSpanFn translate_span = nullptr);
    bool EnsureMeshArena();
    bool CreateDepthTarget();
    bool EnsureDefaultDepthSize(uint32_t w, uint32_t h);
    bool CreatePipeline();
    void RecordSecondaryChunk(Worker& w, uint32_t ci, uint32_t& local_cb, uint32_t fslot, bool pool_ok,
                              const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws,
                              const DrawResources* res_base);
    void RecordPassDraws(VkCommandBuffer cb, const PassBatch& pass,
                         const DrawPacket* draws, const DrawResources* draw_res,
                         uint32_t draw_count, bool is_secondary, Worker* worker = nullptr,
                         uint32_t global_first_draw = 0,
                         const ChunkOccSubSpan* occ_subspans = nullptr,
                         uint32_t occ_subspan_cnt = 0);
    void WorkerLoop(Worker& w);
    static void* WorkerEntry(void* arg);
#ifndef MARIACHII_PUBLIC_BUILD
    void RetireNativeBurst();
    bool RecordNativeBurst(uint32_t request, VkImage image, bool valid);
    void FinishNativeBurst(bool ok, uint64_t frame_seq);
#endif
    inline size_t MeshCounterStride() const;
    inline size_t MeshCounterSlotBytes() const;
    static void AbsorbSsboShadowInto(PersistentSsboEntry& dst, uint64_t rel_off,
                                     const PersistentSsboEntry& src, const uint8_t* dst_pool_base);
    inline void RetireSsboVersion(PersistentSsboEntry& e);
    void EvictContainedRoSsbos(uint64_t gw_gva, uint32_t gw_sz, uint64_t gw_hva,
                               uint32_t cur_frame, uint32_t exclude_idx);
    void EvictStaleXfbSsbos(uint32_t cur_frame, const uint64_t* new_va, const uint64_t* new_end, size_t new_cnt);
    void RebuildSsboHash();
    uint32_t ComputeGeometricGwGrowSize(uint32_t eidx, uint32_t min_need, bool exact_size,
                                        TranslateSpanFn translate_span, void* user);
    bool GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                            const uint8_t* fastmem_base,
                            uint64_t (*translate_va)(uint64_t, void*), void* user,
                            TranslateSpanFn translate_span = nullptr);
    // Complete the child in its retired slice before overlaying the parent.
    // Its index can be reused immediately, but its slice lives past the drain.
    static inline void AdoptDeferredGwCopies(std::vector<DeferredGwGrowth>& growths,
                                             uint32_t child, uint32_t parent);
    static inline bool ApplyDeferredGwGrowthCopies(uint8_t* pool_base, size_t cap,
                                                   const std::vector<DeferredGwGrowth>& growths,
                                                   void (*flush_range)(size_t off, size_t len, void* u) = nullptr,
                                                   void* user = nullptr);
    static inline void ChainDeferredGwRelocation(std::vector<DeferredGwGrowth>& growths,
                                                 uint32_t entry_idx, size_t prev_off,
                                                 size_t next_off);
    void CommitDeferredGwGrowths();
    inline void AdvanceGwWrittenListEpoch();
    inline void ResetGwWrittenTracking();
    inline void MarkGwWrittenThisFrame(uint32_t gidx, uint32_t cur_frame, uint32_t write_pass = 0u);
    inline void MarkGwWrittenFromWorker(uint32_t wid, uint32_t gidx, uint32_t cur_frame, uint32_t write_pass = 0u);
    inline bool IsSsboWrittenAtOrBeforePass(uint32_t entry_idx, uint32_t cur_frame, uint32_t draw_pass) const;
    void ReapRetiredSsboSlices(uint32_t cur_frame);
    uint32_t EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down = false,
                              uint32_t min_ro_age = 4u, bool allow_gw_evict = true,
                              uint32_t max_gw_age_override = 0u);
    size_t SsboPhaseAlign() const {
        const uint64_t dev_align =
            (ctx_ != nullptr && ctx_->props.limits.minStorageBufferOffsetAlignment > 16ull)
                ? ctx_->props.limits.minStorageBufferOffsetAlignment
                : 16ull;
        return static_cast<size_t>(dev_align > 256ull ? 256ull : dev_align);
    }
    size_t SsboPhaseForGuestVa(uint64_t guest_va) const {
        const size_t align = SsboPhaseAlign();
        return static_cast<size_t>(guest_va & (align - 1u)) & ~size_t{3};
    }
    void FreeSsboSlice(size_t host_off, uint32_t pool_sz) {
        if (pool_sz == 0u) return;
        ssbo_alloc_.Free(host_off & ~size_t{255}, pool_sz);
    }
    bool AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                        uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                        bool top_down = false, uint64_t guest_va = 0ull);
    uint32_t AllocSsboEntrySlot(PersistentSsboEntry&& ne);
    void FinalizeOccQuerySlots();
    bool EmitOccQueryResultsCopy();
    void CommitPendingStorageWrites();
    void MarkRoSsboRangesDirty() { all_ro_ranges_dirty_ = true; }
    void RefreshAllRoRanges();
    void AddRoBloomPages(uint64_t first_page, uint64_t end);
    inline bool AllRoBloomMayOverlap(uint64_t gva, uint32_t sz) const;
    bool IsActiveXfbRangeCovered(uint64_t gva, uint32_t need_bytes, uint32_t reader_draw_idx) const;
    inline void MarkGpuWrittenDirty();
    void RefreshAllGwRanges();
    void ReplaceGwOwners(uint32_t owner, size_t removed, bool growing);
    void MarkComputeTexAliasRange(uint64_t gva, uint64_t sz,
                                  const uint8_t* fastmem_base = nullptr,
                                  uint64_t (*translate_va)(uint64_t, void*) = nullptr,
                                  void* user = nullptr);
    void EnqueueDeferredGpuOnlyReadbacks(uint32_t slot);
    static inline bool IsLazyGpuOnlyReadbackEligible(bool read_watcher_active,
                                                     bool allow_passive_ovl,
                                                     bool capture_active,
                                                     uint32_t sync_mode,
                                                     uint32_t readback_preempt,
                                                     const PersistentSsboEntry& e,
                                                     uint32_t cur_frame);
    void AddGwBloomPages(uint64_t first_page, uint64_t end);
    void InsertGwRangeIncremental(uint32_t gidx);
    bool ExpandStorageSpanFast(StorageSpan& span) const;
    inline bool AllGwBloomMayContainPoint(uint64_t gva) const;
    inline bool AllGwBloomMayOverlap(uint64_t gva, uint32_t sz) const;
    inline bool OverlapsAllGwRanges(uint64_t gva, uint32_t sz) const;
    // Lock-free O(log N) exact sub-mip RT matcher mirroring ResolveDrawTextures's match_2d_mip:
    // avoids false-positive serial fallback when an unrelated transient RT lies within [sub_start, sub_end).
    inline bool HasMatchingSubMipRt(uint64_t tex_gva, uint32_t width, uint32_t height,
                             uint32_t nmip, uint32_t bpp, const TegraMipLevelInfo* tmi,
                             VkFormat want_fmt, uint32_t tic_fmt) const;
    inline void BuildGpuCopyDstRanges(const std::vector<GpuCopyPacket>* copies, uint64_t seq);
    inline bool OverlapsGpuCopyDstFast(uint64_t gva, uint32_t sz) const;
    void SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                             uint64_t (*translate_va)(uint64_t, void*), void* user,
                             TranslateSpanFn translate_span = nullptr);
    void PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      TranslateSpanFn translate_span = nullptr,
                                      TranslateSpanWorkerFn translate_span_ts = nullptr);
    void RefreshGpuWrittenRanges();
    inline const GpuSsboRange* FindCoveringGpuWrittenRange(uint64_t gva, uint32_t min_bytes = 1u) const;
    inline void CollectOverlappingGpuWrittenRanges(uint64_t gva, uint32_t min_bytes,
                                            std::vector<const GpuSsboRange*>& out) const;
    inline void BumpSsboGwAddEpoch(uint64_t gva, uint64_t end);
    inline bool OverlapsRecentGwOrAll(uint32_t prev_ep, uint64_t gva, uint32_t sz);
    inline uint32_t NextSsboEntryGen();
    void EnsurePresentThreadStarted();
    void StopPresentThread();
    bool EnqueueAsyncPresent(uint32_t swap_idx, VkSemaphore wait_sem, uint64_t pace_tick,
                             uint64_t pres_seq, bool guest_picture);
    static void* PresentThreadEntry(void* arg);
    void PresentThreadLoop();
    void ResetSsboPoolSafe(const uint8_t* fastmem_base,
                           uint64_t (*translate_va)(uint64_t, void*), void* user);
    void PurgeSsboPoolForSceneTransition(const uint8_t* fastmem_base,
                                         uint64_t (*translate_va)(uint64_t, void*), void* user);
    void DestroySwizzledViewTable(SwizzledViewTable*& tbl);
    void DestroyVolSubSliceTable(VolSubSliceTable*& tbl);
    const CachedTexture* GetOrCreateVolSubSliceView(VolSlot& vl, uint32_t layer,
                                                    uint32_t base_mip, uint32_t mip_count,
                                                    bool as_2d_array);
    void DestroyRetiredRt(RetiredRtImg& rr);
    void DestroyRetiredDepth(RetiredDepthImg& rd);
    void DestroyRetiredVol(RetiredVolImg& rv);
    void ReapAllRetiredDepths();
    void ReapAllRetiredVols();
    inline bool IsFeedbackOscCsVa(uint64_t cs_va, uint32_t sz = 0u) const;
    inline bool RevokeFeedbackOscCsVa(uint64_t cs_va, uint32_t sz = 0u);
#ifndef MARIACHII_PUBLIC_BUILD
    bool EnsureSimGpuBuffer();
    void DestroySimGpuBuffer();
    void RecordSimGpuBallastCopies(VkCommandBuffer cb, uint32_t copies, uint32_t copy_offset,
                                   uint32_t q_beg, uint32_t q_end, uint32_t slot);
    uint32_t RecordSimGpuBallastFraction(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                         double cut_frac, bool is_pre_cut, uint32_t* out_total_copies,
                                         uint8_t cut_kind = 0u);
    void RecordSimGpuBallastRemainder(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                      uint32_t total_copies, uint32_t post_copies);
    void RecordSimGpuBallast(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct);
    void UpdateSimGpuBallastFromSlot(uint32_t slot, uint64_t ts_frame_start);
#endif
    inline bool IsFallbackTexturePtr(const CachedTexture* t) const noexcept;
    inline VkImageView FallbackViewForTexType(uint8_t tex_type, const CachedTexture* tex) const noexcept;
    void CopyFeedbackMip(VolSlot& chain, uint32_t mip, RtSlot& temp, bool publish, uint32_t layer = 0u);
    static inline void BloomInsert(uint64_t bloom[kSurfBloomWords], uint64_t va);
    static inline bool BloomMayContain(const uint64_t bloom[kSurfBloomWords], uint64_t va);
    int EnsureGpuDepthArraySlot(uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers, uint32_t mips,
                                uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    VkImageView GetDepthLayerMipView(DepthSlot& dl, uint32_t layer, uint32_t mip);
    uint32_t AcquireDepthSlot();
    void DestroyRtCropSlot(uint32_t s);
    const CachedTexture* TryResolveRtSubCropTexture(uint32_t rt_slot, uint32_t tic_w, uint32_t tic_h,
                                                    SurfaceViewVariant view_var, uint32_t swizzle_bits,
                                                    uint32_t tic_fmt, bool want_array_view,
                                                    uint64_t cur_frame, uint32_t cur_pass_idx,
                                                    const std::vector<PassBatch>* passes);
    void FlushPendingRtCropCopies(VkCommandBuffer cb, uint32_t pass_limit);
    void DestroyBcReinterpSlot(uint32_t s);
    bool HasGpuBakedBcCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                uint32_t tic_fmt, uint32_t tex_type) const;
    const CachedTexture* TryResolveGpuBakedBcTexture(uint64_t tex_gva, uint32_t width, uint32_t height,
                                                     uint32_t tic_fmt, uint32_t comp_type, bool srgb,
                                                     uint32_t swizzle_bits, uint32_t tex_type,
                                                     uint32_t bh_gobs, uint32_t tws, uint32_t max_mip,
                                                     uint64_t cur_frame, uint32_t cur_pass_idx);
    void FlushPendingBcCopies(VkCommandBuffer cb, uint32_t pass_limit);
    bool Has2DArrayPromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height, uint32_t depth,
                                  const uint32_t tic[8], VkFormat want_vk_fmt, uint32_t tic_fmt, bool srgb) const;
    bool HasCubePromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height, uint32_t depth,
                               uint32_t tex_type, const uint32_t tic[8], VkFormat want_vk_fmt,
                               uint32_t tic_fmt) const;
    inline VkImage ViewOwner(const SurfaceMatch& m) const;
    inline void RebuildImageRegistry();
    const CachedTexture* ResolveSingleCubeMip(const uint32_t* tic, uint64_t frame, int16_t* out_slot = nullptr,
                                              bool allow_create = true, bool* out_need_serial = nullptr,
                                              uint64_t cpu_va_hint = 0ull);
    const CachedTexture* GetRtSwizzledView(RtSlot& r, SurfaceViewVariant variant, uint32_t swizzle_bits,
                                           uint32_t tic_fmt, bool allow_create, uint64_t override_gpu_va = 0ull,
                                           bool want_2d_array = false);
    const CachedTexture* GetDepthSwizzledView(DepthSlot& d, bool want_array, uint32_t swizzle_bits,
                                              uint32_t tic_fmt, uint32_t comp_type, bool allow_create,
                                              uint64_t override_gpu_va = 0ull);
    const CachedTexture* GetVolSwizzledView(VolSlot& v, SurfaceViewVariant variant, uint32_t sub_mip,
                                            bool mip_hi, uint32_t swizzle_bits, uint32_t tic_fmt,
                                            bool allow_create, VkFormat alias_fmt = VK_FORMAT_UNDEFINED,
                                            uint32_t tic_base_mip = 0u, uint32_t tic_mip_count = 0u,
                                            bool for_storage = false);
    const CachedTexture* ResolveRegistryMatchSwizzled(const SurfaceMatch& m, uint32_t swizzle_bits,
                                                      uint32_t tic_fmt, uint32_t comp_type,
                                                      uint64_t cur_frame, bool allow_create,
                                                      bool want_2d_array = false, uint32_t draw_pass = UINT32_MAX,
                                                      VkFormat want_vk_fmt = VK_FORMAT_UNDEFINED,
                                                      uint32_t tic_base_mip = 0u, uint32_t tic_mip_count = 0u);
    inline const CachedTexture* ResolveRegistryMatch(const SurfaceMatch& m, uint64_t cur_frame);
    static void* AsyncCompileWorkerEntry(void* arg);
    void AsyncCompileWorkerLoop(uint32_t worker_id);
    void CompileQueuedPipeline(const AsyncCompileJob& job, shader::WorkerIrScratch* ir_scratch = nullptr);
    static void* BgAcoWorkerEntry(void* arg);
    void BgAcoWorkerLoop(uint32_t worker_id);
    void EnsureBgAcoWorkersStarted();
    void StopBgAcoWorkers();
    void EnqueueTier1Upgrade(shader::PipelineCache::PendingAcoJob&& job);
    uint64_t SeparateColdBuildsFromUploads();
    void FinishRequiredBuilds();
    static inline uint64_t HashComputePipeKey(uint64_t cs_va, uint64_t wg_key, uint32_t shared_mem);
    static inline uint64_t ComputeIndexedVbBytesFromRing(const DrawPacket& d, const DrawResources& dr,
                                                         const DrawRenderState& /*st*/, uint32_t stride,
                                                         uint64_t vb_bias_b, const uint8_t* ib_base,
                                                         uint64_t ib_cap, bool* out_exact = nullptr);
    inline uint64_t ComputeIndexedVbBytes(const DrawPacket& d, const DrawResources& dr,
                                          const DrawRenderState& st, uint32_t stride,
                                          uint64_t vb_bias_b, bool* out_exact = nullptr) const;
    inline bool WasCpuRangeDirtySince(uint64_t cpu_va, uint64_t sz, uint32_t since_frame) const;
    inline bool WasGvaRangeDirtySince(
        uint64_t gva, uint64_t sz, uint32_t since_frame,
        uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
        uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user) const;
    inline bool WasGvaRangeDirtySinceWorker(
        uint64_t gva, uint64_t sz, uint32_t since_frame,
        TranslateSpanWorkerFn translate_span_ts, uint32_t wid, void* user) const;
    void SnapshotAndPromoteDirtyPages();
    inline bool IsDirtySlotRaw(uint32_t slot) const;
    inline bool IsDirtySlotCurOnly(uint32_t slot) const;
    inline bool IsCpuDirtySlotRaw(uint32_t slot) const;
    inline bool IsCpuDirtySlotCurOnly(uint32_t slot) const;
    inline bool IsCpuDirtyPageCurFrame(uint64_t cpu_va) const;
    inline bool IsCpuDirtyPage(uint64_t cpu_va) const;
    inline bool IsDirtyPageCurFrame(uint64_t cpu_va) const;
    inline bool IsDirtyPage(uint64_t cpu_va) const;
    void FinishDirtyPageSnapshot();
    void ScrubRetiredDirtyRingTable();
    inline const CsArrayElem* FindCsArrayElems(uint32_t ci, uint32_t bi, uint32_t* out_extra = nullptr) const;
    inline const DrawBoundSlot* DrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr) const;
    inline DrawBoundSlot* MutableDrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr);
    inline void StageSsboDelta(uint32_t wid, size_t host_off, const uint8_t* src, uint32_t sz);
    inline void ClearStagedSsboDeltas();
    inline void FreeStagedSsboDeltas();
    void WakeWorkers();
    bool CreateBindlessHeapLayouts();
    bool EnsureBindlessTicHeapInit(VkCommandBuffer (*ensure_cb)(void*), void* cb_user);
    void DestroyBindlessHeap();
    void ResetBindlessHeapState();
    void FlushBindlessDescSlot(uint32_t slot);
    bool ResolveBindlessCbufTableSpan(uint64_t tbl_gva, uint64_t tbl_sz_hint,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span,
                                      uint64_t (*translate_va)(uint64_t, void*),
                                      TranslateSpanWorkerFn translate_span_ts,
                                      uint32_t wid, void* user,
                                      uint64_t* out_base, uint32_t* out_size,
                                      uint32_t* out_tbl_size = nullptr);
    void SyncBindlessTicTscHeap(uint64_t tic_pool_va, uint64_t tsc_pool_va,
                                const uint8_t* fastmem_base, TranslateSpanFn translate_span,
                                uint64_t (*translate_va)(uint64_t, void*), void* user,
                                VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*),
                                void* cb_user, uint64_t cur_rt_frame,
                                const BindlessDemand* demand = nullptr,
                                bool is_maxwell_gob = false);
    bool CollectReadOnlyTics(uint64_t addr, uint64_t bytes);
};

} // namespace mariachii::gpu

#include "gpu/recorder_access_inl.h"
#include "gpu/recorder_tracking_inl.h"

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include "gpu/recorder_worker.h"
#include "gpu/bindless_demand.h"
#include "cpu/cpu_state.h"
#include "gpu/worker_completion.h"
#include "gpu/pending_views.h"
#include "gpu/storage_span.h"
#include "gpu/capture_reads.h"
#include "gpu/texture_cache.h"
#include "gpu/debug_server.h"
#include "gpu/ubo_ring.h"
#include "platform/hot_config.h"
#include "platform/ps5/video_out.h"
#include "shader/pipeline_cache.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <pthread.h>

namespace mariachii::ui {
class PerfOverlay;
struct GameBackdrop;
}

namespace mariachii::gpu::recorder {

// A negative filter for the immutable alias snapshot. A wide min/max range
// between distant mappings can cover almost every buffer in a frame.
struct FrameAliasCoverage {
    static constexpr uint64_t kLimit = 1ull << 38;
    static constexpr unsigned kShift = 22; // 4 MiB per bit, 8 KiB for the guest VA space
    uint64_t bits[kLimit >> (kShift + 6)]{};

    void Include(uint64_t start, uint64_t size) {
        if (start >= kLimit || !size) return;
        const auto end = start + std::min(size, kLimit - start) - 1;
        for (auto i = start >> kShift; i <= (end >> kShift); ++i)
            bits[i >> 6] |= 1ull << (i & 63u);
    }

    bool MayOverlap(uint64_t start, uint64_t last) const {
        const auto a = start >> kShift, b = last >> kShift;
        if (last >= kLimit || last < start || (a >> 6) != (b >> 6)) return true;
        const auto mask = (UINT64_MAX << (a & 63u)) & (UINT64_MAX >> (63u - (b & 63u)));
        return (bits[a >> 6] & mask) != 0;
    }
};

class WorkerTransfers {
protected:
    Worker workers_[kMaxWorkers]{};

    // Per-frame parallel job state (lock-free work stealing over passes, cbufs, VBs, SSBOs, and textures)
    struct PendingVtxCopy {
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        uint32_t sz = 0;
    };
    std::vector<PendingVtxCopy> pending_vtx_copies_;
    struct DeferredCbufCopy {
        uint64_t gva = 0;
        uint32_t sz = 0;
        uint8_t* dst = nullptr;
        uint64_t host_va = 0;
    };
    std::vector<DeferredCbufCopy> deferred_cbufs_;
    std::vector<uint32_t> ssbo_refresh_indices_;
    struct PtrListFillBatch {
        uint32_t pass_index = 0;
        uint32_t before_cs_index = UINT32_MAX;
        uint32_t first_region = 0;
        uint32_t region_count = 0;
        bool src_in_ssbo = false;
    };
    std::vector<PtrListFillBatch> ptr_list_fills_;
    std::vector<VkBufferCopy> ptr_list_copy_regions_;

    static constexpr uint32_t kMaxLargeSsbos = 32;
    uint32_t large_ssbo_indices_[kMaxLargeSsbos]{};
    uint32_t large_ssbo_count_ = 0;
    std::atomic<uint32_t> large_ssbo_changed_[kMaxLargeSsbos]{};
    struct LargeSsboSlice {
        uint32_t li = 0;
        uint32_t q0 = 0;
        uint32_t q1 = 0;
    };
    std::vector<LargeSsboSlice> large_ssbo_slices_;
    std::atomic<uint32_t> next_large_ssbo_slice_{0};
    bool bg_prev_slot_idle_ = false;
    std::vector<uint32_t> dma_rb_guest_tmp_;
    std::atomic<uint32_t> large_copy_done_{0};
    struct HwAliasRange {
        uint64_t dst = 0;
        uint64_t src = 0;
        uint64_t size = 0;
    };
    uint8_t* guest_dirty_pages_ = nullptr;
    uint8_t* dirty_ring_[4]{};
    bool use_dirty_ring_ = false;
    bool scrub_retired_dirty_ = true;
    bool dirty_snapshot_active_ = false;
    std::atomic<uint32_t> cur_dirty_ring_idx_{0u};
    std::atomic<uint32_t> slot_dirty_ring_idx_[kFramesInFlight]{{UINT32_MAX}, {UINT32_MAX}};
    const uint8_t* dp_cur_ = nullptr;
    const uint8_t* dp_prev_ = nullptr;
    uint8_t* dp_scrub_ = nullptr;
    static constexpr size_t kUnitDirtyFrameEntries = cpu::kDirtyPageEntries >> 2; // 524,288 x 64 KiB = 2 MiB
    std::vector<uint32_t> unit_dirty_frame_;
    std::mutex hw_alias_mtx_;
    std::vector<HwAliasRange> hw_aliases_;
    std::vector<HwAliasRange> frame_hw_aliases_;
    uint64_t frame_hw_alias_min_ = UINT64_MAX;
    uint64_t frame_hw_alias_max_ = 0;
    FrameAliasCoverage frame_alias_coverage_;
    bool MayHaveFrameAlias(uint64_t start, uint64_t last) const {
        return start < frame_hw_alias_max_ && last >= frame_hw_alias_min_ &&
               frame_alias_coverage_.MayOverlap(start, last);
    }
    std::vector<uint32_t> worker_promoted_pages_[kMaxWorkers];
    static constexpr uint32_t kMaxDirtyPitchJobs = 16;
    TextureCache::ActiveDirtyPitchJob dirty_pitch_jobs_[kMaxDirtyPitchJobs]{};
    uint32_t dirty_pitch_count_ = 0;
    std::atomic<uint32_t> dirty_pitch_min_y_[kMaxDirtyPitchJobs]{};
    std::atomic<uint32_t> dirty_pitch_max_y_[kMaxDirtyPitchJobs]{};
    std::vector<uint8_t> tex_needs_serial_;
    SnapshotDrawReads snapshot_draw_reads_;
    bool worker_needs_bindings_[kMaxWorkers]{};
    std::atomic<uint8_t> frame_has_quad_draws_{0u};
    std::atomic<uint8_t> frame_has_gfx_bda_span_table_{0u};
    std::vector<BdaSpanEntry> bda_raw_spans_;
    std::vector<BdaSpanEntry> bda_merged_spans_;
    std::vector<BdaSpanEntry> bda_gw_base_spans_;
    std::vector<BdaSpanEntry> bda_extra_spans_;
    std::vector<BdaSpanEntry> bda_extra_merged_;
    uint32_t bda_gw_base_pool_ep_ = 0u;
    uint64_t bda_gw_base_gen_ = 0ull;
    size_t bda_gw_base_count_ = 0u;
    bool bda_gw_base_dirty_ = true;
    struct BdaSeenCbSlot { const DrawCbufBlock* ptr; uint32_t epoch; uint32_t pad; };
    static constexpr uint32_t kBdaSeenCbSlots = 16384u;
    static constexpr uint32_t kBdaSpanDedupSlots = 8192u;
    std::unique_ptr<BdaSeenCbSlot[]> bda_seen_cb_tab_;
    std::unique_ptr<BdaSpanDedupSlot[]> bda_span_dedup_tab_;
    uint32_t bda_dedup_epoch_ = 1u;
    std::vector<const DrawCbufBlock*> bda_seen_cb_;
    BdaMergeScratch bda_merge_scratch_;
    std::vector<uint32_t> worker_bda_span_draws_[kMaxWorkers];
    std::vector<uint32_t> serial_bda_span_draws_;
};

class WorkerState {
protected:
    static constexpr uint8_t kPendingViewLane = 16u;
    PendingViews<2048> pending_views_[kMaxWorkers];
    std::vector<DrawBoundSlot> draw_bound_arena_;
    std::vector<uint32_t> draw_bound_off_;
    std::vector<uint16_t> draw_bound_cnt_;
    struct CsArrayElem {
        const void* tex = nullptr;
        uint64_t sampler = 0;
        int16_t rt_slot = -1;
        int16_t vol_slot = -1;
    };
    struct CsArraySpan {
        uint32_t ci = 0;
        uint16_t bi = 0;
        uint16_t extra_count = 0; // elements 1..count-1
        uint32_t offset = 0;
    };
    std::vector<CsArrayElem> cs_array_elems_;
    std::vector<CsArraySpan> cs_array_spans_;
    struct SharedDefCbSlot {
        std::atomic<uint32_t> state{0}; // (epoch << 2) | {0=empty, 1=copying, 2=ready}
        uint32_t sz = 0;
        uint64_t gva = 0;
        uint64_t host_va = 0;
    };
    static constexpr uint32_t kSharedDefCbSlots = 16384u;
    SharedDefCbSlot shared_def_cb_[kSharedDefCbSlots]{};
    uint32_t shared_def_cb_epoch_ = 0;
    struct ConstantPlan* job_constant_plan_ = nullptr;
    hot::HotConfig frame_hot_cfg_{hot::kDefaultHotConfig};
    struct StagedSsboDelta {
        size_t host_off = 0;
        uint32_t size = 0;
        uint32_t data_off = 0;
    };
    struct WorkerSsboScratch {
        StagedSsboDelta* entries = nullptr;
        uint32_t entry_count = 0;
        uint32_t entry_cap = 0;
        uint8_t* bytes = nullptr;
        size_t byte_count = 0;
        size_t byte_cap = 0;
        uint32_t low_usage_frames = 0;
    };
    WorkerSsboScratch worker_ssbo_scratch_[kMaxWorkers]{};
    bool job_parallel_def_cb_ = false;
    bool constant_snapshot_active_ = false;
    bool bg_ssbo_refresh_active_ = false;
    bool bg_chain_constants_ = false;
    WorkerCompletion bg_ssbo_workers_done_;
    struct RbChunk {
        uint32_t entry_idx = 0;
        uint32_t rb_pos = 0;
        uint32_t word_off = 0;
        uint32_t word_cnt = 0;
        uint32_t hash_job_idx = UINT32_MAX;
        uint32_t edited_pages = 0; // relative CPU dirty pages, or guest 4 KiB fragments for split writers
        size_t host_off = 0;
    };
    static_assert(sizeof(RbChunk) <= 32);
    std::vector<RbChunk> rb_chunks_;
    static constexpr uint32_t kMaxIndirectDraws = 32768u; // Stage1FrontEnd draw limit
    uint32_t indirect_draw_buf_[kMaxIndirectDraws]{};
    std::atomic<uint32_t> indirect_draw_count_{0};
    std::atomic<uint32_t> job_def_cb_cnt_{0};
    const uint8_t* job_fastmem_ = nullptr;
    TranslateSpanWorkerFn job_translate_span_ts_ = nullptr;
    void* job_translate_user_ = nullptr;
    uint32_t job_cur_frame_ = 0;
    const std::vector<GpuCopyPacket>* job_gpu_copies_ = nullptr;
    bool job_allow_ephemeral_ro_ssbo_ = false;
    std::vector<DrawResources>* cur_draw_res_mut_ = nullptr;
    std::atomic<uint32_t> next_vtx_cp_{0};
    std::atomic<uint32_t> next_def_cb_{0};
    std::atomic<uint32_t> next_ssbo_ref_{0};
    std::atomic<uint32_t> next_tex_draw_{0};
    std::atomic<uint64_t> job_ssbo_copy_bytes_{0};
    std::atomic<uint64_t> job_ssbo_skip_bytes_{0};
    bool job_prof_tex_ = false;
    uint64_t job_prof_w0_ns_[6]{}; // t0, after_vtx, after_dcb, after_ro, after_lrg, after_dp
    uint64_t job_prof_par_w0_ns_[5]{}; // copy, gw, bset, ssbo, tex
    std::atomic<uint32_t> job_prof_ser_reasons_[8]{};
    std::atomic<uint32_t> job_kind_{0};
    ParallelForFn pfor_fn_ = nullptr;
    void* pfor_user_ = nullptr;
    uint32_t pfor_count_ = 0;

    const std::vector<PassBatch>* cur_passes_ = nullptr;
    const std::vector<DrawPacket>* cur_draws_ = nullptr;
    const std::vector<DrawResources>* cur_draw_res_ = nullptr;
    struct PassDrawChunk {
        uint16_t pass_idx = 0;
        uint32_t first_draw = 0;
        uint32_t draw_count = 0;
        uint8_t depth_ro = 0;
    };
    PassDrawChunk pass_chunks_[kMaxSecChunksPerFrame]{};
    uint32_t pass_chunk_count_ = 0;
    uint16_t pass_chunk_first_[kMaxPassesPerFrame]{};
    uint16_t pass_chunk_len_[kMaxPassesPerFrame]{};
    struct PassInhInfo {
        VkFormat color_fmts[8]{};
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkFormat stencil_fmt = VK_FORMAT_UNDEFINED;
        uint8_t att_cnt = 0;
        uint8_t int_rt_mask = 0;
    };
    PassInhInfo pass_inh_info_[kMaxPassesPerFrame]{};
    uint8_t pass_inline_primary_[kMaxPassesPerFrame]{};
    bool defer_post_submit_maint_ = false;
    bool post_maint_pending_ = false;
    uint64_t post_maint_rt_frame_ = 0;
    uint32_t post_maint_frame32_ = 0;
    struct CsCisCacheSlot {
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        uint32_t epoch = 0u;
        uint8_t is_general = 0u;
        uint8_t bytes[128]{};
    };
    CsCisCacheSlot cs_cis_cache_[512]{};
    std::atomic<uint8_t> pass_chunk_ready_[kMaxSecChunksPerFrame]{};
    std::vector<uint64_t> mesh_args_off_; // byte offset inside mesh_arena_ for task+mesh DrawIndirect (UINT64_MAX if none)
    struct DrawXfbResolved {
        uint64_t host_off[4]{};
        uint32_t size[4]{};
        uint8_t mask = 0;
    };
    std::vector<DrawXfbResolved> draw_xfb_res_; // empty unless frame has XFB draws
    VkCommandBuffer pass_sec_cbs_[kMaxSecChunksPerFrame]{};
    std::vector<std::pair<uint64_t, uint64_t>> native_order_ranges_;
    std::atomic<uint32_t> next_pass_{0};
    std::atomic<uint32_t> active_workers_{0};
    std::atomic<uint32_t> worker_pool_busy_{0};
    std::vector<uint32_t> vol_cube_slots_;
    std::atomic<uint64_t> job_epoch_{0};
    WorkerCompletion completed_workers_;
    SnapshotSpinWindow snap_window_;
    std::atomic<uint32_t> workers_sleeping_{0};
    std::atomic<bool> stop_workers_{false};
    pthread_mutex_t worker_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    ui::PerfOverlay* perf_overlay_ = nullptr;
#ifndef MARIACHII_HOST_BUILD
    struct PausedSurface {
        int slot = -1;
        VkImage image = VK_NULL_HANDLE;
        uint64_t va = 0, rendered = 0;
        uint32_t w = 0, h = 0;
        bool flip = false;
        uint64_t present_seq = 0;
    } keyboard_surface_;
#endif
    DebugControlState* dbg_state_ = nullptr;
    // pass_image with VA = UINT64_MAX: every 2D colour target and compute-written 2D image of the frame, in
    // order, inside the readback buffer.
    struct PassImageEntry {
        uint32_t pass = 0, rt = 0, width = 0, height = 0; // compute: dispatch index and binding
        VkFormat format = VK_FORMAT_UNDEFINED;
        bool compute = false;
        uint64_t va = 0, offset = 0, bytes = 0;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t layer = 0, mip = 0;
#ifdef MARIACHII_HOST_BUILD
        uint32_t after_draws = 0;
#endif
    };
    std::vector<PassImageEntry> all_pass_images_;
    CaptureReads* capture_reads_ = nullptr;
    std::vector<struct MframeProbe>* frame_probes_ = nullptr;
    bool force_pass_dump_ = false;
    bool force_readback_ = false;
    pthread_cond_t worker_cv_ = PTHREAD_COND_INITIALIZER;

    VkDescriptorSetLayout empty_set_dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_heap_dsl_ = VK_NULL_HANDLE;
    DeviceBumpBuffer bindless_desc_buf_{};
    VkDeviceSize bindless_desc_size_ = 0;
    VkDeviceSize bindless_desc_stride_ = 0;
    VkDeviceSize bindless_b_off_[6]{};
    bool bindless_heap_ready_ = false;
    bool bindless_slot_init_[kFramesInFlight]{false, false};
    bool bindless_slot_dirty_[kFramesInFlight]{false, false};
    bool bindless_slot_full_dirty_[kFramesInFlight]{false, false};
    VkImage dummy_1d_img_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_1d_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_1d_view_ = VK_NULL_HANDLE;
    VkImageView dummy_1d_array_view_ = VK_NULL_HANDLE;
    VkImage bindless_dummy_cube_img_ = VK_NULL_HANDLE;
    VkDeviceMemory bindless_dummy_cube_mem_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_cube_view_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_cube_array_view_ = VK_NULL_HANDLE;
    VkImage bindless_dummy_3d_img_ = VK_NULL_HANDLE;
    VkDeviceMemory bindless_dummy_3d_mem_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_3d_view_ = VK_NULL_HANDLE;
    uint8_t bindless_dummy_desc_[6][64]{};
    uint64_t bindless_last_tic_pool_ = 0;
    uint64_t bindless_last_tsc_pool_ = 0;
    bool seen_maxwell_bindless_ = false;
    bool bindless_last_maxwell_gob_ = false;
    uint32_t bindless_tex_gen_ = 0;
    uint32_t bindless_tex_evict_epoch_ = 0;
    uint64_t bindless_tex_inval_seq_ = 0;
    uint64_t bindless_rt_epoch_ = 0;
    uint32_t bindless_touch_cursor_ = 0;
    uint32_t bindless_retry_cursor_ = 0;
    BindlessDemand bindless_demand_;
    bool bindless_was_sparse_ = false;
    bool replay_has_texture_history_ = false;
    bool bindless_tic_full_seeded_ = false;
    bool bindless_tsc_seeded_ = false;
    uint64_t bindless_tic_map_epoch_ = 0;
    uint64_t bindless_tsc_map_epoch_ = 0;
    std::vector<uint32_t> bindless_tic_shadow_;
    std::vector<uint8_t> bindless_tic_active_mask_;
    std::vector<VkImageView> bindless_tic_bound_view_;
    std::vector<uint32_t> bindless_active_tics_;
    std::vector<uint32_t> bindless_tsc_shadow_;
    struct BindlessDirtyMask {
        static constexpr uint32_t kImgBindings = 5u; // bindings 0..3 -> 0..3, binding 5 (CubeArray) -> 4
        static constexpr uint32_t kImgWords = kBindlessTicSlots / 64u;
        static constexpr uint32_t kSmpWords = kBindlessTscSlots / 64u;
        uint64_t img[kImgBindings][kImgWords]{};
        uint64_t smp[kSmpWords]{};
        uint32_t count = 0u;
        bool any_img[kImgBindings]{false, false, false, false, false};
        bool any_smp = false;
        void Clear() {
            if (count == 0u) return;
            for (uint32_t b = 0u; b < kImgBindings; ++b) {
                if (any_img[b]) {
                    std::memset(img[b], 0, sizeof(img[b]));
                    any_img[b] = false;
                }
            }
            if (any_smp) {
                std::memset(smp, 0, sizeof(smp));
                any_smp = false;
            }
            count = 0u;
        }
        bool Set(uint8_t b, uint32_t idx) {
            if (b != 4u) {
                const uint8_t ib = (b < 4u) ? b : (b == 5u ? 4u : 0xFFu);
                if (ib >= kImgBindings || idx >= kBindlessTicSlots) return false;
                const uint32_t w = idx >> 6;
                const uint64_t bit = 1ull << (idx & 63u);
                if ((img[ib][w] & bit) != 0ull) return false;
                img[ib][w] |= bit;
                any_img[ib] = true;
                ++count;
                return true;
            }
            if (idx >= kBindlessTscSlots) return false;
            const uint32_t w = idx >> 6;
            const uint64_t bit = 1ull << (idx & 63u);
            if ((smp[w] & bit) != 0ull) return false;
            smp[w] |= bit;
            any_smp = true;
            ++count;
            return true;
        }
        bool Empty() const { return count == 0u; }
    };
    std::unique_ptr<BindlessDirtyMask> bindless_pending_sync_[kFramesInFlight];
    std::unique_ptr<BindlessDirtyMask> bindless_flush_mask_[kFramesInFlight];
    struct BindlessTableSpanEntry {
        uint64_t tbl_gva = 0;
        uint64_t heap_base = 0;
        uint32_t heap_size = 0;
        uint32_t tbl_size = 0;
        uint32_t frame = 0;
    };
    static constexpr uint32_t kMaxBindlessTableCache = 32u;
    BindlessTableSpanEntry bindless_table_cache_[kMaxBindlessTableCache]{};
    uint32_t bindless_table_cache_cnt_ = 0u;
    mutable std::mutex bindless_table_mtx_;
    std::vector<uint64_t> draw_bindless_table_bases_;
    std::vector<uint64_t> comp_bindless_table_bases_;

    bool open_source_driver_ = false;
    bool initialized_ = false;
};

} // namespace mariachii::gpu::recorder

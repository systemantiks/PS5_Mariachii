// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include "gpu/image_history.h"
#include "shader/pipeline_cache.h"
#include "gpu/arena_allocator.h"
#include "gpu/texture_cache.h"
#include "gpu/image_registry.h"
#include "gpu/pipeline_index.h"
#include "gpu/tegra_regs.h"
#include "gpu/attachment.hpp"
#include "gpu/ubo_ring.h"
#include <algorithm>
#include <atomic>
#include <memory>

namespace mariachii::gpu::recorder {

class ImagePools {
protected:
    static constexpr uint32_t kRtArenaBudget = 16;
    static constexpr uint32_t kMaxRtArenas = 2 * kRtArenaBudget; // Smaller overflow arenas under fragmentation.
#ifdef MARIACHII_HOST_BUILD
    static constexpr uint64_t kRtArenaBytes = 64ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 320ull * 1024 * 1024;
#else
    static constexpr uint64_t kRtArenaBytes = 128ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 576ull * 1024 * 1024;
#endif
    struct RtMemArena {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t mem_type = UINT32_MAX;
        FreeListAllocator alloc{};
        uint32_t large_count = 0;
        uint64_t empty_since_frame = 0;
    };
    RtMemArena rt_arenas_[kMaxRtArenas]{};
    uint32_t rt_arena_count_ = 0;
    struct ResolveTiming {
        uint64_t constants, compute, parallel, serial, relocation, snapshot, moved;
        uint32_t serial_draws, view_draws, view_requests, view_fallbacks;
        uint64_t upload_compile_ns, compute_verify_ns;
    };
    struct StorageTiming {
        uint64_t rebuilds{}, rebuild_ns{}, inserts{}, shifted_bytes{}, insert_ns{};
        uint64_t active_ns{}, hash_ns{}, growths{}, grows_ns{}, probes{}, probe_spans{};
        uint64_t allocated{}, persistent{}, active{}, presync_ns{}, copy_ns{};
        uint64_t versions_ns{}, version_writes{}, untracked_writes{};
    };
    ResolveTiming resolve_timing_{};
    StorageTiming storage_timing_{};
    uint64_t ssbo_copy_bytes_ = 0;
    uint64_t ssbo_skip_bytes_ = 0;

public:
    static constexpr uint32_t kMaxSwizzledViews = 16u;
    struct SwizzledViewEntry {
        uint64_t key = 0;
        VkImageView view = VK_NULL_HANDLE;
        CachedTexture tex{};
    };
    struct SwizzledViewTable {
        SwizzledViewEntry entries[kMaxSwizzledViews]{};
        uint32_t count = 0;
    };

protected:
    struct VolSubSliceTable {
        std::deque<SwizzledViewEntry> entries;
    };

    struct CubeFaceMipTable {
        CachedTexture tex[24][8]{};
    };

    static constexpr uint32_t kMaxVolSlots = 384;
    struct VolSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        // One-level cube views for a single cube, or upper six faces for two cubes.
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        CubeFaceMipTable* cube_face_mip_table = nullptr;
        CachedTexture tex{};
        CachedTexture cube_tex{};
        CachedTexture cube_array_tex{};
        CachedTexture mip_tex[8]{};
        CachedTexture mip_tex_hi[8]{};
        SwizzledViewTable* swiz_table = nullptr;
        VolSubSliceTable* sub_slice_table = nullptr;
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t layer_stride = 0;
        uint64_t z_slab_stride = 0;
        uint32_t z_block_depth = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 1;
        uint32_t array_layers = 1;
        uint32_t mip_levels = 1;
        uint32_t tex_type = 2; // 2=3D, 3=Cube, 5=2D-Array, 8=Cube-Array
        VkImageSubresourceRange FullRange() const {
            // A 2D-array-compatible 3D image has one array layer but many Z slices.
            return {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, VK_REMAINING_ARRAY_LAYERS};
        }
        uint32_t cube_offsets[8]{};
        uint64_t face_bytes = 0; // block-linear bytes of one cube face's mip chain (0 = unknown)
        // True if va lies in a face's mip data. Faces are layer_stride apart but only face_bytes long,
        // so unrelated small targets packed after the last mip must not alias this cube.
        bool CubeCovers(uint64_t va) const {
            if (layer_stride == 0 || va < gpu_va) return false;
            const uint64_t rel = va - gpu_va;
            return rel / layer_stride < array_layers && (face_bytes == 0 || rel % layer_stride < face_bytes);
        }
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        bool is_4bpp_mutable = false;
        bool supports_storage = false;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t last_write_frame = 0;
        static constexpr uint32_t kMaxVolLayerMasks = 64u;
        uint16_t layer_used_mask = 0;
        uint8_t mip_written_mask = 0;
        uint16_t ever_layer_mip_written_mask[kMaxVolLayerMasks]{};
        void ClearEverMipWritten() {
            std::memset(ever_layer_mip_written_mask, 0, sizeof(ever_layer_mip_written_mask));
        }
        void MarkLayerMipWritten(uint32_t layer, uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            if (layer < kMaxVolLayerMasks) {
                ever_layer_mip_written_mask[layer] |= static_cast<uint16_t>(1u << mip);
            }
        }
        void MarkAllLayersMipWritten(uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            const uint32_t nl = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            for (uint32_t l = 0u; l < nl; ++l) {
                ever_layer_mip_written_mask[l] |= static_cast<uint16_t>(1u << mip);
            }
        }
        void MarkLayerRangeMipWritten(uint32_t first_layer, uint32_t layer_count, uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            const uint32_t max_l = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            const uint32_t end = (first_layer < max_l)
                                     ? std::min(first_layer + layer_count, max_l)
                                     : first_layer;
            for (uint32_t l = first_layer; l < end; ++l) {
                ever_layer_mip_written_mask[l] |= static_cast<uint16_t>(1u << mip);
            }
        }
        bool IsEverLayerMipWritten(uint32_t layer, uint32_t mip) const {
            if (mip >= 8u || mip >= mip_levels || layer >= kMaxVolLayerMasks) return false;
            return ((ever_layer_mip_written_mask[layer] >> mip) & 1u) != 0u;
        }
        bool AnyEverMipWritten() const {
            const uint32_t nl = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            for (uint32_t l = 0u; l < nl; ++l) {
                if (ever_layer_mip_written_mask[l] != 0u) return true;
            }
            return false;
        }
        // True only for large single-mip transient volumes (e.g. DRS screen arrays or 3D froxel
        // grids >= 384K texels) safe to retire when orphaned; never true for pre-baked persistent
        // LUTs, reflection cubemaps, or mipmapped contact-shadow/decal arrays.
        bool IsTransientLarge() const {
            if (image == VK_NULL_HANDLE || mip_levels > 1u || tex_type == 3u || tex_type == 8u) return false;
            const uint64_t slices = (tex_type == 2u) ? (depth > 0u ? depth : 1u)
                                                     : (array_layers > 0u ? array_layers : 1u);
            return static_cast<uint64_t>(width) * height * slices >= 393216ull;
        }
    };
    VolSlot vol_pool_[kMaxVolSlots]{};
    uint32_t vol_pool_active_ = 0;

    struct RetiredRtImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        VkImageView extra_view1 = VK_NULL_HANDLE;
        VkImageView extra_view2 = VK_NULL_HANDLE;
        VkImageView extra_view3 = VK_NULL_HANDLE;
        VkImageView extra_view4 = VK_NULL_HANDLE;
        VkImageView extra_view5 = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        uint8_t samples = 1;
        bool is_srgb = false;
        bool has_storage = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredDepthImg {
        VkImageView att_view = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_array = VK_NULL_HANDLE;
        VkImageView layer_views[8]{};
        std::vector<VkImageView> layer_mip_views;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        uint8_t samples = 1;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredVolImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        SwizzledViewTable* swiz_table = nullptr;
        VolSubSliceTable* sub_slice_table = nullptr;
        CubeFaceMipTable* cube_face_mip_table = nullptr;
    };
    std::vector<RetiredRtImg> retired_rts_;
    std::vector<RetiredDepthImg> retired_depths_;
    std::vector<RetiredVolImg> retired_vols_;

    static constexpr uint32_t kMaxSwapImages = 8;
    VkCommandPool primary_pools_[kFramesInFlight]{};
    VkCommandBuffer primary_cbs_[kFramesInFlight]{};
    VkCommandPool upload_pools_[kFramesInFlight]{};
    VkCommandBuffer upload_cbs_[kFramesInFlight]{};
    VkQueryPool query_pools_[kFramesInFlight]{};
    VkFence fences_[kFramesInFlight]{};
    bool fence_submitted_[kFramesInFlight]{};
    std::atomic<uint64_t> fence_submit_gen_[kFramesInFlight]{};
    mutable std::mutex fence_wait_mtx_[kFramesInFlight];
    uint64_t fence_seq_[kFramesInFlight]{};
    // Submission serials include offscreen work and differ from display/timeline IDs.
    uint64_t fence_submit_serial_[kFramesInFlight]{};
    uint64_t completed_submit_serial_ = 0;
    bool sparse_trim_pressure_ = false;
#ifndef MARIACHII_PUBLIC_BUILD
    uint8_t sparse_pressure_band_ = 0;
#endif
    VkSemaphore img_avail_sems_[kFramesInFlight]{};
    VkSemaphore render_done_sems_[kMaxSwapImages]{};
    uint32_t cur_slot_ = 0;
    uint32_t cur_ubo_slot_ = 0;
    double last_gpu_busy_ms_ = 0.0;
    std::atomic<uint64_t> last_known_gpu_busy_ns_{0ull};
    std::atomic<uint64_t> slot_gpu_busy_ns_[kFramesInFlight]{};
    std::atomic<uint64_t> last_known_game_gpu_busy_ns_{0ull};
    std::atomic<uint64_t> slot_game_gpu_busy_ns_[kFramesInFlight]{};
    uint64_t feedback_osc_cs_vas_[16]{};
    uint32_t feedback_osc_cs_sz_[16]{};
    uint32_t feedback_osc_cs_cnt_ = 0u;
    VkCommandPool primary_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer primary_cb_ = VK_NULL_HANDLE;
    // The final upload buffer and its staging ranges stay with the submitting frame,
    // including after an odd number of staging overflows.
    static_assert(kFramesInFlight == 2);
    uint32_t upload_slots_[kFramesInFlight]{0, 1};
    bool upload_overflow_pending_ = false;
    void BindUploadSlot() {
        const uint32_t slot = upload_slots_[cur_slot_];
        upload_pool_ = upload_pools_[slot];
        upload_cb_ = upload_cbs_[slot];
    }
    VkCommandPool upload_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb_ = VK_NULL_HANDLE;
    bool has_pending_upload_cb_ = false;
    static constexpr uint32_t kGpuProfileQueries = 2048;
#ifndef MARIACHII_PUBLIC_BUILD
    static constexpr uint32_t kGpuProfileQueryCap = kGpuProfileQueries - 5u;
    static constexpr uint32_t kSimGpuTsCut = kGpuProfileQueries - 5u;
    static constexpr uint32_t kSimGpuTsPreBegin = kGpuProfileQueries - 4u;
    static constexpr uint32_t kSimGpuTsPreEnd = kGpuProfileQueries - 3u;
    static constexpr uint32_t kSimGpuTsBegin = kGpuProfileQueries - 2u;
    static constexpr uint32_t kSimGpuTsEnd = kGpuProfileQueries - 1u;
    static constexpr VkDeviceSize kSimGpuBufBytes = 16ull << 20;
    static constexpr VkDeviceSize kSimGpuChunkBytes = 4ull << 20;
    VkBuffer sim_gpu_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory sim_gpu_mem_ = VK_NULL_HANDLE;
    uint32_t slot_sim_gpu_copies_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_pre_copies_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_post_copies_[kFramesInFlight]{};
    bool slot_sim_gpu_cut_ts_written_[kFramesInFlight]{};
    uint8_t slot_sim_gpu_cut_kind_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_scale_pct_[kFramesInFlight]{};
    double sim_gpu_ns_per_copy_ = 25'000.0;
    double sim_ballast_cut_frac_ = 0.50;
    double sim_ballast_cut_frac_cs_ = 0.35;
    double sim_ballast_cut_frac_pass_ = 0.60;
    uint32_t sim_gpu_next_copies_ = 0u;
    uint32_t sim_gpu_idle_frames_ = 0u;
#else
    static constexpr uint32_t kGpuProfileQueryCap = kGpuProfileQueries;
#endif
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore img_avail_sem_ = VK_NULL_HANDLE;
    VkSemaphore render_done_sem_ = VK_NULL_HANDLE;
    VkFormat rt_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    uint64_t wsi_frames_presented_ = 0;
    std::atomic<uint64_t> accepted_presents_{0};
    uint64_t gpu_submit_seq_ = 0;
    shader::PipelineCache pipe_cache_{};
};

class SurfaceCache {
protected:
    TextureCache tex_cache_{};
    const CachedTexture* fallback_tex_ = nullptr;
    const CachedTexture* neutral_fog_tex_ = nullptr;
    const CachedTexture* neutral_chroma_tex_ = nullptr;
    static constexpr uint32_t kMaxRtSlots = 4096;
    // Private attachments have no guest VA and never participate in the image registry or capture history.
    static constexpr uint32_t kMipTargets = 32;
    static constexpr uint32_t kAllocatedRtSlots = kMaxRtSlots + kMipTargets;
    uint8_t mip_targets_[kMaxPassesPerFrame][8]{}; // one-based scratch index, zero for direct rendering
    struct RtSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImageView view_e5b9g9r9 = VK_NULL_HANDLE;
        VkImageView view_r32_uint = VK_NULL_HANDLE;
        VkImageView view_r64_uint = VK_NULL_HANDLE;
        VkImageView view_rgba_storage = VK_NULL_HANDLE;
        VkImageView view_srgb = VK_NULL_HANDLE;
        CachedTexture tex{};
        CachedTexture tex_unorm{};
        CachedTexture tex_e5b9g9r9{};
        CachedTexture tex_r32_uint{};
        CachedTexture tex_r64_uint{};
        CachedTexture tex_rgba_storage{};
        CachedTexture tex_srgb{};
        ImagePools::SwizzledViewTable* swiz_table = nullptr;
        uint64_t rt_va = 0;
        uint64_t rt_cpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkFormat vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        uint8_t samples = 1;
        bool is_srgb = false;
        bool used_this_frame = false;
        bool ever_rendered = false;
        ColorFirstUse first_use{};
        bool linear_dirty = false;     // pitch-linear RT / StorageImage written this frame; needs GPU->CPU readback
        bool bl_dirty = false;         // compact/offscreen block-linear RT written this frame; needs swizzled readback
        uint8_t bl_bh_gobs = 1;        // effective Tegra block_height_gobs (1..16) for bl_dirty readback
        bool bl_maxwell_gob = false;   // true = Maxwell GOB layout, false = Switch 2 native GOB
        bool cpu_seeded_storage = false; // storage image seeded from CPU guest RAM (not GPU-written)
        bool cpu_seed_dirty = false;     // invalidated by DMA/remapping; needs re-upload before compute read
        uint32_t linear_pitch = 0;     // pitch in bytes when backed by a pitch-linear guest CPU surface
        uint64_t cpu_seed_frame = 0;
        uint64_t cpu_seed_bytes = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        uint64_t last_sampled_frame = 0;
        uint64_t created_frame = 0;
        uint32_t render_frame_count = 0;
        uint64_t scheduled_render_frame = 0;
        uint64_t promo_no_promote_rev = 0;
        uint16_t promo_no_promote_depth = 0;
        uint8_t promo_no_promote_tex_type = 0;
        uint8_t promo_fallback_kind = 0; // 1=single-layer 2D-Array RT fallback, 2=tex_cache fallback
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;

        void MarkRendered(uint64_t frame) {
            if (!ever_rendered || created_frame == 0ull) created_frame = frame;
            if (last_render_frame != frame) {
                if (render_frame_count < UINT32_MAX) ++render_frame_count;
                last_render_frame = frame;
            }
            ever_rendered = true;
        }
        uint64_t PayloadBytes() const {
            return uint64_t{width} * height * SurfaceFormatBpp(vk_fmt);
        }
        // Compact generated images, 1D-packed GPU lookup/lighting strips (e.g. 4096xH),
        // and single-channel (R8) GPU-rendered atlases (e.g. glyph/SDF/font sheets) often
        // have no copy in guest RAM. Only protect sparsely-baked or long-lived read-after-write
        // results; dynamic per-frame RTs (re-rendered every frame) are always safely reclaimable.
        static bool IsCompactShape(uint32_t w, uint32_t h, VkFormat fmt) {
            constexpr uint64_t kMaxPayload = 256ull << 10;
            constexpr uint64_t kMaxStripPayload = 4ull << 20;
            constexpr uint64_t kMaxR8AtlasPayload = 64ull << 20;
            const uint64_t payload = uint64_t{w} * h * SurfaceFormatBpp(fmt);
            const bool packed_strip = (w > 0u && h > 0u) && (w >= 8u * h || h >= 8u * w);
            return payload <= kMaxPayload ||
                   (packed_strip && payload <= kMaxStripPayload) ||
                   (fmt == VK_FORMAT_R8_UNORM && payload <= kMaxR8AtlasPayload);
        }
        bool CompactGpuResult(uint64_t cur_frame = 0ull) const {
            if (!rt_va || !ever_rendered) return false;
            if (!IsCompactShape(width, height, vk_fmt)) return false;
            // Protect one-shot/twice-baked LUTs & font atlases (render_frame_count <= 2,
            // including restored ImageHistory entries), sampled sparsely-baked RTs, and
            // RTs with low render density over their active lifetime [created_frame, last_render_frame].
            // Never use cur_frame - created_frame (which monotonically grows and falsely
            // immortalized abandoned dynamic compact RTs after retirement).
            const uint64_t active_span =
                (last_render_frame > created_frame) ? (last_render_frame - created_frame) : 0ull;
            return (render_frame_count <= 2u) ||
                   (render_frame_count <= 16u &&
                    (last_sampled_frame > 0ull || cur_frame <= last_render_frame + 300ull)) ||
                   (last_sampled_frame > last_render_frame + 30ull) ||
                   (active_span > 120ull &&
                    static_cast<uint64_t>(render_frame_count) * 10ull < active_span);
        }
        bool CanReclaim(uint64_t frame, uint64_t grace) const {
            return last_used_frame + grace < frame && !CompactGpuResult(frame);
        }
    };
    RtSlot rt_pool_[kAllocatedRtSlots]{};
    uint64_t last_scene_transition_frame_ = 0;
    uint32_t rt_pool_active_ = 0;
    uint16_t rt_live_slots_[kMaxRtSlots]{};
    uint32_t rt_live_count_ = 0;
    static constexpr size_t kSurfBloomWords = 512u; // 32,768 bits (4 KiB L1-resident; <3% FP even at 3,054 RTs)
    uint64_t rt_va_bloom_[kSurfBloomWords]{};
    uint64_t vol_va_bloom_[kSurfBloomWords]{};
    uint64_t depth_va_bloom_[kSurfBloomWords]{};
    uint64_t frame_mrt_promote_bloom_[kSurfBloomWords]{};
    std::vector<uint8_t> pass_self_sample_depth_;
    std::vector<uint8_t> pass_has_depth_sample_;
    std::vector<uint8_t> pass_self_sample_rt_;
    std::vector<uint16_t> pass_self_scratch_slots_;
    std::vector<uint32_t> pass_first_self_sample_draw_;
    struct PassSampledSlots {
        static constexpr uint32_t kMaxRts = 32u;
        static constexpr uint32_t kMaxVols = 16u;
        static constexpr uint32_t kMaxDepths = 8u;
        static constexpr uint8_t kOvRt = 1u;
        static constexpr uint8_t kOvVol = 2u;
        static constexpr uint8_t kOvDepth = 4u;
        static constexpr uint8_t kOvAll = 7u;
        uint16_t rts[kMaxRts]{};
        uint16_t vols[kMaxVols]{};
        uint16_t depths[kMaxDepths]{};
        uint8_t rt_cnt = 0u;
        uint8_t vol_cnt = 0u;
        uint8_t depth_cnt = 0u;
        uint8_t overflow_mask = 0u;
        void Clear() { rt_cnt = vol_cnt = depth_cnt = overflow_mask = 0u; }
        void AddRt(uint16_t s) {
            if (overflow_mask & kOvRt) return;
            for (uint8_t i = 0u; i < rt_cnt; ++i) if (rts[i] == s) return;
            if (rt_cnt < kMaxRts) rts[rt_cnt++] = s;
            else overflow_mask |= kOvRt;
        }
        void AddVol(uint16_t s) {
            if (overflow_mask & kOvVol) return;
            for (uint8_t i = 0u; i < vol_cnt; ++i) if (vols[i] == s) return;
            if (vol_cnt < kMaxVols) vols[vol_cnt++] = s;
            else overflow_mask |= kOvVol;
        }
        void AddDepth(uint16_t s) {
            if (overflow_mask & kOvDepth) return;
            for (uint8_t i = 0u; i < depth_cnt; ++i) if (depths[i] == s) return;
            if (depth_cnt < kMaxDepths) depths[depth_cnt++] = s;
            else overflow_mask |= kOvDepth;
        }
        bool HasRt(uint16_t s) const {
            if (overflow_mask & kOvRt) return true;
            for (uint8_t i = 0u; i < rt_cnt; ++i) if (rts[i] == s) return true;
            return false;
        }
        bool HasVol(uint16_t s) const {
            if (overflow_mask & kOvVol) return true;
            for (uint8_t i = 0u; i < vol_cnt; ++i) if (vols[i] == s) return true;
            return false;
        }
        bool HasDepth(uint16_t s) const {
            if (overflow_mask & kOvDepth) return true;
            for (uint8_t i = 0u; i < depth_cnt; ++i) if (depths[i] == s) return true;
            return false;
        }
        void MergeFrom(const PassSampledSlots& o) {
            overflow_mask |= o.overflow_mask;
            if (!(overflow_mask & kOvRt)) {
                for (uint8_t i = 0u; i < o.rt_cnt; ++i) AddRt(o.rts[i]);
            }
            if (!(overflow_mask & kOvVol)) {
                for (uint8_t i = 0u; i < o.vol_cnt; ++i) AddVol(o.vols[i]);
            }
            if (!(overflow_mask & kOvDepth)) {
                for (uint8_t i = 0u; i < o.depth_cnt; ++i) AddDepth(o.depths[i]);
            }
        }
    };
    std::vector<PassSampledSlots> pass_sampled_;
    std::vector<PassSampledSlots> worker_pass_sampled_[kMaxWorkers];
    static constexpr uint32_t kMaxDepthSlots = kDepthPoolSlots;
    static_assert(kMaxDepthSlots <= UINT16_MAX && kMaxDepthSlots > kMaxPassesPerFrame + 2048u);
    struct DepthSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;       // DEPTH_BIT only: 2D (layers==1) or 2D_ARRAY (layers>1) for sampling
        VkImageView view_array = VK_NULL_HANDLE; // DEPTH_BIT only: always 2D_ARRAY for sampler2DArray/Shadow
        VkImageView att_view = VK_NULL_HANDLE;   // DEPTH_BIT | STENCIL_BIT layered attachment view
        VkImageView layer_views[8]{};            // DEPTH_BIT | STENCIL_BIT per-layer 2D attachment views
        std::vector<VkImageView> layer_mip_views; // [layer * mip_levels + mip] on-demand 2D attachment views
        CachedTexture tex{};
        CachedTexture tex_array{};
        ImagePools::SwizzledViewTable* swiz_table = nullptr;
        uint64_t zeta_va = 0;
        uint64_t layer_stride = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        uint64_t scheduled_render_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        uint32_t mip_offsets[8]{};
        VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool layout_init = false;
        uint8_t layer_used_mask = 0;
        uint8_t ever_layer_used_mask = 0;
        uint8_t guest_zeta_fmt = 0;
        uint8_t samples = 1;
        bool copied_base_depth = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
    };
    // Descriptor references point into this storage. Never move it after Init.
    std::unique_ptr<DepthSlot[]> depth_pool_ = std::make_unique<DepthSlot[]>(kMaxDepthSlots);
    uint32_t depth_pool_active_ = 0;
    int16_t dp_ht_head_[256]{};
    std::vector<int16_t> dp_ht_next_;
    // GPU-baked block-compressed texture reinterpretation cache (e.g. R16G16B16A16_UINT / R32G32_UINT /
    // R32G32B32A32_UINT render targets written on GPU and subsequently sampled as BC1..BC7).
    static constexpr uint32_t kMaxBcReinterpSlots = 64;
    struct BcReinterpSlot {
        uint64_t gpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_levels = 1;
        uint32_t swizzle_norm = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t mip_src_render_frame[12]{};
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        CachedTexture tex{};
    };
    BcReinterpSlot bc_reinterp_pool_[kMaxBcReinterpSlots]{};
    struct PendingBcCopy {
        uint16_t bc_slot = 0;
        uint16_t rt_slot = 0;
        uint8_t mip = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t before_pass_index = 0;
        bool flushed = false;
    };
    std::vector<PendingBcCopy> pending_bc_copies_;
    static constexpr uint32_t kMaxRtCropSlots = 16u;
    struct RtSubCropSlot {
        uint64_t gpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t swizzle_norm = 0;
        VkFormat src_vk_fmt = VK_FORMAT_UNDEFINED;
        VkFormat view_vk_fmt = VK_FORMAT_UNDEFINED;
        bool view_is_array = false;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t copied_frame = 0;
        uint32_t copied_write_pass = UINT32_MAX;
        uint64_t copied_rt_render_frame = 0;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        CachedTexture tex{};
    };
    RtSubCropSlot rt_crop_pool_[kMaxRtCropSlots]{};
    struct PendingRtCropCopy {
        uint16_t crop_slot = 0;
        uint16_t rt_slot = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t before_pass_index = 0;
        bool flushed = false;
    };
    std::vector<PendingRtCropCopy> pending_rt_crop_copies_;
    ImageRegistry image_registry_{};
    uint64_t image_registry_revision_ = 0;
    uint64_t rt_struct_epoch_ = 1;
    bool has_6rt_mrt_pass_ = false;
    uint64_t swapchain_rt_va_ = 0;
    uint64_t present_rt_va_ = 0;
    uint32_t present_crop_w_ = 0;
    uint32_t present_crop_h_ = 0;
    bool present_flip_v_ = false;
    uint32_t swapchain_drawn_w_ = 0;
    uint32_t swapchain_drawn_h_ = 0;
    uint64_t last_logged_present_layout_ = 0;
    CachedTexture rt_tex_{};
    bool last_any_matched_rt_ = false;
};

} // namespace mariachii::gpu::recorder

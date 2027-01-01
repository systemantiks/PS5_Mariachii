// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/attachment_plan.h"
#include "gpu/depth_reservation.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#include "gpu/tegra_swizzle.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <time.h>

namespace mariachii::gpu {

std::atomic<const TicTscSnapView*> g_active_tic_tsc_snaps{nullptr};

namespace resolve_internal {
BatchTransferScratch g_bt_scratch{};
std::mutex g_bda_tbl_mtx;
BdaTableCacheEntry g_bda_tbl_cache[kMaxBdaTableCache]{};
uint32_t g_bda_tbl_cache_cnt = 0u;

void StoreBdaTableCache(const ParallelRecorder* self, uint64_t tbl_gva, uint64_t hint,
                        uint64_t shva, uint32_t ssz, uint32_t frame) {
    std::lock_guard<std::mutex> lk(g_bda_tbl_mtx);
    if (g_bda_tbl_cache_cnt > 0u && g_bda_tbl_cache[0].frame != frame) {
        g_bda_tbl_cache_cnt = 0u;
    }
    if (g_bda_tbl_cache_cnt < kMaxBdaTableCache) {
        g_bda_tbl_cache[g_bda_tbl_cache_cnt++] = {self, tbl_gva, hint, shva, ssz, frame};
    }
}
} // namespace resolve_internal

using namespace resolve_internal;


bool LookupBdaBufferTable(const ParallelRecorder* self, uint64_t tbl_gva, uint32_t frame,
                          uint64_t* out_shadow_hva, uint32_t* out_shadow_sz) {
    if (out_shadow_hva) *out_shadow_hva = 0ull;
    if (out_shadow_sz) *out_shadow_sz = 0u;
    if (!self || tbl_gva < 0x100000ull) return false;
    std::lock_guard<std::mutex> lk(g_bda_tbl_mtx);
    for (uint32_t i = 0u; i < g_bda_tbl_cache_cnt; ++i) {
        const auto& e = g_bda_tbl_cache[i];
        if (e.self == self && e.tbl_gva == tbl_gva && e.frame == frame && e.shadow_hva != 0ull) {
            if (out_shadow_hva) *out_shadow_hva = e.shadow_hva;
            if (out_shadow_sz) *out_shadow_sz = e.shadow_sz;
            return true;
        }
    }
    return false;
}

namespace {

static inline uint64_t MinDepthArrayLayerStride(uint32_t w, uint32_t h, VkFormat fmt) {
    const uint64_t bpp = (fmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
    return std::max<uint64_t>(0x100000ull, (static_cast<uint64_t>(w) * h * bpp) / 2ull);
}

static inline uint32_t MaxUsedDepthLayer(uint8_t mask) {
    uint32_t max_lyr = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) != 0u) max_lyr = i;
    }
    return max_lyr;
}

static inline uint8_t RescaleDepthLayerMask(uint8_t mask, uint64_t scale) {
    if (scale <= 1ull) return mask;
    uint8_t out = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) != 0u) {
            const uint64_t ni = static_cast<uint64_t>(i) * scale;
            if (ni < 8ull) out |= static_cast<uint8_t>(1u << ni);
        }
    }
    return out;
}

static inline bool TryRefineDepthLayerStride(uint64_t cur_stride, uint64_t diff,
                                             uint64_t min_stride, uint32_t base_layer,
                                             uint32_t max_existing_layer, uint64_t& out_stride) {
    if (diff < min_stride || diff > 64ull * 1024 * 1024) return false;
    if (cur_stride == 0ull) {
        if (diff > 32ull * 1024 * 1024) return false;
        out_stride = diff;
        return true;
    }
    if ((diff % cur_stride) == 0ull) {
        if ((diff / cur_stride) + base_layer >= 8ull) return false;
        out_stride = cur_stride;
        return true;
    }
    const uint64_t g = std::gcd(cur_stride, diff);
    if (g < min_stride || g > 32ull * 1024 * 1024) return false;
    const uint64_t scale = cur_stride / g;
    if (static_cast<uint64_t>(max_existing_layer) * scale >= 8ull) return false;
    if ((diff / g) + base_layer >= 8ull) return false;
    out_stride = g;
    return true;
}
} // namespace

bool ParallelRecorder::HasRenderedSurface(uint64_t va) const {
    if (va == 0) return false;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        const auto& surface = rt_pool_[s];
        if (surface.rt_va == va && surface.image != VK_NULL_HANDLE &&
            surface.layout != VK_IMAGE_LAYOUT_UNDEFINED) return true;
    }
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        const auto& v = vol_pool_[s];
        if (v.gpu_va == va && v.image != VK_NULL_HANDLE &&
            v.layout != VK_IMAGE_LAYOUT_UNDEFINED && v.last_write_frame != 0ull) return true;
    }
    return false;
}

bool ParallelRecorder::CollectReadOnlyTics(uint64_t addr, uint64_t bytes) {
    if (!addr || !bytes || bytes > (4u << 20)) return false;
    const uint32_t size = static_cast<uint32_t>(bytes);
    if (bindless_demand_.AlreadyScanned(addr, size)) return true;
    const uint64_t ubo_base = ubo_ring_.GpuBase();
    if (ubo_ring_.MappedBase() != nullptr && addr >= ubo_base &&
        addr - ubo_base <= ubo_ring_.Capacity() &&
        bytes <= ubo_ring_.Capacity() - (addr - ubo_base)) {
        // Ephemeral RO SSBOs placed in ubo_ring_ are already proven disjoint from GPU-written
        // SSBOs and copy destinations at resolve time.
        bindless_demand_.Include(ubo_ring_.MappedBase() + (addr - ubo_base), size);
        bindless_demand_.MarkScanned(addr, size);
        return true;
    }
    const uint64_t base = ssbo_pool_.GpuBase();
    if (addr < base || addr - base > ssbo_pool_.Capacity() ||
        bytes > ssbo_pool_.Capacity() - (addr - base) || !ssbo_pool_.MappedBase()) return false;
    // Inspect the exact published copy, after relocation. A pending upload,
    // GPU alias, copy destination, or non-persistent allocation is not a proof.
    for (const auto& e : ssbo_entries_) {
        if (!e.guest_va || e.gpu_written || e.cpu_no_access || size > e.size) continue;
        for (auto start : e.host_va) {
            if (!start || addr < start || addr - start > e.size - size) continue;
            const auto guest = e.guest_va + (addr - start);
            if (OverlapsGpuCopyDstFast(guest, size) || OverlapsAllGwRanges(guest, size)) return false;
            bindless_demand_.Include(ssbo_pool_.MappedBase() + (addr - base), size);
            bindless_demand_.MarkScanned(addr, size);
            return true;
        }
    }
    return false;
}

void ParallelRecorder::ResolveDrawTextures(const uint8_t* fastmem_base,
                                           std::vector<PassBatch>& passes,
                                           const std::vector<DrawPacket>& draws,
                                           std::vector<DrawResources>& draw_res,
                                           uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                           void* user,
                                           std::vector<ComputeDispatchPacket>* computes,
                                           TranslateSpanFn translate_span,
                                           TranslateSpanWorkerFn translate_span_ts,
                                           GuestSnapDoneFn on_guest_snap_done,
                                           const std::vector<GpuCopyPacket>* gpu_copies,
                                           const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals,
                                           void (*publish_geometry)(void*),
                                           ConstantPlan* constants,
                                           GuestSnapDoneFn on_post_snap_drain,
                                           GuestSnapDoneFn on_post_drain_ready,
                                           const std::vector<OcclusionQueryOp>* occ_queries) {
    if (!initialized_ || !fastmem_base || !translate_va) return;
    OpenSnapshotWindow();
    g_bt_scratch.Clear();
    struct ScopedSpanTs {
        TranslateSpanWorkerFn* slot;
        TranslateSpanWorkerFn prev;
        ScopedSpanTs(TranslateSpanWorkerFn* s, TranslateSpanWorkerFn v) : slot(s), prev(*s) { *slot = v; }
        ~ScopedSpanTs() { *slot = prev; }
    } scoped_span_ts(&cur_frame_translate_span_ts_, translate_span_ts);
    storage_timing_ = {};
    deferred_ubo_trim_pending_ = false;
    slot_has_gw_dma_rb_[cur_slot_] = false;
    slot_dirty_ring_idx_[cur_slot_].store(
        use_dirty_ring_ ? (cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u) : UINT32_MAX,
        std::memory_order_release);
    BeginDirtyPageSnapshot();
    const bool prof_tex = dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    const uint64_t t_tex0 = TexProfNowNs();
    const size_t n = draws.size() < draw_res.size() ? draws.size() : draw_res.size();
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const uint32_t cur_frame32 = static_cast<uint32_t>(cur_rt_frame);
    pending_cb_splices_.clear();
    pending_cb_splice_pieces_.clear();
    draw_bindless_table_bases_.assign(n * 2u, 0ull);
    const ResolveFrameState::Guest guest{fastmem_base, translate_va, user, translate_span};
    BuildGpuCopyDstRanges(gpu_copies, cur_rt_frame);
    gpu_copy_src_cva_.clear();
    gpu_copy_dst_cva_.clear();
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        gpu_copy_src_cva_.resize(gpu_copies->size(), 0ull);
        gpu_copy_dst_cva_.resize(gpu_copies->size(), 0ull);
        for (size_t gi = 0u; gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind == GpuCopyKind::InlineBufferWrite || gp.kind == GpuCopyKind::DmaBufferClear) continue;
            if (gp.src_va >= 0x100000ull) gpu_copy_src_cva_[gi] = guest.TranslateValid(gp.src_va);
            if (gp.dst_va >= 0x100000ull) gpu_copy_dst_cva_[gi] = guest.TranslateValid(gp.dst_va);
        }
    }
    auto calc_depth_shape = [](const PassBatch& p, uint32_t& zw, uint32_t& zh, VkFormat& want_dfmt) {
        zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 16u) zw = kDefaultRtDimW;
        if (zh < 16u) zh = kDefaultRtDimH;
        if (zw > kMaxRtDimW) zw = kMaxRtDimW;
        if (zh > kMaxRtDimH) zh = kMaxRtDimH;
        want_dfmt = (p.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
    };
    // A single oversized atlas can need more aligned runs than all of the
    // ordinary attachments together. Acquire its real VkMemoryRequirements
    // before smaller allocations fragment the pool. Ambiguous array/mip
    // identities are still decided by the normal depth plan below.
    DepthReservation depth_reservation(*ctx_);
    const PassBatch* largest_depth = nullptr;
    uint64_t largest_depth_bytes = kRtArenaBytes;
    for (const auto& p : passes) {
        if (!p.zeta_va || p.zeta_layer || p.zeta_layers > 1 || p.zeta_mip ||
            (!p.rt_is_volume && p.rt_depth > 1) ||
            p.zeta_width < 16 || p.zeta_width != p.zeta_height ||
            p.zeta_width > ctx_->max_image_dim_2d || p.zeta_width > kMaxRtDimW ||
            p.zeta_height > kMaxRtDimH) continue;
        uint32_t w, h;
        VkFormat fmt;
        calc_depth_shape(p, w, h, fmt);
        const uint64_t bytes = uint64_t{w} * h * (fmt == VK_FORMAT_D16_UNORM ? 2u : 8u);
        if (bytes > largest_depth_bytes) {
            largest_depth_bytes = bytes;
            largest_depth = &p;
        }
    }
    if (largest_depth) {
        const auto& p = *largest_depth;
        uint32_t w, h;
        VkFormat fmt;
        calc_depth_shape(p, w, h, fmt);
        bool existing = false;
        for (uint32_t s = 0; s < depth_pool_active_ && !existing; ++s) {
            const auto& dl = depth_pool_[s];
            existing = dl.image && (dl.zeta_va == p.zeta_va ||
                (dl.layer_stride && p.zeta_va >= dl.zeta_va &&
                 (p.zeta_va - dl.zeta_va) / dl.layer_stride < dl.layers));
        }
        for (const auto& rd : retired_depths_) {
            if (rd.image && rd.mem && rd.vk_fmt == fmt && rd.width == w && rd.height == h &&
                rd.layers == 1 && rd.mip_levels == 1 && rd.retire_frame + 3u <= cur_rt_frame) {
                existing = true;
                break;
            }
        }
        if (!existing) {
            depth_reservation.Prepare(p.zeta_va, w, h, 1, fmt, kRtArenaBytes,
                                      [&] { return ReapCompletedSparse(false); });
        }
    }
    // Three disjoint writers until the gather barrier: compact geometry on
    // the front-end helper, per-draw UBO/SSBO workers on CCX-1, and render
    // targets / compute dispatch resolution on this thread.
    const bool constants_ready = publish_geometry && translate_span_ts && n >= 64u;
    const bool has_computes = (computes != nullptr && !computes->empty());
    const bool overlap_const_with_compute = constants_ready && has_computes;
    ssbo_copy_bytes_ = 0;
    ssbo_skip_bytes_ = 0;
    pending_bc_copies_.clear();
    pending_rt_crop_copies_.clear();
    ClearStagedSsboDeltas();
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) worker_written_gw_[w].clear();
    ReapRetiredSsboSlices(cur_frame32);
    ssbo_pool_.SetCurrentFrame(cur_rt_frame);
    desc_buf_.SetCurrentFrame(cur_rt_frame);
    ubo_ring_.SetCurrentFrame(cur_rt_frame);
    vtx_ring_.SetCurrentFrame(cur_rt_frame);
    mesh_arena_.SetCurrentFrame(cur_rt_frame);
    tex_cache_.BeginStagingSubmit(cur_rt_frame);
    // Overflow-only SSBO guard stays pre-resolve; periodic idle trims & cold evictions run post-wake
    // after on_guest_snap_done so they never block Guest CPU inside PresentClientBuffer!
    if (ssbo_alloc_.UsedBytes() > (ssbo_pool_.Capacity() * 7u) / 8u ||
        (ssbo_entries_.size() - free_ssbo_entry_slots_.size()) * 2u >= kSsboCacheBuckets - 256u) {
        EvictColdRoSsbos(cur_frame32, 64u * 1024u * 1024u);
    }
    ssbo_refresh_indices_.clear();
    large_ssbo_count_ = 0;
    if (overlap_const_with_compute) {
        size_t rw = 0;
        for (size_t k = 0; k < ro_ssbo_indices_.size(); ++k) {
            const uint32_t i = ro_ssbo_indices_[k];
            if (i >= ssbo_entries_.size() || ssbo_entries_[i].gpu_written) continue;
            auto& e = ssbo_entries_[i];
            if (e.last_used_frame + 30u < cur_frame32) {
                e.in_active_ro = false;
                continue;
            }
            ro_ssbo_indices_[rw++] = i;
            if (e.last_checked_frame != cur_frame32 && e.last_used_frame + 15u >= cur_frame32) {
                if (e.size >= 262144u && large_ssbo_count_ < kMaxLargeSsbos) {
                    large_ssbo_changed_[large_ssbo_count_].store(0, std::memory_order_relaxed);
                    large_ssbo_indices_[large_ssbo_count_++] = i;
                } else {
                    ssbo_refresh_indices_.push_back(i);
                }
            }
        }
        ro_ssbo_indices_.resize(rw);
        BeginBgSsboRefresh(fastmem_base, translate_span_ts, user, cur_frame32, &draws, &draw_res, constants);
    } else if (constants_ready) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    draw_bound_off_.resize(n);
    draw_bound_cnt_.resize(n);
    {
        uint32_t total_bound_slots = 0;
        uint32_t last_pid_b = 0;
        uint16_t last_nb = 0;
        for (size_t di = 0; di < n; ++di) {
            const uint32_t pid = draws[di].pipeline_id;
            uint16_t nb = 0;
            if (pid != 0u) {
                if (pid == last_pid_b) {
                    nb = last_nb;
                } else {
                    const auto* cp_b = pipe_cache_.FindById(pid);
                    const uint16_t base_nb = cp_b ? static_cast<uint16_t>(cp_b->bindings.size() < kMaxShaderBindings
                                                                              ? cp_b->bindings.size()
                                                                              : kMaxShaderBindings)
                                                  : 0u;
                    nb = cp_b ? static_cast<uint16_t>(base_nb + cp_b->extra_array_slot_count) : 0u;
                    last_pid_b = pid;
                    last_nb = nb;
                }
            }
            draw_bound_off_[di] = total_bound_slots;
            draw_bound_cnt_[di] = nb;
            total_bound_slots += nb;
        }
        if (draw_bound_arena_.size() < total_bound_slots) {
            draw_bound_arena_.resize(total_bound_slots);
        }
    }
    bool cb_open = false;
    auto ensure_cb = [&] { EnsureTextureUpload(cb_open); };
    last_any_matched_rt_ = false;
    tex_cache_.ResetStagingForSlot(upload_slots_[cur_slot_]);

    // Assign each distinct offscreen RT VA in this frame to its own slot in rt_pool_[0..kMaxRtSlots-2]
    // Slot (kMaxRtSlots - 1) is reserved as an overflow scratch RT so offscreen passes NEVER clobber swapchain!
    const uint64_t prev_swapchain_rt_va = swapchain_rt_va_;
    swapchain_rt_va_ = 0;
    if (present_rt_va_ != 0) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].rt_va == present_rt_va_ || passes[i].rt_vas[0] == present_rt_va_) {
                swapchain_rt_va_ = present_rt_va_;
                break;
            }
        }
        if (swapchain_rt_va_ == 0 && HasRenderedSurface(present_rt_va_))
            swapchain_rt_va_ = present_rt_va_;
        static uint64_t s_last_pres_va_log = 0;
        if (swapchain_rt_va_ != 0 && s_last_pres_va_log == 0) {
            s_last_pres_va_log = swapchain_rt_va_;
            platform::Log("gpu_rec: F9 exact present surface VA=0x%llx",
                          static_cast<unsigned long long>(swapchain_rt_va_));
        }
    }
    const bool has_present_target = BlitsPresent() || (ctx_ != nullptr && ctx_->has_swapchain);
    if (swapchain_rt_va_ == 0 && has_present_target) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].draw_count > 0 && (passes[i].width >= 1280u || passes[i].height >= 720u) &&
                passes[i].rt_va != 0) {
                swapchain_rt_va_ = passes[i].rt_va;
                break;
            }
        }
    }
    if (swapchain_rt_va_ == 0 && has_present_target) {
        if (prev_swapchain_rt_va != 0) swapchain_rt_va_ = prev_swapchain_rt_va;
        else if (!passes.empty()) swapchain_rt_va_ = passes.back().rt_va;
    }
    // Clear used_this_frame every frame before RT pass allocation; deferred RT/depth/vol
    // reaping and stale-slot retirement run AFTER on_guest_snap_done so they never block Guest CPU!
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        rt_pool_[s].used_this_frame = false;
        rt_pool_[s].first_use = {};
    }
    const uint64_t t_rt_reap = prof_tex ? TexProfNowNs() : 0ull;

    // Pre-allocate vol_pool_ slots for:
    //  (a) Generalized Tegra Block-Linear 3D RTs rendered via MRT-N or sequential slices (e.g. 8x8x8 B10G11R11
    //      menu LUTs, 256x32x16 RGBA16F Bruneton atmosphere LUTs, 32x32x32 RGBA16F color-grading LUTs)
    //  (b) Layered 3D / 2D-Array / Cubemap RTs (rt_depth >= 2)
    auto vk_fmt_bpp = [](VkFormat f) -> uint32_t {
        switch (f) {
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 16u;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
            return 8u;
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R8G8_UNORM:
            return 2u;
        case VK_FORMAT_R8_UNORM:
            return 1u;
        default:
            return 4u;
        }
    };
    auto logical_rt_dims = [&](const PassBatch& pb, uint32_t bpp, uint32_t* out_w, uint32_t* out_h) {
        uint32_t lw = pb.width;
        uint32_t lh = pb.height;
        if (pb.draw_count > 0 && pb.first_draw < draw_res.size() && draw_res[pb.first_draw].State().has_viewport) {
            const auto& st0 = draw_res[pb.first_draw].State();
            const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
            const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
            const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
            const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
            const uint32_t gob_px = (bpp > 0u && bpp <= 64u) ? (64u / bpp) : 16u;
            const uint32_t align_px = (lh == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : gob_px;
            const uint32_t vw_gob = ((vw + align_px - 1u) / align_px) * align_px;
            const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
            const bool origin_vp = (st0.vp_x <= 0.5f &&
                                    (st0.vp_y <= 0.5f || (st0.vp_h < 0.0f && st0.vp_y <= fvh + 0.5f)));
            if ((vw >= 4u || (vw >= 1u && origin_vp)) && vw < lw && lw <= vw_gob) lw = vw;
            if ((vh >= 4u || (vh >= 1u && origin_vp)) && vh < lh && lh <= vh_gob) lh = vh;
        }
        *out_w = lw;
        *out_h = lh;
    };
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const auto& p = passes[pi];
        if (p.rt_va == 0 || p.rt_va == swapchain_rt_va_ || p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        // (a1) Generalized MRT-N (N=4 or 8) Tegra 3D Block-Linear slices: rt_vas[r] = base + r * dz
        if ((p.rt_count == 8u || p.rt_count == 4u) && p.width <= 512u && p.height <= 512u &&
            p.rt_vas[0] >= 0x100000ull && p.rt_vas[1] > p.rt_vas[0]) {
            const uint64_t base = p.rt_vas[0];
            const uint64_t dz = p.rt_vas[1] - base;
            bool linear_z = (dz >= 0x200ull && dz <= 0x4000ull && (dz & (dz - 1ull)) == 0ull);
            for (uint32_t r = 2u; linear_z && r < p.rt_count; ++r) {
                if (p.rt_vas[r] != base + static_cast<uint64_t>(r) * dz) linear_z = false;
            }
            if (linear_z) {
                const VkFormat fmt = ResolvePassRtFormat(p, 0u, false);
                const uint32_t bpp = vk_fmt_bpp(fmt);
                uint32_t lw = p.width, lh = p.height;
                logical_rt_dims(p, bpp, &lw, &lh);
                // Skip if base already belongs to an existing 3D vol_pool_ slot (e.g. pass 2/3/4 of a 16/32-slice LUT)
                bool already_vol = false;
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.tex_type == 2u && vl.width == lw && vl.height == lh &&
                        vl.layer_stride == dz && base >= vl.gpu_va &&
                        base < vl.gpu_va + ((vl.z_slab_stride > 0) ? (vl.z_slab_stride * ((vl.depth + (vl.z_block_depth ? vl.z_block_depth : 16u) - 1u) / (vl.z_block_depth ? vl.z_block_depth : 16u)))
                                                                   : (static_cast<uint64_t>(vl.depth) * dz))) {
                        already_vol = true;
                        break;
                    }
                }
                if (!already_vol) {
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint64_t slab16 = gobs_x * blocks_y * 16ull * dz;
                    const uint64_t slab8 = gobs_x * blocks_y * 8ull * dz;
                    uint32_t max_z_end = p.rt_count;
                    bool multi_pass_16 = false;
                    for (size_t pj = pi + 1u; pj < passes.size() && pj <= pi + 12u; ++pj) {
                        const auto& q = passes[pj];
                        if (q.width != p.width || q.height != p.height || q.rt_count != p.rt_count) continue;
                        const uint64_t qva = q.rt_vas[0];
                        if (qva == base + slab16 + 12ull * dz) {
                            if (28u + p.rt_count > max_z_end) max_z_end = 28u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16 + 8ull * dz) {
                            if (24u + p.rt_count > max_z_end) max_z_end = 24u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16 + 4ull * dz) {
                            if (20u + p.rt_count > max_z_end) max_z_end = 20u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + slab16) {
                            if (16u + p.rt_count > max_z_end) max_z_end = 16u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + 12ull * dz) {
                            if (12u + p.rt_count > max_z_end) max_z_end = 12u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (qva == base + 8ull * dz) {
                            if (8u + p.rt_count > max_z_end) max_z_end = 8u + p.rt_count;
                            multi_pass_16 = true;
                        } else if (p.rt_count == 4u && qva == base + 4ull * dz) {
                            if (8u > max_z_end) max_z_end = 8u;
                        }
                    }
                    const uint32_t depth = max_z_end;
                    const uint32_t bd = multi_pass_16 ? 16u : ((depth >= 8u) ? 8u : 4u);
                    const uint64_t slab = multi_pass_16 ? slab16 : slab8;
                    const int vs = FindOrAllocVolSlot(base, lw, lh, depth, 2u, fmt, 0, 1u, bd);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = slab;
                    }
                }
                continue;
            }
        }
        // (a2) Sequential slice Tegra 3D Block-Linear passes (rt_count 1..8, e.g. 16 passes writing Rayleigh+Mie MRT-2 or single 3D LUT)
        if (p.rt_count >= 1u && p.rt_count <= 8u && p.width <= 512u && p.height <= 512u &&
            pi + 7u < passes.size() &&
            passes[pi + 1u].rt_count == p.rt_count && passes[pi + 1u].width == p.width &&
            passes[pi + 1u].height == p.height) {
            uint32_t max_run = 0u;
            for (uint32_t r = 0u; r < p.rt_count; ++r) {
                const uint64_t base = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                const uint64_t next_va = (r == 0u && passes[pi + 1u].rt_vas[0] == 0)
                                             ? passes[pi + 1u].rt_va
                                             : passes[pi + 1u].rt_vas[r];
                if (base < 0x100000ull || next_va <= base) continue;
                const uint64_t dz = next_va - base;
                if (dz < 0x200ull || dz > 0x4000ull || (dz & (dz - 1ull)) != 0ull) continue;
                uint32_t run = 1u;
                while (pi + run < passes.size() && run < 32u &&
                       passes[pi + run].rt_count == p.rt_count &&
                       passes[pi + run].width == p.width && passes[pi + run].height == p.height) {
                    const uint64_t rva_z = (r == 0u && passes[pi + run].rt_vas[0] == 0)
                                               ? passes[pi + run].rt_va
                                               : passes[pi + run].rt_vas[r];
                    if (rva_z != base + static_cast<uint64_t>(run) * dz) break;
                    ++run;
                }
                if (run == 8u || run == 16u || run == 32u) {
                    const VkFormat fmt = ResolvePassRtFormat(p, r, false);
                    const uint32_t bpp = vk_fmt_bpp(fmt);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, bpp, &lw, &lh);
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint32_t bd = (run <= 8u) ? 8u : 16u;
                    const int vs = FindOrAllocVolSlot(base, lw, lh, run, 2u, fmt, 0, 1u, bd);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = gobs_x * blocks_y * bd * dz;
                    }
                    if (run > max_run) max_run = run;
                }
            }
            if (max_run >= 8u) {
                pi += (max_run - 1u);
                continue;
            }
        }
        if (p.width == 128u && p.height == 128u && p.rt_count == 1u && p.rt_depth == 6u &&
            pi + 1u < passes.size() &&
            passes[pi + 1u].width == 128u && passes[pi + 1u].height == 128u &&
            passes[pi + 1u].rt_count == 1u && passes[pi + 1u].rt_depth == 6u &&
            passes[pi + 1u].rt_va == p.rt_va + 0x84000ull) {
            const int vs = FindOrAllocVolSlot(p.rt_va, 128u, 128u, 2u, 8u, ResolvePassRtFormat(p, 0u, false));
            if (vs >= 0) vol_pool_[vs].layer_stride = 0x16000ull;
            ++pi;
            continue;
        }
        auto va_in_existing_cube = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u);
        };
        auto va_in_existing_vol = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u ||
                                   vol_pool_[t.slot].tex_type == 5u);
        };
        auto retire_sub_cubes = [&](int parent_vs, uint64_t base_va, uint32_t parent_w, uint64_t stride) {
            if (stride == 0ull) return;
            const uint64_t cube_end = base_va + 6ull * stride;
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                if (static_cast<int>(ovs) == parent_vs) continue;
                const auto& ovl = vol_pool_[ovs];
                if (ovl.image != VK_NULL_HANDLE && ovl.gpu_va > base_va && ovl.gpu_va < cube_end &&
                    ovl.width < parent_w && (ovl.tex_type == 3u || ovl.tex_type == 8u)) {
                    RetireVolSlot(ovs, cur_rt_frame);
                }
            }
        };
        auto try_promote_parent_cube = [&](uint64_t sub_va, uint32_t sub_w, VkFormat pfmt,
                                           uint64_t sub_stride = 0ull) -> bool {
            if (sub_w > 256u) return false;
            const uint32_t pw = sub_w * 2u;
            const uint32_t pbpp = SurfaceFormatBpp(pfmt);
            const uint64_t mip0_b = ComputeBlockLinearSurfaceBytes(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u);
            if (mip0_b == 0ull || sub_va <= mip0_b) return false;
            const uint64_t parent_va = sub_va - mip0_b;
            uint32_t nm = 1u;
            for (uint32_t d = pw; d > 1u && nm < 8u; d >>= 1) ++nm;
            TegraMipLevelInfo tmi[16]{};
            size_t pstride_sz = 0u;
            ComputeTegraMipLayout(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u, 0u, nm, false, tmi, &pstride_sz);
            if (!pstride_sz || (p.rt_layer_stride && p.rt_layer_stride != pstride_sz)) return false;
            const uint64_t pstride = static_cast<uint64_t>(pstride_sz);
            // A true mip-1 child of a pw x pw parent cubemap has face spacing == parent's layer stride.
            // Packed smaller cubemaps reusing a scratch VA have sub_stride < pstride and MUST NOT
            // hallucinate a phantom parent at sub_va - mip0_b.
            if (sub_stride != 0ull && sub_stride != pstride) return false;
            const uint64_t pend = parent_va + 6ull * pstride;
            bool found_parent = false;
            VkFormat parent_fmt = pfmt;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                const auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= pend) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % pstride) != 0ull) continue;
                if (SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, pfmt, 0u, false,
                                         rts.view_r32_uint != VK_NULL_HANDLE,
                                         rts.view_e5b9g9r9 != VK_NULL_HANDLE)) {
                    parent_fmt = rts.vk_fmt;
                    found_parent = true;
                    break;
                }
            }
            if (!found_parent) {
                for (const auto& q : passes) {
                    if (q.width != pw || q.height != pw ||
                        (q.rt_layer_stride && q.rt_layer_stride != pstride)) continue;
                    const uint64_t qva = (q.rt_vas[0] != 0) ? q.rt_vas[0] : q.rt_va;
                    if (qva < parent_va || qva >= pend || ((qva - parent_va) % pstride) != 0ull) continue;
                    if (FindVolumeTarget(qva, q, 0u).slot >= 0) continue;
                    const VkFormat qfmt = ResolvePassRtFormat(q, 0u, false);
                    if (SurfaceFmtCompatible(qfmt, false, pfmt, 0u, false, false, false)) {
                        parent_fmt = qfmt;
                        found_parent = true;
                        break;
                    }
                }
            }
            if (!found_parent) return false;
            const int vs = FindOrAllocVolSlot(parent_va, pw, pw, 1u, 3u, parent_fmt, pstride);
            if (vs < 0) return false;
            auto& vl = vol_pool_[vs];
            if (vl.layer_stride == 0ull) vl.layer_stride = pstride;
            const uint64_t eff_ps = vl.layer_stride;
            const uint64_t eff_end = parent_va + 6ull * eff_ps;
            retire_sub_cubes(vs, parent_va, pw, eff_ps);
            uint32_t migrated_face_mask = 0u;
            for (uint32_t k = 1u; k < rt_pool_active_; ++k) {
                auto& rts = rt_pool_[k];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= eff_end) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % eff_ps) != 0ull) continue;
                const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - parent_va) / eff_ps);
                if (face_idx < vl.array_layers && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    ensure_cb();
                    if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        const VkImageSubresourceRange vrng = vl.FullRange();
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        if (ctx_->CmdClearColorImage != nullptr) {
                            VkClearColorValue cv{};
                            ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        }
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = vl.layout;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vl.FullRange();
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    VkImageMemoryBarrier src_b{};
                    src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_b.oldLayout = rts.layout;
                    src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_b.image = rts.image;
                    src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face_idx, 1u};
                    ic.extent = {vl.width, vl.height, 1u};
                    ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    VkImageMemoryBarrier src_ro{};
                    src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    src_ro.image = rts.image;
                    src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &src_ro);
                    rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    vl.MarkLayerMipWritten(face_idx, 0u);
                    if (face_idx < 32u) migrated_face_mask |= (1u << face_idx);
                }
                rts.rt_va = 0ull;
                rts.rt_cpu_va = 0ull;
                rts.last_used_frame = cur_rt_frame;
            }
            if (migrated_face_mask != 0u && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                if (vl.mip_levels > 1u && ctx_->CmdBlitImage != nullptr) {
                    const VkFilter blit_filter = tegra::IsIntegerVkFormat(vl.format) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                    const uint32_t nl = (vl.array_layers < 32u) ? vl.array_layers : 32u;
                    for (uint32_t m = 1u; m < vl.mip_levels; ++m) {
                        const int32_t sw = static_cast<int32_t>((vl.width >> (m - 1u)) > 0u ? (vl.width >> (m - 1u)) : 1u);
                        const int32_t sh = static_cast<int32_t>((vl.height >> (m - 1u)) > 0u ? (vl.height >> (m - 1u)) : 1u);
                        const int32_t dw = static_cast<int32_t>((vl.width >> m) > 0u ? (vl.width >> m) : 1u);
                        const int32_t dh = static_cast<int32_t>((vl.height >> m) > 0u ? (vl.height >> m) : 1u);
                        VkImageMemoryBarrier to_src{};
                        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        to_src.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        to_src.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        to_src.image = vl.image;
                        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0, vl.array_layers};
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                        uint32_t l = 0u;
                        while (l < nl) {
                            if (((migrated_face_mask >> l) & 1u) == 0u || vl.IsEverLayerMipWritten(l, m)) {
                                ++l;
                                continue;
                            }
                            uint32_t l_end = l + 1u;
                            while (l_end < nl &&
                                   ((migrated_face_mask >> l_end) & 1u) != 0u &&
                                   !vl.IsEverLayerMipWritten(l_end, m)) {
                                ++l_end;
                            }
                            const uint32_t l_cnt = l_end - l;
                            VkImageBlit ib{};
                            ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, l, l_cnt};
                            ib.srcOffsets[1] = {sw, sh, 1};
                            ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, l_cnt};
                            ib.dstOffsets[1] = {dw, dh, 1};
                            ctx_->CmdBlitImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, blit_filter);
                            if (m < 8u) {
                                vl.MarkLayerRangeMipWritten(l, l_cnt, m);
                            }
                            l = l_end;
                        }
                    }
                    VkImageMemoryBarrier to_ro[2]{};
                    to_ro[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    to_ro[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    to_ro[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[0].image = vl.image;
                    to_ro[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, vl.mip_levels - 1u, 0, vl.array_layers};
                    to_ro[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    to_ro[1].image = vl.image;
                    to_ro[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, vl.mip_levels - 1u, 1u, 0, vl.array_layers};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 2, to_ro);
                } else {
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = vl.image;
                    to_ro.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_ro);
                }
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            const std::pair<uint64_t, uint64_t> prng{parent_va, eff_end > parent_va ? (eff_end - parent_va) : 0ull};
            if (tex_cache_.InvalidateRanges(&prng, 1u) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            return true;
        };
        const VkFormat p0_fmt = ResolvePassRtFormat(p, 0u, false);
        const auto side = CubeSide(p.width, p.height, VkFormatTexelBpp(p0_fmt));
        // Proactively promote MRT-6 cubemap passes (e.g. IBL env maps baked on earlier frames before sampling)
        if (p.rt_count == 6u && side >= 4u && side <= 512u) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 >= 0x100000ull && !va_in_existing_cube(rva0) && p.rt_vas[1] > rva0) {
                const uint64_t stride = p.rt_vas[1] - rva0;
                const uint32_t cbpp = SurfaceFormatBpp(p0_fmt);
                const uint64_t min_stride = std::max<uint64_t>(
                    0x200ull, ComputeBlockLinearSurfaceBytes(side, side, 1u, 1u, 1u, cbpp, 1u, 1u));
                if (stride >= min_stride && stride <= 0x400000ull) {
                    bool uniform = true;
                    for (uint32_t f = 2u; f < 6u; ++f) {
                        if (p.rt_vas[f] != rva0 + static_cast<uint64_t>(f) * stride) {
                            uniform = false;
                            break;
                        }
                    }
                    if (uniform) {
                        uint32_t cbh = 16u;
                        while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                        const uint64_t mip01_bytes = ComputeBlockLinearSurfaceBytes(
                            side, side, 1u, 1u, 2u, cbpp, cbh, 1u);
                        const uint32_t req_mips = (side <= 1u || stride < mip01_bytes) ? 1u : 0u;
                        const int vs = FindOrAllocVolSlot(rva0, side, side, 1u, 3u, p0_fmt, stride, req_mips);
                        if (vs >= 0 && vol_pool_[vs].layer_stride == 0) {
                            vol_pool_[vs].layer_stride = stride;
                        }
                        continue;
                    }
                }
            }
        }
        // A run of independent square targets can have uniform spacing. The
        // face delta must also agree with Maxwell's array pitch on each pass,
        // and there must be exactly 6 slices (no predecessor slice and no slice >= 6)
        // so 8+ layer 2D arrays or their sub-mips are never misclassified as cubemaps.
        if (p.rt_count == 1u && p.rt_depth <= 1u && !p.rt_is_volume &&
            side >= 4u && side <= 512u && pi + 5u < passes.size()) {
            const uint64_t base = p.rt_vas[0] ? p.rt_vas[0] : p.rt_va;
            if (base >= 0x100000ull && !va_in_existing_vol(base)) {
                const VkFormat fmt = p0_fmt;
                const uint32_t cbpp = SurfaceFormatBpp(fmt);
                const uint64_t min_stride = std::max<uint64_t>(
                    0x200ull, ComputeBlockLinearSurfaceBytes(side, side, 1u, 1u, 1u, cbpp, 1u, 1u));
                const uint64_t mip0_bytes = ComputeBlockLinearSurfaceBytes(
                    side, side, 1u, 1u, 1u, cbpp, 16u, 1u);
                const uint64_t max_cube_stride = std::max<uint64_t>(0x40000ull, 6ull * mip0_bytes + 0x40000ull);
                uint64_t stride = p.rt_layer_stride;
                if (stride > max_cube_stride) stride = 0ull;
                uint32_t faces = 1u;
                bool reject_cube = (p.rt_layer_stride > max_cube_stride);
                if (!reject_cube) {
                    // First discover stride from forward passes if not provided by Maxwell array pitch.
                    if (!stride) {
                        for (size_t pj = pi + 1u; pj < passes.size(); ++pj) {
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va <= base) continue;
                            const uint64_t delta = va - base;
                            if (delta >= min_stride && delta <= max_cube_stride) {
                                stride = delta;
                                break;
                            }
                        }
                    }
                    if (stride >= min_stride && stride <= max_cube_stride) {
                        for (size_t pj = 0u; pj < passes.size(); ++pj) {
                            if (pj == pi) continue;
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va < 0x100000ull) continue;
                            if (q.rt_layer_stride && q.rt_layer_stride != stride) continue;
                            if (va < base) {
                                const uint64_t back = base - va;
                                if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                    reject_cube = true;
                                    break;
                                }
                                continue;
                            }
                            const uint64_t delta = va - base;
                            if ((delta % stride) != 0ull) continue;
                            const uint64_t slice = delta / stride;
                            if (slice >= 6ull && slice < 32ull) {
                                reject_cube = true;
                                break;
                            }
                            if (slice < 6ull) faces |= (1u << slice);
                        }
                        if (!reject_cube && faces == 0x3fu) {
                            // Also verify rt_pool_ holds no predecessor slice or slice >= 6.
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                const auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < 0x100000ull ||
                                    rts.width != p.width || rts.height != p.height ||
                                    rts.vk_fmt != fmt) continue;
                                if (rts.rt_va < base) {
                                    const uint64_t back = base - rts.rt_va;
                                    if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                } else {
                                    const uint64_t delta = rts.rt_va - base;
                                    if ((delta % stride) == 0ull && (delta / stride) >= 6ull && (delta / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (!reject_cube && faces == 0x3fu) {
                    if (side < 16u || !try_promote_parent_cube(base, side, fmt, stride)) {
                        uint32_t cbh = 16u;
                        while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                        const uint64_t mip01_bytes = ComputeBlockLinearSurfaceBytes(
                            side, side, 1u, 1u, 2u, cbpp, cbh, 1u);
                        const uint32_t req_mips = (side <= 1u || stride < mip01_bytes) ? 1u : 0u;
                        const int vs = FindOrAllocVolSlot(base, side, side, 1u, 3u, fmt, stride, req_mips);
                        if (vs >= 0 && !vol_pool_[vs].layer_stride) vol_pool_[vs].layer_stride = stride;
                    }
                    continue;
                }
            }
        }
        uint32_t active_rt_cnt = 0u;
        const uint32_t rcnt_lim = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        for (uint32_t r = 0u; r < rcnt_lim; ++r) {
            const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            if (rva != 0ull) ++active_rt_cnt;
        }
        if (p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 64u) {
            for (uint32_t r = 0u; r < rcnt_lim; ++r) {
                const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                if (rva == 0ull) continue;
                const VkFormat rfmt = (r == 0u) ? p0_fmt : ResolvePassRtFormat(p, r, rva == swapchain_rt_va_);
                (void)FindOrAllocVolSlot(rva, p.width, p.height, p.rt_depth, 2u, rfmt);
            }
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth == 6u &&
                   side >= 4u && side <= 512u) {
            // Keep the existing-cube check inside this branch so an already-allocated cubemap
            // never falls through to the generic rt_depth>=2 (tex_type=5) branch and shadows itself.
            if (!va_in_existing_cube(p.rt_va)) {
                const VkFormat pfmt = p0_fmt;
                if (side < 16u || !try_promote_parent_cube(p.rt_va, side, pfmt, p.rt_layer_stride)) {
                    const int vs = FindOrAllocVolSlot(p.rt_va, side, side, 1u, 3u, pfmt, p.rt_layer_stride);
                    if (vs >= 0) {
                        if (p.rt_layer_stride) vol_pool_[vs].layer_stride = p.rt_layer_stride;
                        if (vol_pool_[vs].layer_stride == 0ull) {
                            uint32_t nm = 1u;
                            if (side >= 16u) {
                                for (uint32_t d = side; d > 1u && nm < 8u; d >>= 1) ++nm;
                            }
                            uint32_t cbh = 16u;
                            while (cbh > 1u && side <= (cbh >> 1) * 8u) cbh >>= 1;
                            TegraMipLevelInfo tmi[16]{};
                            size_t pstride_sz = 0u;
                            ComputeTegraMipLayout(side, side, 1u, 1u, 1u, SurfaceFormatBpp(pfmt),
                                                  cbh, 1u, 0u, nm, false, tmi, &pstride_sz);
                            if (pstride_sz > 0u) {
                                vol_pool_[vs].layer_stride = static_cast<uint64_t>(pstride_sz);
                            } else if (side == 128u) {
                                vol_pool_[vs].layer_stride = 0x16000ull;
                            }
                        }
                        if (side >= 16u) {
                            retire_sub_cubes(vs, p.rt_va, side, vol_pool_[vs].layer_stride);
                        }
                    }
                }
            }
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth >= 2u && p.rt_depth <= 64u &&
                   p.width <= 1024u && p.height <= 1024u) {
            if (!va_in_existing_vol(p.rt_va)) {
                (void)FindOrAllocVolSlot(p.rt_va, p.width, p.height, p.rt_depth, 5u, p0_fmt);
            }
        }
    }

    // Discover per-layer VA stride for compute/IBL/MRT 2D-Array & Cubemap volumes rendered by graphics passes
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        auto& vl = vol_pool_[vs];
        vl.layer_used_mask = 0;
        vl.mip_written_mask = 0;
        if (vl.tex_type != 5u || vl.depth < 2u || vl.layer_views[0] == VK_NULL_HANDLE || vl.layer_stride != 0) continue;
        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const auto& p = passes[pi];
            if (p.width != vl.width || p.height != vl.height) continue;
            const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
            bool found_stride = false;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                if (rva != vl.gpu_va) continue;
                if (r == 0u && p.rt_layer_stride >= 0x1000u && p.rt_layer_stride <= 32u * 1024u * 1024u) {
                    vl.layer_stride = p.rt_layer_stride;
                    found_stride = true;
                    break;
                }
                if (r + 1u < rcnt && p.rt_vas[r + 1u] > rva &&
                    (p.rt_vas[r + 1u] - rva) <= 32ull * 1024 * 1024 &&
                    ResolvePassRtFormat(p, r + 1u, false) == vl.format) {
                    vl.layer_stride = p.rt_vas[r + 1u] - rva;
                    found_stride = true;
                    break;
                }
                if (r == 0u && pi + 1u < passes.size()) {
                    const auto& pn = passes[pi + 1u];
                    const uint64_t nva = (pn.rt_vas[0] != 0) ? pn.rt_vas[0] : pn.rt_va;
                    if (pn.width == vl.width && pn.height == vl.height &&
                        nva > vl.gpu_va && (nva - vl.gpu_va) <= 32ull * 1024 * 1024) {
                        vl.layer_stride = nva - vl.gpu_va;
                        found_stride = true;
                        break;
                    }
                }
            }
            if (found_stride) break;
        }
        if (vl.layer_stride == 0 && vl.width == 128u && vl.height == 128u && vl.array_layers == 6u) {
            vl.layer_stride = 0x16000ull;
        }
    }
    auto matches_vol_layer = [&](uint64_t rva, const PassBatch& pass, uint32_t attachment) {
        const auto target = FindVolumeTarget(rva, pass, attachment);
        if (target.slot < 0) return false;
        vol_pool_[target.slot].last_used_frame = cur_rt_frame;
        vol_pool_[target.slot].last_write_frame = cur_rt_frame;
        return true;
    };

    const bool blit_wsi = BlitsPresent();
    // Per-frame 512-bucket chained hash index over rt_pool_[0..rt_pool_active_-1] so find_or_alloc_rt
    // avoids O(903) linear scans per pass (~135k iterations/frame) while staying 100% in sync.
    int16_t rt_ht_head[512];
    int16_t rt_ht_next[kMaxRtSlots];
    auto rt_ht_bucket = [](uint64_t va) -> uint32_t {
        return static_cast<uint32_t>(((va >> 12) ^ (va >> 21)) & 511u);
    };
    auto rt_ht_rebuild = [&]() {
        std::memset(rt_ht_head, -1, sizeof(rt_ht_head));
        for (int32_t si = static_cast<int32_t>(rt_pool_active_) - 1; si >= 0; --si) {
            const uint64_t rva_i = rt_pool_[si].rt_va;
            if (rva_i != 0 && rt_pool_[si].image != VK_NULL_HANDLE) {
                const uint32_t b = rt_ht_bucket(rva_i);
                rt_ht_next[si] = rt_ht_head[b];
                rt_ht_head[b] = static_cast<int16_t>(si);
            } else {
                rt_ht_next[si] = -1;
            }
        }
    };
    rt_ht_rebuild();
    uint32_t rt_free_hint = 1u;
    auto find_or_alloc_rt = [&](uint64_t rva, uint32_t w, uint32_t h, VkFormat want_fmt, uint8_t want_samples = 1u) -> int {
        if (rva == 0 || (!blit_wsi && rva == swapchain_rt_va_)) return -1;
        const uint8_t eff_samples = (want_samples == 2u || want_samples == 4u || want_samples == 8u) ? want_samples : 1u;
        ResolveFrameState::NormalizeRtDim(w, h);
        if (want_fmt == VK_FORMAT_UNDEFINED) want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const uint64_t est_bytes = static_cast<uint64_t>(w) * h * vk_fmt_bpp(want_fmt) * eff_samples;
        for (int16_t hs = rt_ht_head[rt_ht_bucket(rva)]; hs >= 0; hs = rt_ht_next[hs]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (rt_pool_[s].rt_va == rva && rt_pool_[s].image != VK_NULL_HANDLE &&
                rt_pool_[s].width == w && rt_pool_[s].height == h && rt_pool_[s].samples == eff_samples) {
                if (RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt)) {
                    if (tegra::IsVkFormatSrgb(want_fmt) && !rt_pool_[s].is_srgb && s >= 1u) {
                        if (!EnsureRtSlotSize(s, w, h, want_fmt, true, eff_samples)) {
                            return static_cast<int>(kMaxRtSlots - 1u);
                        }
                        rt_pool_[s].rt_va = rva;
                        rt_pool_[s].rt_cpu_va = guest.TranslateValid(rva);
                        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                        rt_pool_[s].tex.gpu_va = rva;
                        rt_pool_[s].tex_unorm.gpu_va = rva;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                        rt_pool_[s].tex_r32_uint.gpu_va = rva;
                        rt_pool_[s].tex_rgba_storage.gpu_va = rva;
                        rt_pool_[s].tex_srgb.gpu_va = rva;
                    }
                    rt_pool_[s].last_used_frame = cur_rt_frame;
                    rt_pool_[s].scheduled_render_frame = cur_rt_frame;
                    rt_pool_[s].cpu_seeded_storage = false;
                    rt_pool_[s].cpu_seed_dirty = false;
                    for (int16_t dup = rt_ht_head[rt_ht_bucket(rva)]; dup >= 0; dup = rt_ht_next[dup]) {
                        const uint32_t ds = static_cast<uint32_t>(dup);
                        if (ds == s) continue;
                        auto& osl = rt_pool_[ds];
                        if (osl.image != VK_NULL_HANDLE && osl.rt_va == rva &&
                            osl.scheduled_render_frame < cur_rt_frame &&
                            osl.last_render_frame + 1ull < cur_rt_frame &&
                            osl.last_used_frame + 1ull < cur_rt_frame &&
                            !RtVkFmtCompatible(osl.vk_fmt, osl.is_srgb, want_fmt)) {
                            osl.rt_va = 0ull;
                            osl.rt_cpu_va = 0ull;
                            osl.tex.gpu_va = 0ull;
                            osl.tex_unorm.gpu_va = 0ull;
                            osl.tex_e5b9g9r9.gpu_va = 0ull;
                            osl.tex_r32_uint.gpu_va = 0ull;
                            osl.tex_rgba_storage.gpu_va = 0ull;
                            osl.tex_srgb.gpu_va = 0ull;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        }
                    }
                    return static_cast<int>(s);
                }
            }
        }
        int free_slot = -1;
        for (uint32_t s = rt_free_hint; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                free_slot = static_cast<int>(s);
                rt_free_hint = s + 1u;
                break;
            }
        }
        if (free_slot < 0 && rt_free_hint > 1u) {
            for (uint32_t s = 1u; s < rt_free_hint && s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                    free_slot = static_cast<int>(s);
                    rt_free_hint = s + 1u;
                    break;
                }
            }
        }
        uint32_t s = kMaxRtSlots;
        if (free_slot >= 0) {
            s = static_cast<uint32_t>(free_slot);
        } else if (rt_pool_active_ < kMaxRtSlots - 11u) {
            s = rt_pool_active_++;
        } else {
            // Prefer quiescent transients when every slot has an owner.
            uint64_t oldest = UINT64_MAX;
            uint64_t oldest_compact = UINT64_MAX;
            uint32_t compact = kMaxRtSlots;
            for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                const auto& prior = rt_pool_[cand];
                if (prior.last_used_frame + kFramesInFlight >= cur_rt_frame) continue;
                if (prior.CompactGpuResult()) {
                    if (prior.last_used_frame < oldest_compact) {
                        oldest_compact = prior.last_used_frame;
                        compact = cand;
                    }
                } else if (prior.last_used_frame < oldest) {
                    oldest = prior.last_used_frame;
                    s = cand;
                }
            }
            if (s == kMaxRtSlots) s = compact;
            if (s < kMaxRtSlots) RetireRtSlot(s, rt_pool_[s].last_used_frame);
        }
        if (s < kMaxRtSlots - 11u) {
            // Retire superseded dynamic-resolution copies matching or VA-overlapping this large RT
            // (unused since F-2, preserving F-1 temporal history while draining shifted DRS allocations).
            const bool new_large = (w > 256u || h > 256u);
            const uint64_t new_end = rva + est_bytes;
            for (uint32_t old = 1u; old < rt_pool_active_; ++old) {
                if (old == s) continue;
                const auto& osl = rt_pool_[old];
                if (osl.image == VK_NULL_HANDLE || osl.rt_va == 0 || osl.last_used_frame + 1ull >= cur_rt_frame) continue;
                const bool same_va_diff_sz =
                    (osl.rt_va == rva &&
                     (osl.width != w || osl.height != h || osl.samples != eff_samples ||
                      !RtVkFmtCompatible(osl.vk_fmt, osl.is_srgb, want_fmt)));
                bool va_overlap = false;
                if (!same_va_diff_sz && new_large && (osl.width > 256u || osl.height > 256u) &&
                    osl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_end = osl.rt_va + static_cast<uint64_t>(osl.width) * osl.height * vk_fmt_bpp(osl.vk_fmt);
                    va_overlap = (osl.rt_va < new_end && old_end > rva);
                }
                if (same_va_diff_sz || va_overlap) {
                    RetireRtSlot(old, osl.last_used_frame);
                }
            }
            // Unlink any stale non-matching vol_pool_ slot (e.g. a recycled 64x64 cubemap) sitting at this 2D RT VA.
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                auto& ovl = vol_pool_[ovs];
                if (ovl.image == VK_NULL_HANDLE || ovl.gpu_va != rva || ovl.last_used_frame + 1ull >= cur_rt_frame) continue;
                ovl.gpu_va = 0ull;
                ovl.cpu_va = 0ull;
            }
            if (EnsureRtSlotSize(s, w, h, want_fmt, true, eff_samples)) {
                rt_pool_[s].rt_va = rva;
                rt_pool_[s].rt_cpu_va = guest.TranslateValid(rva);
                if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                rt_pool_[s].ever_rendered = false;
                rt_pool_[s].created_frame = 0;
                rt_pool_[s].render_frame_count = 0;
                rt_pool_[s].used_this_frame = false;
                rt_pool_[s].cpu_seeded_storage = false;
                rt_pool_[s].cpu_seed_dirty = false;
                rt_pool_[s].cpu_seed_frame = 0;
                rt_pool_[s].cpu_seed_bytes = 0;
                rt_pool_[s].last_used_frame = cur_rt_frame;
                rt_pool_[s].last_render_frame = 0;
                rt_pool_[s].scheduled_render_frame = cur_rt_frame;
                rt_pool_[s].tex.gpu_va = rva;
                rt_pool_[s].tex_unorm.gpu_va = rva;
                rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                rt_pool_[s].tex_r32_uint.gpu_va = rva;
                        rt_pool_[s].tex_rgba_storage.gpu_va = rva;
                        rt_pool_[s].tex_srgb.gpu_va = rva;
                rt_ht_rebuild();
                return static_cast<int>(s);
            }
        }
        return static_cast<int>(kMaxRtSlots - 1u);
    };
    swapchain_drawn_w_ = 0;
    swapchain_drawn_h_ = 0;
    has_6rt_mrt_pass_ = false;
    uint32_t max_pass_w = 0;
    uint32_t max_pass_h = 0;
    for (int pi = static_cast<int>(passes.size()) - 1; pi >= 0; --pi) {
        auto& p = passes[pi];
        if (p.rt_count == 6u) {
            const uint32_t cbpp = SurfaceFormatBpp(tegra::RenderTargetFormatToVk(p.rt_fmts[0]));
            const uint32_t cside = CubeSide(p.width, p.height, cbpp);
            if (cside >= 4u && cside <= 512u) has_6rt_mrt_pass_ = true;
        }
        if (p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        if (p.zeta_va != 0 && p.width <= 4096u && p.height <= 4096u) {
            if (p.width > max_pass_w) max_pass_w = p.width;
            if (p.height > max_pass_h) max_pass_h = p.height;
        }
        const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        // Track actual drawn viewport extent on swapchain_rt_va_ so titles that draw a smaller
        // resolution (e.g. 2560x1440 or 2880x1620) into a 3840x2160 RT blit the exact drawn area
        // even if PresentClientBuffer omits shown_size.
        if (swapchain_rt_va_ != 0 && p.draw_count > 0) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 == swapchain_rt_va_) {
                for (uint32_t di = p.first_draw; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                    const auto& st = draw_res[di].State();
                    if (!st.has_viewport) continue;
                    const float x1_f = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                    const float y0_f = st.vp_y;
                    const float y1_f = st.vp_y + st.vp_h;
                    const float ymax_f = (y0_f > y1_f) ? y0_f : y1_f;
                    const uint32_t ex_w = (x1_f > 0.5f) ? static_cast<uint32_t>(x1_f + 0.5f) : 0u;
                    const uint32_t ex_h = (ymax_f > 0.5f) ? static_cast<uint32_t>(ymax_f + 0.5f) : 0u;
                    if (ex_w > swapchain_drawn_w_) swapchain_drawn_w_ = ex_w;
                    if (ex_h > swapchain_drawn_h_) swapchain_drawn_h_ = ex_h;
                }
            }
        }
        // Unpad 2D RTs whose Maxwell3D width/height were rounded up to a Tegra 64B GOB
        // (e.g. 32x32 R8_UNORM auto-exposure RT arriving as 64x32, or dynamic-res 2095x1179
        // scene RTs arriving as 2096x1179 across both multi-draw MRT and single-draw passes).
        // Applying this consistently across single-draw, multi-draw, and MRT passes prevents
        // splitting one guest RT VA into two mismatched Vulkan images (e.g. 2096x1179 vs 2095x1179).
        if (p.draw_count >= 1u && !p.rt_is_volume && p.rt_depth <= 1u &&
            p.first_draw < draw_res.size() && draw_res[p.first_draw].State().has_viewport) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 != 0 && rva0 != swapchain_rt_va_ && !matches_vol_layer(rva0, p, 0u)) {
                const auto& st0 = draw_res[p.first_draw].State();
                const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
                const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                          ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                           (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
                if (vp_at_origin) {
                    const VkFormat want_fmt0 = ResolvePassRtFormat(p, 0u, false);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, vk_fmt_bpp(want_fmt0), &lw, &lh);
                    if (lw != p.width || lh != p.height) {
                        bool all_fit = true;
                        const DrawRenderState* prev_st = draw_res[p.first_draw].state;
                        uint32_t prev_dgen = st0.dyn_state_gen;
                        for (uint32_t di = p.first_draw + 1u; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                            const auto& dr = draw_res[di];
                            if (dr.state != nullptr && dr.state == prev_st) continue;
                            prev_st = dr.state;
                            const auto& st = dr.State();
                            if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                            prev_dgen = st.dyn_state_gen;
                            if (!st.has_viewport) continue;
                            const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                            const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                            if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                                all_fit = false;
                                break;
                            }
                        }
                        if (all_fit) {
                            const uint32_t orig_w = p.width;
                            const uint32_t orig_h = p.height;
                            p.width = lw;
                            p.height = lh;
                            for (int pj = pi - 1; pj >= 0; --pj) {
                                auto& prev = passes[pj];
                                const uint64_t prva0 = (prev.rt_vas[0] != 0) ? prev.rt_vas[0] : prev.rt_va;
                                if (prva0 != rva0) continue;
                                if (prev.draw_count != 0) break;
                                if (prev.width == orig_w && prev.height == orig_h &&
                                    !prev.rt_is_volume && prev.rt_depth <= 1u &&
                                    (prev.clear_on_load || prev.rt_clear_mask != 0 || prev.clear_rect_count > 0u)) {
                                    prev.width = lw;
                                    prev.height = lh;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Unify Tegra block-height-padded RT dimensions (up to 16-GOB / 128-row padding, e.g.
        // 1920x1152 vs 1920x1080 on swapchain overlays) when another active 2D pass in this frame
        // (or an existing rt_pool_ slot for a LOAD pass) targets the exact same VA and compatible
        // format at the unpadded height and all viewports of this pass fit inside it.
        if (rcnt == 1u && !p.rt_is_volume && p.rt_depth <= 1u) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 != 0 && (blit_wsi || rva0 != swapchain_rt_va_) && !matches_vol_layer(rva0, p, 0u) &&
                (p.height & 7u) == 0u) {
                const VkFormat want_fmt0 = ResolvePassRtFormat(p, 0u, rva0 == swapchain_rt_va_);
                uint32_t best_h = 0u;
                for (size_t pj = 0; pj < passes.size(); ++pj) {
                    if (static_cast<int>(pj) == pi) continue;
                    const auto& q = passes[pj];
                    if (q.draw_count == 0 && !q.clear_on_load && q.rt_clear_mask == 0 && q.clear_rect_count == 0u) continue;
                    if (q.rt_is_volume || q.rt_depth > 1u) continue;
                    const uint32_t qcnt = (q.rt_count >= 1u && q.rt_count <= 8u) ? q.rt_count : 1u;
                    bool q_matches = false;
                    for (uint32_t qr = 0; qr < qcnt; ++qr) {
                        const uint64_t qrva = (qr == 0 && q.rt_vas[0] == 0) ? q.rt_va : q.rt_vas[qr];
                        if (qrva != rva0) continue;
                        const VkFormat qfmt = ResolvePassRtFormat(q, qr, qrva == swapchain_rt_va_);
                        if (RtVkFmtCompatible(qfmt, tegra::IsVkFormatSrgb(qfmt), want_fmt0)) {
                            q_matches = true;
                            break;
                        }
                    }
                    if (!q_matches) continue;
                    if (q.width == p.width && q.height > 0u && q.height < p.height &&
                        (p.height - q.height) < 128u && q.height > best_h) {
                        best_h = q.height;
                    }
                }
                if (best_h == 0u && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) {
                    for (int16_t hs = rt_ht_head[rt_ht_bucket(rva0)]; hs >= 0; hs = rt_ht_next[hs]) {
                        const auto& sl = rt_pool_[hs];
                        if (sl.rt_va != rva0 || sl.image == VK_NULL_HANDLE) continue;
                        if (!RtVkFmtCompatible(sl.vk_fmt, sl.is_srgb, want_fmt0)) continue;
                        if (sl.width == p.width && sl.height > 0u && sl.height < p.height &&
                            (p.height - sl.height) < 128u && sl.height > best_h) {
                            best_h = sl.height;
                        }
                    }
                }
                if (best_h > 0u) {
                    bool all_fit = true;
                    const DrawRenderState* prev_st = nullptr;
                    uint32_t prev_dgen = 0u;
                    for (uint32_t di = p.first_draw; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                        const auto& dr = draw_res[di];
                        if (dr.state != nullptr && dr.state == prev_st) continue;
                        prev_st = dr.state;
                        const auto& st = dr.State();
                        if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                        prev_dgen = st.dyn_state_gen;
                        if (!st.has_viewport) continue;
                        const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                        const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                        if (x1 > static_cast<float>(p.width) + 0.5f || y1 > static_cast<float>(best_h) + 0.5f) {
                            all_fit = false;
                            break;
                        }
                    }
                    if (all_fit) {
                        p.height = best_h;
                    }
                }
            }
        }
        for (uint32_t r = 0; r < rcnt; ++r) {
            const uint64_t rva = (r == 0 && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            const VkFormat want_fmt = ResolvePassRtFormat(p, r, rva == swapchain_rt_va_);
            if (rva != 0 && (blit_wsi || rva != swapchain_rt_va_) && !matches_vol_layer(rva, p, r)) {
                // Traversal is back-to-front. The last assignment is the earliest producer.
                const int slot = find_or_alloc_rt(rva, p.width, p.height, want_fmt, p.msaa_samples);
                if (slot >= 0) rt_pool_[slot].first_use.first_write = static_cast<uint32_t>(pi);
            }
        }
    }
    // Pre-register RT destinations of GPU-to-GPU image copies (e.g. Fermi2D blit from a 4x1
    // auto-exposure reduction RT into a 1x1 sampled texture that is never itself a 3D RT).
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        bool any_img_copy = false;
        for (const auto& gp : *gpu_copies) {
            if ((gp.kind == GpuCopyKind::Fermi2DBlit || gp.kind == GpuCopyKind::DmaImageCopy) &&
                gp.src_va != 0 && gp.dst_va != 0 && gp.dst_va != gp.src_va && gp.dst_w != 0u && gp.dst_h != 0u) {
                any_img_copy = true;
                break;
            }
        }
        std::vector<uint64_t> pass_depth_vas;
        std::vector<uint64_t> pass_color_vas;
        if (any_img_copy) {
            pass_depth_vas.reserve(passes.size());
            pass_color_vas.reserve(passes.size() * 2u);
            for (const auto& pp : passes) {
                if (pp.zeta_va != 0ull) pass_depth_vas.push_back(pp.zeta_va);
                const uint32_t prc = (pp.rt_count >= 1u && pp.rt_count <= 8u) ? pp.rt_count : 1u;
                for (uint32_t pr = 0u; pr < prc; ++pr) {
                    const uint64_t rva_p = (pr == 0u && pp.rt_vas[0] == 0ull) ? pp.rt_va : pp.rt_vas[pr];
                    if (rva_p != 0ull) pass_color_vas.push_back(rva_p);
                }
            }
            std::sort(pass_depth_vas.begin(), pass_depth_vas.end());
            pass_depth_vas.erase(std::unique(pass_depth_vas.begin(), pass_depth_vas.end()), pass_depth_vas.end());
            std::sort(pass_color_vas.begin(), pass_color_vas.end());
            pass_color_vas.erase(std::unique(pass_color_vas.begin(), pass_color_vas.end()), pass_color_vas.end());
        }
        std::vector<std::pair<uint32_t, uint32_t>> copy_dst_sched;
        auto is_copy_dst_before = [&](uint32_t s, uint32_t before_pass) -> bool {
            for (const auto& entry : copy_dst_sched) {
                if (entry.first == s && entry.second <= before_pass) return true;
            }
            return false;
        };
        for (size_t gi = 0u; any_img_copy && gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w == 0u || gp.dst_h == 0u) continue;
            const bool src_is_pass_depth = std::binary_search(pass_depth_vas.begin(), pass_depth_vas.end(), gp.src_va);
            const bool src_is_pass_color = std::binary_search(pass_color_vas.begin(), pass_color_vas.end(), gp.src_va);
            const bool dst_is_pass_depth = std::binary_search(pass_depth_vas.begin(), pass_depth_vas.end(), gp.dst_va);
            const bool dst_is_pass_color = std::binary_search(pass_color_vas.begin(), pass_color_vas.end(), gp.dst_va);
            // Depth-to-depth GPU copies (e.g. Fermi2D 0xe5 R32_FLOAT blits of Z32 main depth)
            // are handled by depth_pool_ below and must NEVER pre-allocate or stamp a phantom
            // color rt_pool_ slot at dst_va (which would shadow the live depth copy with
            // uninitialized memory via scheduled_render_frame == cur_rt_frame).
            if ((src_is_pass_depth && !src_is_pass_color) || (dst_is_pass_depth && !dst_is_pass_color)) {
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    auto& sl = rt_pool_[s];
                    if (sl.image != VK_NULL_HANDLE && sl.rt_va == gp.dst_va &&
                        !sl.ever_rendered && sl.last_render_frame == 0ull &&
                        sl.scheduled_render_frame < cur_rt_frame) {
                        sl.rt_va = 0ull;
                        sl.rt_cpu_va = 0ull;
                        sl.tex.gpu_va = 0ull;
                        sl.tex_unorm.gpu_va = 0ull;
                        sl.tex_e5b9g9r9.gpu_va = 0ull;
                        sl.tex_r32_uint.gpu_va = 0ull;
                        sl.tex_rgba_storage.gpu_va = 0ull;
                        sl.tex_srgb.gpu_va = 0ull;
                        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                    }
                }
                continue;
            }
            const uint64_t src_cva = (gi < gpu_copy_src_cva_.size()) ? gpu_copy_src_cva_[gi] : 0ull;
            uint64_t src_depth_frame = src_is_pass_depth ? cur_rt_frame : 0ull;
            for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                const uint64_t df = std::max(dl.last_render_frame, dl.scheduled_render_frame);
                if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.src_va && df > src_depth_frame) {
                    src_depth_frame = df;
                }
            }
            int src_s = -1;
            bool src_is_rt = false;
            VkFormat src_vk_fmt = VK_FORMAT_UNDEFINED;
            {
                uint64_t best_src_rf = 0ull;
                bool best_sched = false;
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    const auto& rs = rt_pool_[s];
                    if (rs.rt_va != gp.src_va || rs.image == VK_NULL_HANDLE) continue;
                    const bool src_sched_before =
                        (rs.scheduled_render_frame == cur_rt_frame &&
                         rs.first_use.first_write < gp.before_pass_index) ||
                        is_copy_dst_before(s, gp.before_pass_index);
                    const uint64_t eff_src_rf =
                        std::max<uint64_t>(rs.last_render_frame, src_sched_before ? cur_rt_frame : 0ull);
                    if (!(rs.ever_rendered || rs.last_render_frame > 0ull || src_sched_before)) continue;
                    if (src_depth_frame != 0ull && eff_src_rf < src_depth_frame) continue;
                    if (src_s < 0 || eff_src_rf > best_src_rf ||
                        (eff_src_rf == best_src_rf && src_sched_before && !best_sched)) {
                        src_s = static_cast<int>(s);
                        src_is_rt = true;
                        src_vk_fmt = rs.vk_fmt;
                        best_src_rf = eff_src_rf;
                        best_sched = src_sched_before;
                    }
                }
            }
            if (src_s < 0 && src_cva != 0ull) {
                uint64_t best_src_rf = 0ull;
                bool best_sched = false;
                for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                    const auto& rs = rt_pool_[s];
                    if (rs.rt_cpu_va != src_cva || rs.image == VK_NULL_HANDLE) continue;
                    const bool src_sched_before =
                        (rs.scheduled_render_frame == cur_rt_frame &&
                         rs.first_use.first_write < gp.before_pass_index) ||
                        is_copy_dst_before(s, gp.before_pass_index);
                    const uint64_t eff_src_rf =
                        std::max<uint64_t>(rs.last_render_frame, src_sched_before ? cur_rt_frame : 0ull);
                    if (!(rs.ever_rendered || rs.last_render_frame > 0ull || src_sched_before)) continue;
                    if (src_depth_frame != 0ull && eff_src_rf <= src_depth_frame) continue;
                    if (src_s < 0 || eff_src_rf > best_src_rf ||
                        (eff_src_rf == best_src_rf && src_sched_before && !best_sched)) {
                        src_s = static_cast<int>(s);
                        src_is_rt = true;
                        src_vk_fmt = rs.vk_fmt;
                        best_src_rf = eff_src_rf;
                        best_sched = src_sched_before;
                    }
                }
            }
            if (src_s < 0) {
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.image == VK_NULL_HANDLE) continue;
                    if (vl.gpu_va == gp.src_va ||
                        ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) && vl.CubeCovers(gp.src_va))) {
                        src_s = static_cast<int>(vs);
                        src_vk_fmt = vl.format;
                        break;
                    }
                }
            }
            if (src_s < 0 && src_cva != 0ull) {
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].cpu_va == src_cva && vol_pool_[vs].image != VK_NULL_HANDLE) {
                        src_s = static_cast<int>(vs);
                        src_vk_fmt = vol_pool_[vs].format;
                        break;
                    }
                }
            }
            if (src_s < 0) {
                // If src is not a GPU RT/volume/depth (e.g. CPU-written decoded video surface,
                // including 1920x1080 BGRA8 where DMA dst_w is in bytes = 7680 > kMaxRtDimW)
                // and Stage 1 performed the copy on CPU into guest RAM at dst_va, unlink any
                // stale RT/volume slot at dst_va that was not rendered this frame so tex_cache_
                // uploads the fresh CPU-copied pixels instead of sampling a stale RT.
                bool src_is_depth = false;
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.src_va) {
                        src_is_depth = true;
                        break;
                    }
                }
                if (!src_is_depth && gp.dst_va != swapchain_rt_va_) {
                    bool unlinked_dst = false;
                    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                        auto& sl = rt_pool_[s];
                        if (sl.image != VK_NULL_HANDLE && sl.rt_va == gp.dst_va &&
                            sl.last_render_frame < cur_rt_frame) {
                            sl.rt_va = 0;
                            sl.rt_cpu_va = 0;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            sl.ever_rendered = false;
                            sl.created_frame = 0;
                            sl.render_frame_count = 0;
                            sl.tex.gpu_va = 0;
                            sl.tex_unorm.gpu_va = 0;
                            sl.tex_e5b9g9r9.gpu_va = 0;
                            sl.tex_r32_uint.gpu_va = 0;
                            sl.tex_rgba_storage.gpu_va = 0;
                            sl.tex_srgb.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image != VK_NULL_HANDLE && vl.gpu_va == gp.dst_va &&
                            vl.last_used_frame < cur_rt_frame) {
                            vl.gpu_va = 0;
                            vl.cpu_va = 0;
                            vl.tex.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        auto& dl = depth_pool_[ds];
                        if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.dst_va &&
                            dl.scheduled_render_frame < cur_rt_frame &&
                            dl.last_render_frame < cur_rt_frame) {
                            dl.zeta_va = 0ull;
                            dl.tex.gpu_va = 0ull;
                            dl.tex_array.gpu_va = 0ull;
                            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
                            unlinked_dst = true;
                        }
                    }
                    if (unlinked_dst) {
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        const uint64_t copy_bpp = (gp.bpp > 4u) ? static_cast<uint64_t>(gp.bpp) : 4ull;
                        const uint64_t approx_sz = std::max<uint64_t>(
                            static_cast<uint64_t>(gp.dst_w) * gp.dst_h * copy_bpp, 4096ull);
                        const std::pair<uint64_t, uint64_t> dst_rng{gp.dst_va, approx_sz};
                        tex_cache_.InvalidateRanges(&dst_rng, 1u);
                    }
                }
                continue;
            }
            if (gp.dst_w > kMaxRtDimW || gp.dst_h > kMaxRtDimH) continue;
            bool dst_in_vol = false;
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                const auto& vl = vol_pool_[vs];
                if (vl.image == VK_NULL_HANDLE) continue;
                if ((vl.gpu_va == gp.dst_va && vl.width == gp.dst_w && vl.height == gp.dst_h) ||
                    ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) && vl.CubeCovers(gp.dst_va))) {
                    dst_in_vol = true;
                    break;
                }
            }
            if (dst_in_vol) continue;
            VkFormat dst_fmt = (gp.dst_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.dst_rt_fmt) : VK_FORMAT_UNDEFINED;
            if (dst_fmt == VK_FORMAT_UNDEFINED) dst_fmt = src_vk_fmt;
            uint32_t eff_dst_w = gp.dst_w;
            uint32_t eff_dst_h = gp.dst_h;
            if (gp.kind == GpuCopyKind::DmaImageCopy && gp.bpp == 1u) {
                const uint32_t dbpp = SurfaceFormatBpp(dst_fmt);
                if (dbpp > 1u && (eff_dst_w % dbpp) == 0u && eff_dst_w / dbpp == gp.dst_h) {
                    eff_dst_w /= dbpp;
                }
            }
            if (src_is_rt && src_s >= 0) {
                const auto& sr = rt_pool_[src_s];
                if (gp.src_w == gp.dst_w && gp.src_h == gp.dst_h &&
                    sr.width <= gp.src_w && sr.height <= gp.src_h &&
                    (sr.width < gp.src_w || sr.height < gp.src_h) &&
                    gp.dx0 == 0 && gp.dy0 == 0 && gp.dx1 > 0 && gp.dy1 > 0 &&
                    static_cast<uint32_t>(gp.dx1) == sr.width &&
                    static_cast<uint32_t>(gp.dy1) == sr.height) {
                    eff_dst_w = sr.width;
                    eff_dst_h = sr.height;
                }
            }
            const int dst_s = find_or_alloc_rt(gp.dst_va, eff_dst_w, eff_dst_h, dst_fmt);
            if (dst_s >= 0 && static_cast<uint32_t>(dst_s) < kMaxRtSlots) {
                rt_pool_[dst_s].scheduled_render_frame = cur_rt_frame;
                if (gp.before_pass_index < rt_pool_[dst_s].first_use.first_write) {
                    rt_pool_[dst_s].first_use.first_write = gp.before_pass_index;
                }
                copy_dst_sched.push_back({static_cast<uint32_t>(dst_s), gp.before_pass_index});
            }
        }
    }
    if (max_pass_w > depth_width_ || max_pass_h > depth_height_) {
        EnsureDefaultDepthSize(max_pass_w, max_pass_h);
    }
    const uint64_t t_rt_alloc = prof_tex ? TexProfNowNs() : 0ull;
    // Unpad GOB-padded non-square dynamic-resolution depth buffers (e.g. 864x480 -> 854x480, 432x240 -> 427x240)
    // to match their logical draw viewports so normalized-UV depth sampling in deferred/sky/AO passes aligns 1:1
    // with unpadded color RTs instead of sampling cleared padding texels along the right/bottom edge.
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        auto& p = passes[pi];
        if (p.zeta_va == 0 || p.zeta_layers > 1u || p.draw_count == 0u ||
            p.first_draw >= draw_res.size() || !draw_res[p.first_draw].State().has_viewport) {
            continue;
        }
        const uint32_t zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        const uint32_t zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 64u || zh < 64u || (zw == zh && zw >= 512u)) continue;
        const auto& st0 = draw_res[p.first_draw].State();
        const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
        const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
        const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                  ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                   (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
        if (!vp_at_origin) continue;
        const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
        const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
        const uint32_t vw_gob = ((vw + 15u) / 16u) * 16u;
        const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
        const uint32_t lw = (vw >= 4u && vw < zw && zw <= vw_gob) ? vw : zw;
        const uint32_t lh = (vh >= 4u && vh < zh && zh <= vh_gob) ? vh : zh;
        if (lw == zw && lh == zh) continue;
        bool all_fit = true;
        for (size_t pj = 0; pj < passes.size() && all_fit; ++pj) {
            const auto& q = passes[pj];
            if (q.zeta_va != p.zeta_va) continue;
            const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
            const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
            if (qzw != zw || qzh != zh) continue;
            const DrawRenderState* prev_st = nullptr;
            uint32_t prev_dgen = 0u;
            for (uint32_t di = q.first_draw; di < q.first_draw + q.draw_count && di < draw_res.size(); ++di) {
                const auto& dr = draw_res[di];
                if (dr.state != nullptr && dr.state == prev_st) continue;
                prev_st = dr.state;
                const auto& st = dr.State();
                if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                prev_dgen = st.dyn_state_gen;
                if (!st.has_viewport) continue;
                const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                    all_fit = false;
                    break;
                }
            }
        }
        if (all_fit) {
            for (auto& q : passes) {
                if (q.zeta_va != p.zeta_va) continue;
                const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
                const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
                if (qzw == zw && qzh == zh) {
                    q.zeta_width = static_cast<uint16_t>(lw);
                    q.zeta_height = static_cast<uint16_t>(lh);
                }
            }
        }
    }
    if (gpu_copies != nullptr) {
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.src_va == gp.dst_va) continue;
            uint32_t sw = 0, sh = 0, dw = 0, dh = 0;
            for (const auto& q : passes) {
                if (q.zeta_va == gp.src_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    sw = q.zeta_width;
                    sh = q.zeta_height;
                }
                if (q.zeta_va == gp.dst_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    dw = q.zeta_width;
                    dh = q.zeta_height;
                }
            }
            if (sw > 0u && dw > 0u && (sw != dw || sh != dh)) {
                const uint32_t sc = GobPaddedDimScore(sw, sh, dw, dh, 4u);
                if (sc < 256u) {
                    const uint32_t tw = sw < dw ? sw : dw;
                    const uint32_t th = sh < dh ? sh : dh;
                    for (auto& q : passes) {
                        if ((q.zeta_va == gp.src_va && q.zeta_width == sw && q.zeta_height == sh) ||
                            (q.zeta_va == gp.dst_va && q.zeta_width == dw && q.zeta_height == dh)) {
                            q.zeta_width = static_cast<uint16_t>(tw);
                            q.zeta_height = static_cast<uint16_t>(th);
                        }
                    }
                }
            }
        }
    }
    // Persist depth_pool_ slots across frames (by zeta_va) so the 38 MiB 3072x3072x3 sun shadow array
    // is NEVER destroyed and re-allocated when pass order shifts!
    constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
    const uint32_t depth_scan_lim = (depth_pool_active_ < kMaxNormalDepthSlots)
                                        ? depth_pool_active_ : kMaxNormalDepthSlots;
    auto is_square_depth_array_slot = [](const DepthSlot& dl, uint32_t zw, uint32_t zh, VkFormat fmt) {
        return dl.zeta_va != 0 && dl.width == zw && dl.height == zh && dl.vk_fmt == fmt &&
               dl.mip_levels == 1u && dl.layers <= 8u && dl.layer_mip_views.empty();
    };
    auto matches_prereg_depth_array = [&](const PassBatch& p, uint32_t zw, uint32_t zh) {
        for (uint32_t s = 0; s < depth_scan_lim; ++s) {
            const auto& dl = depth_pool_[s];
            if ((dl.vk_fmt == VK_FORMAT_D16_UNORM || dl.layers > 8u || dl.mip_levels > 1u) && dl.layer_stride > 0 &&
                p.zeta_va >= dl.zeta_va &&
                p.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
                for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                    const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                    const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                    if (rem == dl.mip_offsets[m] && zw == mw && zh == mh) return true;
                }
            }
        }
        return false;
    };
    // Pre-pass: refine layer_stride via GCD across all square depth-only passes on this frame
    // (preferring the lowest base.zeta_va) before rewriting any pass zeta_va/zeta_layer.
    struct FrameDepthBase {
        uint64_t zeta_va = 0;
        uint64_t layer_stride = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    };
    constexpr uint32_t kMaxFrameDepthBases = 32u;
    FrameDepthBase frame_depth_bases[kMaxFrameDepthBases]{};
    uint32_t frame_depth_base_count = 0u;
    for (const auto& p : passes) {
        if (p.zeta_va == 0 || p.HasAnyColorRt()) continue;
        uint32_t zw = 0, zh = 0;
        VkFormat want_dfmt = VK_FORMAT_UNDEFINED;
        calc_depth_shape(p, zw, zh, want_dfmt);
        if (zw < 1024u || zh < 1024u || zw != zh) continue;
        if (matches_prereg_depth_array(p, zw, zh)) continue;
        const uint64_t min_stride = MinDepthArrayLayerStride(zw, zh, want_dfmt);
        int best_s = -1;
        uint64_t best_va = UINT64_MAX;
        uint64_t best_stride = 0;
        for (uint32_t s = 0; s < depth_scan_lim; ++s) {
            const auto& dl = depth_pool_[s];
            if (!is_square_depth_array_slot(dl, zw, zh, want_dfmt)) continue;
            if (dl.image == VK_NULL_HANDLE || dl.zeta_va >= p.zeta_va) continue;
            uint64_t cand_stride = 0;
            if (!TryRefineDepthLayerStride(dl.layer_stride, p.zeta_va - dl.zeta_va, min_stride,
                                           p.zeta_layer, MaxUsedDepthLayer(dl.layer_used_mask), cand_stride)) {
                continue;
            }
            if (dl.zeta_va < best_va) {
                best_va = dl.zeta_va;
                best_s = static_cast<int>(s);
                best_stride = cand_stride;
            }
        }
        if (best_s >= 0) {
            auto& dl = depth_pool_[best_s];
            if (best_stride != dl.layer_stride) {
                if (dl.layer_stride != 0ull) {
                    const uint64_t old_stride = dl.layer_stride;
                    dl.layer_used_mask = RescaleDepthLayerMask(dl.layer_used_mask, old_stride / best_stride);
                    dl.ever_layer_used_mask = RescaleDepthLayerMask(dl.ever_layer_used_mask, old_stride / best_stride);
                    platform::Log("gpu_rec: refined depth_pool_[%d] va=0x%llx %ux%u layer_stride 0x%llx -> 0x%llx (diff=0x%llx)",
                                  best_s, static_cast<unsigned long long>(dl.zeta_va), zw, zh,
                                  static_cast<unsigned long long>(old_stride),
                                  static_cast<unsigned long long>(best_stride),
                                  static_cast<unsigned long long>(p.zeta_va - dl.zeta_va));
                }
                dl.layer_stride = best_stride;
            }
            continue;
        }
        // Track cold-start clusters on this frame so out-of-order layers refine via GCD before allocation.
        int best_fb = -1;
        uint64_t best_fb_va = UINT64_MAX;
        uint64_t best_fb_stride = 0;
        for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
            const auto& fb = frame_depth_bases[fi];
            if (fb.width != zw || fb.height != zh || fb.vk_fmt != want_dfmt || fb.zeta_va >= p.zeta_va) continue;
            uint64_t cand_stride = 0;
            if (!TryRefineDepthLayerStride(fb.layer_stride, p.zeta_va - fb.zeta_va, min_stride,
                                           p.zeta_layer, 0u, cand_stride)) {
                continue;
            }
            if (fb.zeta_va < best_fb_va) {
                best_fb_va = fb.zeta_va;
                best_fb = static_cast<int>(fi);
                best_fb_stride = cand_stride;
            }
        }
        if (best_fb >= 0) {
            frame_depth_bases[best_fb].layer_stride = best_fb_stride;
        } else if (frame_depth_base_count < kMaxFrameDepthBases) {
            bool exists = false;
            for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
                if (frame_depth_bases[fi].zeta_va == p.zeta_va &&
                    frame_depth_bases[fi].width == zw &&
                    frame_depth_bases[fi].height == zh &&
                    frame_depth_bases[fi].vk_fmt == want_dfmt) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                frame_depth_bases[frame_depth_base_count++] = {p.zeta_va, 0ull, zw, zh, want_dfmt};
            }
        }
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        depth_pool_[s].layer_used_mask = 0;
    }
    DepthPlan<kMaxDepthSlots> depth_plan;
    for (auto& p : passes) {
        if (p.zeta_va == 0) continue;
        uint32_t zw = 0, zh = 0;
        VkFormat want_dfmt = VK_FORMAT_UNDEFINED;
        calc_depth_shape(p, zw, zh, want_dfmt);
        uint32_t zl = p.zeta_layers >= 1u ? p.zeta_layers : 1u;
        if (static_cast<uint32_t>(p.zeta_layer) + 1u > zl) zl = static_cast<uint32_t>(p.zeta_layer) + 1u;
        if (!p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 8u && p.rt_depth > zl) zl = p.rt_depth;
        int found = -1;
        // 0. Match any pre-registered GPU multi-layer / multi-mip depth array (e.g. 512x512x101 4-mip Z16 static world shadows
        //    or 1600x1600x3 D16 CSM cascades)
        for (uint32_t s = 0; s < depth_pool_active_; ++s) {
            const auto& dl = depth_pool_[s];
            if (dl.vk_fmt == want_dfmt && (dl.vk_fmt == VK_FORMAT_D16_UNORM || dl.layers > 8u || dl.mip_levels > 1u) && dl.layer_stride > 0 &&
                p.zeta_va >= dl.zeta_va &&
                p.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                const uint32_t lyr = static_cast<uint32_t>(diff / dl.layer_stride);
                const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
                for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                    const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                    const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                    if (rem == dl.mip_offsets[m] && zw == mw && zh == mh) {
                        p.zeta_va = dl.zeta_va;
                        p.zeta_layer = static_cast<uint16_t>(lyr);
                        p.zeta_mip = static_cast<uint8_t>(m);
                        found = static_cast<int>(s);
                        break;
                    }
                }
                if (found >= 0) break;
            }
        }
        // Prefer the lowest covering base.zeta_va <= p.zeta_va for square depth-only shadow arrays
        // so orphaned sub-layer slots never steal cascades from the parent array slot.
        if (found < 0 && !p.HasAnyColorRt() && zw >= 1024u && zh >= 1024u && zw == zh) {
            const uint64_t min_stride = MinDepthArrayLayerStride(zw, zh, want_dfmt);
            uint64_t best_va = UINT64_MAX;
            for (uint32_t s = 0; s < depth_pool_active_ && s < kMaxNormalDepthSlots; ++s) {
                const auto& dl = depth_pool_[s];
                if (!is_square_depth_array_slot(dl, zw, zh, want_dfmt)) continue;
                if (dl.zeta_va > p.zeta_va) continue;
                if (dl.zeta_va == p.zeta_va) {
                    if (dl.zeta_va < best_va) {
                        best_va = dl.zeta_va;
                        found = static_cast<int>(s);
                    }
                    continue;
                }
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                if (diff < min_stride || diff > 64ull * 1024 * 1024) continue;
                uint64_t eff_stride = dl.layer_stride;
                if (eff_stride == 0ull) {
                    if (diff > 32ull * 1024 * 1024) continue;
                    eff_stride = diff;
                }
                if ((diff % eff_stride) == 0ull && (diff / eff_stride) + p.zeta_layer < 8ull) {
                    if (dl.zeta_va < best_va) {
                        best_va = dl.zeta_va;
                        found = static_cast<int>(s);
                    }
                }
            }
            if (found >= 0) {
                auto& dl = depth_pool_[found];
                if (p.zeta_va > dl.zeta_va) {
                    const uint64_t diff = p.zeta_va - dl.zeta_va;
                    if (dl.layer_stride == 0ull && diff <= 32ull * 1024 * 1024) {
                        dl.layer_stride = diff;
                    }
                    const uint64_t lyr = (diff / dl.layer_stride) + p.zeta_layer;
                    p.zeta_va = dl.zeta_va;
                    p.zeta_layer = static_cast<uint16_t>(lyr);
                    if (static_cast<uint32_t>(lyr) + 1u > zl) zl = static_cast<uint32_t>(lyr) + 1u;
                }
            }
        }
        const uint8_t want_dsamp = (p.msaa_samples == 2u || p.msaa_samples == 4u || p.msaa_samples == 8u) ? p.msaa_samples : 1u;
        for (uint32_t s = 0; found < 0 && s < depth_pool_active_; ++s) {
            if (depth_pool_[s].zeta_va == p.zeta_va &&
                depth_pool_[s].width == zw && depth_pool_[s].height == zh &&
                depth_pool_[s].vk_fmt == want_dfmt && depth_pool_[s].samples == want_dsamp) {
                found = static_cast<int>(s);
                break;
            }
        }
        if (found >= 0) {
            auto& dl = depth_pool_[found];
            dl.last_used_frame = cur_rt_frame;
            if (p.draw_count > 0u || p.clear_depth || p.clear_stencil) {
                dl.scheduled_render_frame = cur_rt_frame;
            }
            if (p.zeta_fmt != 0u) dl.guest_zeta_fmt = p.zeta_fmt;
            if (dl.mip_levels == 1u && dl.layers <= 8u && dl.layer_mip_views.empty()) {
                const uint32_t nl = zl > dl.layers ? zl : dl.layers;
                if (!dl.image || dl.layers < nl)
                    depth_plan.Request(static_cast<uint32_t>(found), nl);
            }
        } else {
            // Retire superseded dynamic-resolution transient depths matching or VA-overlapping this depth
            const bool new_dp_large = (zw > 256u || zh > 256u);
            const uint64_t new_dp_bpp = (want_dfmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
            const uint64_t new_dp_end = p.zeta_va + static_cast<uint64_t>(zw) * zh * new_dp_bpp * zl;
            for (uint32_t old = 0u; old < depth_pool_active_; ++old) {
                const auto& odl = depth_pool_[old];
                if (odl.image == VK_NULL_HANDLE || odl.zeta_va == 0 ||
                    odl.mip_levels > 1u || !odl.layer_mip_views.empty() ||
                    (odl.vk_fmt == VK_FORMAT_D16_UNORM && (odl.layers > 1u || odl.layer_stride > 0ull)) ||
                    odl.last_used_frame >= cur_rt_frame) continue;
                const bool same_va_diff_shape =
                    (odl.zeta_va == p.zeta_va &&
                     (odl.width != zw || odl.height != zh || odl.vk_fmt != want_dfmt || odl.samples != want_dsamp));
                bool va_overlap = false;
                if (!same_va_diff_shape && new_dp_large && (odl.width > 256u || odl.height > 256u) &&
                    odl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_bpp = (odl.vk_fmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
                    const uint64_t old_dp_end = odl.zeta_va + static_cast<uint64_t>(odl.width) * odl.height * old_bpp * odl.layers;
                    va_overlap = (odl.zeta_va < new_dp_end && old_dp_end > p.zeta_va);
                }
                if (same_va_diff_shape || va_overlap) {
                    RetireDepthSlot(old, odl.last_used_frame);
                }
            }
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                uint64_t init_stride = 0ull;
                for (uint32_t fi = 0; fi < frame_depth_base_count; ++fi) {
                    if (frame_depth_bases[fi].zeta_va == p.zeta_va &&
                        frame_depth_bases[fi].width == zw &&
                        frame_depth_bases[fi].height == zh &&
                        frame_depth_bases[fi].vk_fmt == want_dfmt) {
                        init_stride = frame_depth_bases[fi].layer_stride;
                        break;
                    }
                }
                depth_pool_[s].zeta_va = p.zeta_va;
                depth_pool_[s].layer_stride = init_stride;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                if (p.draw_count > 0u || p.clear_depth || p.clear_stencil) {
                    depth_pool_[s].scheduled_render_frame = cur_rt_frame;
                }
                // Publish only the guest identity while discovering layers.
                // No image binding can escape until Apply below.
                depth_pool_[s].width = zw;
                depth_pool_[s].height = zh;
                depth_pool_[s].vk_fmt = want_dfmt;
                depth_pool_[s].samples = want_dsamp;
                depth_pool_[s].guest_zeta_fmt = p.zeta_fmt;
                depth_plan.Request(s, zl);
            }
        }
    }
    if (depth_reservation.Pending() && !depth_plan.Contains([&](uint32_t s, uint32_t layers) {
            const auto& dl = depth_pool_[s];
            return depth_reservation.Matches(dl.zeta_va, dl.width, dl.height, layers, dl.vk_fmt);
        })) {
        // Layer discovery or alias resolution changed the request.
        depth_reservation.Reset();
    }
    depth_plan.Apply([&](uint32_t s) {
        const auto& dl = depth_pool_[s];
        return uint64_t{dl.width} * dl.height * (dl.vk_fmt == VK_FORMAT_D16_UNORM ? 2u : 8u);
    }, [&](uint32_t s, uint32_t layers) {
        auto& dl = depth_pool_[s];
        if (!EnsureDepthSlot(s, dl.width, dl.height, layers, dl.vk_fmt, &depth_reservation, dl.samples)) {
            // Do not leave a slot with a guest identity but no backing.
            RetireDepthSlot(s, cur_rt_frame);
        }
    });
    depth_reservation.Reset();
    // Absorb/retire orphaned same-shape depth_pool_ sub-slots covered by a live parent shadow array.
    for (uint32_t b = 0u; b < depth_pool_active_ && b < kMaxNormalDepthSlots; ++b) {
        const auto& base = depth_pool_[b];
        if (base.image == VK_NULL_HANDLE || base.zeta_va == 0 || base.last_used_frame != cur_rt_frame ||
            base.layers < 2u || base.layers > 8u || base.layer_stride == 0ull ||
            base.mip_levels != 1u || !base.layer_mip_views.empty() ||
            base.width < 1024u || base.height < 1024u || base.width != base.height) {
            continue;
        }
        const uint64_t span = static_cast<uint64_t>(base.layers) * base.layer_stride;
        for (uint32_t sub = 0u; sub < depth_pool_active_ && sub < kMaxNormalDepthSlots; ++sub) {
            if (sub == b) continue;
            const auto& odl = depth_pool_[sub];
            if (odl.zeta_va == 0 || odl.last_used_frame >= cur_rt_frame ||
                odl.width != base.width || odl.height != base.height || odl.vk_fmt != base.vk_fmt ||
                odl.mip_levels != 1u || !odl.layer_mip_views.empty()) {
                continue;
            }
            if (odl.zeta_va > base.zeta_va &&
                (odl.zeta_va - base.zeta_va) < span &&
                ((odl.zeta_va - base.zeta_va) % base.layer_stride) == 0ull) {
                platform::Log("gpu_rec: absorbed orphaned depth_pool_[%u] va=0x%llx %ux%ux%u into slot=%u va=0x%llx (L=%u lstr=0x%llx)",
                              sub, static_cast<unsigned long long>(odl.zeta_va),
                              odl.width, odl.height, odl.layers,
                              b, static_cast<unsigned long long>(base.zeta_va),
                              base.layers, static_cast<unsigned long long>(base.layer_stride));
                RetireDepthSlot(sub, odl.last_used_frame);
            }
        }
    }
    // Pre-register depth_pool_ destinations of GPU-to-GPU depth copies/downsamples (e.g. 2095x1179 -> 368x202
    // Hi-Z occlusion depth target sampled by compute shaders without ever being bound as a 3D pass zeta_va).
    if (gpu_copies != nullptr) {
        constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w < 16u || gp.dst_h < 16u || gp.dst_w > kMaxRtDimW || gp.dst_h > kMaxRtDimH) continue;
            int src_d = -1;
            int best_src_rank = -1;
            uint32_t best_src_score = UINT32_MAX;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.src_va ||
                    dl.vk_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) continue;
                const uint32_t sc = (gp.src_w > 0u && gp.src_h > 0u)
                                        ? GobPaddedDimScore(dl.width, dl.height, gp.src_w, gp.src_h, 4u)
                                        : 0u;
                const int rank = (dl.last_used_frame == cur_rt_frame ? 2 : 0) + (sc < 256u ? 1 : 0);
                if (src_d < 0 || rank > best_src_rank || (rank == best_src_rank && sc < best_src_score)) {
                    src_d = static_cast<int>(ds);
                    best_src_rank = rank;
                    best_src_score = sc;
                }
            }
            if (src_d < 0) continue;
            // Match unpadded DRS source dimensions on 1:1 depth copies so CmdCopyImage stays exact.
            uint32_t want_dst_w = gp.dst_w;
            uint32_t want_dst_h = gp.dst_h;
            if (gp.src_w == gp.dst_w && gp.src_h == gp.dst_h &&
                GobPaddedDimScore(depth_pool_[src_d].width, depth_pool_[src_d].height, gp.src_w, gp.src_h, 4u) < 256u) {
                want_dst_w = depth_pool_[src_d].width;
                want_dst_h = depth_pool_[src_d].height;
            }
            int dst_d = -1;
            // Prefer a 3D pass depth slot already bound on THIS frame (e.g. unpadded 854x480 DRS
            // viewport while Tegra block-linear copy reports GOB-aligned 864x480) before matching
            // any older GOB-padded slot.
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image != VK_NULL_HANDLE && dl.zeta_va == gp.dst_va &&
                    dl.last_used_frame == cur_rt_frame &&
                    GobPaddedDimScore(dl.width, dl.height, gp.dst_w, gp.dst_h, 4u) < 256u) {
                    dst_d = static_cast<int>(ds);
                    break;
                }
            }
            if (dst_d < 0) {
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.dst_va &&
                        depth_pool_[ds].width == want_dst_w && depth_pool_[ds].height == want_dst_h) {
                        dst_d = static_cast<int>(ds);
                        depth_pool_[ds].last_used_frame = cur_rt_frame;
                        depth_pool_[ds].scheduled_render_frame = cur_rt_frame;
                        break;
                    }
                }
            }
            if (dst_d >= 0) continue;
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                depth_pool_[s].zeta_va = gp.dst_va;
                depth_pool_[s].layer_stride = 0;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                depth_pool_[s].scheduled_render_frame = cur_rt_frame;
                depth_pool_[s].guest_zeta_fmt = depth_pool_[src_d].guest_zeta_fmt;
                if (EnsureDepthSlot(s, want_dst_w, want_dst_h, 1u)) {
                    depth_pool_[s].tex.gpu_va = gp.dst_va;
                    depth_pool_[s].tex_array.gpu_va = gp.dst_va;
                }
            }
        }
    }

    // Per-frame direct-mapped TIC cache (4096 slots): epoch-stamped for zero memset cost
    using TicFrameSlot = ResolveSurface::TicFrameSlot;
    static TicFrameSlot s_tic_cache[4096];
    static uint32_t s_frame_cache_epoch = 0;
    using TscFrameSlot = ResolveFrameState::TscFrameSlot;
    static TscFrameSlot s_tsc_cache[1024];
    // SsboArena reaping and LRU trimming ran at the top of ResolveDrawTextures.

    using SsboFrameSlot = ResolveFrameState::SsboFrameSlot;
    static SsboFrameSlot s_ssbo_cache[1024];
    if (++s_frame_cache_epoch == 0) {
        std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
        std::memset(s_tsc_cache, 0, sizeof(s_tsc_cache));
        std::memset(s_ssbo_cache, 0, sizeof(s_ssbo_cache));
        s_frame_cache_epoch = 1;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    {
        static uint32_t s_last_resolve_pol_gen = 0u;
        const uint32_t cur_pol_gen = hot::GlobalHotLoader().ActiveGen(hot::HotSlot::ResolvePolicy);
        if (cur_pol_gen != s_last_resolve_pol_gen) {
            s_last_resolve_pol_gen = cur_pol_gen;
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
#endif

    ResolveFrameState frame{
        guest, {passes, draws, draw_res, computes},
        {s_tic_cache, s_tsc_cache, s_ssbo_cache, s_frame_cache_epoch},
        cb_open, translate_span_ts, gpu_copies, dma_invals, publish_geometry, constants,
        occ_queries, n, cur_rt_frame, cur_frame32, constants_ready, has_computes,
        overlap_const_with_compute, prof_tex};
    frame.stats.t_tex0 = t_tex0;
    frame.stats.t_rt_reap = t_rt_reap;
    frame.stats.t_rt_alloc = t_rt_alloc;

    PreSyncDrawResources(frame);
    ResolveSerialBindings(frame);
    ResolveDrawBuffers(frame);
    PrepareDrawReadbacks(frame);

    // Clear promoted dirty pages (CAS 2 -> 0) BEFORE waking Guest CPU so concurrent Frame F+1 writes stay 1.
    FinishDirtyPageSnapshot();

    // All per-frame guest RAM reads and pending_ssbo_readback_[fslot] classification (needed by
    // PublishFrameSemaphores) are complete — wake PresentClientBuffer BEFORE vkQueueSubmit(upload_cb_).
    const uint64_t t_snap = TexProfNowNs();
    CloseSnapshotWindow();
    if (on_guest_snap_done != nullptr) {
        on_guest_snap_done(user);
    }
    const uint64_t t_after_wake = prof_tex ? TexProfNowNs() : 0ull;
    CompleteDrawSnapshot(frame, t_snap, t_after_wake, on_post_snap_drain, on_post_drain_ready);
}

// ResolveComputeDispatches lives in gpu/parallel_recorder_resolve_cs.cpp.

void ParallelRecorder::RunPostSubmitMaintenance(bool allow_ubo_trim) {
    if (!post_maint_pending_) return;
    post_maint_pending_ = false;
    const uint64_t cur_rt_frame = post_maint_rt_frame_;
    const uint32_t cur_frame32 = post_maint_frame32_;
    {
        if (!retired_rts_.empty()) {
            const uint32_t kMaxRtReaps = (retired_rts_.size() > 16u) ? 24u : 8u;
            const uint64_t rt_reap_delay = (retired_rts_.size() > 8u) ? 3ull : 4ull;
            uint32_t reaped = 0u;
            size_t w = 0;
            for (size_t i = 0; i < retired_rts_.size(); ++i) {
                auto& rr = retired_rts_[i];
                const bool can_reap = (rr.arena_id >= 0) || (reaped < kMaxRtReaps);
                if (can_reap && rr.retire_frame + rt_reap_delay <= cur_rt_frame) {
                    DestroyRetiredRt(rr);
                    ++reaped;
                } else {
                    retired_rts_[w++] = rr;
                }
            }
            if (reaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_rts_.resize(w);
        }
        if (!retired_depths_.empty()) {
            const uint32_t kMaxDepthReaps = (retired_depths_.size() > 8u) ? 8u : 4u;
            const uint64_t dp_reap_delay = (retired_depths_.size() > 4u) ? 3ull : 4ull;
            uint32_t dreaped = 0u;
            size_t dw = 0;
            for (size_t i = 0; i < retired_depths_.size(); ++i) {
                auto& rd = retired_depths_[i];
                const bool can_dreap = (rd.arena_id >= 0) || (dreaped < kMaxDepthReaps);
                if (can_dreap && rd.retire_frame + dp_reap_delay <= cur_rt_frame) {
                    DestroyRetiredDepth(rd);
                    ++dreaped;
                } else {
                    if (dw != i) retired_depths_[dw] = std::move(rd);
                    ++dw;
                }
            }
            if (dreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_depths_.resize(dw);
        }
        if (!retired_vols_.empty()) {
            uint32_t vreaped = 0u;
            size_t vw = 0;
            for (size_t i = 0; i < retired_vols_.size(); ++i) {
                auto& rv = retired_vols_[i];
                if (vreaped < 4u && rv.retire_frame + 4ull <= cur_rt_frame) {
                    DestroyRetiredVol(rv);
                    ++vreaped;
                } else {
                    retired_vols_[vw++] = rv;
                }
            }
            if (vreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_vols_.resize(vw);
        }
        if ((cur_rt_frame & 7u) == 0u) {
            uint64_t rt_dm_free = UINT64_MAX, rt_dm_largest = UINT64_MAX;
            const bool have_rt_dm = platform::GetCachedDmStats(&rt_dm_free, &rt_dm_largest);
            const uint64_t dm_low_bytes = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const uint64_t dm_high_bytes = std::max<uint64_t>(
                dm_low_bytes, static_cast<uint64_t>(HOT_PARAM(dm_pressure_high_mib)) << 20);
            static bool s_rt_overflow_press = false;
            if (have_rt_dm) {
                if (s_rt_overflow_press) {
                    if (rt_dm_free > dm_high_bytes && rt_dm_largest >= (32ull << 20)) s_rt_overflow_press = false;
                } else if (rt_dm_free < dm_low_bytes || rt_dm_largest < (32ull << 20)) {
                    s_rt_overflow_press = true;
                }
            }
            const bool rt_overflow_pressure = (rt_arena_count_ > 2u) && have_rt_dm && s_rt_overflow_press;
            const bool rt_high_pressure =
                (rt_arena_count_ > 2u) && have_rt_dm &&
                (rt_dm_free < (512ull << 20) || rt_dm_largest < (16ull << 20));
            uint32_t live_transient_depths = 0u;
            for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                const auto& dl = depth_pool_[s];
                if (dl.zeta_va != 0 && dl.image != VK_NULL_HANDLE && dl.mip_levels <= 1u &&
                    dl.layer_mip_views.empty() &&
                    !(dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull))) {
                    ++live_transient_depths;
                }
            }
            {
                const bool tight_dp_reap = (live_transient_depths > 24u || depth_pool_active_ > 48u || rt_overflow_pressure);
                const uint64_t dp_retire_age = (depth_pool_active_ > 96u) ? 90ull : 120ull;
                uint32_t dp_evicted = 0;
                for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                    const auto& dl = depth_pool_[s];
                    if (dl.zeta_va == 0 || dl.image == VK_NULL_HANDLE) continue;
                    const bool is_static_shadow =
                        (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                         (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                    if (tight_dp_reap) {
                        uint64_t base_age = dp_retire_age;
                        if (rt_overflow_pressure && dl.arena_id >= 2) {
                            base_age = rt_high_pressure ? 16ull : 45ull;
                        }
                        const uint64_t eff_age = is_static_shadow ? std::max<uint64_t>(base_age, 240ull) : base_age;
                        if (dl.last_used_frame + eff_age < cur_rt_frame) {
                            RetireDepthSlot(s, dl.last_used_frame);
                            ++dp_evicted;
                        }
                    } else if (!is_static_shadow) {
                        const uint64_t last_ren = std::max(dl.last_render_frame, dl.scheduled_render_frame);
                        if (last_ren + 600ull < cur_rt_frame && dl.last_used_frame + 120ull < cur_rt_frame) {
                            RetireDepthSlot(s, dl.last_used_frame);
                            ++dp_evicted;
                        }
                    }
                }
                if (dp_evicted > 0u) {
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                while (depth_pool_active_ > 0 && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                if (dp_evicted >= 2u) {
                    platform::Log("gpu_rec: retired %u stale depth_pool slots (active=%u)", dp_evicted, depth_pool_active_);
                }
            }
            const uint64_t rt_retire_grace = static_cast<uint64_t>(HOT_PARAM(rt_retire_grace_frames));
            uint32_t rt_evicted = 0;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                auto& sl = rt_pool_[s];
                if (!sl.rt_va && !sl.image) continue;
                uint64_t grace = sl.rt_va ? rt_retire_grace : 4ull;
                if (rt_overflow_pressure && sl.rt_va != 0ull && sl.arena_id >= 2 &&
                    (sl.width > 256u || sl.height > 256u)) {
                    grace = rt_high_pressure ? 30ull : (rt_arena_count_ >= 7u ? 45ull : 90ull);
                }
                if (sl.CanReclaim(cur_rt_frame, grace)) {
                    RetireRtSlot(s, rt_pool_[s].last_used_frame);
                    ++rt_evicted;
                }
            }
            if (rt_evicted > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            ReapQuiescentRtArenaImages(cur_rt_frame);
            while (rt_pool_active_ > 1u && rt_pool_[rt_pool_active_ - 1u].rt_va == 0 &&
                   rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --rt_pool_active_;
            }
            if (rt_evicted >= 8u) {
                platform::Log("gpu_rec: retired %u stale rt_pool slots (active=%u)", rt_evicted, rt_pool_active_);
            }
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                if (vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].gpu_va == 0ull &&
                    vol_pool_[vs].last_used_frame + 4ull < cur_rt_frame) {
                    RetireVolSlot(vs, cur_rt_frame);
                }
            }
            while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --vol_pool_active_;
            }
            if ((cur_rt_frame & 15u) == 0u && vol_pool_active_ > 0u) {
                uint32_t live_transient = 0u;
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge()) ++live_transient;
                }
                uint64_t vol_dm_free = UINT64_MAX;
                const bool vol_dm_press =
                    platform::GetCachedDmStats(&vol_dm_free) && vol_dm_free < dm_low_bytes;
                if (live_transient > 12u || (vol_dm_press && live_transient > 0u)) {
                    const uint64_t vol_age = (live_transient > 24u) ? 90ull
                                           : (live_transient > 12u) ? 180ull
                                                                    : rt_retire_grace;
                    uint32_t vol_evicted = 0u;
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        if (vol_pool_[vs].IsTransientLarge() &&
                            vol_pool_[vs].last_used_frame + vol_age < cur_rt_frame) {
                            RetireVolSlot(vs, cur_rt_frame);
                            ++vol_evicted;
                        }
                    }
                    if (vol_evicted > 0u) {
                        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                        while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                            --vol_pool_active_;
                        }
                        platform::Log("gpu_rec: retired %u stale transient vol_pool slots (active=%u)", vol_evicted, vol_pool_active_);
                    }
                }
            }
        }
        const uint32_t post_tex_gen = tex_cache_.Generation();
        tex_cache_.EvictIfNeeded();
        if (tex_cache_.Generation() != post_tex_gen) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
        if ((cur_rt_frame % 30ull) == 0ull && ssbo_alloc_.UsedBytes() > 64ull * 1024 * 1024) {
            uint64_t ssbo_dm_free = UINT64_MAX;
            const bool have_ssbo_dm = platform::GetCachedDmStats(&ssbo_dm_free);
            const uint64_t ssbo_dm_low = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const bool ssbo_tight = have_ssbo_dm && ssbo_dm_free < (1024ull << 20);
            const bool ssbo_large = (ssbo_alloc_.UsedBytes() > 320ull * 1024 * 1024);
            if ((ssbo_tight || ((cur_rt_frame % 120ull) == 0ull &&
                                ((have_ssbo_dm && ssbo_dm_free < ssbo_dm_low) || ssbo_large)))) {
                const uint32_t ro_evict_age =
                    ssbo_tight ? 120u
                               : ((!have_ssbo_dm || (ssbo_dm_free >= (1024ull << 20) &&
                                                     ssbo_alloc_.UsedBytes() < 320ull * 1024 * 1024))
                                      ? 900u
                                      : 300u);
                const size_t evict_budget = ssbo_tight ? (64u * 1024u * 1024u) : (32u * 1024u * 1024u);
                EvictColdRoSsbos(cur_frame32, evict_budget, /*top_down=*/true, /*min_ro_age=*/ro_evict_age,
                                 /*allow_gw_evict=*/false);
            }
        }
        // Keep routine retirement after the guest wakeup. During overlap,
        // the Stage 1 owner handles its UBO ring separately.
        ReapCompletedSparse(!!allow_ubo_trim);
        if (cur_rt_frame >= 8ull) {
            uint64_t trim_dm_free = UINT64_MAX, trim_dm_largest = UINT64_MAX;
            const bool have_dm_trim = platform::GetCachedDmStats(&trim_dm_free, &trim_dm_largest);
            const uint64_t trim_dm_low = static_cast<uint64_t>(HOT_PARAM(dm_pressure_low_mib)) << 20;
            const uint64_t trim_dm_high = std::max<uint64_t>(
                trim_dm_low, static_cast<uint64_t>(HOT_PARAM(dm_pressure_high_mib)) << 20);
            if (have_dm_trim) {
                if (sparse_trim_pressure_) {
                    if (trim_dm_free > trim_dm_high && trim_dm_largest >= (32ull << 20)) sparse_trim_pressure_ = false;
                } else if (trim_dm_free < trim_dm_low || trim_dm_largest < (32ull << 20)) {
                    sparse_trim_pressure_ = true;
                }
            }
            const bool dm_pressure = have_dm_trim && sparse_trim_pressure_;
            const bool tight = dm_pressure && (trim_dm_free < (768ull << 20) ||
                (trim_dm_largest < DeviceBumpBuffer::kSparseChunkBytes && trim_dm_free < (1536ull << 20)));
            const bool trim_tick = tight ? (cur_rt_frame % 4u == 0u)
                                         : (cur_rt_frame % (dm_pressure ? 16u : 60u) == 0u);
            if (trim_tick) {
                const uint64_t idle_ms = (have_dm_trim && trim_dm_free < (1024ull << 20))
                                             ? 500ull
                                             : ((have_dm_trim && trim_dm_free < (1792ull << 20)) || dm_pressure ? 1000ull : 3000ull);
                const uint64_t tight_ms = tight ? 350ull : idle_ms;
                (void)tex_cache_.TrimIdleStaging(completed_submit_serial_, tight_ms);
                (void)desc_buf_.TrimIdleChunks(completed_submit_serial_, tight_ms, 0u);
                if (!(have_dm_trim && trim_dm_largest < (16ull << 20) && trim_dm_free >= (256ull << 20))) {
                    (void)mesh_arena_.TrimIdleChunks(completed_submit_serial_, idle_ms, 0u);
                }
                if (!allow_ubo_trim) {
                    deferred_ubo_trim_pending_ = true;
                    deferred_ubo_trim_idle_ms_ = idle_ms;
                } else {
                    const size_t ubo_slice = UboSliceSize();
                    auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
                        const size_t sl = *static_cast<const size_t*>(u);
                        for (uint32_t k = 1u; k < kUboSlots; ++k) {
                            const size_t base = static_cast<size_t>(k) * sl;
                            if (base >= off && base < off + sz) return false;
                        }
                        return true;
                    };
                    (void)ubo_ring_.TrimIdleChunks(completed_submit_serial_, idle_ms, 1u,
                                                   can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
                }
                struct VtxReclaimCtx {
                    size_t bank_size;
                    size_t used0;
                    size_t used1;
                } vtx_ctx{
                    static_vtx_bank_size_.load(std::memory_order_relaxed),
                    static_vtx_bank_used_[0].load(std::memory_order_relaxed),
                    static_vtx_bank_used_[1].load(std::memory_order_relaxed),
                };
                auto can_reclaim_vtx = [](size_t off, size_t sz, void* user) -> bool {
                    const auto* vc = static_cast<const VtxReclaimCtx*>(user);
                    if (vc->bank_size == 0u) return false;
                    const size_t end = off + sz;
                    if (off >= vc->bank_size * 2u) return true;
                    if (off < vc->bank_size && vc->used0 > 0u && off < vc->used0) return false;
                    if (end > vc->bank_size && vc->used1 > 0u &&
                        off < vc->bank_size + vc->used1 && end > vc->bank_size) {
                        return false;
                    }
                    return true;
                };
                (void)vtx_ring_.TrimIdleChunks(completed_submit_serial_, idle_ms, 1u, can_reclaim_vtx, &vtx_ctx);
                auto can_reclaim_ssbo = [](size_t off, size_t sz, void* user) -> bool {
                    return static_cast<const FreeListAllocator*>(user)->IsRangeCompletelyFree(off, sz);
                };
                (void)ssbo_pool_.TrimIdleChunks(completed_submit_serial_, idle_ms, 0u,
                                                can_reclaim_ssbo, &ssbo_alloc_);
            }
            bool report_sparse = cur_rt_frame % 900ull == 0ull;
#ifndef MARIACHII_PUBLIC_BUILD
            // Capture peak attribution even if the entire load is shorter
            // than the periodic sample. Rearm above the highest band with 512 MiB of hysteresis.
            if (have_dm_trim) {
                const uint8_t band = trim_dm_free < (128ull << 20) ? 4 :
                    trim_dm_free < (256ull << 20) ? 3 : trim_dm_free < (512ull << 20) ? 2 :
                    trim_dm_free < (1024ull << 20) ? 1 : 0;
                if (band > sparse_pressure_band_) {
                    sparse_pressure_band_ = band;
                    report_sparse = true;
                } else if (trim_dm_free >= (1536ull << 20)) {
                    sparse_pressure_band_ = 0;
                }
            }
#endif
            if (report_sparse) {
                platform::Log("gpu_sparse: vtx=%zu ssbo=%zu(used=%zu) ubo=%zu desc=%zu stage=%zu mesh=%zu MiB "
                              "frame=%llu free=%llu largest_kib=%llu",
                              vtx_ring_.CommittedBytes() >> 20, ssbo_pool_.CommittedBytes() >> 20,
                              static_cast<size_t>(ssbo_alloc_.UsedBytes() >> 20),
                              ubo_ring_.CommittedBytes() >> 20, desc_buf_.CommittedBytes() >> 20,
                              tex_cache_.StagingBoundBytes() >> 20, mesh_arena_.CommittedBytes() >> 20,
                              static_cast<unsigned long long>(cur_rt_frame),
                              static_cast<unsigned long long>(have_dm_trim ? trim_dm_free >> 20 : 0),
                              static_cast<unsigned long long>(have_dm_trim ? trim_dm_largest >> 10 : 0));
            }
        }
    }
}

} // namespace mariachii::gpu

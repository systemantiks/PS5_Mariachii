// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/recorder_contracts.h"
#include "platform/hot_config.h"
#include "gpu/texture_format_internal.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace mariachii::gpu {

using texture_internal::MapTicFormat;
using texture_internal::TicFormatInfo;

void TextureCache::DestroySparseArrays() {
    if (!ctx_ || !ctx_->device) {
        sparse_arrays_.clear();
        return;
    }
    for (auto& sa : sparse_arrays_) {
        for (auto& m : sa.layer_mem) {
            if (m != VK_NULL_HANDLE) {
                ctx_->FreeMemory(ctx_->device, m, nullptr);
                m = VK_NULL_HANDLE;
            }
        }
        sa.layer_mem.clear();
        if (sa.tail_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
            sa.tail_mem = VK_NULL_HANDLE;
        }
        if (sa.zero_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
            sa.zero_mem = VK_NULL_HANDLE;
        }
        if (sa.bind_fence != VK_NULL_HANDLE) {
            ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
            sa.bind_fence = VK_NULL_HANDLE;
        }
    }
    sparse_arrays_.clear();
    sparse_vram_bytes_ = 0;
}

bool TextureCache::NeedsSparseRefresh(const CachedTexture* tex) const {
    if (!tex) return false;
    if (tex->sparse_idx >= 0 && static_cast<size_t>(tex->sparse_idx) < sparse_arrays_.size()) {
        const auto& sa = sparse_arrays_[static_cast<size_t>(tex->sparse_idx)];
        if (sa.needs_refresh) return true;
        for (uint8_t d : sa.layer_dirty) {
            if (d != 0u) return true;
        }
        if (sa.last_scan_frame == UINT32_MAX || sa.last_scan_frame + 4u <= cur_frame_) {
            // Only rescan if there are still unbound layers
            for (uint8_t b : sa.layer_bound) {
                if (b == 0u) return true;
            }
        }
        return false;
    }
    if (tex->sparse_vol_idx >= 0 && static_cast<size_t>(tex->sparse_vol_idx) < sparse_volumes_.size()) {
        const auto& sv = sparse_volumes_[static_cast<size_t>(tex->sparse_vol_idx)];
        if (sv.image == VK_NULL_HANDLE) return false;
        if (sv.needs_refresh || sv.tail_dirty != 0u) return true;
        for (uint8_t d : sv.tile_dirty) {
            if (d != 0u) return true;
        }
        if ((sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_) &&
            sv.bound_tile_count < sv.total_tiles) {
            return true;
        }
    }
    return false;
}

namespace {
bool ProbeGuestSparseMapped(uint64_t base_va, uint32_t bytes,
                            TextureCache::TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0u) return false;
    uint32_t off = 0u;
    while (off < bytes) {
        uint64_t contig = 0;
        const uint64_t cpu = translate_span(base_va + off, &contig, user);
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0u) {
            return true;
        }
        uint32_t step = 65536u - static_cast<uint32_t>((base_va + off) & 65535u);
        if (step == 0u) step = 65536u;
        if (off + step > bytes) break;
        off += step;
    }
    return false;
}
} // namespace

void TextureCache::RefreshSparseArray(VkCommandBuffer cb, int32_t sidx, const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span, void* translate_user,
                                      bool* out_staging_full, bool required, TranslateSpanWorkerFn worker_span) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || !fastmem_base || !translate_span) return;
    if (sidx < 0 || static_cast<size_t>(sidx) >= sparse_arrays_.size()) return;
    auto& sa = sparse_arrays_[static_cast<size_t>(sidx)];
    if (sa.image == VK_NULL_HANDLE || scratch_linear_ == nullptr || scratch_astc_ == nullptr) return;

    // Fast path: skip scanning when nothing is pending and we checked recently
    if (!sa.needs_refresh && sa.last_scan_frame != UINT32_MAX && sa.last_scan_frame + 4u > cur_frame_) {
        bool any_dirty = false;
        for (uint8_t d : sa.layer_dirty) {
            if (d != 0u) { any_dirty = true; break; }
        }
        if (!any_dirty) return;
    }
    sa.last_scan_frame = cur_frame_;

    const VkImageAspectFlags aspect = sa.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const uint64_t layer_px = static_cast<uint64_t>(sa.host_w) * sa.host_h;
    size_t per_layer_stage = 0;
    for (uint32_t m = 0; m < sa.host_mips; ++m) {
        per_layer_stage += (static_cast<size_t>(sa.mip_bw[m]) * sa.mip_bh[m] * sa.bpb + 15u) & ~size_t{15};
    }
    const size_t per_layer_adesc = sa.use_gpu_astc ? (static_cast<size_t>(sa.host_mips) * astc_dset_stride_) : 0u;

    const uint64_t begin_ns = platform::NowNs();
    // 0. Reclaim any previously bound sparse layers that the guest subsequently unmapped (nx2:gpu 216 mh=0 / 213)
    //    so terrain layer turnover returns unused physical tiles before the next allocation.
    if (sa.use_sparse_vk && sa.zero_mem != VK_NULL_HANDLE && !sa.layer_bound.empty()) {
        uint32_t unmap_layers[64]{};
        uint32_t unmap_cnt = 0u;
        for (uint32_t l = 0; l < sa.eff_layers && unmap_cnt < 64u; ++l) {
            if (l >= sa.layer_bound.size() || sa.layer_bound[l] == 0u) continue;
            if (l >= sa.layer_dirty.size() || sa.layer_dirty[l] == 0u) continue;
            const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
            bool mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[0], sa.mip_src_bytes[0],
                                                 translate_span, translate_user);
            if (!mapped && sa.host_mips > 1u) {
                mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[1], sa.mip_src_bytes[1],
                                                translate_span, translate_user);
            }
            if (!mapped) {
                unmap_layers[unmap_cnt++] = l;
            }
        }
        if (unmap_cnt > 0u) {
            std::vector<VkSparseImageMemoryBind> unbind_img;
            std::vector<VkSparseMemoryBind> unbind_opq;
            const uint32_t total_img_mips = sa.mip_base + sa.host_mips;
            const bool has_tail = (sa.tail_lod < total_img_mips && sa.mip_tail_size > 0);
            for (uint32_t ui = 0; ui < unmap_cnt; ++ui) {
                const uint32_t l = unmap_layers[ui];
                for (uint32_t m = 0; m < sa.host_mips; ++m) {
                    const uint32_t dst_mip = sa.mip_base + m;
                    if (dst_mip >= sa.tail_lod) break;
                    const uint32_t mw = sa.mip_w[m];
                    const uint32_t mh = sa.mip_h[m];
                    for (uint32_t y = 0; y < mh; y += sa.tile_h) {
                        const uint32_t eh = (y + sa.tile_h <= mh) ? sa.tile_h : (mh - y);
                        for (uint32_t x = 0; x < mw; x += sa.tile_w) {
                            const uint32_t ew = (x + sa.tile_w <= mw) ? sa.tile_w : (mw - x);
                            VkSparseImageMemoryBind sb{};
                            sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                            sb.offset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
                            sb.extent = {ew, eh, 1u};
                            sb.memory = sa.zero_mem;
                            sb.memoryOffset = 0;
                            unbind_img.push_back(sb);
                        }
                    }
                }
                if (has_tail && !sa.single_tail) {
                    VkSparseMemoryBind ob{};
                    ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                    ob.size = sa.mip_tail_size;
                    ob.memory = sa.zero_mem;
                    ob.memoryOffset = 0;
                    unbind_opq.push_back(ob);
                }
            }
            VkSparseImageMemoryBindInfo uibi{sa.image, static_cast<uint32_t>(unbind_img.size()), unbind_img.data()};
            VkSparseImageOpaqueMemoryBindInfo uobi{sa.image, static_cast<uint32_t>(unbind_opq.size()), unbind_opq.data()};
            VkBindSparseInfo ubsi{};
            ubsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            ubsi.imageBindCount = unbind_img.empty() ? 0u : 1u;
            ubsi.pImageBinds = unbind_img.empty() ? nullptr : &uibi;
            ubsi.imageOpaqueBindCount = unbind_opq.empty() ? 0u : 1u;
            ubsi.pImageOpaqueBinds = unbind_opq.empty() ? nullptr : &uobi;
            ctx_->LockQueue();
            if (ctx_->DeviceWaitIdle && sa.created_frame != cur_frame_) {
                ctx_->WaitDevice();
            }
            ctx_->ResetFence(sa.bind_fence);
            const VkResult ubr = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &ubsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (ubr == VK_SUCCESS) {
                ctx_->WaitFence(sa.bind_fence);
                for (uint32_t ui = 0; ui < unmap_cnt; ++ui) {
                    const uint32_t l = unmap_layers[ui];
                    if (l < sa.layer_mem.size() && sa.layer_mem[l] != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.layer_mem[l], nullptr);
                        sa.layer_mem[l] = VK_NULL_HANDLE;
                    }
                    sa.layer_bound[l] = 0u;
                    sa.layer_dirty[l] = 0u;
                    if (sa.bound_bytes >= sa.layer_bytes) sa.bound_bytes -= sa.layer_bytes;
                    else sa.bound_bytes = 0;
                    if (vram_bytes_ >= sa.layer_bytes) vram_bytes_ -= sa.layer_bytes;
                    else vram_bytes_ = 0;
                    if (sparse_vram_bytes_ >= sa.layer_bytes) sparse_vram_bytes_ -= sa.layer_bytes;
                    else sparse_vram_bytes_ = 0;
                }
                SyncMemoryAccount();
            }
        }
    }

    // 1. Select paced layers within our global per-frame GPU upload budget (boosted 2.6x for 120 frames
    //    right after a loading-screen transition so incoming map virtual textures populate immediately!)
    const bool trans_burst = (cur_frame_ <= transition_burst_until_frame_);
    const uint32_t max_frame_layers = (required || trans_burst) ? 64u : 24u;
    const uint32_t max_frame_astc_mips = trans_burst ? 384u : 160u;
    const uint64_t max_frame_px = trans_burst ? 64'000'000ull : 24'000'000ull;
    uint32_t todo_layers[64]{};
    uint32_t todo_cnt = 0u;
    bool more_remaining = false;
    size_t plan_stage = staging_.UsedBytes();
    size_t plan_adesc = sa.use_gpu_astc ? (astc_desc_buf_.UsedBytes() + astc_jobs_.size() * astc_dset_stride_) : 0u;

    for (uint32_t l = 0; l < sa.eff_layers; ++l) {
        const bool already_bound = (l < sa.layer_bound.size() && sa.layer_bound[l] != 0u);
        const bool is_dirty = (l < sa.layer_dirty.size() && sa.layer_dirty[l] != 0u);
        if (already_bound && !is_dirty) continue;

        const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
        bool mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[0], sa.mip_src_bytes[0],
                                             translate_span, translate_user);
        if (!mapped && sa.host_mips > 1u) {
            mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[1], sa.mip_src_bytes[1],
                                            translate_span, translate_user);
        }
        if (!mapped) {
            if (l < sa.layer_dirty.size()) sa.layer_dirty[l] = 0u;
            continue;
        }
        // Global per-frame budget check with forward-progress guarantee (always >= 1 layer when frame budget unused)
        const bool first_this_frame = (frame_sparse_layers_ == 0u && todo_cnt == 0u);
        bool over_budget = (todo_cnt >= max_frame_layers);
        if (!over_budget && !first_this_frame && !required) {
            if (sa.use_gpu_astc) {
                over_budget = (frame_sparse_astc_mips_ + sa.host_mips > max_frame_astc_mips) ||
                              (frame_sparse_px_ + layer_px > max_frame_px);
            } else if (sa.is_depth) {
                over_budget = (frame_sparse_layers_ >= max_frame_layers);
            } else {
                over_budget = (frame_sparse_layers_ >= max_frame_layers) || (frame_sparse_px_ + layer_px > max_frame_px);
            }
        }
        if (over_budget) {
            more_remaining = true;
            break;
        }
        if (plan_stage + per_layer_stage + 4096u > staging_.Limit() ||
            (sa.use_gpu_astc && plan_adesc + per_layer_adesc > astc_desc_buf_.Limit())) {
            if (out_staging_full) *out_staging_full = true;
            more_remaining = true;
            break;
        }
        // The logical image budget was checked at creation. Physical sparse tiles
        // include edge padding. Charge that padding to residency on successful bind
        // instead of silently leaving the remaining mapped layers on the zero tile.
        todo_layers[todo_cnt++] = l;
        plan_stage += per_layer_stage;
        plan_adesc += per_layer_adesc;
        ++frame_sparse_layers_;
        frame_sparse_px_ += layer_px;
        if (sa.use_gpu_astc) frame_sparse_astc_mips_ += sa.host_mips;
    }

    // 2. Batch all physical sparse memory binds for todo_layers into ONE vkQueueBindSparse + WaitForFences!
    if (sa.use_sparse_vk && todo_cnt > 0u) {
        std::vector<VkSparseImageMemoryBind> img_binds;
        std::vector<VkSparseMemoryBind> opq_binds;
        uint32_t newly_bound_layers[64]{};
        VkDeviceMemory newly_alloc_mem[64]{};
        uint32_t newly_cnt = 0u;
        uint32_t valid_todo = 0u;
        for (uint32_t ti = 0; ti < todo_cnt; ++ti) {
            const uint32_t l = todo_layers[ti];
            if (l < sa.layer_bound.size() && sa.layer_bound[l] != 0u) {
                todo_layers[valid_todo++] = l;
                continue;
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr,
                                     sa.layer_bytes, sa.mem_type};
            VkDeviceMemory lmem = VK_NULL_HANDLE;
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                    EvictStale(45u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                        more_remaining = true;
                        break;
                    }
                }
            }
            VkDeviceSize mem_off = 0;
            const uint32_t total_img_mips = sa.mip_base + sa.host_mips;
            for (uint32_t m = 0; m < sa.host_mips; ++m) {
                const uint32_t dst_mip = sa.mip_base + m;
                if (dst_mip >= sa.tail_lod) break;
                const uint32_t mw = sa.mip_w[m];
                const uint32_t mh = sa.mip_h[m];
                VkSparseImageMemoryBind sb{};
                sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                sb.offset = {0, 0, 0};
                sb.extent = {mw, mh, 1u};
                sb.memory = lmem;
                sb.memoryOffset = mem_off;
                img_binds.push_back(sb);
                const uint64_t tx = (mw + sa.tile_w - 1u) / sa.tile_w;
                const uint64_t ty = (mh + sa.tile_h - 1u) / sa.tile_h;
                mem_off += tx * ty * sa.tile_bytes;
            }
            if (sa.tail_lod < total_img_mips && !sa.single_tail && sa.mip_tail_size > 0) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                ob.size = sa.mip_tail_size;
                ob.memory = lmem;
                ob.memoryOffset = mem_off;
                opq_binds.push_back(ob);
            }
            newly_bound_layers[newly_cnt] = l;
            newly_alloc_mem[newly_cnt] = lmem;
            ++newly_cnt;
            todo_layers[valid_todo++] = l;
        }
        todo_cnt = valid_todo;
        if (newly_cnt > 0u) {
            VkSparseImageMemoryBindInfo ibi{sa.image, static_cast<uint32_t>(img_binds.size()), img_binds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{sa.image, static_cast<uint32_t>(opq_binds.size()), opq_binds.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = img_binds.empty() ? 0u : 1u;
            bsi.pImageBinds = img_binds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = opq_binds.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = opq_binds.empty() ? nullptr : &obi;
            // PS5 RADV implements vkQueueBindSparse via synchronous CPU page-table unmap+remap
            // (radv_ps5_buffer_virtual_bind -> radv_ps5_vrange_bind). Wait for the in-flight N-1
            // GPU frame before mutating a previously submitted sparse image's page tables; a
            // brand-new image created this frame cannot be referenced by any in-flight work.
            ctx_->LockQueue();
            if (ctx_->DeviceWaitIdle && sa.created_frame != cur_frame_) {
                ctx_->WaitDevice();
            }
            ctx_->ResetFence(sa.bind_fence);
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) {
                for (uint32_t ni = 0; ni < newly_cnt; ++ni) {
                    ctx_->FreeMemory(ctx_->device, newly_alloc_mem[ni], nullptr);
                }
                platform::Log("tex_cache: sparse BindSparse batch (%u layers) failed (%d) on 0x%llx",
                              newly_cnt, static_cast<int>(br), static_cast<unsigned long long>(sa.gpu_va));
                todo_cnt = 0u;
                more_remaining = true;
            } else {
                ctx_->WaitFence(sa.bind_fence);
                for (uint32_t ni = 0; ni < newly_cnt; ++ni) {
                    const uint32_t l = newly_bound_layers[ni];
                    sa.layer_mem[l] = newly_alloc_mem[ni];
                    sa.layer_bound[l] = 1u;
                    sa.bound_bytes += sa.layer_bytes;
                    vram_bytes_ += sa.layer_bytes;
                    sparse_vram_bytes_ += sa.layer_bytes;
                }
                SyncMemoryAccount();
            }
        }
    }

    uint32_t uploaded = 0u;
    bool staged_any = false;

    // Batch-allocate staging once for all todo_cnt layers so demand_sparse commits any needed
    // 4 MiB chunks in a single vkQueueBindSparse + WaitFence instead of 1 per mip!
    const size_t total_batch_stage = static_cast<size_t>(todo_cnt) * per_layer_stage;
    void* batch_cpu = nullptr;
    uint64_t batch_va = 0ull;
    const bool has_batch_stage = (total_batch_stage > 0u) &&
                                 staging_.Allocate(total_batch_stage, 16, &batch_cpu, &batch_va);
    size_t batch_cursor = 0u;

    const uint64_t stage_ns = platform::NowNs();
    struct SparseDeswizzleWork {
        uint8_t* dst;
        const uint8_t* src;
        uint32_t bw, bh, bpb, bh_gobs, gobs_x;
        bool maxwell;
    };
    const auto run_sparse_tiles = [](uint32_t begin, uint32_t end, uint32_t, void* u) {
        const auto& w = *static_cast<const SparseDeswizzleWork*>(u);
        DeswizzleBlockLinearAlignedTiles(w.dst, w.src, w.bw, w.bh, w.bpb, w.bh_gobs, w.gobs_x,
                                         begin, end, w.maxwell);
    };

    struct LayerRun {
        uint32_t base;
        uint32_t count;
    };
    LayerRun runs[64]{};
    uint32_t run_cnt = 0u;
    for (uint32_t ti = 0u; ti < todo_cnt; ++ti) {
        const uint32_t l = todo_layers[ti];
        if (run_cnt > 0u && runs[run_cnt - 1u].base + runs[run_cnt - 1u].count == l) {
            ++runs[run_cnt - 1u].count;
        } else {
            runs[run_cnt++] = {l, 1u};
        }
    }

    // Batch all layer transitions into ONE CmdPipelineBarrier (e.g. 1 vs 64 barriers per batch).
    if (run_cnt > 0u) {
        VkImageMemoryBarrier to_dst[64]{};
        for (uint32_t ri = 0u; ri < run_cnt; ++ri) {
            to_dst[ri].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_dst[ri].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_dst[ri].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_dst[ri].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_dst[ri].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst[ri].image = sa.image;
            to_dst[ri].subresourceRange = {aspect, sa.mip_base, sa.host_mips, runs[ri].base, runs[ri].count};
        }
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, run_cnt, to_dst);
    }

    const bool batch_par_deswizzle = (pfor_fn_ != nullptr && todo_cnt >= 8u && !sa.is_depth);
    // Only the owner touches the staging allocator, descriptors and Vulkan.
    // Keep the serial gather if we lack a worker TLB or bounded private scratch.
    size_t read_stride = 0u;
    // ASTC batches only record commands here. As with direct pointers, join
    // every source read before the owner can flush staging and submit them.
    if (batch_par_deswizzle && worker_span && has_batch_stage &&
        total_batch_stage >= (8u << 20) && todo_cnt * sa.host_mips >= 16u && HOT_PARAM(tex_parallel_sparse_reads)) {
        const size_t largest = *std::max_element(sa.mip_src_bytes, sa.mip_src_bytes + sa.host_mips);
        const size_t stride = (largest + 63u) & ~size_t{63};
        if (stride && stride <= kMaxScratchBytes / recorder::kMaxWorkers &&
            EnsureScratchLinear(stride * recorder::kMaxWorkers)) read_stride = stride;
    }
    const auto span = [&](uint64_t va, uint64_t* n) { return translate_span(va, n, translate_user); };
    std::vector<SparseMipBatch::Job> par_jobs;
    if (batch_par_deswizzle) par_jobs.reserve(static_cast<size_t>(todo_cnt) * sa.host_mips);
    std::vector<VkBufferImageCopy> copy_regions;
    if (!sa.use_gpu_astc && todo_cnt > 0u) {
        copy_regions.reserve(static_cast<size_t>(todo_cnt) * sa.host_mips);
    }

    for (uint32_t ti = 0; ti < todo_cnt; ++ti) {
        const uint32_t l = todo_layers[ti];
        const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
        if (!sa.use_sparse_vk) {
            sa.layer_bound[l] = 1u;
        }

        bool layer_incomplete = false;
        for (uint32_t m = 0; m < sa.host_mips; ++m) {
            const uint32_t dst_mip = sa.mip_base + m;
            const uint32_t mw = sa.mip_w[m];
            const uint32_t mh = sa.mip_h[m];
            const uint32_t mbw = sa.mip_bw[m];
            const uint32_t mbh = sa.mip_bh[m];
            const size_t m_slice = static_cast<size_t>(mbw) * mbh * sa.bpb;
            const size_t m_aligned = (m_slice + 15u) & ~size_t{15};
            if (!read_stride && !EnsureScratchAstc(sa.mip_src_bytes[m])) continue;

            uint8_t* mip_dst = nullptr;
            uint64_t stage_va = 0ull;
            if (has_batch_stage && batch_cursor + m_aligned <= total_batch_stage) {
                mip_dst = static_cast<uint8_t*>(batch_cpu) + batch_cursor;
                stage_va = batch_va + batch_cursor;
                batch_cursor += m_aligned;
            } else {
                void* mcpu = nullptr;
                if (!staging_.Allocate(m_slice, 16, &mcpu, &stage_va)) {
                    if (out_staging_full) *out_staging_full = true;
                    more_remaining = true;
                    layer_incomplete = true;
                    break;
                }
                mip_dst = static_cast<uint8_t*>(mcpu);
            }

            const uint64_t src_va = layer_base + sa.mip_src_off[m];
            const uint8_t* src_mip = read_stride ? nullptr : ReadGuestSparseMip(
                src_va, sa.mip_src_bytes[m], scratch_astc_, fastmem_base, span,
                pfor_fn_, pfor_ctx_, sa.is_depth ? 0xFFu : 0x00u, /*hint_cold=*/!sa.is_depth);
            if (batch_par_deswizzle && src_mip != scratch_astc_) {
                par_jobs.push_back({mip_dst, src_mip, mbw, mbh, sa.bpb, sa.mip_bh_gobs[m],
                                    sa.mip_gobs_x[m], sa.maxwell_gob, src_va, sa.mip_src_bytes[m]});
            } else {
                const uint32_t tile_cnt = BlockLinearTileCount(mbw, mbh, sa.bpb, sa.mip_bh_gobs[m]);
                if (pfor_fn_ != nullptr && m_slice >= 128u * 1024u && tile_cnt >= 16u) {
                    SparseDeswizzleWork dw{mip_dst, src_mip, mbw, mbh, sa.bpb,
                                           sa.mip_bh_gobs[m], sa.mip_gobs_x[m], sa.maxwell_gob};
                    pfor_fn_(tile_cnt, run_sparse_tiles, &dw, pfor_ctx_);
                } else {
                    DeswizzleBlockLinearAligned(mip_dst, src_mip, mbw, mbh, sa.bpb,
                                                sa.mip_bh_gobs[m], sa.mip_gobs_x[m], sa.maxwell_gob);
                }
            }
            if (sa.is_depth && m == 0u) {
                const auto* z16 = reinterpret_cast<const uint16_t*>(mip_dst);
                const size_t npx = static_cast<size_t>(mw) * mh;
                uint16_t mx = 0u;
                for (size_t i = 0; i < npx; ++i) {
                    if (z16[i] > mx) { mx = z16[i]; break; }
                }
                if (mx == 0u) {
                    std::memset(mip_dst, 0xFF, m_slice);
                }
            }

            staged_any = true;
            const VkDeviceSize stage_off = stage_va - staging_.GpuBase();

            if (sa.use_gpu_astc) {
                QueueAstcMipLayers(cb, stage_va, m_slice, sa.block_w, sa.block_h,
                                   mw, mh, mbw, mbh, sa.image, dst_mip, l, 1u, sa.astc_as_bc3, sa.srgb, false);
            } else {
                VkBufferImageCopy b2i{};
                b2i.bufferOffset = stage_off;
                b2i.imageSubresource = {aspect, dst_mip, l, 1u};
                b2i.imageExtent = {mw, mh, 1u};
                copy_regions.push_back(b2i);
            }
        }

        if (sa.use_gpu_astc) {
            astc_pending_finalize_.push_back({sa.image, aspect, sa.mip_base, sa.host_mips, l, 1u});
        }
        if (l < sa.layer_dirty.size()) {
            if (layer_incomplete) sa.layer_dirty[l] = 1u;
            else sa.layer_dirty[l] = 0u;
        }
        ++uploaded;
        ++frame_uploads_;
        NoteFrameUpload(sa.gpu_va, sa.host_w, sa.host_h, 1u, sa.host_mips, sa.tic_format,
                        static_cast<uint8_t>((sa.use_gpu_astc ? 1u : 0u) | (sa.astc_as_bc3 ? 2u : 0u) | 4u));
    }

    if (!par_jobs.empty()) {
        SparseMipBatch batch{par_jobs.data(), static_cast<uint32_t>(par_jobs.size()), fastmem_base, worker_span,
                             translate_user, read_stride ? scratch_linear_ : nullptr, read_stride};
        pfor_fn_(batch.count, SparseMipBatch::Run, &batch, pfor_ctx_);
    }
    if (!copy_regions.empty()) {
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), sa.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(copy_regions.size()), copy_regions.data());
    }
    if (!sa.use_gpu_astc && run_cnt > 0u) {
        VkImageMemoryBarrier to_samp[64]{};
        for (uint32_t ri = 0u; ri < run_cnt; ++ri) {
            to_samp[ri].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_samp[ri].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_samp[ri].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_samp[ri].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_samp[ri].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_samp[ri].image = sa.image;
            to_samp[ri].subresourceRange = {aspect, sa.mip_base, sa.host_mips, runs[ri].base, runs[ri].count};
        }
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, run_cnt, to_samp);
    }

    if (staged_any) {
        staging_.FlushWritten();
    }
    sa.needs_refresh = more_remaining;
    if (more_remaining) has_pending_sparse_ = true;
    if (uploaded > 0u) {
        uint32_t total_bound = 0u;
        for (uint8_t b : sa.layer_bound) total_bound += (b != 0u) ? 1u : 0u;
        platform::Log("tex_cache: sparse 0x%llx uploaded +%u layers (%u/%u bound, %llu MiB, more=%u) parallel_reads=%u bind=%.2f ms stage=%.2f ms",
                      static_cast<unsigned long long>(sa.gpu_va), uploaded, total_bound, sa.eff_layers,
                      static_cast<unsigned long long>(sa.bound_bytes >> 20), more_remaining ? 1u : 0u,
                      read_stride ? 1u : 0u, (stage_ns - begin_ns) * 1e-6, (platform::NowNs() - stage_ns) * 1e-6);
    }
}

void TextureCache::RefreshPendingSparseArrays(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                              const uint8_t* fastmem_base,
                                              TranslateSpanFn translate_span, void* translate_user,
                                              TranslateSpanWorkerFn worker_span) {
    if (!get_cb || !fastmem_base || !translate_span ||
        (sparse_arrays_.empty() && sparse_volumes_.empty())) return;
    bool still_pending = false;
    bool staging_hit = false;
    for (size_t i = 0; i < sparse_arrays_.size(); ++i) {
        auto& sa = sparse_arrays_[i];
        if (sa.image == VK_NULL_HANDLE) continue;
        bool want = sa.needs_refresh;
        if (!want) {
            for (uint8_t d : sa.layer_dirty) {
                if (d != 0u) { want = true; break; }
            }
        }
        if (!want && sa.last_scan_frame != UINT32_MAX && sa.last_scan_frame + 4u <= cur_frame_) {
            for (uint8_t b : sa.layer_bound) {
                if (b == 0u) { want = true; break; }
            }
        }
        if (!want) continue;
        // Stop early if global per-frame budget is already consumed (resume smoothly next frame!)
        if (frame_sparse_layers_ > 0u &&
            ((sa.use_gpu_astc && (frame_sparse_astc_mips_ + sa.host_mips > 160u || frame_sparse_px_ >= 24'000'000ull)) ||
             (!sa.use_gpu_astc && !sa.is_depth && (frame_sparse_layers_ >= 24u || frame_sparse_px_ >= 24'000'000ull)) ||
             (sa.is_depth && frame_sparse_layers_ >= 24u))) {
            still_pending = true;
            continue;
        }
        VkCommandBuffer cb = get_cb(cb_user);
        bool staging_full = false;
        RefreshSparseArray(cb, static_cast<int32_t>(i), fastmem_base, translate_span, translate_user, &staging_full, false, worker_span);
        if (sa.needs_refresh) still_pending = true;
        if (staging_full) {
            still_pending = true;
            staging_hit = true;
            break;
        }
    }
    for (size_t i = 0; i < sparse_volumes_.size() && !staging_hit; ++i) {
        auto& sv = sparse_volumes_[i];
        if (sv.image == VK_NULL_HANDLE) continue;
        bool want = sv.needs_refresh || sv.tail_dirty != 0u;
        if (!want) {
            for (uint8_t d : sv.tile_dirty) {
                if (d != 0u) { want = true; break; }
            }
        }
        if (!want && sv.bound_tile_count < sv.total_tiles &&
            (sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_)) {
            want = true;
        }
        if (!want) continue;
        VkCommandBuffer cb = get_cb(cb_user);
        bool staging_full = false;
        RefreshSparseVolume(cb, static_cast<int32_t>(i), fastmem_base, translate_span, translate_user,
                            &staging_full, false, nullptr);
        if (sv.needs_refresh || sv.tail_dirty != 0u) still_pending = true;
        if (staging_full) {
            still_pending = true;
            break;
        }
    }
    has_pending_sparse_ = still_pending;
}

const CachedTexture* TextureCache::UploadSparseArrayFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                            const uint8_t* fastmem_base,
                                                            TranslateSpanFn translate_span, void* translate_user,
                                                            uint32_t width, uint32_t height, uint32_t depth,
                                                            uint32_t tic_format, bool srgb, bool block_linear,
                                                            uint32_t block_height_gobs, uint32_t swizzle_bits,
                                                            uint32_t comp_type, uint32_t max_mip_level,
                                                            uint32_t min_mip_level, uint32_t tile_width_spacing,
                                                            uint32_t res_max_mip_level,
                                                            bool* out_staging_full,
                                                            bool maxwell_gob, TranslateSpanWorkerFn worker_span) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || !fastmem_base || !translate_span || !block_linear) return nullptr;
    if (width == 0 || height == 0 || depth < 2u || depth > 2048u) return nullptr;

    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              (5ull << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);
    // A sampled array cannot wait for next frame's background refresh budget.
    // Process bounded bind batches until mapped layers are ready or staging needs recycling.
    auto populate = [&](int32_t index) {
        size_t before;
        do {
            before = staging_.UsedBytes();
            RefreshSparseArray(cb, index, fastmem_base, translate_span, translate_user, out_staging_full, true, worker_span);
        } while (sparse_arrays_[index].needs_refresh && staging_.UsedBytes() > before &&
                 (!out_staging_full || !*out_staging_full));
    };
    if (const auto* existing = Find(gpu_va, width, height, view_key)) {
        if (existing->sparse_idx >= 0) populate(existing->sparse_idx);
        return existing;
    }
    if (active_count_ >= kMaxTextures) return nullptr;

    const bool is_depth_z16 = (tic_format == 0x3Au);
    const TicFormatInfo fi = is_depth_z16 ? TicFormatInfo{VK_FORMAT_D16_UNORM, 1u, 1u, 2u, false}
                                          : MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED) return nullptr;
    const VkImageAspectFlags img_aspect = is_depth_z16 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const bool use_gpu_astc = fi.is_astc && ClaimAstcWorkspace();
    if (fi.is_astc && !use_gpu_astc) return nullptr;

    uint32_t max_dim_mips = 1u;
    {
        uint32_t md = (width > height) ? width : height;
        while (md > 1u && max_dim_mips < 15u) {
            md >>= 1;
            ++max_dim_mips;
        }
    }
    const uint32_t guest_mips = (max_mip_level + 1u < max_dim_mips) ? (max_mip_level + 1u) : max_dim_mips;
    TegraMipLevelInfo mips[16]{};
    size_t src_layer_stride = 0;
    ComputeTegraMipLayout(width, height, 1u, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs, 1u, tile_width_spacing, guest_mips,
                          false, mips, &src_layer_stride);

    const VkFormat host_vk_fmt = use_gpu_astc ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK) : fi.vk_fmt;
    const uint32_t host_bw = use_gpu_astc ? 4u : fi.block_w;
    const uint32_t host_bh = use_gpu_astc ? 4u : fi.block_h;
    const uint32_t host_bpb = use_gpu_astc ? 16u : fi.bpb;

    // Check the logical payload here. Sparse allocations also include tile padding.
    uint32_t level_offset = 0u;
    auto calc_host_layer_bytes = [&](uint32_t skip) -> uint64_t {
        uint64_t sum = 0;
        for (uint32_t gm = skip; gm < guest_mips; ++gm) {
            const uint32_t bx = (mips[gm].width + host_bw - 1u) / host_bw;
            const uint32_t by = (mips[gm].height + host_bh - 1u) / host_bh;
            sum += static_cast<uint64_t>(bx) * by * host_bpb;
        }
        return sum;
    };
    constexpr uint64_t max_dense_target = 256ull << 20;
    while (level_offset + 1u < guest_mips) {
        const uint32_t hw = mips[level_offset].width;
        const uint32_t hh = mips[level_offset].height;
        const uint64_t lb = calc_host_layer_bytes(level_offset);
        if (hw <= 4096u && hh <= 4096u && lb <= 64ull * 1024 * 1024 &&
            lb * depth <= max_dense_target && mips[level_offset].src_bytes <= kMaxScratchBytes) {
            break;
        }
        ++level_offset;
    }
    const uint32_t host_w = mips[level_offset].width;
    const uint32_t host_h = mips[level_offset].height;
    const uint32_t host_mips = guest_mips - level_offset;
    const uint64_t dense_est = calc_host_layer_bytes(level_offset) * depth;
    const bool use_sparse_vk = !is_depth_z16 && ctx_->has_sparse_image_2d && ctx_->has_sparse_aliased &&
                               ctx_->GetImageSparseMemoryRequirements != nullptr &&
                               ctx_->QueueBindSparse != nullptr &&
                               (dense_est > 64ull * 1024 * 1024);
    // Preserve true guest dimensions & mip indices on sparse arrays when level_offset > 0:
    // keep mips [0 .. level_offset-1] unbound (0 extra VRAM) and clamp sampler minLod to
    // level_offset so OpImageQueryLod and OpImageSampleExplicitLod stay in guest mip space.
    const bool true_extent_sparse = use_sparse_vk && level_offset > 0u &&
                                    width <= ctx_->max_image_dim_2d && height <= ctx_->max_image_dim_2d;
    const uint32_t img_w = true_extent_sparse ? width : host_w;
    const uint32_t img_h = true_extent_sparse ? height : host_h;
    const uint32_t img_mips = true_extent_sparse ? guest_mips : host_mips;
    const uint32_t mip_base = true_extent_sparse ? level_offset : 0u;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = use_sparse_vk
                    ? (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)
                    : 0u;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = host_vk_fmt;
    ici.extent = {img_w, img_h, 1u};
    ici.mipLevels = img_mips;
    ici.arrayLayers = depth;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkImage img = VK_NULL_HANDLE;
    const VkResult cr = ctx_->CreateImage(ctx_->device, &ici, nullptr, &img);
    if (cr != VK_SUCCESS) {
        platform::Log("tex_cache: sparse CreateImage failed (%d) gpu=0x%llx %ux%ux%u host=%ux%u mips=%u fmt=%d sparse=%u",
                      static_cast<int>(cr), static_cast<unsigned long long>(gpu_va),
                      width, height, depth, host_w, host_h, host_mips, static_cast<int>(host_vk_fmt),
                      use_sparse_vk ? 1u : 0u);
        return ImageFailure();
    }

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img, &ireq);
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    SparseArrayState sa{};
    sa.gpu_va = gpu_va;
    sa.guest_w = width;
    sa.guest_h = height;
    sa.eff_layers = depth;
    sa.host_w = host_w;
    sa.host_h = host_h;
    sa.host_mips = host_mips;
    sa.level_offset = level_offset;
    sa.mip_base = mip_base;
    sa.tic_format = tic_format;
    sa.comp_type = comp_type;
    sa.block_w = fi.block_w;
    sa.block_h = fi.block_h;
    sa.bpb = fi.bpb;
    sa.is_astc = fi.is_astc;
    sa.is_depth = is_depth_z16;
    sa.srgb = srgb;
    sa.maxwell_gob = maxwell_gob;
    sa.use_gpu_astc = use_gpu_astc;
    sa.astc_as_bc3 = use_gpu_astc;
    sa.use_sparse_vk = use_sparse_vk;
    sa.created_frame = cur_frame_;
    sa.mem_type_bits = ireq.memoryTypeBits;
    sa.mem_type = mt;
    sa.src_layer_stride = src_layer_stride;
    sa.image = img;
    sa.layer_mem.assign(depth, VK_NULL_HANDLE);
    sa.layer_bound.assign(depth, 0u);
    sa.layer_dirty.assign(depth, 0u);
    for (uint32_t m = 0; m < host_mips && m < 16u; ++m) {
        const auto& gm = mips[level_offset + m];
        sa.mip_src_off[m] = static_cast<uint32_t>(gm.src_offset);
        sa.mip_src_bytes[m] = static_cast<uint32_t>(gm.src_bytes);
        sa.mip_w[m] = gm.width;
        sa.mip_h[m] = gm.height;
        sa.mip_bw[m] = gm.blocks_w;
        sa.mip_bh[m] = gm.blocks_h;
        sa.mip_bh_gobs[m] = gm.bh_gobs;
        sa.mip_gobs_x[m] = gm.gobs_x;
    }

    VkDeviceMemory dense_mem = VK_NULL_HANDLE;
    uint64_t dense_off = 0;
    int32_t dense_slab = -1;
    uint64_t dense_alloc = 0;
    uint32_t dense_mt = mt;
    if (use_sparse_vk) {
        uint32_t sreq_cnt = 0;
        ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, nullptr);
        std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
        if (sreq_cnt > 0u) {
            ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, sreqs.data());
        }
        VkSparseImageMemoryRequirements csreq{};
        bool found_c = false;
        for (const auto& sr : sreqs) {
            if ((sr.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
                csreq = sr;
                found_c = true;
                break;
            }
        }
        if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
            csreq.formatProperties.imageGranularity.height == 0u) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        sa.tile_bytes = ireq.alignment ? ireq.alignment : 65536ull;
        sa.tile_w = csreq.formatProperties.imageGranularity.width;
        sa.tile_h = csreq.formatProperties.imageGranularity.height;
        sa.tail_lod = (csreq.imageMipTailFirstLod < img_mips) ? csreq.imageMipTailFirstLod : img_mips;
        sa.single_tail = (csreq.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;
        sa.mip_tail_offset = csreq.imageMipTailOffset;
        sa.mip_tail_size = csreq.imageMipTailSize;
        sa.mip_tail_stride = csreq.imageMipTailStride;
        uint64_t lb = 0;
        for (uint32_t m = 0; m < host_mips; ++m) {
            const uint32_t dst_mip = mip_base + m;
            if (dst_mip >= sa.tail_lod) break;
            const uint64_t tx = (sa.mip_w[m] + sa.tile_w - 1u) / sa.tile_w;
            const uint64_t ty = (sa.mip_h[m] + sa.tile_h - 1u) / sa.tile_h;
            lb += tx * ty * sa.tile_bytes;
        }
        const bool has_tail = (sa.tail_lod < img_mips && sa.mip_tail_size > 0);
        if (has_tail && !sa.single_tail) {
            lb += ((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes;
        }
        sa.layer_bytes = lb;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (ctx_->CreateFence(ctx_->device, &fci, nullptr, &sa.bind_fence) != VK_SUCCESS) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }

        const uint64_t zero_sz =
            (has_tail && !sa.single_tail && sa.mip_tail_size > sa.tile_bytes)
                ? (((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes)
                : sa.tile_bytes;
        VkMemoryAllocateInfo zmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, zero_sz, mt};
        if (ctx_->AllocateMemory(ctx_->device, &zmai, nullptr, &sa.zero_mem) != VK_SUCCESS) {
            ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        if ((ctx_->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
            void* zp = nullptr;
            if (ctx_->MapMemory(ctx_->device, sa.zero_mem, 0, zero_sz, 0, &zp) == VK_SUCCESS && zp) {
                std::memset(zp, 0, static_cast<size_t>(zero_sz));
                sa.known_hole_fill = (ctx_->mem_props.memoryTypes[mt].propertyFlags &
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                ctx_->UnmapMemory(ctx_->device, sa.zero_mem);
            }
        }
        sa.bound_bytes += zero_sz;

        std::vector<VkSparseImageMemoryBind> init_binds;
        std::vector<VkSparseMemoryBind> init_opq;
        for (uint32_t l = 0; l < depth; ++l) {
            for (uint32_t m = 0; m < host_mips; ++m) {
                const uint32_t dst_mip = mip_base + m;
                if (dst_mip >= sa.tail_lod) break;
                const uint32_t mw = sa.mip_w[m];
                const uint32_t mh = sa.mip_h[m];
                for (uint32_t y = 0; y < mh; y += sa.tile_h) {
                    const uint32_t eh = (y + sa.tile_h <= mh) ? sa.tile_h : (mh - y);
                    for (uint32_t x = 0; x < mw; x += sa.tile_w) {
                        const uint32_t ew = (x + sa.tile_w <= mw) ? sa.tile_w : (mw - x);
                        VkSparseImageMemoryBind sb{};
                        sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                        sb.offset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
                        sb.extent = {ew, eh, 1u};
                        sb.memory = sa.zero_mem;
                        sb.memoryOffset = 0;
                        init_binds.push_back(sb);
                    }
                }
            }
            if (has_tail && !sa.single_tail) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                ob.size = sa.mip_tail_size;
                ob.memory = sa.zero_mem;
                ob.memoryOffset = 0;
                init_opq.push_back(ob);
            }
        }
        if (has_tail && sa.single_tail) {
            const uint64_t tsz = ((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes;
            VkMemoryAllocateInfo tmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, tsz, mt};
            if (ctx_->AllocateMemory(ctx_->device, &tmai, nullptr, &sa.tail_mem) == VK_SUCCESS) {
                if ((ctx_->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
                    void* tp = nullptr;
                    if (ctx_->MapMemory(ctx_->device, sa.tail_mem, 0, tsz, 0, &tp) == VK_SUCCESS && tp) {
                        std::memset(tp, 0, static_cast<size_t>(tsz));
                        ctx_->UnmapMemory(ctx_->device, sa.tail_mem);
                    }
                }
                sa.bound_bytes += tsz;
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset;
                ob.size = sa.mip_tail_size;
                ob.memory = sa.tail_mem;
                ob.memoryOffset = 0;
                init_opq.push_back(ob);
            }
        }
        if (!init_binds.empty() || !init_opq.empty()) {
            VkSparseImageMemoryBindInfo ibi{img, static_cast<uint32_t>(init_binds.size()), init_binds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{img, static_cast<uint32_t>(init_opq.size()), init_opq.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = init_binds.empty() ? 0u : 1u;
            bsi.pImageBinds = init_binds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = init_opq.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = init_opq.empty() ? nullptr : &obi;
            ctx_->LockQueue();
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) {
                platform::Log("tex_cache: sparse initial zero-bind failed (%d) on 0x%llx",
                              static_cast<int>(br), static_cast<unsigned long long>(gpu_va));
                ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                if (sa.tail_mem) ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                ctx_->DestroyImage(ctx_->device, img, nullptr);
                return ImageFailure();
            }
            ctx_->WaitFence(sa.bind_fence);
        }
    } else {
        if (!AllocImageMem(ireq, &dense_mem, &dense_off, &dense_slab, &dense_alloc, &dense_mt)) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            if (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 60u) {
                EvictStale(240u);
            }
            return ImageFailure();
        }
        if (ctx_->BindImageMemory(ctx_->device, img, dense_mem, dense_off) != VK_SUCCESS) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            ReturnImageMem(dense_mem, dense_off, dense_slab, dense_alloc, dense_mt);
            return ImageFailure();
        }
    }

    auto map_swiz = [](uint32_t s) -> VkComponentSwizzle {
        switch (s & 7u) {
        case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
        case 2u: return VK_COMPONENT_SWIZZLE_R;
        case 3u: return VK_COMPONENT_SWIZZLE_G;
        case 4u: return VK_COMPONENT_SWIZZLE_B;
        case 5u: return VK_COMPONENT_SWIZZLE_A;
        case 6u:
        case 7u: return VK_COMPONENT_SWIZZLE_ONE;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
        }
    };
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = host_vk_fmt;
    if (!is_depth_z16 && swizzle_bits != 0) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    const uint32_t base_mip = true_extent_sparse
                                  ? ((min_mip_level < img_mips) ? min_mip_level : 0u)
                                  : ((min_mip_level > level_offset && (min_mip_level - level_offset) < host_mips)
                                         ? (min_mip_level - level_offset) : 0u);
    const uint32_t max_v_mip = true_extent_sparse
                                   ? ((res_max_mip_level < img_mips && res_max_mip_level >= base_mip)
                                          ? res_max_mip_level : (img_mips - 1u))
                                   : ((res_max_mip_level >= level_offset && (res_max_mip_level - level_offset) < host_mips &&
                                       (res_max_mip_level - level_offset) >= base_mip)
                                          ? (res_max_mip_level - level_offset) : (host_mips - 1u));
    ivci.subresourceRange = {img_aspect, base_mip, max_v_mip - base_mip + 1u, 0, depth};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS) {
        // The initial sparse bind, if issued, has completed at this point.
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        if (sa.bind_fence) ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
        if (sa.zero_mem) ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
        if (sa.tail_mem) ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
        if (dense_mem) ReturnImageMem(dense_mem, dense_off, dense_slab, dense_alloc, dense_mt);
        return ImageFailure();
    }
    vram_bytes_ += dense_alloc + sa.bound_bytes;
    sparse_vram_bytes_ += dense_alloc + sa.bound_bytes;

    if (is_depth_z16 && scratch_linear_ != nullptr) {
        const size_t ones_bytes = static_cast<size_t>(host_w) * host_h * 2u;
        uint64_t stage_va = 0;
        if (EnsureScratchLinear(ones_bytes)) {
            std::memset(scratch_linear_, 0xFF, ones_bytes);
            if (staging_.PushCopy(scratch_linear_, ones_bytes, 16, &stage_va)) {
                const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
                staging_.FlushWritten();
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = img;
                to_clr.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, host_mips, 0, depth};
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_clr);
                std::vector<VkBufferImageCopy> clr_b2i;
                clr_b2i.reserve(static_cast<size_t>(host_mips) * depth);
                for (uint32_t m = 0; m < host_mips; ++m) {
                    for (uint32_t l = 0; l < depth; ++l) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = stage_off;
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, m, l, 1u};
                        b2i.imageExtent = {sa.mip_w[m], sa.mip_h[m], 1u};
                        clr_b2i.push_back(b2i);
                    }
                }
                ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(clr_b2i.size()), clr_b2i.data());
                sa.known_hole_fill = true; // D16 uses the all-ones (1.0) fill.
                VkImageMemoryBarrier to_rd{};
                to_rd.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_rd.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_rd.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_rd.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_rd.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_rd.image = img;
                to_rd.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, host_mips, 0, depth};
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_rd);
            } else {
                VkImageMemoryBarrier init_bar{};
                init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                init_bar.image = img;
                init_bar.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &init_bar);
            }
        }
    } else if (!use_sparse_vk && scratch_linear_ != nullptr) {
        // Zero-initialize all layers of a dense color array once on creation using a persistent
        // pre-zeroed 4 MiB VkBuffer (0 CPU memset, 0 WC staging copy!) so paced multi-frame layer
        // streaming always samples clean transparent black without a single-frame upload hitch.
        const size_t zero_bytes = sa.use_gpu_astc
                                      ? (static_cast<size_t>((host_w + 3u) >> 2) * ((host_h + 3u) >> 2) * 16u)
                                      : (static_cast<size_t>(sa.mip_bw[0]) * sa.mip_bh[0] * sa.bpb);
        bool did_zero = false;
        constexpr size_t kZeroBufBytes = 8ull * 1024 * 1024;
        if (zero_bytes > 0 && zero_bytes <= kZeroBufBytes) {
            if (!zero_buf_ready_) {
                if (zero_buf_.Init(ctx_, kZeroBufBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
                    void* zp = nullptr;
                    uint64_t zva = 0;
                    if (zero_buf_.Allocate(kZeroBufBytes, 16, &zp, &zva) && zp != nullptr) {
                        std::memset(zp, 0, kZeroBufBytes);
                        zero_buf_.FlushWritten();
                        zero_buf_ready_ = true;
                    } else {
                        zero_buf_.Shutdown();
                    }
                }
            }
            if (zero_buf_ready_ && zero_bytes <= zero_buf_.Capacity()) {
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = img;
                to_clr.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_clr);
                std::vector<VkBufferImageCopy> clr_b2i;
                clr_b2i.reserve(static_cast<size_t>(host_mips) * depth);
                for (uint32_t m = 0; m < host_mips; ++m) {
                    for (uint32_t l = 0; l < depth; ++l) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = 0;
                        b2i.imageSubresource = {img_aspect, m, l, 1u};
                        b2i.imageExtent = {sa.mip_w[m], sa.mip_h[m], 1u};
                        clr_b2i.push_back(b2i);
                    }
                }
                ctx_->CmdCopyBufferToImage(cb, zero_buf_.Handle(), img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(clr_b2i.size()), clr_b2i.data());
                VkImageMemoryBarrier to_rd{};
                to_rd.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_rd.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_rd.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_rd.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_rd.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_rd.image = img;
                to_rd.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_rd);
                did_zero = true;
                sa.known_hole_fill = true;
            }
        }
        if (!did_zero) {
            VkImageMemoryBarrier init_bar{};
            init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            init_bar.image = img;
            init_bar.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
            init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &init_bar);
        }
    } else {
        VkImageMemoryBarrier init_bar{};
        init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        init_bar.image = img;
        init_bar.subresourceRange = {img_aspect, 0, img_mips, 0, depth};
        init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &init_bar);
    }

    int32_t sidx = -1;
    for (size_t k = 0; k < sparse_arrays_.size(); ++k) {
        const auto& slot = sparse_arrays_[k];
        if (slot.image == VK_NULL_HANDLE && slot.layer_mem.empty() &&
            slot.tail_mem == VK_NULL_HANDLE && slot.zero_mem == VK_NULL_HANDLE &&
            slot.bind_fence == VK_NULL_HANDLE) {
            sidx = static_cast<int32_t>(k);
            sparse_arrays_[k] = std::move(sa);
            break;
        }
    }
    if (sidx < 0) {
        sidx = static_cast<int32_t>(sparse_arrays_.size());
        sparse_arrays_.push_back(std::move(sa));
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    tex.guest_bytes = static_cast<uint64_t>(src_layer_stride) * depth;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.alloc_bytes = dense_alloc;
    tex.mem_type = dense_mt;
    tex.last_frame = cur_frame_;
    tex.image = img;
    tex.memory = dense_mem;
    tex.mem_offset = dense_off;
    tex.slab_id = dense_slab;
    tex.view = view;
    tex.sparse_idx = sidx;
    tex.min_lod_clamp = (true_extent_sparse && mip_base > base_mip)
                            ? static_cast<uint8_t>(mip_base - base_mip)
                            : 0u;
    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    const uint64_t t_sp_ref0 = platform::NowNs();
    populate(sidx);
    const uint64_t t_sp_ref1 = platform::NowNs();
    platform::Log("tex_cache: created SPARSE_ARRAY gpu=0x%llx guest=%ux%ux%u host=%ux%ux%u (skip=%u mips=%u img=%ux%u/%u clamp=%u) fmt=0x%02x vk=%d sparse=%u layer=%lluKiB ref=%.1fms",
                  static_cast<unsigned long long>(gpu_va), width, height, depth, host_w, host_h, depth,
                  level_offset, host_mips, img_w, img_h, img_mips, static_cast<uint32_t>(tex.min_lod_clamp),
                  tic_format, static_cast<int>(host_vk_fmt),
                  use_sparse_vk ? 1u : 0u, static_cast<unsigned long long>(sparse_arrays_[sidx].layer_bytes >> 10),
                  static_cast<double>(t_sp_ref1 - t_sp_ref0) / 1e6);
    return inserted;
}

} // namespace mariachii::gpu

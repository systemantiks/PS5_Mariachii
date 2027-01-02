// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/hot_config.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "platform/ps5/log.h"
#include "gpu/bindless_demand.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>

namespace mariachii::gpu {

bool ParallelRecorder::CreateBindlessHeapLayouts() {
    if (!ctx_ || !ctx_->device || !ctx_->CreateDescriptorSetLayout ||
        !ctx_->GetDescriptorSetLayoutSizeEXT || !ctx_->GetDescriptorSetLayoutBindingOffsetEXT) {
        return false;
    }
    if (empty_set_dsl_ == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        eci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        eci.bindingCount = 0u;
        eci.pBindings = nullptr;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &eci, nullptr, &empty_set_dsl_) != VK_SUCCESS) {
            empty_set_dsl_ = VK_NULL_HANDLE;
            return false;
        }
    }
    if (bindless_heap_dsl_ == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding hb[6]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            hb[i].binding = i;
            hb[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            hb[i].descriptorCount = kBindlessTicSlots;
            hb[i].stageFlags = VK_SHADER_STAGE_ALL;
        }
        hb[4].binding = 4u;
        hb[4].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        hb[4].descriptorCount = kBindlessTscSlots;
        hb[4].stageFlags = VK_SHADER_STAGE_ALL;
        hb[5].binding = 5u;
        hb[5].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        hb[5].descriptorCount = kBindlessTicSlots;
        hb[5].stageFlags = VK_SHADER_STAGE_ALL;
        VkDescriptorSetLayoutCreateInfo hci{};
        hci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        hci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        hci.bindingCount = 6u;
        hci.pBindings = hb;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &hci, nullptr, &bindless_heap_dsl_) != VK_SUCCESS) {
            bindless_heap_dsl_ = VK_NULL_HANDLE;
            return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, bindless_heap_dsl_, &bindless_desc_size_);
        for (uint32_t i = 0u; i < 6u; ++i) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bindless_heap_dsl_, i, &bindless_b_off_[i]);
        }
        const size_t align = (desc_align_ > 64u) ? desc_align_ : 64u;
        bindless_desc_stride_ = AlignUp(static_cast<size_t>(bindless_desc_size_), align);
    }
    return true;
}

bool ParallelRecorder::EnsureBindlessTicHeapInit(VkCommandBuffer (*ensure_cb)(void*), void* cb_user) {
    if (bindless_heap_ready_) return true;
    if (!ctx_ || !ctx_->device || bindless_heap_dsl_ == VK_NULL_HANDLE || bindless_desc_stride_ == 0u ||
        !fallback_tex_ || fallback_tex_->view == VK_NULL_HANDLE || fallback_tex_->view_2d_array == VK_NULL_HANDLE) {
        return false;
    }
    const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
    const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;
    if (img_dsz == 0u || img_dsz > 64u || smp_dsz == 0u || smp_dsz > 64u) return false;

    auto create_dummy_img = [&](VkImageType itype, VkImageCreateFlags flags, uint32_t layers,
                                VkImageViewType vtype, VkImage* out_img, VkDeviceMemory* out_mem,
                                VkImageView* out_view) -> bool {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = flags;
        ici.imageType = itype;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {1u, 1u, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, out_img) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, *out_img, &req);
        const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, out_mem) != VK_SUCCESS ||
            ctx_->BindImageMemory(ctx_->device, *out_img, *out_mem, 0u) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = *out_img;
        ivci.viewType = vtype;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, out_view) != VK_SUCCESS) return false;
        VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
        if (cb != VK_NULL_HANDLE) {
            VkImageMemoryBarrier b0{};
            b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.image = *out_img;
            b0.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b0);
            if (ctx_->CmdClearColorImage) {
                VkClearColorValue cv{};
                cv.float32[3] = 1.0f;
                ctx_->CmdClearColorImage(cb, *out_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
                                         &ivci.subresourceRange);
            }
            VkImageMemoryBarrier b1{};
            b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b1.image = *out_img;
            b1.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b1);
        }
        return true;
    };

    if (bindless_dummy_cube_view_ == VK_NULL_HANDLE &&
        !create_dummy_img(VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 6u, VK_IMAGE_VIEW_TYPE_CUBE,
                          &bindless_dummy_cube_img_, &bindless_dummy_cube_mem_, &bindless_dummy_cube_view_)) {
        DestroyBindlessHeap();
        return false;
    }
    if (bindless_dummy_cube_array_view_ == VK_NULL_HANDLE) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = bindless_dummy_cube_img_;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &bindless_dummy_cube_array_view_) != VK_SUCCESS) {
            DestroyBindlessHeap();
            return false;
        }
    }
    if (bindless_dummy_3d_view_ == VK_NULL_HANDLE &&
        !create_dummy_img(VK_IMAGE_TYPE_3D, 0u, 1u, VK_IMAGE_VIEW_TYPE_3D,
                          &bindless_dummy_3d_img_, &bindless_dummy_3d_mem_, &bindless_dummy_3d_view_)) {
        DestroyBindlessHeap();
        return false;
    }

    const size_t total_bytes = static_cast<size_t>(bindless_desc_stride_) * kFramesInFlight;
    if (!bindless_desc_buf_.Init(ctx_, total_bytes,
                                 VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                     VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
                                 /*demand_sparse=*/false)) {
        DestroyBindlessHeap();
        return false;
    }

    const VkImageView dviews[5] = {
        fallback_tex_->view,
        fallback_tex_->view_2d_array,
        bindless_dummy_cube_view_,
        bindless_dummy_3d_view_,
        bindless_dummy_cube_array_view_,
    };
    static constexpr uint8_t kDummyBind[5] = {0u, 1u, 2u, 3u, 5u};
    for (uint32_t i = 0u; i < 5u; ++i) {
        VkDescriptorImageInfo dii{};
        dii.imageView = dviews[i];
        dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorGetInfoEXT dgi{};
        dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        dgi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        dgi.data.pSampledImage = &dii;
        ctx_->GetDescriptorEXT(ctx_->device, &dgi, img_dsz, bindless_dummy_desc_[kDummyBind[i]]);
    }
    {
        VkSampler dsmp = tex_cache_.DefaultSampler();
        VkDescriptorGetInfoEXT dgi{};
        dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        dgi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
        dgi.data.pSampler = &dsmp;
        ctx_->GetDescriptorEXT(ctx_->device, &dgi, smp_dsz, bindless_dummy_desc_[4]);
    }

    bindless_was_sparse_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tic_shadow_.assign(static_cast<size_t>(kBindlessTicSlots) * 8u, 0u);
    bindless_tic_active_mask_.assign(kBindlessTicSlots, 0u);
    bindless_tic_bound_view_.assign(kBindlessTicSlots, VK_NULL_HANDLE);
    bindless_active_tics_.clear();
    bindless_active_tics_.reserve(4096u);
    bindless_tsc_shadow_.assign(static_cast<size_t>(kBindlessTscSlots) * 8u, 0u);
    bindless_slot_init_[0] = bindless_slot_init_[1] = false;
    bindless_slot_dirty_[0] = bindless_slot_dirty_[1] = false;
    bindless_slot_full_dirty_[0] = bindless_slot_full_dirty_[1] = false;
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        if (!bindless_pending_sync_[s]) bindless_pending_sync_[s] = std::make_unique<BindlessDirtyMask>();
        else bindless_pending_sync_[s]->Clear();
        if (!bindless_flush_mask_[s]) bindless_flush_mask_[s] = std::make_unique<BindlessDirtyMask>();
        else bindless_flush_mask_[s]->Clear();
    }
    bindless_last_tic_pool_ = 0ull;
    bindless_last_tsc_pool_ = 0ull;
    bindless_last_maxwell_gob_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tex_gen_ = 0u;
    bindless_tex_evict_epoch_ = 0u;
    bindless_tex_inval_seq_ = 0u;
    bindless_rt_epoch_ = 0ull;
    bindless_heap_ready_ = true;
    platform::Log("gpu_rec: lazily initialized set2 bindless TIC/TSC heap (%.2f MiB x %u, img=%zuB smp=%zuB)",
                  static_cast<double>(bindless_desc_size_) / (1024.0 * 1024.0),
                  kFramesInFlight, img_dsz, smp_dsz);
    return true;
}

void ParallelRecorder::ResetBindlessHeapState() {
    bindless_last_tic_pool_ = 0ull;
    bindless_last_tsc_pool_ = 0ull;
    seen_maxwell_bindless_ = false;
    bindless_last_maxwell_gob_ = false;
    bindless_tic_full_seeded_ = false;
    bindless_tsc_seeded_ = false;
    bindless_tic_map_epoch_ = 0ull;
    bindless_tsc_map_epoch_ = 0ull;
    bindless_tex_gen_ = 0u;
    bindless_tex_evict_epoch_ = 0u;
    bindless_tex_inval_seq_ = 0u;
    bindless_rt_epoch_ = 0ull;
    bindless_touch_cursor_ = 0u;
    bindless_retry_cursor_ = 0u;
    bindless_table_cache_cnt_ = 0u;
    bindless_was_sparse_ = false;
    replay_has_texture_history_ = false;
    bindless_slot_init_[0] = bindless_slot_init_[1] = false;
    bindless_slot_dirty_[0] = bindless_slot_dirty_[1] = false;
    bindless_slot_full_dirty_[0] = bindless_slot_full_dirty_[1] = false;
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        if (bindless_pending_sync_[s]) bindless_pending_sync_[s]->Clear();
        if (bindless_flush_mask_[s]) bindless_flush_mask_[s]->Clear();
    }
    if (!bindless_tic_shadow_.empty()) std::fill(bindless_tic_shadow_.begin(), bindless_tic_shadow_.end(), 0u);
    if (!bindless_tic_active_mask_.empty()) std::fill(bindless_tic_active_mask_.begin(), bindless_tic_active_mask_.end(), uint8_t{0u});
    if (!bindless_tic_bound_view_.empty()) std::fill(bindless_tic_bound_view_.begin(), bindless_tic_bound_view_.end(), VK_NULL_HANDLE);
    bindless_active_tics_.clear();
    if (!bindless_tsc_shadow_.empty()) std::fill(bindless_tsc_shadow_.begin(), bindless_tsc_shadow_.end(), 0u);
}

void ParallelRecorder::DestroyBindlessHeap() {
    bindless_heap_ready_ = false;
    ResetBindlessHeapState();
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        bindless_pending_sync_[s].reset();
        bindless_flush_mask_[s].reset();
    }
    bindless_tic_shadow_.clear();
    bindless_tic_active_mask_.clear();
    bindless_tic_bound_view_.clear();
    bindless_tsc_shadow_.clear();
    bindless_desc_buf_.Shutdown();
}

void ParallelRecorder::FlushBindlessDescSlot(uint32_t slot) {
    if (!bindless_heap_ready_ || !bindless_slot_dirty_[slot]) return;
    const size_t slot_base = static_cast<size_t>(slot) * bindless_desc_stride_;
    auto* fm = bindless_flush_mask_[slot].get();
    if (bindless_slot_full_dirty_[slot]) {
        bindless_desc_buf_.FlushCpuRange(slot_base, bindless_desc_size_);
        bindless_slot_full_dirty_[slot] = false;
        if (fm) fm->Clear();
    } else if (fm && !fm->Empty()) {
        const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
        const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;
        auto flush_bits = [&](const uint64_t* words, uint32_t n_words, uint8_t b, size_t dsz) {
            const size_t b_base = slot_base + static_cast<size_t>(bindless_b_off_[b]);
            size_t run_start = 0u, run_end = 0u;
            for (uint32_t w = 0u; w < n_words; ++w) {
                uint64_t bits = words[w];
                while (bits != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ull;
                    const size_t lo = b_base + static_cast<size_t>(idx) * dsz;
                    const size_t hi = lo + dsz;
                    if (run_end == 0u) {
                        run_start = lo;
                        run_end = hi;
                    } else if (lo <= run_end + 64u) {
                        run_end = hi;
                    } else {
                        bindless_desc_buf_.FlushCpuRangeNoFence(run_start, run_end - run_start);
                        run_start = lo;
                        run_end = hi;
                    }
                }
            }
            if (run_end > run_start) {
                bindless_desc_buf_.FlushCpuRangeNoFence(run_start, run_end - run_start);
            }
        };
        for (uint8_t ib = 0u; ib < BindlessDirtyMask::kImgBindings; ++ib) {
            const uint8_t b = (ib < 4u) ? ib : 5u;
            if (fm->any_img[ib]) flush_bits(fm->img[ib], BindlessDirtyMask::kImgWords, b, img_dsz);
        }
        if (fm->any_smp) flush_bits(fm->smp, BindlessDirtyMask::kSmpWords, 4u, smp_dsz);
        bindless_desc_buf_.FlushCpuFence();
        fm->Clear();
    }
    bindless_slot_dirty_[slot] = false;
}

bool ParallelRecorder::ResolveBindlessCbufTableSpan(
    uint64_t tbl_gva, uint64_t tbl_sz_hint, const uint8_t* fastmem_base,
    TranslateSpanFn translate_span, uint64_t (*translate_va)(uint64_t, void*),
    TranslateSpanWorkerFn translate_span_ts, uint32_t wid, void* user,
    uint64_t* out_base, uint32_t* out_size, uint32_t* out_tbl_size) {
    if (out_base) *out_base = 0ull;
    if (out_size) *out_size = 0u;
    if (out_tbl_size) *out_tbl_size = 0u;
    if (tbl_gva < 0x100000ull || !fastmem_base) return false;
    const uint32_t frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    std::lock_guard<std::mutex> lk(bindless_table_mtx_);
    for (uint32_t i = 0u; i < bindless_table_cache_cnt_; ++i) {
        if (bindless_table_cache_[i].tbl_gva == tbl_gva && bindless_table_cache_[i].frame == frame) {
            if (bindless_table_cache_[i].heap_base == 0ull) return false;
            if (out_base) *out_base = bindless_table_cache_[i].heap_base;
            if (out_size) *out_size = bindless_table_cache_[i].heap_size;
            if (out_tbl_size) *out_tbl_size = bindless_table_cache_[i].tbl_size;
            return true;
        }
    }

    constexpr uint64_t kMaxScanBytes = 2ull * 1024ull * 1024ull; // up to 262,144 descriptors
    uint64_t scan_bytes = kMaxScanBytes;
    const uint32_t hint_lo = static_cast<uint32_t>(tbl_sz_hint & 0xFFFFFFFFull);
    const uint32_t hint_hi = static_cast<uint32_t>(tbl_sz_hint >> 32);
    if (hint_lo >= 64u && hint_lo <= 4u * 1024u * 1024u && (hint_lo & 7u) == 0u &&
        (hint_hi == 0u || static_cast<uint64_t>(hint_hi) * 8ull == hint_lo)) {
        // Vulkan ICD / NVN2 root descriptor table slot: {u64 tbl_va, u32 byte_size, u32 entry_count}
        scan_bytes = hint_lo;
    } else if (hint_lo == 0u && hint_hi >= 16u && hint_hi <= 524288u) {
        scan_bytes = static_cast<uint64_t>(hint_hi) * 8ull;
    } else if (hint_hi == 0u && hint_lo >= 16u && hint_lo <= 524288u) {
        const uint64_t from_cnt = static_cast<uint64_t>(hint_lo) * 8ull;
        if (from_cnt <= 4ull * 1024ull * 1024ull) scan_bytes = from_cnt;
    }

    struct Bucket {
        uint64_t key = 0;
        uint64_t min_va = UINT64_MAX;
        uint64_t max_end = 0;
        uint32_t count = 0;
    };
    Bucket buckets[16]{};
    uint32_t bucket_cnt = 0u;
    uint64_t global_min = UINT64_MAX;
    uint64_t global_max = 0ull;
    uint32_t total_valid = 0u;

    auto process_desc = [&](uint64_t desc) {
        if (desc == 0ull) return;
        const uint64_t d_va = (desc & 0xFFFFFFFFFull) << 4;
        if (d_va < 0x100000ull || d_va >= 0x10000000000ull) return;
        uint64_t d_sz = ((desc >> 45) & 0x7FFFFull) << 4;
        if (d_sz == 0ull) d_sz = 256ull;
        if (d_sz > 16ull * 1024ull * 1024ull) return;
        const uint64_t d_end = d_va + d_sz;
        if (d_va < global_min) global_min = d_va;
        if (d_end > global_max) global_max = d_end;
        ++total_valid;
        const uint64_t bkey = d_va >> 26; // 64 MiB buckets
        for (uint32_t bi = 0u; bi < bucket_cnt; ++bi) {
            if (buckets[bi].key == bkey) {
                if (d_va < buckets[bi].min_va) buckets[bi].min_va = d_va;
                if (d_end > buckets[bi].max_end) buckets[bi].max_end = d_end;
                ++buckets[bi].count;
                return;
            }
        }
        if (bucket_cnt < 16u) {
            buckets[bucket_cnt++] = {bkey, d_va, d_end, 1u};
        }
    };

    uint64_t scanned_bytes = 0ull;
    const GpuSsboRange* gw_tbl = FindCoveringGpuWrittenRange(tbl_gva, 8u);
    if (gw_tbl != nullptr && gw_tbl->hva >= ssbo_pool_.GpuBase() && ssbo_pool_.MappedBase() != nullptr) {
        const uint64_t rel = tbl_gva - gw_tbl->gva;
        const uint64_t avail = (gw_tbl->end > tbl_gva) ? (gw_tbl->end - tbl_gva) : 0ull;
        uint64_t lim = (avail < scan_bytes) ? avail : scan_bytes;
        const uint64_t pool_off = (gw_tbl->hva - ssbo_pool_.GpuBase()) + rel;
        if (pool_off < ssbo_pool_.Capacity()) {
            const uint64_t cap_rem = ssbo_pool_.Capacity() - pool_off;
            if (lim > cap_rem) lim = cap_rem;
            if (lim >= 8ull && ssbo_pool_.IsRangeResident(static_cast<size_t>(pool_off), static_cast<size_t>(lim))) {
                scanned_bytes = lim;
                const uint8_t* ptr = ssbo_pool_.MappedBase() + pool_off;
                for (uint64_t off = 0ull; off + 8ull <= lim; off += 8ull) {
                    uint64_t desc = 0ull;
                    std::memcpy(&desc, ptr + off, 8u);
                    process_desc(desc);
                }
            }
        }
    } else {
        uint64_t off = 0ull;
        while (off + 8ull <= scan_bytes) {
            uint64_t contig = 0ull;
            uint64_t cpu = 0ull;
            if (translate_span_ts != nullptr) {
                cpu = translate_span_ts(tbl_gva + off, &contig, wid, user);
            } else if (translate_span != nullptr) {
                cpu = translate_span(tbl_gva + off, &contig, user);
            } else if (translate_va != nullptr) {
                cpu = translate_va(tbl_gva + off, user);
                contig = 0x1000ull - ((tbl_gva + off) & 0xFFFull);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 8ull) break;
            const uint64_t take = ((scan_bytes - off) < contig) ? (scan_bytes - off) : contig;
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            const uint64_t aligned = take & ~7ull;
            for (uint64_t k = 0ull; k < aligned; k += 8ull) {
                uint64_t desc = 0ull;
                std::memcpy(&desc, ptr + k, 8u);
                process_desc(desc);
            }
            off += aligned;
            if (aligned < take) break;
        }
        scanned_bytes = off;
    }

    const uint32_t tbl_size = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(scanned_bytes, 65536ull), 4ull * 1024ull * 1024ull));
    uint64_t best_base = 0ull;
    uint32_t best_size = 0u;
    if (total_valid > 0u) {
        constexpr uint64_t kMaxHeapSpan = 64ull * 1024ull * 1024ull;
        if (global_max > global_min && (global_max - global_min) <= kMaxHeapSpan) {
            best_base = global_min & ~15ull;
            uint64_t span = (global_max - best_base + 15ull) & ~15ull;
            if (span < 256ull) span = 256ull;
            if (span > kMaxHeapSpan) span = kMaxHeapSpan;
            best_size = static_cast<uint32_t>(span);
        } else if (bucket_cnt > 0u) {
            uint32_t best_b = 0u;
            for (uint32_t bi = 1u; bi < bucket_cnt; ++bi) {
                if (buckets[bi].count > buckets[best_b].count) best_b = bi;
            }
            best_base = buckets[best_b].min_va & ~15ull;
            uint64_t span = (buckets[best_b].max_end - best_base + 15ull) & ~15ull;
            if (span < 256ull) span = 256ull;
            if (span > kMaxHeapSpan) span = kMaxHeapSpan;
            best_size = static_cast<uint32_t>(span);
        }
    }

    if (bindless_table_cache_cnt_ > 0u && bindless_table_cache_[0].frame != frame) {
        bindless_table_cache_cnt_ = 0u;
    }
    bool updated = false;
    for (uint32_t i = 0u; i < bindless_table_cache_cnt_; ++i) {
        if (bindless_table_cache_[i].tbl_gva == tbl_gva) {
            bindless_table_cache_[i] = {tbl_gva, best_base, best_size, tbl_size, frame};
            updated = true;
            break;
        }
    }
    if (!updated && bindless_table_cache_cnt_ < kMaxBindlessTableCache) {
        bindless_table_cache_[bindless_table_cache_cnt_++] = {tbl_gva, best_base, best_size, tbl_size, frame};
    }
    static uint32_t s_bt_logs = 0u;
    if (best_base != 0ull && s_bt_logs < 8u) {
        ++s_bt_logs;
        platform::Log("gpu_rec: bindless_cbuf_table tbl=0x%llx(%.2f MiB) -> heap=0x%llx size=%.2f MiB (valid=%u)",
                      static_cast<unsigned long long>(tbl_gva),
                      static_cast<double>(tbl_size) / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(best_base),
                      static_cast<double>(best_size) / (1024.0 * 1024.0), total_valid);
    }
    if (best_base == 0ull) return false;
    if (out_base) *out_base = best_base;
    if (out_size) *out_size = best_size;
    if (out_tbl_size) *out_tbl_size = tbl_size;
    return true;
}

void ParallelRecorder::SyncBindlessTicTscHeap(
    uint64_t tic_pool_va, uint64_t tsc_pool_va, const uint8_t* fastmem_base,
    TranslateSpanFn translate_span, uint64_t (*translate_va)(uint64_t, void*), void* user,
    VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*), void* cb_user, uint64_t cur_rt_frame,
    const BindlessDemand* demand, bool is_maxwell_gob) {
    static_assert(kBindlessTicSlots == BindlessDemand::kSlots);
    if (!EnsureBindlessTicHeapInit(ensure_cb, cb_user)) return;
    uint8_t* mapped = bindless_desc_buf_.MappedBase();
    if (!mapped) return;
    const uint32_t slot = cur_slot_;
    const uint32_t other = slot ^ 1u;
    uint8_t* slot_ptr = mapped + static_cast<size_t>(slot) * bindless_desc_stride_;
    const uint8_t* other_ptr = mapped + static_cast<size_t>(other) * bindless_desc_stride_;
    const size_t img_dsz = ctx_->desc_buf_props.sampledImageDescriptorSize;
    const size_t smp_dsz = ctx_->desc_buf_props.samplerDescriptorSize;

    auto fill_slot_dummies = [&](uint8_t* dst, bool do_tics, bool do_tscs) {
        if (do_tics) {
            static constexpr uint8_t kImgB[BindlessDirtyMask::kImgBindings] = {0u, 1u, 2u, 3u, 5u};
            for (const uint8_t b : kImgB) {
                uint8_t* bp = dst + bindless_b_off_[b];
                for (uint32_t i = 0u; i < kBindlessTicSlots; ++i) {
                    std::memcpy(bp + static_cast<size_t>(i) * img_dsz, bindless_dummy_desc_[b], img_dsz);
                }
            }
        }
        if (do_tscs) {
            uint8_t* bp = dst + bindless_b_off_[4];
            for (uint32_t i = 0u; i < kBindlessTscSlots; ++i) {
                std::memcpy(bp + static_cast<size_t>(i) * smp_dsz, bindless_dummy_desc_[4], smp_dsz);
            }
        }
    };

    auto* fl_mask = bindless_flush_mask_[slot].get();
    auto* ps_cur = bindless_pending_sync_[slot].get();
    auto* ps_other = bindless_pending_sync_[other].get();

    auto mark_flush_slot = [&](uint8_t b, uint32_t idx) {
        bindless_slot_dirty_[slot] = true;
        if (!bindless_slot_full_dirty_[slot] && fl_mask) {
            if (fl_mask->Set(b, idx) && fl_mask->count >= 16384u) {
                bindless_slot_full_dirty_[slot] = true;
                fl_mask->Clear();
            }
        }
    };

    const bool tic_mode_reset =
        (bindless_last_tic_pool_ != 0ull && is_maxwell_gob != bindless_last_maxwell_gob_);
    const bool tic_pool_reset =
        (tic_pool_va != 0ull && bindless_last_tic_pool_ != 0ull && tic_pool_va != bindless_last_tic_pool_) ||
        tic_mode_reset;
    const bool tsc_pool_reset =
        (tsc_pool_va != 0ull && bindless_last_tsc_pool_ != 0ull && tsc_pool_va != bindless_last_tsc_pool_);

    if (!bindless_slot_init_[slot]) {
        if (bindless_slot_init_[other] && !(tic_pool_reset && tsc_pool_reset)) {
            std::memcpy(slot_ptr, other_ptr, static_cast<size_t>(bindless_desc_size_));
        } else {
            fill_slot_dummies(slot_ptr, true, true);
        }
        if (ps_cur) ps_cur->Clear();
        bindless_slot_init_[slot] = true;
        bindless_slot_dirty_[slot] = true;
        bindless_slot_full_dirty_[slot] = true;
        if (fl_mask) fl_mask->Clear();
    } else if (ps_cur && !ps_cur->Empty()) {
        if (!tic_pool_reset) {
            for (uint8_t ib = 0u; ib < BindlessDirtyMask::kImgBindings; ++ib) {
                if (!ps_cur->any_img[ib]) continue;
                const uint8_t b = (ib < 4u) ? ib : 5u;
                const size_t b_off = static_cast<size_t>(bindless_b_off_[b]);
                for (uint32_t w = 0u; w < BindlessDirtyMask::kImgWords; ++w) {
                    uint64_t bits = ps_cur->img[ib][w];
                    while (bits != 0ull) {
                        const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= bits - 1ull;
                        const size_t off = b_off + static_cast<size_t>(idx) * img_dsz;
                        std::memcpy(slot_ptr + off, other_ptr + off, img_dsz);
                        mark_flush_slot(b, idx);
                    }
                }
            }
        }
        if (!tsc_pool_reset && ps_cur->any_smp) {
            const size_t b_off = static_cast<size_t>(bindless_b_off_[4]);
            for (uint32_t w = 0u; w < BindlessDirtyMask::kSmpWords; ++w) {
                uint64_t bits = ps_cur->smp[w];
                while (bits != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ull;
                    const size_t off = b_off + static_cast<size_t>(idx) * smp_dsz;
                    std::memcpy(slot_ptr + off, other_ptr + off, smp_dsz);
                    mark_flush_slot(4u, idx);
                }
            }
        }
        ps_cur->Clear();
    }

    auto write_img_desc = [&](uint8_t b, uint32_t idx, const void* bytes) {
        const size_t off = static_cast<size_t>(bindless_b_off_[b]) + static_cast<size_t>(idx) * img_dsz;
        std::memcpy(slot_ptr + off, bytes, img_dsz);
        mark_flush_slot(b, idx);
        if (bindless_slot_init_[other] && ps_other) ps_other->Set(b, idx);
    };
    auto write_smp_desc = [&](uint32_t idx, const void* bytes) {
        const size_t off = static_cast<size_t>(bindless_b_off_[4]) + static_cast<size_t>(idx) * smp_dsz;
        std::memcpy(slot_ptr + off, bytes, smp_dsz);
        mark_flush_slot(4u, idx);
        if (bindless_slot_init_[other] && ps_other) ps_other->Set(4u, idx);
    };
    auto clear_tic_slot = [&](uint32_t idx) {
        const uint8_t m = bindless_tic_active_mask_[idx];
        for (uint8_t b = 0u; b < 4u; ++b) {
            if ((m & (1u << b)) != 0u) write_img_desc(b, idx, bindless_dummy_desc_[b]);
        }
        if ((m & 0x40u) != 0u) write_img_desc(5u, idx, bindless_dummy_desc_[5]);
        bindless_tic_active_mask_[idx] = 0u;
        bindless_tic_bound_view_[idx] = VK_NULL_HANDLE;
    };

    if ((tic_pool_va != 0ull && tic_pool_va != bindless_last_tic_pool_) || tic_mode_reset) {
        if (bindless_last_tic_pool_ != 0ull) {
            fill_slot_dummies(slot_ptr, true, false);
            bindless_slot_init_[other] = false;
            if (ps_other) ps_other->Clear();
            bindless_slot_dirty_[slot] = true;
            bindless_slot_full_dirty_[slot] = true;
            if (fl_mask) fl_mask->Clear();
            std::fill(bindless_tic_shadow_.begin(), bindless_tic_shadow_.end(), 0u);
            std::fill(bindless_tic_active_mask_.begin(), bindless_tic_active_mask_.end(), uint8_t{0u});
            std::fill(bindless_tic_bound_view_.begin(), bindless_tic_bound_view_.end(), VK_NULL_HANDLE);
            bindless_active_tics_.clear();
        }
        if (tic_pool_va != 0ull) bindless_last_tic_pool_ = tic_pool_va;
        bindless_last_maxwell_gob_ = is_maxwell_gob;
        bindless_tic_full_seeded_ = false;
    }
    if (tsc_pool_va != 0ull && tsc_pool_va != bindless_last_tsc_pool_) {
        if (bindless_last_tsc_pool_ != 0ull) {
            fill_slot_dummies(slot_ptr, false, true);
            bindless_slot_init_[other] = false;
            if (ps_other) ps_other->Clear();
            bindless_slot_dirty_[slot] = true;
            bindless_slot_full_dirty_[slot] = true;
            if (fl_mask) fl_mask->Clear();
            std::fill(bindless_tsc_shadow_.begin(), bindless_tsc_shadow_.end(), 0u);
        }
        bindless_last_tsc_pool_ = tsc_pool_va;
        bindless_tsc_seeded_ = false;
    }

    uint32_t spec_uploads = 0u;
#ifndef MARIACHII_HOST_BUILD
    const size_t spec_vram_limit = (static_cast<size_t>(HOT_PARAM(tex_vram_soft_mib)) * 7u / 8u) << 20;
    constexpr uint32_t kMaxSpecUploadsPerFrame = 64u;
#endif

    auto resolve_one_tic = [&](uint32_t idx, const uint32_t tic[8], bool skip_if_same_view,
                               bool allow_speculative_upload, bool bounded_fallback) {
        const uint32_t tic_fmt = tic[0] & 0x7Fu;
        const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
        const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
        const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
        const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
        const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
        const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
        const bool srgb = ((tic[4] >> 22) & 1u) != 0u;
        const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
        const uint32_t comp_type = (tic[0] >> 7) & 7u;
        if (hdr_ver == 0u || tex_type == 0u || tex_type == 6u || tex_gva < 0x100000ull ||
            width == 0u || height == 0u || width > 16384u || height > 16384u) {
            clear_tic_slot(idx);
            return;
        }
        uint8_t new_mask = 0u;
        VkImageView primary_view = VK_NULL_HANDLE;
        VkImageView arr_view = VK_NULL_HANDLE;
        VkImageViewType primary_vt = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
        bool is_live_surf = false;
        bool neg_cached = false;

        // 1. Check live GPU surfaces (rt_pool_ / vol_pool_ / depth_pool_) via ImageRegistry.
        {
            SurfaceQuery sq{};
            sq.gpu_va = tex_gva;
            sq.width = width;
            sq.height = height;
            sq.depth = depth;
            sq.tex_type = tex_type;
            sq.tic_fmt = tic_fmt;
            sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
            sq.srgb = srgb;
            SurfaceMatch sm = image_registry_.Find(sq);
            if (!sm.matched && image_registry_.HasAnyCpuVa() && translate_va != nullptr) {
                const uint64_t tcva = translate_va(tex_gva, user);
                if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                    sm = image_registry_.FindByCpuVa(tcva, sq);
                }
            }
            if (sm.matched) {
                bool valid_live = true;
                if (sm.kind == SurfaceKind::Rt) {
                    valid_live = (sm.slot < kMaxRtSlots && rt_pool_[sm.slot].image != VK_NULL_HANDLE &&
                                  (rt_pool_[sm.slot].ever_rendered || rt_pool_[sm.slot].used_this_frame));
                } else if (sm.kind == SurfaceKind::Depth) {
                    valid_live = (sm.slot < depth_pool_active_ && depth_pool_[sm.slot].image != VK_NULL_HANDLE);
                } else if (sm.kind == SurfaceKind::Vol) {
                    valid_live = (sm.slot < vol_pool_active_ && vol_pool_[sm.slot].image != VK_NULL_HANDLE);
                }
                if (valid_live) {
                    const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                ? tegra::TicSampledCompType(tic[0]) : comp_type;
                    uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                    DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                    const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/true,
                        tex_type == 5u, UINT32_MAX, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                    if (reg_tex != nullptr && reg_tex->view != VK_NULL_HANDLE) {
                        primary_view = reg_tex->view;
                        is_live_surf = true;
                        if (sm.kind == SurfaceKind::Vol) {
                            const auto& vl = vol_pool_[sm.slot];
                            if (sm.view == SurfaceViewVariant::Cube) primary_vt = VK_IMAGE_VIEW_TYPE_CUBE;
                            else if (sm.view == SurfaceViewVariant::CubeArray) primary_vt = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                            else if (vl.tex_type == 2u) primary_vt = VK_IMAGE_VIEW_TYPE_3D;
                            else primary_vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                        } else if (sm.kind == SurfaceKind::Depth) {
                            primary_vt = (sm.view == SurfaceViewVariant::DepthArray || tex_type == 5u)
                                             ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        } else {
                            primary_vt = (tex_type == 5u && !reg_tex->view_is_2d)
                                             ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        }
                    }
                }
            }
        }

        // 2. Otherwise resolve from TextureCache (find or upload on upload_cb_).
        if (primary_view == VK_NULL_HANDLE) {
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (is_maxwell_gob || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
            const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                  ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                  ((srgb ? 1ull : 0ull) << 10) |
                                  ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                  ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                  ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                  ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                  ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                  ((maxwell_gob ? 1ull : 0ull) << 52);
            const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
            const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
            const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
            const uint32_t tws = (tic[3] >> 10) & 7u;
            const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                       ? ((tic[3] & 0xFFFFu) << 5) : 0u;
            const uint32_t max_mip = (tic[3] >> 28) & 0xFu;

            const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                          (width > 4096u || height > 4096u ||
                                           static_cast<uint64_t>(width) * height * depth > 8ull * 1024ull * 1024ull));
            const CachedTexture* ct = tex_cache_.Find(tex_gva, width, height, vkey);
            const bool can_spec_upload = allow_speculative_upload
#ifndef MARIACHII_HOST_BUILD
                                         && (!bounded_fallback ||
                                             ((spec_uploads < kMaxSpecUploadsPerFrame) &&
                                              (tex_cache_.VramBytes() < spec_vram_limit)))
#else
                                         && (!bounded_fallback || !replay_has_texture_history_)
#endif
                ;
            if (is_sparse_array && translate_span != nullptr && fastmem_base != nullptr) {
                if ((ct == nullptr && can_spec_upload) || (ct != nullptr && tex_cache_.NeedsSparseRefresh(ct))) {
                    const bool was_new = (ct == nullptr);
                    VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
                    if (cb != VK_NULL_HANDLE) {
                        bool staging_full = false;
                        ct = tex_cache_.UploadSparseArrayFromTic(
                            cb, tex_gva, fastmem_base, translate_span, user,
                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                            comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob,
                            cur_frame_translate_span_ts_);
                        if (staging_full && flush_cb) {
                            flush_cb(cb_user);
                            cb = ensure_cb(cb_user);
                            if (cb != VK_NULL_HANDLE) {
                                ct = tex_cache_.UploadSparseArrayFromTic(
                                    cb, tex_gva, fastmem_base, translate_span, user,
                                    width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                                    comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob,
                                    cur_frame_translate_span_ts_);
                            }
                        }
                        if (was_new && ct != nullptr && bounded_fallback) ++spec_uploads;
                    }
                }
            } else if (ct == nullptr && can_spec_upload && fastmem_base != nullptr) {
                uint64_t tex_contig = 0ull;
                const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                        : (translate_va ? translate_va(tex_gva, user) : 0ull);
                if (tex_cpu >= 0x100000ull && tex_cpu < 0x4000000000ull) {
                    VkCommandBuffer cb = ensure_cb ? ensure_cb(cb_user) : VK_NULL_HANDLE;
                    if (cb != VK_NULL_HANDLE) {
                        bool staging_full = false;
                        ct = tex_cache_.UploadFromTic(
                            cb, tex_gva, fastmem_base + tex_cpu,
                            width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                            &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                            tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                            {fastmem_base, translate_span, user, capture_reads_});
                        if (ct == nullptr && staging_full && flush_cb) {
                            flush_cb(cb_user);
                            cb = ensure_cb(cb_user);
                            if (cb != VK_NULL_HANDLE) {
                                ct = tex_cache_.UploadFromTic(
                                    cb, tex_gva, fastmem_base + tex_cpu,
                                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                    {fastmem_base, translate_span, user, capture_reads_});
                            }
                        }
                        if (ct != nullptr && bounded_fallback) ++spec_uploads;
                    }
                }
            }
            if (ct != nullptr && ct->view != VK_NULL_HANDLE) {
                primary_view = ct->view;
                primary_vt = tex_cache_.ViewTypeOf(ct);
                if (primary_vt == VK_IMAGE_VIEW_TYPE_2D && ct->view_2d_array != VK_NULL_HANDLE) {
                    arr_view = ct->view_2d_array;
                }
            } else if (ct != nullptr) {
                neg_cached = true;
            }
        }

        // Fast-path: if the resolved view and target binding mask match what is already
        // populated in both descriptor buffer slots, skip GetDescriptorEXT and clflushopt.
        if (skip_if_same_view && primary_view != VK_NULL_HANDLE && primary_view == bindless_tic_bound_view_[idx]) {
            uint8_t want_mask = 0u;
            if (primary_vt == VK_IMAGE_VIEW_TYPE_2D) {
                want_mask = (arr_view != VK_NULL_HANDLE) ? 0x03u : 0x01u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                want_mask = 0x02u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE) {
                want_mask = 0x04u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_3D) {
                want_mask = 0x08u;
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
                want_mask = 0x40u;
            }
            const uint8_t want_final = want_mask | (is_live_surf ? 0x10u : 0u);
            if (want_mask != 0u && bindless_tic_active_mask_[idx] == want_final) {
                return;
            }
        }

        auto write_view_to_binding = [&](uint8_t b, VkImageView iv) {
            VkDescriptorImageInfo dii{};
            dii.imageView = iv;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorGetInfoEXT dgi{};
            dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            dgi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            dgi.data.pSampledImage = &dii;
            uint8_t raw[64]{};
            ctx_->GetDescriptorEXT(ctx_->device, &dgi, img_dsz, raw);
            write_img_desc(b, idx, raw);
            new_mask |= (b < 4u) ? static_cast<uint8_t>(1u << b) : uint8_t{0x40u};
        };

        if (primary_view != VK_NULL_HANDLE) {
            if (primary_vt == VK_IMAGE_VIEW_TYPE_2D) {
                write_view_to_binding(0u, primary_view);
                if (arr_view != VK_NULL_HANDLE) write_view_to_binding(1u, arr_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                write_view_to_binding(1u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE) {
                write_view_to_binding(2u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_3D) {
                write_view_to_binding(3u, primary_view);
            } else if (primary_vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
                write_view_to_binding(5u, primary_view);
            }
        }
        const uint8_t old_mask = bindless_tic_active_mask_[idx] & 0x4Fu;
        const uint8_t cleared = static_cast<uint8_t>(old_mask & ~new_mask);
        for (uint8_t b = 0u; b < 4u; ++b) {
            if ((cleared & (1u << b)) != 0u) write_img_desc(b, idx, bindless_dummy_desc_[b]);
        }
        if ((cleared & 0x40u) != 0u) write_img_desc(5u, idx, bindless_dummy_desc_[5]);
        const uint8_t final_mask =
            new_mask | (is_live_surf ? 0x10u : (new_mask == 0u ? (neg_cached ? 0x80u : 0x20u) : 0u));
        if (bindless_tic_active_mask_[idx] == 0u && final_mask != 0u) {
            bindless_active_tics_.push_back(idx);
        }
        bindless_tic_active_mask_[idx] = final_mask;
        bindless_tic_bound_view_[idx] = primary_view;
    };

    uint32_t tic_updated = 0u;
    uint32_t tsc_updated = 0u;
    if (demand && tic_pool_va >= 0x100000ull && fastmem_base && !(tic_pool_va & 31u)) {
        // Retire unreachable slots and clear ONLY their 32-byte shadow entry so the next
        // unrestricted pass re-evaluates them without a 2 MiB full-table shadow wipe.
        const uint64_t cur_inval_seq = tex_cache_.InvalViewSeq();
        const uint64_t inval_delta = cur_inval_seq - bindless_tex_inval_seq_;
        const bool tex_evict_changed =
            (tex_cache_.EvictEpoch() != bindless_tex_evict_epoch_) ||
            (inval_delta > TextureCache::kInvalViewRing);
        VkImageView inval_views[TextureCache::kInvalViewRing]{};
        uint32_t inval_view_cnt = 0u;
        if (!tex_evict_changed && inval_delta > 0u) {
            for (uint64_t s = bindless_tex_inval_seq_; s < cur_inval_seq; ++s) {
                const VkImageView v = tex_cache_.InvalViewAt(s);
                if (v != VK_NULL_HANDLE) inval_views[inval_view_cnt++] = v;
            }
        }
        auto view_was_invalidated = [&](VkImageView v) -> bool {
            if (inval_view_cnt == 0u || v == VK_NULL_HANDLE) return false;
            for (uint32_t k = 0u; k < inval_view_cnt; ++k) {
                if (inval_views[k] == v) return true;
            }
            return false;
        };
        const bool tex_gen_changed = (tex_cache_.Generation() != bindless_tex_gen_);
        const bool rt_ep_changed = (rt_struct_epoch_ != bindless_rt_epoch_);
        size_t keep = 0;
        for (const auto index : bindless_active_tics_) {
            if (!demand->Contains(index)) {
                clear_tic_slot(index);
                std::memset(&bindless_tic_shadow_[static_cast<size_t>(index) * 8u], 0, 32u);
            } else if (bindless_tic_active_mask_[index]) {
                bindless_active_tics_[keep++] = index;
            }
        }
        bindless_active_tics_.resize(keep);
        demand->Visit([&](uint32_t idx) {
            const uint64_t address = tic_pool_va + static_cast<uint64_t>(idx) * 32u;
            uint64_t len = 32;
            const uint64_t cpu = translate_span ? translate_span(address, &len, user)
                                               : translate_va ? translate_va(address, user) : 0;
            auto* sh = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
            if (cpu < 0x100000ull || cpu > 0x4000000000ull - 32 || len < 32) {
                std::memset(sh, 0, 32);
                clear_tic_slot(idx);
                return;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, 32);
            const bool changed = std::memcmp(sh, fastmem_base + cpu, 32) != 0;
            if (changed) {
                std::memcpy(sh, fastmem_base + cpu, 32);
                ++tic_updated;
            }
            const uint8_t cur_mask = bindless_tic_active_mask_[idx];
            const bool slot_view_inval = view_was_invalidated(bindless_tic_bound_view_[idx]);
            const bool need_recheck = changed || tex_evict_changed || slot_view_inval || rt_ep_changed ||
                                      (tex_gen_changed && ((cur_mask & 0x20u) != 0u || (cur_mask & 0x0Fu) == 0u));
            resolve_one_tic(idx, sh, !need_recheck,
                            /*allow_speculative_upload=*/true, /*bounded_fallback=*/false);
        });
        bindless_active_tics_.erase(std::remove_if(bindless_active_tics_.begin(), bindless_active_tics_.end(),
            [&](uint32_t i) { return !bindless_tic_active_mask_[i]; }), bindless_active_tics_.end());
        bindless_tex_gen_ = tex_cache_.Generation();
        bindless_tex_evict_epoch_ = tex_cache_.EvictEpoch();
        bindless_tex_inval_seq_ = cur_inval_seq;
        bindless_rt_epoch_ = rt_struct_epoch_;
        bindless_was_sparse_ = true;
        bindless_tic_full_seeded_ = false;
    } else if (tic_pool_va >= 0x100000ull && fastmem_base != nullptr) {
        if (bindless_was_sparse_) {
            // Retired slots already zeroed their shadow entries on eviction; surviving active
            // slots remain valid without a 2 MiB shadow wipe. Force one dirty-page-free scan
            // against bindless_tic_shadow_ to pick up any untouched/new guest TIC entries.
            bindless_was_sparse_ = false;
            bindless_tic_full_seeded_ = false;
        }
        const bool can_skip_clean_tic =
            bindless_tic_full_seeded_ && capture_reads_ == nullptr &&
            HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
            bindless_tic_map_epoch_ == cur_tlb_epoch_;
        const uint64_t total_tic_bytes = static_cast<uint64_t>(kBindlessTicSlots) * 32ull;
        uint64_t off = 0ull;
        while (off < total_tic_bytes) {
            uint64_t contig = 0ull;
            const uint64_t cpu = translate_span ? translate_span(tic_pool_va + off, &contig, user)
                                                : (contig = 0x1000ull - ((tic_pool_va + off) & 0xFFFull),
                                                   translate_va ? translate_va(tic_pool_va + off, user) : 0ull);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t skip = (contig > 0ull) ? contig : (0x1000ull - ((tic_pool_va + off) & 0xFFFull));
                const uint32_t i0 = static_cast<uint32_t>(off >> 5);
                const uint32_t i1 = static_cast<uint32_t>(std::min<uint64_t>(off + skip, total_tic_bytes) >> 5);
                for (uint32_t idx = i0; idx < i1; ++idx) {
                    if (bindless_tic_active_mask_[idx] != 0u) {
                        std::memset(&bindless_tic_shadow_[static_cast<size_t>(idx) * 8u], 0, 32u);
                        clear_tic_slot(idx);
                    }
                }
                off += skip;
                continue;
            }
            const uint64_t take = std::min<uint64_t>(contig, total_tic_bytes - off);
            if (can_skip_clean_tic && !IsDirtyPageRange(cpu, take)) {
                off += take;
                continue;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            uint64_t k = 0ull;
            while (k + 32ull <= take) {
                if (can_skip_clean_tic) {
                    const uint64_t pg_rem = std::min<uint64_t>(
                        static_cast<uint64_t>(cpu::kDirtyPageSize) -
                            ((cpu + k) & static_cast<uint64_t>(cpu::kDirtyPageSize - 1u)),
                        take - k);
                    if (pg_rem >= 32ull && (pg_rem & 31ull) == 0ull && !IsDirtyPageRange(cpu + k, pg_rem)) {
                        k += pg_rem;
                        continue;
                    }
                }
                const uint32_t idx = static_cast<uint32_t>((off + k) >> 5);
                uint32_t* sh = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
                if (std::memcmp(sh, ptr + k, 32u) != 0) {
                    std::memcpy(sh, ptr + k, 32u);
                    resolve_one_tic(idx, sh, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/true, /*bounded_fallback=*/true);
                    ++tic_updated;
                }
                k += 32ull;
            }
            off += (k > 0ull) ? k : take;
        }
        bindless_tic_full_seeded_ = true;
        bindless_tic_map_epoch_ = cur_tlb_epoch_;

        // Re-check live surfaces (fast-path skips descriptor writes when view is unchanged),
        // handle newly created RT/vol/depth overlays via Bloom filter, retry previously unresolved
        // (0x20) slots when new textures upload, and touch a rotating window of static TextureCache
        // entries each frame (sweeping all static slots only on eviction/invalidation or capture).
        const uint64_t cur_inval_seq = tex_cache_.InvalViewSeq();
        const uint64_t inval_delta = cur_inval_seq - bindless_tex_inval_seq_;
        const bool tex_evict_changed =
            (tex_cache_.EvictEpoch() != bindless_tex_evict_epoch_) ||
            (inval_delta > TextureCache::kInvalViewRing);
        VkImageView inval_views[TextureCache::kInvalViewRing]{};
        uint32_t inval_view_cnt = 0u;
        if (!tex_evict_changed && inval_delta > 0u) {
            for (uint64_t s = bindless_tex_inval_seq_; s < cur_inval_seq; ++s) {
                const VkImageView v = tex_cache_.InvalViewAt(s);
                if (v != VK_NULL_HANDLE) inval_views[inval_view_cnt++] = v;
            }
        }
        const bool tex_gen_changed = (tex_cache_.Generation() != bindless_tex_gen_);
        const bool rt_ep_changed = (rt_struct_epoch_ != bindless_rt_epoch_);
        const bool touch_all_static = tex_evict_changed || (capture_reads_ != nullptr);
        const size_t n_act = bindless_active_tics_.size();
        const size_t win_start = (n_act > 0u) ? (bindless_touch_cursor_ % n_act) : 0u;
        constexpr size_t kStaticTouchPerFrame = 256u;
        size_t keep = 0u;
        for (size_t ai = 0u; ai < n_act; ++ai) {
            const uint32_t idx = bindless_active_tics_[ai];
            const uint8_t mask = bindless_tic_active_mask_[idx];
            if (mask == 0u) continue;
            bindless_active_tics_[keep++] = idx;
            const uint32_t* tic = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
            if ((mask & 0x10u) != 0u) {
                const bool in_rot_win =
                    touch_all_static || rt_ep_changed ||
                    (((ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai)) < kStaticTouchPerFrame);
                if (in_rot_win) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                }
                continue;
            }
            if ((mask & 0x20u) != 0u) {
                const bool can_retry_spec =
#ifndef MARIACHII_HOST_BUILD
                    (spec_uploads < kMaxSpecUploadsPerFrame) && (tex_cache_.VramBytes() < spec_vram_limit);
#else
                    !replay_has_texture_history_;
#endif
                const bool in_rot_win =
                    tex_gen_changed || rt_ep_changed || touch_all_static ||
                    (((ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai)) < kStaticTouchPerFrame);
                if (in_rot_win) {
                    const VkImageView prev_v = bindless_tic_bound_view_[idx];
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/can_retry_spec, /*bounded_fallback=*/true);
                    if (bindless_tic_bound_view_[idx] != prev_v) ++tic_updated;
                }
                continue;
            }
            if ((mask & 0x80u) != 0u) {
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                if (rt_ep_changed &&
                    (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                     BloomMayContain(depth_va_bloom_, tex_gva))) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                }
                continue;
            }
            if (inval_view_cnt > 0u) {
                const VkImageView bv = bindless_tic_bound_view_[idx];
                bool matched_inval = false;
                if (bv != VK_NULL_HANDLE) {
                    for (uint32_t k = 0u; k < inval_view_cnt; ++k) {
                        if (inval_views[k] == bv) { matched_inval = true; break; }
                    }
                }
                if (matched_inval) {
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/false,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                    ++tic_updated;
                    continue;
                }
            }
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            if (rt_ep_changed &&
                (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                 BloomMayContain(depth_va_bloom_, tex_gva))) {
                resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                continue;
            }
            if (!touch_all_static) {
                const size_t rel = (ai >= win_start) ? (ai - win_start) : (n_act - win_start + ai);
                if (rel >= kStaticTouchPerFrame) continue;
            }
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            const bool srgb = ((tic[4] >> 22) & 1u) != 0u;
            const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (is_maxwell_gob || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
            const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                  ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                  ((srgb ? 1ull : 0ull) << 10) |
                                  ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                  ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                  ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                  ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                  ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                  ((maxwell_gob ? 1ull : 0ull) << 52);
            const CachedTexture* ct = tex_cache_.Find(tex_gva, width, height, vkey);
            if (tex_evict_changed) {
                const VkImageView live_view = (ct != nullptr) ? ct->view : VK_NULL_HANDLE;
                if (live_view != bindless_tic_bound_view_[idx]) {
                    // Never re-upload LRU-evicted textures on unrestricted fallback refresh.
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/false,
                                    /*allow_speculative_upload=*/false, /*bounded_fallback=*/true);
                    ++tic_updated;
                }
            }
        }
        bindless_active_tics_.resize(keep);
        if (keep > 0u) {
            // Drain any remaining unresolved (0x20u) bindless TIC backlog within our per-frame
            // speculative upload budget so large bindless texture heaps (e.g. 5,000-14,000 TICs)
            // never stay permanently stuck on the white fallback texture after their initial frame.
            const bool has_spec_budget =
#ifndef MARIACHII_HOST_BUILD
                (spec_uploads < kMaxSpecUploadsPerFrame) && (tex_cache_.VramBytes() < spec_vram_limit);
#else
                !replay_has_texture_history_;
#endif
            if (has_spec_budget) {
                const size_t start = bindless_retry_cursor_ % keep;
                const size_t max_scan = std::min<size_t>(keep, 1024u);
                size_t scanned = 0u;
                for (; scanned < max_scan; ++scanned) {
#ifndef MARIACHII_HOST_BUILD
                    if (spec_uploads >= kMaxSpecUploadsPerFrame || tex_cache_.VramBytes() >= spec_vram_limit) break;
#endif
                    const uint32_t idx = bindless_active_tics_[(start + scanned) % keep];
                    if ((bindless_tic_active_mask_[idx] & 0x20u) == 0u) continue;
                    const uint32_t* tic = &bindless_tic_shadow_[static_cast<size_t>(idx) * 8u];
                    const VkImageView prev_v = bindless_tic_bound_view_[idx];
                    resolve_one_tic(idx, tic, /*skip_if_same_view=*/true,
                                    /*allow_speculative_upload=*/true, /*bounded_fallback=*/true);
                    if (bindless_tic_bound_view_[idx] != prev_v) ++tic_updated;
                }
                bindless_retry_cursor_ = static_cast<uint32_t>((start + scanned) % keep);
            }
            bindless_touch_cursor_ = static_cast<uint32_t>((win_start + kStaticTouchPerFrame) % keep);
        }
        bindless_tex_gen_ = tex_cache_.Generation();
        bindless_tex_evict_epoch_ = tex_cache_.EvictEpoch();
        bindless_tex_inval_seq_ = cur_inval_seq;
        bindless_rt_epoch_ = rt_struct_epoch_;
    }

    if (tsc_pool_va >= 0x100000ull && fastmem_base != nullptr) {
        const bool can_skip_clean_tsc =
            bindless_tsc_seeded_ && capture_reads_ == nullptr &&
            HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
            bindless_tsc_map_epoch_ == cur_tlb_epoch_;
        const uint64_t total_tsc_bytes = static_cast<uint64_t>(kBindlessTscSlots) * 32ull;
        uint64_t off = 0ull;
        while (off < total_tsc_bytes) {
            uint64_t contig = 0ull;
            const uint64_t cpu = translate_span ? translate_span(tsc_pool_va + off, &contig, user)
                                                : (contig = 0x1000ull - ((tsc_pool_va + off) & 0xFFFull),
                                                   translate_va ? translate_va(tsc_pool_va + off, user) : 0ull);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t skip = (contig > 0ull) ? contig : (0x1000ull - ((tsc_pool_va + off) & 0xFFFull));
                off += skip;
                continue;
            }
            const uint64_t take = std::min<uint64_t>(contig, total_tsc_bytes - off);
            if (can_skip_clean_tsc && !IsDirtyPageRange(cpu, take)) {
                off += take;
                continue;
            }
            if (capture_reads_) capture_reads_->Observe(cpu, take);
            const uint8_t* ptr = fastmem_base + cpu;
            uint64_t k = 0ull;
            while (k + 32ull <= take) {
                if (can_skip_clean_tsc) {
                    const uint64_t pg_rem = std::min<uint64_t>(
                        static_cast<uint64_t>(cpu::kDirtyPageSize) -
                            ((cpu + k) & static_cast<uint64_t>(cpu::kDirtyPageSize - 1u)),
                        take - k);
                    if (pg_rem >= 32ull && (pg_rem & 31ull) == 0ull && !IsDirtyPageRange(cpu + k, pg_rem)) {
                        k += pg_rem;
                        continue;
                    }
                }
                const uint32_t idx = static_cast<uint32_t>((off + k) >> 5);
                uint32_t* sh = &bindless_tsc_shadow_[static_cast<size_t>(idx) * 8u];
                if (std::memcmp(sh, ptr + k, 32u) != 0) {
                    std::memcpy(sh, ptr + k, 32u);
                    VkSampler smp = ((sh[0] | sh[1]) != 0u)
                                        ? tex_cache_.GetOrCreateSampler(sh)
                                        : tex_cache_.DefaultSampler();
                    if (smp == VK_NULL_HANDLE) smp = tex_cache_.DefaultSampler();
                    VkDescriptorGetInfoEXT dgi{};
                    dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    dgi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
                    dgi.data.pSampler = &smp;
                    uint8_t raw[64]{};
                    ctx_->GetDescriptorEXT(ctx_->device, &dgi, smp_dsz, raw);
                    write_smp_desc(idx, raw);
                    ++tsc_updated;
                }
                k += 32ull;
            }
            off += (k > 0ull) ? k : take;
        }
        bindless_tsc_seeded_ = true;
        bindless_tsc_map_epoch_ = cur_tlb_epoch_;
    }

    static uint32_t s_heap_logs = 0u;
    if ((tic_updated > 0u || tsc_updated > 0u) && s_heap_logs < 8u) {
        ++s_heap_logs;
        platform::Log("gpu_rec: bindless_heap sync tic_pool=0x%llx tsc_pool=0x%llx active=%zu upd=(tic=%u tsc=%u) restricted=%u",
                      static_cast<unsigned long long>(tic_pool_va),
                      static_cast<unsigned long long>(tsc_pool_va),
                      bindless_active_tics_.size(), tic_updated, tsc_updated, unsigned(bindless_was_sparse_));
    }
}

} // namespace mariachii::gpu

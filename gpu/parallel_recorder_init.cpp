// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/vulkan_float_controls.h"
#include "gpu/indirect_governor_spv.h"
#include "gpu/mesh_batch_spv.h"
#include "gpu/mesh_dist_atomic_spv.h"
#include "gpu/ssbo_block_hash_spv.h"
#include "gpu/test_shaders.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/heap.h>
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif

namespace mariachii::gpu {

bool ParallelRecorder::Init(VkContext* ctx, uint64_t program_id) {
    if (initialized_) {
        return true;
    }
    static std::atomic<uint32_t> s_rec_session_gen{0};
    session_gen_ = s_rec_session_gen.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    ctx_ = ctx;
    rt_format_ = ctx_->has_swapchain ? ctx_->swapchain_format : VK_FORMAT_R8G8B8A8_UNORM;
    wsi_frames_presented_ = 0;
    accepted_presents_.store(0, std::memory_order_relaxed);
    SetMenuStep(false);
    gpu_submit_seq_ = 0;
    completed_submit_serial_ = 0;
    sparse_trim_pressure_ = false;
#ifndef MARIACHII_PUBLIC_BUILD
    sparse_pressure_band_ = 0;
#endif
    for (auto& e : primary_buf_cache_) e = {};

    if (!CreateRenderTarget() || !CreateDepthTarget() || !CreatePipeline()) {
        Shutdown();
        return false;
    }
    const bool is_radv = (ctx_->props.vendorID == 0x1002u);
    const uint32_t host_sg =
        (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u)
            ? 32u
            : ((ctx_->props.vendorID == 0x10DEu) ? 32u : 64u);
    shader::SetHostShaderProfile(host_sg, is_radv,
                                 ctx_->has_subgroup_size_control ? ctx_->subgroup_size_stages : 0u,
                                 ctx_->has_cooperative_hmma_16x8x16,
                                 ctx_->has_cooperative_hmma_16x16x16,
                                 ctx_->has_maximal_reconvergence,
                                 ctx_->props.limits.maxComputeSharedMemorySize);
    shader::SetHostFloatControls(shader::FloatControlsFor(ctx_->vk12_props));
    pipe_cache_.Init(ctx_, pipe_layout_, rt_format_, program_id);
    pipe_cache_.SetBindlessHeapLayouts(empty_set_dsl_, bindless_heap_dsl_);
    sw2_pipes_.Reset();
    const VkPipelineCache driver_cache = pipe_cache_.DriverCache();

    // Preserve the full static and dynamic vertex banks. Back touched ranges on demand
    // and retain them for the session so cached offsets always remain resident.
    // Leave one additional 2 MiB page per slot for deferred constants after Stage 1.
    size_t staging_bytes = 128ull << 20;
    size_t readback_bytes = kPassImageBytes + 4ull * 1024 * 1024;
#ifdef MARIACHII_HOST_BUILD
    if (replay_staging_bytes > staging_bytes) staging_bytes = replay_staging_bytes;
    if (replay_compare_targets) readback_bytes += 512ull << 20;
#endif
    // Inline writes and pointer-list updates copy from these rings into SSBOs.
    // Use demand-sparse backing on PS5 RADV so oversized peak rings only commit
    // 2 MiB chunks actually touched and trim idle chunks back to Direct Memory.
    if (!ubo_ring_.Init(ctx_, 288ull * 1024 * 1024,
                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        /*demand_sparse=*/true) ||
        !vtx_ring_.Init(ctx_, 512ull * 1024 * 1024,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, /*demand_sparse=*/true) ||
        !desc_buf_.Init(ctx_,
#ifdef MARIACHII_HOST_BUILD
                        48ull * 1024 * 1024,
#else
                        (ctx_->has_sparse_buffer ? 128ull : 48ull) * 1024 * 1024,
#endif
                        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                            VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT, /*demand_sparse=*/true) ||
        !readback_buf_.Init(ctx_, readback_bytes,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !ssbo_pool_.Init(ctx_,
#ifdef MARIACHII_HOST_BUILD
                         ([this]() -> size_t {
                             if (const char* env = std::getenv("MARIACHII_SSBO_POOL_MIB")) {
                                 const unsigned long m = std::strtoul(env, nullptr, 10);
                                 if (m >= 256ul && m <= 1536ul) return static_cast<size_t>(m) * 1024 * 1024;
                             }
                             return (!ctx_->shared_dm && ctx_->has_sparse_buffer ? 1024ull : 448ull) * 1024 * 1024;
                         })(),
#else
                         (ctx_->has_sparse_buffer ? 1024ull : 448ull) * 1024 * 1024,
#endif
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                             VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                             VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                             VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                             (ctx_->has_transform_feedback
                                  ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT)
                                  : 0u), /*demand_sparse=*/true) ||
        !mesh_counter_.Init(ctx_, MeshCounterSlotBytes() * kFramesInFlight,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !copy_readback_.Init(ctx_, static_cast<size_t>(kCopyReadbackSlotBytes) * kFramesInFlight,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !occ_readback_buf_.Init(ctx_, static_cast<size_t>(kOccReadbackSlotBytes) * kFramesInFlight,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !ind_clamp_buf_.Init(ctx_, kIndClampSlotBytes * kFramesInFlight,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !tex_cache_.Init(ctx_, staging_bytes, driver_cache)) {
        Shutdown();
        return false;
    }
    ssbo_hash_buf_.Init(ctx_, kSsboHashSlotBytes * kFramesInFlight,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    mesh_batch_buf_.Init(ctx_, kMeshBatchSlotBytes * kFramesInFlight,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
        slot_cpu_rb_first_cs_[f] = UINT32_MAX;
        slot_cpu_rb_last_cs_[f] = 0u;
    }
    // Keep all UBO slices' DefaultUboVa() base 256 B zero headers permanently resident & flushed.
    const size_t ubo_slice = UboSliceSize();
    for (uint32_t k = 0; k < kUboSlots; ++k) {
        const size_t base = static_cast<size_t>(k) * ubo_slice;
        if (ubo_ring_.EnsureRangeCommitted(base, 256u) && ubo_ring_.MappedBase() != nullptr) {
            std::memset(ubo_ring_.MappedBase() + base, 0, 256u);
            ubo_ring_.FlushCpuRangeNoFence(base, 256u);
        }
    }
    ubo_ring_.FlushCpuFence();
    ssbo_alloc_.Init(ssbo_pool_.Capacity());
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    tex_cache_.SetParallelFor(
        [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* u, void* pctx) {
            static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, u);
        },
        this);
    ssbo_entries_.clear();
    ssbo_entries_.reserve(2048);
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();
    all_gw_ranges_.clear();
    all_gw_ranges_dirty_ = true;
    bda_gw_base_spans_.clear();
    bda_gw_base_dirty_ = true;
    bda_gw_base_pool_ep_ = 0u;
    bda_gw_base_gen_ = 0ull;
    bda_gw_base_count_ = 0u;
    all_ro_ranges_.clear();
    all_ro_ranges_dirty_ = true;
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    deferred_prev_fence_wait_ns_ = 0ull;
    deferred_prev_drain_rb_ns_ = 0ull;
    last_resolve_fence_wait_ns_ = 0ull;
    defer_patch_shadow_commit_ = false;
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    sw2_compute_pipes_.clear();
    sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
    shader_code_stamps_.clear();
    shader_cpu_spans_.clear();
    shader_gva_spans_.clear();
    shader_exact_gva_spans_.clear();
    shader_gva_min_ = UINT64_MAX;
    shader_gva_max_ = 0ull;
    last_verified_shader_tlb_epoch_ = UINT64_MAX;
    shader_range_dirty_ = false;
    shader_cache_inval_requested_ = false;
    draw_bound_arena_.reserve(262144u); // 4 MiB flat arena up-front (avoids late flex RAM reallocs!)
    draw_bound_off_.reserve(32768u);
    draw_bound_cnt_.reserve(32768u);
    vol_pool_active_ = 0;

    // Double-buffered primary command pools, CBs, query pools, fences, and semaphores
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = ctx_->graphics_queue_family;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = kGpuProfileQueries;

    VkQueryPoolCreateInfo occ_qpci{};
    occ_qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    occ_qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
    occ_qpci.queryCount = kMaxOccQueries;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    VkSemaphoreCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        if (ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &primary_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &upload_pools_[f]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = primary_pools_[f];
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBufferAllocateInfo ucbai = cbai;
        ucbai.commandPool = upload_pools_[f];
        if (ctx_->AllocateCommandBuffers(ctx_->device, &cbai, &primary_cbs_[f]) != VK_SUCCESS ||
            ctx_->AllocateCommandBuffers(ctx_->device, &ucbai, &upload_cbs_[f]) != VK_SUCCESS ||
            ctx_->CreateQueryPool(ctx_->device, &qpci, nullptr, &query_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateQueryPool(ctx_->device, &occ_qpci, nullptr, &occ_query_pools_[f]) != VK_SUCCESS ||
            ctx_->CreateFence(ctx_->device, &fci, nullptr, &fences_[f]) != VK_SUCCESS ||
            ctx_->CreateSemaphore(ctx_->device, &smci, nullptr, &img_avail_sems_[f]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        fence_submitted_[f] = false;
        fence_submit_serial_[f] = 0;
        fence_submit_gen_[f].store(0ull, std::memory_order_relaxed);
        guest_writes_armed_[f] = false;
        cpu_rb_event_armed_[f].store(false, std::memory_order_relaxed);
        slot_has_mid_frame_cpu_rb_[f].store(false, std::memory_order_relaxed);
        slot_occ_ready_at_mid_rb_[f].store(false, std::memory_order_relaxed);
        slot_occ_direct_pool_[f] = false;
        slot_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
    }
    feedback_osc_cs_cnt_ = 0u;
    ResetPassiveOverlapState();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        if (ctx_->CreateEvent && ctx_->DestroyEvent && ctx_->GetEventStatus &&
            ctx_->ResetEvent && ctx_->CmdSetEvent) {
            const VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, nullptr, 0};
            if (ctx_->CreateEvent(ctx_->device, &info, nullptr, &guest_writes_event_[f]) != VK_SUCCESS)
                guest_writes_event_[f] = VK_NULL_HANDLE; // Ordinary fence path remains valid.
            if (ctx_->CreateEvent(ctx_->device, &info, nullptr, &cpu_rb_event_[f]) != VK_SUCCESS)
                cpu_rb_event_[f] = VK_NULL_HANDLE;
        }
    }
    for (uint32_t s = 0; s < kMaxSwapImages; ++s) {
        if (ctx_->CreateSemaphore(ctx_->device, &smci, nullptr, &render_done_sems_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }
    cur_slot_ = 0;
    last_gpu_busy_ms_ = 0.0;
    last_known_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    last_known_game_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    primary_pool_ = primary_pools_[0];
    primary_cb_ = primary_cbs_[0];
    upload_slots_[0] = 0;
    upload_slots_[1] = 1;
    upload_overflow_pending_ = false;
    BindUploadSlot();
    query_pool_ = query_pools_[0];
    occ_query_pool_ = occ_query_pools_[0];
    fence_ = fences_[0];
    img_avail_sem_ = img_avail_sems_[0];
    render_done_sem_ = render_done_sems_[0];

    // Upload a 4x4 white fallback texture once so Switch 2 shader sampler bindings are always valid
    {
        if (ctx_->TryBeginOneShot(primary_pool_, primary_cb_) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        uint8_t white_tex[64 * 8]{};
        std::memset(white_tex, 0xFF, sizeof(white_tex));
        fallback_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0000ull, white_tex, 4, 4, 1);
        uint8_t fog_tex[64 * 8]{};
        for (size_t i = 3; i < sizeof(fog_tex); i += 4) fog_tex[i] = 0xFFu; // {0, 0, 0, 1.0}
        neutral_fog_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0001ull, fog_tex, 4, 4, 1);
        uint8_t chroma_tex[64 * 8]{};
        for (size_t i = 0; i < sizeof(chroma_tex); i += 4) {
            chroma_tex[i + 0] = 0x80u;
            chroma_tex[i + 1] = 0x80u;
            chroma_tex[i + 2] = 0x80u;
            chroma_tex[i + 3] = 0xFFu; // {0.5, 0.5, 0.5, 1.0}: achromatic in YCoCg & flat normal in BC5
        }
        neutral_chroma_tex_ = tex_cache_.UploadBlockLinearRgba8(primary_cb_, 0xFFFF0002ull, chroma_tex, 4, 4, 1);
        const bool views_ready = tex_cache_.Ensure2dArrayView(fallback_tex_) &&
                                 tex_cache_.Ensure2dArrayView(neutral_fog_tex_) &&
                                 tex_cache_.Ensure2dArrayView(neutral_chroma_tex_);
        auto init_typed_dummy = [&](VkImageType itype, VkImageCreateFlags flags, uint32_t layers,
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
            VkImageMemoryBarrier b0{};
            b0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b0.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b0.image = *out_img;
            b0.subresourceRange = ivci.subresourceRange;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b0);
            if (ctx_->CmdClearColorImage) {
                VkClearColorValue cv{};
                cv.float32[3] = 1.0f;
                ctx_->CmdClearColorImage(primary_cb_, *out_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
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
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b1);
            return true;
        };
        bool typed_dummies_ready =
            init_typed_dummy(VK_IMAGE_TYPE_1D, 0u, 1u, VK_IMAGE_VIEW_TYPE_1D,
                             &dummy_1d_img_, &dummy_1d_mem_, &dummy_1d_view_) &&
            init_typed_dummy(VK_IMAGE_TYPE_2D, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 6u, VK_IMAGE_VIEW_TYPE_CUBE,
                             &bindless_dummy_cube_img_, &bindless_dummy_cube_mem_, &bindless_dummy_cube_view_) &&
            init_typed_dummy(VK_IMAGE_TYPE_3D, 0u, 1u, VK_IMAGE_VIEW_TYPE_3D,
                             &bindless_dummy_3d_img_, &bindless_dummy_3d_mem_, &bindless_dummy_3d_view_);
        if (typed_dummies_ready) {
            VkImageViewCreateInfo iv1a{};
            iv1a.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv1a.image = dummy_1d_img_;
            iv1a.viewType = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            iv1a.format = VK_FORMAT_R8G8B8A8_UNORM;
            iv1a.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            VkImageViewCreateInfo ivca{};
            ivca.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivca.image = bindless_dummy_cube_img_;
            ivca.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            ivca.format = VK_FORMAT_R8G8B8A8_UNORM;
            ivca.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};
            typed_dummies_ready =
                (ctx_->CreateImageView(ctx_->device, &iv1a, nullptr, &dummy_1d_array_view_) == VK_SUCCESS) &&
                (ctx_->CreateImageView(ctx_->device, &ivca, nullptr, &bindless_dummy_cube_array_view_) == VK_SUCCESS);
        }
        if (ctx_->EndCommandBuffer(primary_cb_) != VK_SUCCESS || !views_ready || !typed_dummies_ready) {
            Shutdown();
            return false;
        }
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &primary_cb_;
        ctx_->LockQueue();
        const VkResult init_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (init_qr != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        ctx_->WaitFence(fence_, "rec_init");
    }

    // GPU-indirect mesh draw argument prep compute shader (converts {count, first} ->
    // VkDispatchIndirectCommand {min(count, max_g), 1, 1} + VkDrawIndirectCommand {g*vpg, 1, 0, 0})
    if (ctx_->CreateComputePipelines != nullptr && ctx_->GetDescriptorSetLayoutBindingOffsetEXT != nullptr) {
        static constexpr uint32_t kMeshIndPrepSpv[] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x00000038u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000016u, 0x0000001eu,
            0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
            0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00746e63u,
            0x00040005u, 0x0000000au, 0x72416e49u, 0x00007367u, 0x00060006u, 0x0000000au, 0x00000000u, 0x775f6e69u,
            0x7364726fu, 0x00000000u, 0x00030005u, 0x0000000cu, 0x00000000u, 0x00030005u, 0x00000012u, 0x00000067u,
            0x00030005u, 0x00000014u, 0x00004350u, 0x00060006u, 0x00000014u, 0x00000000u, 0x5f78616du, 0x756f7267u,
            0x00007370u, 0x00070006u, 0x00000014u, 0x00000001u, 0x74726576u, 0x65705f73u, 0x72675f72u, 0x0070756fu,
            0x00030005u, 0x00000016u, 0x00000000u, 0x00040005u, 0x0000001cu, 0x4174754fu, 0x00736772u, 0x00060006u,
            0x0000001cu, 0x00000000u, 0x5f74756fu, 0x64726f77u, 0x00000073u, 0x00030005u, 0x0000001eu, 0x00000000u,
            0x00040047u, 0x00000009u, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000000au, 0x00000002u, 0x00040048u,
            0x0000000au, 0x00000000u, 0x00000018u, 0x00050048u, 0x0000000au, 0x00000000u, 0x00000023u, 0x00000000u,
            0x00030047u, 0x0000000cu, 0x00000018u, 0x00040047u, 0x0000000cu, 0x00000021u, 0x00000000u, 0x00040047u,
            0x0000000cu, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000014u, 0x00000002u, 0x00050048u, 0x00000014u,
            0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000014u, 0x00000001u, 0x00000023u, 0x00000004u,
            0x00040047u, 0x0000001bu, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000001cu, 0x00000002u, 0x00040048u,
            0x0000001cu, 0x00000000u, 0x00000019u, 0x00050048u, 0x0000001cu, 0x00000000u, 0x00000023u, 0x00000000u,
            0x00030047u, 0x0000001eu, 0x00000019u, 0x00040047u, 0x0000001eu, 0x00000021u, 0x00000001u, 0x00040047u,
            0x0000001eu, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000037u, 0x0000000bu, 0x00000019u, 0x00020013u,
            0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u,
            0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x0003001du, 0x00000009u, 0x00000006u, 0x0003001eu,
            0x0000000au, 0x00000009u, 0x00040020u, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x0000000cu, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000du,
            0x0000000eu, 0x00000000u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000006u, 0x0004001eu, 0x00000014u,
            0x00000006u, 0x00000006u, 0x00040020u, 0x00000015u, 0x00000009u, 0x00000014u, 0x0004003bu, 0x00000015u,
            0x00000016u, 0x00000009u, 0x00040020u, 0x00000017u, 0x00000009u, 0x00000006u, 0x0003001du, 0x0000001bu,
            0x00000006u, 0x0003001eu, 0x0000001cu, 0x0000001bu, 0x00040020u, 0x0000001du, 0x0000000cu, 0x0000001cu,
            0x0004003bu, 0x0000001du, 0x0000001eu, 0x0000000cu, 0x0004002bu, 0x0000000du, 0x00000021u, 0x00000001u,
            0x0004002bu, 0x00000006u, 0x00000022u, 0x00000001u, 0x0004002bu, 0x0000000du, 0x00000024u, 0x00000002u,
            0x0004002bu, 0x0000000du, 0x00000026u, 0x00000003u, 0x0004002bu, 0x0000000du, 0x00000029u, 0x00000004u,
            0x0004002bu, 0x0000000du, 0x0000002fu, 0x00000005u, 0x0004002bu, 0x0000000du, 0x00000031u, 0x00000006u,
            0x0004002bu, 0x00000006u, 0x00000032u, 0x00000000u, 0x0004002bu, 0x0000000du, 0x00000034u, 0x00000007u,
            0x00040017u, 0x00000036u, 0x00000006u, 0x00000003u, 0x0006002cu, 0x00000036u, 0x00000037u, 0x00000022u,
            0x00000022u, 0x00000022u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000012u,
            0x00000007u, 0x00060041u, 0x0000000fu, 0x00000010u, 0x0000000cu, 0x0000000eu, 0x0000000eu, 0x0004003du,
            0x00000006u, 0x00000011u, 0x00000010u, 0x0003003eu, 0x00000008u, 0x00000011u, 0x0004003du, 0x00000006u,
            0x00000013u, 0x00000008u, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000016u, 0x0000000eu, 0x0004003du,
            0x00000006u, 0x00000019u, 0x00000018u, 0x0007000cu, 0x00000006u, 0x0000001au, 0x00000001u, 0x00000026u,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000012u, 0x0000001au, 0x0004003du, 0x00000006u, 0x0000001fu,
            0x00000012u, 0x00060041u, 0x0000000fu, 0x00000020u, 0x0000001eu, 0x0000000eu, 0x0000000eu, 0x0003003eu,
            0x00000020u, 0x0000001fu, 0x00060041u, 0x0000000fu, 0x00000023u, 0x0000001eu, 0x0000000eu, 0x00000021u,
            0x0003003eu, 0x00000023u, 0x00000022u, 0x00060041u, 0x0000000fu, 0x00000025u, 0x0000001eu, 0x0000000eu,
            0x00000024u, 0x0003003eu, 0x00000025u, 0x00000022u, 0x0004003du, 0x00000006u, 0x00000027u, 0x00000008u,
            0x00060041u, 0x0000000fu, 0x00000028u, 0x0000001eu, 0x0000000eu, 0x00000026u, 0x0003003eu, 0x00000028u,
            0x00000027u, 0x0004003du, 0x00000006u, 0x0000002au, 0x00000012u, 0x00050041u, 0x00000017u, 0x0000002bu,
            0x00000016u, 0x00000021u, 0x0004003du, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00050084u, 0x00000006u,
            0x0000002du, 0x0000002au, 0x0000002cu, 0x00060041u, 0x0000000fu, 0x0000002eu, 0x0000001eu, 0x0000000eu,
            0x00000029u, 0x0003003eu, 0x0000002eu, 0x0000002du, 0x00060041u, 0x0000000fu, 0x00000030u, 0x0000001eu,
            0x0000000eu, 0x0000002fu, 0x0003003eu, 0x00000030u, 0x00000022u, 0x00060041u, 0x0000000fu, 0x00000033u,
            0x0000001eu, 0x0000000eu, 0x00000031u, 0x0003003eu, 0x00000033u, 0x00000032u, 0x00060041u, 0x0000000fu,
            0x00000035u, 0x0000001eu, 0x0000000eu, 0x00000034u, 0x0003003eu, 0x00000035u, 0x00000032u, 0x000100fdu,
            0x00010038u,
        };
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 2u;
        dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &mesh_ind_prep_dlayout_) == VK_SUCCESS) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_ind_prep_dlayout_, 0u, &mesh_ind_prep_off_[0]);
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_ind_prep_dlayout_, 1u, &mesh_ind_prep_off_[1]);
            VkDeviceSize prep_sz = 0;
            if (ctx_->GetDescriptorSetLayoutSizeEXT) {
                ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, mesh_ind_prep_dlayout_, &prep_sz);
            }
            const VkDeviceSize ssbo_sz = (ctx_->desc_buf_props.storageBufferDescriptorSize > 16u)
                                             ? ctx_->desc_buf_props.storageBufferDescriptorSize
                                             : 16u;
            const VkDeviceSize min_prep = mesh_ind_prep_off_[1] + ssbo_sz;
            mesh_ind_prep_desc_size_ = (prep_sz > min_prep) ? prep_sz : min_prep;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 8u};
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1u;
            lci.pSetLayouts = &mesh_ind_prep_dlayout_;
            lci.pushConstantRangeCount = 1u;
            lci.pPushConstantRanges = &pcr;
            if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_ind_prep_layout_) == VK_SUCCESS) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = sizeof(kMeshIndPrepSpv);
                smci.pCode = kMeshIndPrepSpv;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_ind_prep_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, driver_cache, 1u, &cpci, nullptr, &mesh_ind_prep_pipe_);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            }
        }
    }
    if (ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->CreateDescriptorSetLayout && ctx_->GetDescriptorSetLayoutBindingOffsetEXT) {
        VkDescriptorSetLayoutBinding b[4]{};
        for (uint32_t i = 0; i < 4u; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1u;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 4u;
        dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &mesh_dist_atomic_dlayout_) == VK_SUCCESS) {
            for (uint32_t i = 0; i < 4u; ++i) {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_dist_atomic_dlayout_, i,
                                                             &mesh_dist_atomic_off_[i]);
            }
            VkDeviceSize dist_sz = 0;
            if (ctx_->GetDescriptorSetLayoutSizeEXT) {
                ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, mesh_dist_atomic_dlayout_, &dist_sz);
            }
            const VkDeviceSize ssbo_sz = (ctx_->desc_buf_props.storageBufferDescriptorSize > 16u)
                                             ? ctx_->desc_buf_props.storageBufferDescriptorSize
                                             : 16u;
            const VkDeviceSize min_dist = mesh_dist_atomic_off_[3] + ssbo_sz;
            mesh_dist_atomic_desc_size_ = (dist_sz > min_dist) ? dist_sz : min_dist;
            VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 24u};
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1u;
            lci.pSetLayouts = &mesh_dist_atomic_dlayout_;
            lci.pushConstantRangeCount = 1u;
            lci.pPushConstantRanges = &pcr;
            if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_dist_atomic_layout_) == VK_SUCCESS) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = sizeof(kMeshDistAtomicSpv);
                smci.pCode = kMeshDistAtomicSpv;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_dist_atomic_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, driver_cache, 1u, &cpci, nullptr, &mesh_dist_atomic_pipe_);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            }
        }
    }
    pipe_cache_.SetHasSharedMeshDistPipe(mesh_dist_atomic_pipe_ != VK_NULL_HANDLE);
    if (mesh_batch_buf_.MappedBase() != nullptr && mesh_batch_buf_.GpuBase() != 0ull &&
        ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(MeshBatchPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(MeshBatchPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &mesh_batch_layout_) == VK_SUCCESS) {
            auto make_batch_pipe = [&](const uint32_t* code, size_t bytes, VkPipeline* out_pipe) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = bytes;
                smci.pCode = code;
                VkShaderModule sm = VK_NULL_HANDLE;
                if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = sm;
                    cpci.stage.pName = "main";
                    cpci.layout = mesh_batch_layout_;
                    (void)ctx_->CreateComputePipelines(ctx_->device, driver_cache, 1u, &cpci, nullptr, out_pipe);
                    ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
                }
            };
            make_batch_pipe(kMeshIndPrepBatchSpv, sizeof(kMeshIndPrepBatchSpv), &mesh_ind_prep_batch_pipe_);
            make_batch_pipe(kMeshDistBatchSpv, sizeof(kMeshDistBatchSpv), &mesh_dist_batch_pipe_);
        }
    }
    if (ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(IndClampPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(IndClampPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &ind_clamp_layout_) == VK_SUCCESS) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = sizeof(kIndClampSpv);
            smci.pCode = kIndClampSpv;
            VkShaderModule sm = VK_NULL_HANDLE;
            if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{};
                cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cpci.stage.module = sm;
                cpci.stage.pName = "main";
                cpci.layout = ind_clamp_layout_;
                (void)ctx_->CreateComputePipelines(ctx_->device, driver_cache, 1u, &cpci, nullptr, &ind_clamp_pipe_);
                ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
            }
        }
    }
    if (ssbo_hash_buf_.MappedBase() != nullptr && ssbo_hash_buf_.GpuBase() != 0ull &&
        ctx_->CreateComputePipelines && ctx_->CreateShaderModule && ctx_->CreatePipelineLayout &&
        ctx_->props.limits.maxPushConstantsSize >= sizeof(SsboHashPushConsts)) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SsboHashPushConsts)};
        VkPipelineLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lci.setLayoutCount = 0u;
        lci.pSetLayouts = nullptr;
        lci.pushConstantRangeCount = 1u;
        lci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &lci, nullptr, &ssbo_hash_layout_) == VK_SUCCESS) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = sizeof(kSsboBlockHashSpv);
            smci.pCode = kSsboBlockHashSpv;
            VkShaderModule sm = VK_NULL_HANDLE;
            if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo cpci{};
                cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                cpci.stage.module = sm;
                cpci.stage.pName = "main";
                cpci.layout = ssbo_hash_layout_;
                (void)ctx_->CreateComputePipelines(ctx_->device, driver_cache, 1u, &cpci, nullptr, &ssbo_hash_pipe_);
                ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
            }
        }
    }

    // The renderer runs worker 0 inline. Workers 1..3 are persistent.
    job_epoch_.store(0u, std::memory_order_relaxed);
    active_workers_.store(0u, std::memory_order_relaxed);
    stop_workers_.store(false, std::memory_order_relaxed);
    snap_window_.Close();
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        Worker& w = workers_[i];
        w.owner = this;
        w.id = i;
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            if (ctx_->CreateCommandPool(ctx_->device, &pci, nullptr, &w.pools[f]) != VK_SUCCESS) {
                Shutdown();
                return false;
            }
            VkCommandBufferAllocateInfo sec_ai{};
            sec_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            sec_ai.commandPool = w.pools[f];
            sec_ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            sec_ai.commandBufferCount = kSecCbAllocBatch;
            if (ctx_->AllocateCommandBuffers(ctx_->device, &sec_ai, w.sec_cbs[f]) != VK_SUCCESS) {
                Shutdown();
                return false;
            }
            w.sec_cb_allocated[f] = kSecCbAllocBatch;
        }
        if (i == 0) {
            w.running = false;
            continue;
        }
        pthread_attr_t w_attr{};
        pthread_attr_init(&w_attr);
        pthread_attr_setstacksize(&w_attr, 8u * 1024u * 1024u);
        const int w_rc = pthread_create(&w.thread, &w_attr, WorkerEntry, &w);
        pthread_attr_destroy(&w_attr);
        if (w_rc != 0) {
            Shutdown();
            return false;
        }
#ifndef MARIACHII_HOST_BUILD
        {
            const uint64_t per_worker = sched::WorkerAffinity(i, HOT_PARAM(aff_workers_mask));
            (void)scePthreadSetaffinity(w.thread, per_worker);
            (void)scePthreadSetprio(w.thread, sched::kPrioFrameCritical);
        }
#endif
        w.running = true;
    }

    async_stop_ = false;
    async_has_completed_.store(false, std::memory_order_relaxed);
    async_sync_outstanding_ = 0;
    async_bg_outstanding_ = 0;
    async_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    async_workers_running_ = false;
#ifdef MARIACHII_HOST_BUILD
    if (std::getenv("MARIACHII_TEST_ASYNC")) {
#endif
    pthread_attr_t async_attr{};
    pthread_attr_init(&async_attr);
    pthread_attr_setstacksize(&async_attr, 8u * 1024u * 1024u);
    for (uint32_t i = 0; i < kMaxAsyncCompileThreads; ++i) {
        async_thread_running_[i] = false;
        async_worker_ctx_[i] = {this, i};
        if (pthread_create(&async_threads_[i], &async_attr, AsyncCompileWorkerEntry, &async_worker_ctx_[i]) == 0) {
            async_thread_running_[i] = true;
            async_workers_running_ = true;
        }
    }
    pthread_attr_destroy(&async_attr);
#ifdef MARIACHII_HOST_BUILD
    }
#endif

    steady_3d_frames_ = 0u;
    pso_retire_epoch_ = 0u;
    bg_aco_stop_ = false;
    bg_aco_outstanding_ = 0u;
    bg_aco_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    bg_aco_active_ = 0u;
    bg_aco_tier1_outstanding_ = 0u;
    bg_aco_tier1_active_ = 0u;
    sync_ir_scratch_ = shader::CreateWorkerIrScratch();
    bg_aco_workers_running_ = false;
    for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) bg_aco_thread_running_[i] = false;
#ifdef MARIACHII_HOST_BUILD
    bg_aco_enabled_ = (std::getenv("MARIACHII_TEST_BG_ACO") != nullptr);
#else
    bg_aco_enabled_ = true;
#endif
    if (bg_aco_enabled_) {
        EnsureBgAcoWorkersStarted();
    }

    initialized_ = true;
    platform::Log("gpu_rec: init OK | RT=%ux%u | desc_set=%zu B (stride=%zu B, cis=%zu ubo=%zu ssbo=%zu) | cached(u=%d v=%d s=%d d=%d) | 4 CCX-1 workers ready",
                  kRtWidth, kRtHeight, desc_set_size_, desc_stride_,
                  ctx_->desc_buf_props.combinedImageSamplerDescriptorSize,
                  ctx_->desc_buf_props.uniformBufferDescriptorSize,
                  ctx_->desc_buf_props.storageBufferDescriptorSize,
                  ubo_ring_.IsCached() ? 1 : 0, vtx_ring_.IsCached() ? 1 : 0,
                  ssbo_pool_.IsCached() ? 1 : 0, desc_buf_.IsCached() ? 1 : 0);
    return true;
}

void ParallelRecorder::ShutdownPresentation() {
    StopPresentThread();
    SetPresentPaceHook(nullptr, nullptr);
    SetPresentDoneHook(nullptr, nullptr);
    // A 120 FPS target may have left the output flipping on every vblank.
    // The launcher and the next session expect the ~60 Hz cadence.
    (void)SetHighRefreshOutput(false);
}

void ParallelRecorder::Shutdown() {
    ShutdownPresentation();
    StopBgAcoWorkers();
    pthread_mutex_lock(&async_mtx_);
    async_stop_ = true;
    async_jobs_.clear();
    async_bg_jobs_.clear();
    async_sync_outstanding_ = 0;
    async_bg_outstanding_ = 0;
    async_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    async_has_completed_.store(false, std::memory_order_relaxed);
    pthread_cond_broadcast(&async_cv_);
    pthread_cond_broadcast(&async_idle_);
    pthread_mutex_unlock(&async_mtx_);
    for (uint32_t i = 0; i < kMaxAsyncCompileThreads; ++i) {
        if (async_thread_running_[i]) {
            pthread_join(async_threads_[i], nullptr);
            async_thread_running_[i] = false;
        }
    }
    async_workers_running_ = false;
    for (auto& r : async_completed_) {
        if (r.ok) pipe_cache_.DestroyCompiledPipeline(r.cp);
    }
    async_completed_.clear();

    stop_workers_.store(true, std::memory_order_release);
    WakeWorkers();
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        if (workers_[i].running) {
            pthread_join(workers_[i].thread, nullptr);
            workers_[i].running = false;
        }
    }
    // Wait before destroying any secondary pool, descriptor or texture still in use.
    WaitAllInFlight();
    FreeStagedSsboDeltas();
    for (uint32_t i = 0; i < kMaxWorkers; ++i) {
        if (ctx_ && ctx_->device) {
            for (uint32_t f = 0; f < kFramesInFlight; ++f) {
                if (workers_[i].pools[f]) {
                    ctx_->DestroyCommandPool(ctx_->device, workers_[i].pools[f], nullptr);
                    workers_[i].pools[f] = VK_NULL_HANDLE;
                }
                workers_[i].sec_cb_allocated[f] = 0;
            }
        }
    }

    ubo_ring_.Shutdown();
    vtx_ring_.Shutdown();
    desc_buf_.Shutdown();
    DestroyBindlessHeap();
    readback_buf_.Shutdown();
#if !defined(MARIACHII_PUBLIC_BUILD)
    RetireNativeBurst();
#endif
    ssbo_pool_.Shutdown();
    if (mesh_ind_prep_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_ind_prep_pipe_, nullptr); mesh_ind_prep_pipe_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_ind_prep_layout_, nullptr); mesh_ind_prep_layout_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_dlayout_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, mesh_ind_prep_dlayout_, nullptr); mesh_ind_prep_dlayout_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_dist_atomic_pipe_, nullptr); mesh_dist_atomic_pipe_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_dist_atomic_layout_, nullptr); mesh_dist_atomic_layout_ = VK_NULL_HANDLE; }
    if (mesh_dist_atomic_dlayout_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, mesh_dist_atomic_dlayout_, nullptr); mesh_dist_atomic_dlayout_ = VK_NULL_HANDLE; }
    if (mesh_ind_prep_batch_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_ind_prep_batch_pipe_, nullptr); mesh_ind_prep_batch_pipe_ = VK_NULL_HANDLE; }
    if (mesh_dist_batch_pipe_) { ctx_->DestroyPipeline(ctx_->device, mesh_dist_batch_pipe_, nullptr); mesh_dist_batch_pipe_ = VK_NULL_HANDLE; }
    if (mesh_batch_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, mesh_batch_layout_, nullptr); mesh_batch_layout_ = VK_NULL_HANDLE; }
    mesh_batch_buf_.Shutdown();
    if (ind_clamp_pipe_) { ctx_->DestroyPipeline(ctx_->device, ind_clamp_pipe_, nullptr); ind_clamp_pipe_ = VK_NULL_HANDLE; }
    if (ind_clamp_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, ind_clamp_layout_, nullptr); ind_clamp_layout_ = VK_NULL_HANDLE; }
    ind_clamp_buf_.Shutdown();
    if (ssbo_hash_pipe_) { ctx_->DestroyPipeline(ctx_->device, ssbo_hash_pipe_, nullptr); ssbo_hash_pipe_ = VK_NULL_HANDLE; }
    if (ssbo_hash_layout_) { ctx_->DestroyPipelineLayout(ctx_->device, ssbo_hash_layout_, nullptr); ssbo_hash_layout_ = VK_NULL_HANDLE; }
    ssbo_hash_buf_.Shutdown();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
        slot_cpu_rb_first_cs_[f] = UINT32_MAX;
        slot_cpu_rb_last_cs_[f] = 0u;
    }
    mesh_arena_.Shutdown();
    mesh_counter_.Shutdown();
    seen_any_mesh_draw_ = false;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) mesh_ind_fb_keys_[f].clear();
    copy_readback_.Shutdown();
    occ_readback_buf_.Shutdown();
    for (uint32_t f = 0; f < kFramesInFlight; ++f) pending_occ_queries_[f].clear();
    ssbo_entries_.clear();
    ssbo_hash_.clear();
    bda_gw_base_spans_.clear();
    bda_gw_base_dirty_ = true;
    bda_gw_base_pool_ep_ = 0u;
    bda_gw_base_gen_ = 0ull;
    bda_gw_base_count_ = 0u;
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    ssbo_alloc_.Init(0);
    mem_versions_.Reset();
    next_slot_gen_ = 1;
    for (auto& gen : slot_gen_) gen = 0;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        pending_ssbo_has_cpu_visible_[f] = false;
        pending_ssbo_has_prev_frame_read_[f] = false;
        pending_ssbo_has_dma_rb_[f] = false;
    }
    tex_cache_.Shutdown();
    fallback_tex_ = nullptr;
    neutral_fog_tex_ = nullptr;
    neutral_chroma_tex_ = nullptr;
    if (ctx_ && ctx_->device) {
        if (dummy_1d_array_view_) ctx_->DestroyImageView(ctx_->device, dummy_1d_array_view_, nullptr);
        if (dummy_1d_view_) ctx_->DestroyImageView(ctx_->device, dummy_1d_view_, nullptr);
        if (dummy_1d_img_) ctx_->DestroyImage(ctx_->device, dummy_1d_img_, nullptr);
        if (dummy_1d_mem_) ctx_->FreeMemory(ctx_->device, dummy_1d_mem_, nullptr);
        if (bindless_dummy_cube_array_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_cube_array_view_, nullptr);
        if (bindless_dummy_cube_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_cube_view_, nullptr);
        if (bindless_dummy_cube_img_) ctx_->DestroyImage(ctx_->device, bindless_dummy_cube_img_, nullptr);
        if (bindless_dummy_cube_mem_) ctx_->FreeMemory(ctx_->device, bindless_dummy_cube_mem_, nullptr);
        if (bindless_dummy_3d_view_) ctx_->DestroyImageView(ctx_->device, bindless_dummy_3d_view_, nullptr);
        if (bindless_dummy_3d_img_) ctx_->DestroyImage(ctx_->device, bindless_dummy_3d_img_, nullptr);
        if (bindless_dummy_3d_mem_) ctx_->FreeMemory(ctx_->device, bindless_dummy_3d_mem_, nullptr);
    }
    dummy_1d_array_view_ = VK_NULL_HANDLE;
    dummy_1d_view_ = VK_NULL_HANDLE;
    dummy_1d_img_ = VK_NULL_HANDLE;
    dummy_1d_mem_ = VK_NULL_HANDLE;
    bindless_dummy_cube_array_view_ = VK_NULL_HANDLE;
    bindless_dummy_cube_view_ = VK_NULL_HANDLE;
    bindless_dummy_cube_img_ = VK_NULL_HANDLE;
    bindless_dummy_cube_mem_ = VK_NULL_HANDLE;
    bindless_dummy_3d_view_ = VK_NULL_HANDLE;
    bindless_dummy_3d_img_ = VK_NULL_HANDLE;
    bindless_dummy_3d_mem_ = VK_NULL_HANDLE;
    pipe_cache_.Shutdown();

    if (ctx_ && ctx_->device) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        for (uint32_t s = 0; s < kMaxSwapImages; ++s) {
            if (render_done_sems_[s]) ctx_->DestroySemaphore(ctx_->device, render_done_sems_[s], nullptr);
            render_done_sems_[s] = VK_NULL_HANDLE;
        }
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            if (img_avail_sems_[f]) ctx_->DestroySemaphore(ctx_->device, img_avail_sems_[f], nullptr);
            {
                std::lock_guard<std::mutex> flk(fence_wait_mtx_[f]);
                fence_submit_gen_[f].store(0ull, std::memory_order_release);
                __atomic_store_n(&fence_submitted_[f], false, __ATOMIC_RELEASE);
                if (guest_writes_event_[f]) {
                    ctx_->DestroyEvent(ctx_->device, guest_writes_event_[f], nullptr);
                    guest_writes_event_[f] = VK_NULL_HANDLE;
                }
                if (cpu_rb_event_[f]) {
                    ctx_->DestroyEvent(ctx_->device, cpu_rb_event_[f], nullptr);
                    cpu_rb_event_[f] = VK_NULL_HANDLE;
                }
                cpu_rb_event_armed_[f].store(false, std::memory_order_release);
                slot_has_mid_frame_cpu_rb_[f].store(false, std::memory_order_release);
                slot_occ_ready_at_mid_rb_[f].store(false, std::memory_order_release);
                slot_occ_direct_pool_[f] = false;
                slot_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[f].store(0ull, std::memory_order_relaxed);
                if (fences_[f]) ctx_->DestroyFence(ctx_->device, fences_[f], nullptr);
                fences_[f] = VK_NULL_HANDLE;
            }
            if (query_pools_[f]) ctx_->DestroyQueryPool(ctx_->device, query_pools_[f], nullptr);
            if (occ_query_pools_[f]) ctx_->DestroyQueryPool(ctx_->device, occ_query_pools_[f], nullptr);
            if (primary_pools_[f]) ctx_->DestroyCommandPool(ctx_->device, primary_pools_[f], nullptr);
            if (upload_pools_[f]) ctx_->DestroyCommandPool(ctx_->device, upload_pools_[f], nullptr);
            img_avail_sems_[f] = VK_NULL_HANDLE;
            query_pools_[f] = VK_NULL_HANDLE;
            occ_query_pools_[f] = VK_NULL_HANDLE;
            primary_pools_[f] = VK_NULL_HANDLE;
            upload_pools_[f] = VK_NULL_HANDLE;
        }
        if (color_only_pipeline_) ctx_->DestroyPipeline(ctx_->device, color_only_pipeline_, nullptr);
        if (pipeline_) ctx_->DestroyPipeline(ctx_->device, pipeline_, nullptr);
        if (pipe_layout_) ctx_->DestroyPipelineLayout(ctx_->device, pipe_layout_, nullptr);
        if (desc_layout_) ctx_->DestroyDescriptorSetLayout(ctx_->device, desc_layout_, nullptr);
        if (bindless_heap_dsl_) {
            ctx_->DestroyDescriptorSetLayout(ctx_->device, bindless_heap_dsl_, nullptr);
            bindless_heap_dsl_ = VK_NULL_HANDLE;
        }
        if (empty_set_dsl_) {
            ctx_->DestroyDescriptorSetLayout(ctx_->device, empty_set_dsl_, nullptr);
            empty_set_dsl_ = VK_NULL_HANDLE;
        }
        if (depth_view_) ctx_->DestroyImageView(ctx_->device, depth_view_, nullptr);
        if (depth_image_) ctx_->DestroyImage(ctx_->device, depth_image_, nullptr);
        if (depth_mem_) ctx_->FreeMemory(ctx_->device, depth_mem_, nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
        DestroySimGpuBuffer();
#endif
        for (auto& rr : retired_rts_) {
            DestroyRetiredRt(rr);
        }
        retired_rts_.clear();
        ReapAllRetiredDepths();
        ReapAllRetiredVols();
        for (uint32_t s = 0; s < kAllocatedRtSlots; ++s) {
            DestroyRtSlotImmediate(s);
        }
        for (uint32_t s = 0; s < kMaxVolSlots; ++s) {
            DestroyVolSlot(s);
        }
        vol_pool_active_ = 0;
        for (uint32_t s = 0; s < kMaxDepthSlots; ++s) {
            DestroyDepthSlot(s);
        }
        for (uint32_t s = 0; s < kMaxBcReinterpSlots; ++s) {
            DestroyBcReinterpSlot(s);
        }
        pending_bc_copies_.clear();
        for (uint32_t s = 0; s < kMaxRtCropSlots; ++s) {
            DestroyRtCropSlot(s);
        }
        pending_rt_crop_copies_.clear();
        for (uint32_t a = 0; a < rt_arena_count_; ++a) {
            if (rt_arenas_[a].mem) {
                ctx_->FreeMemory(ctx_->device, rt_arenas_[a].mem, nullptr);
                rt_arenas_[a].mem = VK_NULL_HANDLE;
            }
            rt_arenas_[a].mem_type = UINT32_MAX;
            rt_arenas_[a].alloc.Init(0);
            rt_arenas_[a].large_count = 0;
        }
        rt_arena_count_ = 0;
        SyncRtArenaMemoryAccount();
    }
    depth_view_ = VK_NULL_HANDLE;
    depth_image_ = VK_NULL_HANDLE;
    depth_mem_ = VK_NULL_HANDLE;
    depth_width_ = 0;
    depth_height_ = 0;
    depth_initialized_layout_ = false;
    render_done_sem_ = VK_NULL_HANDLE;
    img_avail_sem_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE;
    query_pool_ = VK_NULL_HANDLE;
    primary_pool_ = VK_NULL_HANDLE;
    primary_cb_ = VK_NULL_HANDLE;
    upload_pool_ = VK_NULL_HANDLE;
    upload_cb_ = VK_NULL_HANDLE;
    upload_slots_[0] = 0;
    upload_slots_[1] = 1;
    upload_overflow_pending_ = false;
    pipeline_ = VK_NULL_HANDLE;
    color_only_pipeline_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    desc_layout_ = VK_NULL_HANDLE;
    rt_view_ = VK_NULL_HANDLE;
    rt_image_ = VK_NULL_HANDLE;
    rt_mem_ = VK_NULL_HANDLE;
    rt_pool_active_ = 0;
    last_scene_transition_frame_ = 0;
    swapchain_rt_va_ = 0;
    present_crop_w_ = 0;
    present_crop_h_ = 0;
    present_flip_v_ = false;
    swapchain_drawn_w_ = 0;
    swapchain_drawn_h_ = 0;
    last_logged_present_layout_ = 0;
    last_known_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    last_known_game_gpu_busy_ns_.store(0ull, std::memory_order_relaxed);
    initialized_ = false;
}

bool ParallelRecorder::CreatePipeline() {
    VkDescriptorSetLayoutBinding b0{};
    b0.binding = 0;
    b0.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    b0.descriptorCount = 1;
    b0.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = 1;
    dslci.pBindings = &b0;
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
        return false;
    }

    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, desc_layout_, &desc_set_size_);
    ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, desc_layout_, 0, &desc_binding0_off_);
    const size_t prop_align = static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment);
    desc_align_ = (prop_align > 64u) ? prop_align : 64u;
    const size_t min_stride = desc_set_size_ > 4096u ? desc_set_size_ : 4096u;
    desc_stride_ = AlignUp(min_stride, prop_align);
    if (desc_stride_ < 4096u) desc_stride_ = 4096u;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        return false;
    }
    (void)CreateBindlessHeapLayouts();

    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = sizeof(kTestVertSpv);
    vsci.pCode = kTestVertSpv;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo fsci{};
    fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsci.codeSize = sizeof(kTestFragSpv);
    fsci.pCode = kTestFragSpv;
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn_states[20] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                     VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                     VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    uint32_t dyn_cnt = 7u;
    if (ctx_->has_vk13_dyn_state) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_CULL_MODE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_FRONT_FACE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    }
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_fmt = rt_format_;
    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_fmt;
    rend_ci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;
    rend_ci.stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipe_layout_;

    VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline_);
    if (vr == VK_SUCCESS) {
        rend_ci.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
        rend_ci.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
        vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &color_only_pipeline_);
    }
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    if (vr != VK_SUCCESS) {
        platform::Log("gpu_rec: vkCreateGraphicsPipelines failed: %d", vr);
        return false;
    }
    return true;
}

} // namespace mariachii::gpu

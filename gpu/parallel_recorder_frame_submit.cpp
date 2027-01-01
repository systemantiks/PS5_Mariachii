// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"
#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "gpu/mframe.h"
#include "gpu/attachment.hpp"
#ifdef MARIACHII_HOST_BUILD
#include "gpu/mesh_budget.h"
#endif
#include "gpu/parallel_recorder_frame_internal.h"
#include "gpu/recorder_jobs_inl.h"
#include "platform/ps5/log.h"
#include "gpu/storage_writes.h"
#include "platform/memory_account.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#include <ps5platform/kernel.h>
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int sceKernelUsleep(uint32_t microseconds);
#else
#include <unistd.h>
#endif

namespace mariachii::gpu {


#if !defined(MARIACHII_PUBLIC_BUILD)
void ParallelRecorder::RetireNativeBurst() {
    if (native_burst_) {
        std::lock_guard<std::mutex> guard(native_burst_->lock);
        native_burst_->pixels = nullptr;
    }
    native_burst_.reset();
    native_buf_.reset();
    native_id_ = 0;
    native_written_ = 0;
}

bool ParallelRecorder::RecordNativeBurst(uint32_t request, VkImage image, bool valid) {
    constexpr uint64_t bytes = uint64_t{kRtWidth} * kRtHeight * 4u;
    if (native_id_ != request) {
        if (native_buf_ && native_written_ < (native_id_ & DebugControlState::kNativeCountMask)) {
            // A timed-out client can abandon a partially submitted sequence.
            for (uint32_t i = 0; i < kFramesInFlight; ++i) CompleteSlotFence(i);
        }
        RetireNativeBurst();
        if (!request) return false;
        native_id_ = request;
        const uint32_t count = request & DebugControlState::kNativeCountMask;
        uint64_t free = 0, largest = 0;
        if (!valid || !count || count > 16 || !platform::GetCachedDmStats(&free, &largest) ||
            free < bytes * count + (384ull << 20) || largest < bytes * count) {
            dbg_state_->PublishNativeBurst(request, nullptr);
            return false;
        }
        auto buf = std::make_unique<DeviceBumpBuffer>();
        if (!buf->Init(ctx_, bytes * count, VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
            !buf->MappedBase() || !buf->IsCoherent()) {
            dbg_state_->PublishNativeBurst(request, nullptr);
            return false;
        }
        native_buf_ = std::move(buf);
        native_burst_ = std::make_shared<DebugControlState::NativeBurst>();
        native_burst_->width = kRtWidth;
        native_burst_->height = kRtHeight;
        native_burst_->count = count;
        native_burst_->bgra = rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB;
    }
    if (!native_burst_ || native_written_ >= native_burst_->count) return false;
    if (!valid) {
        dbg_state_->PublishNativeBurst(request, nullptr);
        return false;
    }

    // Copy the final image before diagnostic overlays. Do not change normal
    // presentation, readback events or guest synchronization between frames.
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.bufferOffset = native_written_ * bytes;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {kRtWidth, kRtHeight, 1};
    ctx_->CmdCopyImageToBuffer(primary_cb_, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               native_buf_->Handle(), 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    std::swap(barrier.oldLayout, barrier.newLayout);
    VkMemoryBarrier host{};
    host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    const bool last = native_written_ + 1 == native_burst_->count;
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, last ? 1u : 0u, last ? &host : nullptr, 0, nullptr, 1, &barrier);
    return true;
}

void ParallelRecorder::FinishNativeBurst(bool ok, uint64_t frame_seq) {
    if (!ok) {
        dbg_state_->PublishNativeBurst(native_id_, nullptr);
        return;
    }
    native_burst_->ids[native_written_++] = frame_seq;
    if (native_written_ == native_burst_->count) {
        // This queue fence covers every copy. Leave ordinary slot retirement intact.
        ctx_->WaitFence(fence_);
        native_burst_->pixels = native_buf_->MappedBase();
        dbg_state_->PublishNativeBurst(native_id_, native_burst_);
    }
}
#endif


FrameTimings ParallelRecorder::RenderFrameSingleThread(const std::vector<PassBatch>& passes,
                                                       const std::vector<DrawPacket>& draws) {
    FrameTimings out{};
    const uint64_t t0 = platform::NowNs();
    deferred_prev_fence_wait_ns_ = 0ull;
    deferred_prev_drain_rb_ns_ = 0ull;

    ctx_->BeginOneShot(primary_pool_, primary_cb_);

    ctx_->CmdResetQueryPool(primary_cb_, query_pool_, 0, 2);
    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);

    if (!rt_initialized_layout_) {
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        bar.image = rt_image_;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
        rt_initialized_layout_ = true;
    }

    draw_desc_off_.clear();
    draw_desc_bytes_ = 0;
    ind_draw_off_.clear();
    for (const auto& pass : passes) {
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = rt_view_;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = pass.clear_on_load ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        std::memcpy(att.clearValue.color.float32, pass.clear_color, sizeof(pass.clear_color));

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {pass.width, pass.height}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;

        ctx_->CmdBeginRendering(primary_cb_, &ri);
        RecordPassDraws(primary_cb_, pass, draws.data() + pass.first_draw, nullptr, pass.draw_count, false);
        ctx_->CmdEndRendering(primary_cb_);
    }

    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    const VkResult primary_end_res = ctx_->EndCommandBuffer(primary_cb_);
    if (primary_end_res != VK_SUCCESS) {
        platform::Log("gpu_rec: primary CB end failed (%d); recovering VRAM", static_cast<int>(primary_end_res));
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        tex_cache_.ReapAllRetired();
        return out;
    }

    ubo_ring_.FlushWritten();
    vtx_ring_.FlushWritten();
    if (draw_desc_bytes_ > 0u) {
        const size_t desc_half_st = desc_buf_.Capacity() / kFramesInFlight;
        desc_buf_.FlushCpuRange(static_cast<size_t>(cur_slot_) * desc_half_st, draw_desc_bytes_);
    } else {
        desc_buf_.FlushWritten();
    }
    FlushBindlessDescSlot(cur_slot_);
    ssbo_pool_.FlushAll();
    if (ind_clamp_cursor_ > 0u) {
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        ind_clamp_buf_.FlushCpuRange(
            ind_slot_base,
            kIndClampJobsBase + static_cast<size_t>(ind_clamp_cursor_) * sizeof(IndClampJob));
    }

    const uint64_t t1 = platform::NowNs();

    ctx_->ResetFence(fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &primary_cb_;
    ctx_->LockQueue();
    const VkResult qsub_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
    ctx_->UnlockQueue();
    const bool ok = qsub_res == VK_SUCCESS;
    if (ok) ctx_->WaitFence(fence_);
    const uint64_t t2 = platform::NowNs();

    if (ok) {
        uint64_t ts[2]{0, 0};
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            const uint64_t busy_ns = (ts[1] > ts[0])
                ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                : 0ull;
            out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
            last_gpu_busy_ms_ = out.gpu_busy_ms;
            last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
            slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
            last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
            slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
        }
    }

    out.cpu_record_ms = static_cast<double>(t1 - t0) / 1e6;
    out.cpu_submit_wait_ms = static_cast<double>(t2 - t1) / 1e6;
    out.draws_recorded = static_cast<uint32_t>(draws.size());
    out.passes_recorded = static_cast<uint32_t>(passes.size());
    out.ok = ok;
    return out;
}

void ParallelRecorder::FlushDeferredPrevDrain() {
    const uint32_t prev_s = deferred_prev_drain_slot_;
    if (prev_s == UINT32_MAX) return;
    void (*cb)(void*) = deferred_prev_drain_cb_;
    void* cb_user = deferred_prev_drain_user_;
    const bool apply_patch_shadows = defer_patch_shadow_commit_;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    if (!PollSlotFence(prev_s)) {
        const uint64_t tw0 = platform::NowNs();
        CompleteSlotFence(prev_s);
        deferred_prev_fence_wait_ns_ += platform::NowNs() - tw0;
    }
    const uint64_t trb0 = platform::NowNs();
    if (cb != nullptr) {
        cb(cb_user);
    }
    ReclaimCompletedSlotMemory(prev_s);
    if (HasStagedSsboDeltas()) {
        CommitStagedSsboDeltas();
    }
    if (apply_patch_shadows) CommitPendingStorageWrites();
    deferred_prev_drain_rb_ns_ += platform::NowNs() - trb0;
}

void ParallelRecorder::CommitPendingStorageWrites() {
    pending_cpu_ssbo_patches_.ForEach([this](const StorageWrites::Word& p) {
        if (p.entry_idx < ssbo_entries_.size()) {
            auto& se = ssbo_entries_[p.entry_idx];
            if (se.UsesLargeShadow()) {
                if (se.large_shadow) {
                    const uint32_t p_idx = p.word_idx >> kSsboHashBlockShift;
                    if (p_idx < se.large_shadow->page_gpu_hashes.size()) {
                        se.large_shadow->page_gpu_hashes[p_idx].valid = false;
                    }
                    if (auto* pg = se.large_shadow->FindPage(p_idx)) {
                        const uint32_t lw = p.word_idx & (kLargeSsboPageWords - 1u);
                        if (lw < pg->word_count) {
                            pg->gpu_words[lw] = p.value;
                            pg->block_hash.valid = false;
                            pg->shadow_flags[lw] &= static_cast<uint8_t>(
                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
                        }
                    }
                }
                return;
            }
            if (p.word_idx < se.gpu_words.size()) {
                se.gpu_words[p.word_idx] = p.value;
                se.InvalidateBlockHash(p.word_idx);
            }
            if (p.word_idx < se.shadow_flags.size()) {
                se.shadow_flags[p.word_idx] &= static_cast<uint8_t>(
                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
            }
        }
    });
    pending_cpu_ssbo_patches_.clear();
}

void ParallelRecorder::AcquireMenuDisplay() {
    FlushPendingPresents();
    // Standalone UI reuses the two overlay slots. Drain them once on handoff.
    WaitIdle();
}

#ifndef MARIACHII_HOST_BUILD
// Called only while the renderer is idle. Borrow the uncomposited image,
// never a swapchain image or a synthetic game submission.
ui::GameBackdrop ParallelRecorder::GameSurface(uint64_t expected_seq) const {
    ui::GameBackdrop backdrop;
    // A step has no swapchain image. The final blit has already applied
    // crop, scaling and orientation, even when its source was a volume.
    if (menu_step_) {
        if (expected_seq && menu_pictures_ && menu_last_present_ == expected_seq && rt_image_)
            backdrop = {rt_image_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kRtWidth, kRtHeight, false};
        return backdrop;
    }
    const auto& last = keyboard_surface_;
    if (expected_seq && last.present_seq != expected_seq) return backdrop;
    if (last.slot >= 0) {
        const auto& rt = rt_pool_[last.slot];
        if (rt.image && rt.image == last.image && rt.rt_va == last.va &&
            rt.last_render_frame == last.rendered && rt.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            last.w <= rt.width && last.h <= rt.height) {
            backdrop = {rt.image, rt.layout, last.w, last.h, last.flip};
        }
    }
    return backdrop;
}

void ParallelRecorder::PresentIdleKeyboard(bool entering, uint64_t tick) {
    if (!initialized_ || !ctx_->has_swapchain || !perf_overlay_) return;
    if (entering) AcquireMenuDisplay();
    const auto backdrop = GameSurface();
#ifndef MARIACHII_PUBLIC_BUILD
    const auto request = dbg_state_ ? dbg_state_->screenshot_request.load(std::memory_order_acquire) : 0;
    std::vector<uint8_t> ppm;
    if (perf_overlay_->PresentKeyboard(backdrop, request ? &ppm : nullptr, request & 3u) && !ppm.empty())
        dbg_state_->DeliverScreenshot(request, tick, std::move(ppm));
#else
    (void)tick;
    perf_overlay_->PresentKeyboard(backdrop, nullptr, 2);
#endif
}
#endif



void ParallelRecorder::FlushPendingUpload() {
    if (!has_pending_upload_cb_) return;
    {
        std::lock_guard<std::mutex> flk(fence_wait_mtx_[cur_slot_]);
        const uint64_t prev_g = fence_submit_gen_[cur_slot_].load(std::memory_order_relaxed);
        fence_submit_gen_[cur_slot_].store(prev_g + ((prev_g & 1ull) ? 2ull : 1ull), std::memory_order_release);
        ctx_->ResetFence(fence_);
    }
    VkSubmitInfo usi{};
    usi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    usi.commandBufferCount = 1;
    usi.pCommandBuffers = &upload_cb_;
    ctx_->LockQueue();
    const VkResult uqr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &usi, fence_);
    ctx_->UnlockQueue();
    if (uqr != VK_SUCCESS) VkContext::StopOnGpuError("submit pending upload", uqr);
    __atomic_store_n(&fence_submitted_[cur_slot_], true, __ATOMIC_RELEASE);
    ctx_->WaitFence(fence_);
    __atomic_store_n(&fence_submitted_[cur_slot_], false, __ATOMIC_RELEASE);
    has_pending_upload_cb_ = false;
}

void ParallelRecorder::RestoreUnsubmittedLayouts(const FrameLayoutSnapshot& snap) {
    for (uint32_t s = 0; s < snap.rt_cnt && s < rt_pool_active_; ++s) {
        rt_pool_[s].layout = snap.rt_layouts[s];
        rt_pool_[s].ever_rendered = snap.rt_ever[s];
    }
    for (uint32_t s = snap.rt_cnt; s < rt_pool_active_; ++s) {
        rt_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
        rt_pool_[s].ever_rendered = false;
    }
    for (uint32_t s = 0; s < snap.vol_cnt && s < vol_pool_active_; ++s) {
        vol_pool_[s].layout = snap.vol_layouts[s];
    }
    for (uint32_t s = snap.vol_cnt; s < vol_pool_active_; ++s) {
        vol_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    for (uint32_t s = 0; s < snap.depth_cnt && s < depth_pool_active_; ++s) {
        depth_pool_[s].layout = snap.depth_layouts[s];
        depth_pool_[s].layout_init = snap.depth_init[s];
        depth_pool_[s].ever_layer_used_mask = snap.depth_ever[s];
    }
    for (uint32_t s = snap.depth_cnt; s < depth_pool_active_; ++s) {
        depth_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
        depth_pool_[s].layout_init = false;
        depth_pool_[s].ever_layer_used_mask = 0u;
    }
}

FrameTimings ParallelRecorder::FinalizeAndSubmitFrame(FrameSubmitState& fst) {
    // Defer WSI swapchain acquire until all 128 render passes are recorded so RecordPasses overlaps BEFORE VSync!
    if (fst.use_wsi && fst.blit_wsi_early) {
        cpu_trace::Span acquire(cpu_trace::Work::Acquire);
        const uint64_t t_acq0 = platform::NowNs();
#ifdef MARIACHII_HOST_BUILD
        if ((ctx_->host_acquire ? ctx_->host_acquire(*ctx_, img_avail_sem_, &fst.swap_idx)
                                : ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                                            img_avail_sem_, VK_NULL_HANDLE, &fst.swap_idx)) != VK_SUCCESS ||
#else
        if (ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                      img_avail_sem_, VK_NULL_HANDLE, &fst.swap_idx) != VK_SUCCESS ||
#endif
            fst.swap_idx >= ctx_->swapchain_image_count) {
            completed_workers_.Wait(fst.rec_bg_workers);
            ctx_->EndCommandBuffer(primary_cb_);
            pending_copy_readback_[cur_slot_].clear();
            RestoreUnsubmittedLayouts(*fst.layout_snap);
            FlushPendingUpload();
            return fst.out;
        }
        const uint64_t acquire_ns = platform::NowNs() - t_acq0;
        timeline::Set(fst.frame_seq, timeline::AcquireNs, acquire_ns);
        fst.out.acquire_ms = static_cast<double>(acquire_ns) / 1e6;
        fst.target_image = ctx_->swapchain_images[fst.swap_idx];
        fst.target_view = ctx_->swapchain_views[fst.swap_idx];
    }

#ifndef MARIACHII_HOST_BUILD
    PausedSurface pending_surface{};
#endif
    bool blitted_to_wsi = false, menu_source_matches = false;
    if ((fst.blit_wsi || fst.offscreen_present) && swapchain_rt_va_ != 0) {
        const int swap_slot = fst.early_swap_slot;
        auto is_int_fmt = [](VkFormat f) -> bool {
            switch (f) {
            case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
            case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
            case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
            case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
            case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
                return true;
            default: return false;
            }
        };
        const bool swap_rt_valid =
            (swap_slot >= 0 && rt_pool_[swap_slot].image != VK_NULL_HANDLE &&
             rt_pool_[swap_slot].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
             !is_int_fmt(rt_pool_[swap_slot].vk_fmt));
        const bool swap_vol_valid =
            (fst.early_swap_vol_slot >= 0 && vol_pool_[fst.early_swap_vol_slot].image != VK_NULL_HANDLE &&
             vol_pool_[fst.early_swap_vol_slot].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
             !is_int_fmt(vol_pool_[fst.early_swap_vol_slot].format));
        const bool use_swap_vol =
            swap_vol_valid &&
            (!swap_rt_valid ||
             vol_pool_[fst.early_swap_vol_slot].last_write_frame > rt_pool_[swap_slot].last_render_frame ||
             (vol_pool_[fst.early_swap_vol_slot].last_write_frame == rt_pool_[swap_slot].last_render_frame &&
              (vol_pool_[fst.early_swap_vol_slot].mip_written_mask & 1u) != 0u));
        if (use_swap_vol || swap_rt_valid) {
            const uint32_t full_w = use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].width : rt_pool_[swap_slot].width;
            const uint32_t full_h = use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].height : rt_pool_[swap_slot].height;
            const VkImage src_img = use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].image : rt_pool_[swap_slot].image;
            const uint64_t src_va = use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].gpu_va : rt_pool_[swap_slot].rt_va;
            const uint64_t src_serial =
                use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].last_write_frame : rt_pool_[swap_slot].last_render_frame;
            const bool src_ever_rendered = use_swap_vol ? (src_serial != 0ull) : rt_pool_[swap_slot].ever_rendered;
            const uint32_t src_samples = use_swap_vol ? 1u : rt_pool_[swap_slot].samples;
            const VkImageLayout src_layout =
                use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].layout : rt_pool_[swap_slot].layout;
            const VkImageSubresourceRange src_range =
                use_swap_vol ? vol_pool_[fst.early_swap_vol_slot].FullRange()
                             : VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            uint32_t src_w = full_w;
            uint32_t src_h = full_h;
            const bool crop_is_subrect =
                (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                 present_crop_w_ <= full_w && present_crop_h_ <= full_h &&
                 (present_crop_w_ < full_w || present_crop_h_ < full_h));
            const bool drawn_is_subrect =
                (swapchain_drawn_w_ >= 16u && swapchain_drawn_h_ >= 16u &&
                 swapchain_drawn_w_ <= full_w && swapchain_drawn_h_ <= full_h &&
                 swapchain_drawn_w_ * 2u >= full_w && swapchain_drawn_h_ * 2u >= full_h &&
                 (swapchain_drawn_w_ < full_w || swapchain_drawn_h_ < full_h));
            if (crop_is_subrect) {
                src_w = present_crop_w_;
                src_h = present_crop_h_;
            } else if (drawn_is_subrect) {
                src_w = swapchain_drawn_w_;
                src_h = swapchain_drawn_h_;
            } else if (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                       present_crop_w_ <= full_w && present_crop_h_ <= full_h) {
                src_w = present_crop_w_;
                src_h = present_crop_h_;
            }
            // A fallback RT is never evidence for a different requested image.
            menu_source_matches = src_ever_rendered && present_rt_va_ && src_va == present_rt_va_;
#ifndef MARIACHII_HOST_BUILD
            if (!fst.menu_step && !use_swap_vol && src_samples <= 1u && src_ever_rendered) {
                pending_surface = {swap_slot, src_img, src_va, src_serial, src_w, src_h,
                                   present_flip_v_, fst.frame_seq};
            }
#endif
            if ((!fst.offscreen_present || fst.menu_step) && fst.target_image != VK_NULL_HANDLE &&
                src_samples <= 1u && fst.target_image != src_img && ctx_->CmdBlitImage) {
                VkImageMemoryBarrier pre[2]{};
                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                pre[0].oldLayout = src_layout;
                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                pre[0].image = src_img;
                pre[0].subresourceRange = src_range;
                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[1].srcAccessMask = 0u;
                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[1].image = fst.target_image;
                pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

                const uint64_t playout = ((static_cast<uint64_t>(full_w) << 48) |
                                          (static_cast<uint64_t>(full_h) << 32) |
                                          (static_cast<uint64_t>(src_w) << 16) |
                                          static_cast<uint64_t>(src_h)) ^
                                         (present_flip_v_ ? (1ull << 63) : 0ull) ^
                                         (use_swap_vol ? (1ull << 62) : 0ull);
                if (playout != last_logged_present_layout_) {
                    last_logged_present_layout_ = playout;
                    platform::Log("gpu_rec: present blit %s=%ux%u shown=%ux%u drawn=%ux%u -> crop=%ux%u flip=%d to %ux%u",
                                  use_swap_vol ? "vol" : "sr",
                                  full_w, full_h, present_crop_w_, present_crop_h_,
                                  swapchain_drawn_w_, swapchain_drawn_h_, src_w, src_h,
                                  present_flip_v_ ? 1 : 0, kRtWidth, kRtHeight);
                }

                VkImageBlit ib{};
                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ib.srcOffsets[0] = {0, present_flip_v_ ? static_cast<int32_t>(src_h) : 0, 0};
                ib.srcOffsets[1] = {static_cast<int32_t>(src_w), present_flip_v_ ? 0 : static_cast<int32_t>(src_h), 1};
                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ib.dstOffsets[0] = {0, 0, 0};
                ib.dstOffsets[1] = {static_cast<int32_t>(fst.use_wsi && ctx_->swapchain_extent.width ? ctx_->swapchain_extent.width : kRtWidth),
                                    static_cast<int32_t>(fst.use_wsi && ctx_->swapchain_extent.height ? ctx_->swapchain_extent.height : kRtHeight), 1};
                ctx_->CmdBlitImage(primary_cb_, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   fst.target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_LINEAR);
                if (src_ever_rendered && src_va == present_rt_va_ && present_rt_va_)
                    fst.out.blit_source_serial = src_serial;

                VkImageMemoryBarrier post[2]{};
                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[0].image = src_img;
                post[0].subresourceRange = src_range;
                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                post[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                post[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                post[1].image = fst.target_image;
                post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 2, post);
                if (use_swap_vol) {
                    vol_pool_[fst.early_swap_vol_slot].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                } else {
                    rt_pool_[swap_slot].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                blitted_to_wsi = true;
            }
        }
    }
    if (fst.use_wsi && fst.blit_wsi && !blitted_to_wsi) {
        // Fallback transition if no swapchain RT was rendered this frame so target_image is valid for present
        VkImageMemoryBarrier fb_bar{};
        fb_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        fb_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        fb_bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        fb_bar.image = fst.target_image;
        fb_bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        fb_bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &fb_bar);
    }

#if !defined(MARIACHII_PUBLIC_BUILD)
    const uint32_t native_request = dbg_state_ ? dbg_state_->StandaloneNativeRequest() : 0u;
#ifdef MARIACHII_HOST_BUILD
    // Headless captures blit to the full-size recorder target and always
    // wait on its fence. Use the same pre-overlay copy and ownership path.
    const bool native_source = force_readback_ && !ctx_->has_swapchain && fst.sync_wait && blitted_to_wsi;
#else
    const auto extent = ctx_->swapchain_extent;
    const bool native_size = (!extent.width || extent.width == kRtWidth) &&
                             (!extent.height || extent.height == kRtHeight);
    const bool native_source = fst.use_wsi && blitted_to_wsi && !fst.sync_wait && native_size;
#endif
    const bool native_copy = fst.present_wsi && (native_request || native_id_) &&
        RecordNativeBurst(native_request, fst.target_image, native_source);
#endif
#ifndef MARIACHII_HOST_BUILD
    if (!menu_step_ && !frame_probes_ && perf_overlay_ && perf_overlay_->IsVisible() &&
        fst.target_view != VK_NULL_HANDLE) {
        perf_overlay_->Render(primary_cb_, fst.target_view, kRtWidth, kRtHeight, cur_slot_);
    }
#endif

    if (fst.do_pixel_verify) {
        VkImageMemoryBarrier to_src{};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.image = fst.target_image;
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_src);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kRtWidth, kRtHeight, 1};
        if (fst.pass_image_hdr[0] == 0u) { // a recorded pass_image owns the start of the readback buffer this frame
            ctx_->CmdCopyImageToBuffer(primary_cb_, fst.target_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 1, &copy);
        }

        // The host compares the guest image before drawing console-only diagnostics.
        const bool to_present = fst.use_wsi && !frame_probes_;
        VkImageMemoryBarrier to_next{};
        to_next.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_next.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_next.dstAccessMask = to_present ? 0u : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        to_next.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_next.newLayout = to_present ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_next.image = fst.target_image;
        to_next.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 to_present ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_next);
    }

#ifndef MARIACHII_HOST_BUILD
    if (!menu_step_ && frame_probes_ && perf_overlay_ && perf_overlay_->IsVisible() && fst.target_view != VK_NULL_HANDLE) {
        perf_overlay_->Render(primary_cb_, fst.target_view, kRtWidth, kRtHeight, cur_slot_);
    }
#endif
    if (fst.use_wsi && (!fst.do_pixel_verify || frame_probes_)) {
        VkImageMemoryBarrier to_present{};
        to_present.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_present.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        to_present.dstAccessMask = 0;
        to_present.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.image = fst.target_image;
        to_present.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_present);
    } else if (fst.present_out && fst.present_out->IsReady() && ctx_->CmdCopyImageToBuffer) {
        VkImageMemoryBarrier to_src{};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.image = rt_image_;
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_src);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kRtWidth, kRtHeight, 1};
        ctx_->CmdCopyImageToBuffer(primary_cb_, rt_image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 1, &copy);

        VkImageMemoryBarrier to_att{};
        to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_att.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_att.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_att.image = rt_image_;
        to_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_att);
    }

    auto release_acquired_wsi_image = [&]() {
        if (!fst.use_wsi) return;
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        VkPipelineStageFlags wait_stage =
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        if (ctx_->ReleaseSwapchainImagesEXT != nullptr) {
            VkSubmitInfo drain_si{};
            drain_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            drain_si.waitSemaphoreCount = 1;
            drain_si.pWaitSemaphores = &img_avail_sem_;
            drain_si.pWaitDstStageMask = &wait_stage;
            ctx_->LockQueue();
            const VkResult drain_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &drain_si, VK_NULL_HANDLE);
            ctx_->WaitDevice();
            if (drain_res == VK_SUCCESS) {
                VkReleaseSwapchainImagesInfoEXT rel{};
                rel.sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_EXT;
                rel.swapchain = ctx_->swapchain;
                rel.imageIndexCount = 1;
                rel.pImageIndices = &fst.swap_idx;
                (void)ctx_->ReleaseSwapchainImagesEXT(ctx_->device, &rel);
            }
            ctx_->UnlockQueue();
            return;
        }
        VkSemaphore pres_sem = render_done_sems_[fst.swap_idx % kMaxSwapImages];
        VkSubmitInfo rel_si{};
        rel_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        rel_si.waitSemaphoreCount = 1;
        rel_si.pWaitSemaphores = &img_avail_sem_;
        rel_si.pWaitDstStageMask = &wait_stage;
        rel_si.signalSemaphoreCount = 1;
        rel_si.pSignalSemaphores = &pres_sem;
        ctx_->LockQueue();
        if (ctx_->QueueSubmit(ctx_->graphics_queue, 1, &rel_si, VK_NULL_HANDLE) == VK_SUCCESS) {
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &pres_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &ctx_->swapchain;
            pi.pImageIndices = &fst.swap_idx;
            (void)ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
        }
        ctx_->UnlockQueue();
    };

    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    const VkResult primary_end_res = ctx_->EndCommandBuffer(primary_cb_);
    const uint64_t primary_end_ns = platform::NowNs();
    timeline::Set(fst.frame_seq, timeline::PrimaryEnd, primary_end_ns);
    timeline::Worker(fst.frame_seq, 0, fst.primary_begin_ns, primary_end_ns);
    if (primary_end_res != VK_SUCCESS) {
        ssbo_hash_meta_[cur_slot_].clear();
        ssbo_hash_job_count_[cur_slot_] = 0u;
        platform::Log("gpu_rec: primary CB end failed (%d); recovering VRAM", static_cast<int>(primary_end_res));
        FlushPendingPresents();
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        FlushDeferredPrevDrain();
        tex_cache_.ReapAllRetired();
        RestoreUnsubmittedLayouts(*fst.layout_snap);
        FlushPendingUpload();
        release_acquired_wsi_image();
        return fst.out;
    }

    // Complete deferred Frame F-1 GPU fence + readback drain + staged SSBO delta commit
    // NOW that Stage 2 secondary+primary CB recording overlapped with Frame F-1's GPU tail,
    // strictly before flushing ssbo_pool_ and submitting cur_slot_.
    FlushDeferredPrevDrain();
    if (!fst.deferred_dma_copy_rbs.empty()) {
        const uint32_t fsl = cur_slot_ & 1u;
        const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        for (const auto& drb : fst.deferred_dma_copy_rbs) {
            if (drb.dst_sei < 0 || static_cast<size_t>(drb.dst_sei) >= ssbo_entries_.size()) continue;
            auto& se = ssbo_entries_[static_cast<size_t>(drb.dst_sei)];
            if (se.gpu_written && se.host_va[0] != 0 && se.size >= 4u &&
                drb.dst_va >= se.guest_va && drb.dst_va + drb.copy_bytes <= se.guest_va + se.size) {
                const bool dst_force_all = drb.dst_newly_zeroed || drb.dst_was_promoted ||
                                           (se.last_used_frame + 16u < cf) ||
                                           (se.last_presync_frame != cf);
                se.last_dma_copy_rb_frame = cf;
                se.last_used_frame = cf;
                const uint64_t rel_off = drb.dst_va - se.guest_va;
                const uint32_t w0 = static_cast<uint32_t>(rel_off / 4ull);
                const uint32_t w1 = static_cast<uint32_t>((rel_off + drb.copy_bytes) / 4ull);
                if (se.UsesLargeShadow()) {
                    se.EnsureLargeShadowRange(rel_off, drb.copy_bytes,
                                              ssbo_pool_.MappedBase() + se.host_off[0], cf);
                    if (se.large_shadow && w1 > w0) {
                        const uint32_t p0 = w0 >> kSsboHashBlockShift;
                        const uint32_t p1 = (w1 - 1u) >> kSsboHashBlockShift;
                        for (uint32_t pg_i = p0; pg_i <= p1; ++pg_i) {
                            if (pg_i < se.large_shadow->page_gpu_hashes.size()) {
                                se.large_shadow->page_gpu_hashes[pg_i].valid = false;
                            }
                            auto* pg = se.large_shadow->FindPage(pg_i);
                            if (!pg || pg->word_count == 0u) continue;
                            const uint32_t pb = pg_i << kSsboHashBlockShift;
                            const uint32_t lw0 = (w0 > pb) ? (w0 - pb) : 0u;
                            const uint32_t lw1 = std::min<uint32_t>(pg->word_count, w1 - pb);
                            const bool pg_force_all = dst_force_all || (pg->created_frame == cf);
                            bool dirty_pg = pg_force_all;
                            for (uint32_t lw = lw0; lw < lw1; ++lw) {
                                if (pg_force_all ||
                                    (pg->shadow_flags[lw] &
                                     (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[lw] &
                                         ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                        kSsboWordForceDmaReadback);
                                    dirty_pg = true;
                                }
                            }
                            if (dirty_pg) pg->block_hash.valid = false;
                        }
                    }
                } else {
                    if (se.shadow_words.empty()) {
                        const uint32_t nw = se.size / 4u;
                        se.shadow_words.resize(nw);
                        std::memcpy(se.shadow_words.data(), ssbo_pool_.MappedBase() + se.host_off[0], nw * 4u);
                        se.gpu_words = se.shadow_words;
                        se.shadow_flags.assign(nw, 0u);
                    } else if (se.gpu_words.size() != se.shadow_words.size()) {
                        se.gpu_words = se.shadow_words;
                    }
                    if (w1 > w0 && w1 <= se.shadow_flags.size()) {
                        for (uint32_t wi = w0; wi < w1; ++wi) {
                            if (dst_force_all ||
                                (se.shadow_flags[wi] &
                                 (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                se.shadow_flags[wi] = static_cast<uint8_t>(
                                    (se.shadow_flags[wi] &
                                     ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                    kSsboWordForceDmaReadback);
                                const uint32_t blk = wi >> kSsboHashBlockShift;
                                if (blk < se.block_hashes.size()) se.block_hashes[blk].valid = false;
                            }
                        }
                    }
                }
                se.last_gpu_write_frame = cf;
                if (se.last_rb_enqueued_frame != cf) {
                    se.prev_rb_enqueued_frame = se.last_rb_enqueued_frame;
                    se.last_rb_enqueued_frame = cf;
                }
                if (!se.cpu_no_access) {
                    se.last_eff_vis_cpu_visible = true;
                    se.dma_rb_pending_slots |= static_cast<uint8_t>(1u << fsl);
                    pending_ssbo_has_dma_rb_[fsl] = true;
                    pending_ssbo_has_cpu_visible_[fsl] = true;
                }
                auto& rb_vec = pending_ssbo_readback_[fsl];
                const uint32_t d_idx = static_cast<uint32_t>(drb.dst_sei);
                if (std::find(rb_vec.begin(), rb_vec.end(), d_idx) == rb_vec.end()) {
                    rb_vec.push_back(d_idx);
                }
            }
        }
    }
    if (fst.gpu_copies != nullptr && !fst.gpu_copies->empty() && !gpu_written_ranges_.empty()) {
        for (const auto& gp : *fst.gpu_copies) {
            if (gp.skip_cpu_copy == 0u || gp.copy_bytes == 0u || gp.dst_va < 0x100000ull) continue;
            const bool is_inl = (gp.kind == GpuCopyKind::InlineBufferWrite && fst.inline_copy_data != nullptr &&
                                 gp.src_va + gp.copy_bytes <= fst.inline_copy_data->size());
            const bool is_clr = (gp.kind == GpuCopyKind::DmaBufferClear);
            if (!is_inl && !is_clr) continue;
            const uint64_t dl = gp.dst_va;
            const uint64_t dh = gp.dst_va + gp.copy_bytes;
            if (dh <= gpu_written_min_g_ || dl >= gpu_written_max_e_) continue;
            size_t lo = 0, hi = gpu_written_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gpu_written_ranges_[mid].prefix_max_end <= dl) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                const auto& r = gpu_written_ranges_[idx];
                if (r.gva >= dh) break;
                if (dl >= r.end || r.entry_idx >= ssbo_entries_.size()) continue;
                auto& se = ssbo_entries_[r.entry_idx];
                if (!se.gpu_written || se.host_va[0] == 0) continue;
                const uint64_t ov_lo = (dl > se.guest_va) ? dl : se.guest_va;
                const uint64_t ov_hi = (dh < se.guest_va + se.size) ? dh : (se.guest_va + se.size);
                if (ov_hi <= ov_lo) continue;
                const uint64_t rel_lo = ov_lo - se.guest_va;
                const uint64_t rel_hi = ov_hi - se.guest_va;
                const uint32_t w0 = static_cast<uint32_t>((rel_lo + 3ull) >> 2);
                const uint32_t w1 = static_cast<uint32_t>(rel_hi >> 2);
                if (w1 <= w0) continue;
                const uint8_t* src_base = is_inl ? (fst.inline_copy_data->data() + static_cast<size_t>(gp.src_va)) : nullptr;
                auto read_word = [&](uint32_t wi) -> uint32_t {
                    if (is_clr) return gp.clear_value;
                    const size_t off = static_cast<size_t>((se.guest_va + static_cast<uint64_t>(wi) * 4ull) - dl);
                    uint32_t w = 0u;
                    std::memcpy(&w, src_base + off, 4u);
                    return w;
                };
                if (se.UsesLargeShadow()) {
                    if (!se.large_shadow) continue;
                    uint32_t wi = w0;
                    while (wi < w1) {
                        const uint32_t pidx = wi >> kSsboHashBlockShift;
                        const uint32_t lw0 = wi & (kLargeSsboPageWords - 1u);
                        const uint32_t rem_p = kLargeSsboPageWords - lw0;
                        const uint32_t take = (w1 - wi < rem_p) ? (w1 - wi) : rem_p;
                        if (pidx < se.large_shadow->page_gpu_hashes.size()) {
                            se.large_shadow->page_gpu_hashes[pidx].valid = false;
                        }
                        if (auto* pg = se.large_shadow->FindPage(pidx)) {
                            const uint32_t n = (lw0 + take <= pg->word_count) ? take : (pg->word_count > lw0 ? (pg->word_count - lw0) : 0u);
                            for (uint32_t j = 0u; j < n; ++j) {
                                const uint32_t w = read_word(wi + j);
                                pg->shadow_words[lw0 + j] = w;
                                pg->gpu_words[lw0 + j] = w;
                            }
                            if (n > 0u) pg->block_hash.valid = false;
                        }
                        wi += take;
                    }
                } else if (!se.shadow_words.empty() && w1 <= se.shadow_words.size()) {
                    if (se.gpu_words.size() != se.shadow_words.size()) se.gpu_words = se.shadow_words;
                    for (uint32_t wi = w0; wi < w1; ++wi) {
                        const uint32_t w = read_word(wi);
                        se.shadow_words[wi] = w;
                        se.gpu_words[wi] = w;
                        const uint32_t blk = wi >> kSsboHashBlockShift;
                        if (blk < se.block_hashes.size()) se.block_hashes[blk].valid = false;
                    }
                }
            }
        }
    }

    ubo_ring_.FlushSlot(cur_ubo_slot_);
    vtx_ring_.FlushWritten();
    if (fst.dyn_desc_cursor > 0u) {
        desc_buf_.FlushCpuRange(fst.desc_slot_off_c, fst.dyn_desc_cursor);
    } else {
        desc_buf_.FlushWritten();
    }
    FlushBindlessDescSlot(cur_slot_);
    ssbo_pool_.FlushAll();
    if (ind_clamp_cursor_ > 0u) {
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        ind_clamp_buf_.FlushCpuRange(
            ind_slot_base,
            kIndClampJobsBase + static_cast<size_t>(ind_clamp_cursor_) * sizeof(IndClampJob));
    }
    if (total_occ_qslots_ > 0u) {
        occ_readback_buf_.FlushCpuRange(
            static_cast<size_t>(cur_slot_) * kOccReadbackSlotBytes,
            static_cast<size_t>(total_occ_qslots_) * 16u);
    }
    if (ssbo_hash_job_count_[cur_slot_] > 0u) {
        ssbo_hash_buf_.FlushCpuRange(
            static_cast<size_t>(cur_slot_) * kSsboHashSlotBytes + kSsboHashJobsBase,
            static_cast<size_t>(ssbo_hash_job_count_[cur_slot_]) * sizeof(SsboHashJob));
    }
    if (mesh_prep_cursor_ > 0u || mesh_dist_cursor_ > 0u) {
        const size_t mb_slot_base = static_cast<size_t>(cur_slot_) * kMeshBatchSlotBytes;
        if (mesh_prep_cursor_ > 0u) {
            mesh_batch_buf_.FlushCpuRangeNoFence(
                mb_slot_base + kMeshPrepJobsBase,
                static_cast<size_t>(mesh_prep_cursor_) * sizeof(MeshPrepJob));
        }
        if (mesh_dist_cursor_ > 0u) {
            mesh_batch_buf_.FlushCpuRangeNoFence(
                mb_slot_base + kMeshDistJobsBase,
                static_cast<size_t>(mesh_dist_cursor_) * sizeof(MeshDistJob));
        }
        mesh_batch_buf_.FlushCpuFence();
    }

    const uint64_t t1 = platform::NowNs();
    (void)fst.t_wjoin;

    if (fst.mid_cpu_rb_emitted) {
        slot_occ_ready_at_mid_rb_[cur_slot_].store(
            fst.occ_copied_at_mid_rb || total_occ_qslots_ == 0u, std::memory_order_release);
        cpu_rb_event_armed_[cur_slot_].store(true, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(true, std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> flk(fence_wait_mtx_[cur_slot_]);
        const uint64_t prev_g = fence_submit_gen_[cur_slot_].load(std::memory_order_relaxed);
        fence_submit_gen_[cur_slot_].store(prev_g + ((prev_g & 1ull) ? 2ull : 1ull), std::memory_order_release);
        ctx_->ResetFence(fence_);
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore pres_sem = render_done_sems_[fst.swap_idx % kMaxSwapImages];
    VkCommandBuffer submit_cbs[2] = {upload_cb_, primary_cb_};
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    if (has_pending_upload_cb_) {
        si.commandBufferCount = 2;
        si.pCommandBuffers = submit_cbs;
        has_pending_upload_cb_ = false;
    } else {
        si.commandBufferCount = 1;
        si.pCommandBuffers = &primary_cb_;
    }
    if (fst.use_wsi) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail_sem_;
        si.pWaitDstStageMask = &wait_stage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &pres_sem;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    if (dbg_state_ != nullptr) {
        const uint32_t tr_seq = dbg_state_->exp[7].load(std::memory_order_relaxed);
        const uint64_t next_seq = gpu_submit_seq_ + 1ull;
        if (tr_seq != 0u && next_seq >= tr_seq && next_seq <= static_cast<uint64_t>(tr_seq) + 12ull) {
            const size_t n_comp = fst.computes ? fst.computes->size() : 0u;
            platform::Log("gpu_sub_trace: seq=%llu frame=%llu passes=%u draws=%zu comps=%zu mid_rb=%u occ=%u ind_c=%u upl=%u",
                          static_cast<unsigned long long>(next_seq), static_cast<unsigned long long>(fst.frame_seq),
                          fst.num_passes, fst.draws.size(), n_comp, fst.mid_cpu_rb_emitted ? 1u : 0u,
                          total_occ_qslots_, ind_clamp_cursor_, si.commandBufferCount > 1u ? 1u : 0u);
            for (uint32_t tp = 0u; tp < fst.num_passes && tp < 96u; ++tp) {
                const auto& pk = fst.passes[tp];
                uint64_t vs0 = 0ull, fs0 = 0ull;
                uint32_t ind_n = 0u, mesh_n = 0u;
                for (uint32_t di = pk.first_draw; di < pk.first_draw + pk.draw_count && di < fst.draws.size(); ++di) {
                    if (vs0 == 0ull) vs0 = fst.draws[di].vs_gpu_va;
                    if (fs0 == 0ull) fs0 = fst.draws[di].fs_gpu_va;
                    if (fst.draw_res != nullptr && di < fst.draw_res->size()) {
                        if ((*fst.draw_res)[di].indirect_gpu_va != 0ull) ++ind_n;
                        if ((*fst.draw_res)[di].is_mesh_draw) ++mesh_n;
                    }
                }
                platform::Log("gpu_sub_trace:  P[%u] %ux%u d=%u dOnly=%u ind=%u mesh=%u vs=0x%llx fs=0x%llx",
                              tp, pk.width, pk.height, pk.draw_count, pk.rt_count == 0u ? 1u : 0u,
                              ind_n, mesh_n, static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0));
            }
            if (fst.computes) {
                for (size_t ci = 0u; ci < n_comp && ci < 96u; ++ci) {
                    const auto& c = (*fst.computes)[ci];
                    platform::Log("gpu_sub_trace:  CS[%zu] va=0x%llx grid=(%u,%u,%u) ind=%u",
                                  ci, static_cast<unsigned long long>(c.code_va),
                                  c.grid[0], c.grid[1], c.grid[2], c.indirect_gpu_va != 0ull ? 1u : 0u);
                }
            }
        }
    }
#endif
    timeline::Set(fst.frame_seq, timeline::SubmitBegin, platform::NowNs());
    cpu_trace::Span submission(cpu_trace::Work::Submit);
    ctx_->LockQueue();
    const VkResult submit_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
    ctx_->UnlockQueue();
    bool ok = (submit_res == VK_SUCCESS);
    if (!ok) {
        platform::Log("gpu_rec: QueueSubmit failed (%d) frame=%llu passes=%u draws=%zu comps=%zu upl=%u",
                      static_cast<int>(submit_res), static_cast<unsigned long long>(fst.frame_seq),
                      fst.num_passes, fst.draws.size(), fst.computes ? fst.computes->size() : 0u,
                      si.commandBufferCount > 1u ? 1u : 0u);
    }
    timeline::Set(fst.frame_seq, timeline::SubmitEnd, platform::NowNs());
    submission.Finish();
    timeline::Set(fst.frame_seq, timeline::SubmitOk, ok);
    if (ok) fst.out.submit_serial = gpu_submit_seq_ + 1;
    fence_seq_[cur_slot_] = ok ? fst.frame_seq : 0;
    fence_submit_serial_[cur_slot_] = ok ? gpu_submit_seq_ + 1 : 0;
    // Presentation may fail independently. A successful submit always owns its fence.
    __atomic_store_n(&fence_submitted_[cur_slot_], ok, __ATOMIC_RELEASE);
    if (ok) {
        fence_submit_gen_[cur_slot_].fetch_add(1ull, std::memory_order_release);
    } else if (fst.mid_cpu_rb_emitted) {

        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_direct_pool_[cur_slot_] = false;
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
    }
    if (dp_scrub_ != nullptr) {
        ScrubRetiredDirtyRingTable();
    }
    if (!ok) {
        if (submit_res == VK_ERROR_DEVICE_LOST) {
            ctx_->StopOnGpuError("QueueSubmit", submit_res);
        }
        if (fst.use_wsi || fst.menu_step) {
            if (fst.use_wsi) FlushPendingPresents();
            RestoreUnsubmittedLayouts(*fst.layout_snap);
            if (fst.use_wsi) release_acquired_wsi_image();
        }
    }
    uint64_t pace_wait_ns = 0;
    if (ok && fst.use_wsi) {
        const uint64_t pace_tick = next_present_pace_tick_;
        const uint64_t pres_seq = next_present_seq_;
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        const bool async_pres =
            (!fst.sync_wait && wsi_frames_presented_ >= 1u && present_pace_fn_ != nullptr);
        const bool guest_picture = platform::HasGuestPicture(fst.blit_wsi, blitted_to_wsi);
        if (async_pres && EnqueueAsyncPresent(fst.swap_idx, pres_sem, pace_tick, pres_seq, guest_picture)) {
            fst.out.present_ms = 0.0;
            ++wsi_frames_presented_;
            ++gpu_submit_seq_;
            platform::StallWatchdog::OnFramePresented();
        } else {
            FlushPendingPresents();
            if (present_pace_fn_ != nullptr && pace_tick != 0) {
                const uint64_t t_pw0 = platform::NowNs();
                present_pace_fn_(pace_tick, present_pace_user_);
                pace_wait_ns = platform::NowNs() - t_pw0;
            }
            const uint64_t t_qp0 = platform::NowNs();
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &pres_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &ctx_->swapchain;
            pi.pImageIndices = &fst.swap_idx;
#ifndef MARIACHII_HOST_BUILD
            // The first QueuePresent spawns the driver flip thread, which
            // inherits our affinity. Preserve the actual caller (renderer
            // or synchronous fallback) even if the first present fails.
            uint64_t caller_mask = 0;
            if (wsi_frames_presented_ == 0) {
                if (scePthreadGetaffinity(pthread_self(), &caller_mask) != 0 || !caller_mask) {
                    caller_mask = 0;
                    platform::Log("gpu_rec: first present could not read caller affinity");
                } else {
                    scePthreadSetaffinity(pthread_self(), 1ull << 5);
                }
                scePthreadSetprio(pthread_self(), 350);
            }
#endif
            ctx_->LockQueue();
            platform::ExpectFlip(pres_seq, fst.swap_idx, guest_picture);
            const VkResult queued = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
            ctx_->UnlockQueue();
            ok = queued == VK_SUCCESS || queued == VK_SUBOPTIMAL_KHR;
            if (ok) accepted_presents_.fetch_add(1, std::memory_order_release);
            if (!ok) platform::CancelFlip(pres_seq, fst.swap_idx);
            timeline::Set(fst.frame_seq, timeline::PresentOk, ok);
#ifndef MARIACHII_HOST_BUILD
            if (wsi_frames_presented_ == 0) {
                if (caller_mask) scePthreadSetaffinity(pthread_self(), caller_mask);
                scePthreadSetprio(pthread_self(), 384);
                uint64_t actual_mask = 0;
                scePthreadGetaffinity(pthread_self(), &actual_mask);
                platform::Log("gpu_rec: first present affinity before=%llx after=%llx",
                              static_cast<unsigned long long>(caller_mask),
                              static_cast<unsigned long long>(actual_mask));
            }
#endif
            const uint64_t t_qp1 = platform::NowNs();
            fst.out.present_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;
            if (ok) {
                if (present_done_fn_ != nullptr) {
                    present_done_fn_(pres_seq, t_qp1, fst.out.present_ms, present_done_user_);
                }
                ++wsi_frames_presented_;
                ++gpu_submit_seq_;
                platform::StallWatchdog::OnFramePresented();
            }
        }
    } else if (ok) {
        const uint64_t pace_tick = next_present_pace_tick_;
        const uint64_t pres_seq = next_present_seq_;
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        ++gpu_submit_seq_;
        if ((fst.present_wsi && !fst.offscreen_present) || !ctx_->has_swapchain) {
            ++wsi_frames_presented_;
            platform::StallWatchdog::OnFramePresented();
        }
        // A target frame rate above the display refresh keeps every other
        // frame off the screen. Those frames still complete on the pacing
        // grid, so frame intervals describe the game and not the display.
        if (offscreen_reports_ && fst.offscreen_present && !fst.menu_step && pres_seq != 0 &&
            present_done_fn_ != nullptr) {
            const bool queued = !fst.sync_wait && present_pace_fn_ != nullptr &&
                EnqueueAsyncPresent(kOffscreenPresent, VK_NULL_HANDLE, pace_tick, pres_seq, false);
            if (!queued) {
                FlushPendingPresents();
                if (present_pace_fn_ != nullptr && pace_tick != 0) {
                    const uint64_t t_pw0 = platform::NowNs();
                    present_pace_fn_(pace_tick, present_pace_user_);
                    pace_wait_ns = platform::NowNs() - t_pw0;
                }
                present_done_fn_(pres_seq, platform::NowNs(), 0.0, present_done_user_);
            }
        }
    }
#if !defined(MARIACHII_PUBLIC_BUILD)
    if (native_copy) FinishNativeBurst(ok, fst.frame_seq);
#endif
    if (fst.sync_wait && fence_submitted_[cur_slot_]) {
        CompleteSlotFence(cur_slot_);
        if (ind_clamp_buf_.MappedBase() != nullptr) {
            const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
            ind_clamp_buf_.InvalidateCpuRange(ind_slot_base, 64u);
            const auto* st_w = reinterpret_cast<const uint32_t*>(
                ind_clamp_buf_.MappedBase() + ind_slot_base);
            last_ind_clamped_count_ = st_w[0] + st_w[1];
        }
    }
#ifndef MARIACHII_HOST_BUILD
    // Publish only a submitted image. Fast-forward deliberately keeps
    // some frames off the display, but their game surface is still valid.
    if (ok && fst.present_wsi && !fst.menu_step)
        keyboard_surface_ = blitted_to_wsi || fst.offscreen_present ? pending_surface : PausedSurface{};
#endif
    if (fst.menu_step && ok && blitted_to_wsi && menu_source_matches && fst.frame_seq &&
        (!menu_pictures_ || fst.frame_seq == menu_last_present_ + 1)) {
        menu_last_present_ = fst.frame_seq;
        ++menu_pictures_;
    }
    const uint64_t t2 = platform::NowNs();

#ifdef MARIACHII_HOST_BUILD
    // The synchronous readback fence has completed. Publish before another submit can reuse it.
    if (host_present && !dbg_state_ && !frame_probes_) {
        if (ok && fst.do_pixel_verify && fst.present_wsi && fst.sync_wait && !fst.pass_image_hdr[0])
            host_present(host_present_context, ReadbackRgbaPtr(), ReadbackFormat());
    } else
#endif
    if (ok && fst.do_pixel_verify) {
#if !defined(MARIACHII_PUBLIC_BUILD)
        if (dbg_state_ && frame_probes_ && fst.present_wsi) {
            // A replay selects sync_wait. Use the native pre-overlay copy
            // already made for that submission, not a second asynchronous burst.
            bool paired_valid = fst.sync_wait && fst.pass_image_hdr[0] == 0u && (!fst.menu_step || menu_source_matches);
#ifndef MARIACHII_HOST_BUILD
            paired_valid = paired_valid && blitted_to_wsi && (fst.menu_step || (fst.use_wsi && native_size));
#endif
            const bool bgra = rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB;
            dbg_state_->AppendPairedImage(fst.frame_seq, paired_valid ? ReadbackRgbaPtr() : nullptr,
                                          kRtWidth, kRtHeight, bgra);
        }
#endif
        if (fst.live_pass_image_va != 0 && dbg_state_) {
            std::vector<uint8_t> blob;
            if (fst.pass_image_hdr[0] != 0u) {
                const size_t nbytes = static_cast<size_t>(fst.pass_image_hdr[1]) * fst.pass_image_hdr[2] *
                                      VkFormatTexelBpp(static_cast<VkFormat>(fst.pass_image_hdr[3]));
                blob.resize(sizeof(fst.pass_image_hdr) + nbytes);
                std::memcpy(blob.data(), fst.pass_image_hdr, sizeof(fst.pass_image_hdr));
                std::memcpy(blob.data() + sizeof(fst.pass_image_hdr), readback_buf_.MappedBase(), nbytes);
            }
            dbg_state_->DeliverPassImage(std::move(blob));
        }
        if (frame_probes_) {
            frame_probes_->clear();
            frame_probes_->reserve(fst.full_scans.size());
            for (const auto& sc : fst.full_scans) {
                MframeProbe probe{sc.surface_va, sc.index, sc.sub_idx, static_cast<uint32_t>(sc.fmt),
                                  sc.w, sc.h, static_cast<uint32_t>(sc.is_compute)};
                const uint32_t bytes = std::min<uint32_t>(VkFormatTexelBpp(sc.fmt), 16u);
                for (uint32_t i = 0; i < 16; ++i) {
                    std::memcpy(probe.samples[i], readback_buf_.MappedBase() + sc.buf_off + i * 16, bytes);
                }
                frame_probes_->push_back(probe);
            }
        }
        if (fst.do_full_scan && (!frame_probes_ || force_pass_dump_) && !fst.full_scans.empty()) {
            auto f16_to_f32_s = [](uint16_t h) -> float {
                const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits = 0;
                if (exp == 0u) {
                    if (mant == 0u) bits = sign;
                    else {
                        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                        return sign ? -v : v;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto uf11_to_f32 = [](uint32_t v, bool* is_nan, bool* is_inf) -> float {
                const uint32_t exp = (v >> 6) & 0x1Fu;
                const uint32_t mant = v & 0x3Fu;
                if (exp == 31u) {
                    if (mant != 0u) *is_nan = true;
                    else *is_inf = true;
                    return mant != 0u ? (0.0f / 0.0f) : (1.0f / 0.0f);
                }
                if (exp == 0u) return static_cast<float>(mant) * (1.0f / 1048576.0f);
                const uint32_t bits = ((exp + 112u) << 23) | (mant << 17);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto uf10_to_f32 = [](uint32_t v, bool* is_nan, bool* is_inf) -> float {
                const uint32_t exp = (v >> 5) & 0x1Fu;
                const uint32_t mant = v & 0x1Fu;
                if (exp == 31u) {
                    if (mant != 0u) *is_nan = true;
                    else *is_inf = true;
                    return mant != 0u ? (0.0f / 0.0f) : (1.0f / 0.0f);
                }
                if (exp == 0u) return static_cast<float>(mant) * (1.0f / 524288.0f);
                const uint32_t bits = ((exp + 112u) << 23) | (mant << 18);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto decode_px = [&](VkFormat fmt, const uint8_t* p, float out[4], bool* nan_hit, bool* inf_hit) {
                out[0] = out[1] = out[2] = out[3] = 0.0f;
                *nan_hit = false; *inf_hit = false;
                auto chk_f32 = [&](float v) {
                    uint32_t u = 0; std::memcpy(&u, &v, 4);
                    if ((u & 0x7F800000u) == 0x7F800000u) {
                        if ((u & 0x007FFFFFu) != 0u) *nan_hit = true;
                        else *inf_hit = true;
                    }
                };
                switch (fmt) {
                case VK_FORMAT_R32_UINT: {
                    uint32_t w = 0;
                    std::memcpy(&w, p, sizeof(w));
                    out[0] = static_cast<float>(w);
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: {
                    uint32_t w = 0;
                    std::memcpy(&w, p, sizeof(w));
                    const float scale = std::ldexp(1.0f, static_cast<int>(w >> 27) - 24);
                    for (int i = 0; i < 3; ++i) out[i] = static_cast<float>((w >> (9 * i)) & 511u) * scale;
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
                    uint32_t w = 0; std::memcpy(&w, p, 4);
                    out[0] = uf11_to_f32(w & 0x7FFu, nan_hit, inf_hit);
                    out[1] = uf11_to_f32((w >> 11) & 0x7FFu, nan_hit, inf_hit);
                    out[2] = uf10_to_f32((w >> 22) & 0x3FFu, nan_hit, inf_hit);
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_R16G16B16A16_SFLOAT: {
                    uint16_t h[4]{}; std::memcpy(h, p, 8);
                    for (int c = 0; c < 4; ++c) { out[c] = f16_to_f32_s(h[c]); chk_f32(out[c]); }
                    break;
                }
                case VK_FORMAT_R16G16_SFLOAT: {
                    uint16_t h[2]{}; std::memcpy(h, p, 4);
                    out[0] = f16_to_f32_s(h[0]); chk_f32(out[0]);
                    out[1] = f16_to_f32_s(h[1]); chk_f32(out[1]);
                    break;
                }
                case VK_FORMAT_R16_SFLOAT: {
                    uint16_t h = 0; std::memcpy(&h, p, 2);
                    out[0] = f16_to_f32_s(h); chk_f32(out[0]);
                    break;
                }
                case VK_FORMAT_R16_UNORM: {
                    uint16_t u16 = 0; std::memcpy(&u16, p, 2);
                    out[0] = static_cast<float>(u16) / 65535.0f;
                    break;
                }
                case VK_FORMAT_R32G32B32A32_SFLOAT: {
                    std::memcpy(out, p, 16);
                    for (int c = 0; c < 4; ++c) chk_f32(out[c]);
                    break;
                }
                case VK_FORMAT_R32G32_SFLOAT: {
                    std::memcpy(out, p, 8);
                    chk_f32(out[0]); chk_f32(out[1]);
                    break;
                }
                case VK_FORMAT_R32_SFLOAT: {
                    std::memcpy(out, p, 4);
                    chk_f32(out[0]);
                    break;
                }
                case VK_FORMAT_R8G8B8A8_UNORM:
                case VK_FORMAT_R8G8B8A8_SRGB:
                case VK_FORMAT_B8G8R8A8_UNORM:
                case VK_FORMAT_B8G8R8A8_SRGB:
                    out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f;
                    out[2] = p[2] / 255.0f; out[3] = p[3] / 255.0f;
                    break;
                case VK_FORMAT_R8_UNORM:
                    out[0] = p[0] / 255.0f;
                    break;
                case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
                    uint32_t w = 0; std::memcpy(&w, p, 4);
                    out[0] = (w & 0x3FFu) / 1023.0f;
                    out[1] = ((w >> 10) & 0x3FFu) / 1023.0f;
                    out[2] = ((w >> 20) & 0x3FFu) / 1023.0f;
                    out[3] = ((w >> 30) & 3u) / 3.0f;
                    break;
                }
                default:
                    out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f;
                    out[2] = p[2] / 255.0f; out[3] = p[3] / 255.0f;
                    break;
                }
            };
            const uint8_t* rb = readback_buf_.MappedBase();
#ifndef MARIACHII_PUBLIC_BUILD
            for (const auto& cr : fst.pass_crops) {
                char cpath[128];
                std::snprintf(cpath, sizeof(cpath), "/data/mariachii/crop_f%llu_p%u.ppm",
                              static_cast<unsigned long long>(wsi_frames_presented_), cr.pass_idx);
                FILE* cf = std::fopen(cpath, "wb");
                if (cf) {
                    std::fprintf(cf, "P6\n%u %u\n255\n", cr.w, cr.h);
                    std::vector<uint8_t> row(cr.w * 3u);
                    const uint8_t* base = rb + cr.buf_off;
                    for (uint32_t y = 0; y < cr.h; ++y) {
                        for (uint32_t x = 0; x < cr.w; ++x) {
                            float px[4]{};
                            bool n = false, inf = false;
                            decode_px(cr.fmt, base + (y * cr.w + x) * 4u, px, &n, &inf);
                            for (int c = 0; c < 3; ++c) {
                                float v = (n || inf) ? 1.0f : px[c];
                                if (v < 0.0f) v = 0.0f;
                                if (cr.surface_va == 0x8110901000ull) v = v / (1.0f + v); // Reinhard for HDR
                                v = std::sqrt(v > 1.0f ? 1.0f : v);
                                row[x * 3u + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
                            }
                        }
                        std::fwrite(row.data(), 1, row.size(), cf);
                    }
                    std::fclose(cf);
                    platform::Log("gpu_scan: saved %s (va=0x%llx)", cpath, static_cast<unsigned long long>(cr.surface_va));
                }
            }
#endif
            uint32_t nan_producers = 0, inf_producers = 0, detail_logged = 0;
            platform::Log("gpu_scan: === FULL FRAME SCAN f%llu (%zu records, %u passes, %zu computes, %zu gpu_copies, %u copies_exec) ===",
                          static_cast<unsigned long long>(wsi_frames_presented_), fst.full_scans.size(),
                          fst.num_passes, fst.computes ? fst.computes->size() : 0u,
                          fst.gpu_copies ? fst.gpu_copies->size() : 0u, fst.gpu_copies_exec_frame);
            for (uint32_t rs = 0; rs < rt_pool_active_; ++rs) {
                const auto& sl = rt_pool_[rs];
                if (sl.rt_va == 0x8110901000ull || sl.rt_va == 0x8111802000ull || sl.rt_va == 0x811e4ff000ull ||
                    sl.rt_va == 0x811e04d000ull || sl.rt_va == 0x811d7dc000ull || sl.rt_va == 0x811e2a6000ull ||
                    sl.rt_va == 0x81109f2000ull || sl.rt_va == 0x810fa00000ull) {
                    platform::Log("gpu_scan:   RT_POOL[%u] va=0x%llx %ux%u fmt=%d img=0x%llx view=0x%llx lay=%d used=%d last=%llu",
                                  rs, static_cast<unsigned long long>(sl.rt_va), sl.width, sl.height,
                                  static_cast<int>(sl.vk_fmt),
                                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sl.image)),
                                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sl.view)),
                                  static_cast<int>(sl.layout), sl.used_this_frame ? 1 : 0,
                                  static_cast<unsigned long long>(sl.last_used_frame));
                }
            }
            // Log compute SSBO writers and any CBUF <-> GPU-written SSBO address overlaps
            if (fst.computes) {
                uint32_t wr_logged = 0;
                for (size_t ci = 0; ci < fst.computes->size() && wr_logged < 200u; ++ci) {
                    const auto& c = (*fst.computes)[ci];
                    const auto* cp = pipe_cache_.FindById(c.pipeline_id);
                    if (!cp) continue;
                    const bool key_cs = (c.code_va == 0x14748fb00ull || c.code_va == 0x147453000ull || c.code_va == 0x14748d100ull);
                    for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                        const auto& b = cp->bindings[bi];
                        if ((b.type == 1u && (b.is_written || key_cs) && c.bound_ssbo_va[bi] != 0) ||
                            (key_cs && b.type == 2u && c.bound_tex[bi] != nullptr)) {
                            uint64_t ssbo_gva = 0;
                            uint64_t ssbo_off = 0;
                            if (b.type == 1u) {
                                const uint64_t bva = c.bound_ssbo_va[bi];
                                for (const auto& se : ssbo_entries_) {
                                    if (se.host_va[0] != 0ull && bva >= se.host_va[0] && bva < se.host_va[0] + se.size) {
                                        ssbo_gva = se.guest_va;
                                        ssbo_off = bva - se.host_va[0];
                                        break;
                                    }
                                    if (se.host_va[1] != 0ull && bva >= se.host_va[1] && bva < se.host_va[1] + se.size) {
                                        ssbo_gva = se.guest_va;
                                        ssbo_off = bva - se.host_va[1];
                                        break;
                                    }
                                }
                            }
                            const auto* t = (b.type == 2u) ? static_cast<const CachedTexture*>(c.bound_tex[bi]) : nullptr;
                            uint64_t t0_gva = t ? t->gpu_va : 0ull;
                            if (t0_gva == 0) {
                                for (size_t tj = 0; tj < cp->bindings.size() && tj < 48u; ++tj) {
                                    if (cp->bindings[tj].type == 2u && c.bound_tex[tj]) {
                                        t0_gva = static_cast<const CachedTexture*>(c.bound_tex[tj])->gpu_va;
                                        break;
                                    }
                                }
                            }
                            platform::Log("gpu_scan:   CS_WR[%zu] cs=0x%llx grid=%ux%ux%u before_p=%u bi=%zu t=%u wr=%d gva=0x%llx+0x%llx hva=0x%llx sz=%u tex0=0x%llx",
                                          ci, static_cast<unsigned long long>(c.code_va),
                                          c.grid[0], c.grid[1], c.grid[2], c.before_pass_index, bi, b.type,
                                          b.is_written ? 1 : 0, static_cast<unsigned long long>(ssbo_gva),
                                          static_cast<unsigned long long>(ssbo_off),
                                          static_cast<unsigned long long>(c.bound_ssbo_va[bi]),
                                          c.bound_ssbo_sz[bi], static_cast<unsigned long long>(t0_gva));
                            ++wr_logged;
                        }
                    }
                }
            }
            // Dump post-GPU contents of SSBO1 (SH light probes) and key CS_WR[4] (0x14748fb00) inputs/UBO
            if (fst.computes) {
                for (size_t ci = 0; ci < fst.computes->size(); ++ci) {
                    const auto& c = (*fst.computes)[ci];
                    if (c.code_va != 0x14748fb00ull) continue;
                    for (uint32_t sl = 0; sl < 8u; ++sl) {
                        if (c.cbuf_gpu_va[sl] == 0 && c.guest_cbuf_va[sl] == 0) continue;
                        const uint8_t* ptr = nullptr;
                        if (c.cbuf_gpu_va[sl] >= ubo_ring_.GpuBase() &&
                            c.cbuf_gpu_va[sl] + 32u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                            ptr = ubo_ring_.MappedBase() + (c.cbuf_gpu_va[sl] - ubo_ring_.GpuBase());
                        } else if (c.cbuf_gpu_va[sl] >= ssbo_pool_.GpuBase() &&
                                   c.cbuf_gpu_va[sl] + 32u <= ssbo_pool_.GpuBase() + ssbo_pool_.Capacity()) {
                            ptr = ssbo_pool_.MappedBase() + (c.cbuf_gpu_va[sl] - ssbo_pool_.GpuBase());
                        }
                        if (ptr) {
                            const uint32_t* up = reinterpret_cast<const uint32_t*>(ptr);
                            const float* fp = reinterpret_cast<const float*>(up);
                            uint32_t c_unz = 0;
                            const uint32_t c_nw = (c.cbuf_size[sl] / 4u < 16384u) ? (c.cbuf_size[sl] / 4u) : 16384u;
                            for (uint32_t k = 0; k < c_nw; ++k) if (up[k] != 0u) ++c_unz;
                            platform::Log("gpu_scan:   SH_CS[%zu] cb%u(gva=0x%llx,sz=%u,unz=%u/%u) u[0..7]=%08x %08x %08x %08x | %08x %08x %08x %08x f=(%.2f,%.2f,%.2f,%.2f)",
                                          ci, sl, static_cast<unsigned long long>(c.guest_cbuf_va[sl]), c.cbuf_size[sl],
                                          c_unz, c_nw,
                                          up[0], up[1], up[2], up[3], up[4], up[5], up[6], up[7],
                                          fp[0], fp[1], fp[2], fp[3]);
                            if (sl == 3u && c_nw >= 32u) {
                                platform::Log("gpu_scan:   SH_CS[%zu] cb3 u[16..27]=%08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              ci, up[16], up[17], up[18], up[19], up[20], up[21], up[22], up[23],
                                              up[24], up[25], up[26], up[27]);
                            }
                            if (sl == 0u && c_nw >= 32u) {
                                platform::Log("gpu_scan:   SH_CS[%zu] cb0 u[16..31]=%08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              ci, up[16], up[17], up[18], up[19], up[20], up[21], up[22], up[23],
                                              up[24], up[25], up[26], up[27], up[28], up[29], up[30], up[31]);
                            }
                        }
                    }
                    break;
                }
            }
            for (const auto& se : ssbo_entries_) {
                if (se.size == 131072u || se.guest_va == 0x12f2210000ull || se.guest_va == 0x13723ce000ull ||
                    se.guest_va == 0x12f2272000ull || se.guest_va == 0x12f2264000ull ||
                    se.guest_va == 0x137b8c0e80ull || se.guest_va == 0x137b8c0ec0ull ||
                    se.guest_va == 0x137b8dcf00ull || se.guest_va == 0x13809ba240ull ||
                    se.guest_va == 0x12f0ef0000ull || se.guest_va == 0x12f0ef5000ull) {
                    const uint32_t s = se.gpu_written ? 0u : ((se.host_va[se.active_slot] != 0) ? se.active_slot : 0u);
                    if (se.host_va[s] != 0 && se.host_off[s] + se.size <= ssbo_pool_.Capacity()) {
                        const float* fp = reinterpret_cast<const float*>(ssbo_pool_.MappedBase() + se.host_off[s]);
                        const uint32_t* up = reinterpret_cast<const uint32_t*>(fp);
                        const uint32_t nf = se.size / 4u;
                        uint32_t nz = 0, unz = 0;
                        float mn = 1e30f, mx = -1e30f;
                        for (uint32_t k = 0; k < nf; ++k) {
                            if (up[k] != 0u) ++unz;
                            const float v = fp[k];
                            if (v != 0.0f && std::isfinite(v) && std::fabs(v) < 1e6f) {
                                ++nz;
                                if (v < mn) mn = v;
                                if (v > mx) mx = v;
                            }
                        }
                        platform::Log("gpu_scan:   SSBO_DUMP gva=0x%llx hva=0x%llx sz=%u wr=%d nz=%u unz=%u/%u min=%.4f max=%.4f f[0..7]=(%.3f,%.3f,%.3f,%.3f | %.3f,%.3f,%.3f,%.3f)",
                                      static_cast<unsigned long long>(se.guest_va),
                                      static_cast<unsigned long long>(se.host_va[s]), se.size,
                                      se.gpu_written ? 1 : 0, nz, unz, nf,
                                      nz ? mn : 0.0f, nz ? mx : 0.0f,
                                      fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7]);
                    }
                }
            }
            if (fst.draw_res) {
                struct OvlKey { uint64_t cb_gva; uint32_t st; uint32_t sl; };
                std::vector<OvlKey> seen_ovl;
                for (uint32_t p = 0; p < fst.num_passes && seen_ovl.size() < 48u; ++p) {
                    const auto& pb = fst.passes[p];
                    for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size() && seen_ovl.size() < 48u; ++dd) {
                        const uint32_t di = pb.first_draw + dd;
                        const auto& dr = (*fst.draw_res)[di];
                        const uint32_t st_end_ovl = dr.tess ? 5u : 3u;
                        for (uint32_t st = 0; st < st_end_ovl; ++st) {
                            uint32_t m = dr.GuestCbufMask(st);
                            while (m != 0) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= m - 1u;
                                const uint64_t cg = dr.GuestCbufVa(st, sl);
                                const uint32_t raw_sz = dr.CbufSize(st, sl);
                                const uint64_t csz = raw_sz ? raw_sz : 256u;
                                if (cg < 0x100000ull) continue;
                                for (const auto& se : ssbo_entries_) {
                                    if (!se.gpu_written) continue;
                                    if (cg < se.guest_va + se.size && cg + csz > se.guest_va) {
                                        bool dup = false;
                                        for (const auto& ok : seen_ovl) {
                                            if (ok.cb_gva == cg && ok.st == st && ok.sl == sl) { dup = true; break; }
                                        }
                                        if (!dup) {
                                            seen_ovl.push_back({cg, st, sl});
                                            platform::Log("gpu_scan:   CB_SSBO_OVL p[%u] d[%u] fs=0x%llx st=%u cb=%u cb_gva=0x%llx(sz=%llu) <-> ssbo=0x%llx(sz=%u)",
                                                          p, dd, static_cast<unsigned long long>(fst.draws[di].fs_gpu_va),
                                                          st, sl, static_cast<unsigned long long>(cg),
                                                          static_cast<unsigned long long>(csz),
                                                          static_cast<unsigned long long>(se.guest_va), se.size);
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (const auto& sc : fst.full_scans) {
                uint32_t nan_c = 0, inf_c = 0, neg_c = 0;
                float min_v = 1e30f, max_v = -1e30f;
                float sample0[4]{}, sample1[4]{}, sample2[4]{}, sample3[4]{};
                for (uint32_t k = 0; k < sc.n_samples; ++k) {
                    float px[4]{};
                    bool is_n = false, is_i = false;
                    decode_px(sc.fmt, rb + sc.buf_off + k * 16u, px, &is_n, &is_i);
                    if (is_n) ++nan_c;
                    if (is_i) ++inf_c;
                    if (!is_n && !is_i) {
                        for (int c = 0; c < 3; ++c) {
                            if (px[c] < -0.001f) ++neg_c;
                            if (px[c] < min_v) min_v = px[c];
                            if (px[c] > max_v) max_v = px[c];
                        }
                    }
                    if (k == 0u) std::memcpy(sample0, px, 16);
                    if (k == 5u) std::memcpy(sample1, px, 16);
                    if (k == 10u) std::memcpy(sample2, px, 16);
                    if (k == 15u) std::memcpy(sample3, px, 16);
                }
                if (nan_c > 0) ++nan_producers;
                if (inf_c > 0) ++inf_producers;
                const bool is_interesting_va =
                    (!sc.is_compute && (sc.sub_idx == 0u || (sc.index >= 40u && sc.index < fst.num_passes))) ||
                    (sc.is_compute && sc.shader0_va == 0x1475ff400ull) ||
                    (sc.surface_va == 0x8110901000ull || sc.surface_va == 0x8114e0a000ull ||
                     sc.surface_va == 0x8105c4a200ull || sc.surface_va == 0x8111802000ull ||
                     sc.surface_va == 0x811e4ff000ull || sc.surface_va == 0x811e04d000ull);
                if (nan_c > 0 || inf_c > 0 || max_v > 100.0f || is_interesting_va) {
                    platform::Log("gpu_scan: %s[%u:%u] slot=%d img=0x%llx va=0x%llx fmt=%d %ux%ux%u sh=(0x%llx,0x%llx) nan=%u inf=%u neg=%u min=%.3f max=%.3f top=(%.3f,%.3f,%.3f) r1=(%.3f,%.3f,%.3f) mid=(%.3f,%.3f,%.3f,%.3f) bot=(%.3f,%.3f,%.3f,%.3f)",
                                  sc.is_compute ? "CS" : "PASS", sc.index, sc.sub_idx, sc.pool_slot,
                                  static_cast<unsigned long long>(sc.vk_img),
                                  static_cast<unsigned long long>(sc.surface_va), static_cast<int>(sc.fmt),
                                  sc.w, sc.h, sc.d,
                                  static_cast<unsigned long long>(sc.shader0_va),
                                  static_cast<unsigned long long>(sc.shader1_va),
                                  nan_c, inf_c, neg_c, min_v < 1e29f ? min_v : 0.0f, max_v > -1e29f ? max_v : 0.0f,
                                  sample0[0], sample0[1], sample0[2],
                                  sample1[0], sample1[1], sample1[2],
                                  sample2[0], sample2[1], sample2[2], sample2[3],
                                  sample3[0], sample3[1], sample3[2], sample3[3]);
                    // Dump bound inputs for NaN/Inf/fog producers, G-buffer/lighting passes, and post-process passes
                    const bool is_post_pass = (!sc.is_compute && sc.sub_idx == 0u && sc.index + 8u >= fst.num_passes);
                    const bool is_gbuf_or_light = (!sc.is_compute && sc.sub_idx == 0u && sc.index < fst.num_passes &&
                                                   (fst.passes[sc.index].rt_count >= 3u ||
                                                    fst.passes[sc.index].draw_count >= 100u ||
                                                    sc.surface_va == 0x8171190000ull ||
                                                    sc.surface_va == 0x8110901000ull ||
                                                    sc.surface_va == 0x81171f6000ull ||
                                                    sc.surface_va == 0x81176c1000ull ||
                                                    sc.surface_va == 0x811844e000ull ||
                                                    sc.surface_va == 0x8111802000ull ||
                                                    sc.surface_va == 0x811e4ff000ull ||
                                                    sc.surface_va == 0x811d7dc000ull ||
                                                    sc.surface_va == 0x811e04d000ull ||
                                                    sc.surface_va == 0x811e2a6000ull ||
                                                    sc.surface_va == 0x81109f2000ull ||
                                                    sc.surface_va == 0x810fa00000ull ||
                                                    sc.surface_va == 0x137a561000ull ||
                                                    sc.surface_va == 0x810f6cd000ull ||
                                                    sc.surface_va == 0x8112d17000ull));
                    bool env_dump_pass = false;
#if !defined(__PROSPERO__)
                    if (const char* ep = std::getenv("MARIACHII_PASS_DUMP_PASS"); ep && ep[0] != '\0') {
                        const uint32_t want = static_cast<uint32_t>(std::strtoul(ep, nullptr, 0));
                        if (!sc.is_compute && sc.index == want) env_dump_pass = true;
                    }
#endif
                    if ((env_dump_pass || nan_c > 0 || inf_c > 0 || sc.surface_va == 0x8114e0a000ull ||
                         sc.surface_va == 0x8105c4a200ull || is_post_pass || is_gbuf_or_light) &&
                        (env_dump_pass || detail_logged < 96u)) {
                        ++detail_logged;
                        if (sc.is_compute && fst.computes && sc.index < fst.computes->size()) {
                            const auto& c = (*fst.computes)[sc.index];
                            const auto* cp = pipe_cache_.FindById(c.pipeline_id);
                            if (cp) {
                                platform::Log("gpu_scan:   CS[%u] grid=%ux%ux%u blk=%ux%ux%u before_pass=%u nb=%zu",
                                              sc.index, c.grid[0], c.grid[1], c.grid[2],
                                              c.block[0], c.block[1], c.block[2], c.before_pass_index, cp->bindings.size());
                                for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                    const auto& b = cp->bindings[bi];
                                    const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                                    platform::Log("gpu_scan:     b[%zu] t=%u cb=%u off=0x%x imgf=%u tex=0x%llx(%ux%u,vk=0x%llx,fb=%d,rt=%d,vol=%d) ssbo=0x%llx(%u)",
                                                  bi, b.type, b.cbuf_index, b.cbuf_offset, b.img_format,
                                                  t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                  t ? t->width : 0u, t ? t->height : 0u,
                                                  t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                  (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                  static_cast<int>(c.bound_rt_slot[bi]),
                                                  static_cast<int>(c.bound_vol_slot[bi]),
                                                  static_cast<unsigned long long>(c.bound_ssbo_va[bi]),
                                                  c.bound_ssbo_sz[bi]);
                                }
                                if (c.code_va == 0x1475ff400ull && sc.sub_idx == 9u) {
                                    for (uint32_t sl : {3u, 4u}) {
                                        if (c.cbuf_gpu_va[sl] >= ubo_ring_.GpuBase() &&
                                            c.cbuf_gpu_va[sl] + 128u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                            const float* fp = reinterpret_cast<const float*>(
                                                ubo_ring_.MappedBase() + (c.cbuf_gpu_va[sl] - ubo_ring_.GpuBase()));
                                            const uint32_t* up = reinterpret_cast<const uint32_t*>(fp);
                                            for (uint32_t fi = 0; fi < 32u && (fi * 4u + 16u) <= c.cbuf_size[sl]; fi += 4u) {
                                                platform::Log("gpu_scan:     CS[%u] cb%u[+0x%02x]=(%.4f, %.4f, %.4f, %.4f) hex=(%08x,%08x,%08x,%08x)",
                                                              sc.index, sl, fi * 4u, fp[fi], fp[fi + 1], fp[fi + 2], fp[fi + 3],
                                                              up[fi], up[fi + 1], up[fi + 2], up[fi + 3]);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (!sc.is_compute && sc.index < fst.num_passes) {
                            const auto& pb = fst.passes[sc.index];
                            platform::Log("gpu_scan:   PASS[%u] draws=%u clr=%d(%.2f,%.2f,%.2f,%.2f) dclr=%d sclr=%d(%u) self=%d rt_cnt=%u rt_d=%u rt_vol=%d rt_fmt0=0x%02x zeta=0x%llx",
                                          sc.index, pb.draw_count, pb.clear_on_load ? 1 : 0,
                                          pb.clear_color[0], pb.clear_color[1], pb.clear_color[2], pb.clear_color[3],
                                          pb.clear_depth_on_load ? 1 : 0, pb.clear_stencil_on_load ? 1 : 0,
                                          pb.clear_stencil,
                                          (pb.self_sample_rt || pb.self_sample_rt_mask != 0u) ? 1 : 0,
                                          pb.rt_count, pb.rt_depth, pb.rt_is_volume ? 1 : 0, pb.rt_fmts[0],
                                          static_cast<unsigned long long>(pb.zeta_va));
                            const uint32_t max_d = pb.draw_count < 4u ? pb.draw_count : 4u;
                            for (uint32_t dd = 0; dd < max_d && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                                const uint32_t di = pb.first_draw + dd;
                                const auto& d = fst.draws[di];
                                const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                const DrawResources* dr = (fst.draw_res && di < fst.draw_res->size()) ? &(*fst.draw_res)[di] : nullptr;
                                const DrawRenderState* dst = dr ? &dr->State() : nullptr;
                                platform::Log("gpu_scan:     draw[%u] vs=0x%llx fs=0x%llx flg=0x%x blend0=0x%x cmask=0x%x st=0x%x sref=%u/%u scmp=%02x/%02x swr=%02x/%02x verts=%u nb=%zu vp=(%.0f,%.0f,%.0f,%.0f,%d) sc=(%d,%d,%u,%u,%d)",
                                              dd, static_cast<unsigned long long>(d.vs_gpu_va),
                                              static_cast<unsigned long long>(d.fs_gpu_va),
                                              d.draw_flags, dst ? dst->rt_blend[0] : 0u, dst ? dst->color_mask_packed : 0u,
                                              dst ? dst->stencil_state : 0u,
                                              dst ? dst->stencil_front_ref : 0u, dst ? dst->stencil_back_ref : 0u,
                                              dst ? dst->stencil_front_cmp_mask : 0u, dst ? dst->stencil_back_cmp_mask : 0u,
                                              dst ? dst->stencil_front_write_mask : 0u, dst ? dst->stencil_back_write_mask : 0u,
                                              d.vertex_count, cp ? cp->bindings.size() : 0u,
                                              dst ? dst->vp_x : 0.0f, dst ? dst->vp_y : 0.0f,
                                              dst ? dst->vp_w : 0.0f, dst ? dst->vp_h : 0.0f,
                                              (dst && dst->has_viewport) ? 1 : 0,
                                              dst ? dst->sc_x : 0, dst ? dst->sc_y : 0,
                                              dst ? dst->sc_w : 0u, dst ? dst->sc_h : 0u,
                                              (dst && dst->has_scissor) ? 1 : 0);
                                if (cp && dr && (dd == 0u || d.fs_gpu_va == 0x14a521900ull || sc.surface_va == 0x811e4ff000ull || sc.surface_va == 0x811d7dc000ull)) {
                                    for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                        const auto& b = cp->bindings[bi];
                                        if (b.type == 0u) {
                                            if ((dd == 0u && (d.fs_gpu_va == 0x14741a200ull || d.fs_gpu_va == 0x14739d400ull ||
                                                              d.fs_gpu_va == 0x1473a7c00ull || d.fs_gpu_va == 0x147431900ull ||
                                                              d.fs_gpu_va == 0x147465300ull)) ||
                                                (d.fs_gpu_va == 0x14a521900ull)) {
                                                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                                                const uint64_t uva = (b.cbuf_index < 18u) ? dr->CbufGpuVa(st_idx, b.cbuf_index) : 0ull;
                                                const uint64_t gva = (b.cbuf_index < 18u) ? dr->GuestCbufVa(st_idx, b.cbuf_index) : 0ull;
                                                const uint32_t usz = (b.cbuf_index < 18u) ? dr->CbufSize(st_idx, b.cbuf_index) : 0u;
                                                if (uva >= ubo_ring_.GpuBase() && uva + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                                    const float* fp = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva - ubo_ring_.GpuBase()));
                                                    platform::Log("gpu_scan:       b[%zu] UBO_HDR st=%u cb=%u gva=0x%llx sz=%u",
                                                                  bi, st_idx, b.cbuf_index, static_cast<unsigned long long>(gva), usz);
                                                    const bool dump_c9 = (d.fs_gpu_va == 0x14a521900ull && st_idx == 1u && b.cbuf_index == 9u);
                                                    const uint32_t nfloats = (usz / 4u < 48u) ? (usz / 4u) : 48u;
                                                    if (d.fs_gpu_va != 0x14a521900ull || (st_idx == 1u && (b.cbuf_index == 9u || b.cbuf_index == 13u))) {
                                                        for (uint32_t fi = 0; fi + 3u < nfloats; fi += 4u) {
                                                            platform::Log("gpu_scan:       b[%zu] UBO st=%u cb=%u[+0x%02x]=(%.4f, %.4f, %.4f, %.4f)",
                                                                          bi, st_idx, b.cbuf_index, fi * 4u, fp[fi], fp[fi + 1], fp[fi + 2], fp[fi + 3]);
                                                        }
                                                    }
                                                    if (dump_c9) {
                                                        const uint32_t offs[] = {0x1a0u, 0x260u, 0x270u, 0x280u, 0x2a0u, 0x2b0u, 0x430u, 0x440u, 0x450u, 0x460u, 0x470u, 0x3e80u, 0x3e90u, 0x3ea0u, 0x3eb0u, 0x3ec0u, 0x3ed0u, 0x3ee0u, 0x3ef0u, 0x3f10u, 0xa530u, 0xa570u, 0xa590u};
                                                        for (uint32_t ob : offs) {
                                                            if (ob + 16u <= usz) {
                                                                const float* p4 = fp + (ob / 4u);
                                                                platform::Log("gpu_scan:       b[%zu] UBO st=1 cb=9[+0x%x]=(%.4f, %.4f, %.4f, %.4f)",
                                                                              bi, ob, p4[0], p4[1], p4[2], p4[3]);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            continue;
                                        }
                                        uint32_t dbs_cnt = 0u;
                                        const DrawBoundSlot* db_s = DrawBoundsFor(di, &dbs_cnt);
                                        const bool ok_bi = (db_s != nullptr && bi < dbs_cnt);
                                        const auto* t = (ok_bi && b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db_s[bi].a)) : nullptr;
                                        const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                                        platform::Log("gpu_scan:       b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,img=0x%llx,view=0x%llx,vk=0x%llx,fb=%d) samp=0x%llx ssbo=0x%llx(%u)",
                                                      bi, b.type, b.stage_mask, b.cbuf_index, b.cbuf_offset,
                                                      t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                      t ? t->width : 0u, t ? t->height : 0u,
                                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->image)) : 0ull,
                                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->view)) : 0ull,
                                                      t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                      (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                      (ok_bi && b.type == 2u) ? static_cast<unsigned long long>(db_s[bi].b) : 0ull,
                                                      (ok_bi && is_buf) ? static_cast<unsigned long long>(db_s[bi].a) : 0ull,
                                                      (ok_bi && is_buf) ? static_cast<uint32_t>(db_s[bi].b) : 0u);
                                    }
                                }
                            }
                            if ((pb.draw_count >= 200u && sc.surface_va == 0x8110901000ull) ||
                                (nan_c > 0u && pb.draw_count >= 10u && sc.sub_idx == 0u)) {
                                struct FsStat {
                                    uint64_t fs, vs, t0_va, t0_vk;
                                    uint32_t cnt, verts, pid, fb_cnt, t0_w, t0_h, nb, first_di;
                                };
                                std::vector<FsStat> fstats;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& d = fst.draws[di];
                                    const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                    const DrawResources* dr = (fst.draw_res && di < fst.draw_res->size()) ? &(*fst.draw_res)[di] : nullptr;
                                    size_t fi = fstats.size();
                                    for (size_t k = 0; k < fstats.size(); ++k) {
                                        if (fstats[k].fs == d.fs_gpu_va) { fi = k; break; }
                                    }
                                    if (fi == fstats.size()) {
                                        FsStat s{};
                                        s.fs = d.fs_gpu_va; s.vs = d.vs_gpu_va; s.pid = d.pipeline_id;
                                        s.nb = cp ? static_cast<uint32_t>(cp->bindings.size()) : 0u;
                                        s.first_di = di;
                                        if (cp && dr) {
                                            uint32_t fs_cnt = 0u;
                                            const DrawBoundSlot* fs_db = DrawBoundsFor(di, &fs_cnt);
                                            for (size_t bi = 0; fs_db && bi < cp->bindings.size() && bi < 48u && bi < fs_cnt; ++bi) {
                                                if (cp->bindings[bi].type != 2u) continue;
                                                const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(fs_db[bi].a));
                                                if (!t || t == fallback_tex_ || t->view == VK_NULL_HANDLE) ++s.fb_cnt;
                                                else if (s.t0_va == 0 && cp->bindings[bi].stage_mask == 2u) {
                                                    s.t0_va = t->gpu_va; s.t0_vk = t->view_key;
                                                    s.t0_w = t->width; s.t0_h = t->height;
                                                }
                                            }
                                        }
                                        fstats.push_back(s);
                                    }
                                    ++fstats[fi].cnt;
                                    fstats[fi].verts += d.vertex_count;
                                }
                                std::sort(fstats.begin(), fstats.end(), [](const FsStat& a, const FsStat& b) {
                                    return a.verts > b.verts;
                                });
                                platform::Log("gpu_scan:   PASS[%u] UNIQUE_FS count=%zu (total draws=%u) [top by verts]", sc.index, fstats.size(), pb.draw_count);
                                uint32_t p93_pid0 = 0, p93_mesh = 0, p93_blend = 0;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    if (fst.draws[di].pipeline_id == 0) ++p93_pid0;
                                    if ((fst.draws[di].draw_flags & 8u) != 0) ++p93_blend;
                                    if (fst.draw_res && di < fst.draw_res->size() && (*fst.draw_res)[di].is_mesh_draw) ++p93_mesh;
                                }
                                platform::Log("gpu_scan:   PASS[%u] STATS pid0=%u mesh=%u blend=%u", sc.index, p93_pid0, p93_mesh, p93_blend);
                                // Log near-camera foreground draws (cb6 world translation diagnostic)
                                uint32_t near_logged = 0;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size() && near_logged < 45u; ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& nd = fst.draws[di];
                                    const DrawResources* ndr = (fst.draw_res && di < fst.draw_res->size()) ? &(*fst.draw_res)[di] : nullptr;
                                    if (!ndr || nd.vertex_count < 36u) continue;
                                    const uint64_t uva6 = ndr->CbufGpuVa(0u, 6u);
                                    if (uva6 >= ubo_ring_.GpuBase() && uva6 + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                        const float* m = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva6 - ubo_ring_.GpuBase()));
                                        // Row-major 3x4 (m[3], m[7], m[11]) or col-major (m[12], m[13], m[14])
                                        float wx = m[3], wy = m[7], wz = m[11];
                                        if (std::fabs(m[12] + 4408.0f) < 60.0f && std::fabs(m[13] - 355.0f) < 30.0f) {
                                            wx = m[12]; wy = m[13]; wz = m[14];
                                        }
                                        const float dx = wx + 4408.0f, dy = wy - 355.0f, dz = wz - 1583.0f;
                                        if (dx * dx + dy * dy + dz * dz < 900.0f) {
                                            const auto* ncp = pipe_cache_.FindById(nd.pipeline_id);
                                            uint64_t nt0 = 0, nt0vk = 0, nt1 = 0, nt1vk = 0;
                                            if (ncp) {
                                                uint32_t nr_cnt = 0u;
                                                const DrawBoundSlot* nr_db = DrawBoundsFor(di, &nr_cnt);
                                                for (size_t bi = 0; nr_db && bi < ncp->bindings.size() && bi < 48u && bi < nr_cnt; ++bi) {
                                                    if (ncp->bindings[bi].type == 2u && ncp->bindings[bi].stage_mask == 2u) {
                                                        if (const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(nr_db[bi].a))) {
                                                            if (nt0 == 0) { nt0 = t->gpu_va; nt0vk = t->view_key; }
                                                            else if (nt1 == 0) { nt1 = t->gpu_va; nt1vk = t->view_key; break; }
                                                        }
                                                    }
                                                }
                                            }
                                            platform::Log("gpu_scan:     NEAR d[%u] xyz=(%.1f,%.1f,%.1f) vs=0x%llx fs=0x%llx v=%u flg=0x%x vbm=0x%x t0=0x%llx(vk=0x%llx) t1=0x%llx(vk=0x%llx)",
                                                          dd, wx, wy, wz,
                                                          static_cast<unsigned long long>(nd.vs_gpu_va),
                                                          static_cast<unsigned long long>(nd.fs_gpu_va),
                                                          nd.vertex_count, nd.draw_flags, ndr->vb_valid_mask,
                                                          static_cast<unsigned long long>(nt0), static_cast<unsigned long long>(nt0vk),
                                                          static_cast<unsigned long long>(nt1), static_cast<unsigned long long>(nt1vk));
                                            ++near_logged;
                                        }
                                    }
                                }
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& bd = fst.draws[di];
                                    const DrawResources* bdr = (fst.draw_res && di < fst.draw_res->size()) ? &(*fst.draw_res)[di] : nullptr;
                                    const DrawRenderState* bst = bdr ? &bdr->State() : nullptr;
                                    if ((bd.draw_flags & 8u) != 0u || (bst && bst->color_mask_packed != 0xFFFFFFFFu && bst->color_mask_packed != 0u)) {
                                        const auto* bcp = pipe_cache_.FindById(bd.pipeline_id);
                                        uint64_t bt0 = 0, bt0vk = 0;
                                        if (bcp && bdr) {
                                            uint32_t bl_cnt = 0u;
                                            const DrawBoundSlot* bl_db = DrawBoundsFor(di, &bl_cnt);
                                            for (size_t bi = 0; bl_db && bi < bcp->bindings.size() && bi < 48u && bi < bl_cnt; ++bi) {
                                                if (bcp->bindings[bi].type == 2u && bcp->bindings[bi].stage_mask == 2u) {
                                                    if (const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bl_db[bi].a))) {
                                                        bt0 = t->gpu_va; bt0vk = t->view_key; break;
                                                    }
                                                }
                                            }
                                        }
                                        platform::Log("gpu_scan:     BLEND/MASK d[%u] fs=0x%llx vs=0x%llx verts=%u flg=0x%x bl=0x%x cm=0x%x t0=0x%llx(vk=0x%llx)",
                                                      dd, static_cast<unsigned long long>(bd.fs_gpu_va),
                                                      static_cast<unsigned long long>(bd.vs_gpu_va),
                                                      bd.vertex_count, bd.draw_flags,
                                                      bst ? bst->rt_blend[0] : 0u, bst ? bst->color_mask_packed : 0u,
                                                      static_cast<unsigned long long>(bt0), static_cast<unsigned long long>(bt0vk));
                                    }
                                }
                                uint32_t dumped_148 = 0, dumped_147 = 0;
                                for (size_t k = 0; k < fstats.size(); ++k) {
                                    const auto& s = fstats[k];
                                    const auto& d_fs = fst.draws[s.first_di];
                                    const DrawResources* dr_fs = (fst.draw_res && s.first_di < fst.draw_res->size()) ? &(*fst.draw_res)[s.first_di] : nullptr;
                                    // Also surface any unusual FS (non-sRGB t0, unusual swizzle, non-1 vb_mask, or fallback tex)
                                    const bool t0_nonsrgb = (s.t0_vk != 0 && ((s.t0_vk >> 10) & 1ull) == 0ull);
                                    const bool unusual_swiz = (s.t0_vk != 0 && (((s.t0_vk >> 16) & 0xFFFull) != 0xb1aull && ((s.t0_vk >> 16) & 0xFFFull) != 0xf1aull && ((s.t0_vk >> 16) & 0xFFFull) != 0xe1aull));
                                    const bool unusual_vb = (dr_fs && dr_fs->vb_valid_mask != 1u);
                                    if (k >= 60u && s.fb_cnt == 0u && !t0_nonsrgb && !unusual_swiz && !unusual_vb) continue;
                                    platform::Log("gpu_scan:     FS[%zu] fs=0x%llx vs=0x%llx draws=%u verts=%u pid=%u nb=%u fb=%u flg=0x%x bl=0x%x vbm=0x%x t0=0x%llx(%ux%u,vk=0x%llx)",
                                                  k, static_cast<unsigned long long>(s.fs), static_cast<unsigned long long>(s.vs),
                                                  s.cnt, s.verts, s.pid, s.nb, s.fb_cnt,
                                                  d_fs.draw_flags, dr_fs ? dr_fs->State().rt_blend[0] : 0u,
                                                  dr_fs ? dr_fs->vb_valid_mask : 0u,
                                                  static_cast<unsigned long long>(s.t0_va), s.t0_w, s.t0_h,
                                                  static_cast<unsigned long long>(s.t0_vk));
                                    const bool want_148 = (s.fs >= 0x148000000ull && s.fs < 0x149000000ull && dumped_148 < 2u);
                                    const bool want_147 = (s.fs >= 0x147000000ull && s.fs < 0x148000000ull && dumped_147 < 2u);
                                    if (want_148 || want_147) {
                                        if (want_148) ++dumped_148;
                                        if (want_147) ++dumped_147;
                                        const auto& d = fst.draws[s.first_di];
                                        const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                        const DrawResources* dr = (fst.draw_res && s.first_di < fst.draw_res->size()) ? &(*fst.draw_res)[s.first_di] : nullptr;
                                        if (cp && dr) {
                                            const auto& dst = dr->State();
                                            platform::Log("gpu_scan:       COURSE_DRAW flg=0x%x blend0=0x%x cmask=0x%x st=0x%x vb_mask=0x%x strides=(%u,%u,%u,%u,%u,%u,%u,%u)",
                                                          d.draw_flags, dst.rt_blend[0], dst.color_mask_packed, dst.stencil_state, dr->vb_valid_mask,
                                                          dst.vb_stride[0], dst.vb_stride[1], dst.vb_stride[2], dst.vb_stride[3],
                                                          dst.vb_stride[4], dst.vb_stride[5], dst.vb_stride[6], dst.vb_stride[7]);
                                            platform::Log("gpu_scan:       COURSE_VATTR %08x %08x %08x %08x %08x %08x %08x %08x | %08x %08x %08x %08x %08x %08x %08x %08x",
                                                          dst.vtx_attrib_regs[0], dst.vtx_attrib_regs[1], dst.vtx_attrib_regs[2], dst.vtx_attrib_regs[3],
                                                          dst.vtx_attrib_regs[4], dst.vtx_attrib_regs[5], dst.vtx_attrib_regs[6], dst.vtx_attrib_regs[7],
                                                          dst.vtx_attrib_regs[8], dst.vtx_attrib_regs[9], dst.vtx_attrib_regs[10], dst.vtx_attrib_regs[11],
                                                          dst.vtx_attrib_regs[12], dst.vtx_attrib_regs[13], dst.vtx_attrib_regs[14], dst.vtx_attrib_regs[15]);
                                            for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                                const auto& b = cp->bindings[bi];
                                                if (b.type == 0u) continue;
                                                uint32_t dbc_cnt = 0u;
                                                const DrawBoundSlot* db_c = DrawBoundsFor(s.first_di, &dbc_cnt);
                                                const bool ok_bi = (db_c != nullptr && bi < dbc_cnt);
                                                const auto* t = (ok_bi && b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db_c[bi].a)) : nullptr;
                                                const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                                                platform::Log("gpu_scan:       b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,vk=0x%llx,fb=%d) samp=%d ssbo=0x%llx(%u)",
                                                              bi, b.type, b.stage_mask, b.cbuf_index, b.cbuf_offset,
                                                              t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                              t ? t->width : 0u, t ? t->height : 0u,
                                                              t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                              (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                              (ok_bi && b.type == 2u && db_c[bi].b != 0) ? 1 : 0,
                                                              (ok_bi && is_buf) ? static_cast<unsigned long long>(db_c[bi].a) : 0ull,
                                                              (ok_bi && is_buf) ? static_cast<uint32_t>(db_c[bi].b) : 0u);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (uint32_t pi = 0; pi < fst.num_passes; ++pi) {
                const auto& pb = fst.passes[pi];
                if (!pb.HasAnyColorRt() && pb.zeta_va != 0) {
                    uint64_t vs0 = 0, fs0 = 0;
                    uint32_t pid0 = 0, flg0 = 0, pid0_cnt = 0;
                    if (pb.draw_count > 0 && pb.first_draw < fst.draws.size()) {
                        vs0 = fst.draws[pb.first_draw].vs_gpu_va;
                        fs0 = fst.draws[pb.first_draw].fs_gpu_va;
                        pid0 = fst.draws[pb.first_draw].pipeline_id;
                        flg0 = fst.draws[pb.first_draw].draw_flags;
                        for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                            if (fst.draws[pb.first_draw + dd].pipeline_id == 0) ++pid0_cnt;
                        }
                    }
                    platform::Log("gpu_scan:   DEPTH_ONLY PASS[%u] zeta=0x%llx %ux%u layer=%u/%u draws=%u dclr=%d(%.2f) sclr=%d vs0=0x%llx fs0=0x%llx pid0=%u flg0=0x%x pid0_cnt=%u",
                                  pi, static_cast<unsigned long long>(pb.zeta_va), pb.zeta_width, pb.zeta_height,
                                  pb.zeta_layer, pb.zeta_layers, pb.draw_count,
                                  pb.clear_depth_on_load ? 1 : 0, pb.clear_depth, pb.clear_stencil_on_load ? 1 : 0,
                                  static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0),
                                  pid0, flg0, pid0_cnt);
                }
            }
            uint32_t mip_copies = 0;
            for (uint32_t p = 0; p < fst.num_passes; ++p)
                for (uint8_t id : mip_targets_[p]) mip_copies += id != 0;
            platform::Log("gpu_scan: === SUMMARY nan_producers=%u inf_producers=%u mip_feedback=%u ===",
                          nan_producers, inf_producers, mip_copies);
            if (fst.live_pass_dump && dbg_state_) {
                dbg_state_->DeliverPassDumpDone();
                fst.pass_dump_delivered = true;
            }
        }
        if (!fst.pass_probes.empty()) {
            auto f16_to_f32 = [](uint16_t h) -> float {
                const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits = 0;
                if (exp == 0u) {
                    if (mant == 0u) bits = sign;
                    else {
                        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                        return sign ? -v : v;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            const uint8_t* rb = readback_buf_.MappedBase();
            for (const auto& pr : fst.pass_probes) {
                if (pr.z_slice == 999u) {
                    float d0 = 0.0f, d1 = 0.0f;
                    std::memcpy(&d0, rb + pr.buf_off, 4);
                    std::memcpy(&d1, rb + pr.buf_off + 16u, 4);
                    platform::Log("gpu_dbg: PROBE f%llu DEPTH[%u] zeta=0x%llx %ux%u IN=%.6f OUT=%.6f",
                                  static_cast<unsigned long long>(wsi_frames_presented_), pr.pass_idx,
                                  static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h, d0, d1);
                    continue;
                }
                if (pr.z_slice == 998u) {
                    const uint8_t* p0 = rb + pr.buf_off;
                    const uint8_t* p1 = rb + pr.buf_off + 16u;
                    platform::Log("gpu_dbg: PROBE f%llu PASS[%u] srgb rt=0x%llx %ux%u IN=(%.3f,%.3f,%.3f,%.3f) OUT=(%.3f,%.3f,%.3f,%.3f)",
                                  static_cast<unsigned long long>(wsi_frames_presented_), pr.pass_idx,
                                  static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h,
                                  p0[0] / 255.0f, p0[1] / 255.0f, p0[2] / 255.0f, p0[3] / 255.0f,
                                  p1[0] / 255.0f, p1[1] / 255.0f, p1[2] / 255.0f, p1[3] / 255.0f);
                    continue;
                }
                uint16_t p0[4]{}, p1[4]{};
                std::memcpy(p0, rb + pr.buf_off, 8);
                std::memcpy(p1, rb + pr.buf_off + 16u, 8);
                platform::Log("gpu_dbg: PROBE f%llu %s[%u] z=%u rt=0x%llx %ux%u IN=(%.3f,%.3f,%.3f,%.3f) OUT=(%.3f,%.3f,%.3f,%.3f)",
                              static_cast<unsigned long long>(wsi_frames_presented_),
                              pr.is_vol ? "VOL" : "PASS", pr.pass_idx, pr.z_slice,
                              static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h,
                              f16_to_f32(p0[0]), f16_to_f32(p0[1]), f16_to_f32(p0[2]), f16_to_f32(p0[3]),
                              f16_to_f32(p1[0]), f16_to_f32(p1[1]), f16_to_f32(p1[2]), f16_to_f32(p1[3]));
            }
        }
        const auto* px = reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase());
        uint32_t ox0 = 0u, oy0 = 0u, ox1 = 0u, oy1 = 0u;
        bool has_overlay_rect = false;
#ifndef MARIACHII_HOST_BUILD
        if (perf_overlay_ && perf_overlay_->IsVisible()) {
            has_overlay_rect = perf_overlay_->LastScreenRect(&ox0, &oy0, &ox1, &oy1);
            if (has_overlay_rect) {
                ox0 = (ox0 > 16u) ? (ox0 - 16u) : 0u;
                oy0 = (oy0 > 16u) ? (oy0 - 16u) : 0u;
                ox1 = (ox1 + 16u < kRtWidth) ? (ox1 + 16u) : kRtWidth;
                oy1 = (oy1 + 16u < kRtHeight) ? (oy1 + 16u) : kRtHeight;
            }
        }
#endif
        uint32_t non_black = 0;
        uint32_t game_non_black = 0;
        uint32_t first_nb_x = 0, first_nb_y = 0, first_nb_val = 0;
        for (uint32_t y = 0; y < kRtHeight; ++y) {
            const bool in_ov_y = has_overlay_rect && (y >= oy0 && y < oy1);
            for (uint32_t x = 0; x < kRtWidth; ++x) {
                const uint32_t v = px[static_cast<size_t>(y) * kRtWidth + x];
                if ((v & 0xFFu) >= 8u || ((v >> 8) & 0xFFu) >= 8u || ((v >> 16) & 0xFFu) >= 8u) {
                    const bool in_ov = in_ov_y && (x >= ox0 && x < ox1);
                    if (!in_ov) {
                        if (game_non_black == 0) {
                            first_nb_x = x;
                            first_nb_y = y;
                            first_nb_val = v;
                        }
                        ++game_non_black;
                    } else if (non_black == 0 && game_non_black == 0) {
                        first_nb_x = x;
                        first_nb_y = y;
                        first_nb_val = v;
                    }
                    ++non_black;
                }
            }
        }
        const uint32_t center = px[static_cast<size_t>(kRtHeight / 2) * kRtWidth + (kRtWidth / 2)];
        platform::Log("gpu_dbg: PIXEL_VERIFY frame=%llu rt_image %ux%u non_black=%u/%u game_non_black=%u center=0x%08x first_nb=(%u,%u)=0x%08x",
                      static_cast<unsigned long long>(wsi_frames_presented_), kRtWidth, kRtHeight,
                      non_black, kRtWidth * kRtHeight, game_non_black, center,
                      first_nb_x, first_nb_y, first_nb_val);
        if (fst.live_shot_scale != 0u && dbg_state_) {
            const uint32_t sc = (fst.live_shot_scale >= 1u && fst.live_shot_scale <= 3u) ? fst.live_shot_scale : 2u;
            const uint32_t sw = kRtWidth / sc;
            const uint32_t sh = kRtHeight / sc;
            char hdr[48];
            const int hn = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", sw, sh);
            std::vector<uint8_t> ppm;
            if (hn > 0) {
                ppm.resize(static_cast<size_t>(hn) + static_cast<size_t>(sw) * sh * 3u);
                std::memcpy(ppm.data(), hdr, static_cast<size_t>(hn));
                uint8_t* dst = ppm.data() + hn;
                const bool is_bgra = (rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB);
                for (uint32_t y = 0; y < sh; ++y) {
                    const uint32_t* srow = px + static_cast<size_t>(y * sc) * kRtWidth;
                    for (uint32_t x = 0; x < sw; ++x) {
                        const uint32_t v = srow[x * sc];
                        const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
                        const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
                        const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
                        *dst++ = is_bgra ? c2 : c0;
                        *dst++ = c1;
                        *dst++ = is_bgra ? c0 : c2;
                    }
                }
            }
            dbg_state_->DeliverScreenshot(fst.shot_request, wsi_frames_presented_, std::move(ppm));
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (fst.do_file_shot) {
            ++fst.s_shot_seq;
            char path[128];
            std::snprintf(path, sizeof(path), "/data/mariachii/shot_%04u_f%llu.ppm",
                          fst.s_shot_seq, static_cast<unsigned long long>(wsi_frames_presented_));
            if (FILE* f = std::fopen(path, "wb")) {
                const uint32_t sw = kRtWidth / 3u;  // 640x360 crisp 1-FPS capture
                const uint32_t sh = kRtHeight / 3u;
                std::fprintf(f, "P6\n%u %u\n255\n", sw, sh);
                const bool is_bgra = (rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB);
                std::vector<uint8_t> row(sw * 3u);
                for (uint32_t y = 0; y < sh; ++y) {
                    for (uint32_t x = 0; x < sw; ++x) {
                        const uint32_t v = px[static_cast<size_t>(y * 3u) * kRtWidth + (x * 3u)];
                        const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
                        const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
                        const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
                        row[x * 3u + 0u] = is_bgra ? c2 : c0;
                        row[x * 3u + 1u] = c1;
                        row[x * 3u + 2u] = is_bgra ? c0 : c2;
                    }
                    std::fwrite(row.data(), 1, row.size(), f);
                }
                std::fclose(f);
                platform::Log("gpu_dbg: saved %s (%ux%u)", path, sw, sh);
            }
        }
#endif
    }
    if (fst.live_pass_dump && dbg_state_ && !fst.pass_dump_delivered) {
        platform::Log("gpu_scan: === nothing to scan this frame (ok=%d passes=%u scans=%zu) ===",
                      ok ? 1 : 0, fst.num_passes, fst.full_scans.size());
        dbg_state_->DeliverPassDumpDone();
    }
    if (fst.live_cs_info_va != 0 && dbg_state_) {
        std::string txt;
        char line[256];
        auto hex_words = [&](const uint8_t* p, uint32_t bytes) {
            for (uint32_t w = 0; w + 4u <= bytes && w < 256u; w += 4u) {
                uint32_t v;
                std::memcpy(&v, p + w, 4);
                std::snprintf(line, sizeof(line), " %08x", v);
                txt.append(line);
            }
            txt.append("\n");
        };
        for (size_t ci = 0; fst.computes && ci < fst.computes->size(); ++ci) {
            const auto& c = (*fst.computes)[ci];
            const auto* cp = (c.code_va == fst.live_cs_info_va) ? pipe_cache_.FindById(c.pipeline_id) : nullptr;
            if (cp == nullptr) continue;
            std::snprintf(line, sizeof(line), "CS[%zu] cs=0x%llx grid=%ux%ux%u block=%ux%ux%u before_p=%u nb=%zu\n", ci,
                          static_cast<unsigned long long>(c.code_va), c.grid[0], c.grid[1], c.grid[2],
                          c.block[0], c.block[1], c.block[2], c.before_pass_index, cp->bindings.size());
            txt.append(line);
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const auto& b = cp->bindings[bi];
                if (b.type == 1u) {
                    // The binding may alias the middle of a larger entry (table pointers into one pool).
                    const PersistentSsboEntry* hit = nullptr;
                    uint64_t rel = 0;
                    for (const auto& se : ssbo_entries_) {
                        for (uint32_t h = 0; h < 2u && hit == nullptr; ++h) {
                            if (se.host_va[h] != 0 && c.bound_ssbo_va[bi] >= se.host_va[h] &&
                                c.bound_ssbo_va[bi] < se.host_va[h] + se.size) {
                                hit = &se;
                                rel = c.bound_ssbo_va[bi] - se.host_va[h];
                            }
                        }
                        if (hit != nullptr) break;
                    }
                    std::snprintf(line, sizeof(line), "  b[%zu] ssbo wr=%d cb=%u off=0x%x ind=0x%x gva=0x%llx size=%u:", bi,
                                  b.is_written ? 1 : 0, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
                                  static_cast<unsigned long long>(hit ? hit->guest_va + rel : 0ull), c.bound_ssbo_sz[bi]);
                    txt.append(line);
                    if (hit != nullptr) hex_words(ssbo_pool_.MappedBase() + hit->host_off[0] + rel, static_cast<uint32_t>(hit->size - rel));
                    else txt.append(" (unknown entry)\n");
                } else if (c.bound_tex[bi] != nullptr) {
                    const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                    std::snprintf(line, sizeof(line), "  b[%zu] tex type=%u gva=0x%llx %ux%u rt=%d vol=%d\n", bi, b.type,
                                  static_cast<unsigned long long>(t->gpu_va), t->width, t->height,
                                  c.bound_rt_slot[bi], c.bound_vol_slot[bi]);
                    txt.append(line);
                }
            }
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint64_t va = c.cbuf_gpu_va[k];
                if ((c.cbuf_mask & (1u << k)) == 0u || va < ubo_ring_.GpuBase() ||
                    va - ubo_ring_.GpuBase() + c.cbuf_size[k] > ubo_ring_.Capacity()) continue;
                std::snprintf(line, sizeof(line), "  cb[%u] size=%u:", k, c.cbuf_size[k]);
                txt.append(line);
                hex_words(ubo_ring_.MappedBase() + (va - ubo_ring_.GpuBase()), c.cbuf_size[k]);
            }
            break;
        }
        if (txt.empty()) txt = "no dispatch with that shader this frame\n";
        dbg_state_->DeliverPassDraws(std::move(txt));
    }
    if (fst.live_pass_draws >= 0 && dbg_state_) {
        std::string txt;
        char line[384];
        const uint32_t pi = static_cast<uint32_t>(fst.live_pass_draws);
        if (pi >= fst.num_passes) {
            std::snprintf(line, sizeof(line), "pass %u out of range (num_passes=%u)\n", pi, fst.num_passes);
            txt.append(line);
        } else {
            const auto& pb = fst.passes[pi];
            std::snprintf(line, sizeof(line),
                          "PASS[%u] f%llu rt0=0x%llx(%ux%u,cnt=%u) zeta=0x%llx draws=%u first=%u clr=%d dclr=%d\n",
                          pi, static_cast<unsigned long long>(wsi_frames_presented_),
                          static_cast<unsigned long long>(pb.rt_vas[0] ? pb.rt_vas[0] : pb.rt_va),
                          pb.width, pb.height, pb.rt_count,
                          static_cast<unsigned long long>(pb.zeta_va), pb.draw_count, pb.first_draw,
                          pb.clear_on_load ? 1 : 0, pb.clear_depth_on_load ? 1 : 0);
            txt.append(line);
            struct Grp {
                uint64_t vs, fs;
                uint32_t pid, cnt, ind_cnt, ind_nz_cnt, vb0_null, ib_null, ind_null;
                uint32_t flg, blend0, vbm, hle_bv, hle_bi, first_vcnt;
                uint64_t first_vb0, first_ib, first_ind;
                uint32_t ind_w[5];
                bool ind_in_ssbo, ib_in_ssbo;
            };
            std::vector<Grp> grps;
            for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < fst.draws.size(); ++dd) {
                const uint32_t di = pb.first_draw + dd;
                const auto& d = fst.draws[di];
                const DrawResources* dr = (fst.draw_res && di < fst.draw_res->size()) ? &(*fst.draw_res)[di] : nullptr;
                const bool is_ind = (dr && dr->indirect_gpu_va != 0);
                size_t gi = grps.size();
                for (size_t k = 0; k < grps.size(); ++k) {
                    if (grps[k].vs == d.vs_gpu_va && grps[k].fs == d.fs_gpu_va &&
                        grps[k].pid == d.pipeline_id && (grps[k].ind_cnt > 0) == is_ind) {
                        gi = k;
                        break;
                    }
                }
                if (gi == grps.size()) {
                    Grp g{};
                    g.vs = d.vs_gpu_va; g.fs = d.fs_gpu_va; g.pid = d.pipeline_id;
                    g.flg = d.draw_flags; g.first_vcnt = d.vertex_count;
                    g.blend0 = dr ? dr->State().rt_blend[0] : 0u;
                    g.vbm = dr ? dr->vb_valid_mask : 0u;
                    g.hle_bv = dr ? dr->hle_bv_off : UINT32_MAX;
                    g.hle_bi = dr ? dr->hle_bi_off : UINT32_MAX;
                    g.first_vb0 = dr ? dr->host_vb_off[0] : UINT64_MAX;
                    g.first_ib = dr ? dr->host_ib_off : UINT64_MAX;
                    g.first_ind = dr ? dr->host_indirect_off : UINT64_MAX;
                    g.ind_in_ssbo = dr ? dr->indirect_in_ssbo : false;
                    g.ib_in_ssbo = dr ? dr->ib_in_ssbo : false;
                    grps.push_back(g);
                }
                auto& g = grps[gi];
                ++g.cnt;
                if (dr) {
                    if (dr->vb_valid_mask != 0 && dr->host_vb_off[0] == UINT64_MAX) ++g.vb0_null;
                    if (dr->indexed && dr->host_ib_off == UINT64_MAX) ++g.ib_null;
                    if (is_ind) {
                        ++g.ind_cnt;
                        if (dr->host_indirect_off == UINT64_MAX) {
                            ++g.ind_null;
                        } else {
                            uint32_t iw[5]{};
                            const uint8_t* base = dr->indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                            const size_t cap = dr->indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                            if (base && dr->host_indirect_off + 20u <= cap) {
                                std::memcpy(iw, base + dr->host_indirect_off, 20u);
                                const bool ind_nz = dr->is_mesh_draw ? (iw[0] > 0u) : (iw[0] > 0u && iw[1] > 0u);
                                if (ind_nz) {
                                    ++g.ind_nz_cnt;
                                    if (g.ind_w[0] == 0u) std::memcpy(g.ind_w, iw, sizeof(iw));
                                }
                            }
                        }
                    }
                }
            }
            std::sort(grps.begin(), grps.end(), [](const Grp& a, const Grp& b) { return a.cnt > b.cnt; });
            for (size_t k = 0; k < grps.size() && k < 40u; ++k) {
                const auto& g = grps[k];
                std::snprintf(
                    line, sizeof(line),
                    "  [%zu] vs=0x%llx fs=0x%llx pid=%u cnt=%u ind=%u(nz=%u,null=%u,ssbo=%d) vb0_null=%u ib_null=%u(ssbo=%d) flg=0x%x df=%u bl=0x%x vbm=0x%x hle=(0x%x,0x%x) iw=[%u,%u,%u,%d,%u]\n",
                    k, static_cast<unsigned long long>(g.vs), static_cast<unsigned long long>(g.fs),
                    g.pid, g.cnt, g.ind_cnt, g.ind_nz_cnt, g.ind_null, g.ind_in_ssbo ? 1 : 0,
                    g.vb0_null, g.ib_null, g.ib_in_ssbo ? 1 : 0, g.flg, (g.flg >> 4) & 7u, g.blend0, g.vbm,
                    g.hle_bv, g.hle_bi, g.ind_w[0], g.ind_w[1], g.ind_w[2],
                    static_cast<int32_t>(g.ind_w[3]), g.ind_w[4]);
                txt.append(line);
            }
            // Uniform buffers of the pass's first draw (snapshots in ubo_ring_), up to 512 bytes each.
            const DrawResources* dr0 = (fst.draw_res && pb.draw_count > 0 && pb.first_draw < fst.draw_res->size())
                                           ? &(*fst.draw_res)[pb.first_draw] : nullptr;
            const uint32_t dr0_st_end = (dr0 != nullptr && dr0->tess != nullptr) ? 5u : 3u;
            for (uint32_t st = 0; dr0 != nullptr && st < dr0_st_end; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    const uint64_t va = dr0->CbufGpuVa(st, cb);
                    const uint32_t sz = dr0->CbufSize(st, cb);
                    if (va == 0ull || va < ubo_ring_.GpuBase() ||
                        va - ubo_ring_.GpuBase() + sz > ubo_ring_.Capacity()) continue;
                    std::snprintf(line, sizeof(line), "  cb[%u][%u] size=%u:", st, cb, sz);
                    txt.append(line);
                    const uint8_t* cp = ubo_ring_.MappedBase() + (va - ubo_ring_.GpuBase());
                    const uint32_t max_w = (cb == 17u) ? 2048u : 512u;
                    for (uint32_t w = 0; w + 4u <= sz && w < max_w; w += 4u) {
                        uint32_t v;
                        std::memcpy(&v, cp + w, 4);
                        std::snprintf(line, sizeof(line), " %08x", v);
                        txt.append(line);
                    }
                    txt.append("\n");
                }
            }
        }
        dbg_state_->DeliverPassDraws(std::move(txt));
    }

    if (ok && !fst.use_wsi && fst.present_out && fst.present_out->IsReady()) {
        fst.present_out->PresentLinearRgba(
            reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase()), kRtWidth, kRtHeight);
    }

    if (ok && fst.sync_wait) {
        if (fst.do_gpu_prof && fst.gpu_prof_next_q >= 2u) {
            const uint32_t qcnt = std::min(fst.gpu_prof_next_q, kGpuProfileQueryCap);
            std::vector<uint64_t> ts(qcnt);
            if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, qcnt,
                                          qcnt * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const double scale_ms = static_cast<double>(ctx_->timestamp_period_ns) / 1e6;
                const uint64_t busy_ns = (ts[1] > ts[0])
                    ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                    : 0ull;
                fst.out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
                last_gpu_busy_ms_ = fst.out.gpu_busy_ms;
                last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
                UpdateSimGpuBallastFromSlot(cur_slot_, ts[0]);
#endif
                struct RankedSpan { double ms; const GpuProfSpan* s; };
                std::vector<RankedSpan> ranked;
                ranked.reserve(fst.gpu_prof_spans.size());
                double sum_cs = 0.0, sum_me = 0.0, sum_rp = 0.0;
                uint32_t n_cs = 0, n_me = 0, n_rp = 0;
                for (const auto& s : fst.gpu_prof_spans) {
                    if (s.q0 >= qcnt || s.q1 >= qcnt) continue;
                    const double ms = (ts[s.q1] >= ts[s.q0]) ? (static_cast<double>(ts[s.q1] - ts[s.q0]) * scale_ms) : 0.0;
                    if (s.kind == 0u) { sum_cs += ms; ++n_cs; }
                    else if (s.kind == 1u) { sum_me += ms; ++n_me; }
                    else { sum_rp += ms; ++n_rp; }
                    ranked.push_back({ms, &s});
                }
                std::sort(ranked.begin(), ranked.end(),
                          [](const RankedSpan& a, const RankedSpan& b) { return a.ms > b.ms; });
                auto merge_intervals_ms = [&](int filter_kind) -> double {
                    std::vector<std::pair<uint64_t, uint64_t>> ivs;
                    ivs.reserve(fst.gpu_prof_spans.size());
                    for (const auto& s : fst.gpu_prof_spans) {
                        if (filter_kind >= 0 && static_cast<int>(s.kind) != filter_kind) continue;
                        if (s.q0 >= qcnt || s.q1 >= qcnt || ts[s.q1] <= ts[s.q0]) continue;
                        ivs.push_back({ts[s.q0], ts[s.q1]});
                    }
                    if (ivs.empty()) return 0.0;
                    std::sort(ivs.begin(), ivs.end());
                    uint64_t tot_t = 0ull;
                    uint64_t c0 = ivs[0].first, c1 = ivs[0].second;
                    for (size_t k = 1u; k < ivs.size(); ++k) {
                        if (ivs[k].first <= c1) {
                            if (ivs[k].second > c1) c1 = ivs[k].second;
                        } else {
                            tot_t += (c1 - c0);
                            c0 = ivs[k].first;
                            c1 = ivs[k].second;
                        }
                    }
                    tot_t += (c1 - c0);
                    return static_cast<double>(tot_t) * scale_ms;
                };
                const double merged_cs = merge_intervals_ms(0);
                const double merged_all = merge_intervals_ms(-1);
                const double game_gpu_ms =
                    static_cast<double>(slot_game_gpu_busy_ns_[cur_slot_ & 1u].load(std::memory_order_relaxed)) / 1e6;
                const double ballast_ms = (fst.out.gpu_busy_ms > game_gpu_ms) ? (fst.out.gpu_busy_ms - game_gpu_ms) : 0.0;
                const double unattrib = (game_gpu_ms > merged_all) ? (game_gpu_ms - merged_all) : 0.0;
                platform::Log("PROF_LIVE: total=%.2f ms | cs=%.2f ms (%u) | mesh_emul=%.2f ms (%u) | gfx_pass=%.2f ms (%u) | cs_bars=%u/%u(trk=%u) | spans=%zu/%u",
                              fst.out.gpu_busy_ms, sum_cs, n_cs, sum_me, n_me, sum_rp, n_rp,
                              fst.cs_bars_emitted, fst.cs_bars_total, fst.cs_bars_tracked,
                              ranked.size(), qcnt / 2u - 1u);
                platform::Log("PROF_LIVE_WALL: cs=%.2f all=%.2f ballast=%.2f unattrib=%.2f ms",
                              merged_cs, merged_all, ballast_ms, unattrib);
                const size_t show = ranked.size() < 40u ? ranked.size() : 40u;
                for (size_t ri = 0; ri < show; ++ri) {
                    const auto& s = *ranked[ri].s;
                    if (s.kind == 0u) {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | CS[%u] va=0x%llx grid=(%u,%u,%u)",
                                      ri, ranked[ri].ms, s.idx,
                                      static_cast<unsigned long long>(s.code_va), s.g0, s.g1, s.g2);
                    } else if (s.kind == 1u) {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | MESH[%u] draws=%u %ux%u va0=0x%llx",
                                      ri, ranked[ri].ms, s.idx, s.draws, s.w, s.h,
                                      static_cast<unsigned long long>(s.code_va));
                    } else {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | PASS[%u] draws=%u %ux%u att=%u dOnly=%u mesh=%u fs0=0x%llx",
                                      ri, ranked[ri].ms, s.idx, s.draws, s.w, s.h,
                                      s.g1, s.g0, s.g2, static_cast<unsigned long long>(s.code_va));
                    }
                }
            }
            dbg_state_->flag_profile_once.store(0u, std::memory_order_release);
        } else {
            uint64_t ts[2]{0, 0};
            if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const uint64_t busy_ns = (ts[1] > ts[0])
                    ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                    : 0ull;
                fst.out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
                last_gpu_busy_ms_ = fst.out.gpu_busy_ms;
                last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
                UpdateSimGpuBallastFromSlot(cur_slot_, ts[0]);
#endif
            }
        }
    } else if (ok) {
        if (fst.do_gpu_prof && dbg_state_) {
            dbg_state_->flag_profile_once.store(0u, std::memory_order_release);
        }
        fst.out.gpu_busy_ms = last_gpu_busy_ms_;
    }

    const uint64_t def_prev_ns = deferred_prev_fence_wait_ns_ + deferred_prev_drain_rb_ns_;
    const uint64_t rec_raw_ns = (t1 > fst.t0 + def_prev_ns)
                                    ? (t1 - fst.t0 - def_prev_ns)
                                    : 0ull;
    const double rec_raw_ms = static_cast<double>(rec_raw_ns) / 1e6;
    fst.out.cpu_record_ms = (fst.use_wsi && fst.blit_wsi_early && rec_raw_ms > fst.out.acquire_ms)
                            ? (rec_raw_ms - fst.out.acquire_ms)
                            : rec_raw_ms;
    const uint64_t sub_wait_ns = ((t2 - t1 > pace_wait_ns) ? (t2 - t1 - pace_wait_ns) : 0ull) +
                                 def_prev_ns;
    fst.out.cpu_submit_wait_ms = static_cast<double>(sub_wait_ns) / 1e6;
    fst.out.draws_recorded = static_cast<uint32_t>(fst.draws.size());
    fst.out.passes_recorded = fst.num_passes;
    fst.out.ok = ok;
    return fst.out;
}


} // namespace mariachii::gpu

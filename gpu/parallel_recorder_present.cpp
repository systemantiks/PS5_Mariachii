// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"
#include "kernel/deadline_sched.h"
#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "platform/hot_config.h"
#include "gpu/parallel_recorder.h"
#include "platform/memory_account.h"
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

void ParallelRecorder::BeginFrameSlot(uint32_t slot, uint32_t ubo_slot) {
    if (!initialized_) return;
    cur_ubo_slot_ = (ubo_slot == UINT32_MAX) ? (slot % kUboSlots) : (ubo_slot % kUboSlots);
    {
        const uint32_t sd = desc_skip_draws_.exchange(0, std::memory_order_relaxed);
        const uint32_t sc = desc_skip_computes_.exchange(0, std::memory_order_relaxed);
        const uint32_t sm = desc_skip_mesh_.exchange(0, std::memory_order_relaxed);
        if ((sd | sc | sm) != 0u) {
            ++desc_skip_frames_;
            // First 8 frames that hit it, then every 300th, so a long race doesn't flood the log.
            if (desc_skip_frames_ <= 8u || desc_skip_frames_ % 300u == 0u) {
                const size_t half_mib = (desc_buf_.Capacity() / kFramesInFlight) >> 20;
                platform::Log("gpu: descriptor buffer full (%zu MiB/frame): skipped %u draws, %u computes, %u mesh draws (frame #%u that hit it)",
                              half_mib, sd, sc, sm, desc_skip_frames_);
            }
        }
    }
    cur_slot_ = slot % kFramesInFlight;
    primary_pool_ = primary_pools_[cur_slot_];
    primary_cb_ = primary_cbs_[cur_slot_];
    upload_overflow_pending_ = false;
    BindUploadSlot();
    has_pending_upload_cb_ = false;
    query_pool_ = query_pools_[cur_slot_];
    occ_query_pool_ = occ_query_pools_[cur_slot_];
    fence_ = fences_[cur_slot_];
    img_avail_sem_ = img_avail_sems_[cur_slot_];
    render_done_sem_ = render_done_sems_[cur_slot_];
    CompleteSlotFence(cur_slot_);
    ++pso_retire_epoch_;
    pipe_cache_.AdvanceRetireEpoch(pso_retire_epoch_);
    {
        std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
        // Revoke the previous generation before resetting the slot event.
        fence_submit_gen_[cur_slot_].fetch_or(1ull, std::memory_order_release);
        guest_writes_armed_[cur_slot_] = false;
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
    slot_occ_direct_pool_[cur_slot_] = false;
        slot_gpu_busy_ns_[cur_slot_].store(0ull, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[cur_slot_].store(0ull, std::memory_order_relaxed);
    }
    if (!HasPendingSsboReadbacks(cur_slot_)) ReclaimCompletedSlotMemory(cur_slot_);
    if (ind_clamp_buf_.MappedBase() != nullptr) {
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        ind_clamp_buf_.InvalidateCpuRange(ind_slot_base, 64u);
        auto* st_w = reinterpret_cast<uint32_t*>(
            ind_clamp_buf_.MappedBase() + ind_slot_base);
        const uint32_t clamped_cnt = st_w[0] + st_w[1];
        last_ind_clamped_count_ = clamped_cnt;
        if (clamped_cnt > 0u) {
            ++ind_clamp_frames_;
            if (ind_clamp_frames_ <= 8u || (ind_clamp_frames_ % 300u) == 0u) {
                platform::Log("gpu_rec: indirect argument overflow indices=%u grids=%u (affected frame #%u)",
                              st_w[0], st_w[1], ind_clamp_frames_);
            }
        }
        st_w[0] = 0u;
        st_w[1] = 0u;
    }
}

bool ParallelRecorder::EnsureMeshArena() {
    if (mesh_arena_.Handle() != VK_NULL_HANDLE) return true;
    if (!ctx_ || !ctx_->device) return false;
    if (!mesh_arena_.Init(ctx_, kMeshArenaBytes,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          /*demand_sparse=*/true, /*gpu_only=*/true)) {
        return false;
    }
    platform::Log("gpu_rec: lazily reserved %.0f MiB sparse mesh_arena",
                  static_cast<double>(kMeshArenaBytes) / (1024.0 * 1024.0));
    return true;
}

bool ParallelRecorder::GuestWritesReady(uint32_t slot, uint64_t generation) {
    if (slot >= kFramesInFlight || !generation) return false;
    std::lock_guard<std::mutex> guard(fence_wait_mtx_[slot]);
    if (SlotFenceGen(slot) != generation || !IsSlotFenceSubmitted(slot) ||
        !guest_writes_armed_[slot]) return false;
    return ctx_->GetEventStatus(ctx_->device, guest_writes_event_[slot]) == VK_EVENT_SET;
}

bool ParallelRecorder::CpuRbEventReady(uint32_t slot) const {
    const uint32_t s = slot & 1u;
    if (!initialized_ || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE ||
        ctx_->GetEventStatus == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> guard(fence_wait_mtx_[s]);
    if (cpu_rb_event_[s] == VK_NULL_HANDLE ||
        !cpu_rb_event_armed_[s].load(std::memory_order_acquire)) {
        return false;
    }
    const uint64_t g = fence_submit_gen_[s].load(std::memory_order_acquire);
    if (g == 0ull || (g & 1ull) != 0ull || !IsSlotFenceSubmitted(s)) {
        return false;
    }
    return ctx_->GetEventStatus(ctx_->device, cpu_rb_event_[s]) == VK_EVENT_SET;
}

bool ParallelRecorder::WaitMidFrameCpuRbOrFence(uint32_t slot, uint64_t max_event_wait_ns) {
    const uint32_t s = slot & 1u;
    if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
    if (!HasMidFrameCpuRb(s) || !cpu_rb_event_armed_[s].load(std::memory_order_acquire)) {
        CompleteSlotFence(s);
        return true;
    }
    const uint64_t t0 = platform::NowNs();
#ifdef MARIACHII_HOST_BUILD
    uint32_t spins = 0u;
#endif
    for (;;) {
        if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
        const uint64_t elapsed = platform::NowNs() - t0;
        if (elapsed >= max_event_wait_ns) break;
#ifdef MARIACHII_HOST_BUILD
        if (elapsed < 150'000ull && spins < 64u) {
            for (int k = 0; k < 32; ++k) __builtin_ia32_pause();
            ++spins;
        } else {
            usleep(25);
        }
#else
        // PS5 FreeBSD usleep/sceKernelUsleep quantizes to ~5.0 ms; spin/yield up to 1.5 ms
        // so normal mid-frame GPU readbacks never hit a 5 ms timer cliff.
        if (elapsed < 250'000ull) {
            for (int k = 0; k < 32; ++k) __builtin_ia32_pause();
        } else if (elapsed < 1'500'000ull) {
            sched_yield();
            for (int k = 0; k < 16; ++k) __builtin_ia32_pause();
        } else {
            usleep(25);
        }
#endif
    }
    if (CpuRbEventReady(s) || PollSlotReadbacks(s)) return true;
    CompleteSlotFence(s);
    return true;
}

bool ParallelRecorder::PollSlotReadbacks(uint32_t slot) {
    if (PollSlotFence(slot)) return true;
    return GuestWritesReady(slot, SlotFenceGen(slot));
}

bool ParallelRecorder::PollSlotFence(uint32_t s) {
    if (!initialized_ || s >= kFramesInFlight) return false;
    if (!fence_submitted_[s]) return true;
    const VkResult polled = ctx_->GetFenceStatus(ctx_->device, fences_[s]);
    if (polled == VK_NOT_READY) return false;
    if (polled != VK_SUCCESS) VkContext::StopOnGpuError("GetFenceStatus", polled);
    CompleteSlotFence(s);
    return true;
}

ParallelRecorder::SlotFenceWaitResult ParallelRecorder::WaitSlotFenceHandle(
    uint32_t s, uint64_t expected_gen, uint64_t timeout_ns) {
    if (!initialized_ || s >= kFramesInFlight || expected_gen == 0ull || (expected_gen & 1ull) != 0ull) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    std::lock_guard<std::mutex> lk(fence_wait_mtx_[s]);
    if (fences_[s] == VK_NULL_HANDLE || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE ||
        ctx_->WaitForFences == nullptr) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    if (fence_submit_gen_[s].load(std::memory_order_acquire) != expected_gen ||
        !__atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE)) {
        return SlotFenceWaitResult::StaleOrCompleted;
    }
    if (timeout_ns == 0ull && ctx_->GetFenceStatus != nullptr) {
        const VkResult st = ctx_->GetFenceStatus(ctx_->device, fences_[s]);
        if (st == VK_SUCCESS) return SlotFenceWaitResult::Signaled;
        if (st == VK_NOT_READY) return SlotFenceWaitResult::Timeout;
        VkContext::StopOnGpuError("WaitSlotFenceHandle(GetFenceStatus)", st);
    }
    const uint64_t capped_ns = (timeout_ns < 5'000'000ull) ? timeout_ns : 5'000'000ull;
    const VkResult res = ctx_->WaitForFences(ctx_->device, 1, &fences_[s], VK_TRUE, capped_ns);
    if (res != VK_SUCCESS && res != VK_TIMEOUT) {
        VkContext::StopOnGpuError("WaitSlotFenceHandle", res);
    }
    return (res == VK_SUCCESS) ? SlotFenceWaitResult::Signaled : SlotFenceWaitResult::Timeout;
}

void ParallelRecorder::CompleteSlotFence(uint32_t s) {
    cpu_trace::Span wait(cpu_trace::Work::WaitGpu, s);
    if (!initialized_ || s >= kFramesInFlight || !__atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE)) return;
    {
        platform::ScopedStallNote note(platform::StallWaitKind::VkFenceWait, s);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "slot_fence s=%u seq=%llu sub=%llu", s,
                      static_cast<unsigned long long>(fence_seq_[s]),
                      static_cast<unsigned long long>(fence_submit_serial_[s]));
        ctx_->WaitFence(fences_[s], tag);
    }
    __atomic_store_n(&fence_submitted_[s], false, __ATOMIC_RELEASE);
    completed_submit_serial_ = std::max(completed_submit_serial_, fence_submit_serial_[s]);
    fence_submit_serial_[s] = 0;
    const uint64_t seq = fence_seq_[s];
    fence_seq_[s] = 0;
    timeline::Set(seq, timeline::FenceNs, platform::NowNs());
    uint64_t ts[2]{0, 0};
    if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[s], 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        const double busy_ns = (ts[1] > ts[0])
                                   ? static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns)
                                   : 0.0;
        const uint64_t busy_ns_u64 = static_cast<uint64_t>(busy_ns);
        last_gpu_busy_ms_ = busy_ns / 1e6;
        last_known_gpu_busy_ns_.store(busy_ns_u64, std::memory_order_relaxed);
        slot_gpu_busy_ns_[s & 1u].store(busy_ns_u64, std::memory_order_relaxed);
        last_known_game_gpu_busy_ns_.store(busy_ns_u64, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[s & 1u].store(busy_ns_u64, std::memory_order_relaxed);
        timeline::Set(seq, timeline::GpuStartTicks, ts[0]);
        timeline::Set(seq, timeline::GpuEndTicks, ts[1]);
        timeline::Set(seq, timeline::GpuBusyNs, busy_ns_u64);
#ifndef MARIACHII_PUBLIC_BUILD
        UpdateSimGpuBallastFromSlot(s, ts[0]);
#endif
    }
}

#ifndef MARIACHII_PUBLIC_BUILD
bool ParallelRecorder::EnsureSimGpuBuffer() {
    if (sim_gpu_buf_ != VK_NULL_HANDLE && sim_gpu_mem_ != VK_NULL_HANDLE) return true;
    if (!ctx_ || !ctx_->device) return false;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = kSimGpuBufBytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx_->CreateBuffer(ctx_->device, &bci, nullptr, &sim_gpu_buf_) != VK_SUCCESS) {
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetBufferMemoryRequirements(ctx_->device, sim_gpu_buf_, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &sim_gpu_mem_) != VK_SUCCESS ||
        ctx_->BindBufferMemory(ctx_->device, sim_gpu_buf_, sim_gpu_mem_, 0) != VK_SUCCESS) {
        if (sim_gpu_mem_) ctx_->FreeMemory(ctx_->device, sim_gpu_mem_, nullptr);
        sim_gpu_mem_ = VK_NULL_HANDLE;
        ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        sim_gpu_buf_ = VK_NULL_HANDLE;
        return false;
    }
    sim_gpu_idle_frames_ = 0u;
    platform::Log("gpu_rec: sim_gpu_ballast allocated %.0f MiB DEVICE_LOCAL bandwidth buffer (mt=%u)",
                  static_cast<double>(kSimGpuBufBytes) / (1024.0 * 1024.0), mt);
    return true;
}

void ParallelRecorder::DestroySimGpuBuffer() {
    if (ctx_ && ctx_->device) {
        if (sim_gpu_buf_) ctx_->DestroyBuffer(ctx_->device, sim_gpu_buf_, nullptr);
        if (sim_gpu_mem_) ctx_->FreeMemory(ctx_->device, sim_gpu_mem_, nullptr);
    }
    sim_gpu_buf_ = VK_NULL_HANDLE;
    sim_gpu_mem_ = VK_NULL_HANDLE;
    sim_gpu_next_copies_ = 0u;
    sim_gpu_idle_frames_ = 0u;
    sim_ballast_cut_frac_ = 0.50;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        slot_sim_gpu_copies_[f] = 0u;
        slot_sim_gpu_pre_copies_[f] = 0u;
        slot_sim_gpu_post_copies_[f] = 0u;
        slot_sim_gpu_cut_ts_written_[f] = false;
        slot_sim_gpu_scale_pct_[f] = 100u;
    }
    hot::GlobalHotConfig().RecordSimGpuBallast(0u, 0u, 0u);
}

void ParallelRecorder::RecordSimGpuBallastCopies(VkCommandBuffer cb, uint32_t copies, uint32_t copy_offset,
                                                 uint32_t q_beg, uint32_t q_end, uint32_t slot) {
    // Wait for prior scene work before starting ballast so q_beg - ts[0] isolates true base GPU time.
    const VkMemoryBarrier pre_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_bar, 0, nullptr, 0, nullptr);
    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], q_beg);

    const VkMemoryBarrier step_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    for (uint32_t i = 0u; i < copies; ++i) {
        const uint32_t idx = copy_offset + i;
        VkBufferCopy reg{};
        reg.srcOffset = static_cast<VkDeviceSize>(idx & 3u) * kSimGpuChunkBytes;
        reg.dstOffset = static_cast<VkDeviceSize>((idx + 2u) & 3u) * kSimGpuChunkBytes;
        reg.size = kSimGpuChunkBytes;
        ctx_->CmdCopyBuffer(cb, sim_gpu_buf_, sim_gpu_buf_, 1u, &reg);
        if (i + 1u < copies) {
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &step_bar, 0, nullptr, 0, nullptr);
        }
    }
    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], q_end);
}

uint32_t ParallelRecorder::RecordSimGpuBallastFraction(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                                       double cut_frac, bool is_pre_cut,
                                                       uint32_t* out_total_copies, uint8_t cut_kind) {
    if (out_total_copies != nullptr) *out_total_copies = 0u;
    if (slot >= kFramesInFlight || !is_pre_cut) return 0u;
    if (scale_pct <= 100u) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_cut_kind_[slot] = 0u;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return 0u;
    }
    sim_gpu_idle_frames_ = 0u;
    if (!EnsureSimGpuBuffer() || query_pools_[slot] == VK_NULL_HANDLE) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_cut_kind_[slot] = 0u;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return 0u;
    }
    const uint32_t total = (sim_gpu_next_copies_ > 0u) ? sim_gpu_next_copies_ : 16u;
    double frac = cut_frac;
    if (frac < 0.05) frac = 0.05;
    if (frac > 0.85) frac = 0.85;
    uint32_t pre = static_cast<uint32_t>(static_cast<double>(total) * frac + 0.5);
    if (pre > total) pre = total;
    if (out_total_copies != nullptr) *out_total_copies = total;

    ctx_->CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pools_[slot], kSimGpuTsCut);
    slot_sim_gpu_cut_ts_written_[slot] = true;
    slot_sim_gpu_cut_kind_[slot] = cut_kind;
    slot_sim_gpu_pre_copies_[slot] = pre;
    if (pre > 0u) {
        RecordSimGpuBallastCopies(cb, pre, 0u, kSimGpuTsPreBegin, kSimGpuTsPreEnd, slot);
    }
    return pre;
}

void ParallelRecorder::RecordSimGpuBallastRemainder(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                                    uint32_t total_copies, uint32_t post_copies) {
    if (slot >= kFramesInFlight || scale_pct <= 100u ||
        sim_gpu_buf_ == VK_NULL_HANDLE || query_pools_[slot] == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t pre = (total_copies > post_copies) ? (total_copies - post_copies) : 0u;
    RecordSimGpuBallastCopies(cb, post_copies, pre, kSimGpuTsBegin, kSimGpuTsEnd, slot);
    slot_sim_gpu_copies_[slot] = total_copies;
    slot_sim_gpu_post_copies_[slot] = post_copies;
    slot_sim_gpu_scale_pct_[slot] = scale_pct;
}

void ParallelRecorder::RecordSimGpuBallast(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct) {
    if (slot >= kFramesInFlight) return;
    if (scale_pct <= 100u) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        sim_gpu_next_copies_ = 0u;
        hot::GlobalHotConfig().RecordSimGpuBallast(0u, 0u, 0u);
        if (sim_gpu_buf_ != VK_NULL_HANDLE && ++sim_gpu_idle_frames_ >= kFramesInFlight + 2u) {
            DestroySimGpuBuffer();
        }
        return;
    }
    sim_gpu_idle_frames_ = 0u;
    if (!EnsureSimGpuBuffer() || query_pools_[slot] == VK_NULL_HANDLE) {
        slot_sim_gpu_copies_[slot] = 0u;
        slot_sim_gpu_pre_copies_[slot] = 0u;
        slot_sim_gpu_post_copies_[slot] = 0u;
        slot_sim_gpu_cut_ts_written_[slot] = false;
        slot_sim_gpu_scale_pct_[slot] = 100u;
        return;
    }
    const uint32_t copies = (sim_gpu_next_copies_ > 0u) ? sim_gpu_next_copies_ : 16u;
    slot_sim_gpu_cut_ts_written_[slot] = false;
    slot_sim_gpu_pre_copies_[slot] = 0u;
    slot_sim_gpu_post_copies_[slot] = copies;
    RecordSimGpuBallastCopies(cb, copies, 0u, kSimGpuTsBegin, kSimGpuTsEnd, slot);
    slot_sim_gpu_copies_[slot] = copies;
    slot_sim_gpu_scale_pct_[slot] = scale_pct;
}

void ParallelRecorder::UpdateSimGpuBallastFromSlot(uint32_t slot, uint64_t ts_frame_start) {
    if (slot >= kFramesInFlight) return;
    const uint32_t copies = slot_sim_gpu_copies_[slot];
    const uint32_t pre_copies = slot_sim_gpu_pre_copies_[slot];
    const uint32_t post_copies = slot_sim_gpu_post_copies_[slot];
    const bool cut_written = slot_sim_gpu_cut_ts_written_[slot];
    const uint8_t cut_kind = slot_sim_gpu_cut_kind_[slot];
    const uint32_t scale_pct = slot_sim_gpu_scale_pct_[slot];
    slot_sim_gpu_copies_[slot] = 0u;
    slot_sim_gpu_pre_copies_[slot] = 0u;
    slot_sim_gpu_post_copies_[slot] = 0u;
    slot_sim_gpu_cut_ts_written_[slot] = false;
    slot_sim_gpu_cut_kind_[slot] = 0u;
    slot_sim_gpu_scale_pct_[slot] = 100u;
    if (copies == 0u || scale_pct <= 100u || query_pools_[slot] == VK_NULL_HANDLE) return;

    uint64_t ts_sim[2]{0, 0};
    if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsBegin, 2u,
                                  sizeof(ts_sim), ts_sim, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return;
    }
    const double period = static_cast<double>(ctx_->timestamp_period_ns);
    double pre_ns = 0.0;
    if (pre_copies > 0u) {
        uint64_t ts_pre[2]{0, 0};
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsPreBegin, 2u,
                                      sizeof(ts_pre), ts_pre, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts_pre[1] > ts_pre[0]) {
            pre_ns = static_cast<double>(ts_pre[1] - ts_pre[0]) * period;
        }
    }
    const double post_ns = (post_copies > 0u && ts_sim[1] > ts_sim[0])
                               ? static_cast<double>(ts_sim[1] - ts_sim[0]) * period
                               : 0.0;
    const double raw_base_ns = (ts_sim[0] > ts_frame_start)
                                   ? static_cast<double>(ts_sim[0] - ts_frame_start) * period
                                   : 0.0;
    const double base_ns = (raw_base_ns > pre_ns) ? (raw_base_ns - pre_ns) : 0.0;
    const double actual_ns = pre_ns + post_ns;
    if (base_ns > 0.0) {
        const uint64_t game_ns = static_cast<uint64_t>(base_ns);
        last_known_game_gpu_busy_ns_.store(game_ns, std::memory_order_relaxed);
        slot_game_gpu_busy_ns_[slot & 1u].store(game_ns, std::memory_order_relaxed);
    }
    if (cut_written && base_ns > 10'000.0) {
        uint64_t ts_cut = 0ull;
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pools_[slot], kSimGpuTsCut, 1u,
                                      sizeof(ts_cut), &ts_cut, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts_cut > ts_frame_start) {
            double raw_frac = (static_cast<double>(ts_cut - ts_frame_start) * period) / base_ns;
            if (raw_frac < 0.05) raw_frac = 0.05;
            if (raw_frac > 0.85) raw_frac = 0.85;
            double& ema = (cut_kind == 1u) ? sim_ballast_cut_frac_cs_
                        : ((cut_kind == 2u) ? sim_ballast_cut_frac_pass_ : sim_ballast_cut_frac_);
            double next_frac = 0.75 * ema + 0.25 * raw_frac;
            if (next_frac < 0.05) next_frac = 0.05;
            if (next_frac > 0.85) next_frac = 0.85;
            ema = next_frac;
            sim_ballast_cut_frac_ = next_frac;
        }
    }
    if (actual_ns > 1'000.0) {
        double per_copy = actual_ns / static_cast<double>(copies);
        if (per_copy < 2'000.0) per_copy = 2'000.0;
        if (per_copy > 2'000'000.0) per_copy = 2'000'000.0;
        sim_gpu_ns_per_copy_ = (sim_gpu_next_copies_ == 0u)
                                   ? per_copy
                                   : (0.75 * sim_gpu_ns_per_copy_ + 0.25 * per_copy);
    }
    const double scale_frac = static_cast<double>(scale_pct - 100u) / 100.0;
    double target_ns = base_ns * scale_frac;
    if (target_ns > 18'000'000.0) target_ns = 18'000'000.0; // Safety ceiling: never hang GPU
    if (base_ns >= 50'000.0) {
        uint32_t next_c = (target_ns > 10'000.0 && sim_gpu_ns_per_copy_ > 1'000.0)
                              ? static_cast<uint32_t>(target_ns / sim_gpu_ns_per_copy_ + 0.5)
                              : 1u;
        if (next_c < 1u) next_c = 1u;
        if (next_c > 512u) next_c = 512u;
        sim_gpu_next_copies_ = next_c;
    }
    hot::GlobalHotConfig().RecordSimGpuBallast(
        copies,
        static_cast<uint32_t>(actual_ns / 1000.0),
        static_cast<uint32_t>(target_ns / 1000.0));
}
#endif

void ParallelRecorder::EnsurePresentThreadStarted() {
    if (present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    if (!present_thread_running_) {
        present_stop_ = false;
        present_active_ = false;
        if (pthread_create(&present_thread_, nullptr, PresentThreadEntry, this) == 0) {
            present_thread_created_ = true;
            present_thread_running_ = true;
        }
    }
    pthread_mutex_unlock(&present_mtx_);
}

void ParallelRecorder::FlushPendingPresents() {
    if (!present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    while (!present_queue_.empty() || present_active_) {
        pthread_cond_wait(&present_space_cv_, &present_mtx_);
    }
    pthread_mutex_unlock(&present_mtx_);
}

void ParallelRecorder::StopPresentThread() {
    if (!present_thread_running_) return;
    pthread_mutex_lock(&present_mtx_);
    present_stop_ = true;
    pthread_cond_broadcast(&present_work_cv_);
    const bool join_thread = present_thread_created_;
    if (!join_thread) {
        while (!present_queue_.empty() || present_active_) {
            pthread_cond_wait(&present_space_cv_, &present_mtx_);
        }
    }
    pthread_mutex_unlock(&present_mtx_);
    if (join_thread) {
        pthread_join(present_thread_, nullptr);
    }
    pthread_mutex_lock(&present_mtx_);
    present_thread_created_ = false;
    present_thread_running_ = false;
    present_active_ = false;
    present_queue_.clear();
    pthread_cond_broadcast(&present_space_cv_);
    pthread_mutex_unlock(&present_mtx_);
}

bool ParallelRecorder::EnqueueAsyncPresent(uint32_t swap_idx, VkSemaphore wait_sem,
                                           uint64_t pace_tick, uint64_t pres_seq, bool guest_picture) {
    EnsurePresentThreadStarted();
    if (!present_thread_running_) return false;
    size_t max_pending =
        (ctx_ != nullptr && ctx_->swapchain_image_count > 1u)
            ? std::min<size_t>(kMaxPendingPresents, static_cast<size_t>(ctx_->swapchain_image_count - 1u))
            : 2u;
    pthread_mutex_lock(&present_mtx_);
    while (!present_stop_ &&
           (present_queue_.size() + (present_active_ ? 1u : 0u)) >= max_pending) {
        pthread_cond_wait(&present_space_cv_, &present_mtx_);
    }
    if (present_stop_) {
        pthread_mutex_unlock(&present_mtx_);
        return false;
    }
    present_queue_.push_back({swap_idx, wait_sem, pace_tick, pres_seq, guest_picture});
    pthread_cond_signal(&present_work_cv_);
    pthread_mutex_unlock(&present_mtx_);
    return true;
}

void* ParallelRecorder::PresentThreadEntry(void* arg) {
    static_cast<ParallelRecorder*>(arg)->PresentThreadLoop();
    return nullptr;
}

void ParallelRecorder::PresentThreadLoop() {
#ifndef MARIACHII_HOST_BUILD
    uint64_t disp_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
    (void)scePthreadSetaffinity(pthread_self(), disp_mask); // Dedicated VSync/WSI core 5
    (void)scePthreadSetprio(pthread_self(), sched::kPrioPresent); // Realtime prio right beside videoout_flip_thread (350)
#endif
    for (;;) {
#ifndef MARIACHII_HOST_BUILD
        const uint64_t want_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
        if (want_mask != disp_mask) {
            disp_mask = want_mask;
            (void)scePthreadSetaffinity(pthread_self(), disp_mask);
        }
#endif
        PendingPresent item{};
        pthread_mutex_lock(&present_mtx_);
        while (!present_stop_ && present_queue_.empty()) {
            pthread_cond_wait(&present_work_cv_, &present_mtx_);
        }
        if (present_queue_.empty() && present_stop_) {
            pthread_mutex_unlock(&present_mtx_);
            break;
        }
        item = present_queue_.front();
        present_queue_.pop_front();
        present_active_ = true;
        pthread_mutex_unlock(&present_mtx_);

        cpu_trace::Span present(cpu_trace::Work::Present);
        if (present_pace_fn_ != nullptr && item.pace_tick != 0) {
            present_pace_fn_(item.pace_tick, present_pace_user_);
        }
        if (item.swap_idx == kOffscreenPresent) {
            // Rendered but kept off the display: nothing to flip.
            if (present_done_fn_ != nullptr) {
                present_done_fn_(item.pres_seq, platform::NowNs(), 0.0, present_done_user_);
            }
            pthread_mutex_lock(&present_mtx_);
            present_active_ = false;
            pthread_cond_broadcast(&present_space_cv_);
            pthread_mutex_unlock(&present_mtx_);
            continue;
        }
        const uint64_t t_qp0 = platform::NowNs();
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &item.wait_sem;
        pi.swapchainCount = 1;
        pi.pSwapchains = &ctx_->swapchain;
        pi.pImageIndices = &item.swap_idx;
        ctx_->LockQueue();
        platform::ExpectFlip(item.pres_seq, item.swap_idx, item.guest_picture);
        const VkResult result = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
        ctx_->UnlockQueue();
        const bool queued = result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
        if (queued) accepted_presents_.fetch_add(1, std::memory_order_release);
        if (!queued) platform::CancelFlip(item.pres_seq, item.swap_idx);
        timeline::Set(item.pres_seq, timeline::PresentOk, queued);
        const uint64_t t_qp1 = platform::NowNs();
        const double pres_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;
        if (queued && present_done_fn_ != nullptr) {
            present_done_fn_(item.pres_seq, t_qp1, pres_ms, present_done_user_);
        }

        pthread_mutex_lock(&present_mtx_);
        present_active_ = false;
        pthread_cond_broadcast(&present_space_cv_);
        pthread_mutex_unlock(&present_mtx_);
    }
}

} // namespace mariachii::gpu

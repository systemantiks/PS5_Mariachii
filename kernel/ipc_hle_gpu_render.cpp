// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle_gpu_internal.h"
#include "kernel/ipc_video.h"
#include "gpu/debug_server.h"
#include "gpu/geometry_plan.h"
#include "kernel/vertex_preflight.h"
#include "platform/ps5/video_out.h"
#include "kernel/ipc_gpu_submit.h"
#include "cpu/a64_jit.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "memory/guest_memory.h"
#include "memory/scene_residency.h"
#include "kernel/microkernel.h"
#include "kernel/sync_trace.h"
#include "gpu/guest_span_read.h"
#include "gpu/mframe.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_regs.h"
#include "kernel/frame_timeline.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/memory_account.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "shader/compiler_interface.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {

extern std::atomic<uint32_t> g_ipc_session_gen;


void IpcHle::RenderSealedFrame() {
    if (!stage1_ || !recorder_) return;
    cpu_trace::Span preparing(cpu_trace::Work::Prepare);
    auto& frame = recording_frame_;
    const auto& item = frame.request;
    const bool is_flush = item.is_offscreen_flush;
    const auto pres_num = item.present_seq;
    const auto present_rt_va = item.present_rt_va;
    const auto present_shown_size = item.present_shown_size;
    const auto present_flags = item.present_flags;
    const auto pace_vsync_tick = item.pace_vsync_tick;
    const auto& st = frame.stats;
    const size_t shader_count = frame.shader_count;
    recorder_->SetCurrentDirtyTableIndex(item.dirty_table_idx, /*scrub_retired=*/!is_flush);
    const uint32_t shown_w = (present_shown_size != 0u) ? ((present_shown_size & 0xFFFFu) + 1u) : 0u;
    const uint32_t shown_h = (present_shown_size != 0u) ? ((present_shown_size >> 16) + 1u) : 0u;
    const bool flip_v = (present_flags & (1u << 18)) != 0u;
    if (!is_flush) {
        timeline::Set(pres_num, timeline::RenderDequeued, platform::NowNs());
        timeline::Set(pres_num, timeline::RenderCpuMask, renderer_mask_);
        recorder_->SetPresentSurface(present_rt_va, shown_w, shown_h, flip_v);
    }
    const size_t n_passes = frame.passes.size();
    const size_t n_draws = frame.draws.size();
    const size_t n_computes = frame.computes.size();
    const auto flushed = is_flush ? FlushedWork{} : flushed_work_.Take();
    timeline::Set(pres_num, timeline::Draws, n_draws + flushed.draws);
    timeline::Set(pres_num, timeline::FlushedDraws, flushed.draws);
    timeline::Set(pres_num, timeline::FlushedNs, flushed.elapsed_ns);

    uint32_t scene_res_w = 0, scene_res_h = 0;
    if (!is_flush) {
        DetectSealedSceneResolution(pres_num, present_rt_va, shown_w, shown_h, scene_res_w, scene_res_h);
    }
    timeline::Set(pres_num, timeline::Passes, n_passes + flushed.passes);
    timeline::Set(pres_num, timeline::Macros, st.macro_calls + flushed.macros);
    timeline::Set(pres_num, timeline::Computes, n_computes + flushed.computes);
    timeline::Set(pres_num, timeline::Empty, !n_passes && !n_computes && frame.copies.empty());
    const double cur_gw_ms = acc_guest_wait_ms_;
    const double cur_spw_ms = acc_sp_wait_ms_;
    acc_guest_wait_ms_ = 0.0;
    acc_sp_wait_ms_ = 0.0;
    const uint32_t cur_pres_gen = g_ipc_session_gen.load(std::memory_order_acquire);
    static uint32_t s_pres_session_gen = 0;
    const bool new_pres_session = (s_pres_session_gen != cur_pres_gen);
    if (new_pres_session) s_pres_session_gen = cur_pres_gen;
    const SealedFrameMetricsCtx metrics_ctx{
        pres_num, shader_count, scene_res_w, scene_res_h, cur_gw_ms, cur_spw_ms, new_pres_session};

    static bool s_reset_static_vb_on_next_draw = false;
    if (!is_flush) {
        UpdateSealedFrameTransition(cur_pres_gen, pres_num, n_passes, n_draws, n_computes,
                                    s_reset_static_vb_on_next_draw);
    }
    // A readback can flush the entire render before VI queues the buffer.
    // That guest display request still needs a blit of its exact surface.
    if (!frame.passes.empty() || !frame.computes.empty() || !frame.copies.empty() ||
        (!is_flush && recorder_->BlitsPresent() && recorder_->HasRenderedSurface(present_rt_va))) {
        auto& draws = frame.draws;
        auto& dresources = frame.resources;
        const uint64_t tvb0 = platform::NowNs();
        timeline::Set(pres_num, timeline::VertexBegin, tvb0);
        // The presenting guest thread is blocked until the snapshot below completes.
        recorder_->OpenSnapshotWindow();
        recorder_->BeginDirtyPageSnapshot();
        auto& vtx_ring = recorder_->VtxRing();
        const size_t kStaticBankSize = (vtx_ring.Capacity() >= 448ull * 1024 * 1024)
                                           ? (64ull * 1024 * 1024)
                                           : ((vtx_ring.Capacity() >= 336ull * 1024 * 1024)
                                                  ? (48ull * 1024 * 1024)
                                                  : (vtx_ring.Capacity() / 4u)); // 2-bank zero-WaitIdle static VB ring (Bank 0 + Bank 1)
        const size_t kStaticVtxLimit = kStaticBankSize * 2u;
        const size_t kDynVtxHalf = (vtx_ring.Capacity() - kStaticVtxLimit) / 2u;
        const size_t kStaticRotateMargin = (kStaticBankSize >= 64ull * 1024 * 1024)
                                               ? (12ull * 1024 * 1024)
                                               : (8ull * 1024 * 1024);
        static size_t s_bank_used[2] = {0, 0};
        static uint32_t s_active_bank = 0;
        static int32_t s_retiring_bank = -1;
        static uint32_t s_retire_ready_frame = 0;
        static gpu::GeometryResidency::Slot s_static_vb[gpu::GeometryResidency::kSlots]{};
        static uint32_t s_draw_session_gen = 0;
        const bool new_draw_session = (s_draw_session_gen != cur_pres_gen);
        const bool reset_static_vb_transition = s_reset_static_vb_on_next_draw;
        if (new_draw_session || reset_static_vb_transition) {
            s_draw_session_gen = cur_pres_gen;
            s_reset_static_vb_on_next_draw = false;
            s_bank_used[0] = 0;
            s_bank_used[1] = 0;
            s_active_bank = 0;
            s_retiring_bank = -1;
            s_retire_ready_frame = 0;
            std::memset(s_static_vb, 0, sizeof(s_static_vb));
        }
        const uint32_t cur_pres32 = is_flush ? static_cast<uint32_t>(gpu_present_done_) : static_cast<uint32_t>(pres_num);
        if (s_bank_used[0] == 0 && s_bank_used[1] == 0) {
            vtx_ring.Reset();
            uint8_t zero_vtx[256]{};
            uint64_t dummy_va = 0;
            vtx_ring.PushCopy(zero_vtx, sizeof(zero_vtx), 16, &dummy_va);
            vtx_ring.FlushCpuRange(0u, sizeof(zero_vtx));
            s_bank_used[0] = vtx_ring.UsedBytes();
            s_bank_used[1] = 0;
            s_active_bank = 0;
            s_retiring_bank = -1;
        }
        // Complete deferred zero-WaitIdle bank reset once 3 frames have passed since its entries were invalidated
        if (s_retiring_bank >= 0 && cur_pres32 >= s_retire_ready_frame) {
            const uint32_t rb = static_cast<uint32_t>(s_retiring_bank);
            s_bank_used[rb] = (rb == 0u) ? 256u : 0u;
            s_active_bank = rb;
            s_retiring_bank = -1;
        }
        // If active bank is nearly full and no bank is currently retiring, arm the alternate bank for zero-WaitIdle rotation
        if (s_retiring_bank < 0 && s_bank_used[s_active_bank] > kStaticBankSize - kStaticRotateMargin) {
            const uint32_t next_b = s_active_bank ^ 1u;
            if (s_bank_used[next_b] == 0u || (next_b == 0u && s_bank_used[0] <= 256u)) {
                s_active_bank = next_b;
            } else {
                const uint64_t b_lo = static_cast<uint64_t>(next_b) * kStaticBankSize;
                const uint64_t b_hi = b_lo + kStaticBankSize;
                for (auto& e : s_static_vb) {
                    if (e.host_off != UINT64_MAX && e.host_off >= b_lo && e.host_off < b_hi) {
                        e.host_off = UINT64_MAX;
                        e.stable = 0;
                    }
                }
                s_retiring_bank = static_cast<int32_t>(next_b);
                s_retire_ready_frame = cur_pres32 + 3u;
            }
        }
        const uint32_t cur_fslot = is_flush ? (recorder_->CurrentSlot() & 1u) : static_cast<uint32_t>((pres_num - 1u) & 1u);
        const size_t vtx_slot_start = kStaticVtxLimit + static_cast<size_t>(cur_fslot) * kDynVtxHalf;
        vtx_ring.ResetRange(vtx_slot_start, vtx_slot_start + kDynVtxHalf);
        recorder_->SetStaticVtxBankUsage(kStaticBankSize, s_bank_used[0], s_bank_used[1]);
        recorder_->ClearPendingVtxCopies();
        const uint64_t vtx_base = vtx_ring.GpuBase();
        uint64_t dbg_static_hits = 0, dbg_dyn_copies = 0, dbg_dyn_bytes = 0;
        // Hoist per-pass RT/depth format resolution & 64-bit fmt_sig BEFORE pfor so 4 workers can
        // run read-only pipeline L1 lookups in parallel alongside IB/VB prep (eliminating 18 MiB serial sweep!).
        auto& frame_passes = frame.passes;
        uint64_t swap_rt_va = 0;
        for (size_t pi = frame_passes.size(); pi > 0; --pi) {
            if (frame_passes[pi - 1].rt_va != 0 && frame_passes[pi - 1].draw_count > 0) {
                swap_rt_va = frame_passes[pi - 1].rt_va;
                break;
            }
        }
        uint64_t srgb_vas[32]{};
        uint32_t srgb_va_cnt = 0;
        for (const auto& fp : frame_passes) {
            if (fp.rt_srgb_mask == 0) continue;
            const uint32_t rcnt = (fp.rt_count >= 1u && fp.rt_count <= 8u) ? fp.rt_count : 1u;
            for (uint32_t r = 0; r < rcnt; ++r) {
                if ((fp.rt_srgb_mask & (1u << r)) == 0) continue;
                const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                if (rva == 0 || rva == swap_rt_va) continue;
                bool dup = false;
                for (uint32_t k = 0; k < srgb_va_cnt; ++k) {
                    if (srgb_vas[k] == rva) { dup = true; break; }
                }
                if (!dup && srgb_va_cnt < 32u) srgb_vas[srgb_va_cnt++] = rva;
            }
        }
        if (srgb_va_cnt > 0u) {
            for (auto& fp : frame_passes) {
                const uint32_t rcnt = (fp.rt_count >= 1u && fp.rt_count <= 8u) ? fp.rt_count : 1u;
                for (uint32_t r = 0; r < rcnt; ++r) {
                    if ((fp.rt_srgb_mask & (1u << r)) != 0) continue;
                    const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                    for (uint32_t k = 0; k < srgb_va_cnt; ++k) {
                        if (srgb_vas[k] == rva) {
                            fp.rt_unorm8_mask |= static_cast<uint8_t>(1u << r);
                            break;
                        }
                    }
                }
            }
        }
        if (!preflight_) preflight_ = std::make_unique<VertexPreflight>();
        auto& plan = *preflight_;
        auto& s_pfmt = plan.formats;
        const size_t previous_passes = plan.pass_count;
#ifdef MARIACHII_HOST_BUILD
        const size_t npass_c = std::min(frame_passes.size(), std::size(s_pfmt));
#else
        const size_t npass_c = frame_passes.size() < 512u ? frame_passes.size() : 512u;
#endif
        for (size_t pi = 0; pi < npass_c; ++pi) {
            const auto& fp = frame_passes[pi];
            const auto pc = VertexPreflight::DescribePass(fp, *recorder_, swap_rt_va);
            plan.matching[pi] = pi < previous_passes && VertexPreflight::SamePipelineFormats(pc, s_pfmt[pi]);
            s_pfmt[pi] = pc;
        }
        plan.pass_count = npass_c;
        plan.swap_va = swap_rt_va;
        auto& s_pipe_l1 = plan.pipelines;
        auto& s_pipe_l1_rr = plan.replace_way;
        static std::atomic<uint32_t> s_static_vb_last_frame[gpu::GeometryResidency::kSlots]{};
        if (new_draw_session || reset_static_vb_transition) {
            if (new_draw_session) {
                std::memset(s_pipe_l1, 0, sizeof(s_pipe_l1));
                std::memset(s_pipe_l1_rr, 0, sizeof(s_pipe_l1_rr));
            }
            for (auto& lf : s_static_vb_last_frame) lf.store(0u, std::memory_order_relaxed);
        }
        const bool rec_dyn13 = recorder_->HasVk13DynState();
        const bool rec_dyn_vi = recorder_->HasDynVertexInput();
        const uint32_t rec_eds3_mask = recorder_->Eds3DynMask();

        // A promotion is optional. Reuse existing static hits and let new spans use the
        // dynamic bank if the next sparse chunk cannot fit. Avoid retrying per draw.
        uint64_t largest_dm = 0;
        bool defer_promotion = vtx_ring.IsSparse() && platform::GetCachedDmStats(nullptr, &largest_dm) &&
                               largest_dm < gpu::DeviceBumpBuffer::kSparseChunkBytes;
        auto try_static_vb = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off,
                                 const gpu::GeometryResidency::Samples* pre_samples = nullptr,
                                 bool known_not_in_table = false) -> bool {
            if (dbg_state_ && dbg_state_->flag_vtx_static.load(std::memory_order_relaxed) == 0u) return false;
            if (sz < 64u || sz > 33554432ull) return false;
            const bool page_dirty = pre_samples ? false : recorder_->IsDirtyPageRange(cpu_va, sz);
            const uint32_t slot0 = gpu::GeometryResidency::Hash(cpu_va);
            if (page_dirty) {
                for (uint32_t w = 0; w < 2u; ++w) {
                    const uint32_t idx = (slot0 + w) & 16383u;
                    auto& e = s_static_vb[idx];
                    if (e.cpu_va == cpu_va) {
                        e.host_off = UINT64_MAX;
                        e.stable = 0;
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        break;
                    }
                }
                return false;
            }
            const uint8_t* ptr = fastmem_base_ + cpu_va;
            uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, hm = 0, h4 = 0, h5 = 0;
            if (pre_samples != nullptr) {
                h0 = pre_samples->h0; h1 = pre_samples->h1; h2 = pre_samples->h2; h3 = pre_samples->h3;
                hm = pre_samples->hm; h4 = pre_samples->h4; h5 = pre_samples->h5;
            } else {
                std::memcpy(&h0, ptr, 8);
                std::memcpy(&h1, ptr + 8, 8);
                std::memcpy(&h4, ptr + ((sz >> 2) & ~7ull), 8);
                std::memcpy(&hm, ptr + ((sz >> 1) & ~7ull), 8);
                std::memcpy(&h5, ptr + (((sz * 3ull) >> 2) & ~7ull), 8);
                std::memcpy(&h2, ptr + sz - 16, 8);
                std::memcpy(&h3, ptr + sz - 8, 8);
            }
            // 2-way probe prevents hash collisions from evicting active static VBs
            if (!known_not_in_table) for (uint32_t w = 0; w < 2u; ++w) {
                const uint32_t idx = (slot0 + w) & 16383u;
                auto& e = s_static_vb[idx];
                if (e.cpu_va == cpu_va) {
                    const uint32_t lf_s = s_static_vb_last_frame[idx].load(std::memory_order_relaxed);
                    const uint32_t eff_lf_s = lf_s > e.last_frame ? lf_s : e.last_frame;
                    const bool dormant = cur_pres32 - eff_lf_s > 1u || !recorder_->HasDirtyPageTracking();
                    if (!page_dirty && !dormant && e.host_off != UINT64_MAX && e.sz > sz && e.sz <= 33554432ull &&
                        cpu_va + e.sz < 0x4000000000ull && !recorder_->IsDirtyPageRange(cpu_va, e.sz) &&
                        gpu::GeometryResidency::SamplesMatch(e, ptr)) {
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        *out_off = e.host_off;
                        return true;
                    }
                    if (!page_dirty && e.sz == sz &&
                        e.h0 == h0 && e.h1 == h1 && e.h2 == h2 && e.h3 == h3 &&
                        e.hm == hm && e.h4 == h4 && e.h5 == h5 &&
                        (!dormant || e.host_off == UINT64_MAX ||
                         std::memcmp(vtx_ring.MappedBase() + e.host_off, ptr, static_cast<size_t>(sz)) == 0)) {
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        if (e.host_off != UINT64_MAX) {
                            *out_off = e.host_off;
                            return true;
                        }
                        if (!defer_promotion && ++e.stable >= 12u && sz >= 64u &&
                            s_bank_used[s_active_bank] + sz + 16u <= kStaticBankSize) {
                            const size_t bank_base = static_cast<size_t>(s_active_bank) * kStaticBankSize;
                            const size_t align_rel = (s_bank_used[s_active_bank] + 15u) & ~15ull;
                            const size_t abs_off = bank_base + align_rel;
                            if (!vtx_ring.EnsureRangeCommitted(abs_off, static_cast<size_t>(sz))) {
                                defer_promotion = true;
                                return false;
                            }
                            recorder_->QueuePendingVtxCopy(vtx_ring.MappedBase() + abs_off, ptr, static_cast<size_t>(sz));
                            e.host_off = abs_off;
                            s_bank_used[s_active_bank] = align_rel + static_cast<size_t>(sz);
                            recorder_->SetStaticVtxBankUsage(kStaticBankSize, s_bank_used[0], s_bank_used[1]);
                            *out_off = abs_off;
                            return true;
                        }
                        return false;
                    }
                    // Contents, dirty page, or size changed at this VA: dynamic VB — invalidate stale static cache entry!
                    e = {cpu_va, sz, UINT64_MAX, h0, h1, h2, h3, hm, h4, h5, 0, cur_pres32};
                    s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                    return false;
                }
            }
            for (uint32_t w = 0; w < 2u; ++w) {
                const uint32_t idx = (slot0 + w) & 16383u;
                auto& e = s_static_vb[idx];
                const uint32_t lf = s_static_vb_last_frame[idx].load(std::memory_order_relaxed);
                const uint32_t eff_lf = lf > e.last_frame ? lf : e.last_frame;
                if (e.host_off == UINT64_MAX || e.cpu_va == 0 || (eff_lf + 120u < cur_pres32)) {
                    e = {cpu_va, sz, UINT64_MAX, h0, h1, h2, h3, hm, h4, h5, 0, cur_pres32};
                    s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                    break;
                }
            }
            return false;
        };
        if (!geometry_) geometry_ = std::make_unique<gpu::GeometryPlan>();
        auto& geometry = *geometry_;
        using CachedDrawVb = gpu::GeometryPlan::CachedDrawVb;
        static uint64_t s_hinted_pid_bits[512]{};
        if (new_draw_session) {
            std::memset(plan.indices, 0, sizeof(plan.indices));
            std::fill_n(plan.index_plan.slots, gpu::IndexPlan::kSlots, gpu::IndexPlan::Slot{});
            std::memset(s_hinted_pid_bits, 0, sizeof(s_hinted_pid_bits));
        }
        recorder_->SetGpuTlbEpoch(gpu_tlb_epoch_.load(std::memory_order_acquire));
        if (frame.shader_cache_invalidated) {
            recorder_->MarkShaderCacheInvalidated();
        }
        auto translate_verify_cb = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
        };
        uint32_t gfx_shaders_evicted = 0u;
        const uint64_t verify_begin = platform::NowNs();
        (void)recorder_->VerifyCachedShaders(fastmem_base_, translate_verify_cb, this,
                                             frame.shader_cache_invalidated, &gfx_shaders_evicted);
        timeline::Set(pres_num, timeline::ShaderVerifyNs, platform::NowNs() - verify_begin);
        const bool shaders_evicted = (gfx_shaders_evicted > 0u);
        if (shaders_evicted) {
            std::memset(s_pipe_l1, 0, sizeof(s_pipe_l1));
            std::memset(s_pipe_l1_rr, 0, sizeof(s_pipe_l1_rr));
            std::memset(s_hinted_pid_bits, 0, sizeof(s_hinted_pid_bits));
            plan.planned = 0u;
        }
        if (geometry.records.size() < draws.size()) geometry.records.resize(draws.size());
        const auto pso_stats_frame_start = shader::GetGlobalPsoCompileStats();
        std::atomic<uint32_t> cold_pipe_cnt{0u};
        const bool usable = !new_draw_session && !reset_static_vb_transition && !shaders_evicted &&
            plan.source == draws.data() && plan.resources == dresources.data() &&
            plan.planned <= draws.size() && plan.planned <= dresources.size();
        const auto epoch = gpu_tlb_epoch_.load(std::memory_order_acquire);
        const bool translated = usable && plan.map_epoch == epoch &&
                                plan.map_count == gpu_map_count_.load(std::memory_order_acquire);
        bool allow_gw_vb_skip = draws.size() >= 64u && dresources.size() >= 64u &&
                                (!dbg_state_ || dbg_state_->req_mframe.load(std::memory_order_acquire) == 0u);
        if (allow_gw_vb_skip) {
            pthread_mutex_lock(&remap_inval_mtx_);
            allow_gw_vb_skip = pending_remap_tex_invals_.empty();
            pthread_mutex_unlock(&remap_inval_mtx_);
        }
        recorder_->ResetSkippedGwVbThisFrame(allow_gw_vb_skip ? draws.size() : 0u);
        VertexPreflight::Context vb_ctx{
            this, fastmem_base_, {draws.data(), dresources.data(), static_cast<uint32_t>(dresources.size())},
            draws.data(), geometry.records.data(), &plan, &cold_pipe_cnt, rec_dyn13, rec_dyn_vi, rec_eds3_mask,
            usable ? plan.planned : 0u, translated, pres_num, epoch, static_cast<uint32_t>(draws.size()),
            allow_gw_vb_skip};
        static_assert(gpu::Stage1FrontEnd::kDrawCapacity <= gpu::GeometryPlan::kSlots);
        if (translated && geometry.prefix && geometry.prefix <= plan.planned &&
            plan.planned <= gpu::GeometryPlan::kSlots) vb_ctx.confirmed = geometry.confirmed;
        // Publish any non-blocking background Stage-A shaders that completed during the previous frame
        // BEFORE PrepareVertices runs (~20 ns atomic no-op when none finished).
        (void)recorder_->DrainCompletedAsyncPipelines(
            nullptr, gpu::ParallelRecorder::AsyncDrainMode::PollOnly);
        const uint64_t t_pfor0 = platform::NowNs();
        if (translated && plan.index_plan.count)
            recorder_->RunParallelFor(plan.index_plan.count, ValidateIndices, &vb_ctx);
        const uint64_t t_indices = platform::NowNs();
        recorder_->RunParallelFor(static_cast<uint32_t>(draws.size()), PrepareVertices<false>, &vb_ctx);
        const uint64_t t_pfor1 = platform::NowNs();
        uint32_t reused_pipelines = 0, reused_geometry = 0;
        uint64_t scanned_indices = 0, reused_indices = 0;
        for (const auto& c : vb_ctx.counts) {
            reused_pipelines += c.pipelines;
            reused_geometry += c.geometry;
            scanned_indices += c.scanned;
            reused_indices += c.reused;
        }
        timeline::Set(pres_num, timeline::PrefixDraws, plan.planned);
        timeline::Set(pres_num, timeline::PrefixNs, plan.elapsed_ns);
        timeline::Set(pres_num, timeline::PrefixPipelines, reused_pipelines);
        timeline::Set(pres_num, timeline::PrefixGeometry, reused_geometry);
        timeline::Set(pres_num, timeline::PrefixConstants, translated ? plan.constants.count : 0u);
        timeline::Set(pres_num, timeline::IndexRanges, translated ? plan.index_plan.count : 0u);
        timeline::Set(pres_num, timeline::IndexCheckNs, t_indices - t_pfor0);
        timeline::Set(pres_num, timeline::IndexScannedBytes, scanned_indices);
        timeline::Set(pres_num, timeline::IndexReusedBytes, reused_indices);
        timeline::Set(pres_num, timeline::VertexCheckNs, t_pfor1 - t_pfor0);
        auto translate_cb = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
        };
        auto translate_ts_cb = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<const IpcHle*>(u)->TranslateGpuVaLockFree(gva);
        };
        uint64_t pipe_ns_acc = 0;
        size_t missing_pipeline_draws = 0;
        // Prepare independent pipelines concurrently, then publish and resolve all pending
        // draws before vertex slicing. An uncompiled pipeline is not a missing draw.
        if (cold_pipe_cnt.load(std::memory_order_relaxed) > 0u) {
            const auto cold_begin = platform::NowNs();
            auto resolve_cold = [&](bool queue) {
                size_t pending = 0;
                for (size_t di = 0; di < draws.size(); ++di) {
                    auto& d = draws[di];
                    if (d.pipeline_id != 0 || d.vs_gpu_va == 0) continue;
                    auto* dr = (di < dresources.size()) ? &dresources[di] : nullptr;
                    const bool have_pc = (d.pass_index < npass_c);
                    const bool is_depth_only = have_pc ? s_pfmt[d.pass_index].is_depth_only : false;
                    const bool is_mesh_d = (dr != nullptr && dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0);
                    if (is_mesh_d && d.fs_gpu_va == 0 && !is_depth_only) continue;
                    const uint64_t gs_va = (dr != nullptr && !dr->is_mesh_draw) ? dr->gs_gpu_va : 0ull;
                    const uint64_t fmt_sig = have_pc ? s_pfmt[d.pass_index].fmt_sig : 0ull;
                    const bool is_swap = have_pc ? s_pfmt[d.pass_index].is_swap : false;
                    // Stage A (SASS->SPIR-V + reflection) joins cleanly before rendering, so all
                    // graphics/swapchain/mesh passes can safely run across the 6 Stage-A workers.
                    const bool allow_async = queue && have_pc;
                    const uint32_t rt_cnt = have_pc ? s_pfmt[d.pass_index].rt_cnt : 1u;
                    const VkFormat* att_fmts = (have_pc && rt_cnt > 0u) ? s_pfmt[d.pass_index].att : nullptr;
                    const VkFormat fmt_ovr = (att_fmts != nullptr) ? att_fmts[0] : VK_FORMAT_UNDEFINED;
                    const VkFormat dfmt = have_pc ? s_pfmt[d.pass_index].dfmt : VK_FORMAT_D32_SFLOAT_S8_UINT;
                    const uint8_t msaa_n = have_pc ? s_pfmt[d.pass_index].msaa_samples : 1u;
                    const bool zeta_has_stencil = have_pc
                        ? ((frame_passes[d.pass_index].zeta_va != 0ull) &&
                           gpu::tegra::ZetaFormatHasStencil(frame_passes[d.pass_index].zeta_fmt))
                        : true;
                    const auto* st_ptr = dr ? &dr->State() : nullptr;
                    d.pipeline_id = recorder_->ResolveSwitch2Pipeline(
                        fastmem_base_, d.vs_gpu_va, d.fs_gpu_va,
                        translate_cb, this,
                        st_ptr ? st_ptr->vtx_attrib_regs : nullptr,
                        st_ptr ? st_ptr->vb_stride : nullptr,
                        d.topology, d.draw_flags, is_swap, dr, rt_cnt, fmt_ovr,
                        att_fmts, dfmt, allow_async, translate_ts_cb, msaa_n, zeta_has_stencil);
                    if (!d.pipeline_id) {
                        ++pending;
                        continue;
                    }
                    const auto* cp_v = d.pipeline_id ? recorder_->FindPipelineById(d.pipeline_id) : nullptr;
                    if (dr != nullptr && d.pipeline_id != 0 && (!dr->is_mesh_draw || (dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0))) {
                        const auto& st = dr->State();
                        const bool is_mesh = dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0;
                        const uint64_t vs_key = is_mesh ? (dr->mesh->mesh_gpu_va | 1ull) : d.vs_gpu_va;
                        const uint64_t gs_key = is_mesh ? dr->mesh->task_gpu_va : gs_va;
                        const bool dyn_topo = rec_dyn13 && !is_mesh && gs_key == 0;
                        const bool dyn_vi_eff = rec_dyn_vi && !is_mesh;
                        const bool eds3_blend = (rec_eds3_mask & gpu::VkContext::kEds3Blend) != 0u;
                        const bool eds3_cmask = (rec_eds3_mask & gpu::VkContext::kEds3ColorWriteMask) != 0u;
                        const bool eds3_dclamp = (rec_eds3_mask & gpu::VkContext::kEds3DepthClamp) != 0u;
                        const bool eds3_a2c = (rec_eds3_mask & gpu::VkContext::kEds3AlphaToCoverage) != 0u;
                        const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u) | 0x08000000u;
                        const uint32_t k_flags = (d.draw_flags & (rec_dyn13 ? 0x80000400u : 0xFFFFFFFEu)) |
                                                 dr->f2i_nan_indefinite;
                        const uint32_t k_stencil = rec_dyn13 ? (st.stencil_state & stencil_static_mask) : st.stencil_state;
                        const uint32_t k_cmask = eds3_cmask ? 0u : st.color_mask_packed;
                        auto topo_class_key = [](uint32_t t) -> uint32_t {
                            if (t == 0u) return 0xFu;
                            if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
                            if (t == 14u) return 0xDu;
                            return 0u;
                        };
                        const uint32_t k_topo = dyn_topo ? topo_class_key(d.topology) : d.topology;
                        uint32_t ps_bits = 0u;
                        if (d.topology == 0u) std::memcpy(&ps_bits, &st.point_size, 4);
                        const uint32_t hle_bank = (dr->hle_bv_off != UINT32_MAX || dr->hle_bi_off != UINT32_MAX) ? dr->hle_cb_bank : 0u;
                        const uint16_t k_inst = dyn_vi_eff ? 0u : st.vb_instanced_mask;
                        const uint64_t vi_key = dyn_vi_eff ? (st.vi_gen ? st.vi_type_key : gpu::tegra::PackVtxAttribTypeKey(st.vtx_attrib_regs)) : 0ull;
                        const uint32_t extra_h = k_cmask ^ k_stencil ^ (eds3_blend ? 0u : st.rt_blend[0]) ^
                                                 static_cast<uint32_t>(gs_key >> 8) ^
                                                 static_cast<uint32_t>(fmt_sig ^ (fmt_sig >> 32)) ^
                                                 static_cast<uint32_t>(vi_key ^ (vi_key >> 32)) ^
                                                 ps_bits ^
                                                 (dr->hle_bi_off != UINT32_MAX ? (dr->hle_bi_off * 31u + hle_bank + 1u) : 0u) ^
                                                 (static_cast<uint32_t>(k_inst) << 11) ^
                                                 (is_mesh ? (dr->mesh->mesh_regs[0] ^ dr->mesh->mesh_regs[1] ^ 0x5Au) : 0u);
                        const uint32_t l1_slot = static_cast<uint32_t>(
                            ((vs_key >> 8) ^ (d.fs_gpu_va >> 8) ^ k_flags ^ k_topo ^ extra_h) & 2047u);
                        uint32_t way = (s_pipe_l1[l1_slot][0].pid == 0) ? 0u
                                       : ((s_pipe_l1[l1_slot][1].pid == 0) ? 1u
                                                                           : (s_pipe_l1_rr[l1_slot]++ & 1u));
                        auto& pe = s_pipe_l1[l1_slot][way];
                        pe.vs_va = vs_key;
                        pe.gs_va = gs_key;
                        pe.fs_va = d.fs_gpu_va;
                        pe.fmt_sig = fmt_sig;
                        pe.vi_key = vi_key;
                        pe.draw_flags = k_flags;
                        pe.topo = k_topo;
                        pe.vbm = dyn_vi_eff ? 0u : dr->vb_valid_mask;
                        pe.cmask = k_cmask;
                        pe.stencil = k_stencil;
                        pe.point_size_bits = ps_bits;
                        pe.hle_cb_bank = hle_bank;
                        pe.hle_bv_off = dr->hle_bv_off;
                        pe.hle_bi_off = dr->hle_bi_off;
                        pe.inst_mask = k_inst;
                        pe.rt_cnt = static_cast<uint8_t>(rt_cnt);
                        std::memcpy(pe.rt_blend, st.rt_blend, sizeof(pe.rt_blend));
                        if (is_mesh) {
                            pe.vstr[0] = dr->mesh->mesh_regs[0];
                            pe.vstr[1] = dr->mesh->mesh_regs[1];
                            pe.vstr[2] = dr->mesh->mesh_regs[2];
                        } else if (!dyn_vi_eff) {
                            std::memcpy(pe.vattr, st.vtx_attrib_regs, sizeof(pe.vattr));
                            std::memcpy(pe.vstr, st.vb_stride, sizeof(pe.vstr));
                        }
                        pe.uses_vertex_id = (cp_v == nullptr || cp_v->uses_vertex_id);
                        pe.pid = d.pipeline_id;
                    }
                    if (d.pipeline_id > 0u && d.pipeline_id < 32768u &&
                        ((s_hinted_pid_bits[d.pipeline_id >> 6] >> (d.pipeline_id & 63u)) & 1ull) == 0ull) {
                        if (cp_v != nullptr) {
                            s_hinted_pid_bits[d.pipeline_id >> 6] |= (1ull << (d.pipeline_id & 63u));
                            const uint64_t hk_vs = (dr && dr->is_mesh_draw && dr->mesh) ? (dr->mesh->mesh_gpu_va | 1ull) : d.vs_gpu_va;
                            const uint64_t hk_gs = (dr && dr->is_mesh_draw && dr->mesh) ? dr->mesh->task_gpu_va : gs_va;
                            stage1_->EnqueueShaderCbufHints(hk_vs, d.fs_gpu_va,
                                                            cp_v->cbuf_need_mask, cp_v->cbuf_need_sizes, hk_gs);
                        }
                    }
                    auto& cdv = geometry.records[di];
                    const bool has_non_inst_vb_snap =
                        (dr != nullptr && dr->vb_snap != nullptr &&
                         (dr->vb_snap->vb_mask & static_cast<uint16_t>(~dr->State().vb_instanced_mask)) != 0u);
                    if (dr != nullptr && cp_v != nullptr && !cp_v->uses_vertex_id && cdv.cand_vb_bias > 0 &&
                        !has_non_inst_vb_snap && static_cast<uint64_t>(cdv.cand_vb_bias) < cdv.mv) {
                        const auto& st_b = dr->State();
                        cdv.vb_vertex_bias = cdv.cand_vb_bias;
                        const uint64_t elem_cnt = cdv.mv - static_cast<uint64_t>(cdv.cand_vb_bias);
                        uint32_t vm_b = cdv.vb_mask & static_cast<uint16_t>(~st_b.vb_instanced_mask);
                        while (vm_b != 0) {
                            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm_b));
                            vm_b &= vm_b - 1u;
                            const uint64_t vgva = dr->vb_gpu_va[s] + static_cast<uint64_t>(cdv.cand_vb_bias) * st_b.vb_stride[s];
                            uint64_t vb_contig = 0;
                            const uint64_t cpu_va = TranslateGpuVaSpan(vgva, &vb_contig);
                            if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                                uint64_t vbytes = (st_b.vb_stride[s] == 0u)
                                                      ? static_cast<uint64_t>(gpu::tegra::ZeroStrideStreamBytes(
                                                            st_b.vtx_attrib_regs, s, gpu::kMaxVtxAttribs))
                                                      : (static_cast<uint64_t>(st_b.vb_stride[s]) * elem_cnt);
                                if (vbytes == 0) vbytes = st_b.vb_stride[s] * 64ull;
                                if (vbytes > 33554432ull) vbytes = 33554432ull;
                                bool is_split = false;
                                if (vb_contig < vbytes) {
                                    uint64_t next_span = 0;
                                    const uint64_t next_m = TranslateGpuVaSpan(vgva + vb_contig, &next_span);
                                    if (next_m < 0x100000ull || next_span == 0) {
                                        vbytes = vb_contig;
                                    } else {
                                        is_split = true;
                                    }
                                }
                                cdv.vb[s].cpu = cpu_va;
                                cdv.vb[s].bytes = static_cast<uint32_t>(vbytes);
                                cdv.vb[s].sub_off = 0u;
                                if (is_split) cdv.vb_split_mask |= static_cast<uint16_t>(1u << s);
                                else cdv.vb_split_mask &= static_cast<uint16_t>(~(1u << s));
                            }
                        }
                    }
                }
                return pending;
            };
            const size_t pending = resolve_cold(true);
            if (pending) {
                const auto start = platform::NowNs();
                using Drain = gpu::ParallelRecorder::AsyncDrainMode;
                const bool required = HOT_PARAM(pso_zero_omission) != 0;
                const size_t published = recorder_->DrainCompletedAsyncPipelines(
                    nullptr, required ? Drain::WaitAll : Drain::WaitSync);
                const size_t missing = (required || published) ? resolve_cold(false) : pending;
                missing_pipeline_draws = missing;
                if (published) {
                    static uint32_t reports = 0;
                    if (reports++ < 32u || (reports % 300u) == 0)
                        platform::Log("gpu_rec: cold pipelines frame=%llu draws=%zu published=%zu unresolved=%zu wait=%.2f ms",
                                      static_cast<unsigned long long>(pres_num), pending, published, missing,
                                      (platform::NowNs() - start) / 1e6);
                }
            }
            recorder_->BeginPendingPipelineBuilds();
            pipe_ns_acc = platform::NowNs() - cold_begin;
        }
        auto alloc_dyn_vtx = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off) -> bool {
            void* dcpu = nullptr;
            uint64_t hva = 0;
            const size_t align = (sz >= 4096u) ? 64u : 16u;
            if (!vtx_ring.Allocate(static_cast<size_t>(sz), align, &dcpu, &hva)) {
                static uint32_t s_vtx_ovf = 0;
                if (++s_vtx_ovf <= 8u) {
                    platform::Log("vtx_ring: DYN OVERFLOW f%llu need=%llu used=%zu/%zu",
                                  static_cast<unsigned long long>(pres_num),
                                  static_cast<unsigned long long>(sz),
                                  vtx_ring.UsedBytes(), vtx_ring.Capacity());
                }
                return false;
            }
            recorder_->QueuePendingVtxCopy(static_cast<uint8_t*>(dcpu), fastmem_base_ + cpu_va, static_cast<size_t>(sz));
            *out_off = hva - vtx_base;
            ++dbg_dyn_copies;
            dbg_dyn_bytes += sz;
            return true;
        };
        // Page-straddling GPU-VA vertex buffer upload: copies across non-contiguous GMMU page mappings
        // and queues any unmapped tail for zero-fill by the recording workers.
        auto alloc_dyn_vtx_gva = [&](uint64_t gva, uint64_t sz, uint64_t* out_off) -> bool {
            void* dcpu = nullptr;
            uint64_t hva = 0;
            const size_t align = (sz >= 4096u) ? 64u : 16u;
            if (!vtx_ring.Allocate(static_cast<size_t>(sz), align, &dcpu, &hva)) {
                return false;
            }
            auto* dst = static_cast<uint8_t*>(dcpu);
            uint64_t done = 0;
            while (done < sz) {
                uint64_t span = 0;
                const uint64_t scpu = TranslateGpuVaSpan(gva + done, &span);
                if (scpu < 0x100000ull || scpu >= 0x4000000000ull || span == 0) {
                    recorder_->QueuePendingVtxZero(dst + done, static_cast<size_t>(sz - done));
                    break;
                }
                const uint64_t take = (sz - done < span) ? (sz - done) : span;
                recorder_->QueuePendingVtxCopy(dst + done, fastmem_base_ + scpu, static_cast<size_t>(take));
                done += take;
            }
            *out_off = hva - vtx_base;
            ++dbg_dyn_copies;
            dbg_dyn_bytes += sz;
            return true;
        };
        struct SplitGpuVbSpan {
            uint64_t gva;
            uint64_t end;
            uint64_t host_off;
        };
        static std::vector<SplitGpuVbSpan> s_split_spans;
        static std::vector<SplitGpuVbSpan> s_split_roots;
        s_split_spans.clear();
        s_split_roots.clear();
        auto upload_dedup_gva = [&](uint64_t gva, uint64_t sz, uint64_t* out_off) -> bool {
            if (!s_split_roots.empty() && sz > 0ull && gva <= UINT64_MAX - sz) {
                const uint64_t end = gva + sz;
                auto it = std::upper_bound(
                    s_split_roots.begin(), s_split_roots.end(), gva,
                    [](uint64_t key_va, const SplitGpuVbSpan& r) { return key_va < r.gva; });
                if (it != s_split_roots.begin()) {
                    --it;
                    if (it->host_off != UINT64_MAX && gva >= it->gva && end <= it->end) {
                        *out_off = it->host_off + (gva - it->gva);
                        return true;
                    }
                }
            }
            const uint64_t key = gva | (1ull << 63);
            const uint32_t slot = geometry.Hash(gva);
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t i = (slot + p) & geometry.kMask;
                if (geometry.table[i].epoch == geometry.epoch && geometry.table[i].cpu_va == key) {
                    if (geometry.table[i].copied && geometry.table[i].sz >= sz) {
                        *out_off = geometry.table[i].host_off;
                        return true;
                    }
                    uint64_t doff = 0;
                    if (!alloc_dyn_vtx_gva(gva, sz, &doff)) return false;
                    geometry.table[i] = {key, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                    *out_off = doff;
                    return true;
                }
                if (geometry.table[i].epoch != geometry.epoch) {
                    uint64_t doff = 0;
                    if (!alloc_dyn_vtx_gva(gva, sz, &doff)) return false;
                    geometry.table[i] = {key, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                    *out_off = doff;
                    return true;
                }
            }
            return alloc_dyn_vtx_gva(gva, sz, out_off);
        };
        const uint64_t t_res0 = platform::NowNs();
        uint32_t capture_seq_idx = 0u;
        uint32_t capture_seq_total = 1u;
        bool capture_seq_triggered_delta = false;
        const bool has_stage1_capture = !frame.stage1_capture.Empty();
        const bool had_midframe_flush =
            (flushed.passes > 0u || flushed.draws > 0u || flushed.computes > 0u);
        const uint32_t capture_request =
            (!is_flush && dbg_state_)
                ? dbg_state_->SelectMframe(pres_num, frame.passes, has_stage1_capture,
                                           &capture_seq_idx, &capture_seq_total,
                                           &capture_seq_triggered_delta, had_midframe_flush)
                : 0;
        const bool do_capture = (capture_request != 0u);
        const bool is_mseq_capture = do_capture && (capture_seq_total > 1u);
        const bool static_vb_enabled =
            !dbg_state_ || dbg_state_->flag_vtx_static.load(std::memory_order_relaxed) != 0u;
        auto& residency = plan.residency;
        residency.Begin({static_vb_enabled ? &geometry : nullptr, s_static_vb, s_static_vb_last_frame,
                         fastmem_base_, vtx_ring.MappedBase(), cur_pres32, recorder_->HasDirtyPageTracking()},
                        recorder_->ReadbackRevision());
        plan.validated = !do_capture && vb_ctx.confirmed && draws.size() == dresources.size()
                             ? plan.planned : 0u;
        const bool split = !do_capture && draws.size() >= 256u &&
                           draws.size() == dresources.size() && ScheduleGeometry();
        // Publish shader requirements before the compute lane can extend the pipeline cache.
        for (size_t di = 0; di < draws.size(); ++di) {
            const uint32_t pid = draws[di].pipeline_id;
            if (pid == 0) continue;
            if (pid < 32768u && ((s_hinted_pid_bits[pid >> 6] >> (pid & 63u)) & 1ull) == 0ull) {
                if (const auto* cp_h = recorder_->FindPipelineById(pid)) {
                    s_hinted_pid_bits[pid >> 6] |= (1ull << (pid & 63u));
                    const auto* dr_h = (di < dresources.size()) ? &dresources[di] : nullptr;
                    const uint64_t hk_vs = (dr_h && dr_h->is_mesh_draw && dr_h->mesh) ? (dr_h->mesh->mesh_gpu_va | 1ull) : draws[di].vs_gpu_va;
                    const uint64_t hk_gs = (dr_h && dr_h->is_mesh_draw && dr_h->mesh) ? dr_h->mesh->task_gpu_va : (dr_h ? dr_h->gs_gpu_va : 0ull);
                    stage1_->EnqueueShaderCbufHints(hk_vs, draws[di].fs_gpu_va,
                                                    cp_h->cbuf_need_mask, cp_h->cbuf_need_sizes, hk_gs);
                }
            }
        }
        // Only the renderer publishes ring offsets or queues transfers.
        // The helper may read committed ranges under a readback generation.
        struct VbAssignCtx {
            const gpu::DrawPacket* draws;
            gpu::DrawResources* dres;
            size_t dres_size;
            const CachedDrawVb* cdvs;
            const gpu::GeometryPlan::VbDedupSlot* table;
            const gpu::ParallelRecorder* recorder;
            bool force_vb_limits;
        } va_ctx{};
        auto vb_assign_range = [](uint32_t begin, uint32_t end, void* u, gpu::VbPointChecks* points) {
            const auto* c = static_cast<const VbAssignCtx*>(u);
            const auto* rec = c->recorder;
            for (uint32_t di = begin; di < end; ++di) {
                if (points) points->draws[di - begin] = {};
                if (__builtin_expect(di + 2u < end, 1)) {
                    __builtin_prefetch(&c->cdvs[di + 2u], 0, 1);
                    __builtin_prefetch(&c->dres[di + 2u], 1, 1);
                }
                if (c->draws[di].pipeline_id == 0 || di >= c->dres_size) continue;
                const auto& cdv = c->cdvs[di];
                if (cdv.needs_serial != 0u) continue;
                auto& dr = c->dres[di];
                dr.vb_vertex_bias = cdv.vb_vertex_bias;
                const bool can_exact_lim =
                    dr.indexed && dr.indirect_gpu_va == 0 && cdv.ib_has_minmax != 0u && cdv.mv > 0ull;
                dr.indexed_mv = (can_exact_lim && cdv.mv <= 0xFFFFFFFFull) ? static_cast<uint32_t>(cdv.mv) : 0u;
                bool need_lim = c->force_vb_limits || dr.has_vb_limits;
                const bool has_bias = (cdv.vb_vertex_bias > 0);
                const gpu::DrawRenderState* dst_va_ptr = (has_bias || (can_exact_lim && need_lim)) ? &dr.State() : nullptr;
                uint32_t vm = cdv.vb_mask;
                while (vm != 0) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    const auto& ds = c->table[cdv.vb[s].slot];
                    if (ds.copied) {
                        dr.host_vb_off[s] = ds.host_off + cdv.vb[s].sub_off;
                    } else {
                        dr.host_vb_off[s] = UINT64_MAX - 1ull;
                        need_lim = true;
                    }
                    if (can_exact_lim && !need_lim && rec != nullptr) {
                        uint64_t bias_b = 0ull;
                        if (__builtin_expect(has_bias, 0) &&
                            (dst_va_ptr->vb_instanced_mask & (1u << s)) == 0u) {
                            bias_b = static_cast<uint64_t>(cdv.vb_vertex_bias) * dst_va_ptr->vb_stride[s];
                        }
                        const uint64_t address = dr.vb_gpu_va[s] + bias_b;
                        const auto test = [rec](uint64_t gva) { return rec->MayPointHitGpuWrittenFast(gva); };
                        need_lim = points ? points->MayHit(s, address, test) : test(address);
                        if (points) points->draws[di - begin].Record(s, need_lim);
                    }
                }
                if (can_exact_lim && need_lim) {
                    if (!dr.has_vb_limits) {
                        std::memset(dr.vb_limit_bytes, 0, sizeof(dr.vb_limit_bytes));
                        dr.has_vb_limits = true;
                    }
                    if (dst_va_ptr == nullptr) dst_va_ptr = &dr.State();
                    const auto& dst_va = *dst_va_ptr;
                    uint32_t lm = cdv.vb_mask;
                    while (lm != 0u) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(lm));
                        lm &= lm - 1u;
                        if (dr.vb_limit_bytes[s] == 0u &&
                            (dst_va.vb_instanced_mask & (1u << s)) == 0u &&
                            dst_va.vb_stride[s] > 0u) {
                            const uint64_t exact_b = cdv.mv * static_cast<uint64_t>(dst_va.vb_stride[s]);
                            dr.vb_limit_bytes[s] = static_cast<uint32_t>(exact_b > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_b);
                        }
                    }
                }
                if (cdv.ib_dedup_slot != UINT16_MAX) {
                    const auto& ids = c->table[cdv.ib_dedup_slot];
                    if (ids.copied) {
                        dr.host_ib_off = ids.host_off;
                    }
                }
            }
        };
        bool geometry_published = false;
        auto publish_geometry = [&] {
            if (geometry_published) return;
            if (split) JoinGeometry(pres_num);
            else geometry.Build(draws, plan.validated);
            const bool residency_probed = static_vb_enabled && geometry.roots.size() >= 64u;
            if (residency_probed) {
                const auto done = residency.Accept(recorder_->ReadbackRevision());
                const auto n = static_cast<uint32_t>(geometry.roots.size());
                struct Remaining {
                    gpu::GeometryResidency& lookup;
                    const gpu::ParallelRecorder& recorder;
                    uint32_t accepted;
                } rest{residency, *recorder_, done};
                recorder_->RunParallelFor(n, [](uint32_t begin, uint32_t end, uint32_t, void* u) {
                    auto& r = *static_cast<Remaining*>(u);
                    r.lookup.Finish(begin, end, r.accepted, [&](uint64_t cpu, uint64_t bytes) {
                        return r.recorder.IsDirtyPageRange(cpu, bytes);
                    });
                }, &rest);
                timeline::Set(pres_num, timeline::GeometryRoots, n);
                timeline::Set(pres_num, timeline::GeometryProbed, done);
            }
            auto upload_dedup = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off) -> bool {
                const uint32_t slot = geometry.Hash(cpu_va);
                for (uint32_t p = 0; p < 16u; ++p) {
                    const uint32_t i = (slot + p) & geometry.kMask;
                    if (geometry.table[i].epoch == geometry.epoch && geometry.table[i].cpu_va == cpu_va) {
                        if (geometry.table[i].parent_slot != gpu::GeometryPlan::kNoParent) {
                            auto& root = geometry.table[geometry.table[i].parent_slot];
                            const uint64_t poff = geometry.table[i].parent_off;
                            if (poff + sz <= root.sz) {
                                if (!root.copied) {
                                    uint64_t roff = 0;
                                    if (try_static_vb(root.cpu_va, root.sz, &roff)) {
                                        root.host_off = roff;
                                        root.copied = 1u;
                                        root.static_hit = 1u;
                                        ++dbg_static_hits;
                                    } else {
                                        if (!alloc_dyn_vtx(root.cpu_va, root.sz, &roff)) return false;
                                        root.host_off = roff;
                                        root.copied = 1u;
                                    }
                                }
                                *out_off = root.host_off + poff;
                                return true;
                            }
                        }
                        if (!geometry.table[i].copied || geometry.table[i].sz < sz) {
                            const uint64_t copy_sz = geometry.table[i].sz > sz ? geometry.table[i].sz : sz;
                            uint64_t soff = 0;
                            if (try_static_vb(cpu_va, copy_sz, &soff)) {
                                geometry.table[i].host_off = soff;
                                geometry.table[i].sz = static_cast<uint32_t>(copy_sz);
                                geometry.table[i].copied = 1u;
                                ++dbg_static_hits;
                            } else {
                                uint64_t doff = 0;
                                if (!alloc_dyn_vtx(cpu_va, copy_sz, &doff)) return false;
                                geometry.table[i].host_off = doff;
                                geometry.table[i].sz = static_cast<uint32_t>(copy_sz);
                                geometry.table[i].copied = 1u;
                            }
                        }
                        *out_off = geometry.table[i].host_off;
                        return true;
                    }
                    if (geometry.table[i].epoch != geometry.epoch) {
                        uint64_t soff = 0;
                        if (try_static_vb(cpu_va, sz, &soff)) {
                            geometry.table[i] = {cpu_va, soff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 1u};
                            *out_off = soff;
                            ++dbg_static_hits;
                            return true;
                        }
                        uint64_t doff = 0;
                        if (!alloc_dyn_vtx(cpu_va, sz, &doff)) return false;
                        geometry.table[i] = {cpu_va, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                        *out_off = doff;
                        return true;
                    }
                }
                uint64_t soff = 0;
                if (try_static_vb(cpu_va, sz, &soff)) {
                    *out_off = soff;
                    ++dbg_static_hits;
                    return true;
                }
                return alloc_dyn_vtx(cpu_va, sz, out_off);
            };

            // All accepted offsets are pinned for this frame before a
            // colliding miss can reuse a dormant static slot.
            const size_t n_roots = geometry.roots.size();
            uint32_t resident_hits = 0u;
            for (size_t ri = 0; ri < n_roots; ++ri) {
                if (ri + 8u < n_roots &&
                    (!residency_probed || residency.matches[ri + 8u] == gpu::GeometryResidency::kMiss)) {
                    const auto& pr = geometry.table[geometry.roots[ri + 8u]];
                    __builtin_prefetch(&pr, 1, 1);
                    __builtin_prefetch(&s_static_vb[gpu::GeometryResidency::Hash(pr.cpu_va)], 0, 1);
                }
                if (residency_probed && residency.matches[ri] != gpu::GeometryResidency::kMiss) {
                    ++resident_hits;
                    continue;
                }
                auto& root = geometry.table[geometry.roots[ri]];
                if (!root.copied && root.sz > 0u) {
                    uint64_t roff = 0;
                    const uint8_t ms = residency_probed ? residency.miss_state[ri] : gpu::GeometryResidency::kMissNone;
                    const bool has_pre = (ms == gpu::GeometryResidency::kMissCleanSampled ||
                                          ms == gpu::GeometryResidency::kMissCleanNotInTable);
                    if (ms != gpu::GeometryResidency::kMissSkipStatic &&
                        try_static_vb(root.cpu_va, root.sz, &roff,
                                      has_pre ? &residency.miss_samples[ri] : nullptr,
                                      ms == gpu::GeometryResidency::kMissCleanNotInTable)) {
                        root.host_off = roff;
                        root.copied = true;
                        root.static_hit = true;
                        ++dbg_static_hits;
                    } else if (alloc_dyn_vtx(root.cpu_va, root.sz, &roff)) {
                        root.host_off = roff;
                        root.copied = true;
                    }
                }
            }
            if (residency_probed) {
                dbg_static_hits += resident_hits;
                timeline::Set(pres_num, timeline::GeometryResident, resident_hits);
            }
            geometry.FlattenMergedChildren();
            if (!draws.empty()) {
                const bool use_par_vb_assign = (draws.size() >= 64u && split);
                const bool force_vb_limits = do_capture || !use_par_vb_assign;
                va_ctx = {draws.data(), dresources.data(), dresources.size(),
                          geometry.records.data(), geometry.table, recorder_, force_vb_limits};
                if (use_par_vb_assign) {
                    recorder_->SetPendingVbAssign(vb_assign_range, &va_ctx);
                } else {
                    vb_assign_range(0u, static_cast<uint32_t>(draws.size()), &va_ctx, nullptr);
                }
            }
            if (!geometry.serial.empty()) {
                for (uint32_t di : geometry.serial) {
                    if (di >= draws.size() || di >= dresources.size() || draws[di].pipeline_id == 0) continue;
                    const auto& cdv = geometry.records[di];
                    uint32_t sm = cdv.vb_mask & cdv.vb_split_mask;
                    if (sm == 0u) continue;
                    const auto& dr_s = dresources[di];
                    const auto& dst_s = dr_s.State();
                    while (sm != 0u) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(sm));
                        sm &= sm - 1u;
                        if (dr_s.vb_snap != nullptr && (dr_s.vb_snap->vb_mask & (1u << s)) != 0u) continue;
                        const uint64_t req_sz = cdv.vb[s].bytes;
                        if (req_sz == 0ull) continue;
                        const uint64_t bias_b =
                            ((dst_s.vb_instanced_mask & (1u << s)) == 0u && cdv.vb_vertex_bias > 0)
                                ? (static_cast<uint64_t>(cdv.vb_vertex_bias) * dst_s.vb_stride[s])
                                : 0ull;
                        const uint64_t gva = dr_s.vb_gpu_va[s] + bias_b;
                        if (gva <= UINT64_MAX - req_sz) {
                            s_split_spans.push_back({gva, gva + req_sz, UINT64_MAX});
                        }
                    }
                }
                if (s_split_spans.size() >= 2u) {
                    std::sort(s_split_spans.begin(), s_split_spans.end(),
                              [](const SplitGpuVbSpan& a, const SplitGpuVbSpan& b) {
                                  return (a.gva != b.gva) ? (a.gva < b.gva) : (a.end > b.end);
                              });
                    uint64_t cur_lo = s_split_spans[0].gva;
                    uint64_t cur_hi = s_split_spans[0].end;
                    uint32_t merged_cnt = 1u;
                    auto emit_root = [&](uint64_t lo, uint64_t hi, uint32_t cnt) {
                        if (cnt < 2u || hi <= lo) return;
                        uint64_t roff = 0;
                        if (alloc_dyn_vtx_gva(lo, hi - lo, &roff)) {
                            s_split_roots.push_back({lo, hi, roff});
                        }
                    };
                    for (size_t k = 1u; k < s_split_spans.size(); ++k) {
                        const auto& sp = s_split_spans[k];
                        const uint64_t cand_hi = (sp.end > cur_hi) ? sp.end : cur_hi;
                        if (sp.gva < cur_hi && (cand_hi - cur_lo) <= 33554432ull) {
                            cur_hi = cand_hi;
                            ++merged_cnt;
                        } else {
                            emit_root(cur_lo, cur_hi, merged_cnt);
                            cur_lo = sp.gva;
                            cur_hi = sp.end;
                            merged_cnt = 1u;
                        }
                    }
                    emit_root(cur_lo, cur_hi, merged_cnt);
                }
            }
            for (uint32_t di : geometry.serial) {
                auto& d = draws[di];
                if (d.pipeline_id == 0) continue;
                auto* dr = (di < dresources.size()) ? &dresources[di] : nullptr;
                if (dr != nullptr) {
                    const auto& cdv = geometry.records[di];
                    dr->vb_vertex_bias = cdv.vb_vertex_bias;
                    const auto& dst = dr->State();
                    const bool can_exact_lim =
                        dr->indexed && dr->indirect_gpu_va == 0 && cdv.ib_has_minmax != 0u && cdv.mv > 0ull;
                    dr->indexed_mv = (can_exact_lim && cdv.mv <= 0xFFFFFFFFull) ? static_cast<uint32_t>(cdv.mv) : 0u;
                    if (!dr->has_vb_limits && can_exact_lim) {
                        std::memset(dr->vb_limit_bytes, 0, sizeof(dr->vb_limit_bytes));
                        dr->has_vb_limits = true;
                    }
                    uint32_t vm = cdv.vb_mask;
                    while (vm != 0) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                        vm &= vm - 1u;
                        uint64_t req_sz = cdv.vb[s].bytes;
                        if (req_sz == 0) {
                            bool found = false;
                            const uint32_t sl = geometry.Hash(cdv.vb[s].cpu);
                            for (uint32_t p = 0; p < 16u; ++p) {
                                const uint32_t idx = (sl + p) & geometry.kMask;
                                if (geometry.table[idx].epoch != geometry.epoch) break;
                                if (geometry.table[idx].cpu_va == cdv.vb[s].cpu && geometry.table[idx].sz > 0) {
                                    req_sz = geometry.table[idx].sz;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                req_sz = (dst.vb_stride[s] == 0u)
                                             ? static_cast<uint64_t>(gpu::tegra::ZeroStrideStreamBytes(
                                                   dst.vtx_attrib_regs, s, gpu::kMaxVtxAttribs))
                                             : (static_cast<uint64_t>(dst.vb_stride[s]) * 1024ull);
                            }
                        }
                        uint64_t hoff = 0;
                        const bool is_split = (cdv.vb_split_mask & (1u << s)) != 0u;
                        if (req_sz > 0) {
                            const uint64_t bias_b =
                                ((dst.vb_instanced_mask & (1u << s)) == 0u && cdv.vb_vertex_bias > 0)
                                    ? (static_cast<uint64_t>(cdv.vb_vertex_bias) * dst.vb_stride[s])
                                    : 0ull;
                            if (can_exact_lim && dr->has_vb_limits && dr->vb_limit_bytes[s] == 0u &&
                                (dst.vb_instanced_mask & (1u << s)) == 0u &&
                                dst.vb_stride[s] > 0u) {
                                const uint64_t exact_b = cdv.mv * static_cast<uint64_t>(dst.vb_stride[s]);
                                dr->vb_limit_bytes[s] = static_cast<uint32_t>(exact_b > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_b);
                            }
                            bool handled_presnap = false;
                            if (dr->vb_snap != nullptr && (dr->vb_snap->vb_mask & (1u << s)) != 0u) {
                                const uint64_t poff = dr->vb_snap->vb_off[s];
                                const uint64_t plen = dr->vb_snap->vb_len[s];
                                const auto& pbuf = frame.arenas.vb_presnap_data;
                                if (plen > 0ull && poff <= pbuf.size() && plen <= pbuf.size() - poff) {
                                    // Dedup identical (poff, plen) slices shared across draws and defer copy to
                                    // the 4 Stage 2 workers via QueuePendingVtxCopy (frame.arenas stays alive
                                    // throughout RenderFrameParallel).
                                    const uint64_t pkey = (poff << 24) ^ plen ^ (1ull << 62);
                                    const uint32_t pslot = geometry.Hash(pkey);
                                    bool dup_hit = false;
                                    for (uint32_t pr = 0; pr < 8u; ++pr) {
                                        const uint32_t ti = (pslot + pr) & geometry.kMask;
                                        auto& te = geometry.table[ti];
                                        if (te.epoch == geometry.epoch && te.cpu_va == pkey && te.copied && te.sz >= plen) {
                                            dr->host_vb_off[s] = te.host_off;
                                            dup_hit = true;
                                            break;
                                        }
                                        if (te.epoch != geometry.epoch) {
                                            void* dst_p = nullptr;
                                            uint64_t hva = 0;
                                            const size_t palign = (plen >= 4096u) ? 64u : 16u;
                                            if (vtx_ring.Allocate(static_cast<size_t>(plen), palign, &dst_p, &hva)) {
                                                recorder_->QueuePendingVtxCopy(
                                                    static_cast<uint8_t*>(dst_p), pbuf.data() + poff, static_cast<size_t>(plen));
                                                const uint64_t hoff_p = hva - vtx_base;
                                                te = {pkey, hoff_p, static_cast<uint32_t>(plen), 0u, geometry.epoch,
                                                      gpu::GeometryPlan::kNoParent, 1u, 0u};
                                                dr->host_vb_off[s] = hoff_p;
                                                ++dbg_dyn_copies;
                                                dbg_dyn_bytes += plen;
                                            } else {
                                                dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                            }
                                            dup_hit = true;
                                            break;
                                        }
                                    }
                                    if (!dup_hit) {
                                        void* dst_p = nullptr;
                                        uint64_t hva = 0;
                                        const size_t palign = (plen >= 4096u) ? 64u : 16u;
                                        if (vtx_ring.Allocate(static_cast<size_t>(plen), palign, &dst_p, &hva)) {
                                            recorder_->QueuePendingVtxCopy(
                                                static_cast<uint8_t*>(dst_p), pbuf.data() + poff, static_cast<size_t>(plen));
                                            dr->host_vb_off[s] = hva - vtx_base;
                                            ++dbg_dyn_copies;
                                            dbg_dyn_bytes += plen;
                                        } else {
                                            dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                        }
                                    }
                                    handled_presnap = true;
                                }
                            }
                            if (!handled_presnap) {
                                const bool ok = is_split ? upload_dedup_gva(dr->vb_gpu_va[s] + bias_b, req_sz, &hoff)
                                                         : upload_dedup(cdv.vb[s].cpu, req_sz, &hoff);
                                if (ok) {
                                    dr->host_vb_off[s] = hoff + cdv.vb[s].sub_off;
                                } else {
                                    dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                }
                            }
                        }
                    }
                    if (dr->vb_snap != nullptr &&
                        (dr->vb_snap->vb_mask & static_cast<uint16_t>(~dst.vb_instanced_mask)) != 0u) {
                        dr->vb_vertex_bias = 0;
                    }
                    bool handled_ib_presnap = false;
                    if (dr->vb_snap != nullptr && dr->vb_snap->ib_snap != 0u) {
                        const uint64_t ioff = dr->vb_snap->ib_off;
                        const uint64_t ilen = dr->vb_snap->ib_len;
                        const uint32_t isz = (dr->ib_format == 2u) ? 4u : ((dr->ib_format == 0u) ? 1u : 2u);
                        const uint64_t ib_skip = static_cast<uint64_t>(dr->ib_first) * isz;
                        const uint64_t need_ib = static_cast<uint64_t>(d.vertex_count) * isz;
                        const auto& pbuf = frame.arenas.vb_presnap_data;
                        if (ilen > ib_skip && (ilen - ib_skip) >= need_ib &&
                            ioff <= pbuf.size() && ilen <= pbuf.size() - ioff) {
                            const uint8_t* src_ib = pbuf.data() + ioff + ib_skip;
                            const size_t rem_ib = static_cast<size_t>(ilen - ib_skip);
                            if (dr->ib_format == 0u && d.vertex_count > 0u && d.vertex_count <= rem_ib) {
                                void* dst_p = nullptr;
                                uint64_t hva = 0;
                                if (vtx_ring.Allocate(static_cast<size_t>(d.vertex_count) * 2u, 16, &dst_p, &hva)) {
                                    auto* idx16 = static_cast<uint16_t*>(dst_p);
                                    for (uint32_t k = 0; k < d.vertex_count; ++k) idx16[k] = src_ib[k];
                                    const uint64_t ib_off = hva - vtx_base;
                                    vtx_ring.FlushCpuRange(static_cast<size_t>(ib_off),
                                                           static_cast<size_t>(d.vertex_count) * 2u);
                                    dr->host_ib_off = ib_off;
                                    dr->ib_format = gpu::kIbWidenedFromU8;
                                    handled_ib_presnap = true;
                                }
                            } else {
                                void* dst_p = nullptr;
                                uint64_t hva = 0;
                                const size_t ib_align = (rem_ib >= 4096u) ? 64u : 16u;
                                if (vtx_ring.Allocate(rem_ib, ib_align, &dst_p, &hva)) {
                                    recorder_->QueuePendingVtxCopy(
                                        static_cast<uint8_t*>(dst_p), src_ib, rem_ib);
                                    dr->host_ib_off = hva - vtx_base;
                                    handled_ib_presnap = true;
                                }
                            }
                        }
                    }
                    if (handled_ib_presnap) {
                        // Pre-snapshotted IB already uploaded directly to vtx_ring.
                    } else if (cdv.ib_bytes > 0) {
                        uint64_t hoff = 0;
                        if (upload_dedup(cdv.ib_cpu_off, cdv.ib_bytes, &hoff)) {
                            dr->host_ib_off = hoff;
                        }
                    } else if (dr->indexed && dr->ib_gpu_va != 0 && (dr->indirect_gpu_va == 0 || d.vertex_count > 0u) &&
                               dr->ib_format == 0u && d.vertex_count > 0 &&
                               (d.vertex_count <= 65536u || (cdv.ib_in_span != 0u && d.vertex_count <= 524288u))) {
                        void* dst = nullptr;
                        uint64_t hva = 0;
                        if (cdv.ib_in_span != 0u && cdv.ib_cpu >= 0x100000ull && cdv.ib_cpu < 0x4000000000ull) {
                            if (vtx_ring.Allocate(static_cast<size_t>(d.vertex_count) * 2u, 16, &dst, &hva)) {
                                auto* idx16 = static_cast<uint16_t*>(dst);
                                const uint8_t* src8 = fastmem_base_ + cdv.ib_cpu + dr->ib_first;
                                for (uint32_t k = 0; k < d.vertex_count; ++k) idx16[k] = src8[k];
                                const uint64_t ib_off = hva - vtx_base;
                                vtx_ring.FlushCpuRange(static_cast<size_t>(ib_off),
                                                       static_cast<size_t>(d.vertex_count) * 2u);
                                dr->host_ib_off = ib_off;
                                dr->ib_format = gpu::kIbWidenedFromU8;
                            }
                        } else if (cdv.ib_in_span == 0u && d.vertex_count <= 65536u && fastmem_base_ != nullptr) {
                            if (vtx_ring.Allocate(static_cast<size_t>(d.vertex_count) * 2u, 16, &dst, &hva)) {
                                auto* idx16 = static_cast<uint16_t*>(dst);
                                uint8_t tmp8[4096];
                                const uint64_t ib_gva = dr->ib_gpu_va + static_cast<uint64_t>(dr->ib_first);
                                uint32_t done = 0u;
                                bool any = false;
                                while (done < d.vertex_count) {
                                    const uint32_t n = std::min<uint32_t>(sizeof(tmp8), d.vertex_count - done);
                                    any |= gpu::ReadGuestBytesSpanZeroGaps(
                                        fastmem_base_, ib_gva + done, tmp8, n,
                                        [&](uint64_t gva, uint64_t* cg) { return TranslateGpuVaSpanTS(gva, cg, 0u); });
                                    for (uint32_t k = 0; k < n; ++k) idx16[done + k] = tmp8[k];
                                    done += n;
                                }
                                if (any) {
                                    const uint64_t ib_off = hva - vtx_base;
                                    vtx_ring.FlushCpuRange(static_cast<size_t>(ib_off),
                                                           static_cast<size_t>(d.vertex_count) * 2u);
                                    dr->host_ib_off = ib_off;
                                    dr->ib_format = gpu::kIbWidenedFromU8;
                                }
                            }
                        }
                    } else if (dr->indexed && dr->ib_gpu_va != 0 && dr->indirect_gpu_va == 0 &&
                               dr->ib_format != 0u && d.vertex_count > 0u &&
                               cdv.ib_in_span == 0u && fastmem_base_ != nullptr) {
                        const uint32_t isz = (dr->ib_format == 2u) ? 4u : 2u;
                        const uint64_t ib_bytes_clamped =
                            std::min<uint64_t>(static_cast<uint64_t>(d.vertex_count) * isz, 262144ull);
                        void* dst = nullptr;
                        uint64_t hva = 0;
                        if (vtx_ring.Allocate(static_cast<size_t>(ib_bytes_clamped), 16, &dst, &hva)) {
                            const uint64_t ib_gva = dr->ib_gpu_va + static_cast<uint64_t>(dr->ib_first) * isz;
                            if (gpu::ReadGuestBytesSpanZeroGaps(
                                    fastmem_base_, ib_gva, dst, static_cast<size_t>(ib_bytes_clamped),
                                    [&](uint64_t gva, uint64_t* cg) { return TranslateGpuVaSpanTS(gva, cg, 0u); })) {
                                const uint64_t ib_off = hva - vtx_base;
                                vtx_ring.FlushCpuRange(static_cast<size_t>(ib_off),
                                                       static_cast<size_t>(ib_bytes_clamped));
                                dr->host_ib_off = ib_off;
                            }
                        }
                    }
                }
            }
            geometry_published = true;
            timeline::Set(pres_num, timeline::GeometryPublished, platform::NowNs());
        };
        // Capture reads the materialized ring slices before resolver mutation.
        if (!split) publish_geometry();
        const uint64_t ttex0 = platform::NowNs();
        timeline::Set(pres_num, timeline::ResolveBegin, ttex0);
        last_vb_ms_ = static_cast<double>(ttex0 - tvb0) / 1e6;
        bool prof_this_frame = false;
        if (!is_flush && dbg_state_ && dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 1u) {
            prof_this_frame = true;
            dbg_state_->flag_profile_once.store(2u, std::memory_order_release);
        }
        auto& dma_invals_copy = frame.invalidations;
        std::vector<std::pair<uint64_t, uint64_t>> vdec_invals;
        std::vector<std::pair<uint64_t, uint64_t>> vdec_native_writes;
        for (auto& kv : vdec_sessions_) {
            if (kv.second) {
                kv.second->engine.DrainTextureInvalidations(vdec_invals);
                kv.second->engine.DrainNativeOrderWrites(vdec_native_writes);
            }
        }
        std::vector<std::pair<uint64_t, uint64_t>> host1x_cpu_invals;
        pthread_mutex_lock(&remap_inval_mtx_);
        if (!pending_host1x_cpu_invals_.empty()) {
            host1x_cpu_invals.swap(pending_host1x_cpu_invals_);
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
        if (!host1x_cpu_invals.empty()) {
            const size_t n_maps = gpu_map_count_.load(std::memory_order_acquire);
            for (const auto& cr : host1x_cpu_invals) {
                const uint64_t c0 = cr.first;
                const uint64_t c1 = c0 + cr.second;
                if (c1 <= c0) continue;
                for (size_t mi = 0; mi < n_maps; ++mi) {
                    const auto& m = gpu_maps_[mi];
                    if (m.size == 0ull || m.cpu_va == 0ull) continue;
                    const uint64_t m0 = m.cpu_va;
                    const uint64_t m1 = m0 + m.size;
                    const uint64_t ov0 = (c0 > m0) ? c0 : m0;
                    const uint64_t ov1 = (c1 < m1) ? c1 : m1;
                    if (ov1 > ov0) {
                        vdec_invals.push_back({m.gpu_va + (ov0 - m0), ov1 - ov0});
                    }
                }
            }
        }
        if (!vdec_invals.empty()) {
            recorder_->InvalidateTextureRanges(vdec_invals.data(), vdec_invals.size(), /*unlink_stale_rts=*/true);
        }
        if (!vdec_native_writes.empty()) {
            recorder_->MarkNativeOrderRanges(vdec_native_writes.data(), vdec_native_writes.size());
        }
        const size_t dma_count = dma_invals_copy.size();
        std::vector<std::pair<uint64_t, uint64_t>> sparse_map_notifies;
        pthread_mutex_lock(&remap_inval_mtx_);
        if (!pending_remap_tex_invals_.empty()) {
            dma_invals_copy.insert(dma_invals_copy.end(),
                                   pending_remap_tex_invals_.begin(),
                                   pending_remap_tex_invals_.end());
            pending_remap_tex_invals_.clear();
        }
        if (!pending_sparse_map_notifies_.empty()) {
            sparse_map_notifies.swap(pending_sparse_map_notifies_);
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
        if (dma_count) recorder_->InvalidateTextureRanges(dma_invals_copy.data(), dma_count);
        if (!frame.cpu_tex_uploads.empty()) {
            recorder_->InvalidateTextureRanges(frame.cpu_tex_uploads.data(), frame.cpu_tex_uploads.size(),
                                               /*unlink_stale_rts=*/true, /*evict_ssbos=*/false);
        }
        // A changed backing ends the old image's lifetime. Unlink it before
        // taking history so replay sees the same owners as the live resolver.
        if (dma_invals_copy.size() > dma_count) {
            recorder_->InvalidateTextureRanges(dma_invals_copy.data() + dma_count,
                dma_invals_copy.size() - dma_count, /*unlink_stale_rts=*/true, /*evict_ssbos=*/true);
        }
        if (!frame.native_order_writes.empty()) {
            recorder_->MarkNativeOrderRanges(frame.native_order_writes.data(), frame.native_order_writes.size());
        }
        if (!sparse_map_notifies.empty()) {
            recorder_->NotifySparseTextureMaps(sparse_map_notifies.data(), sparse_map_notifies.size());
        }
        recorder_->SetGpuTlbEpoch(gpu_tlb_epoch_.load(std::memory_order_acquire));
        struct Capture {
            gpu::CaptureReads reads;
            gpu::MframeCaptureInput input;
            gpu::MframeStream stream;
            std::vector<gpu::MframeProbe> probes;
            bool ok = false;
            std::vector<gpu::GmmuTable::MapEntry> maps;
            gpu::DrawFrameArenas arenas;
            std::vector<gpu::DrawResources> resources;
            std::vector<gpu::ComputeDispatchPacket> computes;
            std::vector<gpu::PassBatch> passes;
        };
        std::unique_ptr<Capture> capture;
        auto sequence_marker = [&](const auto& marker) {
            const auto& in = capture->input;
            const auto* bytes = reinterpret_cast<const uint8_t*>(&marker);
#ifdef MARIACHII_HOST_BUILD
            if (!in.send_chunk) {
                mseq_capture_.host_chunks.emplace_back(bytes, bytes + sizeof(marker));
                return true;
            }
#endif
            return in.send_chunk(in.chunk_user, in.request, bytes, sizeof(marker));
        };
        if (do_capture) {
            capture = std::make_unique<Capture>();
            capture->input.request = capture_request;
            bool stream = true;
#ifdef MARIACHII_HOST_BUILD
            // The offline file runner collects chunks. A registered report
            // writer must receive the live stream, including both markers.
            pthread_mutex_lock(&dbg_state_->mtx);
            stream = dbg_state_->capture_chunk_cb != nullptr ||
                     dbg_state_->req_mframe.load(std::memory_order_acquire) != capture_request;
            pthread_mutex_unlock(&dbg_state_->mtx);
#endif
            if (stream) {
                capture->input.send_chunk = gpu::DebugControlState::SendCaptureChunk;
                capture->input.chunk_user = dbg_state_;
            }
            const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
            auto& gmaps = capture->maps;
            gmaps.clear();
            gmaps.reserve(mc);
            for (int pass = 0; pass < 2; ++pass) {
                const bool want_implicit = (pass == 0);
                for (size_t i = 0; i < mc; ++i) {
                    if (gpu_maps_[i].is_implicit != want_implicit) continue;
                    gmaps.push_back({gpu_maps_[i].gpu_va, gpu_maps_[i].cpu_va, gpu_maps_[i].size,
                                     gpu_maps_[i].handle, gpu_maps_[i].mem_offset});
                }
            }
            auto& ubo_ring = recorder_->UboRing();
            const size_t ubo_slice_cap = recorder_->UboSliceSize();
            const uint32_t cap_slot = recorder_->CurrentUboSlot();
            const size_t ubo_slot_start = static_cast<size_t>(cap_slot) * ubo_slice_cap;
            const size_t ubo_used = ubo_ring.UsedBytesSlot(cap_slot);
            const size_t ubo_slice = (ubo_used > ubo_slot_start && ubo_used <= ubo_slot_start + ubo_slice_cap)
                                         ? (ubo_used - ubo_slot_start)
                                         : 0u;
            auto& min = capture->input;
            min.reads = &capture->reads;
            frame.arenas.CloneCbufsInto(capture->arenas, frame.resources, capture->resources);
            capture->computes = frame.computes;
            capture->passes = frame.passes;
            // The upload hash is a cache. Collisions, promotion and larger reuploads
            // can retire a key while an earlier draw still points at its original bytes.
            // Preserve the union of the actual buffer ranges, including those old offsets.
            std::vector<std::pair<uint64_t, uint64_t>> vertex_ranges;
            auto track_vertex = [&](uint64_t offset, uint64_t bytes) {
                if (offset < kStaticVtxLimit && bytes && bytes <= kStaticVtxLimit - offset)
                    vertex_ranges.emplace_back(offset, offset + bytes);
            };
            for (const auto& slice : geometry.table)
                if (slice.epoch == geometry.epoch && slice.copied) track_vertex(slice.host_off, slice.sz);
            for (size_t i = 0; i < draws.size() && i < capture->resources.size(); ++i) {
                if (!draws[i].pipeline_id) continue;
                const auto& res = capture->resources[i];
                const auto& cdv = geometry.records[i];
                if (res.indexed && !res.ib_in_ssbo) track_vertex(res.host_ib_off, cdv.ib_bytes);
                for (unsigned j = 0; j < gpu::kMaxVbStreams; ++j) {
                    if ((cdv.vb_mask & ~res.vb_in_ssbo_mask & (1u << j)) && res.host_vb_off[j] >= cdv.vb[j].sub_off)
                        track_vertex(res.host_vb_off[j] - cdv.vb[j].sub_off, cdv.vb[j].bytes);
                }
            }
            if (vtx_ring.UsedBytes() > vtx_slot_start)
                vertex_ranges.emplace_back(vtx_slot_start, vtx_ring.UsedBytes());
            std::sort(vertex_ranges.begin(), vertex_ranges.end());
            for (size_t i = 0; i < vertex_ranges.size();) {
                auto [start, end] = vertex_ranges[i++];
                while (i < vertex_ranges.size() && vertex_ranges[i].first <= end)
                    end = std::max(end, vertex_ranges[i++].second);
                min.vertex_slices.push_back({start, static_cast<uint32_t>(end - start), vtx_ring.MappedBase() + start});
            }
            min.inline_data = &frame.inline_data;
            min.occ = {&frame.spans, &frame.queries};
            min.read_guest = [](const uint8_t* ptr, size_t n, uint8_t* dst, void* u) -> const uint8_t* {
                auto* mem = static_cast<IpcHle*>(u)->guest_mem_;
                if (mem == nullptr) return ptr;
                return mem->ReadFastmemSnapshotNoUnpack(ptr, n, dst, n) ? dst : nullptr;
            };
            min.frame_num = pres_num;
            min.present_rt_va = present_rt_va;
            min.shown_w = shown_w;
            min.shown_h = shown_h;
            min.flip_v = flip_v;
            min.fastmem_base = fastmem_base_;
            min.passes = &capture->passes;
            min.draws = &frame.draws;
            min.draw_res = &capture->resources;
            min.computes = &capture->computes;
            min.gpu_copies = &frame.copies;
            min.gmmu_maps = gmaps.data();
            min.gmmu_count = gmaps.size();
            min.orig_ubo_base = ubo_ring.GpuBase();
            min.ubo_mapped = ubo_ring.MappedBase();
            min.ubo_slot_start = ubo_slot_start;
            min.ubo_slice_bytes = ubo_slice;
            min.translate_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaSpan(gva, out_c);
            };
            min.translate_user = this;
            min.extended = true;
            min.is_delta_frame = is_mseq_capture && (capture_seq_idx > 0u);
            min.had_midframe_flush = had_midframe_flush;
            min.extra_pages = !frame.stage1_capture.read_pages.empty() ? &frame.stage1_capture.read_pages : nullptr;
            if (is_mseq_capture) {
                if (capture_seq_idx == 0u) {
                    mseq_capture_.Clear();
                    mseq_capture_.request = capture_request;
                    mseq_capture_.total_frames = capture_seq_total;
                    gpu::MseqHeader mhdr{};
                    mhdr.version = 1u;
                    mhdr.frame_count = capture_seq_total;
                    mhdr.flags = gpu::kMseqFlagDeltaPages |
                                 (capture_seq_triggered_delta ? gpu::kMseqFlagTriggerPassDelta : 0u);
                    mseq_capture_.ok = sequence_marker(mhdr);
                }
                min.delta_page_hashes = &mseq_capture_.sent_page_hashes;
            }
            // History is immutable here. No uploads or layout changes for this present yet.
            recorder_->WaitAllInFlight();
            const bool begin_ok = (!is_mseq_capture || mseq_capture_.ok) && capture->stream.Begin(min);
            if (!min.is_delta_frame) {
                capture->ok = begin_ok &&
                    recorder_->CaptureImageHistory(gpu::MframeStream::SaveHistory, &capture->stream);
            } else {
                capture->ok = begin_ok;
            }
            if (!capture->ok) platform::Log("mframe: prior image capture failed");
        }
        // Occlusion queries on presented frames are asynchronous multi-frame queries drained via
        // occ_readback_buf_ on prev_slot; holding all GPU semaphores back on !frame.queries.empty()
        // forces synchronous GPU stalls (spw = full GPU time) on every 3D frame.
        // CPU-visible GPU->CPU DmaBufferCopy readbacks are detected precisely inside ResolveDrawTextures
        // via HasGwDmaReadback() so CPU->GPU staging uploads and GPU->GPU copies do not falsely stall.
        bool frame_has_dma_rb = is_flush;
        if (!frame_has_dma_rb) {
            for (const auto& cp : frame.copies) {
                if ((cp.kind == gpu::GpuCopyKind::Fermi2DBlit && cp.dst_linear != 0u) ||
                    cp.kind == gpu::GpuCopyKind::DmaImageToBuffer) {
                    frame_has_dma_rb = true;
                    break;
                }
            }
        }
        // Pitch-linear color RTs (p.rt_linear_mask != 0) are classified precisely inside
        // ResolveDrawTextures via QueryMapMeta + SsboReadWatcher (HasGwDmaReadback(cur_slot)):
        // GPU-only and unwatched/async compact linear RTs no longer poison every channel with
        // whole-slot DeferDma, while CPU-read or >64 KiB linear RTs stay strictly synchronous.
        const uint32_t next_fslot = is_flush ? cur_fslot : static_cast<uint32_t>(pres_num & 1u);
        const uint32_t cur_ubo_slot = recorder_->CurrentUboSlot();
        const uint32_t next_ubo_slot = is_flush ? cur_ubo_slot
                                                : ((cur_ubo_slot + 1u) % gpu::ParallelRecorder::kUboSlots);
        const bool can_overlap_base = !is_flush && !capture && render_started_ &&
            (n_draws > 0u || n_computes > 0u) &&
            !stage1_->HasParkedChannels() && recorder_->UboRing().IsCoherent() &&
            next_fslot == (recorder_->CurrentSlot() ^ 1u) &&
            std::none_of(frame.copies.begin(), frame.copies.end(), [](const auto& copy) {
                return (copy.kind == gpu::GpuCopyKind::InlineBufferWrite && copy.copy_bytes > 65536u) ||
                       (copy.kind == gpu::GpuCopyKind::DmaBufferCopy && copy.copy_bytes > 32u * 1024u * 1024u);
            });
        auto commit_deferred_inline_writes = [&]() {
            if (fastmem_base_ == nullptr || frame.copies.empty()) return;
            for (const auto& gp : frame.copies) {
                if (gp.skip_cpu_copy == 0u || gp.copy_bytes == 0u || gp.dst_va < 0x100000ull) continue;
                if (gp.kind == gpu::GpuCopyKind::InlineBufferWrite) {
                    if (gp.src_va + gp.copy_bytes > frame.inline_data.size()) continue;
                    const uint8_t* src = frame.inline_data.data() + static_cast<size_t>(gp.src_va);
                    uint32_t done = 0u;
                    while (done < gp.copy_bytes) {
                        uint64_t contig = 0ull;
                        const uint64_t cva = TranslateGpuVaSpan(gp.dst_va + done, &contig);
                        const uint32_t rem = gp.copy_bytes - done;
                        if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) {
                            const uint32_t step = std::min<uint32_t>(
                                rem, 0x1000u - static_cast<uint32_t>((gp.dst_va + done) & 0xFFFu));
                            done += step;
                            continue;
                        }
                        const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                        std::memcpy(fastmem_base_ + cva, src + done, take);
                        done += take;
                    }
                } else if (gp.kind == gpu::GpuCopyKind::DmaBufferClear) {
                    gpu::GpuMapMeta cmeta{};
                    if (QueryGpuVaMapMeta(gp.dst_va, &cmeta) && cmeta.valid &&
                        (cmeta.cpu_perm == 0u || cmeta.gpu_only_region != 0u)) {
                        continue;
                    }
                    uint8_t pat[4];
                    std::memcpy(pat, &gp.clear_value, 4u);
                    const bool uniform_byte = ((static_cast<uint32_t>(pat[0]) * 0x01010101u) == gp.clear_value);
                    const uint64_t pat64 = (static_cast<uint64_t>(gp.clear_value) << 32) | gp.clear_value;
                    uint32_t done = 0u;
                    while (done < gp.copy_bytes) {
                        uint64_t contig = 0ull;
                        const uint64_t cva = TranslateGpuVaSpan(gp.dst_va + done, &contig);
                        const uint32_t rem = gp.copy_bytes - done;
                        if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) {
                            const uint32_t step = std::min<uint32_t>(
                                rem, 0x1000u - static_cast<uint32_t>((gp.dst_va + done) & 0xFFFu));
                            done += step;
                            continue;
                        }
                        const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                        uint8_t* dst = fastmem_base_ + cva;
                        const uint32_t phase = done & 3u;
                        if (uniform_byte) {
                            std::memset(dst, static_cast<int>(pat[0]), take);
                        } else if (phase == 0u && (take & 3u) == 0u) {
                            uint32_t k = 0u;
                            for (; k + 8u <= take; k += 8u) std::memcpy(dst + k, &pat64, 8u);
                            if (k + 4u <= take) std::memcpy(dst + k, pat, 4u);
                        } else {
                            for (uint32_t k = 0u; k < take; ++k) dst[k] = pat[(phase + k) & 3u];
                        }
                        done += take;
                    }
                }
            }
        };
        bool deferred_inline_committed = false;
        auto prepare_parser = [&](bool for_overlap) {
            if (!deferred_inline_committed) {
                commit_deferred_inline_writes();
                deferred_inline_committed = true;
            }
            uint64_t bloom[gpu::ParallelRecorder::kGwBloomWords]{};
            bool all = false;
            uint64_t lo = 0, hi = 0;
            static std::vector<std::pair<uint64_t, uint64_t>> ranges;
            recorder_->CopyGpuWrittenFilter(bloom, &all, &lo, &hi, ranges, for_overlap);
            stage1_->SetGpuWrittenFilter(bloom, all, lo, hi, ranges.data(), ranges.size());
            stage1_->BeginFrame(next_ubo_slot);
        };
        bool early_recording_opened = false;
        struct SnapDoneCtx {
            IpcHle* self;
            bool prof;
            bool has_dma_rb;
            bool is_flush;
            Capture* capture;
            uint64_t seq;
            decltype(publish_geometry)* publish;
            decltype(prepare_parser)* prep_parser;
            decltype(commit_deferred_inline_writes)* commit_inline;
            bool* inline_committed;
            bool* early_recording;
            const gpu::TicTscPoolSnapshots* tic_tsc_snaps = nullptr;
            uint64_t snap_fence_wait_ns = 0;
            uint64_t Observe(uint64_t cpu) const {
                if (capture) capture->reads.Observe(cpu);
                return cpu;
            }
        } snap_done_ctx{this, prof_this_frame, frame_has_dma_rb, is_flush, capture.get(), pres_num,
                        &publish_geometry, &prepare_parser, &commit_deferred_inline_writes,
                        &deferred_inline_committed, &early_recording_opened,
                        &frame.tic_tsc_snaps, 0ull};
        recorder_->SetCaptureReads(capture ? &capture->reads : nullptr);
        static_assert(sizeof(gpu::PoolSnapDesc) == sizeof(gpu::TicTscPoolSnapDesc),
                      "PoolSnapDesc and TicTscPoolSnapDesc layout must match");
        static_assert(offsetof(gpu::PoolSnapDesc, pool_va) == offsetof(gpu::TicTscPoolSnapDesc, pool_va) &&
                      offsetof(gpu::PoolSnapDesc, offset) == offsetof(gpu::TicTscPoolSnapDesc, offset) &&
                      offsetof(gpu::PoolSnapDesc, entry_count) == offsetof(gpu::TicTscPoolSnapDesc, entry_count));
        gpu::TicTscSnapView tic_tsc_view{};
        if (!frame.tic_tsc_snaps.Empty()) {
            const auto& sn = frame.tic_tsc_snaps;
            tic_tsc_view.tic_bytes = sn.tic_bytes.data();
            tic_tsc_view.tic_bytes_size = sn.tic_bytes.size();
            tic_tsc_view.tic_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tic_snaps.data());
            tic_tsc_view.tic_snaps_count = sn.tic_snaps.size();
            tic_tsc_view.draw_tic_snap = sn.draw_tic_snap.data();
            tic_tsc_view.draw_tic_snap_count = sn.draw_tic_snap.size();
            tic_tsc_view.comp_tic_snap = sn.comp_tic_snap.data();
            tic_tsc_view.comp_tic_snap_count = sn.comp_tic_snap.size();
            tic_tsc_view.tsc_bytes = sn.tsc_bytes.data();
            tic_tsc_view.tsc_bytes_size = sn.tsc_bytes.size();
            tic_tsc_view.tsc_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tsc_snaps.data());
            tic_tsc_view.tsc_snaps_count = sn.tsc_snaps.size();
            tic_tsc_view.draw_tsc_snap = sn.draw_tsc_snap.data();
            tic_tsc_view.draw_tsc_snap_count = sn.draw_tsc_snap.size();
            tic_tsc_view.comp_tsc_snap = sn.comp_tsc_snap.data();
            tic_tsc_view.comp_tsc_snap_count = sn.comp_tsc_snap.size();
        }
        gpu::ScopedTicTscSnapView tic_tsc_guard(!frame.tic_tsc_snaps.Empty() ? &tic_tsc_view : nullptr);
        recorder_->SetDeferPostSubmitMaintenance(true);
        recorder_->ResolveDrawTextures(
            fastmem_base_, frame.passes, frame.draws, frame.resources,
            [](uint64_t gva, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaMapped(gva));
            },
            &snap_done_ctx, &frame.computes,
            [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaSpan(gva, out_c));
            },
            [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaSpanTS(gva, out_c, wid));
            },
            [](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                // Drain Frame F-1 (other_slot) before waking Guest CPU ONLY if it has explicit guest-RAM
                // readbacks (DMA/occ/capture/pending_sems) OR its GPU fence is already signaled (0 ms wait!).
                // For passive GPU-written SSBO shadow-diff writebacks whose GPU fence is still busy, wake
                // Guest CPU immediately and let ResolveDrawTextures drain them atomically post-wake after
                // CompleteSlotFence(prev_slot) and strictly before CommitStagedSsboDeltas!
                const uint32_t prev_slot = self->recorder_->CurrentSlot() ^ 1u;
                const uint32_t smode = self->ActiveSyncMode();
                // PresentClientBuffer only pauses the presenting thread; guest worker threads on cores
                // 1..5 remain live and may mutate guest RAM concurrently, so DrainSlotReadbacks must
                // always use atomic CAS (concurrent_guest=true) to avoid non-atomic clobbering.
                const bool prev_needs_sync_drain =
                    self->slot_has_dma_rb_[prev_slot] ||
                    self->HasSlotPendingSems(prev_slot) ||
                    self->recorder_->HasCpuVisibleSsboReadbacks(prev_slot) ||
                    self->recorder_->HasPendingDmaSsboReadbacks(prev_slot) ||
                    self->recorder_->HasPrevFrameSsboReadbacks(prev_slot) ||
                    self->recorder_->HasExplicitCopyReadbacks(prev_slot) ||
                    (self->recorder_->HasPendingOccQueries(prev_slot) &&
                     (smode == 0u || self->recorder_->HasSameFrameOccRead(prev_slot) ||
                      self->recorder_->HasPrevFrameOccRead(prev_slot)));
                if (ctx->capture && ctx->capture->ok) {
                    const uint64_t tf0 = platform::NowNs();
                    self->recorder_->CompleteSlotFence(prev_slot);
                    const uint64_t tf_ns = platform::NowNs() - tf0;
                    ctx->snap_fence_wait_ns += tf_ns;
                    const double f_ms = static_cast<double>(tf_ns) / 1e6;
                    self->recorder_->CommitStagedSsboDeltas();
                    auto& input = ctx->capture->input;
                    gpu::MframeTicTscSnapshots mframe_snaps{};
                    if (ctx->tic_tsc_snaps != nullptr && !ctx->tic_tsc_snaps->Empty()) {
                        const auto& sn = *ctx->tic_tsc_snaps;
                        mframe_snaps.tic_bytes = sn.tic_bytes;
                        mframe_snaps.tic_snaps.reserve(sn.tic_snaps.size());
                        for (const auto& d : sn.tic_snaps) {
                            mframe_snaps.tic_snaps.push_back({d.pool_va, d.offset, d.entry_count});
                        }
                        mframe_snaps.draw_tic_snap = sn.draw_tic_snap;
                        mframe_snaps.comp_tic_snap = sn.comp_tic_snap;
                        mframe_snaps.tsc_bytes = sn.tsc_bytes;
                        mframe_snaps.tsc_snaps.reserve(sn.tsc_snaps.size());
                        for (const auto& d : sn.tsc_snaps) {
                            mframe_snaps.tsc_snaps.push_back({d.pool_va, d.offset, d.entry_count});
                        }
                        mframe_snaps.draw_tsc_snap = sn.draw_tsc_snap;
                        mframe_snaps.comp_tsc_snap = sn.comp_tsc_snap;
                        input.tic_tsc_snaps = &mframe_snaps;
                    } else {
                        input.tic_tsc_snaps = nullptr;
                    }
                    self->recorder_->CollectCaptureInputs(input);
                    self->recorder_->CollectBindings(self->recording_frame_.draws, self->recording_frame_.computes,
                                                     input.bindings, &self->recording_frame_.passes);
                    ctx->capture->ok = ctx->capture->stream.SaveCore(input);
                    input.tic_tsc_snaps = nullptr;
                    if (!ctx->capture->ok) platform::Log("mframe: snapshot failed");
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, f_ms, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true, /*priority_only=*/false);
                } else if (prev_needs_sync_drain) {
                    const bool mid_rb_eligible =
                        !self->slot_has_dma_rb_[prev_slot] &&
                        !self->recorder_->HasExplicitCopyReadbacks(prev_slot) &&
                        self->recorder_->HasMidFrameCpuRb(prev_slot) &&
                        self->MidRbOccSatisfied(prev_slot, self->slot_has_dma_rb_[prev_slot]);
                    const bool mid_rb_ready =
                        mid_rb_eligible && self->recorder_->CpuRbEventReady(prev_slot);
                    const bool gw_rb_ready = mid_rb_ready || self->recorder_->PollSlotReadbacks(prev_slot);
                    double f_ms = 0.0;
                    if (!gw_rb_ready) {
                        const uint64_t tf0 = platform::NowNs();
                        if (mid_rb_eligible) {
                            (void)self->recorder_->WaitMidFrameCpuRbOrFence(prev_slot);
                        } else {
                            self->recorder_->CompleteSlotFence(prev_slot);
                        }
                        const uint64_t tf_ns = platform::NowNs() - tf0;
                        ctx->snap_fence_wait_ns += tf_ns;
                        f_ms = static_cast<double>(tf_ns) / 1e6;
                    }
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, f_ms, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true, /*priority_only=*/true);
                } else if (self->recorder_->PollSlotReadbacks(prev_slot)) {
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, 0.0,
                                             /*drain_ssbos=*/(smode >= 1u),
                                             /*concurrent_guest=*/true, /*priority_only=*/true);
                }
                if (!*ctx->inline_committed) {
                    (*ctx->commit_inline)();
                    *ctx->inline_committed = true;
                }
                const uint32_t cur_slot = prev_slot ^ 1u;
                const bool cur_has_dma_rb = ctx->has_dma_rb || self->recorder_->HasGwDmaReadback(cur_slot);
                self->PublishFrameSemaphores(cur_slot, cur_has_dma_rb, true, ctx->seq);
                if (!ctx->is_flush) {
                    pthread_mutex_lock(&self->gpu_mtx_);
                    if (self->gpu_present_snapped_ < self->gpu_present_done_ + 1u) {
                        self->gpu_present_snapped_ = self->gpu_present_done_ + 1u;
                        timeline::Set(ctx->seq, timeline::Snapshot, platform::NowNs());
                        pthread_cond_broadcast(&self->gpu_done_cv_);
                    }
                    pthread_mutex_unlock(&self->gpu_mtx_);
                }
            },
            &frame.copies,
            &dma_invals_copy, split ? +[](void* u) {
                (*static_cast<SnapDoneCtx*>(u)->publish)();
            } : nullptr, split && translated && plan.map_epoch == gpu_tlb_epoch_.load(std::memory_order_acquire) &&
                                 plan.map_count == gpu_map_count_.load(std::memory_order_acquire)
                             ? &plan.constants : nullptr,
            [](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                const uint32_t prev_slot = self->recorder_->CurrentSlot() ^ 1u;
                const bool still_pending =
                    self->recorder_->HasPendingSsboReadbacks(prev_slot) ||
                    self->recorder_->HasPendingCopyReadbacks(prev_slot) ||
                    self->recorder_->HasPendingOccQueries(prev_slot) ||
                    self->slot_has_dma_rb_[prev_slot] ||
                    self->HasSlotPendingSems(prev_slot) ||
                    self->slot_timing_seq_[prev_slot] != 0u;
                if (still_pending) {
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, 0.0, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true);
                }
            },
            can_overlap_base ? +[](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                (*ctx->prep_parser)(true);
                pthread_mutex_lock(&self->gpu_mtx_);
                self->parallel_parse_ns_ = self->parallel_parse_end_ns_ = 0;
                timeline::Set(ctx->seq, timeline::ParseWindow, platform::NowNs());
                self->frame_phase_ = FramePhase::Recording;
                pthread_cond_broadcast(&self->gpu_cv_);
                pthread_mutex_unlock(&self->gpu_mtx_);
                ++self->overlap_windows_;
                *ctx->early_recording = true;
            } : nullptr,
            &frame.queries);
        // An uninitialized recorder can return without consuming the job.
        recorder_->CloseSnapshotWindow();
        if (!geometry_published) publish_geometry();
        // If ResolveDrawTextures newly promoted a layered 3D volume target, re-resolve pipelines for
        // passes whose depth attachment format changed (e.g. D32S8 -> UNDEFINED on Frame 1).
        for (size_t pi = 0; pi < frame.passes.size() && pi < npass_c; ++pi) {
            const auto& fp = frame.passes[pi];
            if (fp.rt_depth < 2u || fp.draw_count == 0u) continue;
            const VkFormat new_dfmt = recorder_->ResolvePassDepthFormat(fp);
            if (new_dfmt == s_pfmt[pi].dfmt) continue;
            s_pfmt[pi].dfmt = new_dfmt;
            const bool is_depth_only = s_pfmt[pi].is_depth_only;
            const bool is_swap = s_pfmt[pi].is_swap;
            const uint32_t rt_cnt = s_pfmt[pi].rt_cnt;
            const VkFormat* att_fmts = (rt_cnt > 0u) ? s_pfmt[pi].att : nullptr;
            const VkFormat fmt_ovr = (att_fmts != nullptr) ? att_fmts[0] : VK_FORMAT_UNDEFINED;
            const uint8_t msaa_n = s_pfmt[pi].msaa_samples;
            const size_t d_end = std::min<size_t>(fp.first_draw + fp.draw_count, frame.draws.size());
            for (size_t di = fp.first_draw; di < d_end; ++di) {
                auto& d = frame.draws[di];
                auto* dr = (di < frame.resources.size()) ? &frame.resources[di] : nullptr;
                if (d.vs_gpu_va == 0 && !(dr && dr->is_mesh_draw && dr->mesh && dr->mesh->mesh_gpu_va)) continue;
                if (dr && dr->is_mesh_draw && d.fs_gpu_va == 0 && !is_depth_only) continue;
                const bool zeta_has_stencil =
                    (fp.zeta_va != 0ull) && gpu::tegra::ZetaFormatHasStencil(fp.zeta_fmt);
                const auto* st_ptr = dr ? &dr->State() : nullptr;
                d.pipeline_id = recorder_->ResolveSwitch2Pipeline(
                    fastmem_base_, d.vs_gpu_va, d.fs_gpu_va,
                    translate_ts_cb, this,
                    st_ptr ? st_ptr->vtx_attrib_regs : nullptr,
                    st_ptr ? st_ptr->vb_stride : nullptr,
                    d.topology, d.draw_flags, is_swap, dr, rt_cnt, fmt_ovr,
                    att_fmts, new_dfmt, false, translate_ts_cb, msaa_n, zeta_has_stencil);
            }
        }
        if (prof_this_frame) {
            platform::Log("PROF_LIVE f%llu parse=%.2f preflight=%.2f pfor=%.2f split=%u dyn=%zuM copies=%llu hits=%llu merges=%u",
                          static_cast<unsigned long long>(pres_num), st.parse_ms, (t_res0 - tvb0) / 1e6,
                          (t_pfor1 - t_pfor0) / 1e6, split ? 1u : 0u,
                          (vtx_ring.UsedBytes() - vtx_slot_start) >> 20,
                          static_cast<unsigned long long>(dbg_dyn_copies),
                          static_cast<unsigned long long>(dbg_static_hits), geometry.merged);
        }
        recorder_->SetCaptureReads(nullptr);
        const uint64_t trec0 = platform::NowNs();
        timeline::Set(pres_num, timeline::ResolveEnd, trec0);
        const uint64_t resolve_fence_wait_ns = snap_done_ctx.snap_fence_wait_ns + recorder_->LastResolveFenceWaitNs();
        const uint64_t pure_tex_ns = (trec0 > ttex0 + resolve_fence_wait_ns)
                                         ? (trec0 - ttex0 - resolve_fence_wait_ns)
                                         : 0ull;
        last_tex_ms_ = static_cast<double>(pure_tex_ns) / 1e6;
        if (!frame.sems.empty()) {
            const uint32_t cur_slot = recorder_->CurrentSlot() & 1u;
            PublishFrameSemaphores(cur_slot, frame_has_dma_rb || recorder_->HasGwDmaReadback(cur_slot), false, pres_num);
        }
        if (!is_flush) {
            pthread_mutex_lock(&gpu_mtx_);
            if (gpu_present_snapped_ < gpu_present_done_ + 1u) {
                gpu_present_snapped_ = gpu_present_done_ + 1u;
                timeline::Set(pres_num, timeline::Snapshot, platform::NowNs());
                pthread_cond_broadcast(&gpu_done_cv_);
            }
            pthread_mutex_unlock(&gpu_mtx_);
        }
        uint32_t submitted_syncpts[kGpuSyncptEnd]{};
        std::memcpy(submitted_syncpts, frame.gpu_syncpts, sizeof(submitted_syncpts));
        // No remaining uniform allocation or SSBO promotion may race the next parser.
        // Open the parallel Stage 1 parse window BEFORE FinalizePendingPipelines() so cold
        // ACO shader compilation never freezes gpu_thread inside ServiceRenderer()!
        const bool overlap = early_recording_opened ||
            (can_overlap_base &&
             (gpu::ParallelRecorder::kUboSlots >= 3u || recorder_->PollSlotFence(next_fslot)));
        if (overlap && !early_recording_opened) {
            prepare_parser(true);
            pthread_mutex_lock(&gpu_mtx_);
            parallel_parse_ns_ = parallel_parse_end_ns_ = 0;
            timeline::Set(pres_num, timeline::ParseWindow, platform::NowNs());
            frame_phase_ = FramePhase::Recording;
            pthread_cond_broadcast(&gpu_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
            ++overlap_windows_;
        }
        // Join all remaining builds after wake. Under memory pressure a
        // required batch may already have run ahead of the cold upload.
        const auto final_compile_start = platform::NowNs();
        recorder_->FinalizePendingPipelines(static_cast<uint32_t>(n_draws));
        const auto final_compile_ns = platform::NowNs() - final_compile_start;
        const gpu::OccQueryFrame occ_frame{&frame.spans, &frame.queries};
        if (!is_flush) recorder_->SetNextPresentPaceTick(pace_vsync_tick, pres_num);
        if (capture && capture->ok) recorder_->SetFrameProbes(&capture->probes);
        if (!is_flush) {
            timeline::Set(pres_num, timeline::RecordBegin, platform::NowNs());
            const auto rt = recorder_->LastResolveTiming();
            timeline::Set(pres_num, timeline::ConstantJoinNs, rt.constants);
            timeline::Set(pres_num, timeline::ComputeResolveNs, rt.compute);
            timeline::Set(pres_num, timeline::ComputeShaderVerifyNs, rt.compute_verify_ns);
            timeline::Set(pres_num, timeline::GeometryAndBindingsNs, rt.parallel);
            timeline::Set(pres_num, timeline::SerialBindingsNs, rt.serial);
            timeline::Set(pres_num, timeline::SerialDraws, rt.serial_draws);
            timeline::Set(pres_num, timeline::ViewPatchDraws, rt.view_draws);
            timeline::Set(pres_num, timeline::ViewRequests, rt.view_requests);
            timeline::Set(pres_num, timeline::ViewFallbacks, rt.view_fallbacks);
            timeline::Set(pres_num, timeline::StorageRelocateNs, rt.relocation);
            timeline::Set(pres_num, timeline::StorageRelocations, rt.moved);
            const auto storage = recorder_->LastStorageTiming();
            timeline::Set(pres_num, timeline::StorageRebuilds, storage.rebuilds);
            timeline::Set(pres_num, timeline::StorageRebuildNs, storage.rebuild_ns);
            timeline::Set(pres_num, timeline::StorageInserts, storage.inserts);
            timeline::Set(pres_num, timeline::StorageShiftBytes, storage.shifted_bytes);
            timeline::Set(pres_num, timeline::StorageInsertNs, storage.insert_ns);
            timeline::Set(pres_num, timeline::StorageActiveNs, storage.active_ns);
            timeline::Set(pres_num, timeline::StorageHashNs, storage.hash_ns);
            timeline::Set(pres_num, timeline::StorageGrowths, storage.growths);
            timeline::Set(pres_num, timeline::StorageGrowNs, storage.grows_ns);
            timeline::Set(pres_num, timeline::StorageProbes, storage.probes);
            timeline::Set(pres_num, timeline::StorageProbeSpans, storage.probe_spans);
            timeline::Set(pres_num, timeline::StorageAllocs, storage.allocated);
            timeline::Set(pres_num, timeline::StorageOwners, storage.persistent);
            timeline::Set(pres_num, timeline::StorageActive, storage.active);
            timeline::Set(pres_num, timeline::StoragePreSyncNs, storage.presync_ns);
            timeline::Set(pres_num, timeline::StorageAliasNs, storage.copy_ns);
            timeline::Set(pres_num, timeline::StorageVersionsNs, storage.versions_ns);
            timeline::Set(pres_num, timeline::StorageVersionWrites, storage.version_writes);
            timeline::Set(pres_num, timeline::StorageUntrackedWrites, storage.untracked_writes);
            timeline::Set(pres_num, timeline::SnapshotCommitNs, rt.snapshot);
            timeline::Set(pres_num, timeline::ColdPipelineNs,
                          pipe_ns_acc + rt.upload_compile_ns + final_compile_ns);
            timeline::Set(pres_num, timeline::MissingPipelineDraws, missing_pipeline_draws + flushed.missing);
        }
        preparing.Finish();
        cpu_trace::Span recording(cpu_trace::Work::Record);
        const auto t = recorder_->RenderFrameParallel(
            frame.passes, frame.draws, 4, nullptr, /*present_wsi=*/!is_flush, &frame.resources,
            &frame.computes, &frame.copies, &frame.inline_data, &occ_frame);
        const uint64_t t_pres_done = platform::NowNs();
        recording.Finish();
        if (is_flush) {
            const auto stats = recorder_->GetTexUploadStats();
            flushed_work_.Record(t.submit_serial, t.ok);
            flushed_work_.draws += n_draws;
            flushed_work_.passes += n_passes;
            flushed_work_.macros += st.macro_calls;
            flushed_work_.computes += n_computes;
            flushed_work_.uploads += stats.uploads;
            flushed_work_.evictions += stats.evictions;
            flushed_work_.reuploads += stats.reuploads;
            flushed_work_.failures += stats.image_failures;
            flushed_work_.unsupported += stats.unsupported;
            flushed_work_.missing += missing_pipeline_draws;
            flushed_work_.elapsed_ns += t_pres_done - tvb0;
            flushed_work_.gpu_busy_ms += t.gpu_busy_ms;
            // RenderFrameParallel waited synchronously on cur_fslot's fence when present_wsi==false;
            // drain GPU->CPU readbacks now so guest RAM has real Vulkan results before signaling sems!
            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                if (submitted_syncpts[sp] > slot_gpu_syncpt_[cur_fslot][sp]) {
                    slot_gpu_syncpt_[cur_fslot][sp] = submitted_syncpts[sp];
                }
            }
            DrainSlotReadbacks(cur_fslot, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
            if (!frame.sems.empty()) {
                for (const auto& s : frame.sems) {
                    WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report, s.inline_ts_ns);
                }
                frame.sems.clear();
            }
            recorder_->BeginFrameSlot(cur_fslot, cur_ubo_slot);
            prepare_parser(false);
            static uint32_t s_flush_logs = 0;
            if (++s_flush_logs <= 16u) {
                platform::Log("gpu: offscreen readback flush #%u passes=%zu draws=%zu comps=%zu copies=%zu sp=[%u,%u,%u] (%.2f ms)",
                              s_flush_logs, n_passes, n_draws, n_computes, frame.copies.size(),
                              submitted_syncpts[1], submitted_syncpts[2], submitted_syncpts[3],
                              static_cast<double>(t_pres_done - tvb0) / 1e6);
            }
            return;
        }
        timeline::Set(pres_num, timeline::SubmitSerial, t.submit_serial);
        timeline::Set(pres_num, timeline::BlitSourceSerial, t.blit_source_serial);
        // Only credit a blit-only VI request if the exact surface was written
        // by an intervening successful submission. Repeats stay empty.
        if (flushed.Produced(t.blit_source_serial, t.submit_serial, t.ok))
            timeline::Set(pres_num, timeline::Empty, 0);
        if (capture) {
            recorder_->SetFrameProbes(nullptr);
            // The diagnostic readback fenced this submission. Texture history shares its
            // transfer buffer, so send the exact pre-overlay framebuffer first.
            const bool ok = capture->ok && t.ok &&
                capture->stream.SaveOutput(recorder_->ReadbackRgbaPtr(), recorder_->ReadbackFormat(), capture->probes) &&
                recorder_->CaptureTextures(capture->stream, is_mseq_capture ? &mseq_capture_.captured_tex_keys : nullptr) &&
                capture->stream.SaveStage1(frame.stage1_capture) && capture->stream.Finish();
            if (!ok) platform::Log("mframe: canceled or incomplete capture");
            if (!is_mseq_capture) {
                dbg_state_->DeliverMframe(capture_request, ok, capture->stream.TakeChunks());
            } else {
                mseq_capture_.ok &= ok;
                mseq_capture_.frames_hash = gpu::MseqMixFrameHash(
                    mseq_capture_.frames_hash, pres_num,
                    static_cast<uint32_t>(capture->passes.size()),
                    static_cast<uint32_t>(frame.draws.size()));
                ++mseq_capture_.captured_frames;
#ifdef MARIACHII_HOST_BUILD
                if (!capture->input.send_chunk) {
                    auto fchunks = capture->stream.TakeChunks();
                    for (auto& c : fchunks) mseq_capture_.host_chunks.push_back(std::move(c));
                }
#endif
                if (!mseq_capture_.ok || mseq_capture_.captured_frames >= mseq_capture_.total_frames) {
                    if (mseq_capture_.ok) {
                        gpu::MseqFooter mftr{};
                        mftr.magic_end = gpu::kMseqFooterMagic;
                        mftr.frame_count = mseq_capture_.total_frames;
                        mftr.frames_hash = mseq_capture_.frames_hash;
                        mseq_capture_.ok = sequence_marker(mftr);
                    }
                    platform::Log("mseq: finished %u/%u frames ok=%d",
                                  mseq_capture_.captured_frames, mseq_capture_.total_frames,
                                  mseq_capture_.ok ? 1 : 0);
                    dbg_state_->DeliverMframe(capture_request, mseq_capture_.ok,
                                              std::move(mseq_capture_.host_chunks));
                    mseq_capture_.Clear();
                }
            }
        }
        uint64_t overlap_ns = 0;
        bool still_parsing = false;
        if (overlap) {
            pthread_mutex_lock(&gpu_mtx_);
            const bool need_quiesce = gpu_stop_ || (capture != nullptr) || HasPendingHotState();
            if (need_quiesce) {
                frame_phase_ = FramePhase::Retiring;
                while (parse_busy_) pthread_cond_wait(&render_cv_, &gpu_mtx_);
            }
            if (parse_busy_) {
                const uint64_t cur_ov =
                    (parallel_parse_cur_begin_ns_ != 0 && t_pres_done > parallel_parse_cur_begin_ns_)
                        ? (t_pres_done - parallel_parse_cur_begin_ns_)
                        : 0ull;
                overlap_ns = parallel_parse_ns_ + cur_ov;
                still_parsing = true;
            } else {
                const uint64_t tail = parallel_parse_end_ns_ > t_pres_done ? parallel_parse_end_ns_ - t_pres_done : 0;
                if (parallel_parse_ns_ > tail) {
                    overlap_ns = parallel_parse_ns_ - tail;
                }
            }
            ++overlap_gen_;
            if (overlap_ns > 0) {
                overlap_ns_ += overlap_ns;
                ++overlap_frames_;
            }
            pthread_mutex_unlock(&gpu_mtx_);
            if (!still_parsing) recorder_->TrimIdleUboChunks();
        }
        recorder_->RunPostSubmitMaintenance(/*allow_ubo_trim=*/!still_parsing);
        timeline::Set(pres_num, timeline::RecordEnd, t_pres_done);
        timeline::Set(pres_num, timeline::OverlapNs, overlap_ns);
        const auto upload_counts = recorder_->GetTexUploadStats();
        timeline::Set(pres_num, timeline::Uploads, upload_counts.uploads + flushed.uploads);
        timeline::Set(pres_num, timeline::Evictions, upload_counts.evictions + flushed.evictions);
        timeline::Set(pres_num, timeline::Reuploads, upload_counts.reuploads + flushed.reuploads);
        timeline::Set(pres_num, timeline::ImageFailures, upload_counts.image_failures + flushed.failures);
        timeline::Set(pres_num, timeline::UnsupportedTextures, upload_counts.unsupported + flushed.unsupported);
        const uint64_t shader_compile_ns = recorder_->CollectCompileTime();
        timeline::Set(pres_num, timeline::ShaderCompileNs, shader_compile_ns);
        if (pres_num % 300 == 0 || prof_this_frame) {
            platform::Log("gpu_thread: overlap eligible=%u active=%u total=%.3f ms",
                          overlap_windows_, overlap_frames_, static_cast<double>(overlap_ns_) / 1e6);
            overlap_ns_ = overlap_frames_ = overlap_windows_ = 0;
        }
        last_gpu_rec_ms_ = t.cpu_record_ms;
        last_gpu_wait_ms_ = t.cpu_submit_wait_ms + static_cast<double>(resolve_fence_wait_ns) / 1e6;
        last_gpu_busy_ms_ = t.gpu_busy_ms + flushed.gpu_busy_ms;
        last_acq_ms_ = t.acquire_ms;
        last_pres_ms_ = t.present_ms;
        const double async_slot_ms =
            static_cast<double>(async_drain_ns_.exchange(0ull, std::memory_order_relaxed)) / 1e6;
        const double eff_slot_ms = last_slot_ms_ + async_slot_ms;
        const size_t total_frame_draws = n_draws + flushed.draws;
        const double flushed_cpu_ms = static_cast<double>(flushed.elapsed_ns) / 1e6;
        if (!is_flush && (total_frame_draws > 0u || n_computes > 0u || eff_slot_ms >= 2.0 || flushed_cpu_ms >= 2.0)) {
            recorder_->NoteFrameCpuProdMs(
                st.parse_ms + last_vb_ms_ + last_tex_ms_ + last_gpu_rec_ms_ + eff_slot_ms + flushed_cpu_ms,
                last_gpu_busy_ms_);
        } else if (!is_flush && total_frame_draws == 0u && n_computes == 0u && eff_slot_ms < 1.0 && flushed.draws == 0u) {
            recorder_->NoteFrameCpuProdMs(0.0, 0.0);
        }
        const uint32_t submitted_slot = static_cast<uint32_t>((pres_num - 1u) & 1u);
        slot_timing_seq_[submitted_slot] = pres_num;
        const uint32_t smode_sub = ActiveSyncMode();
        const bool sub_has_any_ssbo = (smode_sub == 0u) && recorder_->HasPendingSsboReadbacks(submitted_slot);
        const bool sub_has_sf_occ = (smode_sub == 0u) || recorder_->HasSameFrameOccRead(submitted_slot);
        size_t sub_pending_sems = 0u;
        pthread_mutex_lock(&gpu_mtx_);
        sub_pending_sems = slot_pending_sems_[submitted_slot].size();
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (submitted_syncpts[sp] > slot_gpu_syncpt_[submitted_slot][sp]) {
                slot_gpu_syncpt_[submitted_slot][sp] = submitted_syncpts[sp];
                const uint8_t pm = frame.sp_prod_mask[sp];
                if (slot_has_dma_rb_[submitted_slot] ||
                    (pm & gpu::kProdDmaReadback) != 0u ||
                    (smode_sub <= 1u && sub_has_sf_occ && (pm & gpu::kProdOccQuery) != 0u) ||
                    (smode_sub == 1u && (pm & gpu::kProdCpuReadSsbo) != 0u) ||
                    (sub_has_any_ssbo && (pm & (gpu::kProdGpuSsboWrite | gpu::kProdCpuReadSsbo)) != 0u)) {
                    slot_rb_sp_mask_[submitted_slot] |= (1u << sp);
                }
            }
        }
        pthread_mutex_unlock(&gpu_mtx_);
        if (t.ok && recorder_->IsSlotFenceSubmitted(submitted_slot)) {
            slot_cpu_rb_woken_[submitted_slot].store(false, std::memory_order_release);
            NotifyFenceWatch(submitted_slot, recorder_->SlotFenceGen(submitted_slot));
        }
        timeline::Set(pres_num, timeline::SlotSemaphores, sub_pending_sems);
        timeline::Set(pres_num, timeline::SlotReadbacks, recorder_->HasPendingSsboReadbacks(submitted_slot));
        timeline::Set(pres_num, timeline::SlotQueries, recorder_->HasPendingOccQueries(submitted_slot));
        timeline::Set(pres_num, timeline::SlotDma, slot_has_dma_rb_[submitted_slot]);
        const uint64_t tsl0 = platform::NowNs();
        recorder_->BeginFrameSlot(next_fslot, next_ubo_slot);
        const double fence_ms = prof_this_frame ? (static_cast<double>(platform::NowNs() - tsl0) / 1e6) : 0.0;
        DrainSlotReadbacks(next_fslot, prof_this_frame, fence_ms, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
        last_slot_ms_ = static_cast<double>(platform::NowNs() - tsl0) / 1e6;
        if (!still_parsing) CommitHotStateAtQuiescentBoundary(pres_num);
        SealedFrameMetricsExtra fextra{};
        fextra.overlap_eligible = overlap;
        fextra.overlap_active = (overlap_ns > 0ull);
        fextra.overlap_ms = static_cast<double>(overlap_ns) / 1e6;
        fextra.tex_uploads = upload_counts.uploads;
        fextra.tex_reuploads = upload_counts.reuploads;
        {
            const auto pso_stats_frame_end = shader::GetGlobalPsoCompileStats();
            const uint64_t compiled_now =
                (pso_stats_frame_end.gfx_monolithic_n - pso_stats_frame_start.gfx_monolithic_n) +
                (pso_stats_frame_end.gpl_link_n - pso_stats_frame_start.gpl_link_n) +
                (pso_stats_frame_end.cs_aco_n - pso_stats_frame_start.cs_aco_n) +
                (pso_stats_frame_end.mesh_aco_n - pso_stats_frame_start.mesh_aco_n);
            fextra.pso_compiles = static_cast<uint32_t>(compiled_now);
        }
        fextra.pso_compile_ms = static_cast<double>(pipe_ns_acc + shader_compile_ns) / 1e6;
        FinalizeSealedFrameMetrics(metrics_ctx, fextra);
        if (!overlap) prepare_parser(false);
        return;
    } else {
        for (uint32_t s = 0u; s < 2u; ++s) {
            if (slot_has_dma_rb_[s] || HasSlotPendingSems(s)) {
                if (recorder_ != nullptr) recorder_->CompleteSlotFence(s);
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
            }
        }
        if (!frame.sems.empty()) {
            for (const auto& s : frame.sems) {
                WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
            }
            frame.sems.clear();
        }
        if (!is_flush) {
            pthread_mutex_lock(&gpu_mtx_);
            if (gpu_present_snapped_ < gpu_present_done_ + 1u) {
                gpu_present_snapped_ = gpu_present_done_ + 1u;
                timeline::Set(pres_num, timeline::Snapshot, platform::NowNs());
                pthread_cond_broadcast(&gpu_done_cv_);
            }
            pthread_mutex_unlock(&gpu_mtx_);
            WaitForVsyncTickCb(pace_vsync_tick, this);
            const uint64_t t_emp = platform::NowNs();
            PresentDoneCb(pres_num, t_emp, 0.0, this);
            FinalizeSealedFrameMetrics(metrics_ctx, SealedFrameMetricsExtra{});
        }
    }
    const uint32_t next_fslot = is_flush ? (recorder_->CurrentSlot() & 1u) : static_cast<uint32_t>(pres_num & 1u);
    const uint32_t empty_cur_ubo = recorder_->CurrentUboSlot();
    const uint32_t empty_next_ubo = is_flush ? empty_cur_ubo
                                             : ((empty_cur_ubo + 1u) % gpu::ParallelRecorder::kUboSlots);
    recorder_->BeginFrameSlot(next_fslot, empty_next_ubo);
    CommitHotStateAtQuiescentBoundary(pres_num);
    for (const auto& q : frame.queries) {
        WriteGpuSemaphoreImmediate(q.guest_va, (q.span_count > 0u) ? 1u : 0u, q.long_report);
    }
    recorder_->DrainCompletedSsboReadbacksForSlot(
        recorder_->CurrentSlot() & 1u, fastmem_base_,
        [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
        },
        this,
        [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaSpanTS(gva, out_c, wid);
        },
        false, 0.0, GuestNowNs(), /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (frame.gpu_syncpts[sp] > 0u) {
            AdvanceCompletedGpuSyncpt(sp, frame.gpu_syncpts[sp]);
        }
    }
    {
        uint64_t gwb[gpu::ParallelRecorder::kGwBloomWords]{};
        bool gwb_all = false;
        uint64_t gwb_min = 0, gwb_max = 0;
        static std::vector<std::pair<uint64_t, uint64_t>> s_gwr;
        recorder_->CopyGpuWrittenFilter(gwb, &gwb_all, &gwb_min, &gwb_max, s_gwr);
        stage1_->SetGpuWrittenFilter(gwb, gwb_all, gwb_min, gwb_max, s_gwr.data(), s_gwr.size());
    }
    if (fastmem_base_ != nullptr && !frame.copies.empty()) {
        for (const auto& gp : frame.copies) {
            if (gp.skip_cpu_copy == 0u || gp.copy_bytes == 0u || gp.dst_va < 0x100000ull) continue;
            if (gp.kind == gpu::GpuCopyKind::InlineBufferWrite &&
                gp.src_va + gp.copy_bytes <= frame.inline_data.size()) {
                const uint8_t* src = frame.inline_data.data() + static_cast<size_t>(gp.src_va);
                uint32_t done = 0u;
                while (done < gp.copy_bytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cva = TranslateGpuVaSpan(gp.dst_va + done, &contig);
                    const uint32_t rem = gp.copy_bytes - done;
                    if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) {
                        done += std::min<uint32_t>(
                            rem, 0x1000u - static_cast<uint32_t>((gp.dst_va + done) & 0xFFFu));
                        continue;
                    }
                    const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                    std::memcpy(fastmem_base_ + cva, src + done, take);
                    done += take;
                }
            } else if (gp.kind == gpu::GpuCopyKind::DmaBufferClear) {
                gpu::GpuMapMeta cmeta{};
                if (QueryGpuVaMapMeta(gp.dst_va, &cmeta) && cmeta.valid &&
                    (cmeta.cpu_perm == 0u || cmeta.gpu_only_region != 0u)) {
                    continue;
                }
                uint8_t pat[4];
                std::memcpy(pat, &gp.clear_value, 4u);
                const bool uniform_byte = ((static_cast<uint32_t>(pat[0]) * 0x01010101u) == gp.clear_value);
                const uint64_t pat64 = (static_cast<uint64_t>(gp.clear_value) << 32) | gp.clear_value;
                uint32_t done = 0u;
                while (done < gp.copy_bytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cva = TranslateGpuVaSpan(gp.dst_va + done, &contig);
                    const uint32_t rem = gp.copy_bytes - done;
                    if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) {
                        done += std::min<uint32_t>(
                            rem, 0x1000u - static_cast<uint32_t>((gp.dst_va + done) & 0xFFFu));
                        continue;
                    }
                    const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                    uint8_t* dst = fastmem_base_ + cva;
                    const uint32_t phase = done & 3u;
                    if (uniform_byte) {
                        std::memset(dst, static_cast<int>(pat[0]), take);
                    } else if (phase == 0u && (take & 3u) == 0u) {
                        uint32_t k = 0u;
                        for (; k + 8u <= take; k += 8u) std::memcpy(dst + k, &pat64, 8u);
                        if (k + 4u <= take) std::memcpy(dst + k, pat, 4u);
                    } else {
                        for (uint32_t k = 0u; k < take; ++k) dst[k] = pat[(phase + k) & 3u];
                    }
                    done += take;
                }
            }
        }
    }
    stage1_->BeginFrame(empty_next_ubo);
}


} // namespace mariachii::kernel

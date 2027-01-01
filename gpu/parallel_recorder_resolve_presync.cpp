// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "platform/memory_account.h"
#include "gpu/guest_span_read.h"
#include "gpu/resolve_ranges.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

using namespace resolve_internal;

void ParallelRecorder::PreSyncDrawResources(ResolveFrameState& frame) {
    const auto& [fastmem_base, translate_va, user, translate_span] = frame.guest;
    auto& [passes, draws, draw_res, computes] = frame.packets;
    auto& cb_open = frame.cb_open;
    auto ensure_cb = [&] { EnsureTextureUpload(cb_open); };
    auto flush_cb = [&] { FlushTextureUpload(cb_open); };
    const size_t n = frame.n;
    const uint64_t cur_rt_frame = frame.cur_rt_frame;
    const uint32_t cur_frame32 = frame.cur_frame32;
    const auto translate_span_ts = frame.translate_span_ts;
    const auto* gpu_copies = frame.gpu_copies;
    const auto* dma_invals = frame.dma_invals;
    const auto publish_geometry = frame.publish_geometry;
    auto* constants = frame.constants;
    const bool constants_ready = frame.constants_ready;
    const bool has_computes = frame.has_computes;
    const bool overlap_const_with_compute = frame.overlap_const_with_compute;
    const bool prof_tex = frame.prof_tex;
    auto& stats = frame.stats;

    stats.t_rt_dep = prof_tex ? TexProfNowNs() : 0ull;
    const uint32_t prev_tex_gen = tex_cache_.Generation();
    tex_cache_.SetFrame(static_cast<uint32_t>(gpu_submit_seq_));
    if (tex_cache_.VramBytes() > tex_cache_.SoftVramBudgetBytes()) {
        tex_cache_.EvictIfNeeded();
    }
    if (tex_cache_.Generation() != prev_tex_gen) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
    stats.t_evicted = TexProfNowNs();
    stats.const_join_ns = 0;
    if (overlap_const_with_compute) {
        JoinBgSsboRefresh();
    } else if (constants_ready) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        stats.const_join_ns = TexProfNowNs() - cj0;
    }
    stats.t_tex_rt = TexProfNowNs();
    deferred_cbufs_.clear();
    frame.parallel_def_cb = (translate_span_ts != nullptr && n >= 64u);
    job_parallel_def_cb_ = frame.parallel_def_cb && !constants_ready;
    if (frame.parallel_def_cb) {
        if (!constants_ready) PrepareDeferredConstants(draws, draw_res);
    } else {
        struct DefCbHashSlot {
            uint64_t gva;
            uint64_t host_va;
            uint32_t sz;
            uint32_t epoch;
        };
        static constexpr uint32_t kDefCbHashSlots = 4096u;
        static DefCbHashSlot s_def_cb_hash[kDefCbHashSlots];
        static uint32_t s_def_cb_epoch = 0;
        if (++s_def_cb_epoch == 0) {
            std::memset(s_def_cb_hash, 0, sizeof(s_def_cb_hash));
            s_def_cb_epoch = 1;
        }
        uint32_t def_last_pid = 0;
        const shader::CompiledPipeline* def_last_cp = nullptr;
        uint64_t def_last_gva[3][18]{};
        uint64_t def_last_hva[3][18]{};
        uint32_t def_last_sz[3][18]{};
        uint32_t ind_cnt = 0;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (dr.indirect_gpu_va != 0 && ind_cnt < kMaxIndirectDraws) {
                indirect_draw_buf_[ind_cnt++] = static_cast<uint32_t>(di);
            }
            if (__builtin_expect(d.pipeline_id != 0 && dr.tess != nullptr, 0)) {
                DrawTessInfo* ti = dr.tess;
                const uint32_t tp0 = ti->cb_guest_mask[0] & ~ti->cb_valid_mask[0];
                const uint32_t tp1 = ti->cb_guest_mask[1] & ~ti->cb_valid_mask[1];
                if ((tp0 | tp1) != 0u) {
                    const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                             ? def_last_cp
                                                             : pipe_cache_.FindById(d.pipeline_id);
                    def_last_pid = d.pipeline_id;
                    def_last_cp = cp;
                    if (cp != nullptr) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            uint32_t dm = (ti->cb_guest_mask[ts] & ~ti->cb_valid_mask[ts]) & cp->cbuf_need_mask[3u + ts];
                            while (dm != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                                dm &= dm - 1u;
                                const uint64_t gva = ti->cb_guest_va[ts][sl];
                                if (gva < 0x100000ull) continue;
                                uint32_t sz = ti->cb_size[ts][sl] ? ti->cb_size[ts][sl] : 256u;
                                const uint32_t need = cp->cbuf_need_sizes[3u + ts][sl];
                                if (need > 0u && need < sz) {
                                    uint32_t al = (need + 255u) & ~255u;
                                    if (al < 256u) al = 256u;
                                    if (al < sz) sz = al;
                                }
                                void* dcpu = nullptr;
                                uint64_t hva = 0ull;
                                if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                    deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                    ti->cb_host_va[ts][sl] = hva;
                                    ti->cb_size[ts][sl] = sz;
                                    ti->cb_valid_mask[ts] |= (1u << sl);
                                }
                            }
                        }
                    }
                }
            }
            if (d.pipeline_id == 0 || dr.cbufs == nullptr || dr.cbufs->owner_draw != di) continue;
            DrawCbufBlock* blk = dr.cbufs;
            const uint32_t pend0 = blk->guest_mask[0] & ~blk->valid_mask[0];
            const uint32_t pend1 = blk->guest_mask[1] & ~blk->valid_mask[1];
            const uint32_t pend2 = blk->guest_mask[2] & ~blk->valid_mask[2];
            if ((pend0 | pend1 | pend2) == 0u) continue;
            const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                     ? def_last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            def_last_pid = d.pipeline_id;
            def_last_cp = cp;
            if (cp == nullptr) continue;
            const uint32_t st_end = (pend2 != 0u) ? 3u : 2u;
            for (uint32_t st = 0; st < st_end; ++st) {
                uint32_t dm = (blk->guest_mask[st] & ~blk->valid_mask[st]) & cp->cbuf_need_mask[st];
                while (dm != 0) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                    dm &= dm - 1u;
                    auto& ce = blk->Entry(st, sl);
                    const uint64_t gva = ce.guest_va;
                    if (gva < 0x100000ull) continue;
                    uint32_t sz = ce.size ? ce.size : 256u;
                    const uint32_t need = cp->cbuf_need_sizes[st][sl];
                    if (need > 0 && need < sz) {
                        uint32_t al = (need + 255u) & ~255u;
                        if (al < 256u) al = 256u;
                        if (al < sz) sz = al;
                    }
                    if (gva == def_last_gva[st][sl] && sz <= def_last_sz[st][sl] && def_last_hva[st][sl] != 0) {
                        ce.host_va = def_last_hva[st][sl];
                        ce.size = def_last_sz[st][sl];
                        blk->valid_mask[st] |= (1u << sl);
                        continue;
                    }
                    const uint32_t hslot = static_cast<uint32_t>(((gva >> 8) * 0x9e3779b9u) >> 20) & (kDefCbHashSlots - 1u);
                    uint64_t hva = 0;
                    uint32_t hsz = sz;
                    bool hit = false;
                    for (uint32_t pr = 0; pr < 16u; ++pr) {
                        const uint32_t s = (hslot + pr) & (kDefCbHashSlots - 1u);
                        auto& he = s_def_cb_hash[s];
                        if (he.epoch == s_def_cb_epoch && he.gva == gva) {
                            if (he.sz >= sz) {
                                hva = he.host_va;
                                hsz = he.sz;
                            } else {
                                void* dcpu = nullptr;
                                if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                    deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                    he.host_va = hva;
                                    he.sz = sz;
                                    hsz = sz;
                                }
                            }
                            hit = true;
                            break;
                        }
                        if (he.epoch != s_def_cb_epoch) {
                            void* dcpu = nullptr;
                            if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                                deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                he = {gva, hva, sz, s_def_cb_epoch};
                                hsz = sz;
                            }
                            hit = true;
                            break;
                        }
                    }
                    if (!hit) {
                        void* dcpu = nullptr;
                        if (ubo_ring_.AllocateSlot(cur_ubo_slot_, sz, 256u, &dcpu, &hva)) {
                            deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                            hsz = sz;
                        }
                    }
                    if (hva != 0) {
                        ce.host_va = hva;
                        ce.size = hsz;
                        blk->valid_mask[st] |= (1u << sl);
                        def_last_gva[st][sl] = gva;
                        def_last_hva[st][sl] = hva;
                        def_last_sz[st][sl] = hsz;
                    }
                }
            }
        }
        indirect_draw_count_.store(ind_cnt, std::memory_order_relaxed);
    }

    if (!overlap_const_with_compute && translate_span_ts != nullptr) {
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
    }
    dirty_pitch_count_ = 0;
    if (tex_cache_.HasDirtyPitchTracked()) {
        if (translate_span_ts != nullptr) {
            auto pitch_dirty_cb = [](uint64_t cpu_va, uint64_t sz, void* u) -> bool {
                return static_cast<const ParallelRecorder*>(u)->IsDirtyPageRange(cpu_va, sz);
            };
            dirty_pitch_count_ = tex_cache_.CollectActiveDirtyPitchR8(
                dirty_pitch_jobs_, kMaxDirtyPitchJobs, fastmem_base, translate_va, user,
                translate_span, HasDirtyPageTracking() ? +pitch_dirty_cb : nullptr, this,
                translate_span_ts);
            for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                dirty_pitch_min_y_[fi].store(UINT32_MAX, std::memory_order_relaxed);
                dirty_pitch_max_y_[fi].store(0u, std::memory_order_relaxed);
            }
        } else {
            struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
            auto get_cb = [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<LazyCbCtx*>(u);
                (*c->fn)();
                return c->cb;
            };
            bool st_full = false;
            tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full, translate_span);
            if (st_full && cb_open) {
                flush_cb();
                tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full, translate_span);
            }
        }
    }
    // The serial resolver must finish all transfers in this dispatch.
    if (publish_geometry && !constants_ready) publish_geometry(user);
    stats.t_tex_cb_col = prof_tex ? TexProfNowNs() : 0ull;
    stats.prof_ro_cnt = ssbo_refresh_indices_.size();
    stats.prof_lrg_cnt = large_ssbo_count_;
    stats.prof_ro_lt4k = 0u;
    stats.prof_vtx_n = pending_vtx_copies_.size();
    stats.prof_vtx_bytes = 0u;
    if (prof_tex) {
        for (const auto& vc : pending_vtx_copies_) stats.prof_vtx_bytes += vc.sz;
        for (uint32_t ri : ssbo_refresh_indices_) {
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].size < 4096u) ++stats.prof_ro_lt4k;
        }
        std::memset(job_prof_w0_ns_, 0, sizeof(job_prof_w0_ns_));
        std::memset(job_prof_par_w0_ns_, 0, sizeof(job_prof_par_w0_ns_));
    }
    if (overlap_const_with_compute) {
        ssbo_refresh_indices_.clear();
        large_ssbo_count_ = 0;
    }
    bool constants_already_joined = false;
    job_prof_tex_ = prof_tex;
    if (job_parallel_def_cb_ || !pending_vtx_copies_.empty() || !deferred_cbufs_.empty() ||
        !ssbo_refresh_indices_.empty() || large_ssbo_count_ > 0 || dirty_pitch_count_ > 0) {
        if (constant_snapshot_active_) {
            const uint64_t cj0 = TexProfNowNs();
            FinishConstantSnapshot();
            stats.const_join_ns += TexProfNowNs() - cj0;
            constants_already_joined = true;
        }
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        if (translate_span_ts != nullptr) {
            next_vtx_cp_.store(0, std::memory_order_relaxed);
            next_def_cb_.store(0, std::memory_order_relaxed);
            next_ssbo_ref_.store(0, std::memory_order_relaxed);
            large_copy_done_.store(0, std::memory_order_relaxed);
            job_ssbo_copy_bytes_.store(0, std::memory_order_relaxed);
            job_ssbo_skip_bytes_.store(0, std::memory_order_relaxed);
            DispatchWorkers(WorkerJobKind::CopyCbufsAndRefreshSsbos, kMaxWorkers);
            ssbo_copy_bytes_ += job_ssbo_copy_bytes_.load(std::memory_order_relaxed);
            ssbo_skip_bytes_ += job_ssbo_skip_bytes_.load(std::memory_order_relaxed);
            if (dirty_pitch_count_ > 0) {
                struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
                auto get_cb = [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<LazyCbCtx*>(u);
                    (*c->fn)();
                    return c->cb;
                };
                for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                    const uint32_t mn = dirty_pitch_min_y_[fi].load(std::memory_order_relaxed);
                    const uint32_t mx = dirty_pitch_max_y_[fi].load(std::memory_order_relaxed);
                    bool st_full = false;
                    tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                  mn, mx, get_cb, &lctx, &st_full,
                                                  fastmem_base, translate_span, user);
                    if (st_full && cb_open) {
                        flush_cb();
                        tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                      mn, mx, get_cb, &lctx, &st_full,
                                                      fastmem_base, translate_span, user);
                    }
                }
                dirty_pitch_count_ = 0;
            }
        } else {
#ifndef MARIACHII_HOST_BUILD
            bool any_serial_wb = false;
            auto flush_serial_wb = [&any_serial_wb](const uint8_t* p, size_t n) {
                if (!p || n == 0u) return;
                const uintptr_t s = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{63u};
                const uintptr_t e = reinterpret_cast<uintptr_t>(p + n);
                for (uintptr_t a = s; a < e; a += 64u) {
                    _mm_clflushopt(reinterpret_cast<const void*>(a));
                }
                any_serial_wb = true;
            };
#endif
            for (const auto& vc : pending_vtx_copies_) {
                if (!vc.dst || vc.sz == 0u) continue;
                if (vc.src) std::memcpy(vc.dst, vc.src, vc.sz);
                else std::memset(vc.dst, 0, vc.sz);
#ifndef MARIACHII_HOST_BUILD
                flush_serial_wb(vc.dst, vc.sz);
#endif
            }
            for (const auto& dc : deferred_cbufs_) {
                if (!dc.dst) continue;
                uint32_t done = 0;
                while (done < dc.sz) {
                    uint64_t contig = 0;
                    const uint64_t cpu = translate_span ? translate_span(dc.gva + done, &contig, user)
                                                        : translate_va(dc.gva + done, user);
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull) break;
                    const uint32_t rem = dc.sz - done;
                    const uint32_t take = (translate_span && contig > 0)
                                              ? (rem < contig ? rem : static_cast<uint32_t>(contig))
                                              : (rem < (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu))
                                                     ? rem
                                                     : (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu)));
                    std::memcpy(dc.dst + done, fastmem_base + cpu, take);
                    done += take;
                }
                if (done < dc.sz) std::memset(dc.dst + done, 0, dc.sz - done);
#ifndef MARIACHII_HOST_BUILD
                flush_serial_wb(dc.dst, dc.sz);
#endif
            }
#ifndef MARIACHII_HOST_BUILD
            if (any_serial_wb) _mm_mfence();
#endif
        }
        if ((cur_frame32 & 31u) == 0u && fastmem_base != nullptr) {
            for (const auto& vc : pending_vtx_copies_) {
                if (vc.src >= fastmem_base && vc.sz > 0u) {
                    const uint64_t cva = static_cast<uint64_t>(vc.src - fastmem_base);
                    if (cva < 0x4000000000ull) platform::MarkGuestGpuActiveRange(cva, vc.sz);
                }
            }
        }
        pending_vtx_copies_.clear();
    }
    (void)gpu_copies;
    (void)dma_invals;
    // Drain Frame F-1 readbacks before launching ConstantSnapshot so draw UBO snapshots see F-1 results
    // and overlap on all 4 CCX-1 workers during bloom construction + RebuildImageRegistry()!
    FlushDeferredPrevDrain();
    last_resolve_fence_wait_ns_ = 0ull;
    ssbo_relocs_.clear();
    if (overlap_const_with_compute && !constant_snapshot_active_ && !constants_already_joined) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    // Build L1-resident bloom filters & compact active RT slot list BEFORE ResolveComputeDispatches
    // so both compute resolution and parallel graphics texture workers skip 95%+ of vol/rt/depth scans in 2 ns!
    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
    std::memset(vol_va_bloom_, 0, sizeof(vol_va_bloom_));
    std::memset(depth_va_bloom_, 0, sizeof(depth_va_bloom_));
    rt_live_count_ = 0;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].rt_va != 0) {
            if (rt_pool_[s].rt_cpu_va == 0ull) rt_pool_[s].rt_cpu_va = frame.guest.TranslateValid(rt_pool_[s].rt_va);
            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
            BloomInsert(rt_va_bloom_, rt_pool_[s].rt_va);
        }
    }
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].gpu_va != 0) {
            if (vol_pool_[vs].cpu_va == 0ull) vol_pool_[vs].cpu_va = frame.guest.TranslateValid(vol_pool_[vs].gpu_va);
            BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va);
            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va + 0x84000ull);
            }
        }
    }
    for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].zeta_va != 0 && depth_pool_[ds].view != VK_NULL_HANDLE) {
            BloomInsert(depth_va_bloom_, depth_pool_[ds].zeta_va);
        }
    }
    RebuildImageRegistry();

    // Wait for Frame F-1 (prev_slot) before mutating ssbo_pool_ or diffing GPU-written SSBOs for Frame F:
    // Guest CPU is blocked inside PresentClientBuffer here, so committing staged single-buffered RO SSBO
    // deltas and draining Frame F-1 GPU readbacks is free of both GPU and CPU races, and guarantees
    // ResolveComputeDispatches / PreSyncActiveGpuWrittenSsbos diff against Frame F-1's exact shadow state.
    // Note: CompleteSlotFence(prev_slot) + CommitStagedSsboDeltas() + DrainCompletedSsboReadbacksForSlot(prev_slot)
    // run right after ResolveDrawTextures (in ExecutePresentOnGpuThread::on_snapped, while Guest CPU is blocked in
    // PresentClientBuffer), so PreSyncActiveGpuWrittenSsbos sees the guest's Frame F CPU writes before Frame F-1
    // GPU readbacks land in guest RAM for Frame F+1.

    stats.t_tex_cbuf = TexProfNowNs();
    if (has_computes) {
        (void)VerifyCachedShaders(fastmem_base, translate_va, user, false);
        stats.compute_verify_ns = TexProfNowNs() - stats.t_tex_cbuf;
        ResolveComputeDispatches(fastmem_base, *computes, translate_va, user, &cb_open, translate_span,
                                 /*defer_gw_sync=*/(ctx_->CmdUpdateBuffer != nullptr), translate_span_ts,
                                 gpu_copies, &passes);
        BeginPendingPipelineBuilds();
    }
    frame.pre_draw_gw_add_epoch = ssbo_gw_add_epoch_;
    stats.t_tex_comp = TexProfNowNs();
    if (constant_snapshot_active_) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        stats.const_join_ns += TexProfNowNs() - cj0;
    }
    stats.t_after_cjoin = prof_tex ? TexProfNowNs() : 0ull;
    stats.upload_compile_ns = SeparateColdBuildsFromUploads();
    // Now that all 4 CCX-1 workers are idle (constants overlapped cleanly with compute), run
    // MarkCpuDirtyEntries 4-way parallel (~40 us vs ~240 us serial) before graphics texture resolve.
    if (HasDirtyPageTracking() && (translate_span != nullptr || translate_va != nullptr)) {
        struct VaSpanWrap {
            uint64_t (*fn)(uint64_t, void*);
            void* u;
        } va_wrap{translate_va, user};
        auto fallback_span = [](uint64_t gva, uint64_t* out_contig, void* u) -> uint64_t {
            const auto* w = static_cast<const VaSpanWrap*>(u);
            if (out_contig) *out_contig = 0x1000ull - (gva & 0xFFFull);
            return w->fn(gva, w->u);
        };
        auto dirty_cb = [](uint64_t cpu_va, uint64_t sz, bool cur_only, void* u) -> bool {
            const auto* rec = static_cast<const ParallelRecorder*>(u);
            return cur_only ? rec->IsDirtyPageRangeCurFrame(cpu_va, sz)
                            : rec->IsDirtyPageRange(cpu_va, sz);
        };
        auto par_for_cb = [](uint32_t count,
                             void (*body)(uint32_t begin, uint32_t end, uint32_t wid, void* u),
                             void* body_u, void* par_u) {
            static_cast<ParallelRecorder*>(par_u)->RunParallelExact(count, kMaxWorkers, body, body_u);
        };
        if (tex_cache_.MarkCpuDirtyEntries(
                cur_tlb_epoch_,
                translate_span ? translate_span : +fallback_span,
                translate_span ? user : static_cast<void*>(&va_wrap),
                dirty_cb, this, fastmem_base,
                translate_span ? translate_va : nullptr,
                translate_span_ts,
                (translate_span_ts != nullptr) ? +par_for_cb : nullptr,
                this)) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
    while (tex_cache_.HasPendingInPlaceLinear()) {
        ensure_cb();
        bool ip_full = false;
        const uint32_t ip_up = tex_cache_.UploadDirtyLinearInPlace(
            upload_cb_, fastmem_base, translate_span, translate_va, user, &ip_full);
        if (ip_full && cb_open) {
            flush_cb();
            if (ip_up == 0u) break;
        } else {
            break;
        }
    }
    stats.t_after_mcd = TexProfNowNs();

    // Wake any dormant GPU-written SSBO read by a DmaBufferCopy this frame so PreSync pushes
    // fresh CPU-written source bytes into ssbo_pool_ before vkCmdCopyBuffer copies from it.
    if (gpu_copies != nullptr && !gpu_copies->empty() && !gpu_written_ssbo_indices_.empty()) {
        const uint32_t copy_cur_f = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::DmaBufferCopy || gp.copy_bytes == 0u || gp.src_va < 0x100000ull) continue;
            const uint64_t src_end = gp.src_va + gp.copy_bytes;
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& ge = ssbo_entries_[gidx];
                if (ge.gpu_written && ge.host_va[0] != 0ull &&
                    gp.src_va >= ge.guest_va && src_end <= ge.guest_va + ge.size) {
                    ge.last_used_frame = copy_cur_f;
                }
            }
        }
    }
    // Pre-sync active GPU-written SSBOs in parallel before texture/SSBO resolution so graphics draws
    // writing SSBOs (even when no compute dispatch touched them this frame) stay 100% parallel!
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    // Refresh the compact pre-sorted active GPU-written SSBO range table once before filtering
    // pending CPU patches and aliasing DrawCbufBlocks in parallel!
    RefreshGpuWrittenRanges();
    if ((!g_bt_scratch.upload_dsts.empty() || (gpu_copies != nullptr && !gpu_copies->empty())) &&
        !pending_cpu_ssbo_patches_.empty()) {
        // Prevent stale CPU shadow diffs from overwriting batch copy/fill results written in upload_cb_
        // or GPU-timeline copies that will actually execute on primary_cb_ (InlineBufferWrite,
        // DmaBufferClear, or DmaBufferCopy whose source is GPU-resident; CPU-staging DmaBufferCopy
        // packets are skipped on primary_cb_ and rely on PreSync patches to push guest RAM updates).
        auto& gpu_exec_dsts = presync_gpu_exec_dsts_;
        gpu_exec_dsts.clear();
        if (gpu_copies != nullptr && !gpu_copies->empty()) {
            if (gpu_exec_dsts.capacity() < gpu_copies->size()) gpu_exec_dsts.reserve(gpu_copies->size());
            for (const auto& gp : *gpu_copies) {
                if (gp.copy_bytes == 0u) continue;
                bool will_exec_on_gpu = false;
                if (gp.kind == GpuCopyKind::InlineBufferWrite || gp.kind == GpuCopyKind::DmaBufferClear) {
                    will_exec_on_gpu = true;
                } else if (gp.kind == GpuCopyKind::DmaBufferCopy) {
                    will_exec_on_gpu = (gp.skip_cpu_copy != 0u) ||
                                       (FindCoveringGpuWrittenRange(gp.src_va, gp.copy_bytes) != nullptr);
                }
                if (will_exec_on_gpu) {
                    gpu_exec_dsts.push_back({gp.dst_va, gp.dst_va + gp.copy_bytes});
                }
            }
            if (!gpu_exec_dsts.empty()) {
                std::sort(gpu_exec_dsts.begin(), gpu_exec_dsts.end(),
                          [](const GpuCopyDstRange& a, const GpuCopyDstRange& b) { return a.gva < b.gva; });
                size_t gw = 0u;
                for (size_t gi = 0u; gi < gpu_exec_dsts.size(); ++gi) {
                    const auto& r = gpu_exec_dsts[gi];
                    if (gw > 0u && r.gva <= gpu_exec_dsts[gw - 1u].end) {
                        if (r.end > gpu_exec_dsts[gw - 1u].end) gpu_exec_dsts[gw - 1u].end = r.end;
                    } else {
                        gpu_exec_dsts[gw++] = r;
                    }
                }
                gpu_exec_dsts.resize(gw);
            }
        }
        pending_cpu_ssbo_patches_.EraseIf([&](uint32_t idx, uint32_t word) {
            if (idx >= ssbo_entries_.size()) return true;
            const uint64_t address = ssbo_entries_[idx].guest_va + uint64_t(word) * 4;
            for (const auto& r : g_bt_scratch.upload_dsts) {
                if (address + 4 > r.lo && address < r.hi) return true;
            }
            auto it = std::lower_bound(gpu_exec_dsts.begin(), gpu_exec_dsts.end(), address,
                [](const auto& r, uint64_t key) { return r.end <= key; });
            return it != gpu_exec_dsts.end() && it->gva < address + 4;
        });
    }
    stats.t_after_psync_only = TexProfNowNs();
    storage_timing_.presync_ns = stats.t_after_psync_only - stats.t_after_mcd;
    const bool check_gfx_wr_ssbo = pipe_cache_.HasAnyGraphicsSsboWrite();
    std::atomic<bool> any_draw_has_wr_ssbo{false};
    std::atomic<bool> any_dormant_cb_gw{false};
    auto& wr_ssbo_draws = worker_write_candidates_;
    for (auto& ids : wr_ssbo_draws) ids.clear();
    const bool gw_cb_ran = (!gpu_written_ranges_.empty() && n > 0u);
    if (gw_cb_ran) {
        struct CbOvlCand {
            uint32_t draw_idx;
            uint8_t is_tess;
            uint8_t stage;
            uint8_t slot;
            uint8_t pad;
        };
        std::vector<CbOvlCand> ovl_cands[kMaxWorkers];
        struct GwCbCtx {
            ParallelRecorder* self;
            const DrawPacket* draws;
            DrawResources* draw_res;
            std::vector<CbOvlCand>* ovl_cands;
            std::vector<uint32_t>* wr_draws;
            uint32_t cur_frame;
            bool check_wr_ssbo;
            std::atomic<bool>* any_draw_has_wr;
            std::atomic<bool>* any_dormant_gw;
            std::atomic<bool>* any_ovl_cand;
        } gw_ctx{this, draws.data(), draw_res.data(), ovl_cands, wr_ssbo_draws, cur_frame32, check_gfx_wr_ssbo,
                 &any_draw_has_wr_ssbo, &any_dormant_cb_gw, &any_draw_has_wr_ssbo};
        std::atomic<bool> any_ovl_cand{false};
        gw_ctx.any_ovl_cand = &any_ovl_cand;
        RunParallelFor(
            static_cast<uint32_t>(n),
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* c = static_cast<GwCbCtx*>(u);
                auto* self = c->self;
                const uint64_t min_g = self->gpu_written_min_g_;
                const uint64_t max_e = self->gpu_written_max_e_;
                const bool bloom_all = self->gpu_written_bloom_all_;
                const uint64_t ubo_align =
                    (self->ctx_ && self->ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                        ? static_cast<uint64_t>(self->ctx_->props.limits.minUniformBufferOffsetAlignment)
                        : 256ull;
                uint64_t last_gva[3][18]{};
                const GpuSsboRange* last_r[3][18]{};
                uint64_t last_no_ovl_gva[3][18]{};
                uint32_t last_no_ovl_sz[3][18]{};
                uint32_t last_pid = 0;
                const shader::CompiledPipeline* last_cp = nullptr;
                const uint64_t ubo_base = self->ubo_ring_.GpuBase();
                const uint64_t ubo_size = self->ubo_ring_.Capacity();
                const auto map_ubo = [&](uint64_t address, uint32_t offset) -> const uint8_t* {
                    if (!ubo_base || address < ubo_base || address - ubo_base >= ubo_size) return nullptr;
                    return self->TryMapCbufHostPtr(address, offset, 16);
                };
                const auto exact = [&](uint64_t address, uint32_t bytes) {
                    return resolve_internal::ExactWriterCovers(self->ssbo_hash_, self->ssbo_entries_,
                                                               address, bytes);
                };
                bool local_dormant_gw = false;
                bool local_ovl = false;
                auto& my_cands = c->ovl_cands[wid & (kMaxWorkers - 1u)];
                auto& my_wr_draws = c->wr_draws[wid & (kMaxWorkers - 1u)];
                if (c->check_wr_ssbo) my_wr_draws.reserve(end - begin);
                std::vector<const GpuSsboRange*> tmp_ovl;
                for (uint32_t di = begin; di < end; ++di) {
                    DrawCbufBlock* blk = c->draw_res[di].cbufs;
                    DrawTessInfo* ti = c->draw_res[di].tess;
                    const bool is_owner = (blk != nullptr && blk->owner_draw == di);
                    if (!is_owner && ti == nullptr && !c->check_wr_ssbo) continue;
                    const uint32_t pid = c->draws[di].pipeline_id;
                    const shader::CompiledPipeline* cp =
                        (pid == 0u) ? nullptr : ((pid == last_pid) ? last_cp : self->pipe_cache_.FindById(pid));
                    last_pid = pid;
                    last_cp = cp;
                    const bool writes = c->check_wr_ssbo && cp && cp->has_wr_ssbo;
                    if (writes && (!is_owner || ti) &&
                        !resolve_internal::SharesWriterCheck(c->draws, c->draw_res, di))
                        my_wr_draws.push_back(di);
                    const auto pending_before = my_cands.size();
                    if (__builtin_expect(ti != nullptr, 0)) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            uint32_t m = ti->cb_guest_mask[ts];
                            if (cp != nullptr) m &= cp->cbuf_need_mask[3u + ts];
                            while (m != 0u) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= m - 1u;
                                const uint64_t cg = ti->cb_guest_va[ts][sl];
                                const uint32_t need_cb = (ti->cb_size[ts][sl] > 0u) ? ti->cb_size[ts][sl] : 1u;
                                if (cg + need_cb > min_g && cg < max_e) {
                                    bool aliased = false;
                                    if (cg >= min_g &&
                                        (bloom_all || GwBloomMayContain(self->gpu_written_bloom_, cg & ~0xFFFFull))) {
                                        if (const GpuSsboRange* r = self->FindCoveringGpuWrittenRange(cg, need_cb);
                                            r != nullptr && !r->xfb_only) {
                                            const uint64_t off = cg - r->gva;
                                            const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                            const uint32_t eff_sz = (ti->cb_size[ts][sl] == 0u || ti->cb_size[ts][sl] > avail)
                                                                        ? avail : ti->cb_size[ts][sl];
                                            if (((r->hva + off) & (ubo_align - 1ull)) == 0ull &&
                                                self->IsValidSsboHostRange(r->hva + off, eff_sz)) {
                                                auto& ge = self->ssbo_entries_[r->entry_idx];
                                                if (!ge.cpu_no_access && ge.last_presync_frame != c->cur_frame) {
                                                    local_dormant_gw = true;
                                                }
                                                ti->cb_host_va[ts][sl] = r->hva + off;
                                                ti->cb_size[ts][sl] = eff_sz;
                                                ti->cb_valid_mask[ts] |= (1u << sl);
                                                aliased = true;
                                            }
                                        }
                                    }
                                    if (!aliased && ti->cb_size[ts][sl] > 0u && ti->cb_size[ts][sl] <= 65536u &&
                                        ti->cb_host_va[ts][sl] != 0ull) {
                                        const uint64_t pg0 = cg & ~0xFFFFull;
                                        const uint64_t pg1 = (cg + need_cb - 1ull) & ~0xFFFFull;
                                        if (bloom_all ||
                                            GwBloomMayContain(self->gpu_written_bloom_, pg0) ||
                                            (pg1 != pg0 && GwBloomMayContain(self->gpu_written_bloom_, pg1))) {
                                            self->CollectOverlappingGpuWrittenRanges(cg, need_cb, tmp_ovl);
                                            if (!tmp_ovl.empty()) {
                                                my_cands.push_back({di, 1u, static_cast<uint8_t>(ts),
                                                                    static_cast<uint8_t>(sl), 0u});
                                                local_ovl = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!is_owner) continue;
                    const uint32_t st_end = (blk->guest_mask[2] != 0u) ? 3u : 2u;
                    for (uint32_t st = 0; st < st_end; ++st) {
                        uint32_t m = blk->guest_mask[st];
                        if (cp != nullptr) m &= cp->cbuf_need_mask[st];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            auto& ce = blk->Entry(st, sl);
                            const uint64_t cg = ce.guest_va;
                            const GpuSsboRange* r = nullptr;
                            const uint32_t need_cb = (ce.size > 0u) ? ce.size : 1u;
                            if (cg == last_gva[st][sl] &&
                                (last_r[st][sl] == nullptr || cg + need_cb <= last_r[st][sl]->end)) {
                                r = last_r[st][sl];
                            } else {
                                if (cg >= min_g && cg < max_e &&
                                    (bloom_all || GwBloomMayContain(self->gpu_written_bloom_, cg & ~0xFFFFull))) {
                                    r = self->FindCoveringGpuWrittenRange(cg, need_cb);
                                }
                                last_gva[st][sl] = cg;
                                last_r[st][sl] = r;
                            }
                            bool aliased = false;
                            if (r != nullptr && !r->xfb_only) {
                                const uint64_t off = cg - r->gva;
                                const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                const uint32_t eff_sz = (ce.size == 0u || ce.size > avail) ? avail : ce.size;
                                if (((r->hva + off) & (ubo_align - 1ull)) == 0ull &&
                                    self->IsValidSsboHostRange(r->hva + off, eff_sz)) {
                                    auto& ge = self->ssbo_entries_[r->entry_idx];
                                    if (!ge.cpu_no_access && ge.last_presync_frame != c->cur_frame) {
                                        local_dormant_gw = true;
                                    }
                                    ce.host_va = r->hva + off;
                                    ce.size = eff_sz;
                                    blk->valid_mask[st] |= (1u << sl);
                                    aliased = true;
                                }
                            }
                            if (!aliased && ce.size > 0u && ce.size <= 65536u && ce.host_va != 0ull &&
                                cg + need_cb > min_g && cg < max_e &&
                                !(cg == last_no_ovl_gva[st][sl] && need_cb == last_no_ovl_sz[st][sl])) {
                                const uint64_t pg0 = cg & ~0xFFFFull;
                                const uint64_t pg1 = (cg + need_cb - 1ull) & ~0xFFFFull;
                                bool hit = false;
                                if (bloom_all ||
                                    GwBloomMayContain(self->gpu_written_bloom_, pg0) ||
                                    (pg1 != pg0 && GwBloomMayContain(self->gpu_written_bloom_, pg1))) {
                                    self->CollectOverlappingGpuWrittenRanges(cg, need_cb, tmp_ovl);
                                    hit = !tmp_ovl.empty();
                                }
                                if (hit) {
                                    my_cands.push_back({di, 0u, static_cast<uint8_t>(st),
                                                        static_cast<uint8_t>(sl), 0u});
                                    local_ovl = true;
                                } else {
                                    last_no_ovl_gva[st][sl] = cg;
                                    last_no_ovl_sz[st][sl] = need_cb;
                                }
                            }
                        }
                    }
                    // An owner has finished patching its own block. Splices
                    // may still replace it, and SSBO sources can still sync.
                    if (writes && !ti && (my_cands.size() != pending_before ||
                        !resolve_internal::DirectWritersCovered(*cp, *blk, map_ubo, exact)))
                        my_wr_draws.push_back(di);
                }
                if (!my_wr_draws.empty()) c->any_draw_has_wr->store(true, std::memory_order_relaxed);
                if (local_dormant_gw) c->any_dormant_gw->store(true, std::memory_order_relaxed);
                if (local_ovl) c->any_ovl_cand->store(true, std::memory_order_relaxed);
            },
            &gw_ctx);
        if (any_ovl_cand.load(std::memory_order_acquire) && ubo_ring_.Capacity() > 0u) {
            const uint64_t ubo_base = ubo_ring_.GpuBase();
            const uint64_t ubo_cap = ubo_ring_.Capacity();
            const uint64_t ubo_align =
                (ctx_ && ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                    ? static_cast<uint64_t>(ctx_->props.limits.minUniformBufferOffsetAlignment)
                    : 256ull;
            auto find_pass_for_draw = [&](uint32_t di) -> uint32_t {
                size_t lo = 0u, hi = passes.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (passes[mid].first_draw + passes[mid].draw_count <= di) lo = mid + 1u;
                    else hi = mid;
                }
                return (lo < passes.size()) ? static_cast<uint32_t>(lo) : 0u;
            };
            std::vector<uint32_t> buf_copy_indices;
            if (gpu_copies != nullptr) {
                buf_copy_indices.reserve(gpu_copies->size());
                for (uint32_t gi = 0u; gi < static_cast<uint32_t>(gpu_copies->size()); ++gi) {
                    const auto& gp = (*gpu_copies)[gi];
                    if ((gp.kind == GpuCopyKind::DmaBufferCopy ||
                         gp.kind == GpuCopyKind::DmaBufferClear ||
                         gp.kind == GpuCopyKind::InlineBufferWrite) &&
                        gp.copy_bytes > 0u) {
                        buf_copy_indices.push_back(gi);
                    }
                }
            }
            struct PieceEpoch {
                uint32_t latest_copy_idx = UINT32_MAX;
                uint32_t latest_cs_idx = UINT32_MAX;
                uint8_t prev_frame_written = 0;
            };
            auto range_written_by_pass = [&](uint32_t entry_idx, uint64_t ov_lo, uint64_t ov_hi,
                                             uint32_t pass_idx, PieceEpoch* out_epoch) -> bool {
                if (entry_idx >= ssbo_entries_.size()) return false;
                const auto& ge = ssbo_entries_[entry_idx];
                bool written = false;
                PieceEpoch ep{};
                if (ge.last_gpu_write_frame != 0u && ge.last_gpu_write_frame < cur_frame32) {
                    written = true;
                    ep.prev_frame_written = 1u;
                }
                if (ge.last_gpu_write_cs_idx != UINT32_MAX && computes != nullptr &&
                    ge.last_gpu_write_cs_idx < computes->size() &&
                    (*computes)[ge.last_gpu_write_cs_idx].before_pass_index <= pass_idx) {
                    written = true;
                    ep.latest_cs_idx = ge.last_gpu_write_cs_idx;
                }
                if (!buf_copy_indices.empty()) {
                    for (const uint32_t gi : buf_copy_indices) {
                        const auto& gp = (*gpu_copies)[gi];
                        if (gp.before_pass_index > pass_idx) break;
                        if (gp.dst_va < ov_hi && gp.dst_va + gp.copy_bytes > ov_lo) {
                            written = true;
                            ep.latest_copy_idx = gi;
                        }
                    }
                }
                if (written && out_epoch != nullptr) {
                    *out_epoch = ep;
                }
                return written;
            };
            struct SpliceCacheEntry {
                uint64_t base_ubo_off;
                uint32_t cb_size;
                uint32_t pass_idx;
                uint64_t splice_va;
                uint32_t first_piece;
                uint32_t first_epoch;
                uint32_t piece_count;
            };
            std::vector<SpliceCacheEntry> splice_cache;
            std::vector<PieceEpoch> splice_epochs;
            std::vector<const GpuSsboRange*> ovl_ranges;
            std::vector<std::pair<CbSplicePiece, PieceEpoch>> cur_items;
            std::vector<CbSplicePiece> cur_pieces;
            bool woke_dormant = false;
            for (uint32_t wid = 0u; wid < kMaxWorkers; ++wid) {
                for (const auto& cand : ovl_cands[wid]) {
                    uint64_t cg = 0ull;
                    uint64_t base_hva = 0ull;
                    uint32_t cb_sz = 0u;
                    if (cand.is_tess) {
                        auto* ti = draw_res[cand.draw_idx].tess;
                        if (!ti) continue;
                        cg = ti->cb_guest_va[cand.stage][cand.slot];
                        base_hva = ti->cb_host_va[cand.stage][cand.slot];
                        cb_sz = ti->cb_size[cand.stage][cand.slot];
                    } else {
                        auto* blk = draw_res[cand.draw_idx].cbufs;
                        if (!blk) continue;
                        auto& ce = blk->Entry(cand.stage, cand.slot);
                        cg = ce.guest_va;
                        base_hva = ce.host_va;
                        cb_sz = ce.size;
                    }
                    if (cb_sz == 0u || cb_sz > 65536u || base_hva < ubo_base ||
                        base_hva - ubo_base + cb_sz > ubo_cap) {
                        continue;
                    }
                    const uint32_t pass_idx = find_pass_for_draw(cand.draw_idx);
                    CollectOverlappingGpuWrittenRanges(cg, cb_sz, ovl_ranges);
                    cur_items.clear();
                    for (const auto* r : ovl_ranges) {
                        if (r->entry_idx >= ssbo_entries_.size()) continue;
                        const uint64_t ov_lo = (cg > r->gva) ? cg : r->gva;
                        const uint64_t ov_hi = (cg + cb_sz < r->end) ? (cg + cb_sz) : r->end;
                        if (ov_hi <= ov_lo) continue;
                        PieceEpoch ep{};
                        if (!range_written_by_pass(r->entry_idx, ov_lo, ov_hi, pass_idx, &ep)) continue;
                        auto& ge = ssbo_entries_[r->entry_idx];
                        ge.last_used_frame = cur_frame32;
                        if (!ge.cpu_no_access && ge.last_presync_frame != cur_frame32) {
                            woke_dormant = true;
                        }
                        cur_items.push_back({{r->entry_idx,
                                              static_cast<uint32_t>(ov_lo - r->gva),
                                              static_cast<uint32_t>(ov_lo - cg),
                                              static_cast<uint32_t>(ov_hi - ov_lo)},
                                             ep});
                    }
                    if (cur_items.empty()) continue;
                    // Sort so later GPU writers overwrite earlier ones deterministically.
                    std::sort(cur_items.begin(), cur_items.end(),
                              [&](const auto& ia, const auto& ib) {
                                  const auto& a = ia.first;
                                  const auto& b = ib.first;
                                  const auto& ea = ssbo_entries_[a.entry_idx];
                                  const auto& eb = ssbo_entries_[b.entry_idx];
                                  if (ea.last_gpu_write_frame != eb.last_gpu_write_frame) {
                                      return ea.last_gpu_write_frame < eb.last_gpu_write_frame;
                                  }
                                  const uint32_t ca = (ea.last_gpu_write_cs_idx == UINT32_MAX) ? 0u : (ea.last_gpu_write_cs_idx + 1u);
                                  const uint32_t cb = (eb.last_gpu_write_cs_idx == UINT32_MAX) ? 0u : (eb.last_gpu_write_cs_idx + 1u);
                                  if (ca != cb) return ca < cb;
                                  return a.dst_rel_off < b.dst_rel_off;
                              });
                    const uint64_t base_ubo_off = base_hva - ubo_base;
                    uint64_t splice_va = 0ull;
                    for (const auto& sce : splice_cache) {
                        if (sce.base_ubo_off != base_ubo_off || sce.cb_size != cb_sz ||
                            sce.piece_count != cur_items.size()) {
                            continue;
                        }
                        bool same = true;
                        for (uint32_t pi = 0u; pi < sce.piece_count; ++pi) {
                            const auto& p0 = pending_cb_splice_pieces_[sce.first_piece + pi];
                            const auto& p1 = cur_items[pi].first;
                            const auto& e0 = splice_epochs[sce.first_epoch + pi];
                            const auto& e1 = cur_items[pi].second;
                            if (p0.entry_idx != p1.entry_idx ||
                                p0.src_in_entry_off != p1.src_in_entry_off ||
                                p0.dst_rel_off != p1.dst_rel_off ||
                                p0.copy_bytes != p1.copy_bytes ||
                                e0.latest_copy_idx != e1.latest_copy_idx ||
                                e0.latest_cs_idx != e1.latest_cs_idx ||
                                e0.prev_frame_written != e1.prev_frame_written) {
                                same = false;
                                break;
                            }
                        }
                        if (same) {
                            splice_va = sce.splice_va;
                            break;
                        }
                    }
                    if (splice_va == 0ull) {
                        void* splice_cpu = nullptr;
                        if (!ubo_ring_.AllocateSlot(cur_ubo_slot_, cb_sz, ubo_align, &splice_cpu, &splice_va, nullptr)) {
                            continue;
                        }
                        if (splice_cpu != nullptr && ubo_ring_.MappedBase() != nullptr &&
                            base_ubo_off + cb_sz <= ubo_ring_.Capacity()) {
                            std::memcpy(splice_cpu, ubo_ring_.MappedBase() + base_ubo_off, cb_sz);
                        }
                        cur_pieces.clear();
                        cur_pieces.reserve(cur_items.size());
                        const uint32_t first_e = static_cast<uint32_t>(splice_epochs.size());
                        for (const auto& it : cur_items) {
                            cur_pieces.push_back(it.first);
                            splice_epochs.push_back(it.second);
                        }
                        const uint32_t first_p = static_cast<uint32_t>(pending_cb_splice_pieces_.size());
                        pending_cb_splice_pieces_.insert(pending_cb_splice_pieces_.end(),
                                                         cur_pieces.begin(), cur_pieces.end());
                        const uint32_t pcnt = static_cast<uint32_t>(cur_pieces.size());
                        pending_cb_splices_.push_back({pass_idx, UINT32_MAX, base_ubo_off,
                                                       splice_va - ubo_base, cb_sz, first_p, pcnt});
                        splice_cache.push_back({base_ubo_off, cb_sz, pass_idx, splice_va, first_p, first_e, pcnt});
                    }
                    if (cand.is_tess) {
                        auto* ti = draw_res[cand.draw_idx].tess;
                        ti->cb_host_va[cand.stage][cand.slot] = splice_va;
                        ti->cb_valid_mask[cand.stage] |= (1u << cand.slot);
                    } else {
                        auto* blk = draw_res[cand.draw_idx].cbufs;
                        blk->Entry(cand.stage, cand.slot).host_va = splice_va;
                        blk->valid_mask[cand.stage] |= (1u << cand.slot);
                    }
                }
            }
            if (woke_dormant) {
                any_dormant_cb_gw.store(true, std::memory_order_release);
            }
        }
        if (pending_cb_splices_.size() > 1u) {
            std::stable_sort(pending_cb_splices_.begin(), pending_cb_splices_.end(),
                             [](const PendingCbSplice& a, const PendingCbSplice& b) {
                                 if (a.before_pass_index != b.before_pass_index) {
                                     return a.before_pass_index < b.before_pass_index;
                                 }
                                 return a.before_compute_index < b.before_compute_index;
                             });
        }
        if (any_dormant_cb_gw.load(std::memory_order_acquire)) {
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& ge = ssbo_entries_[gidx];
                if (ge.gpu_written && ge.host_va[0] != 0 && !ge.cpu_no_access &&
                    ge.last_used_frame == cur_frame32 && ge.last_presync_frame != cur_frame32) {
                    SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                }
            }
        }
    }
    stats.t_tex_psync = TexProfNowNs();
    storage_timing_.copy_ns = stats.t_tex_psync - stats.t_after_psync_only;

    // Graphics aliases are the first consumer of geometry. Let the planner
    // run through compute and SSBO presync. Publish offsets only after those
    // worker jobs finish, then fold the transfers into texture resolution.
    stats.pub_geom_ns = 0ull;
    if (constants_ready) {
        const uint64_t t_pub0 = prof_tex ? TexProfNowNs() : 0ull;
        publish_geometry(user);
        if (t_pub0 != 0ull) stats.pub_geom_ns = TexProfNowNs() - t_pub0;
        if ((cur_frame32 & 31u) == 0u && fastmem_base != nullptr) {
            for (const auto& vc : pending_vtx_copies_) {
                if (vc.src >= fastmem_base && vc.sz > 0u) {
                    const uint64_t cva = static_cast<uint64_t>(vc.src - fastmem_base);
                    if (cva < 0x4000000000ull) platform::MarkGuestGpuActiveRange(cva, vc.sz);
                }
            }
        }
        next_vtx_cp_.store(0, std::memory_order_relaxed);
        stats.prof_vtx_n = pending_vtx_copies_.size();
        if (prof_tex)
            for (const auto& vc : pending_vtx_copies_) stats.prof_vtx_bytes += vc.sz;
    }

    // 2. Parallel read-only texture/SSBO resolution across 4 workers!
    //    Any draw with a cache miss, new sampler/SSBO, self-sample RT, or dirty font atlas sets tex_needs_serial_[di] = 1.
    frame_has_gfx_bda_span_table_.store(0u, std::memory_order_relaxed);
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) worker_bda_span_draws_[w].clear();
    serial_bda_span_draws_.clear();
    frame.used_parallel_tex = false;
    frame.early_bindings = true;
    snapshot_draw_reads_.Begin(n, false);
    stats.wr_chk_ns = 0ull;
    frame.gw_gen_pre_par = gpu_written_ranges_gen_;
    job_allow_ephemeral_ro_ssbo_ = false;
    job_gpu_copies_ = gpu_copies;
    if (translate_span_ts != nullptr && n >= 64u) {
        if (!shared_tic_) {
            shared_tic_ = std::make_unique<SharedTicSlot[]>(kSharedTicSlots);
        }
        if (++worker_tex_epoch_ >= 0x3FFFFFFFu) {
            for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
                if (!worker_tic_[wi].empty()) std::memset(worker_tic_[wi].data(), 0, worker_tic_[wi].size() * sizeof(WorkerTicSlot));
                if (!worker_tsc_[wi].empty()) std::memset(worker_tsc_[wi].data(), 0, worker_tsc_[wi].size() * sizeof(WorkerTscSlot));
                if (!worker_ssbo_[wi].empty()) std::memset(worker_ssbo_[wi].data(), 0, worker_ssbo_[wi].size() * sizeof(WorkerSsboSlot));
            }
            for (uint32_t si = 0; si < kSharedTicSlots; ++si) {
                shared_tic_[si].state.store(0u, std::memory_order_relaxed);
            }
            std::memset(worker_bset_, 0, sizeof(worker_bset_));
            std::memset(worker_ssbo_bset_, 0, sizeof(worker_ssbo_bset_));
            std::memset(worker_tex_bset_, 0, sizeof(worker_tex_bset_));
            worker_tex_epoch_ = 1u;
        }
        for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
            if (worker_tic_[wi].size() != kWorkerTicSlots) worker_tic_[wi].assign(kWorkerTicSlots, WorkerTicSlot{});
            if (worker_tsc_[wi].size() != 512u) worker_tsc_[wi].assign(512u, WorkerTscSlot{});
            if (worker_ssbo_[wi].size() != kWorkerSsboSlots) worker_ssbo_[wi].assign(kWorkerSsboSlots, WorkerSsboSlot{});
        }
        tex_needs_serial_.assign(n, 0);
        std::memset(frame_mrt_promote_bloom_, 0, sizeof(frame_mrt_promote_bloom_));
        for (const auto& pb_m : passes) {
            const uint32_t rcnt = (pb_m.rt_count >= 1u && pb_m.rt_count <= 8u) ? pb_m.rt_count : 1u;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb_m.rt_vas[0] == 0) ? pb_m.rt_va : pb_m.rt_vas[r];
                if (rva != 0ull) {
                    BloomInsert(frame_mrt_promote_bloom_, rva);
                }
            }
        }
        pass_self_sample_depth_.assign(passes.size(), 0u);
        pass_has_depth_sample_.assign(passes.size(), 0u);
        pass_self_sample_rt_.assign(passes.size(), 0u);
        pass_self_scratch_slots_.assign(passes.size() * 8u, 0u);
        pass_first_self_sample_draw_.assign(passes.size(), UINT32_MAX);
        pass_sampled_.resize(passes.size());
        for (auto& ps : pass_sampled_) ps.Clear();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            worker_pass_sampled_[w].resize(passes.size());
            for (auto& ps : worker_pass_sampled_[w]) ps.Clear();
        }
        RefreshAllGwRanges();
        const uint64_t t_wr_chk0 = prof_tex ? TexProfNowNs() : 0ull;
        bool any_unregistered_draw_wr_ssbo = false;
        if (check_gfx_wr_ssbo && (!gw_cb_ran || any_draw_has_wr_ssbo.load(std::memory_order_relaxed))) {
            std::atomic<bool> unreg_flag{false};
            struct WrChkCtx {
                ParallelRecorder* self;
                const DrawPacket* draws;
                const DrawResources* draw_res;
                const uint8_t* fastmem_base;
                TranslateSpanWorkerFn translate_span_ts;
                void* user;
                uint64_t ubo_base;
                const uint8_t* ubo_cpu;
                std::atomic<bool>* any_unreg;
            } wr_ctx{this, draws.data(), draw_res.data(), fastmem_base, translate_span_ts, user,
                     ubo_ring_.GpuBase(), ubo_ring_.MappedBase(), &unreg_flag};
            auto check_wr_list = [](const uint32_t* draw_ids, uint32_t cnt, uint32_t begin, uint32_t end,
                                    uint32_t wid, WrChkCtx* c) {
                if (c->any_unreg->load(std::memory_order_relaxed)) return;
                auto* self = c->self;
                const auto& all_gw = self->all_gw_ranges_;
                const uint64_t min_g = self->all_gw_min_g_;
                const uint64_t max_e = self->all_gw_max_e_;
                auto is_covered = [&](uint64_t gva, uint32_t sz) -> bool {
                    if (all_gw.empty() || gva < min_g || gva >= max_e) return false;
                    if (resolve_internal::ExactWriterCovers(self->ssbo_hash_, self->ssbo_entries_, gva, sz))
                        return true;
                    if (!self->AllGwBloomMayContainPoint(gva)) return false;
                    const uint64_t g_end = gva + sz;
                    size_t lo = 0, hi = all_gw.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (all_gw[mid].prefix_max_end <= gva) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t ri = lo; ri < all_gw.size(); ++ri) {
                        const auto& r = all_gw[ri];
                        if (r.gva > gva) break;
                        if (g_end <= r.end) return true;
                    }
                    return false;
                };
                uint32_t chk_pid = 0u;
                const shader::CompiledPipeline* chk_cp = nullptr;
                const DrawCbufBlock* last_chk_blk = nullptr;
                uint32_t last_chk_pid = 0u;
                struct CovSrcSlot { uint64_t host, guest; uint32_t size, off, ind; };
                struct CovGvaSlot { uint64_t gva; uint32_t sz; uint32_t pad; };
                constexpr uint32_t kCoverageSlots = 64;
                CovSrcSlot cov_src_tab[kCoverageSlots]{};
                CovGvaSlot cov_gva_tab[kCoverageSlots]{};
                const uint32_t i_end = (draw_ids != nullptr) ? cnt : end;
                const uint32_t i_beg = (draw_ids != nullptr) ? 0u : begin;
                for (uint32_t idx_i = i_beg; idx_i < i_end; ++idx_i) {
                    if (draw_ids && idx_i + 6u < i_end)
                        __builtin_prefetch(&c->draw_res[draw_ids[idx_i + 6u]], 0, 1);
                    const uint32_t di = (draw_ids != nullptr) ? draw_ids[idx_i] : idx_i;
                    const uint32_t pid = c->draws[di].pipeline_id;
                    if (pid == 0u) continue;
                    const auto& dr_chk = c->draw_res[di];
                    if (dr_chk.cbufs != nullptr && dr_chk.cbufs == last_chk_blk &&
                        dr_chk.tess == nullptr && pid == last_chk_pid) {
                        continue;
                    }
                    if (pid != chk_pid) {
                        chk_pid = pid;
                        chk_cp = self->pipe_cache_.FindById(pid);
                    }
                    if (chk_cp == nullptr || !chk_cp->has_wr_ssbo) continue;
                    if (dr_chk.cbufs == nullptr && dr_chk.tess == nullptr) {
                        c->any_unreg->store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (uint8_t bi_u8 : chk_cp->ssbo_binding_indices) {
                        const auto& b = chk_cp->bindings[bi_u8];
                        if (!b.is_written || b.cbuf_index >= 18u) continue;
                        const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                        uint64_t sgva = 0ull, ssz = 0ull;
                        const auto cs = dr_chk.GetCbufSlot(st_idx, b.cbuf_index);
                        const uint64_t src_key = cs.has_valid ? cs.host_va : cs.guest_va;
                        if (shader::IsHandleProgramSsboBinding(b) || shader::IsBdaBufferTableBinding(b) || shader::IsBdaSpanTableBinding(b)) {
                            c->any_unreg->store(true, std::memory_order_relaxed);
                            return;
                        }
                        const auto src_h = ((src_key >> 6) ^ (src_key >> 14) ^ (b.cbuf_offset >> 2) ^
                                            b.indirect_offset) & (kCoverageSlots - 1u);
                        auto& prev = cov_src_tab[src_h];
                        if (src_key && prev.host == cs.host_va && prev.guest == cs.guest_va &&
                            prev.size == cs.size && prev.off == b.cbuf_offset && prev.ind == b.indirect_offset) continue;
                        const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                        const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                        const bool has_indirect = shader::IsIndirectSsboBinding(b);
                        if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                            sgva = cs.guest_va;
                            ssz = cs.size;
                        } else {
                            const uint8_t* cptr =
                                (cs.has_valid && b.cbuf_offset + 8u <= cs.size)
                                    ? c->self->TryMapCbufHostPtr(cs.host_va, b.cbuf_offset, 8u)
                                    : nullptr;
                            if (cptr != nullptr) {
                                std::memcpy(&sgva, cptr, 8);
                                if (!is_bindless_cbuf && b.cbuf_offset + 16u <= cs.size) {
                                    if (const uint8_t* szp = c->self->TryMapCbufHostPtr(cs.host_va, b.cbuf_offset + 8u, 8u)) {
                                        std::memcpy(&ssz, szp, 8);
                                    }
                                }
                            } else if (cs.has_guest && cs.guest_va != 0ull && c->fastmem_base != nullptr) {
                                auto tr_w = [&](uint64_t gva, uint64_t* cg) {
                                    return c->translate_span_ts(gva, cg, wid, c->user);
                                };
                                if (!ReadGuestBytesSpan(c->fastmem_base, cs.guest_va + b.cbuf_offset, &sgva, 8u, tr_w)) {
                                    sgva = 0ull;
                                } else if (!is_bindless_cbuf) {
                                    ReadGuestBytesSpan(c->fastmem_base, cs.guest_va + b.cbuf_offset + 8u, &ssz, 8u, tr_w);
                                }
                            }
                            if (is_bindless_cbuf) {
                                shader::DecodeBindlessCbufDesc(sgva, &sgva, &ssz);
                            }
                        }
                        sgva &= 0xFFFFFFFFFFull;
                        if (is_bindless_table) {
                            uint64_t hb = 0ull;
                            uint32_t hsz = 0u;
                            if (c->self->ResolveBindlessCbufTableSpan(sgva, ssz, c->fastmem_base, nullptr, nullptr,
                                                                      c->translate_span_ts, wid, c->user, &hb, &hsz)) {
                                sgva = hb;
                                ssz = hsz;
                            } else {
                                sgva = 0ull;
                                ssz = 0ull;
                            }
                        } else if (sgva >= 0x100000ull && has_indirect &&
                            c->fastmem_base != nullptr) {
                            auto tr_w = [&](uint64_t gva, uint64_t* cg) {
                                return c->translate_span_ts(gva, cg, wid, c->user);
                            };
                            uint64_t ind_gva = 0ull;
                            if (ReadGuestBytesSpan(c->fastmem_base, sgva + b.indirect_offset, &ind_gva, 8u, tr_w)) {
                                sgva = ind_gva & 0xFFFFFFFFFFull;
                                ssz = 0ull;
                            } else {
                                sgva = 0ull;
                            }
                        }
                        sgva &= ~15ull;
                        if (sgva >= 0x100000ull) {
                            uint32_t wsz = 65536u;
                            if (!has_indirect && ssz >= 4u && (ssz & 3u) == 0u &&
                                ssz <= 64u * 1024u * 1024u) {
                                wsz = static_cast<uint32_t>(ssz);
                            } else if (ssz >= 16u && ssz <= 64u * 1024u * 1024u) {
                                wsz = static_cast<uint32_t>(ssz);
                            }
                            const uint32_t gva_h = static_cast<uint32_t>((sgva >> 6) ^ (sgva >> 18)) &
                                                   (kCoverageSlots - 1u);
                            if (!(cov_gva_tab[gva_h].gva == sgva && wsz <= cov_gva_tab[gva_h].sz)) {
                                if (!is_covered(sgva, wsz)) {
                                    c->any_unreg->store(true, std::memory_order_relaxed);
                                    return;
                                }
                                cov_gva_tab[gva_h] = {sgva, wsz, 0u};
                            }
                            if (src_key != 0ull) {
                                prev = {cs.host_va, cs.guest_va, cs.size, b.cbuf_offset, b.indirect_offset};
                            }
                        }
                    }
                    if (dr_chk.cbufs != nullptr && dr_chk.tess == nullptr) {
                        last_chk_blk = dr_chk.cbufs;
                        last_chk_pid = pid;
                    }
                }
            };
            if (gw_cb_ran) {
                uint32_t total = 0;
                for (const auto& ids : wr_ssbo_draws) total += static_cast<uint32_t>(ids.size());
                struct WrCandidates {
                    WrChkCtx* ctx;
                    decltype(check_wr_list)* fn;
                } job{&wr_ctx, &check_wr_list};
                RunParallelExact(total, kMaxWorkers,
                    [](uint32_t begin, uint32_t end, uint32_t wid, void* data) {
                        auto* w = static_cast<WrCandidates*>(data);
                        resolve_internal::VisitWriteCandidates(w->ctx->self->worker_write_candidates_, begin, end,
                            [&](const uint32_t* ids, uint32_t count) {
                                (*w->fn)(ids, count, 0, 0, wid, w->ctx);
                            });
                    }, &job);
            } else {
                struct WrParWrap {
                    WrChkCtx* ctx;
                    decltype(check_wr_list)* fn;
                } wp{&wr_ctx, &check_wr_list};
                RunParallelFor(
                    static_cast<uint32_t>(n),
                    [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                        auto* w = static_cast<WrParWrap*>(u);
                        (*w->fn)(nullptr, 0u, begin, end, wid, w->ctx);
                    },
                    &wp);
            }
            any_unregistered_draw_wr_ssbo = unreg_flag.load(std::memory_order_relaxed);
        }
        stats.wr_chk_ns = prof_tex ? (TexProfNowNs() - t_wr_chk0) : 0ull;
        job_gpu_copies_ = gpu_copies;
        job_allow_ephemeral_ro_ssbo_ = !any_unregistered_draw_wr_ssbo;
        cur_passes_ = &passes;
        cur_draws_ = &draws;
        cur_draw_res_mut_ = &draw_res;
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        next_tex_draw_.store(0, std::memory_order_relaxed);
        frame_has_quad_draws_.store(0u, std::memory_order_relaxed);

        snapshot_draw_reads_.Begin(n, pipe_cache_.HasAnyPtrListFill(), ctx_ && ctx_->has_transform_feedback);
        DispatchWorkers(WorkerJobKind::ResolveTextures, kMaxWorkers);
        frame.early_bindings = false;
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            frame.early_bindings |= worker_needs_bindings_[w];
            const auto& wps = worker_pass_sampled_[w];
            for (size_t pi = 0; pi < passes.size() && pi < wps.size(); ++pi) {
                pass_sampled_[pi].MergeFrom(wps[pi]);
            }
        }
        for (size_t pi = 0; pi < passes.size() && pi < pass_self_sample_depth_.size(); ++pi) {
            if (pass_self_sample_depth_[pi] != 0u) {
                passes[pi].self_sample_depth = true;
                depth_pool_[kMaxDepthSlots - 1u].last_used_frame = cur_rt_frame;
                depth_pool_[kMaxDepthSlots - 1u].tex.gpu_va = passes[pi].zeta_va;
            }
            const uint8_t rmask = pass_self_sample_rt_[pi];
            if (rmask != 0u) {
                auto& pb_s = passes[pi];
                for (uint32_t rti = 0u; rti < 8u; ++rti) {
                    if ((rmask & (1u << rti)) == 0u) continue;
                    const uint16_t ss = pass_self_scratch_slots_[pi * 8u + rti];
                    if (ss >= kMaxRtSlots - 11u && ss <= kMaxRtSlots - 2u) {
                        pb_s.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                        pb_s.self_scratch_slots[rti] = ss;
                        if (rti == 0u) {
                            pb_s.self_sample_rt = true;
                            pb_s.self_scratch_slot = ss;
                        }
                        const uint64_t rva = (rti == 0u && pb_s.rt_vas[0] == 0u) ? pb_s.rt_va : pb_s.rt_vas[rti];
                        rt_pool_[ss].last_used_frame = cur_rt_frame;
                        rt_pool_[ss].tex.gpu_va = rva;
                        rt_pool_[ss].tex_unorm.gpu_va = rva;
                        rt_pool_[ss].tex_e5b9g9r9.gpu_va = rva;
                    }
                }
            }
        }
        pending_vtx_copies_.clear();
        pending_vb_assign_fn_ = nullptr;
        pending_vb_assign_user_ = nullptr;
        frame.used_parallel_tex = true;
    } else {
        pass_has_depth_sample_.assign(passes.size(), 1u);
        pass_first_self_sample_draw_.assign(passes.size(), UINT32_MAX);
        pass_sampled_.resize(passes.size());
        for (auto& ps : pass_sampled_) {
            ps.Clear();
            ps.overflow_mask = PassSampledSlots::kOvAll;
        }
        if (pending_vb_assign_fn_ != nullptr) {
            pending_vb_assign_fn_(0u, static_cast<uint32_t>(n), pending_vb_assign_user_, nullptr);
            pending_vb_assign_fn_ = nullptr;
            pending_vb_assign_user_ = nullptr;
        }
    }
    stats.t_tex_par = TexProfNowNs();
}

} // namespace mariachii::gpu

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/resolve_ranges.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

using namespace resolve_internal;

void ParallelRecorder::CompleteDrawSnapshot(ResolveFrameState& frame, uint64_t t_snap, uint64_t t_after_wake,
                                            GuestSnapDoneFn on_post_snap_drain, GuestSnapDoneFn on_post_drain_ready) {
    const auto& [fastmem_base, translate_va, user, translate_span] = frame.guest;
    auto& [passes, draws, draw_res, computes] = frame.packets;
    const size_t n = frame.n;
    const uint64_t cur_rt_frame = frame.cur_rt_frame;
    const auto cur_frame32 = frame.cur_frame32;
    const bool prof_tex = frame.prof_tex;
    const auto& stats = frame.stats;
    const size_t moved = frame.moved;
    const bool need_serial_vb_ib_alias = frame.need_serial_vb_ib_alias;
    auto& cb_open = frame.cb_open;
    auto ensure_cb = [&] { EnsureTextureUpload(cb_open); };
    auto flush_cb = [&] { FlushTextureUpload(cb_open); };
    auto flush_cb_async = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        // Defer submission into RecordAndSubmit's single vkQueueSubmit ({upload_cb_, primary_cb_}):
        // zero extra AGC submissions and zero CPU fence stalls!
        has_pending_upload_cb_ = true;
        cb_open = false;
    };

    resolve_timing_ = {stats.const_join_ns, stats.t_tex_comp - stats.t_tex_cbuf, stats.t_tex_par - stats.t_tex_psync,
                       stats.t_tex_ser - stats.t_tex_par, stats.t_reloc - stats.t_tex_ser, TexProfNowNs() - t_snap, moved,
                       stats.serial_draws, stats.view_draws, stats.view_requests, stats.view_fallbacks,
                       stats.upload_compile_ns, stats.compute_verify_ns};
    storage_timing_.persistent = gpu_written_ssbo_indices_.size();
    storage_timing_.active = gpu_written_ranges_.size();
    // ScrubRetiredDirtyRingTable() is deferred to right after vkQueueSubmit in RenderFrameParallel
    // (with a safety-net call in SetCurrentDirtyTableIndex for flush/empty frames) so it never
    // sits on the critical path before GPU submission.
    // Complete Frame F-1 (prev_s) and drain its completed GPU->CPU SSBO/query readbacks
    // STRICTLY AFTER waking Guest CPU and STRICTLY BEFORE CommitStagedSsboDeltas() and
    // RenderFrameParallel submits cur_slot_ so single-buffered ssbo_pool_ is 100% GPU-quiescent
    // and e.gpu_words still holds prev_s's exact pre-GPU baseline (zero torn readbacks!).
    // When prev_s is still executing on GPU (!PollSlotFence), defer the wait+drain until
    // RenderFrameParallel finishes Stage 2 secondary+primary CB recording (right before
    // ssbo_pool_.FlushAll() & vkQueueSubmit) so Stage 2 recording overlaps 100% with Frame F-1's GPU tail!
    const uint32_t prev_s = cur_slot_ ^ 1u;
    const bool need_prev_drain =
        HasStagedSsboDeltas() || HasPendingSsboReadbacks(prev_s) || HasPendingOccQueries(prev_s);
    bool early_overlap_opened = false;
    // With 3-slice demand-sparse ubo_ring_, next_ubo_slot = (cur_ubo_slot_ + 1) % 3 is
    // strictly disjoint from both prev_s (Frame N-1 on GPU) and cur_slot_ (Frame N resolving),
    // allowing Stage 1 (c12) to start parsing Frame N+1 immediately before prev_s's host drain.
    if (on_post_drain_ready != nullptr && kUboSlots >= 3u) {
        on_post_drain_ready(user);
        early_overlap_opened = true;
    }
    // The parser can now use the next slot. Only the renderer accesses these
    // host descriptors and the already snapshotted transfer batches.
    const uint64_t t_post_begin = prof_tex ? TexProfNowNs() : 0;
    if (moved && !frame.early_bindings) RelocateDrawBindings(frame);
    if (!g_bt_scratch.deferred_fills.empty()) {
        if (n == 0u) {
            ptr_list_fills_.clear();
            ptr_list_copy_regions_.clear();
        }
        const uint32_t base_reg = static_cast<uint32_t>(ptr_list_copy_regions_.size());
        ptr_list_copy_regions_.insert(ptr_list_copy_regions_.end(),
                                      g_bt_scratch.deferred_regions.begin(),
                                      g_bt_scratch.deferred_regions.end());
        for (const auto& bf : g_bt_scratch.deferred_fills) {
            ptr_list_fills_.push_back(
                PtrListFillBatch{bf.pass_index, bf.before_cs_index, bf.first_region + base_reg,
                                 bf.region_count, bf.src_in_ssbo});
        }
        std::stable_sort(ptr_list_fills_.begin(), ptr_list_fills_.end(),
                         [](const PtrListFillBatch& a, const PtrListFillBatch& b) {
                             if (a.pass_index != b.pass_index) return a.pass_index < b.pass_index;
                             return a.before_cs_index < b.before_cs_index;
                         });
    }

    const uint64_t t_post_end = prof_tex ? TexProfNowNs() : 0;
    bool prev_s_done = false;
    if (PollSlotFence(prev_s)) {
        if (on_post_snap_drain != nullptr) {
            on_post_snap_drain(user);
        }
        ReclaimCompletedSlotMemory(prev_s);
        if (HasStagedSsboDeltas()) {
            CommitStagedSsboDeltas();
        }
        prev_s_done = true;
    } else if (need_prev_drain) {
        deferred_prev_drain_slot_ = prev_s;
        deferred_prev_drain_cb_ = on_post_snap_drain;
        deferred_prev_drain_user_ = user;
        deferred_prev_fence_wait_ns_ = 0ull;
    }
    if (!early_overlap_opened && on_post_drain_ready != nullptr && prev_s_done && PollSlotFence(prev_s)) {
        on_post_drain_ready(user);
        early_overlap_opened = true;
    }
    // Run pure-host GW->VB / GW->IB serial aliasing & Maxwell3D Quads/QuadStrip triangulation
    // AFTER waking Guest CPU (reads only host draw_res, gpu_written_ranges_, vtx_ring_, ssbo_pool_).
    const uint64_t t_after_drain = prof_tex ? TexProfNowNs() : 0ull;
    bool ran_post_alias = false;
    if (need_serial_vb_ib_alias && !gpu_written_ranges_.empty()) {
        ran_post_alias = true;
        struct PostAliasCtx {
            ParallelRecorder* self;
            const DrawPacket* draws;
            DrawResources* draw_res;
            uint64_t ssbo_base;
            uint64_t min_g;
            uint64_t max_e;
            uint32_t cur_frame32;
            bool gw_bloom_all;
            uint32_t vb_hits[kMaxWorkers]{};
            uint32_t ib_hits[kMaxWorkers]{};
        } pactx{this, draws.data(), draw_res.data(), ssbo_pool_.GpuBase(),
                gpu_written_min_g_, gpu_written_max_e_, cur_frame32, gpu_written_bloom_all_};
        auto alias_range = [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
            auto* pc = static_cast<PostAliasCtx*>(u);
            auto* self = pc->self;
            const uint32_t widx = wid & 3u;
            const uint64_t ssbo_base = pc->ssbo_base;
            const uint64_t min_g = pc->min_g;
            const uint64_t max_e = pc->max_e;
            const uint32_t cf32 = pc->cur_frame32;
            const bool gw_bloom_all = pc->gw_bloom_all;
            const GpuSsboRange* gw_hit_cache[64]{};
            struct GwMissEntry { uint64_t gva = 0ull; uint32_t need = 0u; uint32_t pad = 0u; };
            GwMissEntry gw_miss_cache[64]{};
            auto find_ssbo_off_post = [&](uint64_t gva, uint32_t need_bytes, uint64_t* out_off,
                                          uint32_t reader_draw_idx, bool skip_xfb = false,
                                          bool require_written_now = false) -> bool {
                const auto range_valid = [&](const GpuSsboRange* r) -> bool {
                    if (r->hva < ssbo_base) return false;
                    if (r->xfb_only) {
                        if (skip_xfb) return false;
                        return self->IsActiveXfbRangeCovered(gva, need_bytes, reader_draw_idx);
                    }
                    if (require_written_now) {
                        if (!self->IsSsboWrittenAtOrBeforePass(r->entry_idx, cf32,
                                                               pc->draws[reader_draw_idx].pass_index)) {
                            return false;
                        }
                    }
                    return true;
                };
                const uint32_t h_idx = static_cast<uint32_t>(((gva >> 16) ^ (gva >> 28)) & 63u);
                const GpuSsboRange*& cslot = gw_hit_cache[h_idx];
                if (cslot != nullptr && gva >= cslot->gva && gva + need_bytes <= cslot->end) {
                    if (range_valid(cslot)) {
                        *out_off = (cslot->hva - ssbo_base) + (gva - cslot->gva);
                        return true;
                    }
                    return false;
                }
                const uint32_t m_idx = static_cast<uint32_t>(((gva >> 4) ^ (gva >> 18)) & 63u);
                GwMissEntry& mslot = gw_miss_cache[m_idx];
                if (mslot.gva == gva && mslot.need == need_bytes) {
                    return false;
                }
                if (const auto* r = self->FindCoveringGpuWrittenRange(gva, need_bytes)) {
                    cslot = r;
                    if (range_valid(r)) {
                        if (r->entry_idx < self->ssbo_entries_.size()) {
                            self->ssbo_entries_[r->entry_idx].TouchFromWorker(cf32);
                        }
                        *out_off = (r->hva - ssbo_base) + (gva - r->gva);
                        return true;
                    }
                } else {
                    mslot = {gva, need_bytes, 0u};
                }
                return false;
            };
            uint32_t loc_vb = 0u;
            uint32_t loc_ib = 0u;
            for (uint32_t di = begin; di < end; ++di) {
                const auto& d = pc->draws[di];
                auto& dr = pc->draw_res[di];
                if (dr.indexed && dr.indirect_gpu_va == 0 && dr.ib_gpu_va != 0 &&
                    dr.ib_format != kIbWidenedFromU8) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    const uint64_t ib_va = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz;
                    const uint64_t ib_need64 = (d.vertex_count > 0u)
                                                   ? (static_cast<uint64_t>(d.vertex_count) * isz)
                                                   : 4ull;
                    const uint32_t ib_need = static_cast<uint32_t>(ib_need64 > 0xFFFFFFFFull ? 0xFFFFFFFFull : (ib_need64 < 4ull ? 4ull : ib_need64));
                    if (ib_va >= min_g && ib_va < max_e &&
                        (gw_bloom_all || GwBloomMayContain(self->gpu_written_bloom_, ib_va & ~0xFFFFull))) {
                        uint64_t ib_off = 0;
                        const bool ib_has_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                        if (find_ssbo_off_post(ib_va, ib_need, &ib_off, di, /*skip_xfb=*/true, ib_has_snap)) {
                            dr.host_ib_off = ib_off;
                            dr.ib_in_ssbo = true;
                            ++loc_ib;
                        }
                    }
                }
                const auto& st_vb = dr.State();
                uint32_t vm = dr.vb_valid_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    const bool is_inst = ((st_vb.vb_instanced_mask & (1u << s)) != 0u);
                    const uint32_t stride = st_vb.vb_stride[s];
                    const uint64_t vb_bias_b =
                        (!is_inst && dr.vb_vertex_bias > 0)
                            ? (static_cast<uint64_t>(dr.vb_vertex_bias) * stride)
                            : 0ull;
                    const uint64_t vgva = dr.vb_gpu_va[s] + vb_bias_b;
                    if (vgva < min_g || vgva >= max_e ||
                        (!gw_bloom_all && !GwBloomMayContain(self->gpu_written_bloom_, vgva & ~0xFFFFull))) {
                        continue;
                    }
                    uint64_t tight_need = 4ull;
                    if (stride == 0u) {
                        tight_need = tegra::ZeroStrideStreamBytes(st_vb.vtx_attrib_regs, s, kMaxVtxAttribs);
                    } else if (is_inst) {
                        const uint32_t div = st_vb.vb_divisor[s];
                        uint64_t ic = static_cast<uint64_t>(d.first_instance) + d.instance_count;
                        if (div == 0u) ic = 1ull;
                        else if (div > 1u) ic = (ic + div - 1ull) / div;
                        tight_need = (ic > 0ull ? ic : 1ull) * stride;
                    } else if (!dr.indexed && d.vertex_count > 0u) {
                        const uint64_t end_v = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
                        const uint64_t bias_v = (dr.vb_vertex_bias > 0) ? static_cast<uint64_t>(dr.vb_vertex_bias) : 0ull;
                        tight_need = (end_v > bias_v ? (end_v - bias_v) : 1ull) * stride;
                    } else {
                        tight_need = stride;
                    }
                    if (tight_need < 4ull) tight_need = 4ull;
                    uint64_t vb_need = tight_need;
                    bool used_limit = false;
                    if (stride != 0u && dr.has_vb_limits && dr.vb_limit_bytes[s] > vb_bias_b) {
                        vb_need = static_cast<uint64_t>(dr.vb_limit_bytes[s]) - vb_bias_b;
                        if (vb_need < 4ull) vb_need = 4ull;
                        used_limit = true;
                    }
                    const uint32_t vb_need32 = static_cast<uint32_t>(vb_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : vb_need);
                    uint32_t matched_need32 = vb_need32;
                    const bool vb_has_snap =
                        (dr.vb_snap != nullptr && (dr.vb_snap->vb_mask & (1u << s)) != 0u);
                    uint64_t vb_off = 0;
                    bool hit = find_ssbo_off_post(vgva, vb_need32, &vb_off, di, false, vb_has_snap);
                    if (!hit && used_limit) {
                        bool retry_exact = (stride == 0u) || is_inst || (!dr.indexed && d.vertex_count > 0u);
                        uint64_t retry_need = tight_need;
                        if (dr.indexed && !is_inst && stride > 0u) {
                            retry_need = self->ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b, &retry_exact);
                            if (retry_need < 4ull) retry_need = 4ull;
                        }
                        if (retry_exact && retry_need < vb_need) {
                            matched_need32 = static_cast<uint32_t>(
                                retry_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : retry_need);
                            hit = find_ssbo_off_post(vgva, matched_need32, &vb_off, di, false, vb_has_snap);
                        }
                    }
                    if (hit) {
                        bool span_ok = true;
                        if (dr.indexed && !is_inst && stride > 0u && (!used_limit || matched_need32 < vb_need32)) {
                            const uint64_t exact_need = self->ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b);
                            if (exact_need > matched_need32) {
                                const uint32_t exact32 = static_cast<uint32_t>(
                                    exact_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_need);
                                span_ok = find_ssbo_off_post(vgva, exact32, &vb_off, di, false, vb_has_snap);
                            }
                        }
                        if (span_ok) {
                            dr.host_vb_off[s] = vb_off;
                            dr.vb_in_ssbo_mask |= static_cast<uint16_t>(1u << s);
                            ++loc_vb;
                        }
                    }
                }
            }
            pc->vb_hits[widx] += loc_vb;
            pc->ib_hits[widx] += loc_ib;
        };
        if (n >= 512u) {
            RunParallelExact(static_cast<uint32_t>(n), kMaxWorkers, alias_range, &pactx);
        } else {
            alias_range(0u, static_cast<uint32_t>(n), 0u, &pactx);
        }
        uint32_t vb_ssbo_hits = 0u;
        uint32_t ib_ssbo_hits = 0u;
        for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) {
            vb_ssbo_hits += pactx.vb_hits[wi];
            ib_ssbo_hits += pactx.ib_hits[wi];
        }
        static uint32_t s_vb_ssbo_logs = 0u;
        if ((vb_ssbo_hits > 0u || ib_ssbo_hits > 0u) && s_vb_ssbo_logs < 8u) {
            ++s_vb_ssbo_logs;
            platform::Log("gpu_rec: aliased GPU-written vb_ssbo=%u ib_ssbo=%u (gw_ranges=%zu)",
                          vb_ssbo_hits, ib_ssbo_hits, gpu_written_ranges_.size());
        }
    }
    // The serial alias check above still needs first_gpu_write_pass. Rotate
    // the host lists only after its workers have joined. Mapping versions,
    // pending readbacks and read watches were published before guest wake.
    recent_written_gw_ring_[cur_frame32 & 3u].clear();
    recent_written_gw_ring_[cur_frame32 & 3u].swap(frame_written_gw_indices_);
    AdvanceGwWrittenListEpoch();

    const uint64_t t_bda_begin = prof_tex ? TexProfNowNs() : 0;
    // Build a single frame-level BDA span table for any graphics/mesh draw whose VS/FS/Mesh
    // lowered arbitrary 64-bit GVA memory ops via TryEmitBdaSpanTableAccess.
    if (frame_has_gfx_bda_span_table_.load(std::memory_order_relaxed) != 0u) {
        const bool rebuild = bda_gw_base_dirty_ || bda_gw_base_pool_ep_ != ssbo_pool_epoch_ ||
                             bda_gw_base_count_ != gpu_written_ssbo_indices_.size();
        if (rebuild) {
            auto& gw_raw = bda_raw_spans_;
            gw_raw.clear();
            if (gw_raw.capacity() < gpu_written_ssbo_indices_.size()) {
                gw_raw.reserve(gpu_written_ssbo_indices_.size());
            }
            for (uint32_t idx : gpu_written_ssbo_indices_) {
                if (idx >= ssbo_entries_.size()) continue;
                const auto& e = ssbo_entries_[idx];
                if (!e.gpu_written || e.xfb_only || e.host_va[0] == 0ull || e.size == 0u) continue;
                const uint64_t gva = e.guest_va & 0xFFFFFFFFFFull;
                if (gva < 0x100000ull) continue;
                const uint64_t gend = gva + static_cast<uint64_t>(e.size);
                if (gend <= gva) continue;
                gw_raw.push_back({gva, gend, e.host_va[0], 2u});
            }
            resolve_internal::MergePriorityBdaSpans(gw_raw, SIZE_MAX, bda_gw_base_spans_, bda_merge_scratch_);
            bda_gw_base_dirty_ = false;
            bda_gw_base_pool_ep_ = ssbo_pool_epoch_;
            bda_gw_base_gen_ = gpu_written_ranges_gen_;
            bda_gw_base_count_ = gpu_written_ssbo_indices_.size();
        }
        const uint64_t t_bda_base = prof_tex ? TexProfNowNs() : 0;
        if (!bda_seen_cb_tab_) {
            bda_seen_cb_tab_.reset(new BdaSeenCbSlot[kBdaSeenCbSlots]{});
        }
        if (!bda_span_dedup_tab_) {
            bda_span_dedup_tab_.reset(new BdaSpanDedupSlot[kBdaSpanDedupSlots]{});
        }
        if (++bda_dedup_epoch_ == 0u) {
            std::memset(bda_seen_cb_tab_.get(), 0, kBdaSeenCbSlots * sizeof(BdaSeenCbSlot));
            std::memset(bda_span_dedup_tab_.get(), 0, kBdaSpanDedupSlots * sizeof(BdaSpanDedupSlot));
            bda_dedup_epoch_ = 1u;
        }
        const uint32_t dedup_ep = bda_dedup_epoch_;
        auto* const seen_cb_tab = bda_seen_cb_tab_.get();
        auto* const span_dedup_tab = bda_span_dedup_tab_.get();
        auto& extra_spans = bda_extra_spans_;
        extra_spans.clear();
        const size_t want_extra = ro_ssbo_indices_.size() + large_ro_ssbo_indices_.size() + 256u;
        if (extra_spans.capacity() < want_extra) extra_spans.reserve(want_extra);
        auto push_ro_idx = [&](uint32_t idx) {
            if (idx >= ssbo_entries_.size()) return;
            const auto& e = ssbo_entries_[idx];
            const uint8_t slot = (e.active_slot < kFramesInFlight && e.host_va[e.active_slot] != 0ull)
                                     ? e.active_slot
                                     : 0u;
            if (e.host_va[slot] == 0ull || e.size == 0u) return;
            const uint64_t gva = e.guest_va & 0xFFFFFFFFFFull;
            if (gva < 0x100000ull) return;
            const uint64_t gend = gva + static_cast<uint64_t>(e.size);
            if (gend <= gva) return;
            extra_spans.push_back({gva, gend, e.host_va[slot], 1u});
        };
        for (uint32_t idx : ro_ssbo_indices_) push_ro_idx(idx);
        for (uint32_t idx : large_ro_ssbo_indices_) push_ro_idx(idx);
        auto push_cbuf_span = [&](uint64_t gva, uint32_t sz, uint64_t bda) {
            gva &= 0xFFFFFFFFFFull;
            if (gva < 0x100000ull || sz == 0u || bda == 0ull) return;
            const uint64_t gend = gva + static_cast<uint64_t>(sz);
            if (gend <= gva) return;
            resolve_internal::AddCbufSpan(extra_spans, span_dedup_tab,
                                          kBdaSpanDedupSlots - 1u, dedup_ep, {gva, gend, bda, 0u});
        };
        if (computes != nullptr) {
            for (const auto& cc : *computes) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (cc.guest_cbuf_va[k] == 0ull || cc.cbuf_gpu_va[k] == 0ull || cc.cbuf_size[k] == 0u) continue;
                    push_cbuf_span(cc.guest_cbuf_va[k], cc.cbuf_size[k], cc.cbuf_gpu_va[k]);
                }
            }
        }
        const DrawCbufBlock* prev_cb = nullptr;
        for (size_t di = 0; di < n; ++di) {
            const auto* cb = draw_res[di].cbufs;
            if (cb == nullptr || cb == prev_cb) continue;
            prev_cb = cb;
            const uintptr_t pval = reinterpret_cast<uintptr_t>(cb);
            uint32_t cslot = static_cast<uint32_t>((pval >> 5) ^ (pval >> 17)) & (kBdaSeenCbSlots - 1u);
            bool already_seen = false;
            for (uint32_t probe = 0u; probe < 4u; ++probe) {
                auto& cs = seen_cb_tab[(cslot + probe) & (kBdaSeenCbSlots - 1u)];
                if (cs.epoch != dedup_ep) {
                    cs = {cb, dedup_ep, 0u};
                    break;
                }
                if (cs.ptr == cb) {
                    already_seen = true;
                    break;
                }
            }
            if (already_seen) continue;
            for (uint32_t st = 0u; st < 3u; ++st) {
                uint32_t m = cb->valid_mask[st] & cb->guest_mask[st] & cb->present_mask[st];
                while (m != 0u) {
                    const uint32_t k = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= m - 1u;
                    if (k < 18u) {
                        const auto& ce = cb->Entry(st, k);
                        if (ce.size > 0u) {
                            push_cbuf_span(ce.guest_va, ce.size, ce.host_va);
                        }
                    }
                }
            }
        }
        const uint64_t t_bda_collect = prof_tex ? TexProfNowNs() : 0;
        constexpr size_t kMaxBdaSpans = 4096u;
        resolve_internal::MergePriorityBdaSpans(extra_spans, SIZE_MAX, bda_extra_merged_, bda_merge_scratch_);
        auto& merged = bda_merged_spans_;
        resolve_internal::OverlayPriorityBdaBase(bda_gw_base_spans_, bda_extra_merged_, kMaxBdaSpans, merged);
        const uint32_t span_cnt = static_cast<uint32_t>(merged.size());
        if (prof_tex) {
            platform::Log("PROF_LIVE_BDA: base=%.3f(rebuilt=%u n=%zu) collect=%.3f(n=%zu) merge=%.3f(n=%u)",
                          (t_bda_base - t_bda_begin) / 1e6, rebuild ? 1u : 0u, bda_gw_base_spans_.size(),
                          (t_bda_collect - t_bda_base) / 1e6, extra_spans.size(),
                          (TexProfNowNs() - t_bda_collect) / 1e6, span_cnt);
        }
        const uint32_t total_bytes = 16u + span_cnt * 32u;
        void* dst_ptr = nullptr;
        uint64_t thva = 0ull;
        uint32_t doff = 0u;
        if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, total_bytes, 16u, &dst_ptr, &thva, &doff) &&
            dst_ptr != nullptr && thva != 0ull) {
            auto* dst = static_cast<uint8_t*>(dst_ptr);
            const uint64_t hdr0 = static_cast<uint64_t>(span_cnt);
            const uint64_t hdr1 = 0ull;
            std::memcpy(dst + 0u, &hdr0, 8u);
            std::memcpy(dst + 8u, &hdr1, 8u);
            for (uint32_t i = 0u; i < span_cnt; ++i) {
                const auto& e = merged[i];
                const uint64_t flags = (e.prio == 2u) ? 1ull : 0ull;
                uint8_t* rec = dst + 16u + static_cast<size_t>(i) * 32u;
                std::memcpy(rec + 0u, &e.gva, 8u);
                std::memcpy(rec + 8u, &e.gend, 8u);
                std::memcpy(rec + 16u, &e.bda, 8u);
                std::memcpy(rec + 24u, &flags, 8u);
            }
            ubo_ring_.FlushCpuRange(doff, total_bytes);
            uint32_t last_pid_g = 0u;
            const shader::CompiledPipeline* last_cp_g = nullptr;
            auto patch_bda_draw = [&](uint32_t di) {
                if (di >= n) return;
                const uint32_t pid = draws[di].pipeline_id;
                if (pid == 0u) return;
                const shader::CompiledPipeline* cp = (pid == last_pid_g) ? last_cp_g : pipe_cache_.FindById(pid);
                last_pid_g = pid;
                last_cp_g = cp;
                if (cp == nullptr || !cp->has_bda_span_table) return;
                uint32_t db_cnt = 0u;
                DrawBoundSlot* db = MutableDrawBoundsFor(di, &db_cnt);
                if (db == nullptr) return;
                for (uint8_t bi : cp->ssbo_binding_indices) {
                    if (bi < db_cnt && shader::IsBdaSpanTableBinding(cp->bindings[bi])) {
                        db[bi] = {thva, total_bytes};
                    }
                }
            };
            for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
                for (uint32_t di : worker_bda_span_draws_[w]) patch_bda_draw(di);
            }
            for (uint32_t di : serial_bda_span_draws_) patch_bda_draw(di);
        }
    }
    // Lower Maxwell3D Quads (topo=7) and QuadStrip (topo=8) draws into host TRIANGLE_LIST index buffers
    // in vtx_ring_ using Tegra Maxwell quad triangulation swizzles (Vulkan has no native quad topology).
    if (!frame.used_parallel_tex || frame_has_quad_draws_.load(std::memory_order_relaxed) != 0u) {
        static constexpr uint32_t kQuadsSwizzle[6] = {0u, 1u, 2u, 0u, 2u, 3u};
        static constexpr uint32_t kQuadStripSwizzle[6] = {0u, 3u, 1u, 0u, 2u, 3u};
        bool expanded_any_quads = false;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            if (d.topology != 7u && d.topology != 8u) continue;
            auto& dr = draw_res[di];
            if (dr.is_mesh_draw || dr.indirect_gpu_va != 0ull) continue;
            const bool is_strip = (d.topology == 8u);
            const uint32_t num_quads = is_strip
                                           ? ((d.vertex_count >= 4u) ? ((d.vertex_count - 2u) / 2u) : 0u)
                                           : (d.vertex_count / 4u);
            if (num_quads == 0u || num_quads > (1u << 22)) {
                dr.quad_tri_count = UINT32_MAX; // skip degenerate <4-vertex quad draw
                continue;
            }
            const uint32_t new_vc = num_quads * 6u;
            const uint32_t* swiz = is_strip ? kQuadStripSwizzle : kQuadsSwizzle;
            const uint32_t stride = is_strip ? 2u : 4u;
            if (dr.indexed && dr.host_ib_off != UINT64_MAX) {
                if (dr.ib_in_ssbo && deferred_prev_drain_slot_ != UINT32_MAX) {
                    const uint64_t t_df0 = deferred_prev_fence_wait_ns_;
                    FlushDeferredPrevDrain();
                    last_resolve_fence_wait_ns_ += (deferred_prev_fence_wait_ns_ - t_df0);
                }
                const uint8_t* src_base = dr.ib_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                const uint64_t src_cap = dr.ib_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                if (src_base == nullptr) continue;
                const bool src_u32 = (dr.ib_format == 2u);
                const bool src_u8 = dr.ib_in_ssbo && (dr.ib_format == 0u || dr.ib_format == kIbWidenedFromU8);
                const uint32_t src_esz = src_u32 ? 4u : (src_u8 ? 1u : 2u);
                const uint64_t src_need = static_cast<uint64_t>(d.vertex_count) * src_esz;
                if (dr.host_ib_off + src_need > src_cap) continue;
                const uint8_t* sptr = src_base + dr.host_ib_off;
                if (src_u32) {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                    const auto* src = reinterpret_cast<const uint32_t*>(sptr);
                    for (uint32_t q = 0; q < num_quads; ++q) {
                        const uint32_t base = q * stride;
                        for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 2u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                } else {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 2u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint16_t*>(dst_raw);
                    if (src_u8) {
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = static_cast<uint16_t>(sptr[base + swiz[k]]);
                        }
                    } else {
                        const auto* src = reinterpret_cast<const uint16_t*>(sptr);
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                        }
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 1u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                }
            } else if (!dr.indexed) {
                const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                void* dst_raw = nullptr;
                uint64_t dst_gpu = 0;
                if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                for (uint32_t q = 0; q < num_quads; ++q) {
                    const uint32_t base = d.first_vertex + q * stride;
                    for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = base + swiz[k];
                }
                dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(dr.host_ib_off), out_bytes);
                dr.indexed = true;
                dr.ib_in_ssbo = false;
                dr.ib_format = 2u;
                dr.base_vertex = 0;
                dr.vb_vertex_bias = 0;
                dr.quad_tri_count = new_vc;
                expanded_any_quads = true;
            }
        }
        if (expanded_any_quads) {
            vtx_ring_.FlushCpuFence();
            vtx_ring_.FlushWritten();
        }
    }
    // Run paced GPU-copy sparse-slab defrag AFTER waking Guest CPU (and after Frame F-1 completes):
    // flush any pending ASTC compute decodes FIRST so DefragSparseSlabs never copies an un-decoded
    // UNDEFINED/GENERAL ASTC image, then copy old_img -> new_img on upload_cb_ before flush_cb_async(),
    // restore old_img to SHADER_READ_ONLY_OPTIMAL for any already-captured compute views, update
    // CachedTexture::view in place before Stage 2 runs, and bump desc_cache_epoch_ so descriptors pick up new_view.
    const uint64_t t_after_post_alias = prof_tex ? TexProfNowNs() : 0ull;
    if (gpu_submit_seq_ >= 30ull && (gpu_submit_seq_ & 7ull) == 0ull) {
        if (cb_open) {
            tex_cache_.FlushAstcBatch(upload_cb_);
        }
        struct DefragCbCtx {
            ParallelRecorder* self;
            bool* cb_open;
        } defrag_ctx{this, &cb_open};
        const uint32_t defrag_moved = tex_cache_.DefragSparseSlabs(
            [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<DefragCbCtx*>(u);
                if (!*c->cb_open) {
                    c->self->ctx_->BeginOneShot(c->self->upload_pool_, c->self->upload_cb_);
                    *c->cb_open = true;
                }
                return c->self->upload_cb_;
            },
            &defrag_ctx);
        if (defrag_moved > 0u) {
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
    flush_cb_async();
    post_maint_rt_frame_ = cur_rt_frame;
    post_maint_frame32_ = cur_frame32;
    post_maint_pending_ = true;
    if (!defer_post_submit_maint_) {
        RunPostSubmitMaintenance(/*allow_ubo_trim=*/!early_overlap_opened);
    }

    if (prof_tex) {
        uint32_t ser_r[16]{};
        if (frame.used_parallel_tex) {
            for (size_t di = 0; di < tex_needs_serial_.size(); ++di) {
                const uint8_t code = tex_needs_serial_[di];
                if (code > 0u && code < 16u) ++ser_r[code];
            }
        }
        const uint32_t srt_tot = ser_r[5] + ser_r[8] + ser_r[9] + ser_r[10] + ser_r[11] + ser_r[12];
        const uint64_t t_tex_end = TexProfNowNs();
        const uint64_t t_prep_hi = (stats.t_prep_real_end != 0ull) ? stats.t_prep_real_end : t_snap;
        const uint64_t prof_writes_ns = (t_snap > t_prep_hi) ? (t_snap - t_prep_hi) : 0ull;
        platform::Log("PROF_LIVE_TAIL: reloc=%.3f(xfb=%.3f ssbo=%.3f bl=%.3f) aliases+indirect=%.3f ptr=%.3f(%zu) prep=%.3f snap+flush=%.3f(wake=%.3f host=%.3f drain=%.3f alias=%.3f[ran=%u] bda+quad=%.3f flush=%.3f) srt_brk=(rt=%u dep=%u cm=%u pr=%u sw=%u ov=%u)",
                      (stats.t_reloc - stats.t_tex_ser) / 1e6, (stats.t_reloc_xfb - stats.t_tex_ser) / 1e6,
                      (stats.t_reloc_ssbo - stats.t_reloc_xfb) / 1e6, (stats.t_reloc - stats.t_reloc_ssbo) / 1e6,
                      (stats.t_indirect - stats.t_reloc) / 1e6, (stats.t_fill - stats.t_indirect) / 1e6,
                      ptr_list_copy_regions_.size(), (t_prep_hi - stats.t_fill) / 1e6, (t_tex_end - t_snap) / 1e6,
                      (t_after_wake - t_snap) / 1e6, (t_post_end - t_post_begin) / 1e6,
                      ((t_after_drain - t_after_wake) - (t_post_end - t_post_begin)) / 1e6,
                      (t_bda_begin - t_after_drain) / 1e6, ran_post_alias ? 1u : 0u,
                      (t_after_post_alias - t_bda_begin) / 1e6, (t_tex_end - t_after_post_alias) / 1e6,
                      ser_r[5], ser_r[8], ser_r[9], ser_r[10], ser_r[11], ser_r[12]);
        const double w0_vtx = (job_prof_w0_ns_[1] >= job_prof_w0_ns_[0]) ? (static_cast<double>(job_prof_w0_ns_[1] - job_prof_w0_ns_[0]) / 1e6) : 0.0;
        const double w0_dcb = (job_prof_w0_ns_[2] >= job_prof_w0_ns_[1]) ? (static_cast<double>(job_prof_w0_ns_[2] - job_prof_w0_ns_[1]) / 1e6) : 0.0;
        const double w0_ro  = (job_prof_w0_ns_[3] >= job_prof_w0_ns_[2]) ? (static_cast<double>(job_prof_w0_ns_[3] - job_prof_w0_ns_[2]) / 1e6) : 0.0;
        const double w0_lrg = (job_prof_w0_ns_[4] >= job_prof_w0_ns_[3]) ? (static_cast<double>(job_prof_w0_ns_[4] - job_prof_w0_ns_[3]) / 1e6) : 0.0;
        const double w0_dp  = (job_prof_w0_ns_[5] >= job_prof_w0_ns_[4]) ? (static_cast<double>(job_prof_w0_ns_[5] - job_prof_w0_ns_[4]) / 1e6) : 0.0;
        platform::Log("PROF_LIVE_TEX: total=%.2f ms | rt=%.2f(reap=%.2f alloc=%.2f dep=%.2f ev=%.2f const_join=%.2f) cbuf=%.2f(col=%.2f wrk=%.2f[vtx=%.2f dcb=%.2f ro=%.2f lrg=%.2f dp=%.2f]) comp=%.2f psync=%.2f[mcd=%.2f ssbo=%.2f gwcb=%.2f](%u/%uKB d=%u) par=%.2f ser=%.2f(draws=%u/%zu ssbo=%u tsc=%u buf=%u srt=%u tex=%u dty=%u) tail=%.2f | vtx=%zu(%.1fMB) ro=%zu(<4k=%u) lrg=%u def_cb=%zu rt_act=%u vol=%u dep=%u",
                      static_cast<double>((t_tex_end - stats.t_tex0) - prof_writes_ns) / 1e6,
                      static_cast<double>(stats.t_tex_rt - stats.t_tex0) / 1e6,
                      static_cast<double>(stats.t_rt_reap - stats.t_tex0) / 1e6,
                      static_cast<double>(stats.t_rt_alloc - stats.t_rt_reap) / 1e6,
                      static_cast<double>(stats.t_rt_dep - stats.t_rt_alloc) / 1e6,
                      static_cast<double>(stats.t_evicted - stats.t_rt_dep) / 1e6,
                      static_cast<double>(stats.const_join_ns) / 1e6,
                      static_cast<double>(stats.t_tex_cbuf - stats.t_tex_rt) / 1e6,
                      static_cast<double>(stats.t_tex_cb_col - stats.t_tex_rt) / 1e6,
                      static_cast<double>(stats.t_tex_cbuf - stats.t_tex_cb_col) / 1e6,
                      w0_vtx, w0_dcb, w0_ro, w0_lrg, w0_dp,
                      static_cast<double>(stats.t_tex_comp - stats.t_tex_cbuf) / 1e6,
                      static_cast<double>(stats.t_tex_psync - stats.t_after_cjoin) / 1e6,
                      static_cast<double>(stats.t_after_mcd - stats.t_after_cjoin) / 1e6,
                      static_cast<double>(stats.t_after_psync_only - stats.t_after_mcd) / 1e6,
                      static_cast<double>(stats.t_tex_psync - stats.t_after_psync_only) / 1e6,
                      prof_presync_cnt_, prof_presync_kb_, prof_presync_dirty_,
                      static_cast<double>(stats.t_tex_par - stats.t_tex_psync) / 1e6,
                      static_cast<double>(stats.t_tex_ser - stats.t_tex_par) / 1e6,
                      stats.serial_draws, n, ser_r[2], ser_r[3], ser_r[4], srt_tot, ser_r[6], ser_r[7],
                      static_cast<double>((t_tex_end - stats.t_tex_ser) - prof_writes_ns) / 1e6,
                      stats.prof_vtx_n, static_cast<double>(stats.prof_vtx_bytes) / (1024.0 * 1024.0),
                      stats.prof_ro_cnt, stats.prof_ro_lt4k, stats.prof_lrg_cnt,
                      frame.parallel_def_cb ? static_cast<size_t>(job_def_cb_cnt_.load(std::memory_order_relaxed)) : deferred_cbufs_.size(),
                      rt_pool_active_, vol_pool_active_, depth_pool_active_);
        platform::Log("PROF_LIVE_PAR: pub=%.2f wr_chk=%.3f copy=%.2f gw=%.2f bset=%.2f ssbo=%.2f tex=%.2f ms",
                      static_cast<double>(stats.pub_geom_ns) / 1e6,
                      static_cast<double>(stats.wr_chk_ns) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[0]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[1]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[2]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[3]) / 1e6,
                      static_cast<double>(job_prof_par_w0_ns_[4]) / 1e6);
    }
}

} // namespace mariachii::gpu

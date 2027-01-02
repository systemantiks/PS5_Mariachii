// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/descriptor_plan.h"
#include "gpu/geometry_plan.h"
#include "kernel/sync_trace.h"
#include "platform/memory_account.h"
#include "platform/hot_config.h"
#include "gpu/guest_span_read.h"
#include "gpu/memory_version.h"
#include "gpu/storage_span.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <span>

namespace mariachii::gpu {

using namespace resolve_internal;

    // If any graphics draw grew or absorbed a GPU-written SSBO mid-frame, patch earlier compute and
    // graphics bindings so every dispatch and draw on this transition frame sees the unified host slice.
void ParallelRecorder::RelocateDrawBindings(ResolveFrameState& frame) {
    auto& [passes, draws, draw_res, computes] = frame.packets;
    const size_t n = frame.n;
    const size_t moved = frame.moved;
    // Indirect IB and DMA resolution can append moves. Retain the original
    // prefix by count across reallocations, leaving later moves untouched.
    const std::span<const SsboReloc> moves(ssbo_relocs_.data(), moved);
    const StorageRelocations remap_va_sz(moves);
    if (computes != nullptr) {
        RelocateComputeBindings(*computes, pipe_cache_, remap_va_sz);
        for (auto& c : *computes) {
            for (uint32_t sl = 0; sl < 8u; ++sl) {
                if (c.cbuf_gpu_va[sl] != 0ull) {
                    remap_va_sz(c.cbuf_gpu_va[sl], c.cbuf_size[sl]);
                }
            }
        }
    }
    RelocateBdaShadowTables(this, static_cast<uint32_t>(gpu_submit_seq_ + 1u),
                            ubo_ring_, computes, pipe_cache_, remap_va_sz);
    const uint64_t ssbo_base = ssbo_pool_.GpuBase();
    // Storage allocations and pipeline metadata are frozen at this join.
    // Workers own disjoint draw and descriptor ranges. Each draw observes
    // the full relocation chain in publication order.
    auto relocate = [&](uint32_t begin, uint32_t end) {
        uint32_t r_last_pid = 0;
        const shader::CompiledPipeline* r_last_cp = nullptr;
        for (size_t di = begin; di < end; ++di) {
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (d.pipeline_id != 0) {
                const shader::CompiledPipeline* cp = (d.pipeline_id == r_last_pid)
                                                         ? r_last_cp
                                                         : pipe_cache_.FindById(d.pipeline_id);
                r_last_pid = d.pipeline_id;
                r_last_cp = cp;
                if (cp != nullptr) {
                    DrawBoundSlot* const db = MutableDrawBoundsFor(di);
                    for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                        const uint8_t bt = cp->bindings[bi_u8].type;
                        if (bt == 1u && db[bi_u8].a != 0ull) {
                            uint32_t bsz = static_cast<uint32_t>(db[bi_u8].b);
                            remap_va_sz(db[bi_u8].a, bsz);
                            db[bi_u8].b = bsz;
                        } else if ((bt == 4u || bt == 5u) && db[bi_u8].a != 0ull) {
                            uint32_t dummy_sz = static_cast<uint32_t>(db[bi_u8].b);
                            remap_va_sz(db[bi_u8].a, dummy_sz);
                        }
                    }
                }
            }
            if (dr.cbufs != nullptr && dr.cbufs->owner_draw == di) {
                DrawCbufBlock* blk = dr.cbufs;
                for (uint32_t st = 0; st < 3u; ++st) {
                    uint32_t m = blk->valid_mask[st];
                    while (m != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= m - 1u;
                        auto& ce = blk->Entry(st, sl);
                        if (ce.host_va != 0ull) {
                            remap_va_sz(ce.host_va, ce.size);
                        }
                    }
                }
            }
            if (__builtin_expect(dr.tess != nullptr, 0)) {
                DrawTessInfo* ti = dr.tess;
                for (uint32_t ts = 0u; ts < 2u; ++ts) {
                    uint32_t m = ti->cb_valid_mask[ts];
                    while (m != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= m - 1u;
                        if (ti->cb_host_va[ts][sl] != 0ull) {
                            remap_va_sz(ti->cb_host_va[ts][sl], ti->cb_size[ts][sl]);
                        }
                    }
                }
            }
            uint32_t vm = dr.vb_in_ssbo_mask;
            while (vm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                uint64_t hva = ssbo_base + dr.host_vb_off[s];
                uint32_t dummy_sz = 0;
                remap_va_sz(hva, dummy_sz);
                if (hva >= ssbo_base) dr.host_vb_off[s] = hva - ssbo_base;
            }
            // In the deferred case every indirect IB was resolved against
            // the new ranges. Its offset is already in the new allocation.
            if (dr.ib_in_ssbo && (frame.early_bindings || !dr.indirect_gpu_va)) {
                uint64_t hva = ssbo_base + dr.host_ib_off;
                uint32_t dummy_sz = 0;
                remap_va_sz(hva, dummy_sz);
                if (hva >= ssbo_base) dr.host_ib_off = hva - ssbo_base;
            }
            if (!draw_xfb_res_.empty() && di < draw_xfb_res_.size() && draw_xfb_res_[di].mask != 0u) {
                auto& xr = draw_xfb_res_[di];
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if ((xr.mask & (1u << b)) == 0u) continue;
                    uint64_t hva = ssbo_base + xr.host_off[b];
                    uint32_t dummy_sz = 0;
                    remap_va_sz(hva, dummy_sz);
                    if (hva >= ssbo_base) xr.host_off[b] = hva - ssbo_base;
                }
            }
        }
    };
    RunParallelFor(static_cast<uint32_t>(n),
        [](uint32_t begin, uint32_t end, uint32_t, void* ctx) {
            (*static_cast<decltype(relocate)*>(ctx))(begin, end);
        }, &relocate);
    ssbo_relocs_.erase(ssbo_relocs_.begin(), ssbo_relocs_.begin() + moved);
}

void ParallelRecorder::ResolveDrawBuffers(ResolveFrameState& frame) {
    const auto& [fastmem_base, translate_va, user, translate_span] = frame.guest;
    auto& [passes, draws, draw_res, computes] = frame.packets;
    auto& cb_open = frame.cb_open;
    auto ensure_cb = [&] { EnsureTextureUpload(cb_open); };
    auto flush_cb = [&] { FlushTextureUpload(cb_open); };
    const size_t n = frame.n;
    const uint64_t cur_rt_frame = frame.cur_rt_frame;
    const uint32_t cur_frame32 = frame.cur_frame32;
    const auto* gpu_copies = frame.gpu_copies;
    const bool has_computes = frame.has_computes;
    const bool prof_tex = frame.prof_tex;
    const uint32_t s_frame_cache_epoch = frame.bindings.epoch;

    // Resolve Maxwell3D Transform Feedback target buffers into persistent GPU-written ssbo_pool_
    // slices BEFORE relocation and GW->VB aliasing so downstream passes read the skinned vertices.
    // Pre-coalesce overlapping/nearby XFB spans in this frame so tightly-packed sub-meshes never
    // fragment or trigger cascading mid-frame SSBO relocations.
    draw_xfb_res_.clear();
    if (ctx_ != nullptr && ctx_->has_transform_feedback) {
        const auto& feedback = snapshot_draw_reads_.feedback;
        auto hash_xfb_guest = [&](uint64_t gva, uint64_t len) -> uint64_t {
            if (!HasDirtyPageTracking() || !fastmem_base || (!translate_span && !translate_va) || len == 0ull) {
                return 0ull;
            }
            uint64_t h = 0xcbf29ce484222325ull ^ len;
            auto mix_slice = [&](uint64_t start_off, uint64_t slice_len) {
                uint64_t off = start_off;
                const uint64_t end_off = start_off + slice_len;
                while (off < end_off) {
                    uint64_t contig = 0ull;
                    const uint64_t cpu = translate_span
                                             ? translate_span(gva + off, &contig, user)
                                             : (contig = 0x1000ull - ((gva + off) & 0xFFFull),
                                                translate_va(gva + off, user));
                    const uint64_t rem = end_off - off;
                    const uint64_t step = (contig > 0ull && rem > contig) ? contig : rem;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const uint8_t* p = fastmem_base + cpu;
                        uint64_t i = 0ull;
                        for (; i + 8ull <= step; i += 8ull) {
                            uint64_t w = 0;
                            std::memcpy(&w, p + i, 8u);
                            h = (h ^ w) * 0x100000001b3ull;
                        }
                        for (; i < step; ++i) {
                            h = (h ^ p[i]) * 0x100000001b3ull;
                        }
                    }
                    off += (step > 0ull) ? step : 0x1000ull;
                }
            };
            if (len <= 512ull) {
                mix_slice(0ull, len);
            } else {
                mix_slice(0ull, 256ull);
                mix_slice(len - 256ull, 256ull);
            }
            return h;
        };
        auto xfb_range_cpu_dirty = [&](uint64_t gva, uint64_t len) -> bool {
            if (!HasDirtyPageTracking() || (!translate_span && !translate_va)) return false;
            uint64_t off = 0ull;
            while (off < len) {
                uint64_t contig = 0ull;
                const uint64_t cpu = translate_span
                                         ? translate_span(gva + off, &contig, user)
                                         : (contig = 0x1000ull - ((gva + off) & 0xFFFull),
                                            translate_va(gva + off, user));
                const uint64_t step = (contig > 0ull && len - off > contig) ? contig : (len - off);
                if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull &&
                    IsCpuDirtyPageRange(cpu, step)) {
                    return true;
                }
                off += (step > 0ull) ? step : 0x1000ull;
            }
            return false;
        };
        struct XfbSpan { uint64_t va; uint64_t end; uint32_t write_di; uint64_t hva; uint32_t hsz; };
        std::vector<XfbSpan> xfb_spans;
        for (size_t di = feedback.Next(0, n); di < n; di = feedback.Next(di + 1, n)) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u || xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + xi->buf_start_off[b];
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                xfb_spans.push_back({dst_va, dst_va + dst_sz, static_cast<uint32_t>(di), 0ull, 0u});
            }
        }
        // Build exact active_xfb_ranges_ (aging out >8-frame stale ranges and immediately
        // dropping ranges whose guest memory was overwritten by CPU after XFB freed/reused them).
        std::vector<XfbSpan> exact_cur;
        if (!xfb_spans.empty()) {
            std::sort(xfb_spans.begin(), xfb_spans.end(),
                      [](const XfbSpan& a, const XfbSpan& b) {
                          return (a.va != b.va) ? (a.va < b.va) : (a.write_di < b.write_di);
                      });
            exact_cur = xfb_spans;
            constexpr uint64_t kXfbMaxSpan = 4ull * 1024ull * 1024ull;
            size_t wi = 0u;
            for (size_t ri = 1u; ri < xfb_spans.size(); ++ri) {
                const uint64_t merged_end = (xfb_spans[ri].end > xfb_spans[wi].end)
                                                ? xfb_spans[ri].end : xfb_spans[wi].end;
                // Merge overlapping or strictly touching XFB writes (0-byte gap) so non-XFB static
                // VB/IB/UBO slices sitting between distinct XFB sub-meshes are never swallowed.
                if (xfb_spans[ri].va <= xfb_spans[wi].end &&
                    merged_end - xfb_spans[wi].va <= kXfbMaxSpan) {
                    xfb_spans[wi].end = merged_end;
                    if (xfb_spans[ri].write_di < xfb_spans[wi].write_di) {
                        xfb_spans[wi].write_di = xfb_spans[ri].write_di;
                    }
                } else {
                    xfb_spans[++wi] = xfb_spans[ri];
                }
            }
            xfb_spans.resize(wi + 1u);
        }
        std::vector<ActiveXfbRange> next_active_xfb;
        next_active_xfb.reserve(active_xfb_ranges_.size() + xfb_spans.size());
        for (auto ax : active_xfb_ranges_) {
            if (ax.last_write_frame + 8u < cur_frame32) continue;
            bool covered_now = false;
            for (const auto& sp : xfb_spans) {
                if (sp.va > ax.gva) break;
                if (sp.end >= ax.end) { covered_now = true; break; }
            }
            if (covered_now) continue;
            if (xfb_range_cpu_dirty(ax.gva, ax.end - ax.gva)) {
                const uint64_t cur_h = hash_xfb_guest(ax.gva, ax.end - ax.gva);
                if (cur_h != ax.guest_hash) continue;
            }
            ax.write_draw_idx = UINT32_MAX;
            next_active_xfb.push_back(ax);
        }
        for (const auto& sp : exact_cur) {
            ActiveXfbRange ax{};
            ax.gva = sp.va;
            ax.end = sp.end;
            ax.guest_hash = hash_xfb_guest(sp.va, sp.end - sp.va);
            ax.last_write_frame = cur_frame32;
            ax.write_draw_idx = sp.write_di;
            next_active_xfb.push_back(ax);
        }
        if (!next_active_xfb.empty()) {
            std::sort(next_active_xfb.begin(), next_active_xfb.end(),
                      [](const ActiveXfbRange& a, const ActiveXfbRange& b) {
                          return (a.gva != b.gva) ? (a.gva < b.gva) : (a.end > b.end);
                      });
            size_t aw = 0u;
            for (size_t ar = 1u; ar < next_active_xfb.size(); ++ar) {
                auto& dst = next_active_xfb[aw];
                const auto& src = next_active_xfb[ar];
                if (src.gva <= dst.end && src.last_write_frame == dst.last_write_frame &&
                    src.write_draw_idx == dst.write_draw_idx) {
                    if (src.end > dst.end) {
                        dst.end = src.end;
                        dst.guest_hash = hash_xfb_guest(dst.gva, dst.end - dst.gva);
                    }
                } else {
                    next_active_xfb[++aw] = src;
                }
            }
            next_active_xfb.resize(aw + 1u);
            uint64_t run_max = 0ull;
            for (auto& ax : next_active_xfb) {
                if (ax.end > run_max) run_max = ax.end;
                ax.prefix_max_end = run_max;
            }
        }
        active_xfb_ranges_.swap(next_active_xfb);
        if (!xfb_spans.empty()) {
            std::vector<uint64_t> xfb_vas(xfb_spans.size());
            std::vector<uint64_t> xfb_ends(xfb_spans.size());
            for (size_t i = 0; i < xfb_spans.size(); ++i) {
                xfb_vas[i] = xfb_spans[i].va;
                xfb_ends[i] = xfb_spans[i].end;
            }
            EvictStaleXfbSsbos(cur_frame32, xfb_vas.data(), xfb_ends.data(), xfb_spans.size());
            for (auto& sp : xfb_spans) {
                const uint32_t ssz = static_cast<uint32_t>(sp.end - sp.va);
                uint32_t resolved_sz = 0u;
                sp.hva = ResolvePersistentSsbo(
                    fastmem_base, sp.va, ssz, /*is_written=*/true,
                    translate_va, user, &resolved_sz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
                sp.hsz = resolved_sz;
            }
        } else {
            EvictStaleXfbSsbos(cur_frame32, nullptr, nullptr, 0u);
        }
        const uint64_t ssbo_base_xfb = ssbo_pool_.GpuBase();
        if (!xfb_spans.empty()) for (size_t di = feedback.Next(0, n); di < n; di = feedback.Next(di + 1, n)) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            if (draw_xfb_res_.empty()) draw_xfb_res_.resize(n);
            auto& xr = draw_xfb_res_[di];
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u) continue;
                const uint32_t soff = xi->buf_start_off[b];
                if (xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + soff;
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                uint32_t hsz = 0u;
                uint64_t hva = 0ull;
                auto it = std::upper_bound(
                    xfb_spans.begin(), xfb_spans.end(), dst_va,
                    [](uint64_t v, const XfbSpan& s) { return v < s.va; });
                if (it != xfb_spans.begin()) {
                    --it;
                    const uint64_t rel = dst_va - it->va;
                    if (it->hva >= ssbo_base_xfb && dst_va + dst_sz <= it->end && rel < it->hsz) {
                        hva = it->hva + rel;
                        hsz = it->hsz - static_cast<uint32_t>(rel);
                    }
                }
                if (hva == 0ull) {
                    hva = ResolvePersistentSsbo(
                        fastmem_base, dst_va, dst_sz, /*is_written=*/true,
                        translate_va, user, &hsz, translate_span,
                        /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
                }
                if (hva >= ssbo_base_xfb && hsz >= 4u) {
                    const uint64_t hoff = (hva - ssbo_base_xfb) & ~3ull;
                    const uint32_t bsz = ((dst_sz <= hsz ? dst_sz : hsz) & ~3u);
                    if (hoff + bsz <= ssbo_pool_.Capacity() && bsz >= 4u) {
                        xr.host_off[b] = hoff;
                        xr.size[b] = bsz;
                        xr.mask |= static_cast<uint8_t>(1u << b);
                    }
                }
            }
        }
    }

    if (has_computes && computes != nullptr && ssbo_gw_add_epoch_ != frame.pre_draw_gw_add_epoch) {
        RefreshAllGwRanges();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const auto& ec : cs_par_ephem_[w]) {
                if (ec.ci >= computes->size() || ec.bi >= kMaxShaderBindings) continue;
                if ((*computes)[ec.ci].before_pass_index == 0u) continue;
                const uint32_t chk_sz = (ec.alloc_sz > 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : ec.alloc_sz;
                if (!OverlapsRecentGwOrAll(frame.pre_draw_gw_add_epoch, ec.gva, chk_sz)) continue;
                const uint32_t req_sz = (ec.explicit_sz != 0u)
                                            ? ec.explicit_sz
                                            : std::min<uint32_t>(ec.alloc_sz, 4u * 1024u * 1024u);
                uint32_t hsz = 0u;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, ec.gva, req_sz, false, translate_va, user, &hsz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/false, /*is_xfb=*/false,
                    /*explicit_nvn=*/ec.explicit_sz != 0u);
                if (hva != 0ull) {
                    (*computes)[ec.ci].bound_ssbo_va[ec.bi] = hva;
                    (*computes)[ec.ci].bound_ssbo_sz[ec.bi] = hsz;
                }
            }
        }
    }

    frame.stats.t_reloc_xfb = TexProfNowNs();
    frame.moved = ssbo_relocs_.size();
    if (frame.moved && frame.early_bindings) RelocateDrawBindings(frame);

    frame.stats.t_reloc_ssbo = TexProfNowNs();
    // Synchronize GPU set-2 bindless TIC/TSC heap if any graphics or compute pipeline uses it.
    if (pipe_cache_.HasAnyBindlessTicHeap()) {
        bool need_bindless_heap = false;
        bool restricted = true;
        bool bl_maxwell_gob = seen_maxwell_bindless_;
        uint64_t bl_tic_pool = 0ull;
        uint64_t bl_tsc_pool = 0ull;
        auto use_pool = [&](uint64_t tic, uint64_t tsc) {
            if ((bl_tic_pool && tic != bl_tic_pool) || (bl_tsc_pool && tsc != bl_tsc_pool))
                restricted = false;
            if (!bl_tic_pool) bl_tic_pool = tic;
            if (!bl_tsc_pool) bl_tsc_pool = tsc;
            need_bindless_heap = true;
        };
        if (computes) {
            for (const auto& cm : *computes) {
                if (cm.is_maxwell_sass) bl_maxwell_gob = true;
                const auto* cp = cm.pipeline_id ? pipe_cache_.FindById(cm.pipeline_id) : nullptr;
                if (!cp || !cp->uses_bindless_tic_heap) continue;
                use_pool(cm.tic_pool_va, cm.tsc_pool_va);
                restricted = false;
                if (bl_tic_pool && bl_tsc_pool) break;
            }
        }
        bool demand_began = false;
        uint32_t bl_last_pid = 0u;
        const shader::CompiledPipeline* bl_last_cp = nullptr;
        for (size_t di = 0; di < n; ++di) {
            if (draw_res[di].is_maxwell_sass) bl_maxwell_gob = true;
            if (!restricted && bl_tic_pool && bl_tsc_pool) break;
            const uint32_t pid = draws[di].pipeline_id;
            const shader::CompiledPipeline* cp =
                (pid == 0u) ? nullptr : ((pid == bl_last_pid) ? bl_last_cp : pipe_cache_.FindById(pid));
            bl_last_pid = pid;
            bl_last_cp = cp;
            if (!cp || !cp->uses_bindless_tic_heap) continue;
            const auto& plan = cp->tic_access;
            if (restricted && plan.complete && !demand_began) {
                demand_began = true;
                bindless_demand_.Begin();
                RefreshAllGwRanges();
            }
            use_pool(draw_res[di].tic_pool_va, draw_res[di].tsc_pool_va);
            restricted = restricted && plan.complete;
            if (!restricted && bl_tic_pool && bl_tsc_pool) break;
            if (!restricted) continue;
            uint32_t count = 0;
            const auto* db = DrawBoundsFor(static_cast<uint32_t>(di), &count);
            for (uint8_t k = 0; k < plan.count; ++k) {
                const auto bi = plan.sources[k];
                if (db && bi < count && !plan.Whole(k)) {
                    // Only CPU-published uniform words are stable here. A
                    // deferred GPU splice can replace the word before execution.
                    bool exact = true, seen = false;
                    const uint64_t ring = ubo_ring_.GpuBase();
                    for (const auto& read : plan.reads) {
                        if (read.source != bi) continue;
                        seen = true;
                        auto uniform = [&](uint32_t bank, uint32_t off) -> uint32_t {
                            const auto stage = shader::StageMaskToCbufStage(read.stage);
                            const auto slot = draw_res[di].GetCbufSlot(stage, bank);
                            if (!slot.has_valid || !ring || slot.host_va < ring ||
                                slot.host_va - ring >= ubo_ring_.Capacity() || off + 4 > slot.size) {
                                exact = false;
                                return 0;
                            }
                            const auto rel = (slot.host_va - ring) + off;
                            for (const auto& sp : pending_cb_splices_) {
                                if (rel < sp.splice_ubo_off || rel - sp.splice_ubo_off >= sp.cb_size) continue;
                                exact = false;
                                return 0;
                            }
                            const auto* p = TryMapCbufHostPtr(slot.host_va, off, 4u);
                            uint32_t value = 0;
                            if (p) std::memcpy(&value, p, sizeof(value));
                            else exact = false;
                            return value;
                        };
                        const auto word = shader::descriptor::EvaluatePlan(read.program, uniform,
                            [&](uint64_t) { exact = false; return 0u; });
                        const uint64_t offset = uint64_t(word) * 4;
                        if (!exact || offset + 4 > db[bi].b || offset > UINT64_MAX - db[bi].a ||
                            !CollectReadOnlyTics(db[bi].a + offset, 4)) {
                            exact = false;
                            break;
                        }
                    }
                    if (exact && seen) continue;
                }
                if (!db || bi >= count || !CollectReadOnlyTics(db[bi].a, db[bi].b)) {
                    restricted = false;
                    break;
                }
            }
        }

        if (need_bindless_heap) {
            if (!bl_maxwell_gob && computes) {
                for (const auto& cm : *computes) {
                    if (cm.is_maxwell_sass) { bl_maxwell_gob = true; break; }
                }
            }
            if (!bl_maxwell_gob) {
                for (size_t di = 0; di < n; ++di) {
                    if (draw_res[di].is_maxwell_sass) { bl_maxwell_gob = true; break; }
                }
            }
            if (bl_maxwell_gob) seen_maxwell_bindless_ = true;
            struct BindlessCbCtx {
                ParallelRecorder* self;
                decltype(ensure_cb)* ensure_fn;
                decltype(flush_cb)* flush_fn;
            } bl_ctx{this, &ensure_cb, &flush_cb};
            SyncBindlessTicTscHeap(
                bl_tic_pool, bl_tsc_pool, fastmem_base, translate_span, translate_va, user,
                [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<BindlessCbCtx*>(u);
                    (*c->ensure_fn)();
                    return c->self->upload_cb_;
                },
                [](void* u) {
                    auto* c = static_cast<BindlessCbCtx*>(u);
                    (*c->flush_fn)();
                },
                &bl_ctx, cur_rt_frame, restricted ? &bindless_demand_ : nullptr, bl_maxwell_gob);
        }
    }
    // Refresh GPU-written SSBO ranges AFTER graphics draws (including Geometry Shaders!) have resolved their SSBOs,
    // then resolve GPU-written indirect draw buffers & compacted index buffers against ssbo_pool_.
    frame.stats.t_reloc = TexProfNowNs();
    RefreshGpuWrittenRanges();
    frame.need_serial_vb_ib_alias =
        (!frame.used_parallel_tex) || (gpu_written_ranges_gen_ != frame.gw_gen_pre_par) ||
        !draw_xfb_res_.empty() || !active_xfb_ranges_.empty() ||
        gw_small_reactivated_.load(std::memory_order_relaxed);
    {
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        const auto& gss = gpu_written_ranges_;
        const GpuSsboRange* last_gw_r = nullptr;
        auto touch_gw_range = [&](const GpuSsboRange* r) {
            if (r->entry_idx < ssbo_entries_.size()) {
                auto& ge = ssbo_entries_[r->entry_idx];
                if (ge.last_used_frame != cur_frame32) {
                    ge.last_used_frame = cur_frame32;
                }
                if (!ge.cpu_no_access && ge.last_presync_frame != cur_frame32) {
                    SyncGpuWrittenEntry(r->entry_idx, fastmem_base, translate_va, user, translate_span);
                }
            }
        };
        auto find_ssbo_off = [&](uint64_t gva, uint32_t need_bytes, uint64_t* out_off,
                                 bool skip_xfb = false) -> bool {
            if (last_gw_r != nullptr && gva >= last_gw_r->gva && gva + need_bytes <= last_gw_r->end &&
                last_gw_r->hva >= ssbo_base && (!skip_xfb || !last_gw_r->xfb_only)) {
                *out_off = (last_gw_r->hva - ssbo_base) + (gva - last_gw_r->gva);
                return true;
            }
            if (const auto* r = FindCoveringGpuWrittenRange(gva, need_bytes)) {
                if (r->hva >= ssbo_base && (!skip_xfb || !r->xfb_only)) {
                    last_gw_r = r;
                    touch_gw_range(r);
                    *out_off = (r->hva - ssbo_base) + (gva - r->gva);
                    return true;
                }
            }
            return false;
        };
        // Serial GW->VB / GW->IB aliasing reads only host draw_res & gpu_written_ranges_; deferred
        // post-wake after on_guest_snap_done so it never blocks Guest CPU inside PresentClientBuffer.
        struct IbCacheSlot {
            uint64_t gva;
            uint64_t need;
            uint64_t hva;
            uint32_t epoch;
            uint32_t pool_epoch;
        };
        static constexpr uint32_t kIndIbCacheSlots = 4096u;
        static IbCacheSlot s_ib_cache[kIndIbCacheSlots];
        uint64_t last_ind_ib_span_gva = 0, last_ind_ib_span_end = 0;
        uint32_t ind_cnt = indirect_draw_count_.load(std::memory_order_relaxed);
        if (ind_cnt > kMaxIndirectDraws) ind_cnt = kMaxIndirectDraws;
        static std::vector<uint32_t> s_ind_ro_ib_draws;
        s_ind_ro_ib_draws.clear();
        if (ind_cnt >= 64u && !gss.empty()) {
            // Parallel 4-worker GPU-written indirect command & IB SSBO resolution (with per-worker 1-entry range cache).
            struct IndParCtx {
                ParallelRecorder* self;
                const DrawPacket* draws;
                DrawResources* draw_res;
                const uint32_t* ind_buf;
                uint64_t ssbo_base;
                uint32_t cur_frame;
                std::vector<uint32_t> fallbacks[kMaxWorkers];
            } ictx{this, draws.data(), draw_res.data(), indirect_draw_buf_, ssbo_base, cur_frame32, {}};
            RunParallelFor(
                ind_cnt,
                [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                    auto* c = static_cast<IndParCtx*>(u);
                    const uint32_t w = wid & 3u;
                    auto& fb = c->fallbacks[w];
                    const GpuSsboRange* lr = nullptr;
                    auto match_gw = [&](uint64_t gva, uint32_t need_b, uint64_t* out_o) -> bool {
                        if (lr != nullptr && gva >= lr->gva && gva + need_b <= lr->end && lr->hva >= c->ssbo_base) {
                            *out_o = (lr->hva - c->ssbo_base) + (gva - lr->gva);
                            return true;
                        }
                        if (const auto* r = c->self->FindCoveringGpuWrittenRange(gva, need_b)) {
                            if (r->hva >= c->ssbo_base) {
                                lr = r;
                                *out_o = (r->hva - c->ssbo_base) + (gva - r->gva);
                                return true;
                            }
                        }
                        return false;
                    };
                    for (uint32_t ii = begin; ii < end; ++ii) {
                        const uint32_t di = c->ind_buf[ii];
                        auto& dr = c->draw_res[di];
                        const uint32_t elem_sz = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                        const uint32_t ind_stride = dr.indirect_stride ? dr.indirect_stride : elem_sz;
                        const uint32_t ind_cnt = (dr.indirect_count_gpu_va != 0ull && dr.indirect_max_draws > 1u)
                                                     ? dr.indirect_max_draws : 1u;
                        const uint64_t span64 = (ind_cnt > 1u)
                                                    ? (static_cast<uint64_t>(ind_cnt - 1u) * ind_stride + elem_sz)
                                                    : static_cast<uint64_t>(elem_sz);
                        const uint32_t need = static_cast<uint32_t>(
                            span64 < (4ull * 1024u * 1024u) ? span64 : (4ull * 1024u * 1024u));
                        bool need_serial = false;
                        uint64_t off = 0;
                        if (match_gw(dr.indirect_gpu_va, need, &off)) {
                            dr.host_indirect_off = off;
                            dr.indirect_in_ssbo = true;
                        } else {
                            need_serial = true;
                        }
                        if (dr.indirect_count_gpu_va != 0ull) {
                            uint64_t coff = 0;
                            if (match_gw(dr.indirect_count_gpu_va, 4u, &coff)) {
                                dr.host_indirect_count_off = coff;
                                dr.indirect_count_in_ssbo = 1u;
                            } else {
                                need_serial = true;
                            }
                        }
                        if (dr.indexed && dr.ib_gpu_va != 0) {
                            const bool has_ib_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                            uint64_t ib_off = 0;
                            const GpuSsboRange* ib_r = c->self->FindCoveringGpuWrittenRange(dr.ib_gpu_va, 4u);
                            const bool ib_written_now =
                                (ib_r != nullptr &&
                                 c->self->IsSsboWrittenAtOrBeforePass(ib_r->entry_idx, c->cur_frame,
                                                                      c->draws[di].pass_index));
                            if ((!has_ib_snap || ib_written_now) && match_gw(dr.ib_gpu_va, 4u, &ib_off)) {
                                dr.host_ib_off = ib_off;
                                dr.ib_in_ssbo = true;
                            } else if (!has_ib_snap) {
                                need_serial = true;
                            }
                        }
                        if (need_serial) fb.push_back(di);
                    }
                },
                &ictx);
            for (uint32_t w = 0; w < kMaxWorkers; ++w) {
                s_ind_ro_ib_draws.insert(s_ind_ro_ib_draws.end(),
                                         ictx.fallbacks[w].begin(), ictx.fallbacks[w].end());
            }
            if (s_ind_ro_ib_draws.size() > 1u && frame.parallel_def_cb) {
                std::sort(s_ind_ro_ib_draws.begin(), s_ind_ro_ib_draws.end());
            }
        } else {
            if (ind_cnt > 1u && frame.parallel_def_cb) {
                std::sort(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
            }
            s_ind_ro_ib_draws.assign(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
        }
        for (const uint32_t di : s_ind_ro_ib_draws) {
            auto& dr = draw_res[di];
            if (!dr.indirect_in_ssbo) {
                const uint32_t elem_sz = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                const uint32_t ind_stride = dr.indirect_stride ? dr.indirect_stride : elem_sz;
                const uint32_t ind_cnt = (dr.indirect_count_gpu_va != 0ull && dr.indirect_max_draws > 1u)
                                             ? dr.indirect_max_draws : 1u;
                const uint64_t span64 = (ind_cnt > 1u)
                                            ? (static_cast<uint64_t>(ind_cnt - 1u) * ind_stride + elem_sz)
                                            : static_cast<uint64_t>(elem_sz);
                const uint32_t need = static_cast<uint32_t>(
                    span64 < (4ull * 1024u * 1024u) ? span64 : (4ull * 1024u * 1024u));
                uint64_t off = 0;
                if (find_ssbo_off(dr.indirect_gpu_va, need, &off)) {
                    dr.host_indirect_off = off;
                    dr.indirect_in_ssbo = true;
                } else {
                    void* dst_p = nullptr;
                    uint64_t hva = 0;
                    if (vtx_ring_.Allocate(need, 16u, &dst_p, &hva)) {
                        if (ReadGuestBytesSpanZeroGaps(
                                fastmem_base, dr.indirect_gpu_va, dst_p, need,
                                [&](uint64_t g, uint64_t* cg) {
                                    if (translate_span) return translate_span(g, cg, user);
                                    if (cg) *cg = 0x1000ull - (g & 0xFFFull);
                                    return translate_va(g, user);
                                })) {
                            dr.host_indirect_off = hva - vtx_ring_.GpuBase();
                            vtx_ring_.FlushCpuRange(static_cast<size_t>(dr.host_indirect_off), need);
                            dr.indirect_in_ssbo = false;
                        }
                    }
                }
            }
            if (dr.indirect_count_gpu_va != 0ull && !dr.indirect_count_in_ssbo) {
                uint64_t coff = 0;
                if (find_ssbo_off(dr.indirect_count_gpu_va, 4u, &coff)) {
                    dr.host_indirect_count_off = coff;
                    dr.indirect_count_in_ssbo = 1u;
                } else {
                    uint32_t cnt_val = 0u;
                    uint64_t hva = 0;
                    if (ReadGuestBytesVa(fastmem_base, dr.indirect_count_gpu_va, &cnt_val, 4u,
                                         [&](uint64_t g) { return translate_va(g, user); }) &&
                        vtx_ring_.PushCopy(&cnt_val, 4u, 16, &hva)) {
                        dr.host_indirect_count_off = hva - vtx_ring_.GpuBase();
                        vtx_ring_.FlushCpuRange(static_cast<size_t>(dr.host_indirect_count_off), 4u);
                        dr.indirect_count_in_ssbo = 0u;
                    }
                }
            }
            if (dr.indexed && dr.ib_gpu_va != 0 && !dr.ib_in_ssbo) {
                const bool has_ib_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                const GpuSsboRange* ib_r = has_ib_snap ? FindCoveringGpuWrittenRange(dr.ib_gpu_va, 4u) : nullptr;
                const bool ib_written_now =
                    (ib_r != nullptr &&
                     IsSsboWrittenAtOrBeforePass(ib_r->entry_idx, cur_frame32, draws[di].pass_index));
                uint64_t ib_off = 0;
                if ((!has_ib_snap || ib_written_now) && find_ssbo_off(dr.ib_gpu_va, 4u, &ib_off)) {
                    dr.host_ib_off = ib_off;
                    dr.ib_in_ssbo = true;
                } else if (!has_ib_snap) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    uint64_t need_ib = dr.ib_limit_bytes;
                    const uint64_t cpu_end =
                        (static_cast<uint64_t>(dr.ib_first) + draws[di].vertex_count) * isz;
                    if (cpu_end > need_ib) need_ib = cpu_end;
                    uint32_t ind_w[5]{};
                    if (dr.indirect_in_ssbo && dr.host_indirect_off + 20u <= ssbo_pool_.Capacity()) {
                        std::memcpy(ind_w, ssbo_pool_.MappedBase() + dr.host_indirect_off, 20u);
                        if (ind_w[0] > 0u && ind_w[0] <= 16777216u && ind_w[2] <= 67108864u) {
                            const uint64_t gpu_end =
                                (static_cast<uint64_t>(ind_w[2]) + ind_w[0]) * isz;
                            if (gpu_end > need_ib) need_ib = gpu_end;
                        }
                    }
                    if (need_ib < 65536u) need_ib = 65536u;
                    if (need_ib > 16ull * 1024 * 1024) need_ib = 16ull * 1024 * 1024;
                    auto ind_ib_hash = [](uint64_t a) -> uint32_t {
                        return static_cast<uint32_t>((((a >> 12) ^ (a >> 16) ^ (a >> 28)) * 0x9e3779b9u) >> 20) &
                               (kIndIbCacheSlots - 1u);
                    };
                    uint64_t ib_req_gva = dr.ib_gpu_va;
                    uint64_t ib_sub_off = 0;
                    if (need_ib <= 65536u) {
                        const uint64_t ib_blk = dr.ib_gpu_va & ~0xFFFFull;
                        const uint64_t sub = dr.ib_gpu_va - ib_blk;
                        const uint64_t cand_need = (sub + need_ib + 65535ull) & ~65535ull;
                        const auto& bc = s_ib_cache[ind_ib_hash(ib_blk)];
                        if (bc.epoch == s_frame_cache_epoch && bc.pool_epoch == ssbo_pool_epoch_ &&
                            bc.gva == ib_blk && cand_need <= bc.need && bc.hva >= ssbo_base) {
                            dr.host_ib_off = (bc.hva - ssbo_base) + sub;
                            dr.ib_in_ssbo = true;
                            continue;
                        }
                        uint64_t span = 0;
                        bool span_ok = false;
                        if (ib_blk >= last_ind_ib_span_gva && ib_blk < last_ind_ib_span_end) {
                            span = last_ind_ib_span_end - ib_blk;
                            span_ok = true;
                        } else if (translate_span != nullptr) {
                            const uint64_t blk_cpu = translate_span(ib_blk, &span, user);
                            if (blk_cpu >= 0x100000ull && span > 0) {
                                last_ind_ib_span_gva = ib_blk;
                                last_ind_ib_span_end = ib_blk + span;
                                span_ok = true;
                            }
                        }
                        if (span_ok && span >= sub + need_ib) {
                            ib_req_gva = ib_blk;
                            ib_sub_off = sub;
                            need_ib = cand_need;
                            if (need_ib > span) need_ib = span;
                        }
                    }
                    need_ib = (need_ib + 4095ull) & ~4095ull;
#ifdef MARIACHII_HOST_BUILD
                    // An indirect index range can later back a 16-byte-aligned shader
                    // binding. Align its cache base and preserve the exact index offset.
                    const uint64_t prefix = ib_req_gva & 15ull;
                    ib_req_gva -= prefix;
                    ib_sub_off += prefix;
                    need_ib += prefix;
#endif
                    auto& ibc = s_ib_cache[ind_ib_hash(ib_req_gva)];
                    uint64_t ib_hva = 0;
                    if (ibc.epoch == s_frame_cache_epoch && ibc.pool_epoch == ssbo_pool_epoch_ &&
                        ibc.gva == ib_req_gva &&
                        need_ib <= ibc.need && ibc.hva >= ssbo_base) {
                        ib_hva = ibc.hva;
                    } else {
                        ib_hva = ResolvePersistentSsbo(
                            fastmem_base, ib_req_gva, static_cast<uint32_t>(need_ib), false,
                            translate_va, user, nullptr, translate_span);
                        if (ib_hva >= ssbo_base) {
                            ibc = {ib_req_gva, need_ib, ib_hva, s_frame_cache_epoch, ssbo_pool_epoch_};
                        }
                    }
                    if (ib_hva >= ssbo_base) {
                        dr.host_ib_off = (ib_hva - ssbo_base) + ib_sub_off;
                        dr.ib_in_ssbo = true;
                    }
                }
            }
        }
        if (prof_tex) frame.stats.t_indirect = TexProfNowNs();
        // General GPU pointer-list constant scatter-fill (e.g. indirect draw record reset VS):
        // Batches all targets into a single host vkCmdCopyBuffer before the pass executes, keeping
        // full GPU timeline ordering (reset -> GS atomic compaction -> vkCmdDrawIndexedIndirect).
        ptr_list_fills_.clear();
        ptr_list_copy_regions_.clear();
        if (pipe_cache_.HasAnyPtrListFill()) {
        uint32_t pf_last_pid = 0;
        const shader::CompiledPipeline* pf_last_cp = nullptr;
        uint64_t pf_last_pg = UINT64_MAX, pf_last_pcpu = 0;
        for (size_t di = snapshot_draw_reads_.NextFill(0, n); di < n;
             di = snapshot_draw_reads_.NextFill(di + 1, n)) {
            const auto& d = draws[di];
            if (d.pipeline_id == 0u || d.vertex_count == 0u || d.vertex_count > 262144u) continue;
            const auto* cp = (d.pipeline_id == pf_last_pid) ? pf_last_cp : pipe_cache_.FindById(d.pipeline_id);
            pf_last_pid = d.pipeline_id;
            pf_last_cp = cp;
            if (!cp || !cp->ptr_list_fill.valid) continue;
            const auto& fill = cp->ptr_list_fill;
            const auto& dr = draw_res[di];
            if (fill.cbuf_index >= 18u || fill.word_count == 0u || fill.word_count > 16u) continue;
            uint64_t list_gva = 0;
            uint32_t list_size = 0;
            const uint32_t cb_bit = 1u << fill.cbuf_index;
            const DrawCbufBlock* const dr_cb = dr.cbufs;
            if (dr_cb != nullptr && (dr_cb->present_mask[0] & cb_bit) != 0u) {
                const auto& ce = dr_cb->Entry(0, fill.cbuf_index);
                const uint8_t* fp =
                    ((dr_cb->valid_mask[0] & cb_bit) != 0u && fill.cbuf_offset + 12u <= ce.size)
                        ? TryMapCbufHostPtr(ce.host_va, fill.cbuf_offset, 12u)
                        : nullptr;
                if (fp != nullptr) {
                    std::memcpy(&list_gva, fp, 8);
                    std::memcpy(&list_size, fp + 8u, 4);
                } else if ((dr_cb->guest_mask[0] & cb_bit) != 0u && ce.guest_va != 0ull) {
                    uint8_t desc12[12]{};
                    if (ReadGuestBytesVa(fastmem_base, ce.guest_va + fill.cbuf_offset, desc12, 12u,
                                         [&](uint64_t g) { return translate_va(g, user); })) {
                        std::memcpy(&list_gva, desc12, 8);
                        std::memcpy(&list_size, desc12 + 8u, 4);
                    }
                }
            }
            list_gva &= 0xFFFFFFFFFFull;
            if (list_gva < 0x100000ull) continue;
            const uint64_t stride = fill.stride ? fill.stride : 8u;
            const uint64_t req_end = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
            if (list_size > 0 && req_end > static_cast<uint64_t>(list_size) / stride) continue;
            const uint32_t fill_bytes = fill.word_count * 4u;
            uint64_t tmpl_hva = 0;
            if (!vtx_ring_.PushCopy(fill.words, fill_bytes, 16u, &tmpl_hva)) continue;
            const uint64_t tmpl_off = tmpl_hva - vtx_ring_.GpuBase();
            vtx_ring_.FlushCpuRange(static_cast<size_t>(tmpl_off), fill_bytes);
            const uint32_t first_reg = static_cast<uint32_t>(ptr_list_copy_regions_.size());
            uint64_t cur_va = list_gva + static_cast<uint64_t>(d.first_vertex) * stride;
            uint32_t rem = d.vertex_count;
            uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
            while (rem > 0u) {
                uint64_t contig = 0;
                const uint64_t lcpu = translate_span ? translate_span(cur_va, &contig, user)
                                                     : translate_va(cur_va, user);
                if (lcpu < 0x100000ull || lcpu >= 0x4000000000ull) break;
                if (!translate_span) contig = 0x1000u - (cur_va & 0xFFFu);
                uint32_t take = static_cast<uint32_t>(contig / stride);
                if (take == 0u) {
                    // Straddles a page boundary: read 8 bytes across page
                    uint64_t ptr = 0;
                    uint8_t pb[8]{};
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint64_t bc = translate_va(cur_va + b, user);
                        if (bc >= 0x100000ull && bc < 0x4000000000ull) pb[b] = fastmem_base[bc];
                    }
                    std::memcpy(&ptr, pb, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr >= 0x100000ull) {
                        uint64_t soff = 0;
                        if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                            ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                        } else {
                            const uint64_t pcpu = translate_va(ptr, user);
                            if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                                (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                                std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                            }
                        }
                    }
                    cur_va += stride;
                    --rem;
                    continue;
                }
                if (take > rem) take = rem;
                const uint8_t* psrc = fastmem_base + lcpu;
                for (uint32_t k = 0; k < take; ++k) {
                    uint64_t ptr = 0;
                    std::memcpy(&ptr, psrc + static_cast<size_t>(k) * stride, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr < 0x100000ull) continue;
                    uint64_t soff = 0;
                    if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                        ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                    } else {
                        const uint64_t pg = ptr & ~0xFFFull;
                        uint64_t pcpu = 0;
                        if (pg == pf_last_pg) {
                            pcpu = pf_last_pcpu + (ptr & 0xFFFu);
                        } else {
                            const uint64_t base_cpu = translate_va(pg, user);
                            if (base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                                pf_last_pg = pg;
                                pf_last_pcpu = base_cpu;
                                pcpu = base_cpu + (ptr & 0xFFFu);
                            }
                        }
                        if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                            (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                            std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                        }
                    }
                }
                cur_va += static_cast<uint64_t>(take) * stride;
                rem -= take;
            }
            const uint32_t reg_cnt = static_cast<uint32_t>(ptr_list_copy_regions_.size()) - first_reg;
            if (reg_cnt > 0u) {
                ptr_list_fills_.push_back(PtrListFillBatch{d.pass_index, UINT32_MAX, first_reg, reg_cnt, false});
            }
        }
        } // HasAnyPtrListFill
        if (prof_tex) frame.stats.t_fill = TexProfNowNs();
    }
    // Quad/QuadStrip triangulation operates strictly on host-snapshotted vtx_ring_/ssbo_pool_
    // buffers; deferred post-wake after on_guest_snap_done + CommitStagedSsboDeltas.

    // Deterministically advance any paced sparse texture arrays once per frame (so parallel Find() hits
    // never stall multi-frame streaming and sparse uploads stay smoothly budgeted per frame).
    if (translate_span != nullptr && tex_cache_.HasPendingSparseWork()) {
        struct SparseCbCtx {
            decltype(ensure_cb)* ensure;
            VkCommandBuffer cb;
        } sctx{&ensure_cb, upload_cb_};
        tex_cache_.RefreshPendingSparseArrays(
            [](void* cu) -> VkCommandBuffer {
                auto* sc = static_cast<SparseCbCtx*>(cu);
                (*sc->ensure)();
                return sc->cb;
            },
            &sctx, fastmem_base, translate_span, user, cur_frame_translate_span_ts_);
    }

    // Mark GPU-written SSBOs touched by GPU-timeline DMA/Clear/InlineBufferWrite so Drain delivers
    // their final post-GPU values to guest RAM even if no shader bound them for write this frame.
    pending_cpu_dma_copies_.clear();
    if (gpu_copies != nullptr && !gpu_copies->empty()) {
        RefreshGpuWrittenRanges();
    }
    if (gpu_copies != nullptr && !gpu_copies->empty() && !gpu_written_ranges_.empty()) {
        auto overlaps_gw = [&](uint64_t lo_va, uint64_t hi_va) -> bool {
            const auto& gss = gpu_written_ranges_;
            if (hi_va <= gpu_written_min_g_ || lo_va >= gpu_written_max_e_) return false;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= lo_va) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= hi_va) break;
                if (lo_va < r.end) return true;
            }
            return false;
        };
        auto read_guest_words = [&](uint64_t gva, uint32_t* dst_w, uint32_t word_cnt) {
            uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_w);
            const uint32_t total = word_cnt * 4u;
            uint32_t done = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t step = (rem < (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu)))
                                              ? rem
                                              : (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu));
                    std::memset(dst_b + done, 0, step);
                    done += step;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                std::memcpy(dst_b + done, fastmem_base + cpu, take);
                done += take;
            }
        };
        // Pre-allocate & guest-seed GPU-written SSBO destinations for GPU->CPU DmaBufferCopy
        // readbacks up to 512 KiB before waking the guest CPU, so Drain sees exact pre-copy
        // guest RAM in shadow_words/gpu_words (even when the GPU copies zeros over stale RAM).
        bool did_resolve_dma = false;
        std::vector<uint8_t> dma_src_is_gw(gpu_copies->size(), 0u);
        for (size_t gi = 0; gi < gpu_copies->size(); ++gi) {
            const auto& gp = (*gpu_copies)[gi];
            if (gp.kind != GpuCopyKind::DmaBufferCopy || gp.copy_bytes < 4u || gp.copy_bytes > 32u * 1024u * 1024u) {
                continue;
            }
            if (gp.src_va < 0x100000ull || gp.dst_va < 0x100000ull) continue;
            if (!overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes)) continue;
            dma_src_is_gw[gi] = 1u;
            (void)ResolvePersistentSsbo(fastmem_base, gp.dst_va, gp.copy_bytes, /*is_written=*/true,
                                        translate_va, user, nullptr, translate_span,
                                        /*defer_gw_sync=*/true, /*exact_size=*/true,
                                        false, false, false, gp.before_pass_index);
            did_resolve_dma = true;
        }
        if (did_resolve_dma) RefreshGpuWrittenRanges();
        const auto& gss = gpu_written_ranges_;
        auto count_mapped_bytes = [&](uint64_t gva, uint32_t total) -> uint32_t {
            uint32_t done = 0u;
            uint32_t mapped = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                    done += (rem < pg_rem) ? rem : pg_rem;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                mapped += take;
                done += take;
            }
            return mapped;
        };
        auto read_guest_bytes = [&](uint64_t gva, uint8_t* dst_b, uint32_t total) {
            uint32_t done = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t step = (rem < (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu)))
                                              ? rem
                                              : (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu));
                    std::memset(dst_b + done, 0, step);
                    done += step;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                std::memcpy(dst_b + done, fastmem_base + cpu, take);
                done += take;
            }
        };
        for (uint32_t copy_idx = 0u; copy_idx < static_cast<uint32_t>(gpu_copies->size()); ++copy_idx) {
            const auto& gp = (*gpu_copies)[copy_idx];
            if (gp.kind != GpuCopyKind::DmaBufferClear && gp.kind != GpuCopyKind::DmaBufferCopy &&
                gp.kind != GpuCopyKind::InlineBufferWrite) {
                continue;
            }
            const bool src_is_gw = (gp.kind == GpuCopyKind::DmaBufferCopy &&
                                    gp.src_va >= 0x100000ull &&
                                    (dma_src_is_gw[copy_idx] != 0u ||
                                     ((gp.copy_bytes < 4u || gp.copy_bytes > 32u * 1024u * 1024u || gp.dst_va < 0x100000ull || did_resolve_dma) &&
                                      overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes))));
            const bool is_dma_rb = (src_is_gw && gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u);
            if (is_dma_rb) {
                GpuMapMeta dmeta{};
                const bool dst_gpu_only =
                    (query_map_meta_fn_ != nullptr &&
                     query_map_meta_fn_(gp.dst_va, &dmeta, query_map_meta_user_) &&
                     dmeta.valid && (dmeta.cpu_perm == 0u || dmeta.gpu_only_region != 0u));
                if (!dst_gpu_only) {
                    slot_has_gw_dma_rb_[cur_slot_] = true;
                    // Tag the covering GW SSBO destination BEFORE visibility classification and
                    // ssbo_hash_pipe_ so passive_overlap and lazy-page skipping never demote an
                    // explicit GPU->CPU DmaBufferCopy staging buffer to GpuOnly.
                    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                        if (gidx >= ssbo_entries_.size()) continue;
                        auto& se = ssbo_entries_[gidx];
                        if (se.gpu_written && se.host_va[0] != 0 &&
                            gp.dst_va >= se.guest_va &&
                            gp.dst_va + gp.copy_bytes <= se.guest_va + se.size) {
                            se.last_dma_copy_rb_frame = cur_frame32;
                            break;
                        }
                    }
                }
            }
            const bool is_cpu_to_gw_dma = (gp.kind == GpuCopyKind::DmaBufferCopy && !src_is_gw &&
                                           gp.skip_cpu_copy == 0u &&
                                           gp.copy_bytes > 0u && gp.copy_bytes <= 32u * 1024u * 1024u &&
                                           gp.dst_va >= 0x100000ull);
            const uint64_t dl = gp.dst_va;
            const uint64_t dh = gp.dst_va + gp.copy_bytes;
            if (dh <= gpu_written_min_g_ || dl >= gpu_written_max_e_) continue;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= dl) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= dh) break;
                if (dl < r.end && r.entry_idx < ssbo_entries_.size()) {
                    auto& e = ssbo_entries_[r.entry_idx];
                    if (is_cpu_to_gw_dma) {
                        // CPU staging -> GPU-written SSBO pool upload: on live console Stage1Front
                        // already wrote the CPU payload into fastmem at gp.dst_va; on .mframe replay
                        // dst_va may be absent from mf.pages (or zero-backed in sparse fastmem), so
                        // prefer gp.src_va when restored storage is active and skip queueing when
                        // the copy source is unmapped so restored ssbo_pool_ data stays intact.
                        if (e.host_va[0] != 0 && e.size > 0u && fastmem_base != nullptr && translate_va != nullptr) {
                            const uint64_t ov_lo = (dl > e.guest_va) ? dl : e.guest_va;
                            const uint64_t ov_hi = (dh < e.guest_va + e.size) ? dh : (e.guest_va + e.size);
                            const uint32_t ov_len = (ov_hi > ov_lo) ? static_cast<uint32_t>(ov_hi - ov_lo) : 0u;
                            if (ov_len > 0u) {
                                const uint64_t src_ov_lo =
                                    (gp.src_va >= 0x100000ull) ? (gp.src_va + (ov_lo - dl)) : 0ull;
                                const bool src_mapped =
                                    (src_ov_lo >= 0x100000ull && count_mapped_bytes(src_ov_lo, ov_len) == ov_len);
                                const bool dst_mapped = (count_mapped_bytes(ov_lo, ov_len) == ov_len);
                                uint64_t payload_va = 0ull;
                                if (replay_restored_storage_) {
                                    if (src_mapped) payload_va = src_ov_lo;
                                } else if (dst_mapped) {
                                    payload_va = ov_lo;
                                } else if (src_mapped) {
                                    payload_va = src_ov_lo;
                                }
                                void* vtx_dst = nullptr;
                                uint64_t vtx_gpu = 0;
                                if (payload_va != 0ull && vtx_ring_.Allocate(ov_len, 16u, &vtx_dst, &vtx_gpu)) {
                                    auto* vtx_b = static_cast<uint8_t*>(vtx_dst);
                                    read_guest_bytes(payload_va, vtx_b, ov_len);
                                    const size_t vtx_off = static_cast<size_t>(vtx_gpu - vtx_ring_.GpuBase());
                                    vtx_ring_.FlushCpuRange(vtx_off, ov_len);
                                    pending_cpu_dma_copies_.push_back({
                                        copy_idx,
                                        r.entry_idx,
                                        vtx_off,
                                        e.host_off[0] + static_cast<size_t>(ov_lo - e.guest_va),
                                        ov_len,
                                    });
                                    // Keep shadow words synchronized across aligned 32-bit words covering [ov_lo, ov_hi).
                                    const uint32_t w0 = static_cast<uint32_t>((ov_lo - e.guest_va) / 4ull);
                                    const uint32_t w1 = static_cast<uint32_t>((ov_hi - e.guest_va + 3ull) / 4ull);
                                    const uint32_t total_w = e.size / 4u;
                                    const uint32_t cw1 = (w1 <= total_w) ? w1 : total_w;
                                    if (cw1 > w0) {
                                        const uint32_t nw = cw1 - w0;
                                        dma_rb_guest_tmp_.resize(nw);
                                        if (((ov_lo - e.guest_va) & 3ull) == 0ull && ov_len == nw * 4u) {
                                            std::memcpy(dma_rb_guest_tmp_.data(), vtx_b, static_cast<size_t>(nw) * 4u);
                                        } else if (payload_va == ov_lo) {
                                            read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                             dma_rb_guest_tmp_.data(), nw);
                                        } else {
                                            const uint64_t sh_dst_va = e.guest_va + static_cast<uint64_t>(w0) * 4ull;
                                            const uint64_t sh_src_va =
                                                (sh_dst_va >= dl) ? (gp.src_va + (sh_dst_va - dl)) : payload_va;
                                            read_guest_words(sh_src_va, dma_rb_guest_tmp_.data(), nw);
                                        }
                                    if (e.UsesLargeShadow()) {
                                        const uint8_t* entry_pool = ssbo_pool_.MappedBase() + e.host_off[0];
                                        e.EnsureLargeShadowRange(static_cast<uint64_t>(w0) * 4ull,
                                                                 (cw1 - w0) * 4u, entry_pool);
                                        uint32_t wi = w0;
                                        while (wi < cw1) {
                                            const uint32_t pidx = wi >> kSsboHashBlockShift;
                                            const uint32_t lw0 = wi & (kLargeSsboPageWords - 1u);
                                            const uint32_t rem_p = kLargeSsboPageWords - lw0;
                                            const uint32_t take = (cw1 - wi < rem_p) ? (cw1 - wi) : rem_p;
                                            auto* pg = e.large_shadow ? e.large_shadow->FindPage(pidx) : nullptr;
                                            if (pg && lw0 < pg->word_count) {
                                                const uint32_t n = (lw0 + take <= pg->word_count) ? take : (pg->word_count - lw0);
                                                const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                                std::memcpy(pg->shadow_words + lw0, src_p, static_cast<size_t>(n) * 4u);
                                                std::memcpy(pg->gpu_words + lw0, src_p, static_cast<size_t>(n) * 4u);
                                                for (uint32_t j = 0; j < n; ++j) {
                                                    const uint32_t gv = src_p[j];
                                                    pg->shadow_flags[lw0 + j] = static_cast<uint8_t>(
                                                        (pg->shadow_flags[lw0 + j] & ~(kSsboWordGpuWrote | kSsboWordForceDmaReadback |
                                                                                       kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                        (gv != 0u ? kSsboWordCpuWrote : kSsboWordCpuZeroReset));
                                                }
                                                pg->block_hash.valid = false;
                                            }
                                            wi += take;
                                        }
                                    } else if (!e.shadow_words.empty() && cw1 <= e.shadow_words.size()) {
                                        const uint32_t n = cw1 - w0;
                                        if (e.gpu_words.size() != e.shadow_words.size()) e.gpu_words = e.shadow_words;
                                        if (e.shadow_flags.size() < e.shadow_words.size()) e.shadow_flags.resize(e.shadow_words.size(), 0u);
                                        std::memcpy(e.shadow_words.data() + w0, dma_rb_guest_tmp_.data(), static_cast<size_t>(n) * 4u);
                                        std::memcpy(e.gpu_words.data() + w0, dma_rb_guest_tmp_.data(), static_cast<size_t>(n) * 4u);
                                        for (uint32_t j = 0; j < n; ++j) {
                                            const uint32_t wi = w0 + j;
                                            const uint32_t gv = dma_rb_guest_tmp_[j];
                                            e.shadow_flags[wi] = static_cast<uint8_t>(
                                                (e.shadow_flags[wi] & ~(kSsboWordGpuWrote | kSsboWordForceDmaReadback |
                                                                        kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                (gv != 0u ? kSsboWordCpuWrote : kSsboWordCpuZeroReset));
                                            const uint32_t blk = wi >> kSsboHashBlockShift;
                                            if (blk < e.block_hashes.size()) e.block_hashes[blk].valid = false;
                                        }
                                    }
                                }
                                }
                            }
                        }
                        continue;
                    }
                    e.last_gpu_write_cs_idx = UINT32_MAX;
                    MarkGwWrittenThisFrame(r.entry_idx, cur_frame32, gp.before_pass_index);
                    if (is_dma_rb && e.host_va[0] != 0 && e.size >= 4u &&
                        fastmem_base != nullptr && translate_va != nullptr) {
                        const uint64_t ov_lo = (dl > e.guest_va) ? dl : e.guest_va;
                        const uint64_t ov_hi = (dh < e.guest_va + e.size) ? dh : (e.guest_va + e.size);
                        const uint32_t w0 = static_cast<uint32_t>((ov_lo - e.guest_va) / 4ull);
                        const uint32_t w1 = static_cast<uint32_t>((ov_hi - e.guest_va) / 4ull);
                        if (e.UsesLargeShadow()) {
                            if (w1 > w0 && w1 <= e.size / 4u) {
                                const uint8_t* entry_pool = ssbo_pool_.MappedBase() + e.host_off[0];
                                e.EnsureLargeShadowRange(ov_lo - e.guest_va, static_cast<uint32_t>(ov_hi - ov_lo), entry_pool);
                                dma_rb_guest_tmp_.resize(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 dma_rb_guest_tmp_.data(), w1 - w0);
                                uint32_t wi = w0;
                                while (wi < w1) {
                                    const uint32_t pidx = wi >> kSsboHashBlockShift;
                                    const uint32_t lw0 = wi & (kLargeSsboPageWords - 1u);
                                    const uint32_t rem_p = kLargeSsboPageWords - lw0;
                                    const uint32_t take = (w1 - wi < rem_p) ? (w1 - wi) : rem_p;
                                    auto* pg = e.large_shadow ? e.large_shadow->FindPage(pidx) : nullptr;
                                    if (pg && lw0 < pg->word_count) {
                                        const uint32_t n = (lw0 + take <= pg->word_count) ? take : (pg->word_count - lw0);
                                        const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                        const size_t nbytes = static_cast<size_t>(n) * 4u;
                                        bool dirty_pg = (std::memcmp(pg->shadow_words + lw0, src_p, nbytes) != 0) ||
                                                        (std::memcmp(pg->gpu_words + lw0, src_p, nbytes) != 0);
                                        if (dirty_pg) {
                                            std::memcpy(pg->shadow_words + lw0, src_p, nbytes);
                                            std::memcpy(pg->gpu_words + lw0, src_p, nbytes);
                                        }
                                        for (uint32_t j = 0; j < n; ++j) {
                                            if ((pg->shadow_flags[lw0 + j] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                                pg->shadow_flags[lw0 + j] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                                dirty_pg = true;
                                            }
                                        }
                                        if (dirty_pg) pg->block_hash.valid = false;
                                    }
                                    wi += take;
                                }
                            }
                        } else if (e.size <= 524288u) {
                            const uint32_t nw = e.size / 4u;
                            const bool newly_seeded = (e.shadow_words.size() != nw);
                            if (newly_seeded) {
                                e.shadow_words.resize(nw);
                                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                                e.gpu_words = e.shadow_words;
                                e.shadow_flags.assign(nw, 0u);
                            } else if (e.gpu_words.size() != nw) {
                                e.gpu_words = e.shadow_words;
                            }
                            if (e.shadow_flags.size() < nw) e.shadow_flags.resize(nw, 0u);
                            if (w1 > w0 && w1 <= nw) {
                                dma_rb_guest_tmp_.resize(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 dma_rb_guest_tmp_.data(), w1 - w0);
                                uint32_t wi = w0;
                                while (wi < w1) {
                                    const uint32_t blk = wi >> kSsboHashBlockShift;
                                    const uint32_t blk_end = ((blk + 1u) << kSsboHashBlockShift);
                                    const uint32_t end_w = (w1 < blk_end) ? w1 : blk_end;
                                    const uint32_t n = end_w - wi;
                                    const uint32_t* src_p = dma_rb_guest_tmp_.data() + (wi - w0);
                                    const size_t nbytes = static_cast<size_t>(n) * 4u;
                                    bool dirty_blk = newly_seeded ||
                                                     (std::memcmp(e.shadow_words.data() + wi, src_p, nbytes) != 0) ||
                                                     (std::memcmp(e.gpu_words.data() + wi, src_p, nbytes) != 0);
                                    if (dirty_blk) {
                                        std::memcpy(e.shadow_words.data() + wi, src_p, nbytes);
                                        std::memcpy(e.gpu_words.data() + wi, src_p, nbytes);
                                    }
                                    for (uint32_t j = wi; j < end_w; ++j) {
                                        if ((e.shadow_flags[j] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                            e.shadow_flags[j] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                            dirty_blk = true;
                                        }
                                    }
                                    if (dirty_blk && blk < e.block_hashes.size()) {
                                        e.block_hashes[blk].valid = false;
                                    }
                                    wi = end_w;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ParallelRecorder::PrepareDrawReadbacks(ResolveFrameState& frame) {
    const auto& [fastmem_base, translate_va, user, translate_span] = frame.guest;
    auto& [passes, draws, draw_res, computes] = frame.packets;
    const size_t n = frame.n;
    const uint64_t cur_rt_frame = frame.cur_rt_frame;
    const uint32_t cur_frame32 = frame.cur_frame32;
    const auto* occ_queries = frame.occ_queries;
    const bool prof_tex = frame.prof_tex;

    // Enqueue only GPU-written SSBOs actually written on this frame into pending_ssbo_readback_[fslot].
    // Skip pure GPU->GPU transform-feedback buffers (xfb_only) from passive readback.
    {
        const uint64_t versions_begin = TexProfNowNs();
        const uint32_t fslot = cur_slot_ & 1u;
        slot_gen_[fslot] = next_slot_gen_++;
        pending_rb_map_epoch_[fslot] = static_cast<uint32_t>(cur_tlb_epoch_);
        pending_ssbo_readback_[fslot].clear();
        pending_ssbo_has_cpu_visible_[fslot] = false;
        pending_ssbo_has_prev_frame_read_[fslot] = false;
        pending_ssbo_has_dma_rb_[fslot] = false;
        slot_cpu_rb_first_cs_[fslot] = UINT32_MAX;
        slot_cpu_rb_last_cs_[fslot] = 0u;
        const bool trace_ssbo = sync_trace::Active();
        size_t prof_perm0 = 0, prof_perm3 = 0, prof_attr_nz = 0, prof_s80_nz = 0, prof_go = 0;
        size_t prof_rw_sf = 0, prof_rw_pf = 0, prof_rw_ar = 0, prof_rw_warm = 0, prof_rw_watch = 0, prof_rw_osc = 0;
        size_t prof_ng_init = 0, prof_ng_spor = 0, prof_ng_alias = 0, prof_ng_gt64k = 0, prof_ng_nocs = 0;
        size_t prof_lazy_skip = 0, prof_lazy_kb = 0;
        const bool use_read_watch = (read_watcher_ != nullptr && !read_watcher_->Overflowed());
        const bool allow_passive_ovl = passive_overlap_active_;
        if (read_watcher_ != nullptr) {
            watched_ssbo_scratch_.clear();
        }
        bool watch_overflow = false;
        auto arm_watch_subrange = [&](const PersistentSsboEntry& e, uint32_t gidx, uint32_t wf,
                                      uint64_t base_cpu, uint64_t base_contig) {
            // Wait until at least 1 completed GPU drain has measured the exact [gpu_dirty_min_off,
            // gpu_dirty_max_off) byte subrange actually modified by the GPU so CPU-only header
            // reads inside shared buffers never false-trigger same-frame deferral.
            if (e.gw_drain_count == 0u) return;
            const uint32_t g_min = __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED);
            const uint32_t g_max = __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED);
            if (g_min >= g_max || g_min >= e.size) {
                return; // GPU has not modified any byte of this SSBO on completed drains
            }
            const uint32_t lo_off = g_min;
            const uint32_t hi_off = (g_max < e.size) ? g_max : e.size;
            uint32_t armed_off = lo_off;
            while (armed_off < hi_off) {
                uint64_t seg_c = 0ull;
                uint64_t seg_cpu = 0ull;
                if (armed_off == 0u && base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                    seg_cpu = base_cpu;
                    seg_c = translate_span ? base_contig : (0x1000ull - (e.guest_va & 0xFFFull));
                } else if (armed_off < base_contig && base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                    seg_cpu = base_cpu + armed_off;
                    seg_c = base_contig - armed_off;
                } else if (translate_span) {
                    seg_cpu = translate_span(e.guest_va + armed_off, &seg_c, user);
                } else {
                    seg_cpu = translate_va(e.guest_va + armed_off, user);
                    seg_c = 0x1000ull - ((e.guest_va + armed_off) & 0xFFFull);
                }
                const uint32_t rem = hi_off - armed_off;
                const uint32_t take = (seg_c > 0ull && seg_c < rem) ? static_cast<uint32_t>(seg_c) : rem;
                if (seg_cpu >= 0x100000ull && seg_cpu < 0x4000000000ull && take > 0u) {
                    if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                        watched_ssbo_scratch_.push_back(
                            {seg_cpu, seg_cpu + take, e.guest_va, gidx, wf, armed_off, 0u});
                    } else {
                        watch_overflow = true;
                    }
                }
                armed_off += (take > 0u) ? take : 0x1000u;
            }
        };
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            if (!worker_written_gw_[w].empty()) {
                frame_written_gw_indices_.insert(frame_written_gw_indices_.end(),
                                                 worker_written_gw_[w].begin(),
                                                 worker_written_gw_[w].end());
                worker_written_gw_[w].clear();
            }
        }
        const size_t n_fw_gw = frame_written_gw_indices_.size();
        const size_t n_ssbo_ent = ssbo_entries_.size();
        const bool rw_has_obs = (read_watcher_ != nullptr &&
                                 (read_watcher_->ObservedOverflowed() || read_watcher_->ObservedCount() != 0u));
        for (size_t fi = 0u; fi < n_fw_gw; ++fi) {
            if (fi + 8u < n_fw_gw) {
                const uint32_t pgidx = frame_written_gw_indices_[fi + 8u];
                if (pgidx < n_ssbo_ent) {
                    const auto& pe = ssbo_entries_[pgidx];
                    const char* ptr = reinterpret_cast<const char*>(&pe);
                    __builtin_prefetch(ptr, 1, 1);
                    __builtin_prefetch(ptr + 64, 0, 1);
                    __builtin_prefetch(ptr + 128, 0, 1);
                    if (pe.cached_vidx != UINT32_MAX) {
                        __builtin_prefetch(mem_versions_.Entry(pe.cached_vidx), 1, 1);
                    }
                }
            }
            const uint32_t gidx = frame_written_gw_indices_[fi];
            if (gidx >= n_ssbo_ent) continue;
            auto& e = ssbo_entries_[gidx];
            if (e.last_prep_visit_frame == cur_frame32) continue;
            e.last_prep_visit_frame = cur_frame32;
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            const uint32_t last_gw_f = __atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED);
            if (last_gw_f != cur_frame32) continue;
            const bool writer_epoch_changed = cur_tlb_epoch_ != e.cached_meta_epoch;
            const uint32_t cur_map_ep = static_cast<uint32_t>(cur_tlb_epoch_);
            uint32_t vidx = e.cached_vidx;
            GpuMapMeta meta{};
            uint64_t cpu_va = 0ull;
            uint64_t span_contig = 0ull;
            bool noncontig = false;
            if (cur_tlb_epoch_ != 0ull && e.cached_meta_epoch == cur_tlb_epoch_) {
                meta = e.cached_map_meta;
            } else {
                if (query_map_meta_fn_ != nullptr) {
                    (void)query_map_meta_fn_(e.guest_va, &meta, query_map_meta_user_);
                }
                if (cur_tlb_epoch_ != 0ull) {
                    e.cached_map_meta = meta;
                    e.cached_meta_epoch = cur_tlb_epoch_;
                }
            }
            if (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_) {
                cpu_va = e.cached_cpu_va;
                span_contig = e.cached_contig;
            } else {
                cpu_va = translate_span ? translate_span(e.guest_va, &span_contig, user)
                                        : translate_va(e.guest_va, user);
                if (cur_tlb_epoch_ != 0ull) {
                    e.cached_cpu_va = cpu_va;
                    e.cached_contig = span_contig;
                    e.cached_tlb_epoch = cur_tlb_epoch_;
                }
            }
            auto& writer = e.writer_map;
            if (!cur_tlb_epoch_) {
                writer.bytes = 0u;
            } else if (writer_epoch_changed || writer.bytes != e.size) {
                auto describe = [&](uint32_t bytes) {
                    return DescribeSsboWriter(e.guest_va, bytes, cpu_va, span_contig,
                        [&](uint64_t va, uint64_t* n) {
                            return translate_span ? translate_span(va, n, user) : translate_va(va, user);
                        });
                };
                const auto incoming = describe(e.size);
                // A newer submission must not extend an old slot's ownership
                // to a replacement mapping. Growth by itself is not a remap.
                if (writer_epoch_changed && writer.bytes &&
                    (writer.bytes == e.size ? incoming : describe(writer.bytes)) != writer) {
                    e.writer_slots = 0u;
                }
                writer = incoming;
            }
            e.QueueDeferredMap(fslot);
            if ((cur_frame32 & 31u) == 0u && cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull && e.size > 0u) {
                const uint64_t mark_sz = (span_contig > 0ull && span_contig < e.size) ? span_contig : e.size;
                platform::MarkGuestGpuActiveRange(cpu_va, static_cast<size_t>(mark_sz));
            }
            const bool horizon_gpu_only = (meta.valid && (meta.cpu_perm == 0u || meta.gpu_only_region != 0u));
            bool same_frame_read = false;
            if (__builtin_expect(rw_has_obs, 0)) {
                e.cpu_read_tier |= read_watcher_->GetTierAndRecent(e.guest_va, cur_frame32, 60u, &same_frame_read);
            }
            const bool prev_frame_read = (e.cpu_read_tier & SsboReadWatcher::kTierPrevFrame) != 0u;
            const bool is_dma_copy_rb =
                (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame == cur_frame32);
            if (e.xfb_only && !is_dma_copy_rb &&
                (horizon_gpu_only || (e.size > 65536u && !prev_frame_read && !same_frame_read))) {
                continue;
            }
            const uint32_t rb_df = (e.last_rb_enqueued_frame != 0u && cur_frame32 > e.last_rb_enqueued_frame)
                                       ? (cur_frame32 - e.last_rb_enqueued_frame) : 0u;
            const bool is_every_frame = (rb_df == 1u);
            const bool is_periodic_ring = (rb_df >= 1u && rb_df <= 4u && e.size <= 16384u);
            const bool need_strict_sync =
                e.feedback_osc_locked || (same_frame_read && (!allow_passive_ovl || !is_every_frame));
            // One-shot and first-probe CPU-accessible SSBOs (including large NVN2 pools holding
            // compact GPU->CPU query headers such as BVH compacted sizes) have not yet completed a
            // GPU drain or read-watch probe (gw_drain_count <= 1). Keep them strictly synchronized
            // for their first 2 drains so CPU reads never observe stale zeroes before vkQueueSubmit,
            // and arm SsboReadWatcher on compact GPU-mutated subranges even inside large pools.
            const bool initial_warmup = (e.gw_drain_count <= 1u);
            const bool sporadic_compact =
                (!allow_passive_ovl && (e.gw_drain_count <= 2u || rb_df > 4u)) ||
                (allow_passive_ovl && ((e.gw_drain_count <= 2u && (e.size <= 65536u || e.cpu_read_tier != 0u)) ||
                                       (!steady_rendering_ && rb_df > 30u && e.size <= 65536u) ||
                                       (rb_df > 4u && e.cpu_read_tier != 0u)));
            const bool warmup_probe_write = ShouldWarmupProbeWrite(WarmupProbeState{
                .horizon_gpu_only = horizon_gpu_only,
                .allow_passive_ovl = allow_passive_ovl,
                .use_read_watch = use_read_watch,
                .steady_rendering = steady_rendering_,
                .has_compute_writer = (e.last_gpu_write_cs_idx != UINT32_MAX),
                .feedback_osc_locked = e.feedback_osc_locked,
                .tex_alias_sync = e.tex_alias_sync,
                .is_dma_copy_rb = is_dma_copy_rb,
                .cpu_read_tier = e.cpu_read_tier,
                .gw_drain_count = e.gw_drain_count,
                .size = e.size,
                .rb_df = rb_df,
                .valid_cpu_va = (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull),
            });
            const bool need_dirty_bounds = (use_read_watch || trace_ssbo);
            const uint32_t g_min_w = need_dirty_bounds ? __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED) : 0u;
            const uint32_t g_max_w = need_dirty_bounds ? __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED) : 0u;
            const bool compact_dirty_subrange =
                need_dirty_bounds && (e.gw_drain_count >= 1u && g_min_w < g_max_w && g_max_w <= e.size &&
                                      (g_max_w - g_min_w) <= 524288u);
            const bool watchable_size = (e.size <= 65536u) || compact_dirty_subrange;
            VisibilityClass vis = VisibilityClass::CpuReadCandidate;
            if (horizon_gpu_only) {
                vis = VisibilityClass::GpuOnly;
            } else if (is_dma_copy_rb) {
                vis = VisibilityClass::CpuVisibleStrict;
            } else if (use_read_watch && watchable_size && cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                if (!allow_passive_ovl || is_every_frame || is_periodic_ring || warmup_probe_write || compact_dirty_subrange) {
                    arm_watch_subrange(e, gidx, cur_frame32, cpu_va, span_contig);
                }
                vis = (need_strict_sync || warmup_probe_write || (!allow_passive_ovl && watch_overflow))
                          ? VisibilityClass::CpuVisibleStrict
                          : VisibilityClass::GpuOnly;
            } else if (need_strict_sync || warmup_probe_write) {
                vis = VisibilityClass::CpuVisibleStrict;
            } else if (e.size > 65536u || allow_passive_ovl) {
                vis = VisibilityClass::GpuOnly;
            }
            VisibilityClass eff_vis = vis;
            if (!trace_ssbo && cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_ &&
                e.cached_meta_epoch == cur_tlb_epoch_ &&
                mem_versions_.MatchesFast(vidx, e.guest_va, e.size, e.host_off[0], e.pool_sz, cur_map_ep)) {
                mem_versions_.SetVisibilityFast(vidx, vis);
                (void)mem_versions_.TouchGpuWriterReaderFast(vidx, cur_rt_frame, 1u, fslot, slot_gen_[fslot], &eff_vis);
            } else {
                noncontig = (cpu_va != 0ull && translate_span != nullptr && span_contig < e.size);
                const uint32_t phys_contig =
                    (noncontig && span_contig > 0ull && span_contig < e.size)
                        ? static_cast<uint32_t>(span_contig)
                        : e.size;
                const BackingKey bkey{cpu_va, cur_map_ep, phys_contig, noncontig};
                vidx = mem_versions_.RegisterOrUpdate(
                    e.guest_va, e.size, bkey, e.host_off[0], e.pool_sz, vis, meta, gidx);
                e.cached_vidx = vidx;
                if (vidx != UINT32_MAX) {
                    mem_versions_.MarkGpuWriter(vidx, cur_rt_frame, 1u);
                    mem_versions_.MarkGpuReader(vidx, fslot, slot_gen_[fslot]);
                    if (const auto* ve = mem_versions_.Entry(vidx)) eff_vis = ve->vis_class;
                } else {
                    ++storage_timing_.untracked_writes;
                }
            }
            if (prof_tex) {
                if (meta.valid && meta.cpu_perm == 0u) ++prof_perm0;
                else ++prof_perm3;
                if (meta.cpu_attr != 0u) ++prof_attr_nz;
                if (meta.svc80_attr != 0u) ++prof_s80_nz;
                if (eff_vis == VisibilityClass::GpuOnly) {
                    ++prof_go;
                } else if (!horizon_gpu_only) {
                    if (warmup_probe_write && initial_warmup) ++prof_ng_init;
                    else if (warmup_probe_write && sporadic_compact) ++prof_ng_spor;
                    else if (vis == VisibilityClass::GpuOnly) ++prof_ng_alias;
                    if (e.size > 65536u || e.UsesLargeShadow()) ++prof_ng_gt64k;
                    if (e.last_gpu_write_cs_idx == UINT32_MAX) ++prof_ng_nocs;
                }
                if (e.feedback_osc_locked) ++prof_rw_osc;
                if (same_frame_read) ++prof_rw_sf;
                else if (prev_frame_read) ++prof_rw_pf;
                else if ((e.cpu_read_tier & SsboReadWatcher::kTierAsyncRing) != 0u) ++prof_rw_ar;
                else if (e.gw_drain_count == 0u && e.size <= 65536u) ++prof_rw_warm;
            }
            e.cpu_no_access = horizon_gpu_only;
            e.last_eff_vis_cpu_visible = (!horizon_gpu_only && eff_vis != VisibilityClass::GpuOnly);
            if (horizon_gpu_only) {
                continue;
            }
            if (e.UsesLargeShadow()) {
                e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
            } else if (e.shadow_words.empty()) {
                const uint32_t nw = e.size / 4u;
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else if (e.gpu_words.size() != e.shadow_words.size()) {
                e.gpu_words = e.shadow_words;
            }
            if (e.last_rb_enqueued_frame != cur_frame32) {
                e.prev_rb_enqueued_frame = e.last_rb_enqueued_frame;
                e.last_rb_enqueued_frame = cur_frame32;
            }
            if (prev_frame_read) {
                pending_ssbo_has_prev_frame_read_[fslot] = true;
            }
            if (is_dma_copy_rb && !horizon_gpu_only) {
                e.dma_rb_pending_slots |= static_cast<uint8_t>(1u << fslot);
                pending_ssbo_has_dma_rb_[fslot] = true;
            }
            if (eff_vis != VisibilityClass::GpuOnly) {
                pending_ssbo_has_cpu_visible_[fslot] = true;
                if (e.size <= 65536u || need_strict_sync || warmup_probe_write) {
                    if (e.last_gpu_write_cs_idx != UINT32_MAX) {
                        const uint32_t first_cs = (e.first_gpu_write_cs_idx != UINT32_MAX)
                                                      ? e.first_gpu_write_cs_idx
                                                      : e.last_gpu_write_cs_idx;
                        if (first_cs < slot_cpu_rb_first_cs_[fslot]) {
                            slot_cpu_rb_first_cs_[fslot] = first_cs;
                        }
                        if (e.last_gpu_write_cs_idx > slot_cpu_rb_last_cs_[fslot]) {
                            slot_cpu_rb_last_cs_[fslot] = e.last_gpu_write_cs_idx;
                        }
                    } else {
                        if (need_strict_sync || warmup_probe_write) {
                            slot_cpu_rb_first_cs_[fslot] = 0u;
                        }
                        slot_cpu_rb_last_cs_[fslot] = UINT32_MAX;
                    }
                }
            }
            if (trace_ssbo) {
                const bool cpu_dirty = (cpu_va != 0ull && IsCpuDirtyPageRange(cpu_va, e.size));
                const uint8_t flags_b = static_cast<uint8_t>(
                    (e.xfb_only ? 1u : 0u) |
                    (e.UsesLargeShadow() ? 2u : 0u) |
                    (cpu_dirty ? 4u : 0u) |
                    (meta.valid ? 8u : 0u) |
                    (noncontig ? 16u : 0u));
                const uint8_t state_b = static_cast<uint8_t>(
                    (e.prev_rb_enqueued_frame + 1u == cur_frame32 ? 1u : 0u) |
                    (e.last_used_frame < cur_frame32 ? 2u : 0u));
                sync_trace::Record(
                    sync_trace::Kind::SsboAudit, cur_rt_frame, e.guest_va, gidx,
                    static_cast<uint32_t>(slot_gen_[fslot]), fslot,
                    sync_trace::PackSpScope(meta.nvmap_kind, flags_b, state_b, static_cast<uint8_t>(eff_vis)),
                    e.size >> 10u, meta.alloc_flags, meta.map_flags, meta.heap_mask);
                if (e.last_eff_vis_cpu_visible) {
                    const auto* version = mem_versions_.Entry(vidx);
                    const uint8_t reasons = static_cast<uint8_t>(
                        (warmup_probe_write ? 1u : 0u) | (need_strict_sync ? 2u : 0u) |
                        (e.feedback_osc_locked ? 4u : 0u) | (watch_overflow ? 8u : 0u) |
                        (prev_frame_read ? 16u : 0u) | (same_frame_read ? 32u : 0u) |
                        (allow_passive_ovl ? 64u : 0u) | (version && (version->flags & kVerAliased) ? 128u : 0u));
                    sync_trace::Record(
                        sync_trace::Kind::SsboProducer, cur_rt_frame, e.guest_va, gidx,
                        static_cast<uint32_t>(slot_gen_[fslot]), fslot,
                        sync_trace::PackSpScope(static_cast<uint8_t>(vis), flags_b, reasons,
                                                static_cast<uint8_t>(eff_vis)),
                        e.first_gpu_write_cs_idx, e.last_gpu_write_cs_idx, g_min_w, g_max_w);
                }
            }
            // Clear orphaned or expired tex_alias_sync flags (e.g. inherited from an SSBO merge
            // where tex_alias_last_frame / [lo_off, hi_off) were not carried over or are >60 frames old).
            if (e.tex_alias_sync &&
                ((e.tex_alias_last_frame == 0u && e.tex_alias_hi_off <= e.tex_alias_lo_off) ||
                 (e.tex_alias_last_frame != 0u && cur_frame32 > e.tex_alias_last_frame + 60u))) {
                e.tex_alias_sync = false;
                e.tex_alias_lo_off = UINT32_MAX;
                e.tex_alias_hi_off = 0u;
            }
            if (IsLazyGpuOnlyReadbackEligible(HasActiveReadWatcher(), allow_passive_ovl,
                                              capture_reads_ != nullptr,
                                              frame_hot_cfg_.sync_mode, frame_hot_cfg_.readback_preempt,
                                              e, cur_frame32)) {
                __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                if (e.gw_drain_count < 1000u) ++e.gw_drain_count;
                if (prof_tex) {
                    ++prof_lazy_skip;
                    prof_lazy_kb += static_cast<size_t>(e.size) >> 10u;
                }
                continue;
            }
            __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
            e.rb_from_deferred = 0u;
            pending_ssbo_readback_[fslot].push_back(gidx);
        }
        // Auto-flush any GPU-only deferred SSBO that has gone dormant (>60 frames since last GPU write)
        // so one-shot / unloaded buffers sync back to Guest RAM well before eviction.
        if (!gpu_written_ssbo_indices_.empty() && (cur_frame32 & 15u) == 0u) {
            for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                if (gidx >= ssbo_entries_.size()) continue;
                auto& e = ssbo_entries_[gidx];
                if (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u &&
                    e.last_gpu_write_frame != 0u &&
                    e.last_gpu_write_frame + 60u < cur_frame32 &&
                    e.last_prep_visit_frame != cur_frame32) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
                    e.rb_from_deferred = 1u;
                    e.QueueDeferredMap(fslot);
                    pending_ssbo_readback_[fslot].push_back(gidx);
                }
            }
        }
        if (use_read_watch && !allow_passive_ovl) {
            for (uint32_t d = 1u; d <= 4u; ++d) {
                for (const uint32_t gidx : recent_written_gw_ring_[(cur_frame32 - d) & 3u]) {
                    if (gidx >= ssbo_entries_.size()) continue;
                    auto& e = ssbo_entries_[gidx];
                    if (e.last_prep_visit_frame == cur_frame32) continue;
                    e.last_prep_visit_frame = cur_frame32;
                    if (!e.gpu_written || e.xfb_only || e.host_va[0] == 0 || e.size < 4u || e.size > 65536u ||
                        e.cpu_no_access || (e.cpu_read_tier & SsboReadWatcher::kTierSameFrame) != 0u) {
                        continue;
                    }
                    const uint32_t last_gw_f = __atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED);
                    if (last_gw_f == cur_frame32 || last_gw_f == 0u || last_gw_f + 4u < cur_frame32) continue;
                    e.cpu_read_tier |= read_watcher_->GetObservedTier(e.guest_va);
                    if ((e.cpu_read_tier & SsboReadWatcher::kTierSameFrame) != 0u) continue;
                    uint64_t r_contig = 0ull;
                    uint64_t r_cpu = 0ull;
                    if (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch == cur_tlb_epoch_) {
                        r_cpu = e.cached_cpu_va;
                        r_contig = e.cached_contig;
                    } else {
                        r_cpu = translate_span ? translate_span(e.guest_va, &r_contig, user)
                                               : translate_va(e.guest_va, user);
                    }
                    if (r_cpu >= 0x100000ull && r_cpu < 0x4000000000ull) {
                        arm_watch_subrange(e, gidx, last_gw_f, r_cpu, r_contig);
                    }
                }
            }
        }
        // Classify pitch-linear color RTs (pass.rt_linear_mask != 0) via QueryMapMeta + SsboReadWatcher
        // just like GPU-written SSBOs:
        // - GPU-only regions (cpu_perm == 0 / gpu_only_region) never force a whole-slot DMA stall.
        // - Compact CPU-mapped linear RTs (<= 64 KiB, e.g. 64x1 LUT/histogram buffers) are hardware-watched
        //   by SsboReadWatcher across 4 frames: zero same-frame stall unless the guest CPU actually reads
        //   them in-flight (kTierSameFrame) or read-watch is unavailable/overflowed; kTierPrevFrame syncs
        //   prev_slot cleanly at Snapshot. Large linear RTs (> 64 KiB) stay conservatively synchronous.
        {
            auto& cur_lin_ring = recent_lin_rts_[cur_frame32 & 3u];
            cur_lin_ring.clear();
            auto arm_lin_rt_watch = [&](uint64_t rt_va, uint32_t rt_bytes, uint32_t wf) {
                uint32_t off = 0u;
                while (off < rt_bytes) {
                    uint64_t seg_c = 0ull;
                    const uint64_t seg_cpu = translate_span
                                                 ? translate_span(rt_va + off, &seg_c, user)
                                                 : translate_va(rt_va + off, user);
                    if (!translate_span) seg_c = 0x1000ull - ((rt_va + off) & 0xFFFull);
                    const uint32_t rem = rt_bytes - off;
                    const uint32_t take = (seg_c > 0ull && seg_c < rem) ? static_cast<uint32_t>(seg_c) : rem;
                    if (seg_cpu >= 0x100000ull && seg_cpu < 0x4000000000ull && take > 0u) {
                        if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                            watched_ssbo_scratch_.push_back(
                                {seg_cpu, seg_cpu + take, rt_va, UINT32_MAX, wf, off, 0u});
                        } else {
                            watch_overflow = true;
                            slot_has_gw_dma_rb_[fslot] = true;
                        }
                    }
                    off += (take > 0u) ? take : 0x1000u;
                }
            };
            for (const auto& p : passes) {
                if (p.rt_linear_mask == 0u || p.rt_count == 0u) continue;
                const uint32_t rc = std::min<uint32_t>(p.rt_count, 8u);
                for (uint32_t r = 0u; r < rc; ++r) {
                    if (((p.rt_linear_mask >> r) & 1u) == 0u) continue;
                    const uint64_t rt_va = (r == 0u && p.rt_vas[0] == 0ull) ? p.rt_va : p.rt_vas[r];
                    if (rt_va < 0x100000ull) continue;
                    GpuMapMeta lmeta{};
                    if (query_map_meta_fn_ != nullptr &&
                        query_map_meta_fn_(rt_va, &lmeta, query_map_meta_user_) &&
                        lmeta.valid && (lmeta.cpu_perm == 0u || lmeta.gpu_only_region != 0u)) {
                        continue;
                    }
                    const VkFormat rfmt = ResolvePassRtFormat(p, r, false);
                    const uint32_t bpp = VkFormatTexelBpp(rfmt);
                    const uint32_t row_b = (p.width > 0u && bpp > 0u) ? (p.width * bpp) : 64u;
                    const uint32_t eff_p = (p.rt_linear_pitch >= row_b &&
                                            (r == 0u || p.rt_fmts[r] == p.rt_fmts[0]))
                                               ? static_cast<uint32_t>(p.rt_linear_pitch)
                                               : row_b;
                    const uint64_t rt_bytes = static_cast<uint64_t>(eff_p) * std::max<uint32_t>(p.height, 1u);
                    if (!use_read_watch) {
                        if (!allow_passive_ovl) {
                            slot_has_gw_dma_rb_[fslot] = true;
                        }
                        continue;
                    }
                    if (rt_bytes == 0ull || rt_bytes > 65536ull) {
                        slot_has_gw_dma_rb_[fslot] = true;
                        continue;
                    }
                    bool sf_recent = false;
                    const uint8_t tier = read_watcher_->GetTierAndRecent(rt_va, cur_frame32, 60u, &sf_recent);
                    if (sf_recent) {
                        slot_has_gw_dma_rb_[fslot] = true;
                    } else if ((tier & SsboReadWatcher::kTierPrevFrame) != 0u) {
                        pending_ssbo_has_prev_frame_read_[fslot] = true;
                    }
                    const uint32_t bytes32 = static_cast<uint32_t>(rt_bytes);
                    bool dup = false;
                    for (auto& existing : cur_lin_ring) {
                        if (existing.rt_va == rt_va) {
                            if (bytes32 > existing.bytes) existing.bytes = bytes32;
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && cur_lin_ring.size() < 64u) {
                        cur_lin_ring.push_back({rt_va, bytes32, cur_frame32});
                    }
                }
            }
            if (use_read_watch) {
                for (const auto& lr : cur_lin_ring) {
                    arm_lin_rt_watch(lr.rt_va, lr.bytes, lr.write_frame);
                }
                for (uint32_t back = 1u; back <= 3u; ++back) {
                    const auto& prev_ring = recent_lin_rts_[(cur_frame32 - back) & 3u];
                    for (const auto& lr : prev_ring) {
                        if (lr.write_frame == 0u || lr.write_frame == cur_frame32 ||
                            lr.write_frame + 4u < cur_frame32) {
                            continue;
                        }
                        bool rewritten = false;
                        for (const auto& cur_lr : cur_lin_ring) {
                            if (cur_lr.rt_va == lr.rt_va) { rewritten = true; break; }
                        }
                        if (!rewritten) {
                            arm_lin_rt_watch(lr.rt_va, lr.bytes, lr.write_frame);
                        }
                    }
                }
            }
        }
        // Read-watched occlusion queries: mirror recent_lin_rts_ so non-same-frame-CPU-read
        // occlusion queries unlock full CPU/GPU overlap without regressing same-frame foliage culling.
        slot_has_same_frame_occ_[fslot] = false;
        slot_has_prev_frame_occ_[fslot] = false;
        {
            auto& cur_occ_ring = recent_occ_vas_[cur_frame32 & 3u];
            cur_occ_ring.clear();
            auto arm_occ_watch = [&](uint64_t gva, uint32_t wframe) {
                uint64_t contig = 0ull;
                const uint64_t cva = translate_span
                                         ? translate_span(gva, &contig, user)
                                         : (contig = 0x1000ull - (gva & 0xFFFull), translate_va(gva, user));
                if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0ull) return;
                const uint64_t take = (contig < 16ull) ? contig : 16ull;
                if (watched_ssbo_scratch_.size() < SsboReadWatcher::kMaxWatched) {
                    watched_ssbo_scratch_.push_back({cva, cva + take, gva, UINT32_MAX, wframe, 0u, 0u});
                } else {
                    watch_overflow = true;
                    slot_has_same_frame_occ_[fslot] = true;
                }
            };
            if (occ_queries != nullptr && !occ_queries->empty()) {
                if (!use_read_watch) {
                    if (allow_passive_ovl) {
                        slot_has_prev_frame_occ_[fslot] = true;
                    } else {
                        slot_has_same_frame_occ_[fslot] = true;
                    }
                } else {
                    for (const auto& oq : *occ_queries) {
                        const uint64_t ova = oq.guest_va;
                        if (ova < 0x100000ull) continue;
                        bool sf_recent = false;
                        const uint8_t tier = read_watcher_->GetTierAndRecent(ova, cur_frame32, 60u, &sf_recent);
                        bool was_warmed = false;
                        const uint64_t opage = ova & ~0xFFFull;
                        for (uint32_t back = 1u; back <= 3u && !was_warmed; ++back) {
                            const auto& pr = recent_occ_vas_[(cur_frame32 - back) & 3u];
                            for (const auto& prev_o : pr) {
                                if (prev_o.write_frame != 0u && prev_o.write_frame != cur_frame32 &&
                                    prev_o.write_frame + 4u >= cur_frame32 &&
                                    (prev_o.query_va == ova || (prev_o.query_va & ~0xFFFull) == opage)) {
                                    was_warmed = true;
                                    break;
                                }
                            }
                        }
                        if (sf_recent || !was_warmed) {
                            slot_has_same_frame_occ_[fslot] = true;
                        } else if ((tier & SsboReadWatcher::kTierPrevFrame) != 0u) {
                            slot_has_prev_frame_occ_[fslot] = true;
                        }
                        bool dup = false;
                        for (const auto& ex : cur_occ_ring) {
                            if (ex.query_va == ova) { dup = true; break; }
                        }
                        if (!dup && cur_occ_ring.size() < 64u) {
                            cur_occ_ring.push_back({ova, cur_frame32});
                        }
                    }
                    for (const auto& ow : cur_occ_ring) {
                        arm_occ_watch(ow.query_va, ow.write_frame);
                    }
                }
            }
            if (use_read_watch) {
                for (uint32_t back = 1u; back <= 3u; ++back) {
                    const auto& pr = recent_occ_vas_[(cur_frame32 - back) & 3u];
                    for (const auto& ow : pr) {
                        if (ow.write_frame == 0u || ow.write_frame == cur_frame32 ||
                            ow.write_frame + 4u < cur_frame32) {
                            continue;
                        }
                        bool rewritten = false;
                        for (const auto& cur_o : cur_occ_ring) {
                            if (cur_o.query_va == ow.query_va) { rewritten = true; break; }
                        }
                        if (!rewritten) {
                            arm_occ_watch(ow.query_va, ow.write_frame);
                        }
                    }
                }
            }
        }
        if (read_watcher_ != nullptr) {
            read_watcher_->Publish(watched_ssbo_scratch_.data(), watched_ssbo_scratch_.size(),
                                   watch_overflow, cur_frame32);
            prof_rw_watch = watched_ssbo_scratch_.size();
        }
        storage_timing_.versions_ns = TexProfNowNs() - versions_begin;
        storage_timing_.version_writes = pending_ssbo_readback_[fslot].size();
        // The guest may reuse these bytes immediately after the wake. Snapshot
        // unresolved skips now. A later GPU alias can still supersede the copy.
        if (fastmem_base != nullptr) {
#ifndef MARIACHII_PUBLIC_BUILD
            uint32_t fb_uploads = 0u;
#endif
            skipped_vbs_.SnapshotMissing(n, draw_res.data(), [&](size_t di, uint32_t s) {
                const auto& d = draws[di];
                if (d.pipeline_id == 0u) return;
                auto& dr = draw_res[di];
                const auto& st_fb = dr.State();
                const bool is_inst = ((st_fb.vb_instanced_mask & (1u << s)) != 0u);
                const uint32_t stride = st_fb.vb_stride[s];
                const uint64_t bias_elems = (!is_inst && dr.vb_vertex_bias > 0) ? static_cast<uint64_t>(dr.vb_vertex_bias) : 0ull;
                const uint64_t vgva = dr.vb_gpu_va[s] + bias_elems * stride;
                if (vgva < 0x100000ull) return;
                const uint32_t vblim = dr.has_vb_limits ? dr.vb_limit_bytes[s] : 0u;
                const uint64_t zero_b = (stride == 0u)
                                            ? tegra::ZeroStrideStreamBytes(st_fb.vtx_attrib_regs, s, kMaxVtxAttribs)
                                            : 0ull;
                const uint64_t mv = dr.indexed && dr.indexed_mv != 0u
                                        ? dr.indexed_mv
                                        : static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
                uint64_t vbytes = ComputeStreamUploadBytes(
                    stride, is_inst, st_fb.vb_divisor[s],
                    d.first_instance, d.instance_count, mv, bias_elems,
                    d.vertex_count, dr.indirect_gpu_va != 0ull, vblim, zero_b);
                if (vbytes == 0ull) return;
                if (vbytes > 33554432ull) vbytes = 33554432ull;
                void* dst_p = nullptr;
                uint64_t hva = 0ull;
                if (!vtx_ring_.Allocate(static_cast<size_t>(vbytes), (vbytes >= 4096u) ? 64u : 16u, &dst_p, &hva)) {
                    dr.host_vb_off[s] = UINT64_MAX - 1ull;
                    return;
                }
                ReadGuestBytesSpanZeroGaps(
                    fastmem_base, vgva, dst_p, static_cast<size_t>(vbytes),
                    [&](uint64_t g, uint64_t* cg) {
                        if (translate_span) return translate_span(g, cg, user);
                        if (cg) *cg = 0x1000ull - (g & 0xFFFull);
                        return translate_va(g, user);
                    });
                const uint64_t off = hva - vtx_ring_.GpuBase();
                vtx_ring_.FlushCpuRange(static_cast<size_t>(off), static_cast<size_t>(vbytes));
                dr.host_vb_off[s] = off;
#ifndef MARIACHII_PUBLIC_BUILD
                ++fb_uploads;
#endif
            });
#ifndef MARIACHII_PUBLIC_BUILD
            static uint32_t s_gw_vb_fb_logs = 0u;
            if (fb_uploads > 0u && s_gw_vb_fb_logs < 8u) {
                ++s_gw_vb_fb_logs;
                platform::Log("gpu_rec: GW-VB skip safety-net uploaded %u streams to vtx_ring", fb_uploads);
            }
#endif
        }
        if (prof_tex) frame.stats.t_prep_real_end = TexProfNowNs();
        if (prof_tex && translate_span) {
            std::vector<uint64_t> pages;
            size_t total = 0, partial = 0, inactive = 0, repeated = 0;
            for (const auto idx : pending_ssbo_readback_[fslot]) {
                const auto& e = ssbo_entries_[idx];
                auto include = [&](uint32_t offset, uint32_t bytes) {
                    uint64_t span = 0;
                    const auto va = translate_span(e.guest_va + offset, &span, user);
                    if (!va || span < bytes) ++partial;
                    if (!va || !bytes) return;
                    total += bytes;
                    for (uint64_t p = va >> 14; p <= ((va + bytes - 1) >> 14); ++p) pages.push_back(p);
                };
                if (e.UsesLargeShadow()) {
                    if (e.large_shadow) {
                        for (const auto& pg : e.large_shadow->pages) {
                            if (pg) include(pg->page_idx << kLargeSsboPageShift, pg->word_count * 4u);
                        }
                    }
                } else include(0, e.size);
                if (e.last_used_frame < cur_frame32) ++inactive;
                if (e.prev_rb_enqueued_frame + 1u == cur_frame32) ++repeated;
            }
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            size_t runs = 0, dirty = 0, units = 0, uruns = 0, udirty = 0;
            uint64_t prev = UINT64_MAX;
            for (const uint64_t p : pages) {
                if (p != prev + 1u) ++runs;
                if (IsCpuDirtyPageRange(p << 14, 16384)) ++dirty;
                if ((p >> 2) != (prev >> 2)) {
                    ++units;
                    if ((p >> 2) != (prev >> 2) + 1u) ++uruns;
                    if (IsCpuDirtyPageRange((p >> 2) << 16, 65536)) ++udirty;
                }
                prev = p;
            }
            platform::Log("PROF_LIVE_WRITES: buffers=%zu kb=%zu discontinuous=%zu inactive=%zu repeated=%zu "
                          "pages=%zu runs=%zu cpu=%zu units=%zu runs=%zu cpu=%zu aliases=%zu "
                          "meta=(perm0=%zu perm3=%zu attr=%zu s80=%zu go=%zu) rw=(sf=%zu pf=%zu ar=%zu warm=%zu watch=%zu ovf=%d osc=%zu ovl=%d ema=%.1f) "
                          "ng=(init=%zu spor=%zu alias=%zu gt64k=%zu nocs=%zu cut_cs=%u) lazy=(%zu/%zuKB)",
                          pending_ssbo_readback_[fslot].size(), total >> 10, partial, inactive, repeated,
                          pages.size(), runs, dirty, units, uruns, udirty, frame_hw_aliases_.size(),
                          prof_perm0, prof_perm3, prof_attr_nz, prof_s80_nz, prof_go,
                          prof_rw_sf, prof_rw_pf, prof_rw_ar, prof_rw_warm, prof_rw_watch,
                          (read_watcher_ != nullptr && read_watcher_->Overflowed()) ? 1 : 0,
                          prof_rw_osc, allow_passive_ovl ? 1 : 0, ema_cpu_prod_ms_,
                          prof_ng_init, prof_ng_spor, prof_ng_alias, prof_ng_gt64k, prof_ng_nocs,
                          slot_cpu_rb_last_cs_[fslot], prof_lazy_skip, prof_lazy_kb);
        }
    }
}

} // namespace mariachii::gpu

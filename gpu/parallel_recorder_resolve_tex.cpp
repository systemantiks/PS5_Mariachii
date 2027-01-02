// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_resolve_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/descriptor_plan.h"
#include "platform/hot_loader.h"
#include "gpu/guest_span_read.h"
#include "gpu/pending_views.h"
#include "gpu/resolve_ranges.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

using namespace resolve_internal;

void ParallelRecorder::ResolveSerialBindings(ResolveFrameState& frame) {
    const auto& [fastmem_base, translate_va, user, translate_span] = frame.guest;
    auto& [passes, draws, draw_res, computes] = frame.packets;
    auto& cb_open = frame.cb_open;
    auto ensure_cb = [&] { EnsureTextureUpload(cb_open); };
    auto flush_cb = [&](bool allow_overlap = false) { FlushTextureUpload(cb_open, allow_overlap); };
    const size_t n = frame.n;
    const uint64_t cur_rt_frame = frame.cur_rt_frame;
    const bool used_parallel_tex = frame.used_parallel_tex;
    auto& [s_tic_cache, s_tsc_cache, s_ssbo_cache, s_frame_cache_epoch] = frame.bindings;

    uint32_t serial_draws = 0;
    const uint64_t view_revision = image_registry_revision_;
    uint32_t view_draws = 0, view_requests = 0, view_fallbacks = 0;
    if (used_parallel_tex) {
        for (const auto& lane : pending_views_) view_requests += lane.Size();
    }

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        size_t slot = resolve_internal::StorageBucket(gva, kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            const auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) {
                return e.probed_compute_span ? e.size : 0u;
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            const auto& e = ssbo_entries_[ridx];
            if (!e.gpu_written && e.size >= 4u * 1024u * 1024u &&
                gva >= e.guest_va && gva < e.guest_va + e.size) {
                return static_cast<uint32_t>((e.guest_va + e.size) - gva);
            }
        }
        return 0u;
    };
    auto mark_probed_ssbo = [&](uint64_t gva) {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return;
        size_t slot = resolve_internal::StorageBucket(gva, kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };
    const TicTscSnapView* const snap_view = g_active_tic_tsc_snaps.load(std::memory_order_acquire);
    uint64_t last_tic_pool_va = 0;
    uint64_t last_tic_pool_cpu = 0;
    uint64_t last_tic_pool_contig = 0;
    uint64_t last_tsc_pool_va = 0;
    uint64_t last_tsc_pool_cpu = 0;
    uint64_t last_tsc_pool_contig = 0;
    uint32_t last_pipe_id = 0;
    const shader::CompiledPipeline* last_cp = nullptr;
    for (size_t di = 0; di < n; ++di) {
        if (used_parallel_tex && !tex_needs_serial_[di]) {
            continue;
        }
        if (used_parallel_tex && tex_needs_serial_[di] >= kPendingViewLane) {
            auto& lane = pending_views_[tex_needs_serial_[di] - kPendingViewLane];
            const bool patched = lane.FinishDraw(static_cast<uint32_t>(di), [&](const PendingView& r) {
                // An earlier serial draw may have replaced the image or promoted
                // a set of faces. In either case repeat the full lookup below.
                if (image_registry_revision_ != view_revision || ViewOwner(r.match) != r.owner) return false;
                uint32_t count = 0;
                auto* slots = MutableDrawBoundsFor(r.draw, &count);
                if (!slots || r.binding >= count) return false;
                const auto* tex = ResolveRegistryMatchSwizzled(r.match, r.swizzle, r.format, r.component,
                                                               cur_rt_frame, true, r.array, draws[di].pass_index,
                                                               r.want_vk_fmt, r.base_mip, r.mip_count);
                if (!tex || tex->view == VK_NULL_HANDLE) return false;
                slots[r.binding].a = reinterpret_cast<uintptr_t>(tex);
                if (r.match.kind == SurfaceKind::Rt) last_any_matched_rt_ = true;
                return true;
            });
            if (patched) {
                ++view_draws;
                continue;
            }
            tex_needs_serial_[di] = 11u;
        }
        if (used_parallel_tex && tex_needs_serial_[di] == 11u) ++view_fallbacks;
        ++serial_draws;
        const auto& d = draws[di];
        if (d.pass_index < pass_sampled_.size()) {
            pass_sampled_[d.pass_index].overflow_mask = PassSampledSlots::kOvAll;
        }
        auto& dr = draw_res[di];
        uint32_t db_cnt = 0u;
        DrawBoundSlot* const db = MutableDrawBoundsFor(static_cast<uint32_t>(di), &db_cnt);
        if (d.pipeline_id == 0) continue;
        const shader::CompiledPipeline* cp = (d.pipeline_id == last_pipe_id)
                                                 ? last_cp
                                                 : pipe_cache_.FindById(d.pipeline_id);
        last_pipe_id = d.pipeline_id;
        last_cp = cp;
        if (cp == nullptr) continue;
        if (__builtin_expect(cp->has_bda_span_table, 0)) {
            frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
            serial_bda_span_draws_.push_back(static_cast<uint32_t>(di));
        }

        if (dr.tic_pool_va != last_tic_pool_va) {
            last_tic_pool_va = dr.tic_pool_va;
            last_tic_pool_contig = 0;
            if (dr.tic_pool_va != 0) {
                last_tic_pool_cpu = translate_span ? translate_span(dr.tic_pool_va, &last_tic_pool_contig, user)
                                                   : translate_va(dr.tic_pool_va, user);
            } else {
                last_tic_pool_cpu = 0ull;
            }
        }
        if (dr.tsc_pool_va != last_tsc_pool_va) {
            last_tsc_pool_va = dr.tsc_pool_va;
            last_tsc_pool_contig = 0;
            if (dr.tsc_pool_va != 0) {
                last_tsc_pool_cpu = translate_span ? translate_span(dr.tsc_pool_va, &last_tsc_pool_contig, user)
                                                   : translate_va(dr.tsc_pool_va, user);
            } else {
                last_tsc_pool_cpu = 0ull;
            }
        }
        const uint64_t tic_pool_cpu = last_tic_pool_cpu;
        const uint16_t cur_tic_snap_id = snap_view ? snap_view->DrawTicId(di) : 0u;
        const uint16_t cur_tsc_snap_id = snap_view ? snap_view->DrawTscId(di) : 0u;
        const uint64_t tic_pool_key = dr.tic_pool_va | (static_cast<uint64_t>(cur_tic_snap_id) << 48);
        const uint64_t tsc_pool_key = dr.tsc_pool_va | (static_cast<uint64_t>(cur_tsc_snap_id) << 48);
        const bool has_tic_pool = (cur_tic_snap_id != 0u) ||
                                  (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
        const bool has_tsc_pool = (cur_tsc_snap_id != 0u) ||
                                  (last_tsc_pool_cpu >= 0x100000ull && last_tsc_pool_cpu < 0x4000000000ull);
        auto read_tic_entry = [&](uint32_t tidx, uint32_t out_tic[8], uint64_t* out_cpu = nullptr) -> bool {
            if (cur_tic_snap_id != 0u) {
                if (const uint8_t* sp = snap_view->ReadEntry(false, cur_tic_snap_id, dr.tic_pool_va, tidx)) {
                    std::memcpy(out_tic, sp, 32);
                    if (out_cpu) *out_cpu = 0ull;
                    return true;
                }
            }
            const uint64_t off = static_cast<uint64_t>(tidx) * 32ull;
            if (off + 32ull <= last_tic_pool_contig &&
                tic_pool_cpu >= 0x100000ull && off + 32ull <= 0x4000000000ull - tic_pool_cpu) {
                const uint64_t ecpu = tic_pool_cpu + off;
                if (capture_reads_) capture_reads_->Observe(ecpu, 32);
                std::memcpy(out_tic, fastmem_base + ecpu, 32);
                if (out_cpu) *out_cpu = ecpu;
                return true;
            }
            if (dr.tic_pool_va == 0) return false;
            uint64_t first_cpu = 0ull;
            const bool ok = ReadGuestBytesFlex(
                fastmem_base, dr.tic_pool_va + off, out_tic, 32u, translate_span != nullptr,
                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                [&](uint64_t g) { return translate_va(g, user); },
                [&](uint64_t c, size_t n) {
                    if (!first_cpu) first_cpu = c;
                    if (capture_reads_) capture_reads_->Observe(c, n);
                });
            if (!ok) return false;
            if (out_cpu) *out_cpu = first_cpu;
            return true;
        };
        auto read_tsc_entry = [&](uint32_t sidx, uint32_t out_tsc[8]) -> bool {
            if (cur_tsc_snap_id != 0u) {
                if (const uint8_t* sp = snap_view->ReadEntry(true, cur_tsc_snap_id, dr.tsc_pool_va, sidx)) {
                    std::memcpy(out_tsc, sp, 32);
                    return true;
                }
            }
            const uint64_t off = static_cast<uint64_t>(sidx) * 32ull;
            if (off + 32ull <= last_tsc_pool_contig &&
                last_tsc_pool_cpu >= 0x100000ull && off + 32ull <= 0x4000000000ull - last_tsc_pool_cpu) {
                std::memcpy(out_tsc, fastmem_base + last_tsc_pool_cpu + off, 32);
                return true;
            }
            if (dr.tsc_pool_va == 0) return false;
            return ReadGuestBytesFlex(
                fastmem_base, dr.tsc_pool_va + off, out_tsc, 32u, translate_span != nullptr,
                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                [&](uint64_t g) { return translate_va(g, user); });
        };
        const uint64_t cur_pass_rt = (d.pass_index < passes.size()) ? passes[d.pass_index].rt_va : 0ull;
        const bool draw_writes_depth = ((d.draw_flags & 2u) != 0u) && ((d.draw_flags & 4u) != 0u);
        if (!draw_writes_depth && d.pass_index < pass_has_depth_sample_.size()) {
            pass_has_depth_sample_[d.pass_index] = 1u;
        }
        const uint64_t cur_pass_zeta = (draw_writes_depth && d.pass_index < passes.size())
                                           ? passes[d.pass_index].zeta_va
                                           : 0ull;

        const bool dbg_f600 = false;
        if (dbg_f600) {
            platform::Log("gpu_dbg: BIND_HDR f%llu p[%u] di=%zu vs=0x%llx fs=0x%llx nb=%zu flg=0x%x rt=0x%llx %ux%u",
                          static_cast<unsigned long long>(wsi_frames_presented_ + 1ull), d.pass_index, di,
                          static_cast<unsigned long long>(d.vs_gpu_va), static_cast<unsigned long long>(d.fs_gpu_va),
                          cp->bindings.size(), d.draw_flags, static_cast<unsigned long long>(cur_pass_rt),
                          passes[d.pass_index].width, passes[d.pass_index].height);
        }
        uint64_t stage_ssbo_gva[5][kMaxShaderBindings];
        uint32_t stage_ssbo_cnt[5]{};
        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
            const size_t bi = bi_u8;
            if (bi >= db_cnt) continue;
            const auto& b = cp->bindings[bi];
            if (b.type == 1u) {
                db[bi] = {0ull, 0ull};
                const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
                const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
                const bool is_hp_indirect = shader::IsHandleProgramSsboBinding(b);
                if (shader::IsBdaSpanTableBinding(b)) {
                    frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
                    continue;
                }
                if (!is_fixed_va && !is_hp_indirect && b.cbuf_index >= 18u) continue;
                const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                const bool is_bda_table = shader::IsBdaBufferTableBinding(b);
                const bool has_indirect = shader::IsIndirectSsboBinding(b) || is_hp_indirect;
                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                if (is_hp_indirect) {
                    if (b.handle_program < cp->handle_programs.size() && fastmem_base != nullptr) {
                        struct SsboHpCtx {
                            const ParallelRecorder* self;
                            const DrawResources* dr;
                            uint32_t st_idx;
                            const uint8_t* fm;
                            uint64_t (*tva)(uint64_t, void*);
                            void* u;
                        } hctx{this, &dr, st_idx, fastmem_base, translate_va, user};
                        const uint64_t ptr_va = shader::descriptor::ResolveAddress64(
                            cp->handle_programs[b.handle_program],
                            [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                                const auto* c = static_cast<SsboHpCtx*>(u);
                                uint32_t v = 0u;
                                if (ci < 18u) {
                                    const auto cs = c->dr->GetCbufSlot(c->st_idx, ci);
                                    if (cs.has_valid && co + 4u <= cs.size) {
                                        if (const uint8_t* p = c->self->TryMapCbufHostPtr(cs.host_va, co, 4u)) {
                                            std::memcpy(&v, p, 4);
                                            return v;
                                        }
                                    }
                                    if (cs.has_guest && cs.guest_va != 0ull) {
                                        const uint64_t cpu = c->tva(cs.guest_va + co, c->u);
                                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                                            std::memcpy(&v, c->fm + cpu, 4);
                                        }
                                    }
                                }
                                return v;
                            },
                            &hctx, fastmem_base, [&](uint64_t address) { return translate_va(address, user); });
                        if (ptr_va >= 0x100000ull) {
                            uint64_t ind_gva = 0ull;
                            if (ReadGuestBytesVa(fastmem_base, ptr_va, &ind_gva, 8u,
                                                 [&](uint64_t g) { return translate_va(g, user); })) {
                                ssbo_gva = ind_gva & 0xFFFFFFFFFFull;
                                ssbo_sz_raw = 0ull;
                            }
                        }
                    }
                } else if (is_fixed_va) {
                    ssbo_gva = shader::FixedGpuVaOf(b);
                } else {
                    const auto cs = dr.GetCbufSlot(st_idx, b.cbuf_index);
                    if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                        ssbo_gva = cs.guest_va;
                        ssbo_sz_raw = cs.size;
                    } else {
                        const uint8_t* cptr =
                            (cs.has_valid && b.cbuf_offset + 8u <= cs.size)
                                ? TryMapCbufHostPtr(cs.host_va, b.cbuf_offset, 8u)
                                : nullptr;
                        if (cptr != nullptr) {
                            std::memcpy(&ssbo_gva, cptr, 8);
                            if (!is_bindless_cbuf && b.cbuf_offset + 16u <= cs.size) {
                                if (const uint8_t* szp = TryMapCbufHostPtr(cs.host_va, b.cbuf_offset + 8u, 8u)) {
                                    std::memcpy(&ssbo_sz_raw, szp, 8);
                                }
                            }
                        } else if (cs.has_guest && cs.guest_va != 0ull) {
                            auto tr_v = [&](uint64_t g) { return translate_va(g, user); };
                            if (!ReadGuestBytesVa(fastmem_base, cs.guest_va + b.cbuf_offset, &ssbo_gva, 8u, tr_v)) {
                                ssbo_gva = 0ull;
                            } else if (!is_bindless_cbuf) {
                                ReadGuestBytesVa(fastmem_base, cs.guest_va + b.cbuf_offset + 8u, &ssbo_sz_raw, 8u, tr_v);
                            }
                        }
                        if (is_bindless_cbuf) {
                            shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
                        }
                    }
                }
                ssbo_gva &= 0xFFFFFFFFFFull; // 40-bit Switch 2 GPU VA
                if (is_bda_table) {
                    const uint32_t bda_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
                    uint64_t shva = 0ull;
                    uint32_t ssz = 0u;
                    if (!LookupBdaBufferTable(this, ssbo_gva, bda_frame, &shva, &ssz) &&
                        ssbo_gva >= 0x100000ull && fastmem_base != nullptr) {
                        uint64_t scan_bytes = 65536ull;
                        const uint32_t hint_lo = static_cast<uint32_t>(ssbo_sz_raw & 0xFFFFFFFFull);
                        if (hint_lo >= 16u && hint_lo <= 4u * 1024u * 1024u && (hint_lo & 15u) == 0u) {
                            scan_bytes = hint_lo;
                        }
                        const size_t shadow_bytes = static_cast<size_t>(scan_bytes & ~15ull);
                        void* dcpu = nullptr;
                        uint64_t dhva = 0ull;
                        uint32_t doff = 0u;
                        if (shadow_bytes >= 16u &&
                            ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, shadow_bytes, 16u, &dcpu, &dhva, &doff) &&
                            dcpu != nullptr) {
                            uint8_t* dst = static_cast<uint8_t*>(dcpu);
                            std::memset(dst, 0, shadow_bytes);
                            uint64_t off = 0ull;
                            while (off < shadow_bytes) {
                                uint64_t cg = 0ull;
                                const uint64_t tcpu = translate_span
                                                          ? translate_span(ssbo_gva + off, &cg, user)
                                                          : translate_va(ssbo_gva + off, user);
                                if (!translate_span) cg = 0x1000ull - ((ssbo_gva + off) & 0xFFFull);
                                if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull || cg < 16ull) break;
                                const uint64_t take = std::min<uint64_t>(shadow_bytes - off, cg) & ~15ull;
                                if (capture_reads_) capture_reads_->Observe(tcpu, take);
                                for (uint64_t k = 0ull; k < take; k += 16ull) {
                                    uint64_t egva = 0ull;
                                    uint32_t esz = 0u, epad = 0u;
                                    std::memcpy(&egva, fastmem_base + tcpu + k, 8u);
                                    std::memcpy(&esz, fastmem_base + tcpu + k + 8u, 4u);
                                    std::memcpy(&epad, fastmem_base + tcpu + k + 12u, 4u);
                                    egva &= 0xFFFFFFFFFFull;
                                    uint64_t ehva = 0ull;
                                    uint32_t out_sz = 0u;
                                    if (egva >= 0x100000ull && esz > 0u) {
                                        const uint32_t req = std::min<uint32_t>(esz, 64u * 1024u * 1024u);
                                        const uint64_t g_al = egva & ~15ull;
                                        const uint64_t delta = egva - g_al;
                                        uint32_t hsz = 0u;
                                        const uint64_t raw_h = ResolvePersistentSsbo(
                                            fastmem_base, g_al, req + static_cast<uint32_t>(delta), false,
                                            translate_va, user, &hsz, translate_span,
                                            false, false, false, false, esz > 64u * 1024u * 1024u);
                                        if (raw_h != 0ull && hsz > delta) {
                                            ehva = raw_h + delta;
                                            out_sz = std::min<uint32_t>(req, hsz - static_cast<uint32_t>(delta));
                                        }
                                    }
                                    std::memcpy(dst + off + k, &ehva, 8u);
                                    std::memcpy(dst + off + k + 8u, &out_sz, 4u);
                                    std::memcpy(dst + off + k + 12u, &epad, 4u);
                                }
                                off += take;
                            }
                            ubo_ring_.FlushCpuRange(doff, shadow_bytes);
                            shva = dhva;
                            ssz = static_cast<uint32_t>(shadow_bytes);
                            StoreBdaTableCache(this, ssbo_gva, ssbo_sz_raw, shva, ssz, bda_frame);
                        }
                    }
                    if (shva != 0ull) { db[bi] = {shva, ssz}; }
                    continue;
                }
                if (is_bindless_table) {
                    uint64_t hb = 0ull;
                    uint32_t hsz = 0u;
                    if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                     translate_va, nullptr, 0u, user, &hb, &hsz)) {
                        ssbo_gva = hb;
                        ssbo_sz_raw = hsz;
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                tb.cbuf_offset == b.cbuf_offset &&
                                (di * 2u + k) < draw_bindless_table_bases_.size()) {
                                draw_bindless_table_bases_[di * 2u + k] = hb;
                            }
                        }
                    } else {
                        ssbo_gva = 0ull;
                        ssbo_sz_raw = 0ull;
                    }
                } else if (!is_hp_indirect && ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                    const uint64_t ind_va = is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset);
                    uint64_t ind_gva = 0ull;
                    if (ReadGuestBytesVa(fastmem_base, ind_va, &ind_gva, 8u,
                                         [&](uint64_t g) { return translate_va(g, user); })) {
                        ssbo_gva = ind_gva & 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else {
                        ssbo_gva = 0;
                    }
                }
                ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
                if (stage_ssbo_cnt[st_idx] < kMaxShaderBindings) {
                    stage_ssbo_gva[st_idx][stage_ssbo_cnt[st_idx]++] = ssbo_gva;
                }
                if (ssbo_gva >= 0x100000ull) {
                    uint32_t want_sz = 65536u;
                    bool need_indirect_probe = false;
                    bool mark_clamped_ro = false;
                    if (!has_indirect && !is_fixed_va && ssbo_sz_raw >= 4u && (ssbo_sz_raw & 3u) == 0u &&
                        ssbo_sz_raw <= 64u * 1024u * 1024u) {
                        want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                    } else if (!is_fixed_va && ssbo_sz_raw >= 16u && ssbo_sz_raw <= 64u * 1024u * 1024u) {
                        want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                    } else if (!is_fixed_va && ssbo_sz_raw > 64u * 1024u * 1024u && ssbo_sz_raw <= 256ull * 1024u * 1024u) {
                        want_sz = 64u * 1024u * 1024u;
                        if (!b.is_written) mark_clamped_ro = true;
                    } else if ((has_indirect || is_fixed_indirect) && !b.is_written && translate_span != nullptr) {
                        need_indirect_probe = true;
                    }
                    if (!is_bindless_table && !is_fixed_va && !has_indirect && cp->bindless_table_count > 0u) {
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                tb.cbuf_offset == b.cbuf_offset) {
                                uint64_t dummy_hb = 0ull;
                                uint32_t dummy_hsz = 0u, tbl_sz = 0u;
                                if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                                 translate_va, nullptr, 0u, user,
                                                                 &dummy_hb, &dummy_hsz, &tbl_sz) &&
                                    tbl_sz > want_sz) {
                                    want_sz = tbl_sz;
                                }
                                break;
                            }
                        }
                    }
                    const uint32_t sslot = static_cast<uint32_t>(((ssbo_gva >> 4) ^ (ssbo_gva >> 16)) & 1023u);
                    auto& sc = s_ssbo_cache[sslot];
                    const bool sc_sz_ok = (sc.hsz >= want_sz) ||
                                          (sc.clamped_ro != 0u && !b.is_written && want_sz >= 16u * 1024u * 1024u &&
                                           sc.hsz >= 16u * 1024u * 1024u);
                    bool sc_hit = (sc.epoch == s_frame_cache_epoch && sc.pool_epoch == ssbo_pool_epoch_ &&
                                   sc.gva == ssbo_gva &&
                                   sc.is_written >= (b.is_written ? 1u : 0u) &&
                                   sc.probed >= (need_indirect_probe ? 1u : 0u) &&
                                   sc_sz_ok);
                    if (sc_hit && sc.is_written == 0u && sc.gw_add_epoch != ssbo_gw_add_epoch_) {
                        if (OverlapsRecentGwOrAll(sc.gw_add_epoch, ssbo_gva, sc.hsz)) {
                            sc_hit = false;
                        } else {
                            sc.gw_add_epoch = ssbo_gw_add_epoch_;
                        }
                    }
                    if (sc_hit) {
                        db[bi] = {sc.hva, sc.hsz};
                    } else {
                        bool did_probe = false;
                        uint64_t resolve_gva = ssbo_gva;
                        uint64_t anchor_off = 0;
                        if (need_indirect_probe) {
                            const uint32_t cached_sz = find_probed_ssbo_sz(ssbo_gva);
                            if (cached_sz > 0u) {
                                if (cached_sz > want_sz) want_sz = cached_sz;
                            } else {
                                // Bounded pools (< 256 MiB) keep exact full size; unbounded general-heap pointers
                                // (>= 256 MiB) anchor down to a 4 MiB boundary with a 48 MiB window so nearby
                                // dynamic pointers coalesce into one entry instead of thrashing ssbo_pool_.
                                uint64_t total_c = 0;
                                constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                                constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                                while (total_c < kMaxProbe) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(ssbo_gva + total_c, &cg, user);
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
                                    total_c += cg;
                                }
                                if (total_c >= kMaxProbe) {
                                    const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                                    bool anchor_ok = (cand_anchor >= 0x100000ull);
                                    uint64_t pos = cand_anchor;
                                    while (anchor_ok && pos < ssbo_gva) {
                                        uint64_t cg = 0;
                                        const uint64_t cva = translate_span(pos, &cg, user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                            anchor_ok = false;
                                            break;
                                        }
                                        pos += cg;
                                    }
                                    if (anchor_ok) {
                                        resolve_gva = cand_anchor;
                                        anchor_off = ssbo_gva - cand_anchor;
                                    }
                                    want_sz = kUnboundedWindow;
                                    mark_clamped_ro = true;
                                } else if (total_c > want_sz) {
                                    want_sz = static_cast<uint32_t>(total_c);
                                }
                                did_probe = true;
                            }
                        }
                        if (!b.is_written && want_sz >= 16u * 1024u * 1024u && anchor_off == 0ull &&
                            translate_span != nullptr) {
                            const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                            if (cand_anchor >= 0x100000ull && cand_anchor < ssbo_gva) {
                                bool anchor_ok = true;
                                uint64_t pos = cand_anchor;
                                while (pos < ssbo_gva) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(pos, &cg, user);
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                        anchor_ok = false;
                                        break;
                                    }
                                    pos += cg;
                                }
                                if (anchor_ok) {
                                    resolve_gva = cand_anchor;
                                    anchor_off = ssbo_gva - cand_anchor;
                                    if (want_sz < 64u * 1024u * 1024u && mark_clamped_ro) {
                                        want_sz = 64u * 1024u * 1024u;
                                    }
                                    mark_clamped_ro = true;
                                }
                            } else if (want_sz >= 64u * 1024u * 1024u) {
                                mark_clamped_ro = true;
                            }
                        }
                        bool ephemeral_ok = false;
                        if (job_allow_ephemeral_ro_ssbo_ && !b.is_written &&
                            !has_indirect && !is_fixed_va && !need_indirect_probe &&
                            (ssbo_sz_raw >> 32) == 0ull && ssbo_sz_raw >= 4ull && (ssbo_sz_raw & 3ull) == 0ull &&
                            ssbo_sz_raw <= 131072ull && fastmem_base != nullptr) {
                            // Never bypass an already-registered persistent SSBO (matches worker find_ssbo_ro):
                            // keeps live + replay bindings coherent with ssbo_pool_ and avoids split-brain copies.
                            bool already_persistent = false;
                            if (!ssbo_hash_.empty()) {
                                uint64_t sh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                                sh ^= sh >> 33;
                                size_t sl = static_cast<size_t>(sh) & (kSsboCacheBuckets - 1u);
                                for (size_t pr = 0u; pr < 64u; ++pr) {
                                    const int32_t eidx = ssbo_hash_[sl];
                                    if (eidx < 0) break;
                                    if (ssbo_entries_[static_cast<size_t>(eidx)].guest_va == ssbo_gva) {
                                        already_persistent = true;
                                        break;
                                    }
                                    sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                                }
                            }
                            const uint32_t copy_sz = static_cast<uint32_t>(ssbo_sz_raw);
                            const uint32_t alloc_sz = ((copy_sz < 256u ? 256u : copy_sz) + 63u) & ~63u;
                            if (!already_persistent) {
                                for (const uint32_t ridx : large_ro_ssbo_indices_) {
                                    const auto& le = ssbo_entries_[ridx];
                                    if (!le.gpu_written && le.size >= 4u * 1024u * 1024u &&
                                        ssbo_gva >= le.guest_va && ssbo_gva + copy_sz <= le.guest_va + le.size) {
                                        already_persistent = true;
                                        break;
                                    }
                                }
                            }
                            const size_t ubo_used = ubo_ring_.UsedBytesSlot(cur_ubo_slot_);
                            const size_t ubo_lim = ubo_ring_.LimitSlot(cur_ubo_slot_);
                            const size_t ubo_reserve = (ubo_ring_.Capacity() >= (128ull << 20)) ? (32ull << 20) : 0u;
                            RefreshAllGwRanges();
                            if (!already_persistent &&
                                ubo_used + alloc_sz + ubo_reserve <= ubo_lim &&
                                !OverlapsAllGwRanges(ssbo_gva, alloc_sz) &&
                                !OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                                uint64_t first_cg = 0u;
                                const uint64_t first_cva = translate_span
                                                               ? translate_span(ssbo_gva, &first_cg, user)
                                                               : translate_va(ssbo_gva, user);
                                if (first_cva >= 0x100000ull && first_cva < 0x4000000000ull) {
                                    void* dcpu = nullptr;
                                    uint64_t dhva = 0ull;
                                    if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, alloc_sz, 64u, &dcpu, &dhva) &&
                                        dcpu != nullptr) {
                                        uint8_t* dst = static_cast<uint8_t*>(dcpu);
                                        size_t copied = 0u;
                                        if (translate_span != nullptr) {
                                            while (copied < copy_sz) {
                                                uint64_t cg = 0u;
                                                const uint64_t cva = (copied == 0u)
                                                                         ? (cg = first_cg, first_cva)
                                                                         : translate_span(ssbo_gva + copied, &cg, user);
                                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0u) break;
                                                const size_t rem = copy_sz - copied;
                                                const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                                std::memcpy(dst + copied, fastmem_base + cva, take);
                                                if (capture_reads_) capture_reads_->Observe(cva, take);
                                                copied += take;
                                            }
                                        } else {
                                            while (copied < copy_sz) {
                                                const uint64_t g = ssbo_gva + copied;
                                                const uint64_t cva = (copied == 0u) ? first_cva : translate_va(g, user);
                                                if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
                                                const size_t pg_rem = 0x1000u - static_cast<size_t>(g & 0xFFFu);
                                                const size_t rem = copy_sz - copied;
                                                const size_t take = (pg_rem < rem) ? pg_rem : rem;
                                                std::memcpy(dst + copied, fastmem_base + cva, take);
                                                if (capture_reads_) capture_reads_->Observe(cva, take);
                                                copied += take;
                                            }
                                        }
                                        if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                        db[bi] = {dhva, alloc_sz};
                                        s_ssbo_cache[sslot] = {ssbo_gva, dhva, want_sz, alloc_sz, s_frame_cache_epoch,
                                                               ssbo_pool_epoch_, ssbo_gw_add_epoch_, 0u, 0u, 0u};
                                        ephemeral_ok = true;
                                    }
                                }
                            }
                        }
                        if (!ephemeral_ok) {
                            uint32_t hsz = 0;
                            const uint64_t raw_hva = ResolvePersistentSsbo(
                                fastmem_base, resolve_gva, want_sz, b.is_written, translate_va, user, &hsz,
                                translate_span, false, false, false, false, mark_clamped_ro,
                                d.pass_index + 1u);
                            const uint64_t hva = (raw_hva != 0 && hsz > anchor_off) ? (raw_hva + anchor_off) : 0ull;
                            if (hva != 0) {
                                hsz -= static_cast<uint32_t>(anchor_off);
                                if (did_probe && hsz + anchor_off >= want_sz) mark_probed_ssbo(resolve_gva);
                                db[bi] = {hva, hsz};
                                s_ssbo_cache[sslot] = {ssbo_gva, hva, want_sz, hsz, s_frame_cache_epoch,
                                                       ssbo_pool_epoch_, ssbo_gw_add_epoch_,
                                                       static_cast<uint8_t>(b.is_written ? 1u : 0u),
                                                       static_cast<uint8_t>(need_indirect_probe ? 1u : 0u),
                                                       static_cast<uint8_t>(mark_clamped_ro ? 1u : 0u)};
                            }
                        }
                    }
                }
                if (dbg_f600) {
                    platform::Log("gpu_dbg:   SSBO p[%u] bi=%zu st=%u cb=%u off=0x%x ind=0x%x wr=%d gva=0x%llx hva=0x%llx sz=%u raw_sz=%llu",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
                                  b.is_written ? 1 : 0, static_cast<unsigned long long>(ssbo_gva),
                                  static_cast<unsigned long long>(db[bi].a), static_cast<uint32_t>(db[bi].b),
                                  static_cast<unsigned long long>(ssbo_sz_raw));
                }
                continue;
            }
            const uint32_t arr_cnt =
                (b.type == 2u && b.count > 1u && bi < cp->binding_array_base.size() && cp->binding_array_base[bi] != 0u)
                    ? ((b.count <= 256u) ? b.count : 256u)
                    : 1u;
            const uint32_t arr_base = (arr_cnt > 1u) ? cp->binding_array_base[bi] : 0u;
            if (b.type == 2u || b.type == 4u || b.type == 5u) {
                db[bi] = {0ull, 0ull};
                for (uint32_t ai = 1u; ai < arr_cnt; ++ai) {
                    if (arr_base + (ai - 1u) < db_cnt) db[arr_base + (ai - 1u)] = {0ull, 0ull};
                }
            }
            if (!has_tic_pool || (b.type != 2u && b.type != 4u && b.type != 5u) || b.cbuf_index >= 18u) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 SKIP p[%u] bi=%zu type=%u cb=%u off=0x%x",
                                  d.pass_index, bi, b.type, b.cbuf_index, b.cbuf_offset);
                }
                continue;
            }
            const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
            auto read_draw_cbuf_u32 = [&](uint32_t cidx, uint32_t coff, bool* ok_out) -> uint32_t {
                uint32_t v = 0;
                if (cidx < 18u) {
                    const auto cs = dr.GetCbufSlot(st_idx, cidx);
                    const uint8_t* cptr =
                        (cs.has_valid && coff + 4u <= cs.size)
                            ? TryMapCbufHostPtr(cs.host_va, coff, 4u)
                            : nullptr;
                    if (cptr != nullptr) {
                        std::memcpy(&v, cptr, 4);
                        if (ok_out) *ok_out = true;
                    } else if (cs.has_guest && cs.guest_va != 0ull) {
                        if (ReadGuestBytesVa(fastmem_base, cs.guest_va + coff, &v, 4u,
                                             [&](uint64_t g) { return translate_va(g, user); })) {
                            if (ok_out) *ok_out = true;
                        }
                    }
                }
                return v;
            };
            for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
            if (ai > 0u && arr_base + (ai - 1u) >= db_cnt) break;
            DrawBoundSlot& out_slot = (ai == 0u) ? db[bi] : db[arr_base + (ai - 1u)];
            uint32_t handle = 0;
            bool got_handle = false;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                struct HpCtx {
                    const decltype(read_draw_cbuf_u32)* rc;
                    const uint64_t* ssbos;
                    uint32_t ssbo_cnt;
                    const uint8_t* fastmem;
                    uint64_t (*tva)(uint64_t, void*);
                    void* tuser;
                } hctx{&read_draw_cbuf_u32, stage_ssbo_gva[st_idx], stage_ssbo_cnt[st_idx],
                       fastmem_base, translate_va, user};
                handle = shader::descriptor::Resolve(
                    cp->handle_programs[b.handle_program],
                    [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                        return (*static_cast<HpCtx*>(u)->rc)(ci, co, nullptr);
                    },
                    [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                        const auto* c = static_cast<HpCtx*>(u);
                        if (sb >= c->ssbo_cnt || c->ssbos[sb] < 0x100000ull) return 0u;
                        const uint64_t cpu = c->tva(c->ssbos[sb] + off, c->tuser);
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                        uint32_t v = 0;
                        std::memcpy(&v, c->fastmem + cpu, 4);
                        return v;
                    },
                    &hctx, ai, fastmem_base, [&](uint64_t address) { return translate_va(address,user); });
                got_handle = (handle != 0u);
            } else {
                const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                const uint32_t prim = read_draw_cbuf_u32(b.cbuf_index, elem_off, &got_handle);
                handle = prim << b.shift_left;
                if (b.has_secondary) {
                    const uint32_t sec = read_draw_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset, nullptr);
                    handle |= (sec << b.sec_shift_left);
                }
            }
            if (!got_handle) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 NO_HANDLE p[%u] bi=%zu st=%u cb=%u off=0x%x ring_va=0x%llx sz=%u guest_va=0x%llx",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset,
                                  static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)),
                                  dr.CbufSize(st_idx, b.cbuf_index),
                                  static_cast<unsigned long long>(dr.GuestCbufVa(st_idx, b.cbuf_index)));
                }
                continue;
            }
            const uint32_t tic_idx = handle & 0xFFFFFu;
            if (tic_idx >= 1048576u) continue;
            const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
            if (b.type == 4u || b.type == 5u) {
                uint32_t tic[8]{};
                if (!read_tic_entry(tic_idx, tic)) continue;
                if (tic_idx == 0u && (tic[0] | tic[1] | tic[2] | tic[3]) == 0u) continue;
                const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u,
                                                                b.type == 4u && b.tex_type != 0u);
                uint32_t hsz = 0;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span,
                    false, false, false, false, false, d.pass_index + 1u);
                if (hva != 0) {
                    const uint32_t eff_sz = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    out_slot = {hva, (static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt)) << 32) |
                                     static_cast<uint64_t>(eff_sz)};
                } else {
                    out_slot = {0ull, 0ull};
                }
                continue;
            }
            if (has_tsc_pool) {
                const uint32_t sslot = tsc_idx & 1023u;
                if (s_tsc_cache[sslot].epoch == s_frame_cache_epoch &&
                    s_tsc_cache[sslot].pool_va == tsc_pool_key &&
                    s_tsc_cache[sslot].tsc_idx == tsc_idx) {
                    out_slot.b = s_tsc_cache[sslot].sampler;
                } else {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc) && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                        out_slot.b = sh;
                        s_tsc_cache[sslot] = {tsc_pool_key, tsc_idx, s_frame_cache_epoch, sh};
                    }
                }
            }
            auto match_cur_pass_mrt = [&](uint64_t gva) -> int {
                if (gva == 0ull || d.pass_index >= passes.size()) return -1;
                const auto& pb_chk = passes[d.pass_index];
                if (gva == cur_pass_rt) return 0;
                const uint32_t rc = (pb_chk.rt_count <= 8u) ? pb_chk.rt_count : 8u;
                for (uint32_t ri = 0u; ri < rc; ++ri) {
                    if (pb_chk.rt_vas[ri] == gva) return static_cast<int>(ri);
                }
                return -1;
            };
            auto apply_min_lod_clamp = [&](const CachedTexture* eff) {
                if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                VkSampler cs = VK_NULL_HANDLE;
                if (has_tsc_pool) {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc) && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                    } else {
                        cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                    }
                } else {
                    cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                }
                out_slot.b = reinterpret_cast<uint64_t>(cs);
            };
            const uint32_t tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                                     (dr.is_maxwell_sass ? (1u << 21) : 0u);
            const uint32_t tslot = (tic_idx ^ ((b.tex_type == 3u) ? 2048u : 0u) ^
                                    (dr.is_maxwell_sass ? 1024u : 0u)) & 4095u;
            if (!dbg_f600 && s_tic_cache[tslot].epoch == s_frame_cache_epoch &&
                s_tic_cache[tslot].pool_va == tic_pool_key && s_tic_cache[tslot].tic_idx == tic_key &&
                s_tic_cache[tslot].tex != nullptr &&
                match_cur_pass_mrt(s_tic_cache[tslot].tex->gpu_va) < 0 &&
                (cur_pass_zeta == 0ull || s_tic_cache[tslot].tex->gpu_va != cur_pass_zeta)) {
                if (capture_reads_) {
                    uint32_t dummy_tic[8]{};
                    (void)read_tic_entry(tic_idx, dummy_tic);
                }
                if (b.tex_type == 3u && s_tic_cache[tslot].tex->view_is_2d &&
                    s_tic_cache[tslot].tex->view_2d_array == VK_NULL_HANDLE) {
                    tex_cache_.Ensure2dArrayView(s_tic_cache[tslot].tex);
                }
                apply_min_lod_clamp(s_tic_cache[tslot].tex);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s_tic_cache[tslot].tex));
                continue;
            }

            uint32_t tic[8]{};
            const bool got_tic_r = read_tic_entry(tic_idx, tic);
            if (!got_tic_r) continue;
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            const bool srgb = ((tic[4] >> 22) & 1u) != 0;
            if (dbg_f600) {
                platform::Log("gpu_dbg:   TEX p[%u] bi=%zu st=%u cb=%u off=0x%x hp=0x%x h=0x%08x gva=0x%llx %ux%ux%u type=%u fmt=0x%02x srgb=%u swiz=0x%03x",
                              d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.handle_program, handle,
                              static_cast<unsigned long long>(tex_gva),
                              width, height, depth, tex_type, tic_fmt, srgb ? 1u : 0u, (tic[0] >> 19) & 0xFFFu);
            }
            const uint32_t max_dim = 16384u;
            if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > max_dim || height > max_dim) continue;
            // If this texture matches the current pass's own RT VA, copy it to a per-dimension scratch slot in [kMaxRtSlots-6 .. kMaxRtSlots-2]
            // so passes of different sizes (e.g. 640x360 bloom vs 2560x1440 tonemap) NEVER destroy or clobber each other's scratch image!
            // Never hijack 3D / Cube / CubeArray TICs into a 2D rt_pool_ scratch view; they resolve cleanly to vol_pool_
            // (different-size cubemaps reusing a scratch VA) or trigger PrepareMipFeedback when targeting a sub-mip of the same VkImage.
            const bool is_non_2d_vol_tic = (tex_type == 2u || tex_type == 3u || tex_type == 8u);
            const int self_mrt = is_non_2d_vol_tic ? -1 : match_cur_pass_mrt(tex_gva);
            if (self_mrt >= 0 && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                const uint32_t rti = static_cast<uint32_t>(self_mrt);
                uint32_t sw = pb.width, sh = pb.height;
                ResolveFrameState::NormalizeRtDim(sw, sh);
                constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
                constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
                uint32_t scratch_s = kScratchLast;
                if ((pb.self_sample_rt_mask & (1u << rti)) != 0u &&
                    pb.self_scratch_slots[rti] >= kScratchFirst &&
                    pb.self_scratch_slots[rti] <= kScratchLast) {
                    scratch_s = pb.self_scratch_slots[rti];
                } else {
                    auto used_by_other_mrt = [&](uint32_t cand_ss) -> bool {
                        for (uint32_t o = 0u; o < 8u; ++o) {
                            if (o != rti && (pb.self_sample_rt_mask & (1u << o)) != 0u &&
                                pb.self_scratch_slots[o] == cand_ss) {
                                return true;
                            }
                        }
                        return false;
                    };
                    bool found_s = false;
                    const VkFormat scratch_fmt = ResolvePassRtFormat(pb, rti, false);
                    // 1. Prefer exact (width, height, exact vk_fmt, same tex_gva) so distinct MRTs/passes
                    //    keep stable scratch slots with zero cross-pass VA mutation or UNORM/SRGB aliasing.
                    for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                        if (used_by_other_mrt(ss)) continue;
                        if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                            rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt &&
                            rt_pool_[ss].tex.gpu_va == tex_gva) {
                            scratch_s = ss;
                            found_s = true;
                            break;
                        }
                    }
                    // 2. Reuse an existing same-format scratch slot not yet used in this frame.
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                                rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt &&
                                rt_pool_[ss].last_used_frame < cur_rt_frame) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 3. Allocate an empty scratch slot for exact scratch_fmt before sharing or resizing.
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image == VK_NULL_HANDLE &&
                                EnsureRtSlotSize(ss, sw, sh, scratch_fmt, /*allow_pool_evict=*/false)) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 4. Share a same-format scratch slot used by an earlier pass in this frame (barrier-separated).
                    if (!found_s) {
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                                rt_pool_[ss].height == sh && rt_pool_[ss].vk_fmt == scratch_fmt) {
                                scratch_s = ss;
                                found_s = true;
                                break;
                            }
                        }
                    }
                    // 5. Fallback: resize an unused-this-frame scratch slot to exact scratch_fmt.
                    if (!found_s) {
                        uint32_t avail_s = kMaxRtSlots;
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image == VK_NULL_HANDLE || rt_pool_[ss].last_used_frame < cur_rt_frame) {
                                avail_s = ss;
                                break;
                            }
                        }
                        if (avail_s > kScratchLast ||
                            !EnsureRtSlotSize(avail_s, sw, sh, scratch_fmt, /*allow_pool_evict=*/false)) {
                            continue;
                        }
                        scratch_s = avail_s;
                    }
                    pb.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                    pb.self_scratch_slots[rti] = static_cast<uint16_t>(scratch_s);
                    if (rti == 0u) {
                        pb.self_sample_rt = true;
                        pb.self_scratch_slot = static_cast<uint16_t>(scratch_s);
                    }
                }
                if (d.pass_index < pass_first_self_sample_draw_.size() &&
                    di < pass_first_self_sample_draw_[d.pass_index]) {
                    pass_first_self_sample_draw_[d.pass_index] = di;
                }
                rt_pool_[scratch_s].last_used_frame = cur_rt_frame;
                rt_pool_[scratch_s].tex.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_unorm.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_e5b9g9r9.gpu_va = tex_gva;
                const uint32_t scratch_swiz = (tic[0] >> 19) & 0xFFFu;
                const SurfaceViewVariant scratch_var =
                    (rt_pool_[scratch_s].is_srgb && !srgb && rt_pool_[scratch_s].view_unorm != VK_NULL_HANDLE)
                        ? SurfaceViewVariant::Unorm
                        : SurfaceViewVariant::Default;
                const CachedTexture* stex = GetRtSwizzledView(
                    rt_pool_[scratch_s], scratch_var, scratch_swiz, tic_fmt, /*allow_create=*/true, tex_gva,
                    b.tex_type == 3u);
                if (stex == nullptr) stex = &rt_pool_[scratch_s].tex;
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stex));
                continue; // never poison s_tic_cache for a self-referencing RT!
            }
            // If this draw BOTH writes depth and samples the active depth buffer, snapshot depth to the
            // reserved scratch depth slot (kMaxDepthSlots - 1) before the pass so sampling stays hazard-free.
            if (cur_pass_zeta != 0ull && tex_gva == cur_pass_zeta && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
                const uint32_t dsw = (pb.zeta_width >= 16u) ? pb.zeta_width : ((pb.width >= 16u) ? pb.width : width);
                const uint32_t dsh = (pb.zeta_height >= 16u) ? pb.zeta_height : ((pb.height >= 16u) ? pb.height : height);
                const VkFormat scratch_dfmt = (pb.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
                bool got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw, dsh, 1u, scratch_dfmt);
                if (!got_scratch_dp && (dsw > 1920u || dsh > 1080u)) {
                    got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw >> 1, dsh >> 1, 1u, scratch_dfmt);
                }
                if (got_scratch_dp) {
                    pb.self_sample_depth = true;
                    if (d.pass_index < pass_first_self_sample_draw_.size() &&
                        di < pass_first_self_sample_draw_[d.pass_index]) {
                        pass_first_self_sample_draw_[d.pass_index] = di;
                    }
                    depth_pool_[kScratchDepthSlot].last_used_frame = cur_rt_frame;
                    depth_pool_[kScratchDepthSlot].tex.gpu_va = tex_gva;
                    const uint32_t d_swiz = (tic[0] >> 19) & 0xFFFu;
                    const uint32_t d_ct = tegra::TicSampledCompType(tic[0]);
                    const CachedTexture* dtex = GetDepthSwizzledView(
                        depth_pool_[kScratchDepthSlot], tex_type == 5u, d_swiz, tic_fmt, d_ct,
                        /*allow_create=*/true, tex_gva);
                    if (dtex == nullptr) dtex = &depth_pool_[kScratchDepthSlot].tex;
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                    continue;
                }
                // Never fall through to tex_cache_.Resolve(cur_pass_zeta): cur_pass_zeta is GPU-only
                // depth memory whose unallocated guest pages would trigger page-fault stalls and depth=0 fog.
                if (fallback_tex_ != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fallback_tex_));
                    continue;
                }
            }
            if (tex_type == 3u) {
                const uint64_t cube_cva = (image_registry_.HasAnyCpuVa() && translate_va != nullptr)
                                              ? frame.guest.TranslateValid(tex_gva)
                                              : 0ull;
                if (const auto* view = ResolveSingleCubeMip(tic, cur_rt_frame, nullptr, true, nullptr, cube_cva)) {
                    out_slot.a = reinterpret_cast<uintptr_t>(view);
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, view};
                    continue;
                }
            }
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            bool matched_rt = false;
            int32_t skipped_promo_rt_slot = -1;
            // Unified VA-interval lookup across vol_pool_, rt_pool_, and depth_pool_ (exact + GOB-padded + sub-mip/layer).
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
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                if ((tex_type == 3u || tex_type == 8u) && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t q_nmip = ((tic[3] >> 28) & 0xFu) + 1u;
                    TegraMipLevelInfo q_tmi[16]{};
                    size_t q_stride = 0u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, SurfaceFormatBpp(sq.want_vk_fmt),
                                          1u << ((tic[3] >> 3) & 7u), 1u, (tic[3] >> 10) & 7u,
                                          q_nmip, false, q_tmi, &q_stride);
                    sq.layer_stride = static_cast<uint64_t>(q_stride);
                    sq.min_mips = q_nmip;
                }
                SurfaceMatch sm = image_registry_.Find(sq);
                if (!sm.matched && image_registry_.HasAnyCpuVa()) {
                    const uint64_t tcva = frame.guest.TranslateValid(tex_gva);
                    if (tcva != 0ull) sm = image_registry_.FindByCpuVa(tcva, sq);
                }
                if (sm.matched) {
                    // Preserve MRT 2D-Array / Cubemap / mipmapped 2D RT promotion when a single-layer/single-mip RT matches.
                    bool eligible_2d_array_promo =
                        (tex_type == 5u) &&
                        ((depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
                         (depth > 24u && depth <= 128u && width <= 512u && height <= 512u));
                    if (tex_type == 5u && depth >= 2u && MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                        bool hot_ok = false;
                        uint32_t hot_dec = 0u;
                        MARIACHII_HOT_CALL_GUARDED(
                            hot::HotSlot::ResolvePolicy, hot::HotResolveOps, hot::HotReaderId::RenderThread,
                            check_2d_array_promo, hot_ok, hot_dec,
                            tex_gva, width, height, depth, ((tic[3] >> 28) & 0xFu) + 1u,
                            static_cast<uint32_t>(sq.want_vk_fmt), 0u, hot::kHotResolveFlagEligibility);
                        if (hot_ok && hot_dec == 1u) eligible_2d_array_promo = true;
                        else if (hot_ok && hot_dec == 2u) eligible_2d_array_promo = false;
                    }
                    bool skip_rt_for_mrt_promote =
                        (sm.kind == SurfaceKind::Rt) &&
                        (eligible_2d_array_promo ||
                         ((tex_type == 8u || tex_type == 3u) && width == height && width >= 4u && width <= 512u && depth >= 1u && depth <= 4u));
                    if (!skip_rt_for_mrt_promote && sm.kind == SurfaceKind::Rt &&
                        (tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                        width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                        const uint32_t bh_2 = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_2 = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_2 = ((tic[3] >> 28) & 0xFu) + 1u;
                        const uint32_t bpp_2 = SurfaceFormatBpp(sq.want_vk_fmt);
                        if (nmip_2 >= 2u && nmip_2 <= 8u && bpp_2 > 0u) {
                            TegraMipLevelInfo tmi_2[16]{};
                            size_t stride_2 = 0u;
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_2, bh_2, 1u, tws_2, nmip_2, false, tmi_2, &stride_2);
                            if (HasMatchingSubMipRt(tex_gva, width, height, nmip_2, bpp_2, tmi_2,
                                                    sq.want_vk_fmt, tic_fmt)) {
                                skip_rt_for_mrt_promote = true;
                            }
                        }
                    }
                    if (!skip_rt_for_mrt_promote) {
                        if (sm.kind == SurfaceKind::Vol && tex_type == 2u && sm.slot < vol_pool_active_) {
                            const uint32_t hdr_v = (tic[2] >> 21) & 7u;
                            if (hdr_v == 3u || hdr_v == 4u) {
                                auto& v3d = vol_pool_[sm.slot];
                                if (v3d.z_block_depth == 0u || v3d.z_slab_stride == 0ull) {
                                    v3d.z_block_depth = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                                }
                            }
                        }
                        const CachedTexture* crop_tex = nullptr;
                        if (sm.kind == SurfaceKind::Rt && sm.slot < kMaxRtSlots &&
                            (tex_type == 1u || tex_type == 7u) && width >= 16u && height >= 16u &&
                            width <= rt_pool_[sm.slot].width && height <= rt_pool_[sm.slot].height &&
                            (width < rt_pool_[sm.slot].width || height < rt_pool_[sm.slot].height)) {
                            crop_tex = TryResolveRtSubCropTexture(
                                sm.slot, width, height, sm.view, swizzle_bits, tic_fmt,
                                b.tex_type == 3u, cur_rt_frame, d.pass_index, &passes);
                        }
                        if (crop_tex != nullptr) {
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(crop_tex));
                            last_any_matched_rt_ = true;
                            matched_rt = true;
                        } else {
                            const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                        ? tegra::TicSampledCompType(tic[0]) : comp_type;
                            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                            const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                                sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/true,
                                b.tex_type == 3u, d.pass_index, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                            if (reg_tex != nullptr) {
                                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, reg_tex};
                                if (sm.kind == SurfaceKind::Rt) last_any_matched_rt_ = true;
                                matched_rt = true;
                            }
                        }
                    } else if (sm.kind == SurfaceKind::Rt && sm.slot < kAllocatedRtSlots) {
                        skipped_promo_rt_slot = static_cast<int32_t>(sm.slot);
                    }
                }
            }
            if (matched_rt) continue;
            // Reinterpret GPU-rendered 64-bit / 128-bit uncompressed RTs (e.g. R16G16B16A16_UINT
            // or R32G32B32A32_UINT mip chains baked on GPU) when sampled as BC1..BC7 textures.
            {
                const uint32_t bc_bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t bc_tws = (tic[3] >> 10) & 7u;
                const uint32_t bc_max_mip = (tic[3] >> 28) & 0xFu;
                const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                    tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                    bc_bh_gobs, bc_tws, bc_max_mip, cur_rt_frame, d.pass_index);
                if (bc_tex != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bc_tex));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, bc_tex};
                    continue;
                }
            }
            // Promote a layered 2D-Array vol_pool_ target to a true 3D vol_pool_ target when a shader
            // samples it as a 3D texture (e.g. 32x32x32 color-grading LUT rendered via gl_Layer with
            // DefineArraySize or legacy capture metadata). A 3D image with 2D_ARRAY_COMPATIBLE_BIT
            // serves both layered rendering (layered_view) and 3D sampling (view).
            if (tex_type == 2u && depth >= 2u && depth <= 64u && width <= 1024u && height <= 1024u) {
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    auto& vl = vol_pool_[vs];
                    if (vl.image != VK_NULL_HANDLE && vl.gpu_va == tex_gva &&
                        vl.tex_type == 5u && vl.width == width && vl.height == height &&
                        vl.array_layers == depth) {
                        const VkFormat vfmt = vl.format;
                        RetireVolSlot(vs, cur_rt_frame);
                        const uint32_t tic_bd = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                        const int nvs = FindOrAllocVolSlot(tex_gva, width, height, depth, 2u, vfmt, 0, 1u, tic_bd);
                        if (nvs >= 0) {
                            vol_pool_[nvs].cpu_va = frame.guest.TranslateValid(tex_gva);
                            BloomInsert(vol_va_bloom_, tex_gva);
                            RebuildImageRegistry();
                            const CachedTexture* vtex = &vol_pool_[nvs].tex;
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
                            if (++s_frame_cache_epoch == 0) {
                                std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                                s_frame_cache_epoch = 1;
                            }
                            s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, vtex};
                            matched_rt = true;
                        }
                        break;
                    }
                }
                if (matched_rt) continue;
            }
            // Promote graphics-written or compute-baked multi-slice 2D-Array (single or mipmapped) into vol_pool_!
            bool run_2d_array_promo =
                (tex_type == 5u) &&
                ((depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
                 (depth > 24u && depth <= 128u && width <= 512u && height <= 512u));
            if (tex_type == 5u && depth >= 2u && MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                bool hot_ok = false;
                uint32_t hot_dec = 0u;
                MARIACHII_HOT_CALL_GUARDED(
                    hot::HotSlot::ResolvePolicy, hot::HotResolveOps, hot::HotReaderId::RenderThread,
                    check_2d_array_promo, hot_ok, hot_dec,
                    tex_gva, width, height, depth, ((tic[3] >> 28) & 0xFu) + 1u,
                    static_cast<uint32_t>(TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb)),
                    0u, hot::kHotResolveFlagEligibility);
                if (hot_ok && hot_dec == 1u) run_2d_array_promo = true;
                else if (hot_ok && hot_dec == 2u) run_2d_array_promo = false;
            }
            auto promotion = [&] {
                return ResolveSurface{passes, computes, cur_rt_frame, cb_open, s_tic_cache,
                                      s_frame_cache_epoch, tic_pool_key, out_slot, tic_key, tslot,
                                      tic, tic_fmt, tex_gva, width, height, depth, tex_type, srgb, swizzle_bits};
            };
            if (run_2d_array_promo) {
                matched_rt = PromoteArrayTexture(promotion());
            } else if ((tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                       width <= 2048u && height <= 2048u) {
                matched_rt = PromoteMipTexture(promotion());
            } else if ((tex_type == 8u || tex_type == 3u) && width == height &&
                       width >= 4u && width <= 512u && depth >= 1u && depth <= 4u) {
                matched_rt = PromoteCubeTexture(promotion());
            }
            if (matched_rt) continue;
            // Fallback RT match if MRT promotion did not apply to a single-layer RT with 2D-Array TIC.
            if (tex_type == 5u && depth >= 2u &&
                (depth <= 24u || (depth <= 128u && width <= 512u && height <= 512u))) {
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
                sq.srgb = srgb;
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                SurfaceMatch sm = image_registry_.Find(sq);
                if (!sm.matched && image_registry_.HasAnyCpuVa()) {
                    const uint64_t tcva = frame.guest.TranslateValid(tex_gva);
                    if (tcva != 0ull) sm = image_registry_.FindByCpuVa(tcva, sq);
                }
                if (sm.matched && sm.kind == SurfaceKind::Rt) {
                    uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                    DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                    const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, comp_type, cur_rt_frame, /*allow_create=*/true,
                        b.tex_type == 3u, d.pass_index, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                    if (reg_tex != nullptr) {
                        if (skipped_promo_rt_slot >= 0 && static_cast<uint32_t>(skipped_promo_rt_slot) == sm.slot) {
                            auto& prt = rt_pool_[skipped_promo_rt_slot];
                            prt.promo_no_promote_rev = rt_struct_epoch_;
                            prt.promo_no_promote_tex_type = static_cast<uint8_t>(tex_type);
                            prt.promo_no_promote_depth = static_cast<uint16_t>(depth);
                            prt.promo_fallback_kind = 1u;
                        }
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                        s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, reg_tex};
                        last_any_matched_rt_ = true;
                        continue;
                    }
                }
            }
            if (skipped_promo_rt_slot >= 0) {
                auto& prt = rt_pool_[skipped_promo_rt_slot];
                prt.promo_no_promote_rev = rt_struct_epoch_;
                prt.promo_no_promote_tex_type = static_cast<uint8_t>(tex_type);
                prt.promo_no_promote_depth = static_cast<uint16_t>(depth);
                prt.promo_fallback_kind = 2u;
            }

            if (!gpu_written_ssbo_indices_.empty() && tex_gva >= 0x100000ull) {
                MarkComputeTexAliasRange(tex_gva, 4096ull, fastmem_base, translate_va, user);
            }
            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (dr.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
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
                                       ? ((tic[3] & 0xFFFFu) << 5)
                                       : 0u;
            const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
            const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                          (width > 4096u || height > 4096u ||
                                           static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
            if (tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
                // Check if layer 0 in guest RAM is all zeros -> GPU-rendered static world shadow depth array!
                uint64_t z0_contig = 0;
                const uint64_t z0_cpu = translate_span(tex_gva, &z0_contig, user);
                bool z0_zero = true;
                if (z0_cpu >= 0x100000ull && z0_cpu < 0x4000000000ull && z0_contig >= 256u) {
                    const uint8_t* zp = fastmem_base + z0_cpu;
                    const size_t chk = z0_contig < 4096u ? static_cast<size_t>(z0_contig) : 4096u;
                    for (size_t k = 0; k < chk; ++k) {
                        if (zp[k] != 0u) { z0_zero = false; break; }
                    }
                }
                if (z0_zero) {
                    const uint32_t gm = (max_mip + 1u <= 8u) ? (max_mip + 1u) : 8u;
                    uint32_t moffs[8]{};
                    uint64_t cur_off = 0;
                    for (uint32_t m = 0; m < gm; ++m) {
                        moffs[m] = static_cast<uint32_t>(cur_off);
                        const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                        const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                        uint32_t mbh = bh_gobs;
                        while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
                        const uint64_t gx = (static_cast<uint64_t>(mw) * 2ull + 63ull) / 64ull;
                        const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
                        cur_off += gx * by * mbh * 512ull;
                    }
                    const uint64_t aln = 512ull * bh_gobs * (1ull << (tws & 7u));
                    const uint64_t lstride = (cur_off + aln - 1ull) & ~(aln - 1ull);
                    ensure_cb();
                    const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                    if (gds >= 0) {
                        RebuildImageRegistry();
                        const CachedTexture* dtex = &depth_pool_[gds].tex_array;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                        s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, dtex};
                        continue;
                    }
                }
            }
            if (is_sparse_array && translate_span != nullptr) {
                const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                const CachedTexture* up = existing;
                if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                    ensure_cb();
                    bool staging_full = false;
                    bool retried = false;
                    for (;;) {
                        const auto before = tex_cache_.GetFrameUploadStats().uploads;
                        up = tex_cache_.UploadSparseArrayFromTic(
                            upload_cb_, tex_gva, fastmem_base, translate_span, user,
                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                            comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob,
                            cur_frame_translate_span_ts_);
                        if (!staging_full || !cb_open) break;
                        if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                            platform::Log("tex_cache: array layer exceeds staging capacity");
                            break;
                        }
                        flush_cb();
                        ensure_cb();
                        retried = true;
                    }
                }
                const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                apply_min_lod_clamp(eff);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                continue;
            }
            const uint32_t max_3d = (ctx_ && ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
            const bool is_bl_3d_cand = (tex_type == 2u && depth >= 2u &&
                                        width <= max_3d && height <= max_3d && depth <= max_3d &&
                                        block_linear && !TextureCache::IsAstcTicFormat(tic_fmt) &&
                                        translate_span != nullptr);
            if (is_bl_3d_cand) {
                const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                bool route_sparse_3d = false;
                bool all_unmapped_3d = false;
                if (existing != nullptr) {
                    route_sparse_3d = (existing->sparse_vol_idx >= 0);
                } else {
                    uint64_t p0_contig = 0ull;
                    const uint64_t p0_cpu = translate_span(tex_gva, &p0_contig, user);
                    const bool p0_unmapped =
                        (p0_cpu < 0x100000ull || p0_cpu >= 0x4000000000ull || p0_contig == 0ull);
                    uint64_t lin_b = 0ull, src_b = 0ull;
                    if (TextureCache::EstimateVolumeBytes(width, height, depth, tic_fmt, comp_type, srgb,
                                                          bh_gobs, bd_gobs, tws, max_mip, &lin_b, &src_b)) {
                        if (p0_unmapped) {
                            if (TextureCache::ProbeGuestRangeMapped(tex_gva, src_b, translate_span, user)) {
                                route_sparse_3d = true;
                            } else {
                                all_unmapped_3d = true;
                            }
                        } else if (lin_b > 8ull * 1024ull * 1024ull &&
                                   TextureCache::ProbeGuestRangeHasHole(tex_gva, src_b, p0_contig, translate_span, user)) {
                            route_sparse_3d = true;
                        }
                    } else if (p0_unmapped) {
                        all_unmapped_3d = true;
                    }
                }
                if (all_unmapped_3d) continue;
                if (route_sparse_3d) {
                    const CachedTexture* up = existing;
                    if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                        ensure_cb();
                        bool staging_full = false;
                        bool retried = false;
                        for (;;) {
                            const auto before = tex_cache_.GetFrameUploadStats().uploads;
                            up = tex_cache_.UploadSparse3DFromTic(
                                upload_cb_, tex_gva, fastmem_base, translate_span, user,
                                width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, bd_gobs,
                                swizzle_bits, comp_type, max_mip, min_mip, tws, res_max_mip,
                                &staging_full, maxwell_gob, capture_reads_);
                            if (!staging_full || !cb_open) break;
                            if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                                platform::Log("tex_cache: sparse 3D volume exceeds staging capacity");
                                break;
                            }
                            flush_cb();
                            ensure_cb();
                            retried = true;
                        }
                    }
                    const CachedTexture* fail_fb = (neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_;
                    const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                    apply_min_lod_clamp(eff);
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                    continue;
                }
            }
            if (const auto* cached = tex_cache_.Find(tex_gva, width, height, vkey)) {
                bool keep_cached = true;
                if (cached->track_cpu_dirty) {
                    const uint64_t fcpu = translate_va(tex_gva, user);
                    const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
                    const uint8_t* pitch_src = has_src ? (fastmem_base + fcpu) : nullptr;
                    uint32_t dy0 = 0, dy1 = 0;
                    if ((has_src || (cached->pitch_non_contig && translate_span != nullptr)) &&
                        tex_cache_.CheckDirtyPitchR8(*cached, pitch_src, &dy0, &dy1, fastmem_base, translate_span, user)) {
                        ensure_cb();
                        bool st_full = false;
                        if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                           fastmem_base, translate_span, user) &&
                            st_full && cb_open) {
                            flush_cb();
                            ensure_cb();
                            tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                          fastmem_base, translate_span, user);
                        }
                    }
                } else {
                    const uint32_t cur_tex_f = static_cast<uint32_t>(gpu_submit_seq_);
                    if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                        cached->created_frame != cur_tex_f &&
                        cached->last_dirty_check_frame != cur_tex_f) {
                        // Cold off-screen texture skipped by MarkCpuDirtyEntries just returned on-screen:
                        // check exact 64 KiB dirty-unit frame history first so unmodified textures whose
                        // guest RAM was packed/swapped never fault cold_swap.bin on render_thread!
                        const uint32_t since_f = (cached->last_dirty_check_frame != UINT32_MAX)
                                                     ? cached->last_dirty_check_frame
                                                     : cached->created_frame;
                        if (HasDirtyPageTracking() && use_dirty_ring_ &&
                            cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20) &&
                            !WasGvaRangeDirtySince(tex_gva, cached->hash_bytes, since_f,
                                                   translate_span, translate_va, user)) {
                            cached->last_dirty_check_frame = cur_tex_f;
                        } else {
                            cached->cpu_dirty_pending = 1u;
                        }
                    }
                    if (cached->cpu_dirty_pending) {
                        if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                            keep_cached = false;
                        } else {
                            cached->last_dirty_check_frame = cur_tex_f;
                        }
                    }
                }
                if (keep_cached) {
                    const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                    if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                        tex_cache_.Ensure2dArrayView(eff);
                    }
                    apply_min_lod_clamp(eff);
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                    s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
                    continue;
                }
            }
            uint64_t tex_contig = 0;
            const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                    : translate_va(tex_gva, user);
            if (tex_cpu < 0x100000ull || tex_cpu >= 0x4000000000ull) continue;
            ensure_cb();
            bool staging_full = false;
            const CachedTexture* up = tex_cache_.UploadFromTic(
                upload_cb_, tex_gva, fastmem_base + tex_cpu,
                width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                {fastmem_base, translate_span, user, capture_reads_});
            if (up == nullptr && staging_full && cb_open) {
                flush_cb(/*allow_overlap=*/true);
                ensure_cb();
                up = tex_cache_.UploadFromTic(
                    upload_cb_, tex_gva, fastmem_base + tex_cpu,
                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                    {fastmem_base, translate_span, user, capture_reads_});
            }
            const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                tex_cache_.Ensure2dArrayView(eff);
            }
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
            if (up != nullptr && up->view != VK_NULL_HANDLE) {
                s_tic_cache[tslot] = {tic_pool_key, tic_key, s_frame_cache_epoch, eff};
            }
            } // end for (ai)
        }
        if (dbg_f600) {
            for (size_t bi = 0; bi < cp->bindings.size() && bi < db_cnt; ++bi) {
                const auto& b = cp->bindings[bi];
                const auto* bt = (b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a)) : nullptr;
                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                const bool is_fb = (bt == nullptr || bt == fallback_tex_);
                const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                platform::Log("gpu_dbg:   RES p[%u] b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,fb=%d) samp=%d ssbo=0x%llx(%u) ubo=0x%llx(%u)",
                              d.pass_index, bi, b.type, st_idx, b.cbuf_index, b.cbuf_offset,
                              bt ? static_cast<unsigned long long>(bt->gpu_va) : 0ull,
                              bt ? bt->width : 0u, bt ? bt->height : 0u, is_fb ? 1 : 0,
                              (b.type == 2u && db[bi].b != 0) ? 1 : 0,
                              is_buf ? static_cast<unsigned long long>(db[bi].a) : 0ull,
                              is_buf ? static_cast<uint32_t>(db[bi].b) : 0u,
                              (b.cbuf_index < 18u) ? static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)) : 0ull,
                              (b.cbuf_index < 18u) ? dr.CbufSize(st_idx, b.cbuf_index) : 0u);
            }
            if (d.fs_gpu_va == 0x14741a200ull) {
                for (uint32_t cb : {3u, 4u, 5u}) {
                    const uint64_t cb_va = dr.CbufGpuVa(1, cb);
                    const uint32_t cb_sz = dr.CbufSize(1, cb);
                    if (cb_sz >= 64u) {
                        if (const uint8_t* tp = TryMapCbufHostPtr(cb_va, 0u, 64u)) {
                        float fv[16]{};
                        std::memcpy(fv, tp, 64);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[0..7]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7]);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[8..15]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[8], fv[9], fv[10], fv[11], fv[12], fv[13], fv[14], fv[15]);
                        }
                    }
                }
            }
        }
    }
    WaitTextureUploadOverflow();
    const uint64_t t_tex_ser = TexProfNowNs();
    frame.stats.serial_draws = serial_draws;
    frame.stats.view_draws = view_draws;
    frame.stats.view_requests = view_requests;
    frame.stats.view_fallbacks = view_fallbacks;
    frame.stats.t_tex_ser = t_tex_ser;
}

} // namespace mariachii::gpu

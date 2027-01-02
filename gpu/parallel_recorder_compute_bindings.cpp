// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_compute_state.h"
#include "gpu/parallel_recorder_upload.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/descriptor_plan.h"
#include "gpu/attachment_plan.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#include "gpu/guest_span_read.h"
#include "gpu/resolve_ranges.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/volume_upload.h"

#include <algorithm>
#include <cstring>
#include <time.h>

namespace mariachii::gpu {

using namespace resolve_internal;

void ParallelRecorder::ResolveComputeBindings(ComputeResolveState& frame, ComputeBindingState& bindings,
                                              const ComputeBindingPacket& packet) {
    using CsSsboSlot = ComputeBindingState::CsSsboSlot;
    constexpr uint32_t kCsSsboSets = ComputeBindingState::kCsSsboSets;
    constexpr uint32_t kCsSpanProbeSlots = ComputeBindingState::kCsSpanProbeSlots;
    auto& [fastmem_base, computes, translate_va, user, defer_gw_sync, ring_base,
           ring_end, ring_cpu, prof_comp, cur_cs_frame32] = frame;
    auto& [s_cs_tsc, s_cs_ssbo, s_cs_ssbo_rr, s_cs_tic, s_cs_epoch, s_cs_tic_epoch,
           s_cs_span_probe] = bindings.tables;
    auto& [translate_span, passes, cb_open, last_cs_tic_contig,
           last_cs_tsc_contig, cs_tlb_ep] = bindings.translation;
    auto& [pc_ssbo_hit, pc_ssbo_probe, pc_ssbo_res, pc_tex_cache, pn_ssbo_hit, pn_ssbo_probe,
           pn_ssbo_res, pn_tex_cache, pn_tex_sparse] = bindings.profile;
    auto& [cs_ephem_cpu, cs_ephem_gpu, cs_ephem_rem, last_ind_pg, last_ind_cpu,
           cb_tr_gva, cb_tr_cpu, cb_tr_contig, bda_span_targets] = bindings.scratch;
    const auto& [c, ci, par_mode, cp, par_res_lo, par_res_hi, has_tic, has_tsc, tic_pool_cpu,
                 tsc_pool_cpu, cs_snap_view, cs_tic_snap_id, cs_tsc_snap_id, cs_tic_pool_key,
                 cs_tsc_pool_key, serial_reads, serial_read_count] = packet;

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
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
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };

    auto store_cs_ssbo = [&](uint32_t set, CsSsboSlot val) {
        // Cache the intersection once. A subview of a pooled reader can
        // expose more bytes than were checked for overlapping writers.
        val.checked_sz = val.wr ? val.hsz : std::min(val.checked_sz, val.hsz);
        if (s_cs_ssbo[set][0].gva == val.gva || s_cs_ssbo[set][0].epoch != s_cs_epoch) {
            s_cs_ssbo[set][0] = val;
        } else if (s_cs_ssbo[set][1].gva == val.gva || s_cs_ssbo[set][1].epoch != s_cs_epoch) {
            s_cs_ssbo[set][1] = val;
        } else {
            const uint32_t way = s_cs_ssbo_rr[set] & 1u;
            s_cs_ssbo_rr[set] = static_cast<uint8_t>(way ^ 1u);
            s_cs_ssbo[set][way] = val;
        }
    };

    auto probe_cs_span_cached = [&](uint64_t base_gva, uint64_t max_probe, bool is_wr) -> uint64_t {
        const uint32_t slot = static_cast<uint32_t>((((base_gva >> 6) * 0x9e3779b97f4a7c15ull) >> 52) & (kCsSpanProbeSlots - 1u));
        if (cs_tlb_ep != 0ull) {
            const auto& sp = s_cs_span_probe[slot];
            if (sp.gva == base_gva && sp.tlb_ep == cs_tlb_ep && sp.fastmem == fastmem_base &&
                sp.is_wr == (is_wr ? 1u : 0u)) {
                return sp.total_c;
            }
        }
        ++storage_timing_.probes;
        uint64_t total_c = 0;
        while (total_c < max_probe) {
            ++storage_timing_.probe_spans;
            uint64_t cg = 0;
            const uint64_t cva = translate_span(base_gva + total_c, &cg, user);
            if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
            total_c += cg;
        }
        if (cs_tlb_ep != 0ull) {
            s_cs_span_probe[slot] = {base_gva, cs_tlb_ep, fastmem_base, total_c, static_cast<uint8_t>(is_wr ? 1u : 0u)};
        }
        return total_c;
    };

    auto alloc_cs_ephem_ssbo = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
        const uint32_t al = (sz + 63u) & ~63u;
        if (al <= cs_ephem_rem) {
            *out_cpu = cs_ephem_cpu;
            *out_gpu = cs_ephem_gpu;
            cs_ephem_cpu += al;
            cs_ephem_gpu += al;
            cs_ephem_rem -= al;
            return true;
        }
        constexpr uint32_t kChunk = 131072u;
        const size_t ubo_used = ubo_ring_.UsedBytesSlot(cur_ubo_slot_);
        const size_t ubo_lim = ubo_ring_.LimitSlot(cur_ubo_slot_);
        const size_t ubo_reserve = (ubo_ring_.Capacity() >= (128ull << 20)) ? (32ull << 20) : 0u;
        if (ubo_used + al + ubo_reserve > ubo_lim) return false;
        void* c_ptr = nullptr;
        uint64_t g_va = 0ull;
        if (al < kChunk / 2u && ubo_used + kChunk + ubo_reserve <= ubo_lim &&
            ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, kChunk, 64u, &c_ptr, &g_va)) {
            *out_cpu = c_ptr;
            *out_gpu = g_va;
            cs_ephem_cpu = static_cast<uint8_t*>(c_ptr) + al;
            cs_ephem_gpu = g_va + al;
            cs_ephem_rem = kChunk - al;
            return true;
        }
        return ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, al, 64u, out_cpu, out_gpu);
    };

    uint64_t cs_ssbo_gva[kMaxShaderBindings];
    const bool need_cs_ssbo_gva = !cp->handle_programs.empty();
    uint32_t cs_ssbo_cnt = 0;
    // An SSBO descriptor can straddle disjoint mappings. Fall back to
    // fragment reads on a span miss. A hole invalidates both words.
    auto read_split = [&](uint64_t base, uint32_t nbytes, uint64_t& address,
                          uint64_t& size) __attribute__((noinline)) {
        uint64_t pair[2]{};
        uint32_t copied = 0;
        while (copied < nbytes) {
            const uint64_t at = base + copied;
            uint64_t available = 0x1000ull - (at & 0xfffull);
            const uint64_t cpu = translate_span ? translate_span(at, &available, user) : translate_va(at, user);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || !available) return;
            const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(nbytes - copied, available));
            if (take > 0x4000000000ull - cpu) return;
            std::memcpy(reinterpret_cast<uint8_t*>(pair) + copied, fastmem_base + cpu, take);
            copied += take;
        }
        address = pair[0];
        size = pair[1];
    };
    auto read_cs_guest_cbuf = [&](uint32_t cidx, uint32_t coff, bool address_only,
                                  uint64_t& address, uint64_t& size) {
        const uint32_t nbytes = address_only ? 8u : 16u;
        const uint64_t gva = c.guest_cbuf_va[cidx];
        if (gva == 0ull) return;
        if (cb_tr_gva[cidx] != gva) {
            cb_tr_gva[cidx] = gva;
            cb_tr_contig[cidx] = 0ull;
            cb_tr_cpu[cidx] = translate_span ? translate_span(gva, &cb_tr_contig[cidx], user)
                                             : translate_va(gva, user);
            if (!translate_span && cb_tr_cpu[cidx] != 0ull) {
                cb_tr_contig[cidx] = 0x1000ull - (gva & 0xFFFull);
            }
        }
        const uint64_t offset = coff;
        if (cb_tr_cpu[cidx] >= 0x100000ull && cb_tr_cpu[cidx] < 0x4000000000ull &&
            offset + nbytes <= cb_tr_contig[cidx] &&
            offset + nbytes <= 0x4000000000ull - cb_tr_cpu[cidx]) {
            const uint8_t* p = fastmem_base + cb_tr_cpu[cidx] + offset;
            std::memcpy(&address, p, 8);
            if (!address_only) std::memcpy(&size, p + 8, 8);
            return;
        }
        read_split(gva + coff, nbytes, address, size);
    };

    for (uint8_t bi_u8 : cp->resolve_binding_indices) {
        if (par_mode == 1u) {
            const bool done_b = (bi_u8 < 64u) ? ((par_res_lo & (1ull << bi_u8)) != 0ull)
                                              : ((bi_u8 < 128u) && ((par_res_hi & (1ull << (bi_u8 - 64u))) != 0ull));
            if (done_b) continue;
        }
        const uint64_t t_b0 = prof_comp ? TexProfNowNs() : 0ull;
        const size_t bi = bi_u8;
        const auto& b = cp->bindings[bi];
        const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
        const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
        const bool is_hp_indirect = shader::IsHandleProgramSsboBinding(b);
        if (b.type == 1u && shader::IsBdaSpanTableBinding(b)) {
            bda_span_targets.emplace_back(ci, bi_u8);
            c.bound_ssbo_va[bi] = 0ull;
            c.bound_ssbo_sz[bi] = 0u;
            continue;
        }
        if (b.type == 1u && (is_fixed_va || is_hp_indirect || b.cbuf_index < 8u)) { // SSBO
            const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
            const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
            const bool is_bda_table = shader::IsBdaBufferTableBinding(b);
            const bool has_indirect = shader::IsIndirectSsboBinding(b) || is_hp_indirect;
            uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
            if (is_hp_indirect) {
                if (b.handle_program < cp->handle_programs.size() && fastmem_base != nullptr) {
                    struct CsSsboHpCtx {
                        const ParallelRecorder* self;
                        const ComputeDispatchPacket* c;
                        const uint8_t* ring_cpu;
                        uint64_t ring_base;
                        uint64_t ring_end;
                        size_t ubo_cap;
                        const uint8_t* fm;
                        uint64_t (*tva)(uint64_t, void*);
                        void* u;
                    } hctx{this, &c, ring_cpu, ring_base, ring_end, ubo_ring_.Capacity(),
                           fastmem_base, translate_va, user};
                    const uint64_t ptr_va = shader::descriptor::ResolveAddress64(
                        cp->handle_programs[b.handle_program],
                        [](uint32_t ci_hp, uint32_t co_hp, void* u) -> uint32_t {
                            const auto* cx = static_cast<CsSsboHpCtx*>(u);
                            uint32_t v = 0u;
                            if (ci_hp < 8u) {
                                const uint64_t cv = cx->c->cbuf_gpu_va[ci_hp];
                                if (cv >= cx->ring_base && cv < cx->ring_end &&
                                    co_hp + 4u <= cx->c->cbuf_size[ci_hp] &&
                                    (cv - cx->ring_base) + co_hp + 4u <= cx->ubo_cap) {
                                    std::memcpy(&v, cx->ring_cpu + (cv - cx->ring_base) + co_hp, 4);
                                    return v;
                                }
                                if (const uint8_t* p = cx->self->TryMapCbufHostPtr(cv, co_hp, 4u)) {
                                    if (co_hp + 4u <= cx->c->cbuf_size[ci_hp]) {
                                        std::memcpy(&v, p, 4);
                                        return v;
                                    }
                                }
                                if (cx->c->guest_cbuf_va[ci_hp] != 0ull) {
                                    const uint64_t cpu = cx->tva(cx->c->guest_cbuf_va[ci_hp] + co_hp, cx->u);
                                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                                        std::memcpy(&v, cx->fm + cpu, 4);
                                    }
                                }
                            }
                            return v;
                        },
                        &hctx, fastmem_base, [&](uint64_t address) { return translate_va(address, user); });
                    if (ptr_va >= 0x100000ull) {
                        uint64_t ind_val = 0ull;
                        if (ReadGuestBytesVa(fastmem_base, ptr_va, &ind_val, 8u,
                                             [&](uint64_t g) { return translate_va(g, user); })) {
                            ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                            ssbo_sz_raw = 0ull;
                        }
                    }
                }
            } else if (is_fixed_va) {
                ssbo_gva = shader::FixedGpuVaOf(b);
            } else if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                ssbo_gva = c.guest_cbuf_va[b.cbuf_index];
                ssbo_sz_raw = c.cbuf_size[b.cbuf_index];
            } else if (c.cbuf_gpu_va[b.cbuf_index] >= ring_base && c.cbuf_gpu_va[b.cbuf_index] < ring_end &&
                b.cbuf_offset + 8u <= c.cbuf_size[b.cbuf_index] &&
                (c.cbuf_gpu_va[b.cbuf_index] - ring_base) + b.cbuf_offset + 8u <= ubo_ring_.Capacity()) {
                const uint64_t roff = c.cbuf_gpu_va[b.cbuf_index] - ring_base;
                std::memcpy(&ssbo_gva, ring_cpu + roff + b.cbuf_offset, 8);
                if (!is_bindless_cbuf && b.cbuf_offset + 16u <= c.cbuf_size[b.cbuf_index] &&
                    roff + b.cbuf_offset + 16u <= ubo_ring_.Capacity()) {
                    std::memcpy(&ssbo_sz_raw, ring_cpu + roff + b.cbuf_offset + 8u, 8);
                }
            } else if (c.guest_cbuf_va[b.cbuf_index] != 0) {
                read_cs_guest_cbuf(b.cbuf_index, b.cbuf_offset, is_bindless_cbuf, ssbo_gva, ssbo_sz_raw);
            }
            if (is_bindless_cbuf && !(is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset)) {
                shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
            }
            ssbo_gva &= 0xFFFFFFFFFFull;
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
                if (shva != 0ull) { c.bound_ssbo_va[bi] = shva; c.bound_ssbo_sz[bi] = ssz; }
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
                        if (tb.cbuf_index == b.cbuf_index && tb.cbuf_offset == b.cbuf_offset &&
                            (ci * 2u + k) < comp_bindless_table_bases_.size()) {
                            comp_bindless_table_bases_[ci * 2u + k] = hb;
                        }
                    }
                } else {
                    ssbo_gva = 0ull;
                    ssbo_sz_raw = 0ull;
                }
            } else if (!is_hp_indirect && ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                const uint64_t ind_gva = is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset);
                const uint64_t ind_pg = ind_gva & ~0xFFFull;
                const uint32_t ind_poff = static_cast<uint32_t>(ind_gva & 0xFFFu);
                uint64_t h_cpu = 0ull;
                if (ind_pg == last_ind_pg && ind_poff <= 0xFF8u) {
                    h_cpu = last_ind_cpu + ind_poff;
                } else {
                    h_cpu = translate_va(ind_gva, user);
                    if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull && ind_poff <= 0xFF8u) {
                        last_ind_pg = ind_pg;
                        last_ind_cpu = h_cpu - ind_poff;
                    } else if (ind_poff > 0xFF8u) {
                        h_cpu = 0ull;
                    }
                }
                uint64_t ind_val = 0ull;
                if (h_cpu >= 0x100000ull && h_cpu <= 0x4000000000ull - 8ull) {
                    std::memcpy(&ind_val, fastmem_base + h_cpu, 8);
                    ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                    ssbo_sz_raw = 0;
                } else if (ReadGuestBytesVa(fastmem_base, ind_gva, &ind_val, 8u,
                                            [&](uint64_t g) { return translate_va(g, user); })) {
                    ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                    ssbo_sz_raw = 0;
                } else {
                    ssbo_gva = 0;
                }
            }
            ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
            if (need_cs_ssbo_gva && cs_ssbo_cnt < kMaxShaderBindings) cs_ssbo_gva[cs_ssbo_cnt++] = ssbo_gva;
            if (ssbo_gva >= 0x100000ull) {
                const uint32_t cs_ss = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull) >> 52) & (kCsSsboSets - 1u));
                const uint32_t min_ir_ext = (!has_indirect && !is_fixed_va && !is_bindless_cbuf && !is_bindless_table) ? b.sec_shift_left : 0u;
                const bool sz_smaller_than_ir = (min_ir_ext != 0u && ssbo_sz_raw < min_ir_ext);
                const bool is_bare_cs = (is_fixed_va && !is_fixed_indirect) || (!has_indirect && !is_fixed_indirect && !is_bindless_cbuf && !is_bindless_table && (b.is_bare_pointer || sz_smaller_than_ir));
                const bool is_scalar_wr =
                    (b.is_written && c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u &&
                     c.grid[2] == 1u && c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                const uint32_t bare_cap = (is_fixed_va && !is_fixed_indirect) ? (256u * 1024u) : (is_scalar_wr ? (64u * 1024u) : (32u * 1024u * 1024u));
                const bool has_valid_sz_word =
                    (!has_indirect && !is_fixed_va && (ssbo_sz_raw >> 32) == 0ull &&
                     ((!is_bare_cs && ssbo_sz_raw >= 4ull && (ssbo_sz_raw & 3ull) == 0ull) ||
                      (is_bare_cs && ssbo_sz_raw >= 16ull)) &&
                     ssbo_sz_raw <= 256ull * 1024u * 1024u);
                const bool bare_has_nvn_size =
                    (is_bare_cs && has_valid_sz_word && ssbo_sz_raw >= 0x10000ull &&
                     (ssbo_sz_raw & 0xFFFu) == 0ull && !b.has_adj_cbuf_binding);
                uint32_t explicit_sz =
                    (has_valid_sz_word && (!is_bare_cs || bare_has_nvn_size ||
                                           (!b.is_written && ssbo_sz_raw > bare_cap)))
                        ? static_cast<uint32_t>(ssbo_sz_raw > (64u * 1024u * 1024u) ? (64u * 1024u * 1024u)
                                                                                    : ssbo_sz_raw)
                        : 0u;
                if (!is_bindless_table && !is_fixed_va && !has_indirect && cp->bindless_table_count > 0u) {
                    for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                        const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                        if (tb.cbuf_index == b.cbuf_index && tb.cbuf_offset == b.cbuf_offset) {
                            uint64_t dummy_hb = 0ull;
                            uint32_t dummy_hsz = 0u, tbl_sz = 0u;
                            if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                             translate_va, nullptr, 0u, user,
                                                             &dummy_hb, &dummy_hsz, &tbl_sz) &&
                                tbl_sz > explicit_sz) {
                                explicit_sz = tbl_sz;
                            }
                            break;
                        }
                    }
                }
                if (!b.is_written && cp->has_wr_ssbo) {
                    serial_reads[serial_read_count++] = {ssbo_gva, explicit_sz, bi_u8};
                }
                // Keep the cross-frame entry lookup off the same-frame hit path.
                auto refresh_cs_ssbo = [&](CsSsboSlot& sl, uint32_t req_sz) -> bool {
                    if (sl.entry_idx >= 0 && sl.entry_gen != 0u &&
                        static_cast<size_t>(sl.entry_idx) < ssbo_entries_.size()) {
                        auto& ge = ssbo_entries_[static_cast<size_t>(sl.entry_idx)];
                        if (ge.entry_gen == sl.entry_gen && ge.gpu_written && ge.host_va[0] != 0 &&
                            GwPointInRange(ssbo_gva, ge.guest_va, ge.size)) {
                            if (defer_gw_sync) {
                                const uint64_t off = ssbo_gva - ge.guest_va;
                                const uint32_t avail = static_cast<uint32_t>((ge.guest_va + ge.size) - ssbo_gva);
                                const uint32_t min_req = (req_sz != 0u) ? req_sz : 65536u;
                                const uint32_t shadow_req =
                                    (req_sz == 0u && b.is_written && ge.UsesLargeShadow() &&
                                     ge.size <= kLargeShadowFullRangeMaxBytes)
                                        ? ((avail < kLargeShadowFullRangeMaxBytes) ? avail : kLargeShadowFullRangeMaxBytes)
                                        : min_req;
                                const bool bare_ok = has_indirect || (req_sz != 0u) ||
                                                     ge.probed_compute_span;
                                const uint32_t chk_sz = (shadow_req <= kLargeShadowFullRangeMaxBytes)
                                                            ? ((shadow_req < avail) ? shadow_req : avail)
                                                            : (is_bare_cs ? ((65536u < avail) ? 65536u : avail) : 4u);
                                const bool large_ok = !ge.UsesLargeShadow() ||
                                    (ge.large_shadow != nullptr && ge.large_shadow->HasRange(off, chk_sz, ge.size));
                                if (bare_ok && large_ok &&
                                    (avail >= min_req || (req_sz == 0u && ((off < 4096u && avail >= 256u) || (ge.probed_compute_span && avail >= 16u))))) {
                                    ge.last_used_frame = cur_cs_frame32;
                                    if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                                    sl.hva = ge.host_va[0] + off;
                                    sl.hsz = avail;
                                    sl.checked_sz = avail;
                                    sl.epoch = s_cs_epoch;
                                    sl.pool_epoch = ssbo_pool_epoch_;
                                    sl.wr = 1u;
                                    return true;
                                }
                            }
                            return false;
                        }
                        if (ge.entry_gen == sl.entry_gen && !ge.gpu_written && !b.is_written &&
                            ge.host_va[0] != 0 && GwPointInRange(ssbo_gva, ge.guest_va, ge.size)) {
                            const uint64_t off = ssbo_gva - ge.guest_va;
                            const uint32_t avail = static_cast<uint32_t>(ge.size - off);
                            const uint32_t min_req = (req_sz != 0u) ? req_sz : 65536u;
                            const bool bare_ok = has_indirect || (req_sz != 0u) ||
                                                 ge.probed_compute_span;
                            if (bare_ok && avail >= min_req &&
                                !OverlapsRecentGwOrAll(sl.gw_add_epoch, ssbo_gva, avail)) {
                                const bool ro_clean =
                                    (ge.last_checked_frame == cur_cs_frame32) ||
                                    (HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
                                     ge.cached_tlb_epoch == cur_tlb_epoch_ &&
                                     ge.cached_cpu_va >= 0x100000ull &&
                                     ge.cached_contig >= ge.size &&
                                     !IsCpuDirtyPageRange(ge.cached_cpu_va, ge.size));
                                if (ro_clean) {
                                    ge.last_checked_frame = cur_cs_frame32;
                                    ge.last_used_frame = cur_cs_frame32;
                                    const uint32_t ret_s = (ge.host_va[ge.active_slot] != 0) ? ge.active_slot : 0u;
                                    const uint64_t rhva = ge.host_va[ret_s];
                                    if (rhva != 0) {
                                        sl.hva = rhva + off;
                                        sl.hsz = avail;
                                        sl.checked_sz = std::min(sl.checked_sz, avail);
                                        sl.epoch = s_cs_epoch;
                                        sl.pool_epoch = ssbo_ro_evict_epoch_;
                                        sl.gw_add_epoch = ssbo_gw_add_epoch_;
                                        sl.wr = 0u;
                                        return true;
                                    }
                                }
                            }
                            return false;
                        }
                    }
                    return false;
                };
                auto cs_ssbo_hit = [&](CsSsboSlot& sl, uint32_t req_sz) -> bool {
                    const uint32_t eff_req_sz = (req_sz != 0u) ? req_sz : 65536u;
                    if (sl.gva != ssbo_gva || sl.checked_sz < eff_req_sz) {
                        return false;
                    }
                    // Fast L1-only same-frame hit FIRST (avoids random L3 deref into ssbo_entries_!).
                    if (__builtin_expect(sl.epoch == s_cs_epoch, 1)) {
                        const uint32_t want_ep = (sl.wr == 0u) ? ssbo_ro_evict_epoch_ : ssbo_pool_epoch_;
                        if (sl.pool_epoch != want_ep) return false;
                        if (sl.wr < (b.is_written ? 1u : 0u)) return false;
                        if (sl.wr == 0u && sl.gw_add_epoch != ssbo_gw_add_epoch_) {
                            if (OverlapsRecentGwOrAll(sl.gw_add_epoch, ssbo_gva, sl.hsz)) return false;
                            sl.gw_add_epoch = ssbo_gw_add_epoch_;
                        }
                        return true;
                    }
                    return refresh_cs_ssbo(sl, req_sz);
                };
                bool hit_2way = false;
                for (uint32_t way = 0u; way < 2u; ++way) {
                    auto& sl = s_cs_ssbo[cs_ss][way];
                    if (cs_ssbo_hit(sl, explicit_sz)) {
                        c.bound_ssbo_va[bi] = sl.hva;
                        c.bound_ssbo_sz[bi] = sl.hsz;
                        if (sl.entry_idx >= 0 && static_cast<size_t>(sl.entry_idx) < ssbo_entries_.size()) {
                            auto& ge_h = ssbo_entries_[static_cast<size_t>(sl.entry_idx)];
                            if (ge_h.gpu_written && ssbo_gva >= ge_h.guest_va) {
                                const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                          !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                if (ge_h.frame_explicit_frame != cur_cs_frame32) {
                                    ge_h.frame_explicit_frame = cur_cs_frame32;
                                    ge_h.frame_max_explicit_sz = 0u;
                                    ge_h.frame_had_unbounded = 0u;
                                }
                                if (trusted_exp) {
                                    const uint64_t eoff = (ssbo_gva - ge_h.guest_va) + explicit_sz;
                                    const uint32_t e32 = (eoff > ge_h.size) ? ge_h.size : static_cast<uint32_t>(eoff);
                                    if (e32 > ge_h.frame_max_explicit_sz) ge_h.frame_max_explicit_sz = e32;
                                    if (ge_h.gw_active_size > 0u && e32 > ge_h.gw_active_size) {
                                        ge_h.gw_active_size = 0u;
                                        ge_h.shrink_streak = 0u;
                                        all_gw_ranges_dirty_ = true;
                                    }
                                } else {
                                    ge_h.frame_had_unbounded = 1u;
                                    if (ge_h.gw_active_size > 0u) {
                                        ge_h.gw_active_size = 0u;
                                        ge_h.shrink_streak = 0u;
                                        all_gw_ranges_dirty_ = true;
                                    }
                                }
                            }
                        }
                        if (b.is_written) {
                            sl.entry_idx = MarkComputeWrite(frame, ssbo_gva, ci, sl.entry_idx);
                        }
                        hit_2way = true;
                        break;
                    }
                }
                if (hit_2way) {
                    if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                    continue;
                }
                // O(log N) fast-path for compute SSBOs hitting an already-resident GPU-written range
                // or an already-checked large RO pool (avoids per-frame 32-256 MiB GMMU span walks!).
                bool found_persistent = false;
                uint32_t found_probed_sz = 0u;
                int32_t gw_hit_idx = -1;
                uint64_t gw_next_gva = 0ull;
                bool gw_point_bloom_miss = false;
                {
                    const uint32_t min_req = (explicit_sz != 0u) ? explicit_sz : 65536u;
                    bool fast_resolved = false;
                    if (defer_gw_sync && !gpu_written_ssbo_indices_.empty()) {
                        RefreshAllGwRanges();
                        if (all_gw_ranges_.empty() || ssbo_gva >= all_gw_max_e_) {
                            gw_next_gva = UINT64_MAX;
                        } else if (ssbo_gva < all_gw_min_g_) {
                            gw_next_gva = all_gw_min_g_;
                        } else if (!AllGwBloomMayContainPoint(ssbo_gva)) {
                            gw_point_bloom_miss = true;
                        } else {
                            size_t lo = 0, hi = all_gw_ranges_.size();
                            while (lo < hi) {
                                const size_t mid = (lo + hi) >> 1;
                                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                else hi = mid;
                            }
                            size_t ri = lo;
                            size_t best_ri = SIZE_MAX;
                            uint64_t best_span = UINT64_MAX;
                            bool best_exact = false;
                            uint64_t best_hit_span = UINT64_MAX;
                            bool best_hit_exact = false;
                            for (; ri < all_gw_ranges_.size(); ++ri) {
                                const auto& r = all_gw_ranges_[ri];
                                if (r.gva > ssbo_gva) break;
                                if (ssbo_gva < r.end && r.entry_idx < ssbo_entries_.size()) {
                                    const auto& ge = ssbo_entries_[r.entry_idx];
                                    if (!ge.gpu_written || ge.host_va[0] == 0) continue;
                                    found_persistent = true;
                                    const uint64_t span = r.end - r.gva;
                                    const bool exact = (r.gva == ssbo_gva);
                                    if (gw_hit_idx < 0 ||
                                        (exact && !best_hit_exact) ||
                                        (exact == best_hit_exact && span < best_hit_span)) {
                                        gw_hit_idx = static_cast<int32_t>(r.entry_idx);
                                        best_hit_span = span;
                                        best_hit_exact = exact;
                                    }
                                    const uint64_t off = ssbo_gva - r.gva;
                                    const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                    const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                         ge.probed_compute_span;
                                    if (bare_ok &&
                                        (avail >= min_req || (explicit_sz == 0u && off < 4096u && avail >= 256u))) {
                                        if (best_ri == SIZE_MAX ||
                                            (exact && !best_exact) ||
                                            (exact == best_exact && span < best_span)) {
                                            best_ri = ri;
                                            best_span = span;
                                            best_exact = exact;
                                        }
                                    }
                                }
                            }
                            if (best_ri != SIZE_MAX) {
                                const auto& r = all_gw_ranges_[best_ri];
                                auto& ge = ssbo_entries_[r.entry_idx];
                                gw_hit_idx = static_cast<int32_t>(r.entry_idx);
                                const uint64_t off = ssbo_gva - r.gva;
                                const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                ge.last_used_frame = cur_cs_frame32;
                                if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                                if (ge.UsesLargeShadow()) {
                                    bool any_created = false;
                                    const uint32_t shadow_req =
                                        (explicit_sz == 0u && b.is_written && ge.size <= kLargeShadowFullRangeMaxBytes)
                                            ? ((avail < kLargeShadowFullRangeMaxBytes) ? avail : kLargeShadowFullRangeMaxBytes)
                                            : min_req;
                                    const uint32_t chk_sz = (shadow_req < avail) ? shadow_req : avail;
                                    if (shadow_req <= kLargeShadowFullRangeMaxBytes) {
                                        any_created = EnsureLargeShadowRangeSafe(
                                            r.entry_idx, off, chk_sz, cur_cs_frame32,
                                            fastmem_base, translate_va, user, translate_span);
                                    } else {
                                        any_created = EnsureLargeShadowPageSafe(
                                            r.entry_idx, static_cast<uint32_t>(off >> kLargeSsboPageShift),
                                            cur_cs_frame32, fastmem_base, translate_va, user, translate_span);
                                    }
                                    if (!b.is_written && any_created && chk_sz <= 65536u &&
                                        ge.last_presync_frame != cur_cs_frame32) {
                                        SyncLargeShadowSubRange(r.entry_idx, off, chk_sz, fastmem_base,
                                                                translate_va, user, translate_span,
                                                                cur_cs_frame32);
                                    }
                                }
                                if (b.is_written) {
                                    ApplyComputeWriter(frame, ge, r.entry_idx, ci);
                                }
                                const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                          !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                if (ge.frame_explicit_frame != cur_cs_frame32) {
                                    ge.frame_explicit_frame = cur_cs_frame32;
                                    ge.frame_max_explicit_sz = 0u;
                                    ge.frame_had_unbounded = 0u;
                                }
                                if (trusted_exp) {
                                    const uint64_t eoff = off + explicit_sz;
                                    const uint32_t e32 = (eoff > ge.size) ? ge.size : static_cast<uint32_t>(eoff);
                                    if (e32 > ge.frame_max_explicit_sz) ge.frame_max_explicit_sz = e32;
                                    if (ge.gw_active_size > 0u && e32 > ge.gw_active_size) {
                                        ge.gw_active_size = 0u;
                                        ge.shrink_streak = 0u;
                                        all_gw_ranges_dirty_ = true;
                                    }
                                } else {
                                    ge.frame_had_unbounded = 1u;
                                    if (ge.gw_active_size > 0u) {
                                        ge.gw_active_size = 0u;
                                        ge.shrink_streak = 0u;
                                        all_gw_ranges_dirty_ = true;
                                    }
                                }
                                const uint64_t fhva = r.hva + off;
                                c.bound_ssbo_va[bi] = fhva;
                                c.bound_ssbo_sz[bi] = avail;
                                store_cs_ssbo(cs_ss, {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_pool_epoch_,
                                                    ssbo_gw_add_epoch_, ge.entry_gen,
                                                    static_cast<uint8_t>(b.is_written ? 1u : 0u),
                                                    static_cast<int32_t>(r.entry_idx), avail});
                                fast_resolved = true;
                            }
                            if (!found_persistent) {
                                gw_next_gva = (ri < all_gw_ranges_.size()) ? all_gw_ranges_[ri].gva : UINT64_MAX;
                            }
                        }
                    } else if (gpu_written_ssbo_indices_.empty()) {
                        gw_next_gva = UINT64_MAX;
                    }
                    // A writer from an earlier dispatch may overlap just
                    // one end of a cached reader. Its creation need not
                    // evict this entry or change the current frame tag.
                    // Check only actual RO hits against the existing index.
                    const auto can_reuse_ro = [&] {
                        return gpu_written_ssbo_indices_.empty() ||
                               (!all_gw_ranges_dirty_ && !OverlapsAllGwRanges(ssbo_gva, min_req));
                    };
                    if (!fast_resolved && !b.is_written) {
                        uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                        hh ^= hh >> 33;
                        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                        for (size_t pr = 0; pr < 64u; ++pr) {
                            const int32_t idx = ssbo_hash_[sl];
                            if (idx < 0) break;
                            auto& re = ssbo_entries_[static_cast<size_t>(idx)];
                            if (re.guest_va == ssbo_gva) {
                                found_persistent = true;
                                if (re.probed_compute_span) found_probed_sz = re.size;
                                const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                     re.probed_compute_span;
                                if (!re.gpu_written && bare_ok &&
                                    re.last_checked_frame == cur_cs_frame32 && re.size >= min_req && can_reuse_ro()) {
                                    re.last_used_frame = cur_cs_frame32;
                                    const uint32_t ret_s = (re.host_va[re.active_slot] != 0) ? re.active_slot : 0u;
                                    const uint64_t fhva = re.host_va[ret_s];
                                    if (fhva != 0) {
                                        c.bound_ssbo_va[bi] = fhva;
                                        c.bound_ssbo_sz[bi] = re.size;
                                        store_cs_ssbo(cs_ss, {ssbo_gva, fhva, re.size, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                            ssbo_gw_add_epoch_, re.entry_gen, 0u, idx, min_req});
                                        fast_resolved = true;
                                    }
                                }
                                break;
                            }
                            sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                        }
                    }
                    if (!fast_resolved && !b.is_written && !found_persistent) {
                        for (const uint32_t ridx : large_ro_ssbo_indices_) {
                            auto& le = ssbo_entries_[ridx];
                            if (le.gpu_written || le.size < 4u * 1024u * 1024u) continue;
                            if (ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                                const uint64_t off = ssbo_gva - le.guest_va;
                                const uint32_t avail = static_cast<uint32_t>(le.size - off);
                                if (avail >= min_req) {
                                    found_persistent = true;
                                    found_probed_sz = avail;
                                    if (le.last_checked_frame == cur_cs_frame32 &&
                                        (has_indirect || explicit_sz != 0u) && can_reuse_ro()) {
                                        le.last_used_frame = cur_cs_frame32;
                                        const uint32_t ret_s = (le.host_va[le.active_slot] != 0) ? le.active_slot : 0u;
                                        const uint64_t fhva = le.host_va[ret_s] + off;
                                        c.bound_ssbo_va[bi] = fhva;
                                        c.bound_ssbo_sz[bi] = avail;
                                        store_cs_ssbo(cs_ss, {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                            ssbo_gw_add_epoch_, le.entry_gen, 0u, static_cast<int32_t>(ridx), min_req});
                                        fast_resolved = true;
                                    }
                                }
                                break;
                            }
                        }
                    }
                    if (fast_resolved) {
                        if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                        continue;
                    }
                }
                uint32_t want_sz = 65536u;
                bool did_span_probe = false;
                const uint32_t existing_sz =
                    (explicit_sz != 0u) ? 0u
                                        : (found_probed_sz != 0u
                                               ? found_probed_sz
                                               : (b.is_written ? find_probed_ssbo_sz(ssbo_gva) : 0u));
                if (explicit_sz != 0u) {
                    want_sz = explicit_sz;
                } else if (existing_sz != 0u) {
                    // Steady-state already-probed hit in ssbo_hash_: skip 16-256 MiB GMMU span probe!
                    want_sz = existing_sz;
                } else if (has_indirect && !b.is_written && translate_span != nullptr) {
                    uint32_t covered_ro_avail = 0u;
                    for (const uint32_t ridx : large_ro_ssbo_indices_) {
                        const auto& le = ssbo_entries_[ridx];
                        if (!le.gpu_written && le.size >= 4u * 1024u * 1024u &&
                            ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                            covered_ro_avail = static_cast<uint32_t>((le.guest_va + le.size) - ssbo_gva);
                            break;
                        }
                    }
                    if (covered_ro_avail >= 65536u) {
                        want_sz = covered_ro_avail;
                    } else {
                    did_span_probe = true;
                    // Bounded pools (< 256 MiB) keep exact full size; unbounded general heaps (>= 256 MiB)
                    // anchor down to a 4 MiB boundary with a 48 MiB window so dynamic pointers coalesce.
                    constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                    constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                    const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxProbe, false);
                    if (total_c >= kMaxProbe) {
                        uint64_t anchor_gva = ssbo_gva;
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
                        if (anchor_ok) anchor_gva = cand_anchor;
                        const uint64_t aoff = ssbo_gva - anchor_gva;
                        uint32_t ahsz = 0;
                        const uint64_t ahva = ResolvePersistentSsbo(
                            fastmem_base, anchor_gva, kUnboundedWindow, false, translate_va, user, &ahsz, translate_span);
                        if (ahva != 0 && ahsz > aoff) {
                            mark_probed_ssbo(anchor_gva);
                            const uint64_t bhva = ahva + aoff;
                            const uint32_t bhsz = static_cast<uint32_t>(ahsz - aoff);
                            c.bound_ssbo_va[bi] = bhva;
                            c.bound_ssbo_sz[bi] = bhsz;
                            store_cs_ssbo(cs_ss, {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                ssbo_gw_add_epoch_, 0u, 0u, -1, 65536u});
                        }
                        continue;
                    }
                    if (total_c > want_sz) {
                        want_sz = static_cast<uint32_t>(total_c);
                    }
                    }
                } else if (has_indirect && b.is_written && translate_span != nullptr) {
                    // GPU-written table pointer with no size word. The 64 KiB default truncates it, so the
                    // writer spills into the next ssbo_pool_ slice (e.g. ~1.4 MiB vegetation instance tables).
                    // A pointer into an existing GPU-written entry keeps the default so it still aliases it.
                    // If a payload shader binds a small intra-page offset (e.g. +0x40 past the indirect header
                    // at +0x00) before the header is bound, include the page base so header and payload stay
                    // unified in one coherent ssbo_pool_ entry across both even and odd double-buffered frames.
                    bool covered = false;
                    RefreshAllGwRanges();
                    if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
                        AllGwBloomMayContainPoint(ssbo_gva)) {
                        size_t lo = 0, hi = all_gw_ranges_.size();
                        while (lo < hi) {
                            const size_t mid = (lo + hi) >> 1;
                            if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                            else hi = mid;
                        }
                        for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                            const auto& r = all_gw_ranges_[ri];
                            if (r.gva > ssbo_gva) break;
                            if (ssbo_gva < r.end) { covered = true; break; }
                        }
                    }
                    uint64_t alloc_gva = ssbo_gva;
                    uint64_t sub_off = 0;
                    if (!covered && (ssbo_gva & 0xFFFu) != 0 && (ssbo_gva & 0xFFFu) <= 0x200u) {
                        const uint64_t base_gva = ssbo_gva & ~0xFFFull;
                        uint64_t base_cg = 0;
                        const uint64_t base_cva = translate_span(base_gva, &base_cg, user);
                        if (base_cva >= 0x100000ull && base_cva < 0x4000000000ull &&
                            base_cg >= (ssbo_gva - base_gva)) {
                            bool base_overlap = false;
                            if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && base_gva < all_gw_max_e_ &&
                                AllGwBloomMayContainPoint(base_gva)) {
                                size_t lo = 0, hi = all_gw_ranges_.size();
                                while (lo < hi) {
                                    const size_t mid = (lo + hi) >> 1;
                                    if (all_gw_ranges_[mid].prefix_max_end <= base_gva) lo = mid + 1u;
                                    else hi = mid;
                                }
                                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                    const auto& r = all_gw_ranges_[ri];
                                    if (r.gva > ssbo_gva) break;
                                    if (base_gva < r.end) { base_overlap = true; break; }
                                }
                            }
                            if (!base_overlap) {
                                alloc_gva = base_gva;
                                sub_off = ssbo_gva - base_gva;
                            }
                        }
                    }
                    const bool is_scalar_dispatch =
                        (c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u && c.grid[2] == 1u &&
                         c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                    const uint64_t kMaxWr = is_scalar_dispatch ? (64ull * 1024) : (32ull * 1024 * 1024);
                    const uint64_t total_c = covered ? 0ull : probe_cs_span_cached(alloc_gva, kMaxWr, true);
                    if (total_c > want_sz) {
                        want_sz = static_cast<uint32_t>(total_c > kMaxWr ? kMaxWr : total_c);
                    }
                    if (sub_off != 0) {
                        uint32_t hsz = 0;
                        const uint64_t hva = ResolvePersistentSsbo(
                            fastmem_base, alloc_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span, defer_gw_sync,
                            false, false, false, false, c.before_pass_index);
                        if (hva != 0 && hsz > sub_off) {
                            mark_probed_ssbo(alloc_gva);
                            const int32_t wr_idx = b.is_written ? MarkComputeWrite(frame, alloc_gva, ci, -1) : -1;
                            const uint64_t bhva = hva + sub_off;
                            const uint32_t bhsz = static_cast<uint32_t>(hsz - sub_off);
                            c.bound_ssbo_va[bi] = bhva;
                            c.bound_ssbo_sz[bi] = bhsz;
                            const uint32_t wr_gen = (wr_idx >= 0 && static_cast<size_t>(wr_idx) < ssbo_entries_.size())
                                                        ? ssbo_entries_[static_cast<size_t>(wr_idx)].entry_gen : 0u;
                            store_cs_ssbo(cs_ss, {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_pool_epoch_,
                                                ssbo_gw_add_epoch_, wr_gen,
                                                static_cast<uint8_t>(b.is_written ? 1u : 0u), wr_idx, bhsz});
                        }
                        continue;
                    }
                    if (!covered) did_span_probe = true;
                } else if (!has_indirect && translate_span != nullptr) {
                    did_span_probe = true;
                    // Bare compute pointer: probe contiguous mapping up to 32 MiB
                    // (capped to 64 KiB for 1x1x1/1x1x1 scalar GPU->CPU feedback writes so they never swallow
                    // neighboring CPU dynamic UBO heaps into gpu_written aliasing!).
                    const uint64_t kMaxBare = static_cast<uint64_t>(bare_cap);
                    const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxBare, b.is_written);
                    if (total_c > want_sz) {
                        want_sz = static_cast<uint32_t>(total_c > kMaxBare ? kMaxBare : total_c);
                    }
                }
                const uint64_t t_sr0 = prof_comp ? TexProfNowNs() : 0ull;
                if (prof_comp) { pc_ssbo_probe += t_sr0 - t_b0; ++pn_ssbo_probe; }
                // Small transient read-only NVN SSBO misses that do not overlap any GPU-written
                // range or GPU copy destination are snapshotted straight into ubo_ring_ (ephemeral
                // per-frame bump), avoiding persistent ssbo_pool_ allocations and RO LRU churn!
                if (!b.is_written && !found_persistent && !is_bare_cs &&
                    explicit_sz >= 4u && explicit_sz <= 131072u && fastmem_base != nullptr) {
                    const uint32_t alloc_sz = ((explicit_sz < 256u ? 256u : explicit_sz) + 63u) & ~63u;
                    bool ovl_gw = false;
                    if (gw_next_gva != 0ull) {
                        ovl_gw = (ssbo_gva + alloc_sz > gw_next_gva);
                    } else if (gw_point_bloom_miss &&
                               ((ssbo_gva + alloc_sz - 1ull) >> 16) == (ssbo_gva >> 16)) {
                        ovl_gw = false;
                    } else {
                        RefreshAllGwRanges();
                        ovl_gw = OverlapsAllGwRanges(ssbo_gva, alloc_sz);
                    }
                    if (!ovl_gw && !OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                        uint64_t first_cg = 0u;
                        const uint64_t first_cva = translate_span
                                                       ? translate_span(ssbo_gva, &first_cg, user)
                                                       : translate_va(ssbo_gva, user);
                        if (first_cva >= 0x100000ull && first_cva < 0x4000000000ull) {
                            void* dcpu = nullptr;
                            uint64_t dhva = 0ull;
                            if (alloc_cs_ephem_ssbo(alloc_sz, &dcpu, &dhva) && dcpu != nullptr) {
                                uint8_t* dst = static_cast<uint8_t*>(dcpu);
                                size_t copied = 0u;
                                if (translate_span != nullptr) {
                                    while (copied < explicit_sz) {
                                        uint64_t cg = 0u;
                                        const uint64_t cva = (copied == 0u)
                                                                 ? (cg = first_cg, first_cva)
                                                                 : translate_span(ssbo_gva + copied, &cg, user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0u) break;
                                        const size_t rem = explicit_sz - copied;
                                        const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                        std::memcpy(dst + copied, fastmem_base + cva, take);
                                        if (capture_reads_) capture_reads_->Observe(cva, take);
                                        copied += take;
                                    }
                                } else {
                                    while (copied < explicit_sz) {
                                        const uint64_t g = ssbo_gva + copied;
                                        const uint64_t cva = (copied == 0u) ? first_cva : translate_va(g, user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
                                        const size_t pg_rem = 0x1000u - static_cast<size_t>(g & 0xFFFu);
                                        const size_t rem = explicit_sz - copied;
                                        const size_t take = (pg_rem < rem) ? pg_rem : rem;
                                        std::memcpy(dst + copied, fastmem_base + cva, take);
                                        if (capture_reads_) capture_reads_->Observe(cva, take);
                                        copied += take;
                                    }
                                }
                                if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                if (prof_comp) { pc_ssbo_res += TexProfNowNs() - t_sr0; ++pn_ssbo_res; }
                                c.bound_ssbo_va[bi] = dhva;
                                c.bound_ssbo_sz[bi] = alloc_sz;
                                cs_par_ephem_[0].push_back({ci, static_cast<uint16_t>(bi), alloc_sz, explicit_sz, ssbo_gva});
                                if (explicit_sz == alloc_sz) {
                                    store_cs_ssbo(cs_ss, {ssbo_gva, dhva, alloc_sz, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                        ssbo_gw_add_epoch_, 0u, 0u, -1, explicit_sz});
                                }
                                continue;
                            }
                        }
                    }
                }
                uint32_t hsz = 0;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, ssbo_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span,
                    defer_gw_sync, /*exact_size=*/false, /*is_xfb=*/false,
                    /*explicit_nvn=*/explicit_sz != 0u, false, c.before_pass_index);
                if (prof_comp) { pc_ssbo_res += TexProfNowNs() - t_sr0; ++pn_ssbo_res; }
                if (hva != 0) {
                    if (did_span_probe) {
                        if (gw_hit_idx >= 0 && static_cast<size_t>(gw_hit_idx) < ssbo_entries_.size()) {
                            ssbo_entries_[static_cast<size_t>(gw_hit_idx)].probed_compute_span = true;
                        }
                        if (hsz >= want_sz) mark_probed_ssbo(ssbo_gva);
                    }
                    const int32_t wr_idx = b.is_written ? MarkComputeWrite(frame, ssbo_gva, ci, gw_hit_idx) : gw_hit_idx;
                    const uint32_t wr_gen = (wr_idx >= 0 && static_cast<size_t>(wr_idx) < ssbo_entries_.size() &&
                                             ssbo_entries_[static_cast<size_t>(wr_idx)].gpu_written)
                                                ? ssbo_entries_[static_cast<size_t>(wr_idx)].entry_gen : 0u;
                    const bool slot_is_wr = (b.is_written || wr_gen != 0u);
                    int32_t slot_eidx = (wr_gen != 0u) ? wr_idx : -1;
                    uint32_t slot_egen = wr_gen;
                    if (!slot_is_wr && !ssbo_hash_.empty()) {
                        uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                        hh ^= hh >> 33;
                        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                        for (size_t pr = 0; pr < 64u; ++pr) {
                            const int32_t idx = ssbo_hash_[sl];
                            if (idx < 0) break;
                            const auto& re = ssbo_entries_[static_cast<size_t>(idx)];
                            if (re.guest_va == ssbo_gva && !re.gpu_written) {
                                slot_eidx = idx;
                                slot_egen = re.entry_gen;
                                break;
                            }
                            sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                        }
                    }
                    c.bound_ssbo_va[bi] = hva;
                    c.bound_ssbo_sz[bi] = hsz;
                    store_cs_ssbo(cs_ss, {ssbo_gva, hva, hsz, s_cs_epoch,
                                        slot_is_wr ? ssbo_pool_epoch_ : ssbo_ro_evict_epoch_,
                                        ssbo_gw_add_epoch_, slot_egen,
                                        static_cast<uint8_t>(slot_is_wr ? 1u : 0u),
                                        slot_eidx, explicit_sz ? explicit_sz : 65536u});
                }
            }
        } else if ((b.type == 2u || b.type == 3u || b.type == 4u || b.type == 5u) && has_tic) {
            auto read_cs_cbuf_u32 = [&](uint32_t cidx, uint32_t coff) -> uint32_t {
                uint32_t v = 0;
                const uint8_t* cp =
                    (cidx < 8u && coff + 4u <= c.cbuf_size[cidx])
                        ? TryMapCbufHostPtr(c.cbuf_gpu_va[cidx], coff, 4u)
                        : nullptr;
                if (cp != nullptr) {
                    std::memcpy(&v, cp, 4);
                } else if (cidx < 8u && c.guest_cbuf_va[cidx] != 0) {
                    ReadGuestBytesVa(fastmem_base, c.guest_cbuf_va[cidx] + coff, &v, 4u,
                                     [&](uint64_t g) { return translate_va(g, user); });
                }
                return v;
            };
            const uint32_t arr_cnt =
                ((b.type == 2u || b.type == 3u) && b.count > 1u)
                    ? ((b.count <= 256u) ? b.count : 256u)
                    : 1u;
            uint32_t arr_base_off = 0u;
            if (arr_cnt > 1u) {
                arr_base_off = static_cast<uint32_t>(cs_array_elems_.size());
                cs_array_elems_.resize(arr_base_off + (arr_cnt - 1u));
                cs_array_spans_.push_back(
                    {ci, static_cast<uint16_t>(bi), static_cast<uint16_t>(arr_cnt - 1u), arr_base_off});
            }
            for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
            const void*& out_tex = (ai == 0u) ? c.bound_tex[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].tex;
            uint64_t& out_sampler = (ai == 0u) ? c.bound_sampler[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].sampler;
            int16_t& out_rt_slot = (ai == 0u) ? c.bound_rt_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].rt_slot;
            int16_t& out_vol_slot = (ai == 0u) ? c.bound_vol_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].vol_slot;
            uint32_t handle = 0;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                struct CsHpCtx {
                    const decltype(read_cs_cbuf_u32)* rc;
                    const uint64_t* ssbos;
                    uint32_t ssbo_cnt;
                    const uint8_t* fastmem;
                    uint64_t (*tva)(uint64_t, void*);
                    void* tuser;
                } hctx{&read_cs_cbuf_u32, cs_ssbo_gva, cs_ssbo_cnt, fastmem_base, translate_va, user};
                handle = shader::descriptor::Resolve(
                    cp->handle_programs[b.handle_program],
                    [](uint32_t ci_hp, uint32_t co_hp, void* u) -> uint32_t {
                        return (*static_cast<CsHpCtx*>(u)->rc)(ci_hp, co_hp);
                    },
                    [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                        const auto* cx = static_cast<CsHpCtx*>(u);
                        if (sb >= cx->ssbo_cnt || cx->ssbos[sb] < 0x100000ull) return 0u;
                        const uint64_t cpu = cx->tva(cx->ssbos[sb] + off, cx->tuser);
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                        uint32_t v = 0;
                        std::memcpy(&v, cx->fastmem + cpu, 4);
                        return v;
                    },
                    &hctx, ai, fastmem_base, [&](uint64_t address) { return translate_va(address,user); });
            } else if (b.cbuf_index < 8u) {
                const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                handle = read_cs_cbuf_u32(b.cbuf_index, elem_off) << b.shift_left;
                if (b.has_secondary) {
                    handle |= (read_cs_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset) << b.sec_shift_left);
                }
            }
            const uint32_t tic_idx = handle & 0xFFFFFu;
            if (tic_idx >= 1048576u) continue;
            const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
            if (has_tsc) {
                const uint32_t tslot = tsc_idx & 1023u;
                if (s_cs_tsc[tslot].epoch == s_cs_epoch && s_cs_tsc[tslot].pool_va == cs_tsc_pool_key &&
                    s_cs_tsc[tslot].idx == tsc_idx) {
                    out_sampler = s_cs_tsc[tslot].sampler;
                } else {
                    uint32_t tsc[8]{};
                    bool got_tsc = false;
                    if (cs_tsc_snap_id != 0u) {
                        if (const uint8_t* sp = cs_snap_view->ReadEntry(true, cs_tsc_snap_id, c.tsc_pool_va, tsc_idx)) {
                            std::memcpy(tsc, sp, 32);
                            got_tsc = true;
                        }
                    }
                    if (!got_tsc) {
                        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                        if (tsc_off + 32ull <= last_cs_tsc_contig &&
                            tsc_pool_cpu >= 0x100000ull && tsc_off + 32ull <= 0x4000000000ull - tsc_pool_cpu) {
                            std::memcpy(tsc, fastmem_base + tsc_pool_cpu + tsc_off, 32);
                            got_tsc = true;
                        } else if (c.tsc_pool_va != 0ull) {
                            got_tsc = ReadGuestBytesFlex(
                                fastmem_base, c.tsc_pool_va + tsc_off, tsc, 32u, translate_span != nullptr,
                                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                                [&](uint64_t g) { return translate_va(g, user); });
                        }
                    }
                    if (got_tsc && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                        out_sampler = sh;
                        s_cs_tsc[tslot] = {cs_tsc_pool_key, tsc_idx, s_cs_epoch, sh};
                    }
                }
            }
            auto apply_cs_min_lod_clamp = [&](const CachedTexture* eff) {
                if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                VkSampler cs = VK_NULL_HANDLE;
                if (has_tsc) {
                    uint32_t tsc[8]{};
                    bool got_tsc = false;
                    if (cs_tsc_snap_id != 0u) {
                        if (const uint8_t* sp = cs_snap_view->ReadEntry(true, cs_tsc_snap_id, c.tsc_pool_va, tsc_idx)) {
                            std::memcpy(tsc, sp, 32);
                            got_tsc = true;
                        }
                    }
                    if (!got_tsc) {
                        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                        if (tsc_off + 32ull <= last_cs_tsc_contig &&
                            tsc_pool_cpu >= 0x100000ull && tsc_off + 32ull <= 0x4000000000ull - tsc_pool_cpu) {
                            std::memcpy(tsc, fastmem_base + tsc_pool_cpu + tsc_off, 32);
                            got_tsc = true;
                        } else if (c.tsc_pool_va != 0ull) {
                            got_tsc = ReadGuestBytesFlex(
                                fastmem_base, c.tsc_pool_va + tsc_off, tsc, 32u, translate_span != nullptr,
                                [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                                [&](uint64_t g) { return translate_va(g, user); });
                        }
                    }
                    if (got_tsc && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                        cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                    }
                }
                if (cs == VK_NULL_HANDLE) {
                    cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                }
                out_sampler = reinterpret_cast<uint64_t>(cs);
            };
            const uint32_t cs_tic_key =
                tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                ((b.type == 3u) ? (1u << 21) : 0u) | (c.is_maxwell_sass ? (1u << 22) : 0u);
            const uint32_t cs_tslot =
                (tic_idx ^ ((b.tex_type == 3u) ? 1024u : 0u) ^ ((b.type == 3u) ? 512u : 0u) ^
                 (c.is_maxwell_sass ? 256u : 0u)) & 2047u;
            if ((b.type == 2u || b.type == 3u) &&
                s_cs_tic[cs_tslot].epoch == s_cs_tic_epoch &&
                s_cs_tic[cs_tslot].pool_va == cs_tic_pool_key &&
                s_cs_tic[cs_tslot].idx == cs_tic_key &&
                s_cs_tic[cs_tslot].tex != nullptr) {
                const auto& ct = s_cs_tic[cs_tslot];
                const bool st_rt_needs_seed =
                    (b.type == 3u && ct.rt_slot >= 0 && static_cast<uint32_t>(ct.rt_slot) < rt_pool_active_ &&
                     rt_pool_[ct.rt_slot].cpu_seeded_storage);
                if (!st_rt_needs_seed) {
                    if (b.type == 2u) {
                        if (b.tex_type == 3u && ct.tex->view_is_2d && ct.tex->view_2d_array == VK_NULL_HANDLE) {
                            tex_cache_.Ensure2dArrayView(ct.tex);
                        }
                        apply_cs_min_lod_clamp(ct.tex);
                    }
                    out_tex = ct.tex;
                    out_rt_slot = ct.rt_slot;
                    out_vol_slot = ct.vol_slot;
                    if (ct.vol_slot >= 0 && static_cast<uint32_t>(ct.vol_slot) < vol_pool_active_) {
                        vol_pool_[ct.vol_slot].last_used_frame = gpu_submit_seq_ + 1ull;
                        if (b.type == 3u && (b.is_written || !b.is_read)) {
                            vol_pool_[ct.vol_slot].last_write_frame = gpu_submit_seq_ + 1ull;
                        }
                    } else if (ct.rt_slot >= 0 && static_cast<uint32_t>(ct.rt_slot) < rt_pool_active_) {
                        rt_pool_[ct.rt_slot].last_used_frame = gpu_submit_seq_ + 1ull;
                        if (b.type == 3u && (b.is_written || !b.is_read)) {
                            rt_pool_[ct.rt_slot].cpu_seeded_storage = false;
                            rt_pool_[ct.rt_slot].cpu_seed_dirty = false;
                        }
                    }
                    continue;
                }
            }
            uint32_t tic[8]{};
            bool got_tic = false;
            if (cs_tic_snap_id != 0u) {
                if (const uint8_t* sp = cs_snap_view->ReadEntry(false, cs_tic_snap_id, c.tic_pool_va, tic_idx)) {
                    std::memcpy(tic, sp, 32);
                    got_tic = true;
                }
            }
            if (!got_tic) {
                const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ull;
                if (tic_off + 32ull <= last_cs_tic_contig &&
                    tic_pool_cpu >= 0x100000ull && tic_off + 32ull <= 0x4000000000ull - tic_pool_cpu) {
                    const uint64_t tic_entry_cpu = tic_pool_cpu + tic_off;
                    if (capture_reads_) capture_reads_->Observe(tic_entry_cpu, 32);
                    std::memcpy(tic, fastmem_base + tic_entry_cpu, 32);
                } else if (c.tic_pool_va != 0ull &&
                           ReadGuestBytesFlex(
                               fastmem_base, c.tic_pool_va + tic_off, tic, 32u, translate_span != nullptr,
                               [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                               [&](uint64_t g) { return translate_va(g, user); },
                               [&](uint64_t cpu, size_t n) { if (capture_reads_) capture_reads_->Observe(cpu, n); })) {
                    got_tic = true;
                } else {
                    continue;
                }
            }
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            if (b.type == 4u || b.type == 5u) {
                const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u,
                                                                b.type == 4u && b.tex_type != 0u);
                uint32_t hsz = 0;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span, defer_gw_sync,
                    false, false, false, false, c.before_pass_index);
                if (hva != 0) {
                    if (b.type == 5u) (void)MarkComputeWrite(frame, tb.gva, ci, -1);
                    c.bound_ssbo_va[bi] = hva;
                    c.bound_ssbo_sz[bi] = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    c.bound_sampler[bi] = static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt));
                }
                continue;
            }
            if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > kMaxRtDimW || height > kMaxRtDimH) continue;

            bool matched = false;
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t cs_swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            auto pick_storage_fmt = [&]() -> VkFormat {
                const VkFormat mapped = TicFormatToStorageVk(tic_fmt, comp_type, cs_swizzle_bits);
                return (mapped != VK_FORMAT_UNDEFINED) ? mapped : VK_FORMAT_R16G16B16A16_SFLOAT;
            };
            const bool is_2d_storage = (tex_type == 1u || tex_type == 7u);
            const VkFormat want_storage_fmt = pick_storage_fmt();
            const uint32_t cs_hdr_ver = (tic[2] >> 21) & 7u;
            const bool cs_block_linear = (cs_hdr_ver == 3u || cs_hdr_ver == 4u);
            // 2D face+mip views into a compute-generated cubemap (Tegra encodes tt=1, depth=6,
            // gva = cube_base + face * face_stride, min_mip = max_mip = mip) must route directly
            // into vol_pool_'s 6-layer cubemap cube_face_mip_views[face][mip], not disconnected 2D RTs.
            const uint32_t cs_cube_side = (tex_type == 1u && cs_block_linear)
                                              ? CubeSide(width, height, SurfaceFormatBpp(want_storage_fmt))
                                              : 0u;
            const bool has_cube_vol = !vol_cube_slots_.empty();
            if (tex_type == 1u && cs_block_linear && cs_cube_side >= 1u && cs_cube_side <= 512u &&
                has_cube_vol) {
                const uint32_t base_mip = tic[7] & 0xFu;
                const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t tws_g = (tic[3] >> 10) & 7u;
                const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                const uint32_t bpp_g = SurfaceFormatBpp(want_storage_fmt);
                TegraMipLevelInfo cmi[16]{};
                size_t tic_stride = 0u;
                if (bpp_g > 0u) {
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, cmi, &tic_stride);
                }
                auto bind_cube_face_mip = [&](uint32_t vs, uint32_t face, uint32_t mip) -> bool {
                    auto& vl = vol_pool_[vs];
                    if (face >= 24u || face >= vl.array_layers || mip >= 8u || mip >= vl.mip_levels ||
                        vl.cube_face_mip_table == nullptr || vl.cube_face_mip_views[face][mip] == VK_NULL_HANDLE) {
                        return false;
                    }
                    out_tex = &vl.cube_face_mip_table->tex[face][mip];
                    out_vol_slot = static_cast<int16_t>(vs);
                    vl.last_used_frame = gpu_submit_seq_ + 1ull;
                    if (b.type == 3u) {
#ifndef MARIACHII_PUBLIC_BUILD
                        if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && mip >= 2u) {
                            static uint32_t s_cube_cfm_log = 0u;
                            if (s_cube_cfm_log < 64u) {
                                ++s_cube_cfm_log;
                                platform::Log("cube_wr: [BIND_CUBE_FACE_MIP] slot=%u va=0x%llx tt=%u w=%u face=%u mip=%u cs=0x%llx",
                                              vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                              vl.width, face, mip, static_cast<unsigned long long>(c.code_va));
                            }
                        }
#endif
                        vl.layer_used_mask |= static_cast<uint16_t>(1u << (face < 16u ? face : 15u));
                        vl.MarkLayerMipWritten(face, mip);
                    } else {
                        s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                              static_cast<const CachedTexture*>(out_tex),
                                              out_rt_slot, out_vol_slot};
                    }
                    matched = true;
                    return true;
                };
                for (const uint32_t vs : vol_cube_slots_) {
                    auto& vl = vol_pool_[vs];
                    if (vl.image == VK_NULL_HANDLE || vl.gpu_va == 0ull || vl.cube_face_mip_table == nullptr) continue;
                    if (vl.format != want_storage_fmt) continue;
                    if (vl.layer_stride == 0ull && tex_gva == vl.gpu_va && base_mip == 0u &&
                        vl.width == cs_cube_side && vl.height == cs_cube_side && tic_stride > 0u) {
                        vl.layer_stride = tic_stride;
                    }
                    const uint64_t eff_stride = (vl.layer_stride != 0ull) ? vl.layer_stride : static_cast<uint64_t>(tic_stride);
                    if (eff_stride == 0ull || tex_gva < vl.gpu_va) continue;
                    const uint64_t rel = tex_gva - vl.gpu_va;
                    if (rel >= static_cast<uint64_t>(vl.array_layers) * eff_stride) continue;
                    const uint32_t face = static_cast<uint32_t>(rel / eff_stride);
                    const uint64_t in_face = rel % eff_stride;
                    if (vl.face_bytes != 0ull && in_face >= vl.face_bytes) continue;
                    uint32_t target_mip = UINT32_MAX;
                    if (in_face == 0ull) {
                        const bool full_face_dim = (vl.width == cs_cube_side && vl.height == cs_cube_side);
                        const bool sub_mip_dim = (std::max(1u, vl.width >> base_mip) == cs_cube_side &&
                                                  std::max(1u, vl.height >> base_mip) == cs_cube_side);
                        if (base_mip < vl.mip_levels && base_mip < 8u && (full_face_dim || sub_mip_dim)) {
                            target_mip = base_mip;
                        }
                    } else if (vl.mip_levels > 1u) {
                        const uint32_t nm = std::min(vl.mip_levels, 8u);
                        for (uint32_t m = 1u; m < nm; ++m) {
                            if (in_face != vl.cube_offsets[m]) continue;
                            const uint32_t eff_m = m + base_mip;
                            if (eff_m < nm &&
                                std::max(1u, vl.width >> eff_m) == cs_cube_side &&
                                std::max(1u, vl.height >> eff_m) == cs_cube_side) {
                                target_mip = eff_m;
                                break;
                            }
                        }
                    }
                    if (target_mip != UINT32_MAX && bind_cube_face_mip(vs, face, target_mip)) {
                        if (vl.layer_stride == 0ull) vl.layer_stride = eff_stride;
                        break;
                    }
                }
                if (!matched && b.type == 3u && width == height && width >= 4u &&
                    (depth == 6u || depth == 12u) && tic_stride > 0u) {
                    const uint32_t cube_tt = (depth == 12u) ? 8u : 3u;
                    const uint32_t cube_d = (depth == 12u) ? 2u : 1u;
                    const int vs = FindOrAllocVolSlot(tex_gva, width, height, cube_d, cube_tt, want_storage_fmt, tic_stride, nmip_g);
                    if (vs >= 0) {
                        auto& vl = vol_pool_[vs];
                        vl.layer_stride = tic_stride;
                        const uint32_t nm_copy = std::min({vl.mip_levels, nmip_g, 8u});
                        for (uint32_t m = 0u; m < nm_copy; ++m) vl.cube_offsets[m] = static_cast<uint32_t>(cmi[m].src_offset);
                        uint64_t fb = cmi[nm_copy - 1u].src_offset + cmi[nm_copy - 1u].src_bytes;
                        if (fb > tic_stride) fb = tic_stride;
                        vl.face_bytes = fb;
                        BloomInsert(vol_va_bloom_, tex_gva);
                        const uint64_t cube_end = tex_gva + static_cast<uint64_t>(vl.array_layers) * tic_stride;
                        bool retired_rt = false;
                        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                            auto& rts = rt_pool_[rs];
                            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                            if (rts.width != width || rts.height != height) continue;
                            if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                            RetireRtSlot(rs, gpu_submit_seq_ + 1ull);
                            retired_rt = true;
                        }
                        if (retired_rt) {
                            std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                            rt_live_count_ = 0;
                            for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                    BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                    if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                }
                            }
                        }
                        RebuildImageRegistry();
                        bind_cube_face_mip(static_cast<uint32_t>(vs), 0u, base_mip);
                    }
                }
                if (matched) continue;
            }
            const bool cs_srgb = ((tic[4] >> 22) & 1u) != 0;
            const VkFormat want_cs_vk = (b.type == 3u)
                                            ? ((b.img_format == 8u && ctx_->has_image_atomic_int64)
                                                   ? VK_FORMAT_R64_UINT
                                                   : want_storage_fmt)
                                            : TicFormatToRtVk(tic_fmt, comp_type, cs_srgb);
            const uint32_t cs_max_mip = (tic[3] >> 28) & 0xFu;
            const uint32_t cs_max_lod = (tic[7] >> 4) & 0xFu;
            const bool is_2d_mip_vol =
                (tex_type == 1u || tex_type == 7u) && cs_max_mip > 0u &&
                width >= 2u && height >= 2u && width <= 4096u && height <= 4096u;
            const bool use_vol_pool =
                (tex_type == 2u || tex_type == 3u || tex_type == 5u || tex_type == 8u) ||
                (is_2d_mip_vol && (b.type == 3u || BloomMayContain(vol_va_bloom_, tex_gva))) ||
                ((tex_type == 1u || tex_type == 7u) && (b.type == 2u || b.type == 3u) &&
                 (BloomMayContain(vol_va_bloom_, tex_gva) || (depth == 1u && vol_pool_active_ > 0u)));
            (void)is_2d_storage;
            if (use_vol_pool) {
                const uint32_t base_mip = tic[7] & 0xFu;
                auto bind_vol = [&](uint32_t vs) {
                    if (b.type == 3u) {
                        const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                            vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE)
                                               ? base_mip : 0u;
                        if (m < vol_pool_[vs].mip_levels && m < 8u) {
#ifndef MARIACHII_PUBLIC_BUILD
                            if ((vol_pool_[vs].tex_type == 3u || vol_pool_[vs].tex_type == 8u) &&
                                vol_pool_[vs].width == 256u && m >= 2u) {
                                static uint32_t s_cube_bv_log = 0u;
                                if (s_cube_bv_log < 64u) {
                                    ++s_cube_bv_log;
                                    platform::Log("cube_wr: [BIND_VOL] slot=%u va=0x%llx tt=%u w=%u mip=%u cs=0x%llx",
                                                  vs, static_cast<unsigned long long>(vol_pool_[vs].gpu_va),
                                                  vol_pool_[vs].tex_type, vol_pool_[vs].width, m,
                                                  static_cast<unsigned long long>(c.code_va));
                                }
                            }
#endif
                            vol_pool_[vs].MarkAllLayersMipWritten(m);
                        }
                        const VkFormat v_unorm = tegra::SrgbToUnormAlias(vol_pool_[vs].format);
                        if (v_unorm != VK_FORMAT_UNDEFINED && v_unorm != vol_pool_[vs].format && vol_pool_[vs].supports_storage) {
                            const CachedTexture* st_tex = GetVolSwizzledView(
                                vol_pool_[vs],
                                (vol_pool_[vs].mip_views[m] != VK_NULL_HANDLE) ? SurfaceViewVariant::VolMip
                                                                               : SurfaceViewVariant::Default,
                                m, false, 0u, tic_fmt, true, v_unorm, 0u, 0u, /*for_storage=*/true);
                            out_tex = (st_tex != nullptr) ? st_tex : fallback_tex_;
                        } else if (!vol_pool_[vs].supports_storage) {
                            out_tex = fallback_tex_;
                        } else {
                            out_tex = (vol_pool_[vs].mip_views[m] != VK_NULL_HANDLE)
                                          ? &vol_pool_[vs].mip_tex[m] : &vol_pool_[vs].tex;
                        }
                    } else {
                        const bool single_mip_2d =
                            (tex_type == 1u || tex_type == 7u) && vol_pool_[vs].mip_levels > 1u &&
                            base_mip == cs_max_lod && base_mip < vol_pool_[vs].mip_levels &&
                            base_mip < 8u && vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE;
                        const SurfaceViewVariant vv =
                            single_mip_2d
                                ? SurfaceViewVariant::VolMip
                                : ((tex_type == 8u && vol_pool_[vs].cube_array_view != VK_NULL_HANDLE)
                                       ? SurfaceViewVariant::CubeArray
                                       : ((tex_type == 3u && vol_pool_[vs].cube_view != VK_NULL_HANDLE)
                                              ? SurfaceViewVariant::Cube
                                              : SurfaceViewVariant::Default));
                        const uint32_t vmip = single_mip_2d ? base_mip : 0u;
                        uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                        DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                        const CachedTexture* vtex = GetVolSwizzledView(
                            vol_pool_[vs], vv, vmip, false, cs_swizzle_bits, tic_fmt, true, want_cs_vk,
                            tic_base_mip, tic_mip_count);
                        out_tex = (vtex != nullptr) ? vtex : &vol_pool_[vs].tex;
                    }
                    vol_pool_[vs].last_used_frame = gpu_submit_seq_ + 1ull;
                    if (b.type == 3u && (b.is_written || !b.is_read)) {
                        vol_pool_[vs].last_write_frame = gpu_submit_seq_ + 1ull;
                    }
                    out_vol_slot = static_cast<int16_t>(vs);
                    matched = true;
                };
                if (b.type == 2u && tex_type == 3u) {
                    const uint64_t cube_cva = (image_registry_.HasAnyCpuVa() && translate_va != nullptr)
                                                  ? translate_va(tex_gva, user)
                                                  : 0ull;
                    out_tex = ResolveSingleCubeMip(
                        tic, gpu_submit_seq_ + 1ull, &out_vol_slot, true, nullptr,
                        (cube_cva >= 0x100000ull && cube_cva < 0x4000000000ull) ? cube_cva : 0ull);
                    matched = out_tex != nullptr;
                }
                if (!matched && BloomMayContain(vol_va_bloom_, tex_gva)) {
                    uint32_t best_vs = UINT32_MAX;
                    uint64_t best_frame = 0ull;
                    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                        if (vol_pool_[vs].image == VK_NULL_HANDLE) continue;
                        if (vol_pool_[vs].gpu_va == tex_gva &&
                            ImageRegistry::VolSlotMatchesComputeTic(
                                vol_pool_[vs].tex_type, vol_pool_[vs].width, vol_pool_[vs].height,
                                vol_pool_[vs].depth, tex_type, width, height, depth,
                                vol_pool_[vs].format, want_cs_vk, tic_fmt, b.type == 3u,
                                vol_pool_[vs].is_4bpp_mutable)) {
                            if (best_vs == UINT32_MAX || vol_pool_[vs].last_used_frame >= best_frame) {
                                best_vs = vs;
                                best_frame = vol_pool_[vs].last_used_frame;
                            }
                            continue;
                        }
                        if (best_vs == UINT32_MAX &&
                            vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u &&
                            vol_pool_[vs].width == 128u && vol_pool_[vs].height == 128u &&
                            tex_gva == vol_pool_[vs].gpu_va + 0x84000ull && b.type == 3u) {
                            const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                                vol_pool_[vs].mip_views_hi[base_mip] != VK_NULL_HANDLE)
                                                   ? base_mip : 0u;
                            if (vol_pool_[vs].mip_views_hi[m] != VK_NULL_HANDLE) {
                                if (m < vol_pool_[vs].mip_levels && m < 8u) {
                                    vol_pool_[vs].MarkLayerRangeMipWritten(6u, 6u, m);
                                }
                                vol_pool_[vs].last_used_frame = gpu_submit_seq_ + 1ull;
                                vol_pool_[vs].last_write_frame = gpu_submit_seq_ + 1ull;
                                out_tex = &vol_pool_[vs].mip_tex_hi[m];
                                out_vol_slot = static_cast<int16_t>(vs);
                                matched = true;
                                break;
                            }
                        }
                    }
                    if (!matched && best_vs != UINT32_MAX) {
                        if (tex_type == 2u && cs_block_linear) {
                            auto& v3d = vol_pool_[best_vs];
                            if (v3d.z_block_depth == 0u || v3d.z_slab_stride == 0ull) {
                                v3d.z_block_depth = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                            }
                        }
                        bind_vol(best_vs);
                    }
                }
                // Route single-slice compute reads/writes targeting a layer inside an already-promoted
                // multi-layer 2D-Array vol_pool_ target directly into that layer (zero duplicate slices).
                if (!matched && (tex_type == 5u || tex_type == 1u) && depth == 1u && vol_pool_active_ > 0u) {
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image == VK_NULL_HANDLE || vl.tex_type != 5u ||
                            vl.array_layers < 2u || vl.layer_stride == 0ull) continue;
                        if (vl.width != width || vl.height != height || vl.format != want_storage_fmt) continue;
                        if (tex_gva < vl.gpu_va) continue;
                        const uint64_t rel = tex_gva - vl.gpu_va;
                        if (rel >= static_cast<uint64_t>(vl.array_layers) * vl.layer_stride) continue;
                        if ((rel % vl.layer_stride) != 0ull) continue;
                        const uint32_t lyr = static_cast<uint32_t>(rel / vl.layer_stride);
                        bool allow_sub = (base_mip < vl.mip_levels);
                        if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                            bool hot_ok = false;
                            uint32_t hot_dec = 0u;
                            MARIACHII_HOT_CALL_GUARDED(
                                hot::HotSlot::ResolvePolicy, hot::HotResolveOps,
                                hot::HotReaderId::RenderThread, should_route_vol_subslice,
                                hot_ok, hot_dec, tex_gva, vl.gpu_va, width, height,
                                lyr, base_mip, vl.mip_levels, (b.type == 3u) ? 1u : 0u);
                            if (hot_ok && hot_dec == 2u) allow_sub = false;
                        }
                        if (!allow_sub) continue;
                        const uint32_t m = base_mip;
                        const uint32_t mc = (b.type == 3u)
                            ? 1u
                            : ((base_mip == 0u && cs_max_lod > 0u) ? vl.mip_levels : 1u);
                        const bool as_arr = (tex_type == 5u) || (b.tex_type == 3u);
                        const CachedTexture* sv = GetOrCreateVolSubSliceView(vl, lyr, m, mc, as_arr);
                        if (sv != nullptr) {
                            vl.last_used_frame = gpu_submit_seq_ + 1ull;
                            if (b.type == 3u && m < 8u && m < vl.mip_levels) {
                                vl.layer_used_mask |= static_cast<uint16_t>(1u << (lyr < 16u ? lyr : 15u));
                                vl.MarkLayerMipWritten(lyr, m);
                            }
                            out_tex = sv;
                            out_vol_slot = static_cast<int16_t>(vs);
                            matched = true;
                            break;
                        }
                    }
                }
                // Promote multi-face cubemaps whose 2D faces live in rt_pool_ (e.g. restored history
                // or prior render-target faces) into a vol_pool_ cubemap when sampled by compute.
                if (!matched && b.type == 2u && (tex_type == 3u || tex_type == 8u) &&
                    width == height && width >= 4u && width <= 512u && depth >= 1u && depth <= 4u) {
                    const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_g = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                    const bool cs_cube_srgb = ((tic[4] >> 22) & 1u) != 0;
                    const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, cs_cube_srgb);
                    const uint32_t bpp_g = SurfaceFormatBpp(tic_vk_fmt);
                    TegraMipLevelInfo tmi[16]{};
                    size_t tic_stride = 0u;
                    if (bpp_g > 0u) {
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
                    }
                    if (tic_stride > 0u) {
                        const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
                        VkFormat cube_fmt = tic_vk_fmt;
                        bool found_rt_cube = false;
                        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                            const auto& rts = rt_pool_[rs];
                            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                            if (rts.width != width || rts.height != height) continue;
                            if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                                      rts.view_r32_uint != VK_NULL_HANDLE,
                                                      rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                            if (((rts.rt_va - tex_gva) % tic_stride) == 0ull) {
                                cube_fmt = rts.vk_fmt;
                                found_rt_cube = true;
                                break;
                            }
                        }
                        if (found_rt_cube) {
                            const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, cube_fmt, tic_stride, nmip_g);
                            if (vs >= 0) {
                                auto& vl = vol_pool_[vs];
                                vl.layer_stride = tic_stride;
                                const uint32_t nm_copy = std::min({vl.mip_levels, nmip_g, 8u});
                                for (uint32_t m = 0u; m < nm_copy; ++m) vl.cube_offsets[m] = static_cast<uint32_t>(tmi[m].src_offset);
                                uint64_t fb = tmi[nm_copy - 1u].src_offset + tmi[nm_copy - 1u].src_bytes;
                                if (fb > tic_stride) fb = tic_stride;
                                vl.face_bytes = fb;
                                bool migrated_any = false;
                                bool retired_any = false;
                                for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                    auto& rts = rt_pool_[rs];
                                    if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                    if (rts.width != width || rts.height != height) continue;
                                    if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, cube_fmt, tic_fmt, false,
                                                              rts.view_r32_uint != VK_NULL_HANDLE,
                                                              rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                                    if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                                    const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - tex_gva) / tic_stride);
                                    if (face_idx < vl.array_layers && rts.ever_rendered &&
                                        rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                                        EnsureTextureUpload(cb_open);
                                        if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                                            const VkImageSubresourceRange vrng = vl.FullRange();
                                            VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                        0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                            if (ctx_->CmdClearColorImage != nullptr) {
                                                VkClearColorValue cv{};
                                                ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                                            }
                                            vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                        }
                                        if (rts.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                                            const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                                            VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                                                        VK_ACCESS_TRANSFER_READ_BIT, rts.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts.image, rrng};
                                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                                            rts.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                        }
                                        VkImageCopy ic{};
                                        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, face_idx, 1u};
                                        ic.extent = {width, height, 1u};
                                        ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                           vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);
                                        vl.MarkLayerMipWritten(face_idx, 0u);
                                        migrated_any = true;
                                    }
                                    RetireRtSlot(rs, gpu_submit_seq_ + 1ull);
                                    retired_any = true;
                                }
                                if (migrated_any) {
                                    const VkImageSubresourceRange vrng = vl.FullRange();
                                    VkImageMemoryBarrier to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                             0, 0, nullptr, 0, nullptr, 1, &to_ro);
                                    vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                }
                                if (retired_any) {
                                    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                    rt_live_count_ = 0;
                                    for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                        if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                            BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                            if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                        }
                                    }
                                }
                                BloomInsert(vol_va_bloom_, tex_gva);
                                RebuildImageRegistry();
                                bind_vol(static_cast<uint32_t>(vs));
                            }
                        }
                    }
                }
                if (!matched && b.type == 3u && ((tex_type != 1u && tex_type != 7u) || is_2d_mip_vol)) {
                    const VkFormat vfmt = pick_storage_fmt();
                    size_t arr_stride = 0u;
                    if (tex_type == 5u && cs_block_linear) {
                        const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_g = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                        const uint32_t bpp_g = SurfaceFormatBpp(vfmt);
                        TegraMipLevelInfo ami[16]{};
                        if (bpp_g > 0u) {
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, ami, &arr_stride);
                        }
                    }
                    const uint32_t req_mips = is_2d_mip_vol
                                                  ? (cs_max_mip + 1u)
                                                  : ((tex_type == 3u || tex_type == 8u)
                                                         ? (cs_max_mip > 0u ? (cs_max_mip + 1u) : 0u)
                                                         : 1u);
                    const uint32_t tic_bd = (tex_type == 2u)
                                                ? std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u)
                                                : 1u;
                    const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, vfmt, arr_stride, req_mips, tic_bd);
                    if (vs >= 0) {
                        const uint64_t tcva = (translate_va && tex_gva >= 0x100000ull) ? translate_va(tex_gva, user) : 0ull;
                        vol_pool_[vs].cpu_va = (tcva >= 0x100000ull && tcva < 0x4000000000ull) ? tcva : 0ull;
                        if (is_2d_mip_vol && BloomMayContain(rt_va_bloom_, tex_gva)) {
                            bool unlinked_rt = false;
                            const uint32_t vbpp = SurfaceFormatBpp(vfmt);
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                auto& rt = rt_pool_[rs];
                                if (rt.image == VK_NULL_HANDLE || rt.rt_va != tex_gva) continue;
                                if (GobPaddedDimScore(rt.width, rt.height, width, height, vbpp) >= 256u) continue;
                                if (!SurfaceFmtCompatible(rt.vk_fmt, rt.is_srgb, vfmt, tic_fmt, true,
                                                          rt.view_r32_uint != VK_NULL_HANDLE,
                                                          rt.view_e5b9g9r9 != VK_NULL_HANDLE)) {
                                    continue;
                                }
                                rt.rt_va = 0ull;
                                rt.tex.gpu_va = 0ull;
                                rt.tex_unorm.gpu_va = 0ull;
                                rt.tex_e5b9g9r9.gpu_va = 0ull;
                                rt.tex_r32_uint.gpu_va = 0ull;
                                rt.tex_r64_uint.gpu_va = 0ull;
                                rt.tex_rgba_storage.gpu_va = 0ull;
                                rt.tex_srgb.gpu_va = 0ull;
                                unlinked_rt = true;
                            }
                            if (unlinked_rt) {
                                ++rt_struct_epoch_;
                                std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                rt_live_count_ = 0;
                                for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                    if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                        BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                        if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                    }
                                }
                            }
                        }
                        if (arr_stride > 0u && vol_pool_[vs].layer_stride == 0ull) {
                            vol_pool_[vs].layer_stride = static_cast<uint64_t>(arr_stride);
                        }
                        BloomInsert(vol_va_bloom_, tex_gva);
                        if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                            BloomInsert(vol_va_bloom_, tex_gva + 0x84000ull);
                        }
                        RebuildImageRegistry();
                        if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                        bind_vol(static_cast<uint32_t>(vs));
                    }
                }
                if (matched) {
                    if (b.type == 2u && out_tex != nullptr) {
                        s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                              static_cast<const CachedTexture*>(out_tex),
                                              out_rt_slot, out_vol_slot};
                    }
                    continue;
                }
            }
            if (b.type == 3u && tex_type != 1u && tex_type != 7u) continue;
            const bool cs_img_wr = (b.type == 3u) && (b.is_written || !b.is_read);
            const bool cs_img_ro = (b.type == 3u) && b.is_read && !b.is_written;
            auto upload_guest_storage_rt = [&](uint32_t s, uint64_t* out_src_bytes) -> bool {
                if (s >= rt_pool_active_ || rt_pool_[s].image == VK_NULL_HANDLE || fastmem_base == nullptr) {
                    return false;
                }
                struct SpanWrap {
                    uint64_t (*fn)(uint64_t, void*);
                    void* u;
                } wrap{translate_va, user};
                auto fb_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                    const auto* w = static_cast<const SpanWrap*>(u);
                    if (out_c) *out_c = 0x1000ull - (gva & 0xFFFull);
                    return w->fn(gva, w->u);
                };
                const TextureMapping tmap{
                    fastmem_base,
                    translate_span ? translate_span : +fb_span,
                    translate_span ? user : static_cast<void*>(&wrap),
                    capture_reads_
                };
                const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t tws = (tic[3] >> 10) & 7u;
                const uint32_t lin_pitch = (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u))
                                               ? ((tic[3] & 0xFFFFu) << 5)
                                               : 0u;
                const bool maxwell_gob =
                    (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                EnsureTextureUpload(cb_open);
                bool st_full = false;
                bool ok = tex_cache_.UploadGuest2DToImage(
                    upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                    cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                    tmap, &st_full, out_src_bytes);
                if (!ok && st_full && cb_open) {
                    FlushTextureUpload(cb_open);
                    EnsureTextureUpload(cb_open);
                    st_full = false;
                    ok = tex_cache_.UploadGuest2DToImage(
                        upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                        cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                        tmap, &st_full, out_src_bytes);
                }
                return ok;
            };
            auto guest_range_dirty = [&](uint64_t gva, uint64_t span_bytes) -> bool {
                if (!HasDirtyPageTracking() || span_bytes == 0ull) return true;
                uint64_t done = 0ull;
                while (done < span_bytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cpu = translate_span
                                             ? translate_span(gva + done, &contig, user)
                                             : translate_va(gva + done, user);
                    if (!translate_span) contig = 0x1000ull - ((gva + done) & 0xFFFull);
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const uint64_t take = (span_bytes - done < contig) ? (span_bytes - done) : contig;
                        if (IsDirtyPageRange(cpu, take)) return true;
                        done += take;
                    } else {
                        const uint64_t step = 0x1000ull - ((gva + done) & 0xFFFull);
                        done += (span_bytes - done < step) ? (span_bytes - done) : step;
                    }
                }
                return false;
            };
            {
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = want_cs_vk;
                sq.srgb = cs_srgb;
                sq.for_storage = (b.type == 3u);
                sq.skip_vol = true;
                SurfaceMatch sm = image_registry_.Find(sq);
                if (!sm.matched && image_registry_.HasAnyCpuVa() && translate_va != nullptr) {
                    const uint64_t tcva = translate_va(tex_gva, user);
                    if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                        sm = image_registry_.FindByCpuVa(tcva, sq);
                    }
                }
                if (sm.matched && (b.type != 3u || sm.kind == SurfaceKind::Rt)) {
                    if (b.type == 3u && sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_) {
                        auto& rts = rt_pool_[sm.slot];
                        const uint32_t bpp = VkFormatTexelBpp(rts.vk_fmt);
                        const uint32_t align_px = (height == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : 16u;
                        const uint32_t w_gob = ((width + align_px - 1u) / align_px) * align_px;
                        if (height == 1u && width >= 1u && width < rts.width && rts.height == 1u &&
                            rts.width <= w_gob &&
                            EnsureRtSlotSize(sm.slot, width, height, rts.vk_fmt, /*allow_pool_evict=*/false)) {
                            rts.last_used_frame = gpu_submit_seq_ + 1ull;
                            rts.MarkRendered(gpu_submit_seq_ + 1ull);
                            RebuildImageRegistry();
                            if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                        }
                        if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                            const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                            const uint32_t min_row = rts.width * VkFormatTexelBpp(rts.vk_fmt);
                            if (lin_pitch >= min_row && min_row > 0u) {
                                rts.linear_pitch = lin_pitch;
                            }
                        }
                        const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                        if (cs_img_wr) {
                            rts.cpu_seeded_storage = false;
                            rts.cpu_seed_dirty = false;
                        } else if (cs_img_ro && rts.cpu_seeded_storage &&
                                   (rts.cpu_seed_dirty || rts.cpu_seed_frame != cur_cs_frame)) {
                            const uint64_t check_bytes = (rts.cpu_seed_bytes > 0ull)
                                                             ? rts.cpu_seed_bytes
                                                             : rts.PayloadBytes();
                            const uint64_t dp_win = use_dirty_ring_ ? 2ull : 1ull;
                            const bool dp_valid = HasDirtyPageTracking() &&
                                                  rts.cpu_seed_frame != 0ull &&
                                                  (rts.cpu_seed_frame + dp_win >= cur_cs_frame);
                            if (rts.cpu_seed_dirty || !dp_valid || guest_range_dirty(tex_gva, check_bytes)) {
                                uint64_t src_bytes = rts.cpu_seed_bytes;
                                if (upload_guest_storage_rt(sm.slot, &src_bytes)) {
                                    rts.cpu_seed_bytes = src_bytes;
                                    rts.cpu_seed_frame = cur_cs_frame;
                                    rts.cpu_seed_dirty = false;
                                }
                            } else {
                                rts.cpu_seed_frame = cur_cs_frame;
                            }
                        }
                    } else if (b.type == 2u && sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_) {
                        auto& rts = rt_pool_[sm.slot];
                        const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                        if (rts.cpu_seeded_storage &&
                            (rts.cpu_seed_dirty || rts.cpu_seed_frame != cur_cs_frame)) {
                            const uint64_t check_bytes = (rts.cpu_seed_bytes > 0ull)
                                                             ? rts.cpu_seed_bytes
                                                             : rts.PayloadBytes();
                            const uint64_t dp_win = use_dirty_ring_ ? 2ull : 1ull;
                            const bool dp_valid = HasDirtyPageTracking() &&
                                                  rts.cpu_seed_frame != 0ull &&
                                                  (rts.cpu_seed_frame + dp_win >= cur_cs_frame);
                            if (rts.cpu_seed_dirty || !dp_valid || guest_range_dirty(tex_gva, check_bytes)) {
                                uint64_t src_bytes = rts.cpu_seed_bytes;
                                if (upload_guest_storage_rt(sm.slot, &src_bytes)) {
                                    rts.cpu_seed_bytes = src_bytes;
                                    rts.cpu_seed_frame = cur_cs_frame;
                                    rts.cpu_seed_dirty = false;
                                }
                            } else {
                                rts.cpu_seed_frame = cur_cs_frame;
                            }
                        }
                    }
                    const CachedTexture* cs_crop_tex = nullptr;
                    if (b.type == 2u && sm.kind == SurfaceKind::Rt && sm.slot < kMaxRtSlots &&
                        (tex_type == 1u || tex_type == 7u) && width >= 16u && height >= 16u &&
                        width <= rt_pool_[sm.slot].width && height <= rt_pool_[sm.slot].height &&
                        (width < rt_pool_[sm.slot].width || height < rt_pool_[sm.slot].height)) {
                        cs_crop_tex = TryResolveRtSubCropTexture(
                            sm.slot, width, height, sm.view, cs_swizzle_bits, tic_fmt,
                            b.tex_type == 3u, gpu_submit_seq_ + 1ull, c.before_pass_index, passes);
                    }
                    if (cs_crop_tex != nullptr) {
                        out_tex = cs_crop_tex;
                        out_rt_slot = static_cast<int16_t>(sm.slot);
                        matched = true;
                    } else {
                        const uint32_t cs_reg_ct = (sm.kind == SurfaceKind::Depth)
                                                       ? tegra::TicSampledCompType(tic[0]) : comp_type;
                        uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                        DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                        const CachedTexture* reg_tex =
                            (b.type == 2u)
                                ? ResolveRegistryMatchSwizzled(sm, cs_swizzle_bits, tic_fmt, cs_reg_ct,
                                                               gpu_submit_seq_ + 1ull, /*allow_create=*/true,
                                                               b.tex_type == 3u, UINT32_MAX, want_cs_vk,
                                                               tic_base_mip, tic_mip_count)
                                : ResolveRegistryMatch(sm, gpu_submit_seq_ + 1ull);
                        if (reg_tex != nullptr) {
                            out_tex = reg_tex;
                            if (sm.kind == SurfaceKind::Rt) out_rt_slot = static_cast<int16_t>(sm.slot);
                            else if (sm.kind == SurfaceKind::Vol) out_vol_slot = static_cast<int16_t>(sm.slot);
                            const bool is_seeded_rt =
                                (sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_ &&
                                 rt_pool_[sm.slot].cpu_seeded_storage);
                            if ((b.type == 2u || b.type == 3u) && !is_seeded_rt) {
                                s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                                      reg_tex, out_rt_slot, out_vol_slot};
                            }
                            matched = true;
                        }
                    }
                }
            }
            if (!matched && b.type == 3u) {
                uint32_t s = kMaxRtSlots;
                for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                    if (rt_pool_[cand].rt_va == 0 && rt_pool_[cand].image == VK_NULL_HANDLE) {
                        s = cand;
                        break;
                    }
                }
                if (s == kMaxRtSlots && rt_pool_active_ < kMaxRtSlots - 11u) {
                    s = rt_pool_active_++;
                }
                if (s == kMaxRtSlots) {
                    // Pool full: evict oldest idle slot (prefer non-compact over compact baked GPU results).
                    uint64_t oldest = UINT64_MAX;
                    uint64_t compact_oldest = UINT64_MAX;
                    uint32_t compact = kMaxRtSlots;
                    const uint64_t cur_cs_f = gpu_submit_seq_ + 1ull;
                    for (uint32_t cand = 1u; cand < kMaxRtSlots - 11u; ++cand) {
                        if (rt_pool_[cand].last_used_frame == cur_cs_f) continue;
                        if (rt_pool_[cand].CompactGpuResult()) {
                            if (rt_pool_[cand].last_used_frame < compact_oldest) {
                                compact_oldest = rt_pool_[cand].last_used_frame;
                                compact = cand;
                            }
                        } else if (rt_pool_[cand].last_used_frame < oldest) {
                            oldest = rt_pool_[cand].last_used_frame;
                            s = cand;
                        }
                    }
                    if (s == kMaxRtSlots) s = compact;
                    if (s < kMaxRtSlots - 11u) {
                        RetireRtSlot(s, rt_pool_[s].last_used_frame);
                    } else {
                        static uint32_t s_cs_rt_drop_logs = 0u;
                        if (s_cs_rt_drop_logs < 8u) {
                            ++s_cs_rt_drop_logs;
                            platform::Log("gpu_rec: WARN compute storage RT pool full (active=%u/%u) dropping va=0x%llx %ux%u",
                                          rt_pool_active_, kMaxRtSlots - 11u,
                                          static_cast<unsigned long long>(tex_gva), width, height);
                        }
                    }
                }
                if (s < kMaxRtSlots - 11u &&
                    EnsureRtSlotSize(s, width, height, want_storage_fmt, /*allow_pool_evict=*/false)) {
                    const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                    rt_pool_[s].rt_va = tex_gva;
                    const uint64_t cs_cva = (translate_va != nullptr && tex_gva >= 0x100000ull)
                                                ? translate_va(tex_gva, user)
                                                : 0ull;
                    rt_pool_[s].rt_cpu_va = (cs_cva >= 0x100000ull && cs_cva < 0x4000000000ull) ? cs_cva : 0ull;
                    rt_pool_[s].last_used_frame = cur_cs_frame;
                    rt_pool_[s].MarkRendered(cur_cs_frame);
                    rt_pool_[s].cpu_seeded_storage = false;
                    rt_pool_[s].cpu_seed_dirty = false;
                    rt_pool_[s].cpu_seed_frame = 0;
                    rt_pool_[s].cpu_seed_bytes = 0;
                    if (cs_block_linear) {
                        uint32_t cs_bh = 1u << std::min<uint32_t>((tic[3] >> 3) & 7u, 4u);
                        while (cs_bh > 1u && height <= (cs_bh >> 1) * 8u) cs_bh >>= 1;
                        rt_pool_[s].bl_bh_gobs = static_cast<uint8_t>(cs_bh);
                        rt_pool_[s].bl_maxwell_gob = (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u));
                    }
                    if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                        const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                        const uint32_t min_row = width * VkFormatTexelBpp(want_storage_fmt);
                        if (lin_pitch >= min_row && min_row > 0u) {
                            rt_pool_[s].linear_pitch = lin_pitch;
                        }
                    }
                    // Only seed fresh compute storage images from guest RAM when the shader
                    // actually reads them. Write-only images stay UNDEFINED and are cleared
                    // deterministically before dispatch so recycled heap bytes (e.g. stale
                    // FP16 NaNs) never leak into unwritten quadrants.
                    const bool want_seed = b.is_read;
                    if (want_seed) {
                        uint64_t src_bytes = 0ull;
                        if (upload_guest_storage_rt(s, &src_bytes) && cs_img_ro) {
                            rt_pool_[s].cpu_seeded_storage = true;
                            rt_pool_[s].cpu_seed_frame = cur_cs_frame;
                            rt_pool_[s].cpu_seed_bytes = src_bytes;
                        }
                    }
                    rt_pool_[s].tex.gpu_va = tex_gva;
                    rt_pool_[s].tex_unorm.gpu_va = tex_gva;
                    rt_pool_[s].tex_e5b9g9r9.gpu_va = tex_gva;
                    rt_pool_[s].tex_r32_uint.gpu_va = tex_gva;
                    rt_pool_[s].tex_r64_uint.gpu_va = tex_gva;
                    rt_pool_[s].tex_rgba_storage.gpu_va = tex_gva;
                    rt_pool_[s].tex_srgb.gpu_va = tex_gva;
                    out_tex = (b.img_format == 8u && rt_pool_[s].view_r64_uint != VK_NULL_HANDLE)
                                  ? &rt_pool_[s].tex_r64_uint
                                  : &rt_pool_[s].tex;
                    out_rt_slot = static_cast<int16_t>(s);
                    BloomInsert(rt_va_bloom_, tex_gva);
                    if (rt_live_count_ < kMaxRtSlots) {
                        rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
                    }
                    RebuildImageRegistry();
                    if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                    matched = true;
                }
            }
            if (!matched && b.type == 2u) {
                const bool srgb = ((tic[4] >> 22) & 1u) != 0;
                const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                if (!gpu_written_ssbo_indices_.empty() && tex_gva >= 0x100000ull) {
                    MarkComputeTexAliasRange(tex_gva, 4096ull, fastmem_base, translate_va, user);
                }
                const uint32_t min_mip = tic[7] & 0xFu;
                const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
                const bool maxwell_gob =
                    (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                      ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                      ((srgb ? 1ull : 0ull) << 10) |
                                      ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                      ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                      ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                      ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                      ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                      ((maxwell_gob ? 1ull : 0ull) << 52);
                const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
                const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
                const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
                const uint32_t tws = (tic[3] >> 10) & 7u;
                const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                           ? ((tic[3] & 0xFFFFu) << 5)
                                           : 0u;
                const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
                bool promoted_gpu_bc = false;
                if (const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                        tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                        bh_gobs, tws, max_mip, gpu_submit_seq_ + 1ull, c.before_pass_index)) {
                    out_tex = bc_tex;
                    promoted_gpu_bc = true;
                }
                const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                              (width > 4096u || height > 4096u ||
                                               static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
                bool promoted_gpu_z16 = false;
                if (!promoted_gpu_bc && tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                    width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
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
                        EnsureTextureUpload(cb_open);
                        const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                        if (gds >= 0) {
                            depth_pool_[gds].last_used_frame = gpu_submit_seq_ + 1ull;
                            out_tex = &depth_pool_[gds].tex_array;
                            promoted_gpu_z16 = true;
                        }
                    }
                }
                const uint64_t t_tc0 = prof_comp ? TexProfNowNs() : 0ull;
                if (promoted_gpu_bc || promoted_gpu_z16) {
                } else if (is_sparse_array && translate_span != nullptr) {
                    if (prof_comp) ++pn_tex_sparse;
                    const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                    const CachedTexture* up = existing;
                    if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                        EnsureTextureUpload(cb_open);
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
                            FlushTextureUpload(cb_open);
                            EnsureTextureUpload(cb_open);
                            retried = true;
                        }
                    }
                    const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                    const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                    if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                        tex_cache_.Ensure2dArrayView(eff);
                    }
                    apply_cs_min_lod_clamp(eff);
                    out_tex = eff;
                } else {
                    const uint32_t cs_max_3d = (ctx_ && ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
                    const bool is_cs_bl_3d_cand =
                        (tex_type == 2u && depth >= 2u &&
                         width <= cs_max_3d && height <= cs_max_3d && depth <= cs_max_3d &&
                         block_linear && !TextureCache::IsAstcTicFormat(tic_fmt) &&
                         translate_span != nullptr);
                    const CachedTexture* cached = tex_cache_.Find(tex_gva, width, height, vkey);
                    bool handled_sparse_3d = false;
                    if (is_cs_bl_3d_cand) {
                        bool route_sparse_3d = false;
                        bool all_unmapped_3d = false;
                        if (cached != nullptr) {
                            route_sparse_3d = (cached->sparse_vol_idx >= 0);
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
                        if (all_unmapped_3d) {
                            handled_sparse_3d = true;
                        } else if (route_sparse_3d) {
                            if (prof_comp) ++pn_tex_sparse;
                            const CachedTexture* up = cached;
                            if (cached == nullptr || tex_cache_.NeedsSparseRefresh(cached)) {
                                EnsureTextureUpload(cb_open);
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
                                    FlushTextureUpload(cb_open);
                                    EnsureTextureUpload(cb_open);
                                    retried = true;
                                }
                            }
                            const CachedTexture* fail_fb = (neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_;
                            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                            apply_cs_min_lod_clamp(eff);
                            out_tex = eff;
                            if (b.type == 2u && up != nullptr && up->view != VK_NULL_HANDLE) {
                                s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                            }
                            handled_sparse_3d = true;
                        }
                    }
                    if (!handled_sparse_3d && cached != nullptr) {
                        if (cached->track_cpu_dirty) {
                            const uint64_t fcpu = translate_va(tex_gva, user);
                            const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
                            const uint8_t* pitch_src = has_src ? (fastmem_base + fcpu) : nullptr;
                            uint32_t dy0 = 0, dy1 = 0;
                            if ((has_src || (cached->pitch_non_contig && translate_span != nullptr)) &&
                                tex_cache_.CheckDirtyPitchR8(*cached, pitch_src, &dy0, &dy1, fastmem_base, translate_span, user)) {
                                EnsureTextureUpload(cb_open);
                                bool st_full = false;
                                if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                                   fastmem_base, translate_span, user) &&
                                    st_full && cb_open) {
                                    FlushTextureUpload(cb_open);
                                    EnsureTextureUpload(cb_open);
                                    tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                                  fastmem_base, translate_span, user);
                                }
                            }
                        } else {
                            const uint32_t cur_cs_f = static_cast<uint32_t>(gpu_submit_seq_);
                            if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                                cached->created_frame != cur_cs_f) {
                                // ResolveComputeDispatches runs BEFORE MarkCpuDirtyEntries for cur_cs_f,
                                // so warm textures legitimately have last_dirty_check_frame == cur_cs_f - 1.
                                // Only cold textures skipped by MarkCpuDirtyEntries have +1 < cur_cs_f.
                                if (cached->last_dirty_check_frame == UINT32_MAX ||
                                    cached->last_dirty_check_frame + 1u < cur_cs_f) {
                                    const uint32_t since_f = (cached->last_dirty_check_frame != UINT32_MAX)
                                                                 ? cached->last_dirty_check_frame
                                                                 : cached->created_frame;
                                    if (HasDirtyPageTracking() && use_dirty_ring_ &&
                                        cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20) &&
                                        !WasGvaRangeDirtySince(tex_gva, cached->hash_bytes, since_f,
                                                               translate_span, translate_va, user)) {
                                        cached->last_dirty_check_frame = cur_cs_f;
                                    } else {
                                        cached->cpu_dirty_pending = 1u;
                                    }
                                } else if (HasDirtyPageTracking() &&
                                           cached->hash_bytes > 0u && cached->hash_bytes <= 32u * 1024u * 1024u) {
                                    uint64_t c_contig = 0ull;
                                    const uint64_t c_cpu = translate_span ? translate_span(tex_gva, &c_contig, user)
                                                                          : translate_va(tex_gva, user);
                                    if (c_cpu >= 0x100000ull && c_cpu < 0x4000000000ull &&
                                        IsDirtyPageRange(c_cpu, (c_contig > 0ull && c_contig < cached->hash_bytes)
                                                                    ? c_contig
                                                                    : static_cast<uint64_t>(cached->hash_bytes))) {
                                        if (!tex_cache_.CheckDemotedDirtyFast(cached, cur_cs_f, fastmem_base, cur_tlb_epoch_)) {
                                            cached->cpu_dirty_pending = 1u;
                                        }
                                    }
                                }
                            }
                            if (cached->cpu_dirty_pending) {
                                if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                                    cached = nullptr;
                                } else {
                                    cached->last_dirty_check_frame = cur_cs_f;
                                }
                            }
                        }
                    }
                    if (!handled_sparse_3d && cached != nullptr) {
                        const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                        if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                            tex_cache_.Ensure2dArrayView(eff);
                        }
                        apply_cs_min_lod_clamp(eff);
                        out_tex = eff;
                        if (b.type == 2u) {
                            s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                        }
                    } else if (!handled_sparse_3d) {
                    uint64_t tex_contig = 0;
                    const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                            : translate_va(tex_gva, user);
                    if (tex_cpu >= 0x100000ull && tex_cpu < 0x4000000000ull) {
                        EnsureTextureUpload(cb_open);
                        bool staging_full = false;
                        const CachedTexture* up = tex_cache_.UploadFromTic(
                            upload_cb_, tex_gva, fastmem_base + tex_cpu,
                            width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                            &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                            tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                            {fastmem_base, translate_span, user, capture_reads_});
                        if (up == nullptr && staging_full && cb_open) {
                            FlushTextureUpload(cb_open);
                            EnsureTextureUpload(cb_open);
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
                        out_tex = eff;
                        if (b.type == 2u && up != nullptr && up->view != VK_NULL_HANDLE) {
                            s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                        }
                    }
                    }
                }
                if (prof_comp) { pc_tex_cache += TexProfNowNs() - t_tc0; ++pn_tex_cache; }
            }
            } // end for (ai)
        }
    }
}

} // namespace mariachii::gpu

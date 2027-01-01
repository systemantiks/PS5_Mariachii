// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

inline uint64_t ParallelRecorder::ComputeIndexedVbBytesFromRing(
    const DrawPacket& d, const DrawResources& dr,
    const DrawRenderState& /*st*/, uint32_t stride,
    uint64_t vb_bias_b, const uint8_t* ib_base,
    uint64_t ib_cap, bool* out_exact) {
    if (out_exact) *out_exact = false;
    if (!dr.indexed || dr.ib_in_ssbo || dr.indirect_gpu_va != 0u || d.vertex_count == 0u ||
        stride == 0u || dr.host_ib_off == UINT64_MAX) {
        return stride;
    }
    if (dr.indexed_mv > 0u) {
        if (out_exact) *out_exact = true;
        const uint64_t bias_v = vb_bias_b / stride;
        const uint64_t span_v = (dr.indexed_mv > bias_v) ? (static_cast<uint64_t>(dr.indexed_mv) - bias_v) : 1ull;
        return span_v * static_cast<uint64_t>(stride);
    }
    if (ib_base == nullptr || ib_cap == 0ull) return stride;
    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
    const uint64_t ib_bytes = static_cast<uint64_t>(d.vertex_count) * isz;
    if (dr.host_ib_off > ib_cap || ib_bytes > ib_cap - dr.host_ib_off) return stride;
    const uint8_t* p = ib_base + dr.host_ib_off;
    uint32_t max_idx = 0u;
    bool any = false;
    if (isz == 2u) {
        for (uint32_t i = 0u; i < d.vertex_count; ++i) {
            uint16_t v = 0u;
            std::memcpy(&v, p + static_cast<size_t>(i) * 2u, 2u);
            if (v == 0xFFFFu) continue;
            if (!any || v > max_idx) { max_idx = v; any = true; }
        }
    } else if (isz == 4u) {
        for (uint32_t i = 0u; i < d.vertex_count; ++i) {
            uint32_t v = 0u;
            std::memcpy(&v, p + static_cast<size_t>(i) * 4u, 4u);
            if (v == 0xFFFFFFFFu) continue;
            if (!any || v > max_idx) { max_idx = v; any = true; }
        }
    } else {
        for (uint32_t i = 0u; i < d.vertex_count; ++i) {
            const uint8_t v = p[i];
            if (!any || v > max_idx) { max_idx = v; any = true; }
        }
    }
    if (!any) return stride;
    if (out_exact) *out_exact = true;
    const int64_t top_v = static_cast<int64_t>(max_idx) + static_cast<int64_t>(dr.base_vertex) + 1ll;
    const int64_t bias_v = static_cast<int64_t>(vb_bias_b / stride);
    const int64_t span_v = top_v - bias_v;
    if (span_v <= 1ll) return stride;
    return static_cast<uint64_t>(span_v) * static_cast<uint64_t>(stride);
}

inline uint64_t ParallelRecorder::ComputeIndexedVbBytes(const DrawPacket& d, const DrawResources& dr,
                                                        const DrawRenderState& st, uint32_t stride,
                                                        uint64_t vb_bias_b, bool* out_exact) const {
    return ComputeIndexedVbBytesFromRing(d, dr, st, stride, vb_bias_b,
                                         vtx_ring_.MappedBase(), vtx_ring_.Capacity(), out_exact);
}

inline bool ParallelRecorder::WasCpuRangeDirtySince(uint64_t cpu_va, uint64_t sz, uint32_t since_frame) const {
    if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
        unit_dirty_frame_.size() != kUnitDirtyFrameEntries) {
        return true;
    }
    const uint64_t end_va = cpu_va + sz - 1ull;
    if (!frame_hw_aliases_.empty() &&
        cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_) {
        return true;
    }
    if (IsDirtyPageRange(cpu_va, sz)) return true;
    const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u;
    const uint8_t* dp_next = dirty_ring_[(cur_didx + 1u) & 3u];
    if (dp_next != nullptr && cpu::IsGuestDirtyPageRange(dp_next, cpu_va, sz)) return true;
    // The table from two frames ago joins the unit history only after this frame is submitted.
    const uint8_t* dp_two_back = dirty_ring_[(cur_didx + 2u) & 3u];
    if (dp_two_back != nullptr && cpu::IsGuestDirtyPageRange(dp_two_back, cpu_va, sz)) return true;
    const uint64_t u0 = cpu_va >> (cpu::kDirtyPageShift + 2u);
    const uint64_t u1 = end_va >> (cpu::kDirtyPageShift + 2u);
    if ((u1 - u0) + 1ull >= kUnitDirtyFrameEntries) return true;
    constexpr uint64_t kUdfMask = kUnitDirtyFrameEntries - 1ull;
    const uint32_t* udf = unit_dirty_frame_.data();
    for (uint64_t u = u0; u <= u1; ++u) {
        if (udf[u & kUdfMask] >= since_frame) return true;
    }
    return false;
}

inline bool ParallelRecorder::WasGvaRangeDirtySince(
                                                    uint64_t gva, uint64_t sz, uint32_t since_frame,
                                                    uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user) const {
    if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
        unit_dirty_frame_.size() != kUnitDirtyFrameEntries ||
        (!translate_span && !translate_va)) {
        return true;
    }
    uint64_t done = 0ull;
    while (done < sz) {
        uint64_t contig = 0ull;
        uint64_t cpu = 0ull;
        const uint64_t cur_gva = gva + done;
        if (translate_span) {
            cpu = translate_span(cur_gva, &contig, user);
        } else {
            cpu = translate_va(cur_gva, user);
            contig = 0x1000u - static_cast<uint32_t>(cur_gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            const uint64_t page_rem = 4096ull - (cur_gva & 0xFFFull);
            done += (sz - done < page_rem) ? (sz - done) : page_rem;
            continue;
        }
        const uint64_t take = (sz - done < contig) ? (sz - done) : contig;
        if (WasCpuRangeDirtySince(cpu, take, since_frame)) return true;
        done += take;
    }
    return false;
}

inline bool ParallelRecorder::WasGvaRangeDirtySinceWorker(

    uint64_t gva, uint64_t sz, uint32_t since_frame,
    TranslateSpanWorkerFn translate_span_ts, uint32_t wid, void* user) const {
    if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
        unit_dirty_frame_.size() != kUnitDirtyFrameEntries || translate_span_ts == nullptr) {
        return true;
    }
    uint64_t done = 0ull;
    while (done < sz) {
        uint64_t contig = 0ull;
        const uint64_t cur_gva = gva + done;
        const uint64_t cpu = translate_span_ts(cur_gva, &contig, wid, user);
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            const uint64_t page_rem = 4096ull - (cur_gva & 0xFFFull);
            done += (sz - done < page_rem) ? (sz - done) : page_rem;
            continue;
        }
        const uint64_t take = (sz - done < contig) ? (sz - done) : contig;
        if (WasCpuRangeDirtySince(cpu, take, since_frame)) return true;
        done += take;
    }
    return false;
}

inline const ParallelRecorder::CsArrayElem* ParallelRecorder::FindCsArrayElems(uint32_t ci, uint32_t bi, uint32_t* out_extra) const {
    if (__builtin_expect(cs_array_spans_.empty(), 1)) return nullptr;
    for (const auto& s : cs_array_spans_) {
        if (s.ci == ci && s.bi == bi) {
            if (out_extra) *out_extra = s.extra_count;
            return cs_array_elems_.data() + s.offset;
        }
    }
    return nullptr;
}

inline const DrawBoundSlot* ParallelRecorder::DrawBoundsFor(uint32_t di, uint32_t* out_cnt) const {
    if (di >= draw_bound_off_.size()) {
        if (out_cnt) *out_cnt = 0u;
        return nullptr;
    }
    const uint32_t cnt = draw_bound_cnt_[di];
    if (out_cnt) *out_cnt = cnt;
    return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
}

inline DrawBoundSlot* ParallelRecorder::MutableDrawBoundsFor(uint32_t di, uint32_t* out_cnt) {
    if (di >= draw_bound_off_.size()) {
        if (out_cnt) *out_cnt = 0u;
        return nullptr;
    }
    const uint32_t cnt = draw_bound_cnt_[di];
    if (out_cnt) *out_cnt = cnt;
    return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
}

inline void ParallelRecorder::StageSsboDelta(uint32_t wid, size_t host_off, const uint8_t* src, uint32_t sz) {
    if (wid >= kMaxWorkers || src == nullptr || sz == 0u) return;
    auto& sc = worker_ssbo_scratch_[wid];
    const size_t need_bytes = sc.byte_count + sz;
    if (need_bytes > sc.byte_cap) {
        size_t new_cap = (sc.byte_cap > 0u) ? (sc.byte_cap * 2u) : (2u * 1024u * 1024u);
        while (new_cap < need_bytes) new_cap *= 2u;
        auto* nb = static_cast<uint8_t*>(std::realloc(sc.bytes, new_cap));
        if (nb == nullptr) {
            uint8_t* pool_base = ssbo_pool_.MappedBase();
            if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                std::memcpy(pool_base + host_off, src, sz);
                ssbo_pool_.FlushCpuRange(host_off, sz);
            }
            return;
        }
        sc.bytes = nb;
        sc.byte_cap = new_cap;
    }
    if (sc.entry_count >= sc.entry_cap) {
        const uint32_t new_ecap = (sc.entry_cap > 0u) ? (sc.entry_cap * 2u) : 8192u;
        auto* ne = static_cast<StagedSsboDelta*>(std::realloc(sc.entries, static_cast<size_t>(new_ecap) * sizeof(StagedSsboDelta)));
        if (ne == nullptr) {
            uint8_t* pool_base = ssbo_pool_.MappedBase();
            if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                std::memcpy(pool_base + host_off, src, sz);
                ssbo_pool_.FlushCpuRange(host_off, sz);
            }
            return;
        }
        sc.entries = ne;
        sc.entry_cap = new_ecap;
    }
    const uint32_t doff = static_cast<uint32_t>(sc.byte_count);
    std::memcpy(sc.bytes + doff, src, sz);
    sc.byte_count = need_bytes;
    sc.entries[sc.entry_count++] = {host_off, sz, doff};
}

inline void ParallelRecorder::ClearStagedSsboDeltas() {
    deferred_gw_growths_.clear();
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        auto& sc = worker_ssbo_scratch_[w];
        if (sc.byte_cap > 4u * 1024u * 1024u) {
            if (sc.byte_count <= 2u * 1024u * 1024u) {
                if (++sc.low_usage_frames >= 120u) {
                    std::free(sc.bytes);
                    sc.bytes = nullptr;
                    sc.byte_cap = 0;
                    sc.low_usage_frames = 0;
                }
            } else {
                sc.low_usage_frames = 0;
            }
        }
        sc.entry_count = 0;
        sc.byte_count = 0;
    }
}

inline void ParallelRecorder::FreeStagedSsboDeltas() {
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        std::free(worker_ssbo_scratch_[w].entries);
        std::free(worker_ssbo_scratch_[w].bytes);
        worker_ssbo_scratch_[w] = {};
    }
}

} // namespace mariachii::gpu

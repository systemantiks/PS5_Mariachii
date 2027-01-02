// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

void ParallelRecorder::MarkNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ranges || count == 0u) return;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t lo = ranges[i].first;
        const uint64_t sz = ranges[i].second;
        if (sz == 0u || lo > UINT64_MAX - sz) continue;
        uint64_t hi = lo + sz;
        uint64_t nlo = lo;
        auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                   std::pair<uint64_t, uint64_t>{nlo, 0ull});
        if (it != native_order_ranges_.begin() && std::prev(it)->second >= nlo) --it;
        auto first = it;
        while (it != native_order_ranges_.end() && it->first <= hi) {
            if (it->first < nlo) nlo = it->first;
            if (it->second > hi) hi = it->second;
            ++it;
        }
        if (first != it) {
            first->first = nlo;
            first->second = hi;
            native_order_ranges_.erase(std::next(first), it);
        } else {
            if (native_order_ranges_.size() >= 4096u) native_order_ranges_.clear();
            native_order_ranges_.insert(first, {nlo, hi});
        }
    }
}

void ParallelRecorder::ClearNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (native_order_ranges_.empty() || !ranges || count == 0u) return;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t lo = ranges[i].first;
        const uint64_t sz = ranges[i].second;
        if (sz == 0u || lo > UINT64_MAX - sz) continue;
        const uint64_t hi = lo + sz;
        auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                   std::pair<uint64_t, uint64_t>{lo, 0ull});
        if (it != native_order_ranges_.begin() && std::prev(it)->second > lo) --it;
        while (it != native_order_ranges_.end() && it->first < hi) {
            if (it->first < lo && it->second > hi) {
                const uint64_t tail_hi = it->second;
                it->second = lo;
                native_order_ranges_.insert(std::next(it), {hi, tail_hi});
                break;
            }
            if (it->first < lo) {
                it->second = lo;
                ++it;
            } else if (it->second > hi) {
                it->first = hi;
                break;
            } else {
                it = native_order_ranges_.erase(it);
            }
        }
    }
}

void ParallelRecorder::InvalidateTextureRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                                               bool unlink_stale_rts, bool evict_ssbos) {
    ClearNativeOrderRanges(ranges, count);
    if (!shader_code_stamps_.empty() &&
        HasShaderSpanOverlap(shader_gva_spans_, shader_gva_min_, shader_gva_max_, ranges, count)) {
        shader_range_dirty_ = true;
    }
    bool any = (tex_cache_.InvalidateRanges(ranges, count, !unlink_stale_rts && !evict_ssbos) > 0u);
    if (ranges != nullptr && count > 0u) {
        const uint64_t cur_frame = gpu_submit_seq_ + 1ull;
        for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
            const uint64_t rva = rt_pool_[s].rt_va;
            if (rva == 0ull || rt_pool_[s].image == VK_NULL_HANDLE) continue;
            const bool unlink_this = unlink_stale_rts && rt_pool_[s].last_used_frame < cur_frame;
            const bool mark_seed = rt_pool_[s].cpu_seeded_storage;
            if (!unlink_this && !mark_seed) continue;
            const uint64_t bytes = (rt_pool_[s].cpu_seed_bytes > 0ull)
                                       ? rt_pool_[s].cpu_seed_bytes
                                       : rt_pool_[s].PayloadBytes();
            for (size_t i = 0; i < count; ++i) {
                const auto [lo, size] = ranges[i];
                if (size && (rva >= lo ? rva - lo < size : lo - rva < bytes)) {
                    if (unlink_this) {
                        rt_pool_[s].rt_va = 0ull;
                        rt_pool_[s].rt_cpu_va = 0ull;
                        rt_pool_[s].cpu_seeded_storage = false;
                        rt_pool_[s].cpu_seed_dirty = false;
                        rt_pool_[s].tex.gpu_va = 0ull;
                        rt_pool_[s].tex_unorm.gpu_va = 0ull;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = 0ull;
                        rt_pool_[s].tex_r32_uint.gpu_va = 0ull;
                        rt_pool_[s].tex_rgba_storage.gpu_va = 0ull;
                        rt_pool_[s].tex_srgb.gpu_va = 0ull;
                        any = true;
                    } else if (mark_seed) {
                        rt_pool_[s].cpu_seed_dirty = true;
                    }
                    break;
                }
            }
        }
        if (unlink_stale_rts) {
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                auto& vl = vol_pool_[vs];
                if (vl.gpu_va == 0ull || vl.image == VK_NULL_HANDLE || vl.last_used_frame >= cur_frame) continue;
                const uint64_t vva = vl.gpu_va;
                uint64_t vbytes = 512ull;
                if (vl.layer_stride > 0ull && vl.tex_type != 2u) {
                    const uint64_t nl = (vl.array_layers > 0u) ? static_cast<uint64_t>(vl.array_layers) : 1ull;
                    const uint64_t fb = (vl.face_bytes > 0ull && vl.face_bytes < vl.layer_stride)
                                            ? vl.face_bytes
                                            : vl.layer_stride;
                    vbytes = std::max<uint64_t>(512ull, (nl - 1ull) * vl.layer_stride + fb);
                } else {
                    const uint32_t vd = (vl.tex_type == 2u && vl.depth > 0u) ? vl.depth : 1u;
                    const uint32_t vl_arr = (vl.tex_type == 2u) ? 1u : ((vl.array_layers > 0u) ? vl.array_layers : 1u);
                    const uint32_t vm = (vl.mip_levels > 0u) ? vl.mip_levels : 1u;
                    vbytes = std::max<uint64_t>(
                        512ull, ComputeBlockLinearSurfaceBytes(vl.width, vl.height, vd, vl_arr, vm,
                                                               SurfaceFormatBpp(vl.format)));
                }
                for (size_t i = 0; i < count; ++i) {
                    const auto [lo, size] = ranges[i];
                    if (size && (vva >= lo ? vva - lo < size : lo - vva < vbytes)) {
                        vl.gpu_va = 0ull;
                        vl.tex.gpu_va = 0ull;
                        any = true;
                        break;
                    }
                }
            }
            for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                auto& dl = depth_pool_[ds];
                if (dl.zeta_va == 0ull || dl.image == VK_NULL_HANDLE || dl.last_used_frame >= cur_frame) continue;
                const uint64_t dva = dl.zeta_va;
                const uint64_t dbytes = std::max<uint64_t>(
                    512ull, static_cast<uint64_t>(dl.width) * dl.height *
                                (dl.layers > 0u ? dl.layers : 1u) *
                                (dl.vk_fmt == VK_FORMAT_D16_UNORM ? 2ull : 4ull));
                for (size_t i = 0; i < count; ++i) {
                    const auto [lo, size] = ranges[i];
                    if (size && (dva >= lo ? dva - lo < size : lo - dva < dbytes)) {
                        dl.zeta_va = 0ull;
                        dl.tex.gpu_va = 0ull;
                        dl.tex_array.gpu_va = 0ull;
                        any = true;
                        break;
                    }
                }
            }
        }
        if (evict_ssbos) {
            if (EvictRemappedSsbos(ranges, count)) any = true;
        }
    }
    if (any) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
}

void ParallelRecorder::SnapshotAndPromoteDirtyPages() {
    {
        std::lock_guard<std::mutex> lk(hw_alias_mtx_);
        frame_hw_aliases_ = hw_aliases_;
        frame_hw_alias_min_ = UINT64_MAX;
        frame_hw_alias_max_ = 0;
        if (!frame_hw_aliases_.empty()) frame_alias_coverage_ = {};
        for (const auto& al : frame_hw_aliases_) {
            frame_alias_coverage_.Include(al.dst, al.size);
            frame_alias_coverage_.Include(al.src, al.size);
            if (al.dst < frame_hw_alias_min_) frame_hw_alias_min_ = al.dst;
            if (al.src < frame_hw_alias_min_) frame_hw_alias_min_ = al.src;
            if (al.dst + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.dst + al.size;
            if (al.src + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.src + al.size;
        }
    }
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        worker_promoted_pages_[w].clear();
    }
    if (use_dirty_ring_) {
        // Zero-CAS 4-table ring: read Frame F (cur) | Frame F-1 (prev), scrub Frame F-2 at Finish
        // (skip scrubbing on offscreen flushes so Frame F-1 Bank-B zero-resets stay visible to Present).
        const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u;
        dp_cur_ = dirty_ring_[cur_didx];
        dp_prev_ = dirty_ring_[(cur_didx + 3u) & 3u];
        dp_scrub_ = scrub_retired_dirty_ ? dirty_ring_[(cur_didx + 2u) & 3u] : nullptr;
        return;
    }
    if (guest_dirty_pages_ == nullptr) return;
    dp_cur_ = guest_dirty_pages_;
    dp_prev_ = guest_dirty_pages_;
    dp_scrub_ = nullptr;
    constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
    RunParallelFor(
        kLines,
        [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
            auto* self = static_cast<ParallelRecorder*>(u);
            uint8_t* dp = self->guest_dirty_pages_;
            auto& out = self->worker_promoted_pages_[wid & (kMaxWorkers - 1u)];
            for (uint32_t ln = begin; ln < end; ++ln) {
                const uint64_t* w = reinterpret_cast<const uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0ull) continue;
                const uint32_t base = ln << 6;
                for (uint32_t j = 0; j < 64u; ++j) {
                    const uint32_t slot = base + j;
                    auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&dp[slot]);
                    uint8_t cur = cell->load(std::memory_order_relaxed);
                    if (cur == 0u) continue;
                    if ((cur & 1u) != 0u) {
                        const uint8_t next = static_cast<uint8_t>((cur & ~1u) | 2u);
                        if (cell->compare_exchange_strong(cur, next, std::memory_order_acq_rel,
                                                          std::memory_order_relaxed)) {
                            out.push_back(slot);
                        }
                    } else if ((cur & 4u) != 0u) {
                        out.push_back(slot);
                    }
                }
            }
        },
        this);
}

void ParallelRecorder::FinishDirtyPageSnapshot() {
    dirty_snapshot_active_ = false;
    if (use_dirty_ring_) {
        // In 4-table ring mode, dp_scrub_ (Frame F-2) is idle during Frame F+1 and scrubbed
        // via ScrubRetiredDirtyRingTable() right after Guest CPU wakes.
        return;
    }
    if (guest_dirty_pages_ == nullptr) return;
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        for (const uint32_t slot : worker_promoted_pages_[w]) {
            auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&guest_dirty_pages_[slot]);
            uint8_t exp = cell->load(std::memory_order_relaxed);
            if (exp == 2u || exp == 4u || exp == 6u) {
                (void)cell->compare_exchange_strong(exp, 0u, std::memory_order_acq_rel, std::memory_order_relaxed);
            }
        }
        worker_promoted_pages_[w].clear();
    }
}

void ParallelRecorder::ScrubRetiredDirtyRingTable() {
    if (!use_dirty_ring_ || dp_scrub_ == nullptr) return;
    if (unit_dirty_frame_.size() != kUnitDirtyFrameEntries) {
        unit_dirty_frame_.assign(kUnitDirtyFrameEntries, 0u);
    }
    // Scrub table from 2 frames ago (guaranteed idle): non-zero-only skip touches only ~2 KiB,
    // and records exact 64 KiB dirty-unit frame history before zeroing so off-screen textures
    // returning on-screen never fault swapped cold_swap.bin guest RAM to verify unchanged hashes.
    constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
    struct ScrubCtx {
        uint8_t* dp;
        uint32_t* udf;
        uint32_t frame;
    } sctx{dp_scrub_, unit_dirty_frame_.data(), static_cast<uint32_t>(gpu_submit_seq_ + 1ull)};
    RunParallelFor(
        kLines,
        [](uint32_t begin, uint32_t end, uint32_t /*wid*/, void* u) {
            auto* c = static_cast<ScrubCtx*>(u);
            uint8_t* dp = c->dp;
            uint32_t* udf = c->udf;
            const uint32_t sf = c->frame;
            for (uint32_t ln = begin; ln < end; ++ln) {
                uint64_t* w = reinterpret_cast<uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0ull) {
                    const uint32_t base_u = ln << 4;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint64_t wk = w[k];
                        if (wk != 0ull) {
                            if ((wk & 0x00000000FFFFFFFFull) != 0ull) udf[base_u + k * 2u] = sf;
                            if ((wk & 0xFFFFFFFF00000000ull) != 0ull) udf[base_u + k * 2u + 1u] = sf;
                            w[k] = 0ull;
                        }
                    }
                }
            }
        },
        &sctx);
    dp_scrub_ = nullptr;
}

} // namespace mariachii::gpu

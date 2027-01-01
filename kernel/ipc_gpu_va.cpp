// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_gpu_va.h"

#include "gpu/memory_version.h"
#include "kernel/ipc_hle.h"
#include "kernel/mboot.h"
#include <map>
#include "kernel/ipc_hle_internal.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace mariachii::kernel {

using namespace ipc_internal;

void IpcHle::AddGpuReg(uint32_t handle, uint64_t cpu_va, uint64_t size) {
    if (handle == 0u) return;
    auto compact_regs = [&]() {
        size_t live = 0;
        for (size_t k = 0; k < gpu_reg_count_ && k < kMaxGpuRegs; ++k) {
            if (gpu_regs_[k].handle != 0u) {
                if (live != k) gpu_regs_[live] = gpu_regs_[k];
                ++live;
            }
        }
        for (size_t k = live; k < gpu_reg_count_ && k < kMaxGpuRegs; ++k) gpu_regs_[k] = {};
        for (size_t i = 0; i < kGpuRegHashSize; ++i) gpu_reg_hash_[i] = -1;
        for (size_t k = 0; k < live; ++k) {
            const uint32_t s = static_cast<uint32_t>((gpu_regs_[k].handle * 2654435761u) & (kGpuRegHashSize - 1u));
            for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
                const uint32_t i = (s + p) & (kGpuRegHashSize - 1u);
                if (gpu_reg_hash_[i] < 0) {
                    gpu_reg_hash_[i] = static_cast<int32_t>(k);
                    break;
                }
            }
        }
        gpu_reg_count_ = live;
    };
    if (gpu_reg_count_ >= kMaxGpuRegs) {
        compact_regs();
        if (gpu_reg_count_ >= kMaxGpuRegs) {
            static uint32_t s_reg_full_logs = 0u;
            if (s_reg_full_logs++ < 8u) {
                platform::Log("nvdrv: WARNING gpu_regs_ full (%zu/%zu live) — dropping handle=%u",
                              gpu_reg_count_, kMaxGpuRegs, handle);
            }
            return;
        }
    }
    const uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    uint32_t insert_i = kGpuRegHashSize;
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t cur = gpu_reg_hash_[i];
        if (cur == -1) {
            if (insert_i == kGpuRegHashSize) insert_i = i;
            break;
        }
        if (cur == -2) {
            if (insert_i == kGpuRegHashSize) insert_i = i;
            continue;
        }
        if (gpu_regs_[cur].handle == handle) {
            gpu_regs_[cur] = {handle, cpu_va, size};
            return;
        }
    }
    if (insert_i == kGpuRegHashSize) {
        compact_regs();
        for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
            const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
            if (gpu_reg_hash_[i] < 0) {
                insert_i = i;
                break;
            }
        }
        if (insert_i == kGpuRegHashSize || gpu_reg_count_ >= kMaxGpuRegs) return;
    }
    const uint32_t idx = static_cast<uint32_t>(gpu_reg_count_++);
    gpu_regs_[idx] = {handle, cpu_va, size};
    gpu_reg_hash_[insert_i] = static_cast<int32_t>(idx);
}

const IpcHle::GpuMemReg* IpcHle::FindGpuReg(uint32_t handle) const {
    if (handle == 0u) return nullptr;
    uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t idx = gpu_reg_hash_[i];
        if (idx == -1) return nullptr;
        if (idx >= 0 && gpu_regs_[idx].handle == handle) return &gpu_regs_[idx];
    }
    return nullptr;
}

bool IpcHle::RemoveGpuReg(uint32_t handle, GpuMemReg* out_removed) {
    if (handle == 0u) return false;
    uint32_t slot = static_cast<uint32_t>((handle * 2654435761u) & (kGpuRegHashSize - 1u));
    for (uint32_t p = 0; p < kGpuRegHashSize; ++p) {
        const uint32_t i = (slot + p) & (kGpuRegHashSize - 1u);
        const int32_t idx = gpu_reg_hash_[i];
        if (idx == -1) return false;
        if (idx >= 0 && gpu_regs_[idx].handle == handle) {
            if (out_removed) *out_removed = gpu_regs_[idx];
            gpu_regs_[idx] = {};
            // Mark hash slot as tombstone (-2) so open-addressing probe chains stay intact
            // while AddGpuReg can reuse both hash slots and reclaimed gpu_regs_ entries.
            gpu_reg_hash_[i] = -2;
            while (gpu_reg_count_ > 0 && gpu_regs_[gpu_reg_count_ - 1u].handle == 0u) {
                --gpu_reg_count_;
            }
            return true;
        }
    }
    return false;
}

size_t IpcHle::CompactGpuMaps() {
    return CompactGpuMapsImpl(nullptr);
}

size_t IpcHle::CompactGpuMapsImpl(const GpuVaMap* extra_unmap) {
    // Serialize against concurrent SubmitGpfifo readers (lock order: ipc_mtx_ -> gpfifo_submit_mtx_ -> gpu_mtx_)
    // and wait for GPU/worker readers before rewriting gpu_maps_ and its bucket index.
    ScopedLock gpfifo_guard(gpfifo_submit_mtx_);
    DrainGpuThread();
    const size_t old_mc = gpu_map_count_.load(std::memory_order_relaxed);
    if (old_mc == 0u) return 0u;

    std::map<uint64_t, GpuVaMap> live_imp;
    std::map<uint64_t, GpuVaMap> live_exp;
    auto apply_to = [&](std::map<uint64_t, GpuVaMap>& dst, const GpuVaMap& m) {
        if (m.size == 0ull) return;
        const uint64_t m_lo = m.gpu_va;
        if (m_lo > UINT64_MAX - m.size) return;
        const uint64_t m_hi = m_lo + m.size;

        auto it = dst.lower_bound(m_lo);
        if (it != dst.begin()) {
            auto prev = std::prev(it);
            if (prev->second.gpu_va + prev->second.size > m_lo) it = prev;
        }

        std::vector<GpuVaMap> split_pieces;
        while (it != dst.end() && it->second.gpu_va < m_hi) {
            const GpuVaMap cur = it->second;
            const uint64_t c_lo = cur.gpu_va;
            const uint64_t c_hi = c_lo + cur.size;
            if (c_lo < m_lo) {
                GpuVaMap left = cur;
                left.size = m_lo - c_lo;
                split_pieces.push_back(left);
            }
            if (c_hi > m_hi) {
                GpuVaMap right = cur;
                const uint64_t delta = m_hi - c_lo;
                right.gpu_va = m_hi;
                right.cpu_va = (cur.cpu_va != 0ull) ? (cur.cpu_va + delta) : 0ull;
                right.mem_offset = cur.mem_offset + delta;
                right.size = c_hi - m_hi;
                split_pieces.push_back(right);
            }
            it = dst.erase(it);
        }
        for (const auto& piece : split_pieces) {
            dst[piece.gpu_va] = piece;
        }
        if (m.cpu_va != 0ull) {
            dst[m_lo] = m;
        }
    };
    auto apply_entry = [&](const GpuVaMap& m) {
        if (m.is_implicit != 0u) {
            apply_to(live_imp, m);
        } else {
            apply_to(live_exp, m);
            if (m.cpu_va == 0ull) {
                apply_to(live_imp, m);
            }
        }
    };
    for (size_t i = 0; i < old_mc; ++i) {
        apply_entry(gpu_maps_[i]);
    }
    if (extra_unmap != nullptr && extra_unmap->cpu_va == 0ull && extra_unmap->size != 0ull) {
        apply_entry(*extra_unmap);
    }
    std::map<uint64_t, GpuVaMap> live = std::move(live_imp);
    for (const auto& kv : live_exp) {
        apply_to(live, kv.second);
    }

    std::vector<GpuVaMap> compacted;
    compacted.reserve(live.size());
    for (const auto& kv : live) {
        const GpuVaMap& cur = kv.second;
        if (!compacted.empty()) {
            GpuVaMap& prev = compacted.back();
            const uint64_t prev_end = prev.gpu_va + prev.size;
            const uint64_t cur_end = cur.gpu_va + cur.size;
            const uint64_t prev_nb = ((prev_end - 1ull) >> 21) - (prev.gpu_va >> 21) + 1ull;
            const uint64_t cur_nb = ((cur_end - 1ull) >> 21) - (cur.gpu_va >> 21) + 1ull;
            const uint64_t merged_nb = ((cur_end - 1ull) >> 21) - (prev.gpu_va >> 21) + 1ull;
            const bool bucket_ok = (merged_nb <= 128ull) || (prev_nb > 128ull && cur_nb > 128ull);
            if (bucket_ok &&
                prev_end == cur.gpu_va &&
                prev.cpu_va + prev.size == cur.cpu_va &&
                prev.handle == cur.handle &&
                prev.mem_offset + prev.size == cur.mem_offset &&
                prev.alloc_flags == cur.alloc_flags &&
                prev.map_flags == cur.map_flags &&
                prev.heap_mask == cur.heap_mask &&
                prev.nvmap_kind == cur.nvmap_kind &&
                prev.is_implicit == cur.is_implicit) {
                prev.size += cur.size;
                continue;
            }
        }
        compacted.push_back(cur);
    }

    const size_t new_mc = compacted.size();
    if (new_mc > kMaxGpuMaps) {
        platform::Log("nvdrv: WARNING CompactGpuMaps produced %zu > %zu entries — keeping existing table",
                      new_mc, kMaxGpuMaps);
        gpu_map_next_compact_ = kMaxGpuMaps;
        return old_mc;
    }

    for (size_t i = 0; i < kGpuMapBuckets; ++i) {
        gpu_map_buckets_[i].store(-1, std::memory_order_relaxed);
    }
    gpu_map_node_used_ = 0u;
    gpu_big_map_count_.store(0u, std::memory_order_relaxed);
    gpu_map_index_overflow_.store(false, std::memory_order_relaxed);

    for (size_t i = 0; i < new_mc; ++i) {
        const GpuVaMap& cm = compacted[i];
        gpu_maps_[i] = cm;
        gpu_map_overlapped_[i].store(0u, std::memory_order_relaxed);
        const uint64_t b0 = cm.gpu_va >> 21;
        const uint64_t b1 = (cm.gpu_va + cm.size - 1ull) >> 21;
        const uint64_t nb = (b1 >= b0) ? (b1 - b0 + 1ull) : 1ull;
        if (nb <= 128ull && gpu_map_node_used_ + nb <= kMaxGpuMapNodes && !gpu_map_nodes_.empty()) {
            for (uint64_t b = b0; b <= b1; ++b) {
                const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
                const uint32_t ni = gpu_map_node_used_++;
                const int32_t prev = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
                gpu_map_nodes_[ni] = {static_cast<uint32_t>(i), prev};
                gpu_map_buckets_[bi].store(static_cast<int32_t>(ni), std::memory_order_relaxed);
            }
        } else {
            const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
            if (bc < kMaxBigGpuMaps) {
                gpu_big_maps_[bc] = static_cast<uint32_t>(i);
                gpu_big_map_count_.store(bc + 1u, std::memory_order_relaxed);
            } else {
                gpu_map_index_overflow_.store(true, std::memory_order_relaxed);
            }
        }
    }

    gpu_map_count_.store(new_mc, std::memory_order_release);
    indexed_map_count_.store(new_mc, std::memory_order_release);
    gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);

    if (new_mc + 256u < kMaxGpuMaps - 64u) {
        gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    } else if (new_mc + 256u < kMaxGpuMaps) {
        gpu_map_next_compact_ = new_mc + 256u;
    } else {
        gpu_map_next_compact_ = kMaxGpuMaps;
    }

    platform::Log("nvdrv: compacted gpu_maps_ %zu -> %zu (reclaimed=%zu, nodes=%u/%zu, big=%zu/%zu)",
                  old_mc, new_mc, (old_mc > new_mc) ? (old_mc - new_mc) : 0u,
                  gpu_map_node_used_, kMaxGpuMapNodes,
                  gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps);
    return new_mc;
}

void IpcHle::AddGpuMap(const GpuVaMap& m, bool bump_tlb) {
    size_t mc = gpu_map_count_.load(std::memory_order_relaxed);
    if (m.size == 0) return;
    if (m.cpu_va == 0ull && (mc >= gpu_map_next_compact_ || mc >= kMaxGpuMaps)) {
        // Never silently drop unmap tombstones when gpu_maps_ is at/near capacity:
        // apply the unmap chronologically during compaction so every live entry covered
        // by [m.gpu_va, m.gpu_va + m.size) is trimmed/removed before any capacity check.
        (void)CompactGpuMapsImpl(&m);
        return;
    }
    if (mc >= gpu_map_next_compact_ || mc >= kMaxGpuMaps) {
        mc = CompactGpuMapsImpl(nullptr);
    }
    if (mc >= kMaxGpuMaps) {
        static uint32_t s_map_full_logs = 0u;
        if (s_map_full_logs++ < 16u) {
            platform::Log("nvdrv: WARNING gpu_maps_ full (%zu/%zu, nodes=%u/%zu, big=%zu/%zu) — dropping map gva=0x%llx cpu=0x%llx sz=0x%llx",
                          mc, kMaxGpuMaps, gpu_map_node_used_, kMaxGpuMapNodes,
                          gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps,
                          static_cast<unsigned long long>(m.gpu_va), static_cast<unsigned long long>(m.cpu_va),
                          static_cast<unsigned long long>(m.size));
        }
        return;
    }
    {
        static uint32_t s_map_warn_gen = 0u;
        static size_t s_map_warn_next = (kMaxGpuMaps * 3u) / 4u;
        const uint32_t cur_gen = g_ipc_session_gen.load(std::memory_order_relaxed);
        if (s_map_warn_gen != cur_gen) {
            s_map_warn_gen = cur_gen;
            s_map_warn_next = (kMaxGpuMaps * 3u) / 4u;
        }
        if (mc >= s_map_warn_next) {
            platform::Log("nvdrv: WARNING gpu_maps_ high water %zu/%zu (%.0f%%, nodes=%u/%zu, big=%zu/%zu)",
                          mc, kMaxGpuMaps, (100.0 * static_cast<double>(mc)) / static_cast<double>(kMaxGpuMaps),
                          gpu_map_node_used_, kMaxGpuMapNodes,
                          gpu_big_map_count_.load(std::memory_order_relaxed), kMaxBigGpuMaps);
            if (s_map_warn_next < (kMaxGpuMaps * 9u) / 10u) s_map_warn_next = (kMaxGpuMaps * 9u) / 10u;
            else if (s_map_warn_next < (kMaxGpuMaps * 19u) / 20u) s_map_warn_next = (kMaxGpuMaps * 19u) / 20u;
            else s_map_warn_next = kMaxGpuMaps;
        }
    }
    const uint64_t m_end = m.gpu_va + m.size;
    const uint64_t b0 = m.gpu_va >> 21;
    const uint64_t b1 = (m_end - 1ull) >> 21;
    const uint64_t nb = (b1 >= b0) ? (b1 - b0 + 1ull) : 1ull;

    // Mark any older maps overlapped by this new mapping so TLB entries clip around remaps,
    // and queue GPU VA ranges whose backing CPU address changed for TextureCache invalidation.
    bool overlapped_any = false;
    bool self_overlapped = false;
    uint64_t remap_lo = UINT64_MAX;
    uint64_t remap_hi = 0ull;
    auto note_overlap = [&](const GpuVaMap& om) {
        const uint64_t ov_lo = (om.gpu_va > m.gpu_va) ? om.gpu_va : m.gpu_va;
        const uint64_t om_end = om.gpu_va + om.size;
        const uint64_t ov_hi = (om_end < m_end) ? om_end : m_end;
        if (ov_hi > ov_lo) {
            const uint64_t old_cpu = (om.cpu_va != 0) ? (om.cpu_va + (ov_lo - om.gpu_va)) : 0ull;
            const uint64_t new_cpu = (m.cpu_va != 0) ? (m.cpu_va + (ov_lo - m.gpu_va)) : 0ull;
            if (old_cpu != new_cpu) {
                if (ov_lo < remap_lo) remap_lo = ov_lo;
                if (ov_hi > remap_hi) remap_hi = ov_hi;
            }
        }
    };
    auto visit_existing = [&](uint32_t oidx) {
        const auto& om = gpu_maps_[oidx];
        if (om.gpu_va < m_end && om.gpu_va + om.size > m.gpu_va) {
            if (m.is_implicit != 0u && om.is_implicit == 0u && om.cpu_va != 0ull) {
                self_overlapped = true;
            } else {
                gpu_map_overlapped_[oidx].store(1, std::memory_order_release);
                overlapped_any = true;
                note_overlap(om);
            }
        }
    };
    if (nb <= 128ull && !gpu_map_index_overflow_.load(std::memory_order_relaxed) && !gpu_map_nodes_.empty()) {
        const GpuMapNode* nodes = gpu_map_nodes_.data();
        for (uint64_t b = b0; b <= b1; ++b) {
            const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
            int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
            while (ni >= 0) {
                visit_existing(nodes[ni].map_idx);
                ni = nodes[ni].next;
            }
        }
        const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < bc; ++i) {
            visit_existing(gpu_big_maps_[i]);
        }
    } else {
        for (size_t i = 0; i < mc; ++i) {
            visit_existing(static_cast<uint32_t>(i));
        }
    }
    if (remap_hi > remap_lo) {
        if (m.cpu_va == 0ull) {
            unmapped_gpu_bytes_since_3d_.fetch_add(remap_hi - remap_lo, std::memory_order_relaxed);
        }
        pthread_mutex_lock(&remap_inval_mtx_);
        const uint64_t rlen = remap_hi - remap_lo;
        if (!pending_remap_tex_invals_.empty()) {
            auto& back = pending_remap_tex_invals_.back();
            const uint64_t b_lo = back.first;
            const uint64_t b_hi = b_lo + back.second;
            if (remap_lo <= b_hi && remap_hi >= b_lo) {
                const uint64_t m_lo = (remap_lo < b_lo) ? remap_lo : b_lo;
                const uint64_t m_hi = (remap_hi > b_hi) ? remap_hi : b_hi;
                back = {m_lo, m_hi - m_lo};
            } else if (pending_remap_tex_invals_.size() < 65536u) {
                pending_remap_tex_invals_.push_back({remap_lo, rlen});
            } else {
                const uint64_t m_lo = (remap_lo < b_lo) ? remap_lo : b_lo;
                const uint64_t m_hi = (remap_hi > b_hi) ? remap_hi : b_hi;
                back = {m_lo, m_hi - m_lo};
            }
        } else {
            pending_remap_tex_invals_.push_back({remap_lo, rlen});
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
    } else if (m.size > 0ull && m.cpu_va != 0ull) {
        pthread_mutex_lock(&remap_inval_mtx_);
        if (pending_sparse_map_notifies_.size() < 8192u) {
            pending_sparse_map_notifies_.push_back({m.gpu_va, m.size});
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
    }

    if (m.cpu_va == 0ull && !overlapped_any) {
        return;
    }
    gpu_maps_[mc] = m;
    gpu_map_overlapped_[mc].store(self_overlapped ? 1 : 0, std::memory_order_release);
    gpu_map_count_.store(mc + 1u, std::memory_order_release);
    if (nb <= 128ull && gpu_map_node_used_ + nb <= kMaxGpuMapNodes && !gpu_map_nodes_.empty()) {
        for (uint64_t b = b0; b <= b1; ++b) {
            const uint32_t bi = static_cast<uint32_t>(b & (kGpuMapBuckets - 1u));
            const uint32_t ni = gpu_map_node_used_++;
            const int32_t prev = gpu_map_buckets_[bi].load(std::memory_order_relaxed);
            gpu_map_nodes_[ni] = {static_cast<uint32_t>(mc), prev};
            gpu_map_buckets_[bi].store(static_cast<int32_t>(ni), std::memory_order_release);
        }
    } else {
        const size_t bc = gpu_big_map_count_.load(std::memory_order_relaxed);
        if (bc < kMaxBigGpuMaps) {
            gpu_big_maps_[bc] = static_cast<uint32_t>(mc);
            gpu_big_map_count_.store(bc + 1u, std::memory_order_release);
        } else {
            gpu_map_index_overflow_.store(true, std::memory_order_release);
        }
    }
    if (bump_tlb || overlapped_any) {
        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
    }
    indexed_map_count_.store(mc + 1u, std::memory_order_release);
}

const IpcHle::GpuVaMap* IpcHle::FindGpuMapLockFree(uint64_t gpu_va) const {
    auto pick = [&](int32_t best_exp, int32_t best_imp) -> const GpuVaMap* {
        if (best_exp >= 0) {
            if (gpu_maps_[best_exp].cpu_va != 0ull || best_imp <= best_exp) return &gpu_maps_[best_exp];
            return &gpu_maps_[best_imp];
        }
        return (best_imp >= 0) ? &gpu_maps_[best_imp] : nullptr;
    };
    if (gpu_map_index_overflow_.load(std::memory_order_acquire) || gpu_map_nodes_.empty()) {
        int32_t best_exp = -1;
        int32_t best_imp = -1;
        for (size_t i = gpu_map_count_.load(std::memory_order_acquire); i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
                if (m.is_implicit == 0u) {
                    best_exp = static_cast<int32_t>(i - 1u);
                    break;
                }
                if (best_imp < 0) best_imp = static_cast<int32_t>(i - 1u);
            }
        }
        return pick(best_exp, best_imp);
    }
    int32_t best_exp = -1;
    int32_t best_imp = -1;
    const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kGpuMapBuckets - 1u));
    int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_acquire);
    const GpuMapNode* nodes = gpu_map_nodes_.data();
    while (ni >= 0) {
        const auto& nd = nodes[ni];
        const auto& m = gpu_maps_[nd.map_idx];
        if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
            if (m.is_implicit == 0u) {
                best_exp = static_cast<int32_t>(nd.map_idx);
                break;
            }
            if (best_imp < 0) best_imp = static_cast<int32_t>(nd.map_idx);
        }
        ni = nd.next;
    }
    const size_t bc = gpu_big_map_count_.load(std::memory_order_acquire);
    for (size_t i = bc; i > 0; --i) {
        const uint32_t idx = gpu_big_maps_[i - 1u];
        if (best_exp >= 0 && static_cast<int32_t>(idx) <= best_exp) break;
        const auto& m = gpu_maps_[idx];
        if (gpu_va >= m.gpu_va && gpu_va < m.gpu_va + m.size) {
            if (m.is_implicit == 0u) {
                best_exp = static_cast<int32_t>(idx);
                break;
            }
            if (static_cast<int32_t>(idx) > best_imp) best_imp = static_cast<int32_t>(idx);
        }
    }
    return pick(best_exp, best_imp);
}

IpcHle::GpuVaMap IpcHle::MakeGpuTlbEntry(const GpuVaMap* m, uint64_t gpu_va) const {
    const uint32_t idx = static_cast<uint32_t>(m - gpu_maps_);
    if (gpu_map_overlapped_[idx].load(std::memory_order_acquire) == 0u) {
        return *m;
    }
    const uint64_t b_lo = gpu_va & ~0x1FFFFFull;
    const uint64_t b_hi = b_lo + 0x200000ull;
    uint64_t lo = (m->gpu_va > b_lo) ? m->gpu_va : b_lo;
    uint64_t hi = (m->gpu_va + m->size < b_hi) ? (m->gpu_va + m->size) : b_hi;
    const bool m_imp = (m->is_implicit != 0u);
    const bool m_live_exp = (!m_imp && m->cpu_va != 0ull);
    auto clip_higher = [&](uint32_t nidx, const GpuVaMap& nm) {
        const bool nm_imp = (nm.is_implicit != 0u);
        if (nm_imp && (m_live_exp || nidx <= idx)) return;
        const uint64_t n_end = nm.gpu_va + nm.size;
        if (!nm_imp && nidx < idx && nm.cpu_va == 0) {
            // An implicit winner can rely on an earlier explicit unmap
            // masking a still older explicit mapping at this address.
            // Beyond either end of that unmap the explicit mapping can
            // win again, even when it encloses the entire implicit range.
            // For an explicit winner the traversal omits all older maps.
            if (gpu_va >= nm.gpu_va && gpu_va < n_end) {
                lo = std::max(lo, nm.gpu_va);
                hi = std::min(hi, n_end);
            }
            return;
        }
        if (n_end <= gpu_va && n_end > lo) lo = n_end;
        else if (nm.gpu_va > gpu_va && nm.gpu_va < hi) hi = nm.gpu_va;
    };
    if (gpu_map_index_overflow_.load(std::memory_order_acquire) || gpu_map_nodes_.empty()) {
        const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
        const size_t start = m_imp ? 0u : (idx + 1u);
        for (size_t i = start; i < mc; ++i) clip_higher(static_cast<uint32_t>(i), gpu_maps_[i]);
    } else {
        const uint32_t bi = static_cast<uint32_t>((gpu_va >> 21) & (kGpuMapBuckets - 1u));
        int32_t ni = gpu_map_buckets_[bi].load(std::memory_order_acquire);
        const GpuMapNode* nodes = gpu_map_nodes_.data();
        while (ni >= 0) {
            const auto& nd = nodes[ni];
            if (!m_imp && nd.map_idx <= idx) break;
            clip_higher(nd.map_idx, gpu_maps_[nd.map_idx]);
            ni = nd.next;
        }
        const size_t bc = gpu_big_map_count_.load(std::memory_order_acquire);
        for (size_t i = bc; i > 0; --i) {
            const uint32_t bidx = gpu_big_maps_[i - 1u];
            if (!m_imp && bidx <= idx) break;
            clip_higher(bidx, gpu_maps_[bidx]);
        }
    }
    const uint64_t cva = (m->cpu_va != 0) ? (m->cpu_va + (lo - m->gpu_va)) : 0ull;
    return {lo, cva, hi - lo, m->handle, m->mem_offset, m->alloc_flags, m->map_flags, m->heap_mask, m->nvmap_kind, m->is_implicit};
}

void IpcHle::OnCpuMemoryUnmap(uint64_t cpu_va, uint64_t size) {
    if (cpu_va == 0 || size == 0) return;
#ifndef MARIACHII_PUBLIC_BUILD
    if (mboot_recorder_->IsRecording()) {
        mboot_recorder_->RecordCpuMemoryUnmap(cpu_va, size);
    }
#endif
    const uint64_t cpu_end = cpu_va + size;
    pthread_mutex_lock(&ipc_mtx_);
    const size_t mc0 = gpu_map_count_.load(std::memory_order_acquire);
    bool any_hit = false;
    for (size_t i = 0; i < mc0; ++i) {
        const auto& om = gpu_maps_[i];
        if (om.cpu_va != 0 && om.size > 0 && om.cpu_va < cpu_end && om.cpu_va + om.size > cpu_va) {
            any_hit = true;
            break;
        }
    }
    pthread_mutex_unlock(&ipc_mtx_);
    if (!any_hit) return;
    // Drain any in-flight GPU frame before fastmem unmaps this CPU VA, then tombstone matching GPU VA ranges.
    DrainGpuThread();
    pthread_mutex_lock(&ipc_mtx_);
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    struct CpuUnmapTomb { uint64_t gva; uint64_t sz; uint8_t is_implicit; };
    std::vector<CpuUnmapTomb> tombs;
    for (size_t i = 0; i < mc; ++i) {
        const auto& om = gpu_maps_[i];
        if (om.cpu_va == 0 || om.size == 0) continue;
        if (om.cpu_va < cpu_end && om.cpu_va + om.size > cpu_va) {
            const uint64_t ov_clo = (om.cpu_va > cpu_va) ? om.cpu_va : cpu_va;
            const uint64_t om_cend = om.cpu_va + om.size;
            const uint64_t ov_chi = (om_cend < cpu_end) ? om_cend : cpu_end;
            if (ov_chi > ov_clo) {
                const uint64_t g0 = om.gpu_va + (ov_clo - om.cpu_va);
                const uint64_t gend = g0 + (ov_chi - ov_clo);
                uint64_t cur = g0;
                while (cur < gend) {
                    const GpuVaMap* am = FindGpuMapLockFree(cur);
                    if (am == nullptr) {
                        uint64_t next_g = gend;
                        for (size_t j = 0; j < mc; ++j) {
                            const uint64_t gj = gpu_maps_[j].gpu_va;
                            if (gj > cur && gj < next_g) next_g = gj;
                        }
                        cur = next_g;
                        continue;
                    }
                    const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                    const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                    const uint64_t seg_end = (span_end < gend) ? span_end : gend;
                    if (span.cpu_va != 0ull) {
                        const uint64_t ac_lo = span.cpu_va + (cur - span.gpu_va);
                        const uint64_t ac_hi = ac_lo + (seg_end - cur);
                        if (ac_lo < cpu_end && ac_hi > cpu_va) {
                            uint64_t tg = cur;
                            uint64_t te = seg_end;
                            if (ac_lo < cpu_va) tg += (cpu_va - ac_lo);
                            if (ac_hi > cpu_end) te -= (ac_hi - cpu_end);
                            if (te > tg) tombs.push_back({tg, te - tg, span.is_implicit});
                        }
                    }
                    cur = seg_end;
                }
            }
        }
    }
    if (!tombs.empty()) {
        std::sort(tombs.begin(), tombs.end(), [](const CpuUnmapTomb& a, const CpuUnmapTomb& b) {
            if (a.is_implicit != b.is_implicit) return a.is_implicit < b.is_implicit;
            return a.gva < b.gva;
        });
        std::vector<CpuUnmapTomb> merged;
        merged.reserve(tombs.size());
        for (const auto& t : tombs) {
            if (!merged.empty() && merged.back().is_implicit == t.is_implicit &&
                t.gva <= merged.back().gva + merged.back().sz) {
                const uint64_t ne = std::max(merged.back().gva + merged.back().sz, t.gva + t.sz);
                merged.back().sz = ne - merged.back().gva;
            } else {
                merged.push_back(t);
            }
        }
        for (const auto& t : merged) {
            AddGpuMap({t.gva, 0ull, t.sz, 0u, 0ull, 0u, 0u, 0u, 0u, t.is_implicit}, false);
        }
        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
    }
    pthread_mutex_unlock(&ipc_mtx_);
    // Another guest thread may have started a frame between the drain and the tombstones; it can hold
    // old translations, so wait for it before the caller releases the memory.
    if (!tombs.empty()) DrainGpuThread();
}

template<size_t N>
inline IpcHle::GpuTlbEntry IpcHle::LookupGpuTlb(uint64_t gpu_va, GpuTlbEntry (&cache)[N]) const {
    static_assert(N && (N & (N - 1u)) == 0);
    const uint64_t epoch = gpu_tlb_epoch_.load(std::memory_order_acquire);
    auto& t = cache[((gpu_va >> 16) ^ (gpu_va >> 28)) & (N - 1u)];
    if (t.epoch == epoch && gpu_va >= t.gpu_va && gpu_va - t.gpu_va < t.size) return t;
    const auto* map = FindGpuMapLockFree(gpu_va);
    if (!map) return {};
    const auto span = MakeGpuTlbEntry(map, gpu_va);
    t = {span.gpu_va, span.cpu_va, span.size, epoch};
    return t;
}

uint64_t IpcHle::TranslateGpuVaMapped(uint64_t gpu_va) const {
    return LookupGpuTlb(gpu_va, gpu_tlb_).Translate(gpu_va, nullptr);
}

uint64_t IpcHle::TranslateGpuVaLockFree(uint64_t gpu_va) const {
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        return (m->cpu_va != 0) ? (m->cpu_va + (gpu_va - m->gpu_va)) : 0ull;
    }
    return 0;
}

bool IpcHle::QueryGpuVaMapMeta(uint64_t gpu_va, gpu::GpuMapMeta* out_meta) const {
    if (out_meta == nullptr) return false;
    *out_meta = {};
    if (const GpuVaMap* m = FindGpuMapLockFree(gpu_va)) {
        out_meta->alloc_flags = m->alloc_flags;
        out_meta->map_flags = m->map_flags;
        out_meta->heap_mask = m->heap_mask;
        out_meta->nvmap_kind = m->nvmap_kind;
        out_meta->valid = (m->cpu_va != 0ull);
        if (out_meta->valid) {
            if (cpu_mem_meta_fn_ != nullptr) {
                const uint64_t cpu_va = m->cpu_va + (gpu_va - m->gpu_va);
                cpu_mem_meta_fn_(cpu_mem_meta_ctx_, cpu_va, &out_meta->cpu_perm,
                                 &out_meta->cpu_attr, &out_meta->svc80_attr);
            }
            const size_t n_go = gpu_only_region_count_.load(std::memory_order_acquire);
            for (size_t gi = 0u; gi < n_go; ++gi) {
                if (gpu_va >= gpu_only_regions_[gi].gpu_va && gpu_va < gpu_only_regions_[gi].end_va) {
                    out_meta->gpu_only_region = 1u;
                    break;
                }
            }
        }
        return out_meta->valid;
    }
    return false;
}

uint64_t IpcHle::TranslateGpuVaSpan(uint64_t gpu_va, uint64_t* out_contig) const {
    return LookupGpuTlb(gpu_va, gpu_tlb_).Translate(gpu_va, out_contig);
}

uint64_t IpcHle::TranslateGpuVaSpanIpc(uint64_t gpu_va, uint64_t* out_contig) const {
    return LookupGpuTlb(gpu_va, ipc_gpu_tlb_).Translate(gpu_va, out_contig);
}

bool IpcHle::TranslateGpuVaFullSpanIpc(uint64_t gpu_va, uint64_t* out_base, uint64_t* out_end, uint64_t* out_cva) const {
    const auto t = LookupGpuTlb(gpu_va, ipc_gpu_tlb_);
    if (!t.cpu_va) return false;
    *out_base = t.gpu_va;
    *out_end = t.gpu_va + t.size;
    *out_cva = t.cpu_va;
    return true;
}

uint64_t IpcHle::TranslateGpuVaSpanTS(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id) const {
    const uint32_t wid = worker_id <= kConstantLane ? worker_id : (worker_id & 3u);
    return LookupGpuTlb(gpu_va, worker_tlb_[wid]).Translate(gpu_va, out_contig);
}

uint64_t IpcHle::TranslateGpuVa(uint64_t gpu_va) const {
    const uint64_t mapped = TranslateGpuVaMapped(gpu_va);
    return mapped != 0 ? mapped : gpu_va;
}

uint64_t IpcHle::ResolveNativeImageGpuVa(uint32_t image_id) const {
    if (image_id == 0u) return 0ull;
    uint32_t mem_id = 0;
    uint64_t img_off = 0;
    bool found_img = false;
    for (size_t i = native_imgs_.size(); i > 0; --i) {
        if (native_imgs_[i - 1u].id == image_id) {
            mem_id = native_imgs_[i - 1u].mem_id;
            img_off = native_imgs_[i - 1u].offset;
            found_img = true;
            break;
        }
    }
    if (!found_img) {
        for (size_t i = decoder_imgs_.size(); i > 0; --i) {
            if (decoder_imgs_[i - 1u].id == image_id) {
                mem_id = decoder_imgs_[i - 1u].mem_id;
                img_off = decoder_imgs_[i - 1u].offset;
                found_img = true;
                break;
            }
        }
    }
    if (!found_img) return 0ull;
    uint64_t cpu_addr = 0;
    uint32_t parent = 0;
    uint64_t parent_off = 0;
    bool found_mem = false;
    for (size_t i = native_mems_.size(); i > 0; --i) {
        if (native_mems_[i - 1u].id == mem_id) {
            cpu_addr = native_mems_[i - 1u].addr + img_off;
            parent = native_mems_[i - 1u].parent;
            parent_off = native_mems_[i - 1u].parent_offset + img_off;
            found_mem = true;
            break;
        }
    }
    if (!found_mem) return 0ull;
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    if (parent != 0u) {
        for (size_t i = mc; i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (m.handle == parent && parent_off >= m.mem_offset && parent_off < m.mem_offset + m.size) {
                return m.gpu_va + (parent_off - m.mem_offset);
            }
        }
    }
    if (cpu_addr >= 0x100000ull) {
        for (size_t i = mc; i > 0; --i) {
            const auto& m = gpu_maps_[i - 1u];
            if (cpu_addr >= m.cpu_va && cpu_addr < m.cpu_va + m.size) {
                return m.gpu_va + (cpu_addr - m.cpu_va);
            }
        }
    }
    return 0ull;
}

} // namespace mariachii::kernel

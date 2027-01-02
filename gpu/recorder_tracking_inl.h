// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Public inline definitions included after the complete ParallelRecorder declaration.

namespace mariachii::gpu {

inline void ParallelRecorder::NotifySparseTextureMaps(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    tex_cache_.NotifySparseRangesMapped(ranges, count);
}

inline void ParallelRecorder::AddMergedShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                                  uint64_t lo, uint64_t hi) {
    for (auto& sp : spans) {
        if (lo <= sp.second + 0x10000ull && hi + 0x10000ull >= sp.first) {
            if (lo < sp.first) sp.first = lo;
            if (hi > sp.second) sp.second = hi;
            return;
        }
    }
    spans.push_back({lo, hi});
}

inline void ParallelRecorder::AddExactShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                                 uint64_t lo, uint64_t hi) {
    if (hi <= lo) return;
    auto it = std::lower_bound(spans.begin(), spans.end(), lo,
                               [](const std::pair<uint64_t, uint64_t>& a, uint64_t v) { return a.second < v; });
    if (it == spans.end() || hi < it->first) {
        spans.insert(it, {lo, hi});
        return;
    }
    if (lo < it->first) it->first = lo;
    if (hi > it->second) it->second = hi;
    auto next = it + 1;
    while (next != spans.end() && next->first <= it->second) {
        if (next->second > it->second) it->second = next->second;
        ++next;
    }
    if (next != it + 1) spans.erase(it + 1, next);
}

inline bool ParallelRecorder::OverlapsExactShaderSpan(uint64_t lo, uint64_t hi) const {
    if (hi <= lo || shader_exact_gva_spans_.empty() || lo >= shader_gva_max_ || hi <= shader_gva_min_) {
        return false;
    }
    auto it = std::lower_bound(shader_exact_gva_spans_.begin(), shader_exact_gva_spans_.end(), lo,
                               [](const std::pair<uint64_t, uint64_t>& a, uint64_t v) { return a.second <= v; });
    return it != shader_exact_gva_spans_.end() && it->first < hi;
}

inline bool ParallelRecorder::HasShaderSpanOverlap(const std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                                   uint64_t min_gva, uint64_t max_gva,
                                                   const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (ranges == nullptr || count == 0u || spans.empty() || min_gva >= max_gva) return false;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t lo = ranges[i].first;
        const uint64_t sz = ranges[i].second;
        if (sz == 0ull || lo >= max_gva || lo + sz <= min_gva) continue;
        const uint64_t hi = lo + sz;
        for (const auto& sp : spans) {
            if (lo < sp.second && hi > sp.first) return true;
        }
    }
    return false;
}

inline void ParallelRecorder::SetDirtyPageRing(uint8_t* const tables[4]) {
    for (int i = 0; i < 4; ++i) dirty_ring_[i] = tables[i];
    use_dirty_ring_ = (tables[0] != nullptr && tables[1] != nullptr &&
                       tables[2] != nullptr && tables[3] != nullptr);
    guest_dirty_pages_ = tables[0];
    for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
        slot_dirty_ring_idx_[s].store(UINT32_MAX, std::memory_order_release);
    }
}

inline void ParallelRecorder::SetCurrentDirtyTableIndex(uint32_t idx, bool scrub_retired) {
    if (dp_scrub_ != nullptr) ScrubRetiredDirtyRingTable();
    cur_dirty_ring_idx_.store(idx & 3u, std::memory_order_release);
    scrub_retired_dirty_ = scrub_retired;
    dirty_snapshot_active_ = false;
}

inline void ParallelRecorder::BeginDirtyPageSnapshot() {
    if (dirty_snapshot_active_) return;
    dirty_snapshot_active_ = true;
    SnapshotAndPromoteDirtyPages();
}

inline bool ParallelRecorder::HasDirtyPageTracking() const {
    return use_dirty_ring_ ? (dp_cur_ != nullptr && dp_prev_ != nullptr) : (guest_dirty_pages_ != nullptr);
}

inline bool ParallelRecorder::AnyNonZeroBytes(const uint8_t* p, uint32_t n) {
    uint32_t i = 0;
#ifdef __AVX2__
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        if (!_mm256_testz_si256(v, v)) return true;
    }
#endif
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        if (w != 0ull) return true;
    }
    for (; i < n; ++i) {
        if (__atomic_load_n(&p[i], __ATOMIC_RELAXED) != 0u) return true;
    }
    return false;
}

inline bool ParallelRecorder::AnyNonZeroBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
    uint32_t i = 0;
#ifdef __AVX2__
    for (; i + 32u <= n; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i vo = _mm256_or_si256(va, vb);
        if (!_mm256_testz_si256(vo, vo)) return true;
    }
#endif
    for (; i + 8u <= n; i += 8u) {
        uint64_t wa = 0, wb = 0;
        std::memcpy(&wa, a + i, 8u);
        std::memcpy(&wb, b + i, 8u);
        if ((wa | wb) != 0ull) return true;
    }
    for (; i < n; ++i) {
        if ((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) != 0u) return true;
    }
    return false;
}

inline bool ParallelRecorder::AnyCpuDirtyBytes(const uint8_t* p, uint32_t n) {
    constexpr uint64_t kMask64 = 0x0303030303030303ull;
    uint32_t i = 0;
#ifdef __AVX2__
    const __m256i m256 = _mm256_set1_epi8(0x03);
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        if (!_mm256_testz_si256(v, m256)) return true;
    }
#endif
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        if ((w & kMask64) != 0ull) return true;
    }
    for (; i < n; ++i) {
        if ((__atomic_load_n(&p[i], __ATOMIC_RELAXED) & 3u) != 0u) return true;
    }
    return false;
}

inline bool ParallelRecorder::AnyCpuDirtyBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
    constexpr uint64_t kMask64 = 0x0303030303030303ull;
    uint32_t i = 0;
#ifdef __AVX2__
    const __m256i m256 = _mm256_set1_epi8(0x03);
    for (; i + 32u <= n; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i vo = _mm256_or_si256(va, vb);
        if (!_mm256_testz_si256(vo, m256)) return true;
    }
#endif
    for (; i + 8u <= n; i += 8u) {
        uint64_t wa = 0, wb = 0;
        std::memcpy(&wa, a + i, 8u);
        std::memcpy(&wb, b + i, 8u);
        if (((wa | wb) & kMask64) != 0ull) return true;
    }
    for (; i < n; ++i) {
        if (((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) & 3u) != 0u) return true;
    }
    return false;
}

inline bool ParallelRecorder::IsCpuDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const {
    const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
    const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
    const uint64_t cnt = (s1 - s0) + 1ull;
    if (__builtin_expect(cnt <= cpu::kDirtyPageEntries, 1)) {
        const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
        if (idx0 + cnt <= cpu::kDirtyPageEntries) {
            if (use_dirty_ring_) return AnyCpuDirtyBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
            return AnyCpuDirtyBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
        }
        const uint32_t first_n = static_cast<uint32_t>(cpu::kDirtyPageEntries - idx0);
        const uint32_t second_n = static_cast<uint32_t>(cnt - first_n);
        if (use_dirty_ring_) {
            return AnyCpuDirtyBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, first_n) ||
                   AnyCpuDirtyBytesOr(dp_cur_, dp_prev_, second_n);
        }
        return AnyCpuDirtyBytes(guest_dirty_pages_ + idx0, first_n) ||
               AnyCpuDirtyBytes(guest_dirty_pages_, second_n);
    }
    return use_dirty_ring_ ? AnyCpuDirtyBytesOr(dp_cur_, dp_prev_, cpu::kDirtyPageEntries)
                           : AnyCpuDirtyBytes(guest_dirty_pages_, cpu::kDirtyPageEntries);
}

inline bool ParallelRecorder::IsDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const {
    const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
    const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
    const uint64_t cnt = (s1 - s0) + 1ull;
    if (__builtin_expect(cnt <= cpu::kDirtyPageEntries, 1)) {
        const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
        if (idx0 + cnt <= cpu::kDirtyPageEntries) {
            if (use_dirty_ring_) return AnyNonZeroBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
            return AnyNonZeroBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
        }
        const uint32_t first_n = static_cast<uint32_t>(cpu::kDirtyPageEntries - idx0);
        const uint32_t second_n = static_cast<uint32_t>(cnt - first_n);
        if (use_dirty_ring_) {
            return AnyNonZeroBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, first_n) ||
                   AnyNonZeroBytesOr(dp_cur_, dp_prev_, second_n);
        }
        return AnyNonZeroBytes(guest_dirty_pages_ + idx0, first_n) ||
               AnyNonZeroBytes(guest_dirty_pages_, second_n);
    }
    return use_dirty_ring_ ? AnyNonZeroBytesOr(dp_cur_, dp_prev_, cpu::kDirtyPageEntries)
                           : AnyNonZeroBytes(guest_dirty_pages_, cpu::kDirtyPageEntries);
}

inline bool ParallelRecorder::IsCpuDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
    if (!HasDirtyPageTracking() || sz == 0ull) return false;
    const uint64_t end_va = cpu_va + sz - 1ull;
    if (IsCpuDirtyPageRangeRaw(cpu_va, end_va)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, end_va), 0)) {
        const uint64_t rng_end = cpu_va + sz;
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va < al.dst + al.size && rng_end > al.dst) {
                const uint64_t ov_lo = (cpu_va > al.dst) ? cpu_va : al.dst;
                const uint64_t ov_hi = (rng_end < al.dst + al.size) ? rng_end : (al.dst + al.size);
                const uint64_t p_lo = al.src + (ov_lo - al.dst);
                if (IsCpuDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
            }
            if (cpu_va < al.src + al.size && rng_end > al.src) {
                const uint64_t ov_lo = (cpu_va > al.src) ? cpu_va : al.src;
                const uint64_t ov_hi = (rng_end < al.src + al.size) ? rng_end : (al.src + al.size);
                const uint64_t p_lo = al.dst + (ov_lo - al.src);
                if (IsCpuDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
            }
        }
    }
    return false;
}

inline bool ParallelRecorder::IsDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
    if (!HasDirtyPageTracking() || sz == 0ull) return false;
    const uint64_t end_va = cpu_va + sz - 1ull;
    if (IsDirtyPageRangeRaw(cpu_va, end_va)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, end_va), 0)) {
        const uint64_t rng_end = cpu_va + sz;
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va < al.dst + al.size && rng_end > al.dst) {
                const uint64_t ov_lo = (cpu_va > al.dst) ? cpu_va : al.dst;
                const uint64_t ov_hi = (rng_end < al.dst + al.size) ? rng_end : (al.dst + al.size);
                const uint64_t p_lo = al.src + (ov_lo - al.dst);
                if (IsDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
            }
            if (cpu_va < al.src + al.size && rng_end > al.src) {
                const uint64_t ov_lo = (cpu_va > al.src) ? cpu_va : al.src;
                const uint64_t ov_hi = (rng_end < al.src + al.size) ? rng_end : (al.src + al.size);
                const uint64_t p_lo = al.dst + (ov_lo - al.src);
                if (IsDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
            }
        }
    }
    return false;
}

inline bool ParallelRecorder::IsDirtyPageRangeCurFrame(uint64_t cpu_va, uint64_t sz) const {
    if (!HasDirtyPageTracking() || sz == 0ull) return false;
    const uint64_t end_va = cpu_va + sz - 1ull;
    const bool may_alias = MayHaveFrameAlias(cpu_va, end_va);
    const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
    const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
    const uint64_t cnt = (s1 - s0) + 1ull;
    if (__builtin_expect(!may_alias && cnt <= cpu::kDirtyPageEntries, 1)) {
        const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
        if (idx0 + cnt <= cpu::kDirtyPageEntries) {
            const uint8_t* tab = use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_;
            return AnyNonZeroBytes(tab + idx0, static_cast<uint32_t>(cnt));
        }
    }
    constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
    uint64_t pg = cpu_va & ~kMask;
    const uint64_t end_pg = end_va & ~kMask;
    while (pg <= end_pg) {
        if (IsDirtyPageCurFrame(pg)) return true;
        pg += cpu::kDirtyPageSize;
    }
    return false;
}

inline void ParallelRecorder::AddHwAliasRange(uint64_t dst, uint64_t src, uint64_t size) {
    if (size == 0u || dst == src) return;
    std::lock_guard<std::mutex> lk(hw_alias_mtx_);
    hw_aliases_.push_back({dst, src, size});
}

inline void ParallelRecorder::RemoveHwAliasRange(uint64_t dst, uint64_t size) {
    if (size == 0u) return;
    std::lock_guard<std::mutex> lk(hw_alias_mtx_);
    const uint64_t end = dst + size;
    size_t w = 0;
    for (size_t i = 0; i < hw_aliases_.size(); ++i) {
        const auto& r = hw_aliases_[i];
        if (r.dst < end && r.dst + r.size > dst) continue;
        hw_aliases_[w++] = r;
    }
    hw_aliases_.resize(w);
}

inline bool ParallelRecorder::IsDirtySlotRaw(uint32_t slot) const {
    if (use_dirty_ring_) {
        return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) != 0u;
    }
    return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
}

inline bool ParallelRecorder::IsDirtySlotCurOnly(uint32_t slot) const {
    if (use_dirty_ring_) {
        return __atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) != 0u;
    }
    return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
}

inline bool ParallelRecorder::IsCpuDirtySlotRaw(uint32_t slot) const {
    if (use_dirty_ring_) {
        return ((__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                 __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) & 3u) != 0u;
    }
    return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
}

inline bool ParallelRecorder::IsCpuDirtySlotCurOnly(uint32_t slot) const {
    if (use_dirty_ring_) {
        return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
    }
    return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
}

inline bool ParallelRecorder::IsCpuDirtyPageCurFrame(uint64_t cpu_va) const {
    const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
    if (IsCpuDirtySlotCurOnly(slot)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, cpu_va), 0)) {
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                const uint64_t partner = al.src + (cpu_va - al.dst);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsCpuDirtySlotCurOnly(pslot)) return true;
            } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                const uint64_t partner = al.dst + (cpu_va - al.src);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsCpuDirtySlotCurOnly(pslot)) return true;
            }
        }
    }
    return false;
}

inline bool ParallelRecorder::IsCpuDirtyPage(uint64_t cpu_va) const {
    const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
    if (IsCpuDirtySlotRaw(slot)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, cpu_va), 0)) {
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                const uint64_t partner = al.src + (cpu_va - al.dst);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsCpuDirtySlotRaw(pslot)) return true;
            } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                const uint64_t partner = al.dst + (cpu_va - al.src);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsCpuDirtySlotRaw(pslot)) return true;
            }
        }
    }
    return false;
}

inline bool ParallelRecorder::IsDirtyPageCurFrame(uint64_t cpu_va) const {
    const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
    if (IsDirtySlotCurOnly(slot)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, cpu_va), 0)) {
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                const uint64_t partner = al.src + (cpu_va - al.dst);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsDirtySlotCurOnly(pslot)) return true;
            } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                const uint64_t partner = al.dst + (cpu_va - al.src);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsDirtySlotCurOnly(pslot)) return true;
            }
        }
    }
    return false;
}

inline bool ParallelRecorder::IsDirtyPage(uint64_t cpu_va) const {
    const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
    if (IsDirtySlotRaw(slot)) return true;
    if (__builtin_expect(MayHaveFrameAlias(cpu_va, cpu_va), 0)) {
        for (const auto& al : frame_hw_aliases_) {
            if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                const uint64_t partner = al.src + (cpu_va - al.dst);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsDirtySlotRaw(pslot)) return true;
            } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                const uint64_t partner = al.dst + (cpu_va - al.src);
                const uint32_t pslot =
                    static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                if (IsDirtySlotRaw(pslot)) return true;
            }
        }
    }
    return false;
}

} // namespace mariachii::gpu

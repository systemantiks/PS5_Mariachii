// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"

namespace mariachii::gpu {

uint64_t ParallelRecorder::TestEnsureGwSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                                            uint64_t (*translate_va)(uint64_t, void*), void* user,
                                            TranslateSpanFn translate_span, bool exact_size) {
    return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, true,
                                 translate_va, user, nullptr, translate_span, false, exact_size);
}

uint64_t ParallelRecorder::TestEnsureRoSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                                            uint64_t (*translate_va)(uint64_t, void*), void* user,
                                            TranslateSpanFn translate_span, bool exact_size) {
    return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, false,
                                 translate_va, user, nullptr, translate_span, false, exact_size);
}

uint32_t ParallelRecorder::TestCountGwSsbosCovering(uint64_t gva) const {
    uint32_t cnt = 0;
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
            ++cnt;
        }
    }
    return cnt;
}

bool ParallelRecorder::TestWasCpuRangeDirtySince(uint64_t cpu_va, uint64_t sz, uint32_t since_frame) const {
    return WasCpuRangeDirtySince(cpu_va, sz, since_frame);
}

uint32_t ParallelRecorder::TestReadSsboPoolU32(uint64_t hva) const {
    if (!ssbo_pool_.MappedBase() || hva < ssbo_pool_.GpuBase()) return 0u;
    const uint64_t off = hva - ssbo_pool_.GpuBase();
    if (off + 4u > ssbo_pool_.Capacity()) return 0u;
    uint32_t v = 0u;
    std::memcpy(&v, ssbo_pool_.MappedBase() + off, 4u);
    return v;
}

bool ParallelRecorder::TestShrinkReplaySsbo(uint64_t gva, uint32_t bytes) {
    for (auto& entry : ssbo_entries_) {
        if (!entry.gpu_written || entry.guest_va != gva || bytes >= entry.size || entry.UsesLargeShadow()) continue;
        entry.size = bytes;
        entry.shadow_words.resize(bytes / 4u);
        entry.gpu_words.resize(bytes / 4u);
        entry.shadow_flags.resize(bytes / 4u);
        ++entry.entry_gen;
        return true;
    }
    return false;
}

void ParallelRecorder::TestSeedGwSsboGpuWord(uint64_t gva, uint32_t word_idx, uint32_t val) {
    if (!ssbo_pool_.MappedBase()) return;
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0ull || e.guest_va != gva) continue;
        const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
        if (off + 4u > ssbo_pool_.Capacity()) return;
        std::memcpy(ssbo_pool_.MappedBase() + off, &val, 4u);
        if (!e.UsesLargeShadow()) {
            if (word_idx < e.shadow_words.size()) e.shadow_words[word_idx] = val;
            if (word_idx < e.gpu_words.size()) e.gpu_words[word_idx] = val;
            if (word_idx < e.shadow_flags.size()) e.shadow_flags[word_idx] = kSsboWordGpuWrote;
        }
        return;
    }
}

bool ParallelRecorder::TestGetSsboWordShadow(uint64_t gva, uint32_t word_idx,
                                             uint32_t* out_shadow, uint32_t* out_gpu, uint8_t* out_flags) const {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0ull || e.guest_va != gva || e.UsesLargeShadow()) continue;
        if (word_idx >= e.shadow_words.size() || word_idx >= e.gpu_words.size() ||
            word_idx >= e.shadow_flags.size()) return false;
        if (out_shadow) *out_shadow = e.shadow_words[word_idx];
        if (out_gpu) *out_gpu = e.gpu_words[word_idx];
        if (out_flags) *out_flags = e.shadow_flags[word_idx];
        return true;
    }
    return false;
}

size_t ParallelRecorder::TestGetSsboHostOff(uint64_t gva) const {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) return e.host_off[0];
    }
    return SIZE_MAX;
}

bool ParallelRecorder::TestPreSyncGuardedLargePage0(uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
                                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                    TranslateSpanFn translate_span,
                                                    TranslateSpanWorkerFn translate_span_ts,
                                                    uint32_t* out_pool_val, bool* out_emitted_zero_patch,
                                                    uint32_t* out_created_frame) {
    if (!ssbo_pool_.MappedBase()) return false;
    uint32_t target_idx = UINT32_MAX;
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) {
            target_idx = idx;
            break;
        }
    }
    if (target_idx == UINT32_MAX) return false;
    auto& e = ssbo_entries_[target_idx];
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    e.last_gpu_write_frame = cur_frame;
    e.last_used_frame = cur_frame;
    e.last_presync_frame = 0u;
    e.large_shadow.reset();
    pending_cpu_ssbo_patches_.clear();
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    bool emitted_zero = false;
    pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
        if (w.entry_idx == target_idx && w.word_idx == word_idx && w.value == 0u) {
            emitted_zero = true;
        }
    });
    pending_cpu_ssbo_patches_.clear();
    uint32_t pool_val = 0u;
    const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
    if (off + 4u <= ssbo_pool_.Capacity()) {
        std::memcpy(&pool_val, ssbo_pool_.MappedBase() + off, 4u);
    }
    uint32_t cf = 0u;
    if (e.large_shadow) {
        if (const auto* pg = e.large_shadow->FindPage(word_idx >> kSsboHashBlockShift)) {
            cf = pg->created_frame;
        }
    }
    if (out_pool_val) *out_pool_val = pool_val;
    if (out_emitted_zero_patch) *out_emitted_zero_patch = emitted_zero;
    if (out_created_frame) *out_created_frame = cf;
    return true;
}

bool ParallelRecorder::TestPreSyncGuardedLargeCrossFramePage(
    uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
    uint64_t (*translate_va)(uint64_t, void*), void* user,
    TranslateSpanFn translate_span,
    TranslateSpanWorkerFn translate_span_ts,
    uint32_t* out_pool_val, bool* out_emitted_zero_patch,
    uint8_t* out_shadow_flag) {
    if (!ssbo_pool_.MappedBase()) return false;
    uint32_t target_idx = UINT32_MAX;
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) {
            target_idx = idx;
            break;
        }
    }
    if (target_idx == UINT32_MAX) return false;
    auto& e = ssbo_entries_[target_idx];
    if (!e.UsesLargeShadow()) return false;
    const uint32_t page_idx = word_idx >> kSsboHashBlockShift;
    const uint32_t lw = word_idx & (kLargeSsboPageWords - 1u);
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    e.last_gpu_write_frame = cur_frame;
    e.last_used_frame = cur_frame;
    e.large_shadow.reset();
    const bool created = EnsureLargeShadowPageSafe(
        target_idx, page_idx, cur_frame, fastmem_base, translate_va, user, translate_span);
    if (!created) return false;
    const uint64_t saved_seq = gpu_submit_seq_;
    gpu_submit_seq_ = saved_seq + 1ull;
    e.last_presync_frame = cur_frame;
    e.last_used_frame = cur_frame + 1u;
    pending_cpu_ssbo_patches_.clear();
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    gpu_submit_seq_ = saved_seq;
    bool emitted_zero = false;
    pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
        if (w.entry_idx == target_idx && w.word_idx == word_idx && w.value == 0u) {
            emitted_zero = true;
        }
    });
    pending_cpu_ssbo_patches_.clear();
    uint32_t pool_val = 0u;
    const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
    if (off + 4u <= ssbo_pool_.Capacity()) {
        std::memcpy(&pool_val, ssbo_pool_.MappedBase() + off, 4u);
    }
    uint8_t sflag = 0u;
    if (e.large_shadow) {
        if (const auto* pg = e.large_shadow->FindPage(page_idx)) {
            sflag = pg->shadow_flags[lw];
        }
    }
    if (out_pool_val) *out_pool_val = pool_val;
    if (out_emitted_zero_patch) *out_emitted_zero_patch = emitted_zero;
    if (out_shadow_flag) *out_shadow_flag = sflag;
    return true;
}

uint32_t ParallelRecorder::TestCountLiveRtSlotsForVa(uint64_t rva) const {
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].image != VK_NULL_HANDLE && rt_pool_[s].rt_va == rva) ++cnt;
    }
    return cnt;
}

uint16_t ParallelRecorder::TestGetSsboDrainCount(uint64_t gva) const {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
            return e.gw_drain_count;
        }
    }
    return 0xFFFFu;
}

void ParallelRecorder::TestSetSsboDrainCount(uint64_t gva, uint16_t count) {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
            e.gw_drain_count = count;
            return;
        }
    }
}

void ParallelRecorder::TestSetSsboDeferred(uint64_t gva, uint8_t deferred, uint32_t age_frames,
                                           bool drop_pending_rb) {
    const uint32_t cur_f = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
            __atomic_store_n(&e.gpu_rb_deferred, deferred, __ATOMIC_RELAXED);
            if (drop_pending_rb) {
                for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                    auto& rbl = pending_ssbo_readback_[sl];
                    rbl.erase(std::remove(rbl.begin(), rbl.end(), idx), rbl.end());
                    ssbo_hash_meta_[sl].clear();
                    ssbo_hash_job_count_[sl] = 0u;
                }
            }
            if (age_frames > 0u) {
                const uint32_t aged = (cur_f > age_frames) ? (cur_f - age_frames) : 1u;
                e.last_gpu_write_frame = aged;
                e.last_used_frame = aged;
                e.last_rb_enqueued_frame = aged;
                e.prev_rb_enqueued_frame = 0u;
            }
            return;
        }
    }
}

void ParallelRecorder::TestEnqueueDeferredReadbacks(uint32_t slot) {
    EnqueueDeferredGpuOnlyReadbacks(slot);
}

void ParallelRecorder::TestSetSsboCpuNoAccess(uint64_t gva, bool enabled) {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && e.guest_va == gva) {
            e.cpu_no_access = enabled;
            return;
        }
    }
}

bool ParallelRecorder::TestIsSsboCpuNoAccess(uint64_t gva) const {
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[idx];
        if (e.gpu_written && e.host_va[0] != 0 && e.guest_va == gva) return e.cpu_no_access;
    }
    return false;
}

void ParallelRecorder::TestRunPreSyncFrame(const uint8_t* fastmem_base,
                                           uint64_t (*translate_va)(uint64_t, void*), void* user,
                                           TranslateSpanFn translate_span,
                                           TranslateSpanWorkerFn translate_span_ts,
                                           std::vector<TestPreSyncPatch>* out_patches) {
    ++gpu_submit_seq_;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    for (const uint32_t idx : gpu_written_ssbo_indices_) {
        if (idx < ssbo_entries_.size() && ssbo_entries_[idx].gpu_written) {
            ssbo_entries_[idx].last_used_frame = cur_frame;
        }
    }
    pending_cpu_ssbo_patches_.clear();
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    if (out_patches) out_patches->clear();
    pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
        if (w.host_off + 4u <= ssbo_pool_.Capacity() && ssbo_pool_.MappedBase()) {
            std::memcpy(ssbo_pool_.MappedBase() + w.host_off, &w.value, 4u);
        }
        if (out_patches && w.entry_idx < ssbo_entries_.size()) {
            out_patches->push_back({ssbo_entries_[w.entry_idx].guest_va, w.word_idx, w.value});
        }
    });
    pending_cpu_ssbo_patches_.clear();
}

} // namespace mariachii::gpu

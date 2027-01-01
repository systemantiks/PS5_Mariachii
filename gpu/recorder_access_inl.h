// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Public inline definitions included after the complete ParallelRecorder declaration.

namespace mariachii::gpu {

inline void ParallelRecorder::SetStaticVtxBankUsage(size_t bank_size, size_t used0, size_t used1) {
    static_vtx_bank_size_.store(bank_size, std::memory_order_relaxed);
    static_vtx_bank_used_[0].store(used0, std::memory_order_relaxed);
    static_vtx_bank_used_[1].store(used1, std::memory_order_relaxed);
}

inline void ParallelRecorder::SetPendingVbAssign(VbAssignRangeFn fn, void* user) {
    pending_vb_assign_fn_ = fn;
    pending_vb_assign_user_ = user;
}

inline void ParallelRecorder::SetSafeReadGuestCpu(SafeReadGuestCpuFn fn, void* user, bool worker_safe) {
    safe_read_guest_cpu_ = fn;
    safe_read_guest_cpu_user_ = user;
    shader_reader_worker_safe_ = worker_safe && fn;
}

inline void ParallelRecorder::GwBloomInsert(uint64_t bloom[kRecGwBloomWords], uint64_t va) {
    const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 65535u);
    const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 65535u;
    bloom[h1 >> 6] |= (1ull << (h1 & 63u));
    bloom[h2 >> 6] |= (1ull << (h2 & 63u));
}

inline bool ParallelRecorder::GwBloomMayContain(const uint64_t bloom[kRecGwBloomWords], uint64_t va) {
    const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 65535u);
    if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
    const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 65535u;
    return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
}

inline void ParallelRecorder::CopyGpuWrittenFilter(uint64_t out_bloom[kGwBloomWords], bool* out_all,
                                                   uint64_t* out_min_g, uint64_t* out_max_e,
                                                   std::vector<std::pair<uint64_t, uint64_t>>& out_ranges, bool next_frame) {
    RefreshGpuWrittenRanges();
    for (size_t i = 0; i < kGwBloomWords; ++i) {
        out_bloom[i] = gpu_written_bloom_[i] | gpu_written_bloom_[i + kGwBloomWords];
    }
    if (out_all) *out_all = gpu_written_bloom_all_;
    if (out_min_g) *out_min_g = gpu_written_min_g_;
    if (out_max_e) *out_max_e = gpu_written_max_e_;
    out_ranges.clear();
    out_ranges.reserve(gpu_written_ranges_.size());
    for (const auto& r : gpu_written_ranges_) {
        if (next_frame && r.end - r.gva < 4096u &&
            ssbo_entries_[r.entry_idx].last_used_frame + 16u < static_cast<uint32_t>(gpu_submit_seq_ + 2u)) continue;
        out_ranges.emplace_back(r.gva, r.end);
    }
}

inline bool ParallelRecorder::MayPointHitGpuWrittenFast(uint64_t gva) const noexcept {
    if (gpu_written_ranges_.empty() || gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) {
        return false;
    }
    return gpu_written_bloom_all_ || GwBloomMayContain(gpu_written_bloom_, gva & ~0xFFFFull);
}

inline bool ParallelRecorder::IsActiveGpuWrittenVbRange(uint64_t gva, uint32_t bytes) const {
    if (bytes == 0u || gpu_written_ranges_.empty() ||
        gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) {
        return false;
    }
    if (!gpu_written_bloom_all_ && !GwBloomMayContain(gpu_written_bloom_, gva & ~0xFFFFull)) {
        return false;
    }
    const GpuSsboRange* r = FindCoveringGpuWrittenRange(gva, bytes);
    if (r == nullptr || r->xfb_only || r->hva < ssbo_pool_.GpuBase() ||
        r->entry_idx >= ssbo_entries_.size()) {
        return false;
    }
    const auto& e = ssbo_entries_[r->entry_idx];
    const uint32_t next_cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    return e.gpu_written && e.host_va[0] != 0ull && (e.last_used_frame + 8u >= next_cf);
}

inline void ParallelRecorder::NoteSkippedGwVbThisFrame(size_t draw, uint32_t stream) noexcept {
    skipped_vbs_.Mark(draw, stream);
}

inline void ParallelRecorder::SetPresentSurface(uint64_t rt_va, uint32_t shown_w, uint32_t shown_h, bool flip_v) {
    present_rt_va_ = rt_va;
    present_crop_w_ = shown_w;
    present_crop_h_ = shown_h;
    present_flip_v_ = flip_v;
}

inline void ParallelRecorder::SetPresentCrop(uint32_t shown_w, uint32_t shown_h, bool flip_v) {
    SetPresentSurface(0ull, shown_w, shown_h, flip_v);
}

inline bool ParallelRecorder::IsSlotFenceSubmitted(uint32_t s) const {
    return s < kFramesInFlight && __atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE);
}

inline uint64_t ParallelRecorder::SlotFenceGen(uint32_t s) const {
    if (s >= kFramesInFlight) return 0ull;
    const uint64_t g = fence_submit_gen_[s].load(std::memory_order_acquire);
    return ((g & 1ull) == 0ull) ? g : 0ull;
}

inline bool ParallelRecorder::HasCpuVisibleSsboReadbacks(uint32_t slot) const {
    if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
    return pending_ssbo_has_cpu_visible_[slot];
}

inline bool ParallelRecorder::HasPendingDmaSsboReadbacks(uint32_t slot) const {
    if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
    return pending_ssbo_has_dma_rb_[slot];
}

inline bool ParallelRecorder::HasPrevFrameSsboReadbacks(uint32_t slot) const {
    if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
    return pending_ssbo_has_prev_frame_read_[slot];
}

inline void ParallelRecorder::NoteFrameCpuProdMs(double cpu_prod_ms, double gpu_busy_ms) {
    const double s = (cpu_prod_ms < 0.0) ? 0.0 : ((cpu_prod_ms > 25.0) ? 25.0 : cpu_prod_ms);
    const double g = (gpu_busy_ms < 0.0) ? 0.0 : ((gpu_busy_ms > 25.0) ? 25.0 : gpu_busy_ms);
    const double tot = (s + g > 35.0) ? 35.0 : (s + g);
    ema_cpu_prod_ms_ = (ema_cpu_prod_ms_ <= 0.0) ? s : (ema_cpu_prod_ms_ * 0.85 + s * 0.15);
    ema_serial_ms_ = (ema_serial_ms_ <= 0.0) ? tot : (ema_serial_ms_ * 0.85 + tot * 0.15);
    if (!passive_overlap_active_) {
        const bool over_budget = (s > 11.2) || (s >= 2.0 && tot > 14.8);
        if (over_budget) {
            high_cpu_prod_streak_ = (high_cpu_prod_streak_ + 2u <= 16u) ? (high_cpu_prod_streak_ + 2u) : 16u;
            if (high_cpu_prod_streak_ >= 8u &&
                (ema_cpu_prod_ms_ > 9.5 || ema_serial_ms_ > 13.5 || s > 14.0)) {
                passive_overlap_active_ = true;
                low_cpu_prod_streak_ = 0u;
                platform::Log("gpu_sync: passive_overlap=ON (ema_cpu_prod=%.2f ms, ema_serial=%.2f ms, sample=%.2f+%.2f ms)",
                              ema_cpu_prod_ms_, ema_serial_ms_, s, g);
            }
        } else if (high_cpu_prod_streak_ > 0u) {
            --high_cpu_prod_streak_;
        }
    } else {
        if (ema_cpu_prod_ms_ < 7.0 && ema_serial_ms_ < 12.0) {
            if (++low_cpu_prod_streak_ >= 30u) {
                passive_overlap_active_ = false;
                flush_deferred_gpu_only_ = true;
                high_cpu_prod_streak_ = 0u;
                platform::Log("gpu_sync: passive_overlap=OFF (ema_cpu_prod=%.2f ms, ema_serial=%.2f ms)",
                              ema_cpu_prod_ms_, ema_serial_ms_);
            }
        } else {
            low_cpu_prod_streak_ = 0u;
        }
    }
}

inline void ParallelRecorder::ResetPassiveOverlapState() {
    ema_cpu_prod_ms_ = 0.0;
    ema_serial_ms_ = 0.0;
    high_cpu_prod_streak_ = 0u;
    low_cpu_prod_streak_ = 0u;
    if (passive_overlap_active_) flush_deferred_gpu_only_ = true;
    passive_overlap_active_ = false;
}

inline bool ParallelRecorder::FrameCpuReadSsboComputeBound(uint32_t slot, uint32_t* out_first_cs, uint32_t* out_last_cs) const {
    if (slot >= kFramesInFlight || slot_cpu_rb_first_cs_[slot] == UINT32_MAX) return false;
    if (out_first_cs != nullptr) *out_first_cs = slot_cpu_rb_first_cs_[slot];
    if (out_last_cs != nullptr) *out_last_cs = slot_cpu_rb_last_cs_[slot];
    return true;
}

inline bool ParallelRecorder::HasMidFrameCpuRb(uint32_t slot) const {
    return slot_has_mid_frame_cpu_rb_[slot & 1u].load(std::memory_order_acquire);
}

inline bool ParallelRecorder::SlotOccReadyAtMidRb(uint32_t slot) const {
    return slot_occ_ready_at_mid_rb_[slot & 1u].load(std::memory_order_acquire);
}

inline void ParallelRecorder::ClearCpuRbEventArmed(uint32_t slot) {
    cpu_rb_event_armed_[slot & 1u].store(false, std::memory_order_release);
}

inline uint64_t ParallelRecorder::LastKnownGpuBusyNs() const {
    return last_known_gpu_busy_ns_.load(std::memory_order_relaxed);
}

inline uint64_t ParallelRecorder::SlotGpuBusyNs(uint32_t slot) const {
    const uint64_t v = slot_gpu_busy_ns_[slot & 1u].load(std::memory_order_relaxed);
    return (v != 0ull) ? v : LastKnownGpuBusyNs();
}

inline uint64_t ParallelRecorder::LastKnownGameGpuBusyNs() const {
    const uint64_t v = last_known_game_gpu_busy_ns_.load(std::memory_order_relaxed);
    return (v != 0ull) ? v : LastKnownGpuBusyNs();
}

inline uint64_t ParallelRecorder::SlotGameGpuBusyNs(uint32_t slot) const {
    const uint64_t v = slot_game_gpu_busy_ns_[slot & 1u].load(std::memory_order_relaxed);
    return (v != 0ull) ? v : LastKnownGameGpuBusyNs();
}

inline bool ParallelRecorder::HasPendingCopyReadbacks(uint32_t slot) const {
    return slot < kFramesInFlight && !pending_copy_readback_[slot].empty();
}

inline bool ParallelRecorder::HasExplicitCopyReadbacks(uint32_t slot) const {
    if (slot >= kFramesInFlight) return false;
    for (const auto& cr : pending_copy_readback_[slot]) {
        if (cr.gpu_rb_mark_only == 0u) return true;
    }
    return false;
}

inline bool ParallelRecorder::HasGwDmaReadback(uint32_t slot) const {
    return slot < kFramesInFlight && slot_has_gw_dma_rb_[slot];
}

inline void ParallelRecorder::SetQueryMapMetaCallback(QueryMapMetaFn fn, void* user) {
    query_map_meta_fn_ = fn;
    query_map_meta_user_ = user;
}

inline bool ParallelRecorder::HasStagedSsboDeltas() const {
    if (!deferred_gw_growths_.empty()) return true;
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
        if (worker_ssbo_scratch_[w].entry_count > 0u) return true;
    }
    return false;
}

inline void ParallelRecorder::ReclaimCompletedSlotMemory(uint32_t slot) {
    if (slot >= kFramesInFlight || IsSlotFenceSubmitted(slot)) return;
    const uint64_t gen = slot_gen_[slot];
    if (gen == 0ull) return;
    mem_versions_.ReclaimCompletedSlot(slot, gen, [&](uint64_t off, uint32_t bytes) {
        FreeSsboSlice(static_cast<size_t>(off), bytes);
    });
}

inline void ParallelRecorder::WaitAllInFlight() {
    FlushDeferredPrevDrain();
    if (!initialized_ || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE) return;
    for (uint32_t f = 0; f < kFramesInFlight; ++f) {
        CompleteSlotFence(f);
    }
}

inline size_t ParallelRecorder::UboSliceSize() const {
    return DeviceBumpBuffer::SliceBytes(ubo_ring_.Capacity(), kUboSlots);
}

inline uint64_t ParallelRecorder::DefaultUboVa() const {
    return ubo_ring_.GpuBase() + static_cast<uint64_t>(cur_ubo_slot_) * UboSliceSize();
}

inline void ParallelRecorder::WaitIdle() {
    FlushPendingPresents();
    if (initialized_ && ctx_ != nullptr && ctx_->device != VK_NULL_HANDLE) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
    }
}

inline const shader::CompiledPipeline* ParallelRecorder::FindPipelineById(uint32_t pid) const {
    return pipe_cache_.FindById(pid);
}

inline void ParallelRecorder::DecodeTicMipRange(const uint32_t tic[8], uint32_t tex_type,
                                                uint32_t& out_base_mip, uint32_t& out_mip_count) {
    if (tex_type == 7u) { // Texture2DNoMipmap
        out_base_mip = 0u;
        out_mip_count = 1u;
        return;
    }
    const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
    const uint32_t min_mip = tic[7] & 0xFu;
    const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
    const uint32_t eff_base = (min_mip <= max_mip) ? min_mip : 0u;
    const uint32_t eff_max =
        (res_max_mip >= eff_base && res_max_mip <= max_mip) ? res_max_mip : max_mip;
    out_base_mip = eff_base;
    out_mip_count = (eff_max >= eff_base) ? (eff_max - eff_base + 1u) : 1u;
}

inline void ParallelRecorder::QueuePendingVtxCopy(uint8_t* dst, const uint8_t* src, size_t sz) {
    constexpr size_t kChunk = 131072u; // split large dynamic VBs into 128 KiB parallel chunks
    size_t off = 0;
    while (off < sz) {
        const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
        pending_vtx_copies_.push_back({dst + off, src + off, static_cast<uint32_t>(take)});
        off += take;
    }
}

inline void ParallelRecorder::QueuePendingVtxZero(uint8_t* dst, size_t sz) {
    constexpr size_t kChunk = 131072u;
    size_t off = 0;
    while (off < sz) {
        const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
        pending_vtx_copies_.push_back({dst + off, nullptr, static_cast<uint32_t>(take)});
        off += take;
    }
}

inline uint32_t ParallelRecorder::PendingShaderCompileCount() const {
    return async_outstanding_atomic_.load(std::memory_order_relaxed) +
           bg_aco_outstanding_atomic_.load(std::memory_order_relaxed);
}

inline uint32_t ParallelRecorder::CachedPipelineCount() const {
    return static_cast<uint32_t>(pipe_cache_.EntryCount());
}

inline void ParallelRecorder::SetMenuStep(bool active) {
    menu_step_ = active;
    menu_last_present_ = 0;
    menu_pictures_ = 0;
}

inline bool ParallelRecorder::MenuPictures(uint64_t last, unsigned count) const {
    return menu_step_ && count && menu_last_present_ == last && menu_pictures_ == count;
}

inline void ParallelRecorder::SetFastForward(bool enabled, uint64_t display_period_ns, uint64_t early_ns) {
    accelerated_period_ns_ = enabled ? display_period_ns : 0;
    physical_flip_early_ns_ = enabled ? early_ns : 0;
    next_physical_flip_ns_ = 0;
}

inline void ParallelRecorder::SetOffscreenReports(bool enabled) {
    offscreen_reports_ = enabled;
}

inline bool ParallelRecorder::SetHighRefreshOutput(bool enabled) {
    return ctx_ != nullptr && ctx_->SetHighRefreshOutput(enabled);
}

inline void ParallelRecorder::SetPresentPaceHook(PresentPaceFn fn, void* user) {
    present_pace_fn_ = fn;
    present_pace_user_ = user;
}

inline void ParallelRecorder::SetPresentDoneHook(PresentDoneFn fn, void* user) {
    present_done_fn_ = fn;
    present_done_user_ = user;
}

inline void ParallelRecorder::SetNextPresentPaceTick(uint64_t tick, uint64_t pres_seq) {
    next_present_pace_tick_ = tick;
    next_present_seq_ = pres_seq;
}

inline bool ParallelRecorder::IsValidSsboHostRange(uint64_t host_va, uint64_t bytes) const {
    const uint64_t sbase = ssbo_pool_.GpuBase();
    if (sbase == 0ull || host_va < sbase || bytes == 0ull) return false;
    const uint64_t off = host_va - sbase;
    if (off >= ssbo_pool_.Capacity() || bytes > ssbo_pool_.Capacity() - off) return false;
    return ssbo_pool_.IsRangeResident(static_cast<size_t>(off), static_cast<size_t>(bytes));
}

inline const uint8_t* ParallelRecorder::TryMapCbufHostPtr(uint64_t host_va, uint32_t offset, uint32_t bytes) const {
    if (host_va == 0ull || bytes == 0u) return nullptr;
    const uint64_t ubase = ubo_ring_.GpuBase();
    const uint8_t* ucpu = ubo_ring_.MappedBase();
    if (ucpu != nullptr && ubase != 0ull && host_va >= ubase) {
        const uint64_t off = host_va - ubase;
        const uint64_t cap = ubo_ring_.Capacity();
        const uint64_t off_plus = off + static_cast<uint64_t>(offset);
        if (off_plus >= off && off_plus <= cap && static_cast<uint64_t>(bytes) <= cap - off_plus &&
            ubo_ring_.IsRangeResident(static_cast<size_t>(off_plus), bytes)) {
            return ucpu + off_plus;
        }
    }
    const uint64_t sbase = ssbo_pool_.GpuBase();
    const uint8_t* scpu = ssbo_pool_.MappedBase();
    if (scpu != nullptr && sbase != 0ull && host_va >= sbase) {
        const uint64_t off = host_va - sbase;
        const uint64_t cap = ssbo_pool_.Capacity();
        const uint64_t off_plus = off + static_cast<uint64_t>(offset);
        if (off_plus >= off && off_plus <= cap && static_cast<uint64_t>(bytes) <= cap - off_plus &&
            ssbo_pool_.IsRangeResident(static_cast<size_t>(off_plus), bytes)) {
            return scpu + off_plus;
        }
    }
    return nullptr;
}

inline bool ParallelRecorder::BlitsPresent() const {
    return ctx_ != nullptr && ((ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst) || force_readback_);
}

inline const uint32_t* ParallelRecorder::ReadbackRgbaPtr() const {
    return reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase());
}

inline bool ParallelRecorder::IsNativeOrderRange(uint64_t gva, uint64_t size) const {
    if (native_order_ranges_.empty() || size == 0u || gva > UINT64_MAX - size) return false;
    const uint64_t hi = gva + size;
    auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                               std::pair<uint64_t, uint64_t>{gva, 0ull});
    if (it != native_order_ranges_.begin() && std::prev(it)->second > gva) return true;
    return it != native_order_ranges_.end() && it->first < hi;
}

inline bool ParallelRecorder::IsLazyGpuOnlyPageSkipEligible(const LazyGpuOnlyState& s) {
    if (!s.allow_passive_ovl || s.capture_active || s.sync_mode < 1u || s.readback_preempt == 0u) return false;
    if (!s.gpu_written || s.host_va0 == 0ull || s.cpu_no_access) return false;
    if (s.last_eff_vis_cpu_visible || s.feedback_osc_locked || s.cpu_read_tier != 0u || s.tex_alias_sync) {
        return false;
    }
    if (s.last_dma_copy_rb_frame != 0u && s.last_dma_copy_rb_frame + 1u >= s.cur_frame) return false;
    if (!s.read_watcher_active) {
        // Without A64Jit read-watch (PS5 live play), keep compact <= 4 KiB query/counter
        // headers (and any CPU-written <= 64 KiB buffer) 100% drained, while letting
        // steady-state pure GpuOnly SSBOs (> 4 KiB with zero CPU writes, or > 64 KiB)
        // skip per-frame drains and bus-locked CAS storms.
        const uint32_t min_lazy_sz = (s.last_cpu_write_frame == 0u) ? 4096u : 65536u;
        if (s.size <= min_lazy_sz || s.gw_drain_count < 8u) return false;
        if (s.last_cpu_write_frame != 0u && s.cur_frame <= s.last_cpu_write_frame + 30u) return false;
        return true;
    }
    if (s.size <= 16384u || s.gw_drain_count < 4u) return false;
    return true;
}

inline bool ParallelRecorder::ShouldWarmupProbeWrite(const WarmupProbeState& s) {
    if (s.horizon_gpu_only || !s.valid_cpu_va) return false;
    const bool initial_warmup = (s.gw_drain_count <= 1u);
    const bool sporadic_compact =
        (!s.allow_passive_ovl && (s.gw_drain_count <= 2u || s.rb_df > 4u)) ||
        (s.allow_passive_ovl && ((s.gw_drain_count <= 2u && (s.size <= 65536u || s.cpu_read_tier != 0u)) ||
                                 (!s.steady_rendering && s.rb_df > 30u && s.size <= 65536u) ||
                                 (s.rb_df > 4u && s.cpu_read_tier != 0u)));
    if (!initial_warmup && !sporadic_compact) return false;
    // Under passive overlap without A64Jit read-watch:
    // - Graphics-only writes (no compute writer) never stall on warmup probes.
    // - During steady-state 3D rendering, newly streamed or returning GPU-only compute SSBOs
    //   with zero CPU-read/oscillation/DMA/tex-alias evidence still drain asynchronously for
    //   their first 8 frames (feeding SsboOscillationGuard) without stalling frame semaphores.
    // - Boot, loading screens, scene transitions (!steady_rendering), read-watched runs,
    //   DMA readbacks, tex_alias_sync, feedback_osc_locked, and observed CPU reads keep strict sync.
    const bool passive_no_watch_clean =
        s.allow_passive_ovl && !s.use_read_watch &&
        s.cpu_read_tier == 0u && !s.feedback_osc_locked &&
        !s.tex_alias_sync && !s.is_dma_copy_rb;
    if (passive_no_watch_clean && (!s.has_compute_writer || s.steady_rendering)) {
        return false;
    }
    return true;
}

inline bool ParallelRecorder::IsLazyGpuOnlyReadbackEligible(const LazyGpuOnlyState& s) {
    if (!IsLazyGpuOnlyPageSkipEligible(s)) return false;
    if (s.last_cpu_write_frame != 0u && s.cur_frame <= s.last_cpu_write_frame + 16u) return false;
    return true;
}

inline bool ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
    bool read_watcher_active,
    uint32_t size,
    uint16_t gw_drain_count,
    uint32_t last_cpu_write_frame,
    uint32_t cur_frame,
    bool tex_alias_sync) {
    PersistentSsboEntry e{};
    e.gpu_written = true;
    e.host_va[0] = 0x50000000ull;
    e.size = size;
    e.gw_drain_count = gw_drain_count;
    e.last_cpu_write_frame = last_cpu_write_frame;
    e.tex_alias_sync = tex_alias_sync;
    return IsLazyGpuOnlyReadbackEligible(read_watcher_active, /*allow_passive_ovl=*/true,
                                         /*capture_active=*/false, /*sync_mode=*/1u,
                                         /*readback_preempt=*/1u, e, cur_frame);
}

inline bool ParallelRecorder::IsLazyGpuOnlyReadbackEligible(
    bool read_watcher_active,
    bool allow_passive_ovl,
    bool capture_active,
    uint32_t sync_mode,
    uint32_t readback_preempt,
    const PersistentSsboEntry& e,
    uint32_t cur_frame) {
    return IsLazyGpuOnlyReadbackEligible(LazyGpuOnlyState{
        .read_watcher_active = read_watcher_active,
        .allow_passive_ovl = allow_passive_ovl,
        .capture_active = capture_active,
        .sync_mode = sync_mode,
        .readback_preempt = readback_preempt,
        .gpu_written = e.gpu_written,
        .host_va0 = e.host_va[0],
        .cpu_no_access = e.cpu_no_access,
        .last_eff_vis_cpu_visible = e.last_eff_vis_cpu_visible,
        .feedback_osc_locked = e.feedback_osc_locked,
        .cpu_read_tier = e.cpu_read_tier,
        .tex_alias_sync = e.tex_alias_sync,
        .last_dma_copy_rb_frame = e.last_dma_copy_rb_frame,
        .size = e.size,
        .gw_drain_count = e.gw_drain_count,
        .last_cpu_write_frame = e.last_cpu_write_frame,
        .cur_frame = cur_frame,
    });
}

inline const ParallelRecorder::GpuSsboRange* ParallelRecorder::FindCoveringGpuWrittenRange(uint64_t gva, uint32_t min_bytes) const {
    const auto& gss = gpu_written_ranges_;
    if (gss.empty() || gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) return nullptr;
    if (!gpu_written_has_overlaps_) {
        size_t lo = 0u, hi = gss.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (gss[mid].gva <= gva) lo = mid + 1u;
            else hi = mid;
        }
        if (lo == 0u) return nullptr;
        const auto& r = gss[lo - 1u];
        return (gva + min_bytes <= r.end) ? &r : nullptr;
    }
    const GpuSsboRange* best = nullptr;
    auto is_better_gw = [&](const GpuSsboRange* cand, const GpuSsboRange* cur) -> bool {
        if (cur == nullptr) return true;
        const uint64_t cand_span = cand->end - cand->gva;
        const uint64_t cur_span = cur->end - cur->gva;
        if (cand_span != cur_span) return cand_span < cur_span;
        const bool cand_exact = (cand->gva == gva);
        const bool cur_exact = (cur->gva == gva);
        if (cand_exact != cur_exact) return cand_exact;
        const uint32_t cand_wf = (cand->entry_idx < ssbo_entries_.size())
            ? __atomic_load_n(&ssbo_entries_[cand->entry_idx].last_gpu_write_frame, __ATOMIC_RELAXED)
            : 0u;
        const uint32_t cur_wf = (cur->entry_idx < ssbo_entries_.size())
            ? __atomic_load_n(&ssbo_entries_[cur->entry_idx].last_gpu_write_frame, __ATOMIC_RELAXED)
            : 0u;
        if (cand_wf != cur_wf) return cand_wf > cur_wf;
        return cand->entry_idx > cur->entry_idx;
    };
    const auto& disj = gpu_written_disjoint_;
    if (!disj.empty()) {
        size_t lo = 0u, hi = disj.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (disj[mid].gva <= gva) lo = mid + 1u;
            else hi = mid;
        }
        if (lo > 0u) {
            const auto& r = disj[lo - 1u];
            if (gva + min_bytes <= r.end && is_better_gw(&r, best)) best = &r;
        }
    }
    const auto& ovl = gpu_written_overlap_ranges_;
    if (!ovl.empty()) {
        size_t lo = 0u, hi = ovl.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (ovl[mid].prefix_max_end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        for (size_t idx = lo; idx < ovl.size(); ++idx) {
            const auto& r = ovl[idx];
            if (r.gva > gva) break;
            if (gva + min_bytes <= r.end && is_better_gw(&r, best)) {
                best = &r;
            }
        }
    }
    return best;
}

#ifdef MARIACHII_HOST_BUILD
inline bool ParallelRecorder::TestResolveBindlessCbufTableSpan(
    uint64_t tbl_gva, uint64_t tbl_sz_hint,
    const uint8_t* fastmem_base,
    TranslateSpanFn translate_span,
    uint64_t (*translate_va)(uint64_t, void*), void* user,
    uint64_t* out_base, uint32_t* out_size,
    uint32_t* out_tbl_size) {
    return ResolveBindlessCbufTableSpan(tbl_gva, tbl_sz_hint, fastmem_base, translate_span,
                                        translate_va, nullptr, 0u, user, out_base, out_size,
                                        out_tbl_size);
}

inline void ParallelRecorder::TestSyncBindlessTicTscHeap(
    uint64_t tic_pool_va, uint64_t tsc_pool_va,
    const uint8_t* fastmem_base, TranslateSpanFn translate_span,
    uint64_t (*translate_va)(uint64_t, void*), void* user,
    VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*),
    void* cb_user, uint64_t cur_rt_frame,
    const BindlessDemand* demand,
    bool is_maxwell_gob) {
    SyncBindlessTicTscHeap(tic_pool_va, tsc_pool_va, fastmem_base, translate_span,
                           translate_va, user, ensure_cb, flush_cb, cb_user, cur_rt_frame, demand,
                           is_maxwell_gob);
}

inline bool ParallelRecorder::TestBindlessTicActive(uint32_t idx) const {
    return idx < bindless_tic_active_mask_.size() && (bindless_tic_active_mask_[idx] & 0x4Fu);
}
#endif

} // namespace mariachii::gpu

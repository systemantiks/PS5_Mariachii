// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_gpu_submit.h"
#include "kernel/clock_domains.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "kernel/frame_timeline.h"
#include "kernel/ipc_hle.h"
#include "gpu/debug_server.h"
#include "gpu/geometry_plan.h"
#include "kernel/vertex_preflight.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/microkernel.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/sigaltstack_guard.h"
#include "platform/mcrash.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <unistd.h>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {
using namespace ipc_internal;

void IpcHle::AddSemRegion(uint64_t start) {
    const uint64_t key = (start & ~0xFFFull) | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((start >> 12) * 11400714819323198485ull) >> 50) & mask;
    size_t first_tomb = kSemRegionTableSize;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_relaxed);
        if (v == key) return;
        if (v == kSemRegionTombstone) {
            if (first_tomb == kSemRegionTableSize) first_tomb = i;
            continue;
        }
        if (v == 0ull) {
            const size_t dst = (first_tomb != kSemRegionTableSize) ? first_tomb : i;
            sem_region_table_[dst].store(key, std::memory_order_release);
            ++sem_region_count_;
            return;
        }
    }
    if (first_tomb != kSemRegionTableSize) {
        sem_region_table_[first_tomb].store(key, std::memory_order_release);
        ++sem_region_count_;
    }
}

void IpcHle::RemoveSemRegion(uint64_t start) {
    const uint64_t base = start & ~0xFFFull;
    const uint64_t key = base | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((start >> 12) * 11400714819323198485ull) >> 50) & mask;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_relaxed);
        if (v == 0ull) break;
        if (v == key) {
            sem_region_table_[i].store(kSemRegionTombstone, std::memory_order_release);
            if (sem_region_count_ > 0) --sem_region_count_;
            break;
        }
    }
    // Scrub any direct-release marks belonging to this destroyed region's first page.
    for (size_t i = 0; i < kSemDirectTableSize; ++i) {
        const uint64_t w = sem_direct_words_[i].load(std::memory_order_relaxed);
        if (w != 0ull && w != kSemRegionTombstone) {
            const uint64_t addr = w & ~3ull;
            if (addr >= base && addr < base + 0x1000ull) {
                sem_direct_words_[i].store(kSemRegionTombstone, std::memory_order_release);
            }
        }
    }
}

bool IpcHle::IsSemRegionFirstPage(uint64_t cpu_va) const {
    const uint64_t base = cpu_va & ~0xFFFull;
    if (base == 0ull) return false;
    const uint64_t key = base | 1ull;
    const size_t mask = kSemRegionTableSize - 1u;
    size_t slot = static_cast<size_t>(((base >> 12) * 11400714819323198485ull) >> 50) & mask;
    for (size_t p = 0; p < kSemRegionTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_region_table_[i].load(std::memory_order_acquire);
        if (v == 0ull) return false;
        if (v == key) return true;
    }
    return false;
}

bool IpcHle::IsSemRegionSecondPage(uint64_t cpu_va) const {
    const uint64_t page = cpu_va & ~0xFFFull;
    if (page < 0x1000ull) return false;
    return IsSemRegionFirstPage(page - 0x1000ull);
}

void IpcHle::AddSemDirectWord(uint64_t cpu_va) {
    const uint64_t key = (cpu_va & ~3ull) | 1ull;
    const size_t mask = kSemDirectTableSize - 1u;
    const size_t slot = static_cast<size_t>(((cpu_va >> 2) * 11400714819323198485ull) >> 53) & mask;
    size_t first_tomb = kSemDirectTableSize;
    for (size_t p = 0; p < kSemDirectTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_direct_words_[i].load(std::memory_order_relaxed);
        if (v == key) return;
        if (v == kSemRegionTombstone) {
            if (first_tomb == kSemDirectTableSize) first_tomb = i;
            continue;
        }
        if (v == 0ull) {
            const size_t dst = (first_tomb != kSemDirectTableSize) ? first_tomb : i;
            sem_direct_words_[dst].store(key, std::memory_order_release);
            return;
        }
    }
    if (first_tomb != kSemDirectTableSize) {
        sem_direct_words_[first_tomb].store(key, std::memory_order_release);
    }
}

bool IpcHle::IsSemDirectWord(uint64_t cpu_va) const {
    const uint64_t key = (cpu_va & ~3ull) | 1ull;
    const size_t mask = kSemDirectTableSize - 1u;
    const size_t slot = static_cast<size_t>(((cpu_va >> 2) * 11400714819323198485ull) >> 53) & mask;
    for (size_t p = 0; p < kSemDirectTableSize; ++p) {
        const size_t i = (slot + p) & mask;
        const uint64_t v = sem_direct_words_[i].load(std::memory_order_acquire);
        if (v == 0ull) return false;
        if (v == key) return true;
    }
    return false;
}

// GPU VA registration, compaction, and lock-free translation live in kernel/ipc_gpu_va.cpp.

void IpcHle::MirrorSyncptValue(uint32_t id, uint32_t /*val*/) {
    // Read the latest published counter under the mirror lock. A delayed
    // notification must never overwrite a newer counter with an old value.
    PollSyncptMemory(true, static_cast<int32_t>(id));
}

void IpcHle::PollSyncptMemory(bool force_ack, int32_t changed_id, uint32_t* locked_notify) {
    const uint64_t ro_va = syncpt_ro_va_.load(std::memory_order_acquire);
    if (ro_va == 0 || fastmem_base_ == nullptr) return;
    const uint64_t rw_va = syncpt_rw_va_.load(std::memory_order_relaxed);
    const uint32_t count = syncpt_count_.load(std::memory_order_relaxed);
    if (rw_va == 0 || count == 0) return;

    uint64_t changed_bits[8]{};
    bool any_val_changed = false;
    const uint32_t mirror_n = count < kMaxSyncpoints ? count : kMaxSyncpoints;
    const uint32_t words = (count + 63u) / 64u;
    const uint32_t nwords = words < 8u ? words : 8u;
    auto* rw_bits = reinterpret_cast<uint64_t*>(fastmem_base_ + rw_va + 0x100ull);
    auto* ro_bits = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x1100ull);

    // Hold syncpt_mirror_mtx_ across both the value mirror and ro_bits/ro_sum update so
    // concurrent MirrorSyncptValue / OnSyncptRequestEvent / TickVsync callers cannot race.
    // Always unlock before taking gpu_mtx_ or invoking signal_event_fn_.
    if (!locked_notify) pthread_mutex_lock(&syncpt_mirror_mtx_);
    for (uint32_t id = 0; id < mirror_n; ++id) {
        const uint32_t v = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
        auto* dst = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x40ull + static_cast<uint64_t>(id) * 8ull);
        if (__atomic_load_n(dst, __ATOMIC_RELAXED) != static_cast<uint64_t>(v)) {
            __atomic_store_n(dst, static_cast<uint64_t>(v), __ATOMIC_RELEASE);
            any_val_changed = true;
        }
        if (syncpt_mirrored_vals_[id] != v) {
            syncpt_mirrored_vals_[id] = v;
            changed_bits[id / 64u] |= (1ull << (id % 64u));
            any_val_changed = true;
        }
    }
    if (changed_id >= 0 && static_cast<uint32_t>(changed_id) < count && (changed_id / 64) < 8) {
        changed_bits[changed_id / 64] |= (1ull << (changed_id % 64));
        any_val_changed = true;
    }

    uint64_t armed_snap[8]{};
    bool bits_differ = false;
    bool armed_changed = false;
    for (uint32_t w = 0; w < nwords; ++w) {
        const uint64_t armed = __atomic_load_n(&rw_bits[w], __ATOMIC_ACQUIRE);
        const uint64_t cur_ro = __atomic_load_n(&ro_bits[w], __ATOMIC_RELAXED);
        armed_snap[w] = armed;
        if (cur_ro != armed) bits_differ = true;
        if ((armed & changed_bits[w]) != 0ull) armed_changed = true;
    }

    uint32_t newly_armed_gpu = 0u;
    bool do_ack = true;
    if (!force_ack && !any_val_changed) {
        // Defer ack ONLY for newly armed tracked GPU/vdec/vi2 syncpoints that are still
        // in-flight. If the guest disarms watch bits, arms untracked syncpoints, or arms
        // a tracked GPU syncpoint that already reached its submitted target, ack immediately
        // so nn::syncpt wait/cancel never stalls waiting for a completed fence!
        bool need_immediate_ack = false;
        for (uint32_t w = 0; w < nwords; ++w) {
            const uint64_t armed = armed_snap[w];
            const uint64_t cur_ro = __atomic_load_n(&ro_bits[w], __ATOMIC_RELAXED);
            const uint64_t newly_armed = armed & ~cur_ro;
            const uint64_t disarmed = cur_ro & ~armed;
            if (disarmed != 0ull) need_immediate_ack = true;
            uint64_t tracked = 0ull;
            if (w == 0) {
                constexpr uint64_t kGpuSpMask = ((1ull << kGpuSyncptEnd) - 1ull) & ~((1ull << kGpuSyncptBase) - 1ull);
                tracked |= kGpuSpMask;
                const uint64_t gpu_armed = armed & kGpuSpMask;
                if (gpu_armed != 0ull) {
                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                        const uint64_t bit = 1ull << sp;
                        if ((gpu_armed & bit) == 0ull) continue;
                        if (__atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE) <
                            __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE)) {
                            newly_armed_gpu |= (1u << sp);
                        } else if ((newly_armed & bit) != 0ull) {
                            need_immediate_ack = true;
                        }
                    }
                }
            }
            for (uint32_t vs = kVdecSyncptBase; vs < kVdecSyncptBase + kVdecSyncptCount; ++vs) {
                if (w == (vs / 64u)) tracked |= (1ull << (vs % 64u));
            }
            if (w == (kVi2ReleaseSyncpt / 64u)) {
                const uint64_t vbit = 1ull << (kVi2ReleaseSyncpt % 64u);
                tracked |= vbit;
                if ((newly_armed & vbit) != 0ull) {
                    vi2_rel_wait_seen_.store(true, std::memory_order_release);
                }
            }
            if ((newly_armed & ~tracked) != 0ull) need_immediate_ack = true;
        }
        if (!need_immediate_ack) do_ack = false;
    }

    uint32_t notify_ev = 0u;
    if (do_ack && (bits_differ || armed_changed)) {
        for (uint32_t w = 0; w < nwords; ++w) {
            const uint64_t armed = __atomic_load_n(&rw_bits[w], __ATOMIC_ACQUIRE);
            __atomic_store_n(&ro_bits[w], armed, __ATOMIC_RELEASE);
        }
        auto* rw_sum = reinterpret_cast<uint64_t*>(fastmem_base_ + rw_va + 0x0ull);
        auto* ro_sum = reinterpret_cast<uint64_t*>(fastmem_base_ + ro_va + 0x1040ull);
        __atomic_store_n(ro_sum, __atomic_load_n(rw_sum, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
        notify_ev = syncpt_notify_ev_.load(std::memory_order_relaxed);
    }
    if (!locked_notify) pthread_mutex_unlock(&syncpt_mirror_mtx_);

    if (newly_armed_gpu != 0u) {
        syncpt_mem_armed_mask_.fetch_or(newly_armed_gpu, std::memory_order_release);
        pthread_mutex_lock(&gpu_mtx_);
        if (!gpu_wait_mask_.fetch_or(newly_armed_gpu, std::memory_order_relaxed))
            gpu_wait_armed_ns_.store(platform::NowNs(), std::memory_order_relaxed);
        if (sync_trace::Active()) {
            const uint32_t first_sp = static_cast<uint32_t>(__builtin_ctz(newly_armed_gpu));
            sync_trace::Record(
                sync_trace::Kind::WaitArmed, gpu_present_submitted_, 0ull,
                submit_seq_counter_, 0u, newly_armed_gpu,
                sync_trace::PackSpScope(static_cast<uint8_t>(first_sp), 2u, 0u, 0u),
                __atomic_load_n(&submitted_gpu_syncpt_[first_sp], __ATOMIC_RELAXED),
                __atomic_load_n(&syncpoints_[first_sp], __ATOMIC_RELAXED),
                syncpt_notify_ev_.load(std::memory_order_relaxed), 0u);
        }
        pthread_cond_signal(&gpu_cv_);
        pthread_mutex_unlock(&gpu_mtx_);
    }

    if (notify_ev != 0u) {
        if (locked_notify) {
            *locked_notify = notify_ev;
        } else if (signal_event_fn_) {
            signal_event_fn_(signal_event_ctx_, notify_ev);
        }
    }
}

void IpcHle::OnSyncptRequestEvent(uint32_t event_handle) {
    const uint32_t req_ev = syncpt_req_ev_.load(std::memory_order_acquire);
    if (req_ev == 0u || event_handle != req_ev) return;
    if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, req_ev);
    PollSyncptMemory(false, -1);
}

uint32_t IpcHle::GetOrAllocGpuChannelSyncpt(uint32_t fd) {
    auto it = nv_ch_syncpt_.find(fd);
    if (it != nv_ch_syncpt_.end()) return it->second;
    uint32_t used_mask = 0u;
    for (const auto& kv : nv_ch_syncpt_) {
        if (IsGpuSyncpt(kv.second)) used_mask |= (1u << (kv.second - kGpuSyncptBase));
    }
    uint32_t chosen = kGpuSyncptBase + (nv_ch_syncpt_rr_++ % kGpuSyncptCount);
    for (uint32_t i = 0; i < kGpuSyncptCount; ++i) {
        if ((used_mask & (1u << i)) == 0u) {
            chosen = kGpuSyncptBase + i;
            break;
        }
    }
    nv_ch_syncpt_[fd] = chosen;
    return chosen;
}

void IpcHle::AdvanceCompletedGpuSyncpt(uint32_t sp, uint32_t val) {
    if (!IsGpuSyncpt(sp) || val == 0u) return;
    uint32_t to_signal[kSyncptWaiterSlots]{};
    uint32_t sig_cnt = 0;
    pthread_mutex_lock(&gpu_mtx_);
    const uint32_t prev = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
    if (val > prev) {
        __atomic_store_n(&syncpoints_[sp], val, __ATOMIC_RELEASE);
    }
    const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
    if (active_syncpt1_waiters_ > 0u) {
        for (uint32_t i = 0; i < kSyncptWaiterSlots; ++i) {
            if (syncpt1_waiters_[i].active && syncpt1_waiters_[i].sp_id == sp && syncpt1_waiters_[i].target <= cur) {
                to_signal[sig_cnt++] = syncpt1_waiters_[i].event_handle;
                syncpt1_waiters_[i].active = false;
                if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
            }
        }
        pthread_cond_broadcast(&gpu_done_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
    MirrorSyncptValue(sp, cur);
    if (sync_trace::Active() && (cur > prev || sig_cnt > 0u)) {
        sync_wake_pending_.store(true, std::memory_order_relaxed);
        sync_trace::Record(
            sync_trace::Kind::ThreadWake, gpu_present_submitted_, 0ull,
            submit_seq_counter_, 0u, sig_cnt,
            sync_trace::PackSpScope(static_cast<uint8_t>(sp), 0u, 0u, 0u),
            cur, prev, sig_cnt > 0u ? to_signal[0] : syncpt_notify_ev_.load(std::memory_order_relaxed), 0u);
    }
    if (signal_event_fn_) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            if (to_signal[i] != 0u) signal_event_fn_(signal_event_ctx_, to_signal[i]);
        }
    }
}

void IpcHle::DrainSlotReadbacks(uint32_t s, bool prof_log, double fence_ms,
                                bool drain_ssbos, bool concurrent_guest, bool priority_only,
                                bool allow_parallel) {
    cpu_trace::Span task(cpu_trace::Work::Retire, s);
    if (s >= 2u) return;
    const uint64_t seq = slot_timing_seq_[s];
    if (seq) timeline::Set(seq, timeline::GpuDrainBegin, platform::NowNs());
    if (recorder_ != nullptr) {
        recorder_->DrainCompletedSsboReadbacksForSlot(
            s, fastmem_base_,
            [](uint64_t gva, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaLockFree(gva);
            },
            this,
            [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaSpanTS(gva, out_c, wid);
            },
            prof_log, fence_ms, GuestNowNs(), drain_ssbos, concurrent_guest, priority_only,
            allow_parallel);
    }
    const uint32_t smode = ActiveSyncMode();
    const bool has_pending_dma_ssbo = (recorder_ != nullptr && recorder_->HasPendingDmaSsboReadbacks(s));
    const bool has_pending_ssbo = (recorder_ != nullptr &&
                                   (smode == 0u ? recorder_->HasPendingSsboReadbacks(s)
                                                : (smode == 1u ? (recorder_->HasCpuVisibleSsboReadbacks(s) || has_pending_dma_ssbo)
                                                               : has_pending_dma_ssbo)));
    const bool has_pending_occ = (recorder_ != nullptr && recorder_->HasPendingOccQueries(s));
    if ((slot_has_dma_rb_[s] || has_pending_ssbo || has_pending_occ) && !drain_ssbos) {
        if (smode == 0u) {
            // Hold readback fences (both GPU semaphores and channel syncpoints) until drain_ssbos==true
            // has actually landed this slot's GPU->CPU readback bytes in guest RAM.
            return;
        }
        // Per-syncpoint advancement: advance any channel syncpoint not gated on this slot's SSBO readbacks.
        uint32_t ready_sp[kGpuSyncptEnd]{};
        pthread_mutex_lock(&gpu_mtx_);
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if ((slot_rb_sp_mask_[s] & (1u << sp)) == 0u && slot_gpu_syncpt_[s][sp] > 0u) {
                ready_sp[sp] = slot_gpu_syncpt_[s][sp];
                slot_gpu_syncpt_[s][sp] = 0u;
            }
        }
        pthread_mutex_unlock(&gpu_mtx_);
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (ready_sp[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, ready_sp[sp]);
        }
        return;
    }
    const bool full_rb_ready = !priority_only || (recorder_ != nullptr && recorder_->PollSlotReadbacks(s));
    const bool occ_blocks_priority =
        (recorder_ != nullptr && recorder_->HasPendingOccQueries(s) &&
         !MidRbOccSatisfied(s, slot_has_dma_rb_[s]));
    if (priority_only &&
        (has_pending_ssbo || has_pending_dma_ssbo ||
         (!full_rb_ready && slot_has_dma_rb_[s]) ||
         occ_blocks_priority ||
         (recorder_ != nullptr && recorder_->HasExplicitCopyReadbacks(s)))) {
        return;
    }
    if (drain_ssbos) {
        uint64_t ts_start = 0ull;
        uint32_t ts_total_work = 0u;
        const uint64_t ts_end = AnchorSlotGpuTimestamps(s, GuestNowNs(), &ts_start, &ts_total_work);
        std::atomic_thread_fence(std::memory_order_release);
        pthread_mutex_lock(&gpu_mtx_);
        if (full_rb_ready) {
            slot_has_dma_rb_[s] = false;
        }
        slot_rb_sp_mask_[s] = 0u;
        slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
        pthread_mutex_unlock(&gpu_mtx_);
        FlushSlotSemaphores(s, ts_start, ts_end, ts_total_work);
    }
    uint32_t sp_to_adv[kGpuSyncptEnd]{};
    pthread_mutex_lock(&gpu_mtx_);
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (slot_gpu_syncpt_[s][sp] > 0u) {
            sp_to_adv[sp] = slot_gpu_syncpt_[s][sp];
            slot_gpu_syncpt_[s][sp] = 0u;
        }
    }
    pthread_mutex_unlock(&gpu_mtx_);
    uint32_t adv_mask = 0u;
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (sp_to_adv[sp] > 0u) {
            AdvanceCompletedGpuSyncpt(sp, sp_to_adv[sp]);
            adv_mask |= (1u << sp);
        }
    }
    if (sync_trace::Active() && (adv_mask != 0u || drain_ssbos)) {
        sync_trace::Record(
            sync_trace::Kind::FenceObserved, seq, 0ull, submit_seq_counter_, s, adv_mask,
            sync_trace::PackSpScope(static_cast<uint8_t>(s),
                                    static_cast<uint8_t>((drain_ssbos ? 1u : 0u) | (priority_only ? 2u : 0u)),
                                    static_cast<uint8_t>(smode), 0u),
            adv_mask, 0u, 0u, 0u);
    }
    if (seq && (!priority_only || recorder_ == nullptr ||
                (!recorder_->HasPendingSsboReadbacks(s) && !recorder_->HasPendingOccQueries(s)))) {
        timeline::Set(seq, timeline::GpuDrainEnd, platform::NowNs());
        slot_timing_seq_[s] = 0;
    }
}

void IpcHle::PollCompletedSlotSyncpt() {
    if (recorder_ == nullptr) return;
    bool slot_has[2]{};
    bool slot_dma[2]{};
    bool can_drain_ssbo = false;
    bool parallel = false;
    bool any_slot_work = recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u) ||
                         (syncpt_mem_armed_mask_.load(std::memory_order_relaxed) != 0u) ||
                         recorder_->HasPendingOccQueries(0u) || recorder_->HasPendingOccQueries(1u) ||
                         recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u);
    pthread_mutex_lock(&gpu_mtx_);
    can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
    parallel = can_drain_ssbo && HOT_PARAM(readback_parallel);
    slot_dma[0] = slot_has_dma_rb_[0];
    slot_dma[1] = slot_has_dma_rb_[1];
    if (active_syncpt1_waiters_ > 0u || !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty()) {
        any_slot_work = true;
    }
    if (any_slot_work) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            slot_has[s] = recorder_->HasPendingCopyReadbacks(s) || recorder_->HasPendingOccQueries(s) ||
                          recorder_->HasPendingSsboReadbacks(s) ||
                          !slot_pending_sems_[s].empty();
            for (uint32_t sp = kGpuSyncptBase; !slot_has[s] && sp < kGpuSyncptEnd; ++sp) {
                if (slot_gpu_syncpt_[s][sp] > 0u) slot_has[s] = true;
            }
        }
    }
    pthread_mutex_unlock(&gpu_mtx_);
    if (!any_slot_work) return;
    for (uint32_t s = 0u; s < 2u; ++s) {
        if (!slot_has[s]) continue;
        if (recorder_->PollSlotReadbacks(s)) {
            const uint64_t t_ad0 = platform::NowNs();
            if (can_drain_ssbo && ActiveSyncMode() >= 1u &&
                recorder_->HasPendingSsboReadbacks(s)) {
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                   /*priority_only=*/true, /*allow_parallel=*/parallel);
            }
            if (!can_drain_ssbo || recorder_->HasPendingSsboReadbacks(s) ||
                recorder_->HasPendingOccQueries(s) || recorder_->HasPendingCopyReadbacks(s) ||
                HasSlotPendingSems(s) || HasSlotPendingSyncpt(s) || slot_has_dma_rb_[s]) {
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/can_drain_ssbo, /*concurrent_guest=*/true,
                                   /*priority_only=*/false, /*allow_parallel=*/parallel);
            }
            async_drain_ns_.fetch_add(platform::NowNs() - t_ad0, std::memory_order_relaxed);
        } else if (!slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                   !slot_dma[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                   recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                   MidRbOccSatisfied(s, slot_dma[s])) {
            if (can_drain_ssbo) {
                const uint64_t t_ad0 = platform::NowNs();
                recorder_->ClearCpuRbEventArmed(s);
                slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                   /*priority_only=*/true, /*allow_parallel=*/false);
                async_drain_ns_.fetch_add(platform::NowNs() - t_ad0, std::memory_order_relaxed);
            } else {
                slot_ready_pending_.store(true, std::memory_order_release);
            }
        }
    }
}

void IpcHle::AdvanceVi2ReleaseSyncpt(uint32_t val) {
    if (val == 0u) return;
    uint32_t to_signal[32]{};
    uint32_t sig_cnt = 0;
    pthread_mutex_lock(&vi2_pace_mtx_);
    const uint32_t prev = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
    if (val > prev) {
        __atomic_store_n(&syncpoints_[kVi2ReleaseSyncpt], val, __ATOMIC_RELEASE);
    }
    const uint32_t cur = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_RELAXED);
    if (active_vi2_rel_waiters_ > 0u) {
        for (uint32_t i = 0; i < 32u; ++i) {
            if (vi2_rel_waiters_[i].active && vi2_rel_waiters_[i].target <= cur) {
                to_signal[sig_cnt++] = vi2_rel_waiters_[i].event_handle;
                vi2_rel_waiters_[i].active = false;
                if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
            }
        }
    }
    pthread_mutex_unlock(&vi2_pace_mtx_);
    if (cur > prev) {
        MirrorSyncptValue(kVi2ReleaseSyncpt, cur);
        pthread_mutex_lock(&vsync_mtx_);
        pthread_cond_broadcast(&vsync_cv_);
        pthread_mutex_unlock(&vsync_mtx_);
    }
    if (signal_event_fn_) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, to_signal[i]);
        }
    }
}

void IpcHle::WriteGpuSemaphore(uint64_t gpu_va, uint32_t payload, bool long_report,
                               gpu::ReleasePoint point, uint8_t producer_mask, int32_t channel_id) {
    // Record direct releases targeting a 2-page semaphore region's first page immediately at parse
    // time so an earlier queued second-page mirror cannot overwrite a direct CPU-polled fence word.
    const uint64_t mapped = TranslateGpuVaLockFree(gpu_va);
    const uint64_t eff_va = (mapped != 0ull) ? mapped : gpu_va;
    if (IsSemRegionFirstPage(eff_va)) {
        AddSemDirectWord(eff_va);
        if (long_report) {
            AddSemDirectWord(eff_va + 4ull);
            AddSemDirectWord(eff_va + 8ull);
            AddSemDirectWord(eff_va + 12ull);
        }
    }
    // Defer guest-RAM semaphore releases until guest-RAM snapshots (VBs/CBUFs/RO-SSBOs) complete in
    // RenderSealedFrame (or GpuThreadLoop idle fallback). Stage1 already updates its internal
    // sem_table_ immediately for cross-channel GPU-to-GPU acquires, so deferring prevents the guest
    // CPU from overwriting double-buffered UI/dynamic rings while Stage 2 is still reading Frame N.
    PendingGpuSem sem{};
    sem.gpu_va = gpu_va;
    sem.payload = payload;
    sem.long_report = long_report;
    sem.inline_ts_ns = (long_report && stage1_ != nullptr) ? stage1_->LastInlineSemTsNs() : 0ull;
    sem.point = point;
    sem.producer_mask = producer_mask;
    const auto submission = stage1_ ? stage1_->CurrentSubmission()
                                     : gpu::Stage1FrontEnd::SubmissionStamp{submit_seq_counter_,
                                           cur_parse_pre_syncpt_, cur_parse_post_syncpt_, cur_parse_syncpt_id_};
    sem.syncpt_id = submission.syncpt;
    sem.channel_id = channel_id;
    sem.after_pass = (stage1_ != nullptr) ? static_cast<uint32_t>(stage1_->Passes().size()) : 0u;
    sem.after_compute = (stage1_ != nullptr) ? static_cast<uint32_t>(stage1_->Computes().size()) : 0u;
    pending_sems_.push_back(sem);
    if (sync_trace::Active()) {
        sync_trace::Record(
            sync_trace::Kind::SemParsed, gpu_present_submitted_ + 1ull, gpu_va,
            submission.seq, 0u, static_cast<uint32_t>(channel_id),
            sync_trace::PackSpScope(submission.syncpt,
                                    static_cast<uint8_t>((long_report ? 1u : 0u) | (static_cast<uint8_t>(point) << 1)),
                                    producer_mask, 0u),
            payload, submission.after, sem.after_pass, sem.after_compute);
    }
}

uint64_t IpcHle::GuestNowNs() const {
    return guest_clock_fn_ != nullptr ? guest_clock_fn_(guest_clock_ctx_) : platform::NowNs();
}

uint64_t IpcHle::GuestNowTicks() const {
    if (guest_tick_fn_ != nullptr) return guest_tick_fn_(guest_tick_ctx_);
    return NsToTicks(GuestNowNs(), kSwitch2CounterHz);
}

uint64_t IpcHle::AnchorSlotGpuTimestamps(uint32_t slot, uint64_t t_end_ns,
                                          uint64_t* out_t_start, uint32_t* out_total_work) {
    if (out_t_start != nullptr) *out_t_start = 0ull;
    if (out_total_work != nullptr) *out_total_work = 0u;
    if (slot >= 2u) return 0ull;
    const uint64_t game_busy_ns = (recorder_ != nullptr) ? recorder_->SlotGameGpuBusyNs(slot) : 0ull;
    uint32_t total_work = 0u;
    uint64_t t_start = 0ull;
    uint64_t t_end = 0ull;
    pthread_mutex_lock(&gpu_mtx_);
    t_start = slot_ts_start_ns_[slot];
    t_end = slot_ts_end_ns_[slot];
    total_work = (slot_ts_total_work_[slot] > 0u)
                     ? slot_ts_total_work_[slot]
                     : (slot_total_passes_[slot] + slot_total_computes_[slot]);
    slot_ts_start_ns_[slot] = 0ull;
    slot_ts_end_ns_[slot] = 0ull;
    slot_ts_total_work_[slot] = 0u;
    slot_total_passes_[slot] = 0u;
    slot_total_computes_[slot] = 0u;
    bool has_deferred_long = false;
    for (const auto& sem : slot_pending_sems_[slot]) {
        if (sem.long_report) {
            has_deferred_long = true;
            break;
        }
    }
    if (!has_deferred_long) {
        pthread_mutex_unlock(&gpu_mtx_);
        return 0ull;
    }
    if (t_end == 0ull || t_end <= t_start) {
        uint64_t span = game_busy_ns / 4ull;
        const uint64_t min_span = std::max<uint64_t>(static_cast<uint64_t>(total_work) * 1000ull, 10'000ull);
        constexpr uint64_t kMaxSpanNs = 4'000'000ull;
        if (span < min_span) span = min_span;
        if (span > kMaxSpanNs) span = kMaxSpanNs;
        t_end = std::max<uint64_t>(t_end_ns, last_gpu_ts_end_ns_ + span + 1000ull);
        t_start = t_end - span;
        last_gpu_ts_end_ns_ = t_end;
    }
    pthread_mutex_unlock(&gpu_mtx_);
    if (out_t_start != nullptr) *out_t_start = t_start;
    if (out_total_work != nullptr) *out_total_work = total_work;
    return t_end;
}

void IpcHle::WriteGpuSemaphoreImmediate(uint64_t gpu_va, uint32_t payload, bool long_report,
                                        uint64_t override_ts_ns) {
    const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
    if (gpu_va >= shim_base && gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull) {
        const uint32_t sp_id = static_cast<uint32_t>((gpu_va - shim_base) >> 12);
        if (sp_id != kVi2ReleaseSyncpt && sp_id < kMaxSyncpoints) {
            if (IsGpuSyncpt(sp_id)) {
                uint32_t sub = __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE);
                while (payload > sub &&
                       !__atomic_compare_exchange_n(&submitted_gpu_syncpt_[sp_id], &sub, payload,
                                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {}
                AdvanceCompletedGpuSyncpt(sp_id, payload);
            } else {
                const uint32_t prev = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                if (payload > prev) {
                    __atomic_store_n(&syncpoints_[sp_id], payload, __ATOMIC_RELEASE);
                    MirrorSyncptValue(sp_id, payload);
                }
            }
        }
        return;
    }
    const uint64_t mapped_va = TranslateGpuVaLockFree(gpu_va);
    const uint64_t cpu_va = (mapped_va != 0ull)
                                ? mapped_va
                                : (gpu_map_count_.load(std::memory_order_acquire) == 0u ? gpu_va : 0ull);
    if (cpu_va < 0x8000000ull || cpu_va >= 0x4000000000ull) {
        if (mapped_va == 0ull && gpu_va >= 0x8000000ull) {
            static std::atomic<uint32_t> s_unmapped_sem_logs{0u};
            if (s_unmapped_sem_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("gpu: semaphore drop unmapped gpu=0x%llx payload=0x%x long=%d",
                              static_cast<unsigned long long>(gpu_va), payload, long_report ? 1 : 0);
            }
        }
        return;
    }
    auto write_at = [&](uint64_t va) {
        if (long_report) {
            const uint64_t ts_ns = (override_ts_ns != 0ull) ? override_ts_ns : GuestNowNs();
            const uint64_t pay64 = static_cast<uint64_t>(payload);
            if ((va & 7ull) == 0ull) {
                std::memcpy(fastmem_base_ + va + 8ull, &ts_ns, 8);
                __atomic_store_n(reinterpret_cast<uint64_t*>(fastmem_base_ + va), pay64, __ATOMIC_RELEASE);
            } else {
                const uint64_t rep[2] = {pay64, ts_ns};
                std::memcpy(fastmem_base_ + va, rep, 16);
            }
        } else if ((va & 3ull) == 0ull) {
            __atomic_store_n(reinterpret_cast<uint32_t*>(fastmem_base_ + va), payload, __ATOMIC_RELEASE);
        } else {
            std::memcpy(fastmem_base_ + va, &payload, 4);
        }
    };
    write_at(cpu_va);
    // Switch 2 2-page semaphore mirror: GPU writes page+0x1000, GPU acquires read page+0x0000.
    // Never overwrite first-page words that receive direct releases of their own counter (e.g.
    // queue fences polled by CPU waits), or a faster second-page counter completes waits early.
    if (IsSemRegionFirstPage(cpu_va)) {
        AddSemDirectWord(cpu_va);
        if (long_report) {
            AddSemDirectWord(cpu_va + 4ull);
            AddSemDirectWord(cpu_va + 8ull);
            AddSemDirectWord(cpu_va + 12ull);
        }
    } else if (IsSemRegionSecondPage(cpu_va)) {
        const uint64_t mirror_va = cpu_va - 0x1000ull;
        if (!IsSemDirectWord(mirror_va)) {
            write_at(mirror_va);
        }
    }
    if (gpfifo_submits_ <= 10) {
        platform::Log("gpu: semaphore release gpu=0x%llx cpu=0x%llx payload=0x%x long=%d",
                      static_cast<unsigned long long>(gpu_va), static_cast<unsigned long long>(cpu_va),
                      payload, long_report ? 1 : 0);
    }
}

void IpcHle::FlushPendingSemaphores() {
    if (!pending_sems_.empty()) {
        for (const auto& s : pending_sems_) {
            WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
        }
        pending_sems_.clear();
    }
}

bool IpcHle::HasSlotPendingSems(uint32_t s) {
    if (s >= 2u) return false;
    pthread_mutex_lock(&gpu_mtx_);
    const bool has = !slot_pending_sems_[s].empty();
    pthread_mutex_unlock(&gpu_mtx_);
    return has;
}

bool IpcHle::HasSlotPendingSyncpt(uint32_t s) {
    if (s >= 2u) return false;
    pthread_mutex_lock(&gpu_mtx_);
    bool has = false;
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (slot_gpu_syncpt_[s][sp] > 0u) { has = true; break; }
    }
    pthread_mutex_unlock(&gpu_mtx_);
    return has;
}

void IpcHle::FlushSlotSemaphores(uint32_t s, uint64_t override_ts_start_ns,
                                 uint64_t override_ts_end_ns, uint32_t total_work) {
    if (s >= 2u) return;
    std::vector<PendingGpuSem> local;
    pthread_mutex_lock(&gpu_mtx_);
    local.swap(slot_pending_sems_[s]);
    pthread_mutex_unlock(&gpu_mtx_);
    for (const auto& sem : local) {
        uint64_t sem_ts = (sem.inline_ts_ns != 0ull) ? sem.inline_ts_ns : override_ts_end_ns;
        if (sem.inline_ts_ns == 0ull && sem.long_report && sem.payload == 0u &&
            override_ts_end_ns > override_ts_start_ns && total_work > 0u) {
            double frac = static_cast<double>(sem.after_pass + sem.after_compute) /
                          static_cast<double>(total_work);
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            sem_ts = override_ts_start_ns +
                     static_cast<uint64_t>(static_cast<double>(override_ts_end_ns - override_ts_start_ns) * frac);
        }
        WriteGpuSemaphoreImmediate(sem.gpu_va, sem.payload, sem.long_report, sem_ts);
    }
}

void IpcHle::ExecuteGpfifoEntry(uint64_t gpu_va, uint32_t num_words) {
    const uint64_t cpu_va = TranslateGpuVa(gpu_va);
    if (cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull || num_words > 0x1FFFFFu) return;
    ExecuteGpfifoWords(reinterpret_cast<const uint32_t*>(fastmem_base_ + cpu_va), num_words, gpu_va);
}

void IpcHle::ExecuteGpfifoWords(const uint32_t* w, uint32_t num_words, uint64_t base_gpu_va, uint32_t next_hdr) {
    if (!w || num_words == 0) return;
    if (stage1_ != nullptr) {
        stage1_->ProcessPushbuffer(w, num_words, base_gpu_va, next_hdr);
        return;
    }
    uint64_t pull_sem_addr = 0;
    uint32_t pull_sem_payload = 0;
    uint64_t amp_sem_addr = 0;
    uint64_t amp_sem_payload = 0;
    bool wfi_pending = false;
    uint64_t m3d_sem_addr = 0;
    uint32_t m3d_sem_payload = 0;
    auto reduce_sem32 = [](uint32_t op, bool is_signed, uint32_t cur, uint32_t pay) -> uint32_t {
        switch (op & 7u) {
        case 0u: return cur + pay;
        case 1u: return is_signed
                            ? static_cast<uint32_t>(std::min(static_cast<int32_t>(cur), static_cast<int32_t>(pay)))
                            : std::min(cur, pay);
        case 2u: return is_signed
                            ? static_cast<uint32_t>(std::max(static_cast<int32_t>(cur), static_cast<int32_t>(pay)))
                            : std::max(cur, pay);
        case 3u: return (cur >= pay) ? 0u : (cur + 1u);
        case 4u: return (cur == 0u || cur > pay) ? pay : (cur - 1u);
        case 5u: return cur & pay;
        case 6u: return cur | pay;
        default: return cur ^ pay;
        }
    };
    auto reduce_sem64 = [](uint32_t op, bool is_signed, uint64_t cur, uint64_t pay) -> uint64_t {
        switch (op & 7u) {
        case 0u: return cur + pay;
        case 1u: return is_signed
                            ? static_cast<uint64_t>(std::min(static_cast<int64_t>(cur), static_cast<int64_t>(pay)))
                            : std::min(cur, pay);
        case 2u: return is_signed
                            ? static_cast<uint64_t>(std::max(static_cast<int64_t>(cur), static_cast<int64_t>(pay)))
                            : std::max(cur, pay);
        case 3u: return (cur >= pay) ? 0ull : (cur + 1ull);
        case 4u: return (cur == 0ull || cur > pay) ? pay : (cur - 1ull);
        case 5u: return cur & pay;
        case 6u: return cur | pay;
        default: return cur ^ pay;
        }
    };
    static constexpr uint8_t kHostRedMap[8] = {1u, 2u, 7u, 5u, 6u, 0u, 3u, 4u};
    auto read_sem_u32 = [&](uint64_t gva) -> uint32_t {
        const uint64_t mapped = TranslateGpuVaLockFree(gva);
        const uint64_t cva = (mapped != 0ull) ? mapped : gva;
        if (cva < 0x8000000ull || cva + 4ull > 0x4000000000ull) return 0u;
        uint32_t v = 0u;
        std::memcpy(&v, fastmem_base_ + cva, 4);
        return v;
    };
    auto write_sem64 = [&](uint64_t gva, uint64_t pay64, bool long_rep, gpu::ReleasePoint pt) {
        const uint32_t lo = static_cast<uint32_t>(pay64 & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(pay64 >> 32);
        if (long_rep) {
            WriteGpuSemaphore(gva, lo, true, pt);
            WriteGpuSemaphore(gva + 4ull, hi, false, pt);
        } else {
            WriteGpuSemaphore(gva + 4ull, hi, false, pt);
            WriteGpuSemaphore(gva, lo, false, pt);
        }
    };
    uint32_t i = 0;
    while (i < num_words) {
        const uint32_t hdr = w[i++];
        if (hdr == 0) continue;
        const uint32_t mode = (hdr >> 29) & 7u;
        const uint32_t subch = (hdr >> 13) & 7u;
        uint32_t method = hdr & 0x1FFFu;
        uint32_t count = (hdr >> 16) & 0x1FFFu;
        auto exec_method = [&](uint32_t m, uint32_t arg) {
            if (m == 0x0u && subch < 8u) { // SetObject
                subch_class_[subch] = arg & 0xFFFFu;
                return;
            }
            if (m == 0x4u) pull_sem_addr = (pull_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            else if (m == 0x5u) pull_sem_addr = (pull_sem_addr & 0xFFFFFFFF00000000ull) | arg;
            else if (m == 0x6u) pull_sem_payload = arg;
            else if (m == 0x7u) { // Puller SemaphoreOperation
                const uint32_t op = arg & 0x1Fu;
                const auto pt = ((arg >> 20) & 1u) != 0u
                                    ? gpu::ReleasePoint::InputsConsumed
                                    : gpu::ReleasePoint::Completion;
                const bool long_rep = ((arg >> 24) & 1u) == 0u;
                if (op == 2u) { // Release (bit 24 == 0 -> 16B report, bit 24 == 1 -> 4B short release)
                    wfi_pending = false;
                    WriteGpuSemaphore(pull_sem_addr, pull_sem_payload, long_rep, pt);
                } else if (op == 0x10u) {
                    const uint32_t rop = kHostRedMap[(arg >> 27) & 7u];
                    const bool is_signed = ((arg >> 31) & 1u) == 0u;
                    wfi_pending = false;
                    WriteGpuSemaphore(pull_sem_addr,
                                      reduce_sem32(rop, is_signed, read_sem_u32(pull_sem_addr), pull_sem_payload),
                                      long_rep, pt);
                }
            } else if (m == 0x1Eu) {
                wfi_pending = true;
            } else if (m == 0x17u) {
                amp_sem_addr = (amp_sem_addr & ~0xFFFFFFFFull) | (arg & ~3u);
            } else if (m == 0x18u) {
                amp_sem_addr = (amp_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            } else if (m == 0x19u) {
                amp_sem_payload = (amp_sem_payload & ~0xFFFFFFFFull) | arg;
            } else if (m == 0x1Au) {
                amp_sem_payload = (amp_sem_payload & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
            } else if (m == 0x1Bu) { // Legacy Maxwell SemaphoreRelease vs Ampere SEM_EXECUTE
                const bool is_maxwell = subch_class_[0] != 0u && (subch_class_[0] & 0xFFu) == 0x97u &&
                                        (subch_class_[0] >> 8) < 0xC5u;
                if (is_maxwell) {
                    WriteGpuSemaphore(pull_sem_addr, arg, false);
                } else {
                    const uint32_t op = arg & 7u;
                    const bool is_64b = ((arg >> 24) & 1u) != 0u;
                    const bool long_rep = ((arg >> 25) & 1u) != 0u;
                    const bool wfi_en = ((arg >> 20) & 1u) != 0u || wfi_pending;
                    const auto pt = wfi_en ? gpu::ReleasePoint::Completion : gpu::ReleasePoint::InputsConsumed;
                    if (op == 1u) {
                        wfi_pending = false;
                        if (is_64b) write_sem64(amp_sem_addr, amp_sem_payload, long_rep, pt);
                        else WriteGpuSemaphore(amp_sem_addr, static_cast<uint32_t>(amp_sem_payload), long_rep, pt);
                    } else if (op == 6u) {
                        const uint32_t rop = kHostRedMap[(arg >> 27) & 7u];
                        const bool is_signed = ((arg >> 31) & 1u) == 0u;
                        wfi_pending = false;
                        if (is_64b) {
                            const uint64_t cur64 =
                                (static_cast<uint64_t>(read_sem_u32(amp_sem_addr + 4ull)) << 32) |
                                read_sem_u32(amp_sem_addr);
                            write_sem64(amp_sem_addr, reduce_sem64(rop, is_signed, cur64, amp_sem_payload), long_rep, pt);
                        } else {
                            WriteGpuSemaphore(amp_sem_addr,
                                              reduce_sem32(rop, is_signed, read_sem_u32(amp_sem_addr),
                                                           static_cast<uint32_t>(amp_sem_payload)),
                                              long_rep, pt);
                        }
                    }
                }
            } else if (subch < 8u && ((subch_class_[subch] & 0xFFu) == 0xB5u || subch == 4u)) {
                // AMPERE_DMA_COPY_B / MAXWELL_DMA_COPY_A
                if (m == 0x90u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
                else if (m == 0x91u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x92u) dma_sem_payload_ = arg;
                else if (m == 0x100u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
                else if (m == 0x101u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x102u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
                else if (m == 0x103u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFF00000000ull) | arg;
                else if (m == 0x104u) dma_pitch_in_ = arg;
                else if (m == 0x105u) dma_pitch_out_ = arg;
                else if (m == 0x106u) dma_line_len_ = arg;
                else if (m == 0x107u) dma_line_count_ = arg;
                else if (m == 0xC0u) { // LaunchDMA
                    const uint32_t xfer = arg & 3u;
                    const uint32_t sem_type = (arg >> 3) & 3u;
                    const bool src_pitch = ((arg >> 7) & 1u) != 0;
                    const bool dst_pitch = ((arg >> 8) & 1u) != 0;
                    const bool multi_line = ((arg >> 9) & 1u) != 0;
                    const bool remap = ((arg >> 10) & 1u) != 0;
                    if (xfer != 0u && !remap && (src_pitch || !multi_line) && (dst_pitch || !multi_line) && dma_line_len_ > 0) {
                        const uint64_t src_cpu = TranslateGpuVa(dma_src_addr_);
                        const uint64_t dst_cpu = TranslateGpuVa(dma_dst_addr_);
                        if (src_cpu >= 0x100000ull && src_cpu < 0x3F00000000ull &&
                            dst_cpu >= 0x100000ull && dst_cpu < 0x3F00000000ull) {
                            const uint32_t lines = multi_line && dma_line_count_ > 0 ? dma_line_count_ : 1u;
                            if (lines == 1u) {
                                if (dma_line_len_ <= 64u * 1024u * 1024u) {
                                    std::memcpy(fastmem_base_ + dst_cpu, fastmem_base_ + src_cpu, dma_line_len_);
                                    ++dma_copies_executed_;
                                }
                            } else if (dma_line_len_ <= 16u * 1024u * 1024u && lines <= 16384u) {
                                for (uint32_t ly = 0; ly < lines; ++ly) {
                                    const uint64_t s = src_cpu + static_cast<uint64_t>(ly) * dma_pitch_in_;
                                    const uint64_t d = dst_cpu + static_cast<uint64_t>(ly) * dma_pitch_out_;
                                    std::memcpy(fastmem_base_ + d, fastmem_base_ + s, dma_line_len_);
                                }
                                ++dma_copies_executed_;
                            }
                        }
                    }
                    if (sem_type == 1u || sem_type == 2u) {
                        uint32_t pay = dma_sem_payload_;
                        if ((arg & (1u << 19)) != 0u) {
                            const uint32_t dma_red = (arg >> 14) & 0xFu;
                            const bool is_signed = ((arg >> 18) & 1u) == 0u;
                            if (dma_red <= 7u) {
                                pay = reduce_sem32(kHostRedMap[dma_red], is_signed, read_sem_u32(dma_sem_addr_), pay);
                            }
                        }
                        wfi_pending = false;
                        WriteGpuSemaphore(dma_sem_addr_, pay, sem_type == 2u);
                    }
                }
            } else if (m == 0x60u) {
                i2m_line_len_ = arg;
            } else if (m == 0x61u) {
                i2m_line_count_ = arg;
            } else if (m == 0x62u) {
                i2m_dst_addr_ = (i2m_dst_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg) << 32);
            } else if (m == 0x63u) {
                i2m_dst_addr_ = (i2m_dst_addr_ & 0xFFFFFFFF00000000ull) | arg;
            } else if (m == 0x64u) {
                i2m_dst_pitch_ = arg;
            } else if (m == 0x6Cu) { // Upload Exec
                i2m_linear_ = (arg & 1u) != 0;
                i2m_offset_ = 0;
                i2m_active_ = i2m_linear_ && i2m_line_len_ > 0 && i2m_line_len_ <= 16u * 1024u * 1024u;
                if (i2m_active_) ++i2m_uploads_executed_;
            } else if (m == 0x6Du) { // Upload Data
                if (i2m_active_) {
                    const uint32_t lines = i2m_line_count_ > 0 ? i2m_line_count_ : 1u;
                    const uint32_t total = i2m_line_len_ * lines;
                    if (i2m_offset_ < total) {
                        const uint64_t dst_cpu = TranslateGpuVa(i2m_dst_addr_ + i2m_offset_);
                        if (dst_cpu >= 0x100000ull && dst_cpu < 0x3F00000000ull) {
                            const uint32_t rem = total - i2m_offset_;
                            const uint32_t take = rem < 4u ? rem : 4u;
                            std::memcpy(fastmem_base_ + dst_cpu, &arg, take);
                        }
                        i2m_offset_ += 4u;
                    }
                }
            } else if (m == 0x06C0u) m3d_sem_addr = (m3d_sem_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(arg & 0x1FFFFFFu) << 32);
            else if (m == 0x06C1u) m3d_sem_addr = (m3d_sem_addr & 0xFFFFFFFF00000000ull) | arg;
            else if (m == 0x06C2u) m3d_sem_payload = arg;
            else if (m == 0x06C3u) { // Maxwell3D / Compute ReportSemaphore
                const uint32_t op = arg & 3u;
                const uint32_t rpt = (arg >> 23) & 0x1Fu;
                const uint32_t cls = (subch < 8u) ? subch_class_[subch] : 0u;
                const bool is_3d = (cls != 0u) ? ((cls & 0xFFu) == 0x97u) : (subch == 0u);
                if (op == 0u || (op == 2u && (!is_3d || rpt == 0u))) {
                    const bool long_rep = ((arg >> 28) & 1u) == 0u;
                    uint32_t pay = m3d_sem_payload;
                    if ((arg & (1u << 3)) != 0u) {
                        const uint32_t rop = (arg >> 9) & 7u;
                        const bool is_signed = ((arg >> 17) & 3u) == 1u;
                        pay = reduce_sem32(rop, is_signed, read_sem_u32(m3d_sem_addr), pay);
                    }
                    wfi_pending = false;
                    WriteGpuSemaphore(m3d_sem_addr, pay, long_rep);
                }
            }
        };
        if ((subch == 0u || subch == 1u) && method >= 0x70u) {
            if (mode != 4u) {
                const uint32_t rem = num_words - i;
                i += (count < rem) ? count : rem;
            }
            continue;
        }
        if (mode == 4u) { // Inline
            exec_method(method, count);
            continue;
        }
        for (uint32_t k = 0; k < count && i < num_words; ++k) {
            const uint32_t arg = w[i++];
            exec_method(method, arg);
            if (mode == 1u) ++method;
            else if (mode == 5u && k == 0) ++method;
        }
    }
}





void IpcHle::EnsureGpuThreadStarted() {
    if (gpu_thread_started_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&gpu_mtx_);
    if (!gpu_thread_started_ && !gpu_stop_ && !vsync_stop_.load(std::memory_order_acquire)) {
        gpu_start_attempted_ = true;
        if (recorder_ != nullptr) {
            recorder_->SetPresentPaceHook(&IpcHle::WaitForVsyncTickCb, this);
            recorder_->SetPresentDoneHook(&IpcHle::PresentDoneCb, this);
            platform::StartFlipObserver();
        }
        // A target frame rate set remotely before launch holds from the first frame.
        if (HOT_PARAM(pace_target_fps) != 0u) ApplyTargetFrameRate();
        pthread_attr_t attr{};
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u); // 8 MiB stack for RADV ACO shader compiles
        if (pthread_create(&gpu_thread_, &attr, GpuThreadEntry, this) == 0) {
            scePthreadSetaffinity(gpu_thread_, sched::kSoloCpuMask);
            scePthreadSetprio(gpu_thread_, sched::kPrioFrameCritical);
            if (stage1_ && recorder_ && pthread_create(&render_thread_, &attr, RenderThreadEntry, this) == 0) {
                // Keep recording pinned to CPU 11 (or HOT_PARAM(aff_render_mask)), off CPU 5 & parser CPU 12.
                const uint64_t mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
                if (scePthreadSetaffinity(render_thread_, mask) == 0) renderer_mask_ = mask;
                scePthreadSetprio(render_thread_, sched::kPrioFrameCritical);
                render_started_ = true;
                stage1_->SetDrawPrefixCallback(PublishDrawPrefix, this);
            }
            if (recorder_ != nullptr && !fence_watch_started_) {
                fence_watch_stop_ = false;
                fence_watch_armed_[0] = fence_watch_armed_[1] = false;
                if (pthread_create(&fence_watch_thread_, &attr, FenceWatchThreadEntry, this) == 0) {
                    fence_watch_started_ = true;
                }
            }
            gpu_thread_started_ = true;
            platform::Log("gpu_thread: frame producer ready (dedicated renderer=%u fence_watch=%u)",
                          render_started_ ? 1u : 0u, fence_watch_started_ ? 1u : 0u);
        }
        pthread_attr_destroy(&attr);
    }
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::DrainGpuThread() {
    if (!gpu_thread_started_) return;
    pthread_mutex_lock(&gpu_mtx_);
    gpu_drain_waiters_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_cond_signal(&gpu_cv_);
    while (preparing_prefix_ || parse_busy_ ||
           (!gpu_stop_ &&
            (!gpu_queue_.empty() || gpu_busy_ || pending_prefix_.count || frame_phase_ != FramePhase::Idle))) {
        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
    }
    if (gpu_drain_waiters_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        pthread_cond_broadcast(&gpu_done_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
}

void* IpcHle::GpuThreadEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    // The producer keeps channel and parser ownership on solo CPU 12.
    scePthreadSetaffinity(pthread_self(), sched::kSoloCpuMask);
    scePthreadSetprio(pthread_self(), sched::kPrioFrameCritical);
    static_cast<IpcHle*>(arg)->GpuThreadLoop();
    return nullptr;
}

void IpcHle::ParseSubmission(GpuWorkItem& item, bool can_retire) {
    cpu_trace::Span task(cpu_trace::Work::Parse, item.syncpt_id);
    const uint64_t t_parse0 = platform::NowNs();
    const uint32_t sub_seq = ++submit_seq_counter_;
    cur_parse_syncpt_id_ = static_cast<uint8_t>(item.syncpt_id);
    cur_parse_pre_syncpt_ = item.pre_syncpt1;
    cur_parse_post_syncpt_ = item.post_syncpt1;
    if (sync_trace::Active() && sync_wake_pending_.exchange(false, std::memory_order_relaxed)) {
        sync_trace::Record(
            sync_trace::Kind::FirstResumedWork, gpu_present_submitted_ + 1ull, 0ull,
            sub_seq, 0u, static_cast<uint32_t>(item.channel),
            sync_trace::PackSpScope(static_cast<uint8_t>(item.syncpt_id), 0u, 0u, 0u),
            item.post_syncpt1, static_cast<uint32_t>(item.words.size()), 0u, 0u);
    }
    if (stage1_ != nullptr) {
        stage1_->SelectChannel(item.channel);
        stage1_->SetSubmissionStamp({sub_seq, item.pre_syncpt1, item.post_syncpt1, cur_parse_syncpt_id_});
        stage1_->OnSubmitBoundary();
    }
    const size_t n_ent = item.entry_lengths.size();
    gpu::Stage1FrontEnd::Progress progress{
        slot_ready_pending_,
        [](void* user) { static_cast<IpcHle*>(user)->PollCompletedSlotSyncpt(); }, this};
    if (stage1_ != nullptr) {
        stage1_->ProcessSubmissionEntries(item.words.data(), item.words.size(),
                                          item.entry_lengths.data(),
                                          item.entry_gvas.empty() ? nullptr : item.entry_gvas.data(),
                                          item.entry_gvas.size(), n_ent,
                                          (can_retire && HOT_PARAM(readback_preempt)) ? &progress : nullptr);
    } else {
        size_t off = 0;
        for (size_t ei = 0; ei < n_ent; ++ei) {
            const uint32_t len = item.entry_lengths[ei];
            const uint64_t egva = (ei < item.entry_gvas.size()) ? item.entry_gvas[ei] : 0ull;
            const uint32_t next_hdr = (ei + 1u < n_ent && item.entry_lengths[ei + 1u] > 0u &&
                                       off + len < item.words.size())
                                          ? item.words[off + len]
                                          : 0u;
            ExecuteGpfifoWords(item.words.data() + off, len, egva, next_hdr);
            off += len;
        }
    }
    // Flush InputsConsumed queue-reclaim fences (SEMAPHORED.RELEASE_WFI_DIS / Ampere
    // SEM_EXECUTE.RELEASE_WFI_DIS) immediately after GPFIFO words are parsed whenever no prior
    // Completion/readback semaphore on the same address/mirror or channel is pending.
    {
        bool has_inputs_consumed = false;
        for (const auto& s : pending_sems_) {
            if (s.point == gpu::ReleasePoint::InputsConsumed) {
                has_inputs_consumed = true;
                break;
            }
        }
        if (has_inputs_consumed) {
            struct PendingGuard {
                uint64_t gpu_va;
                uint64_t lo_word;
                uint64_t hi_word;
                uint64_t m_lo_word;
                uint64_t m_hi_word;
                int32_t channel_id;
                uint8_t producer_mask;
            };
            auto make_guard = [&](const PendingGpuSem& s) -> PendingGuard {
                const uint64_t mapped = TranslateGpuVaLockFree(s.gpu_va);
                const uint64_t cpu_va = (mapped >= 0x8000000ull && mapped < 0x4000000000ull) ? mapped : 0ull;
                uint64_t mirror_va = 0ull;
                if (cpu_va != 0ull) {
                    if (IsSemRegionSecondPage(cpu_va)) {
                        const uint64_t mva = cpu_va - 0x1000ull;
                        if (!IsSemDirectWord(mva)) mirror_va = mva;
                    } else if (IsSemRegionFirstPage(cpu_va)) {
                        mirror_va = cpu_va + 0x1000ull;
                    }
                }
                const uint64_t wc = gpu::CrossPageSemaphoreOrder::WordCount(cpu_va, s.long_report);
                const uint64_t lo = cpu_va ? (cpu_va >> 2u) : 0ull;
                const uint64_t hi = cpu_va ? (lo + wc) : 0ull;
                const uint64_t mlo = mirror_va ? (mirror_va >> 2u) : 0ull;
                const uint64_t mhi = mirror_va ? (mlo + wc) : 0ull;
                return {s.gpu_va, lo, hi, mlo, mhi, s.channel_id, s.producer_mask};
            };
            auto conflicts_with = [](const PendingGuard& prev, const PendingGuard& cand) -> bool {
                if (prev.channel_id == cand.channel_id) return true;
                if (prev.gpu_va != 0ull && prev.gpu_va == cand.gpu_va) return true;
                auto ov = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
                    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
                };
                if (ov(prev.lo_word, prev.hi_word, cand.lo_word, cand.hi_word)) return true;
                if (ov(prev.m_lo_word, prev.m_hi_word, cand.lo_word, cand.hi_word)) return true;
                if (ov(prev.lo_word, prev.hi_word, cand.m_lo_word, cand.m_hi_word)) return true;
                return false;
            };
            std::vector<PendingGuard> guards;
            pthread_mutex_lock(&gpu_mtx_);
            guards.reserve(slot_pending_sems_[0].size() + slot_pending_sems_[1].size() + pending_sems_.size());
            for (uint32_t sl = 0u; sl < 2u; ++sl) {
                for (const auto& sp_sem : slot_pending_sems_[sl]) {
                    guards.push_back(make_guard(sp_sem));
                }
            }
            pthread_mutex_unlock(&gpu_mtx_);
            std::vector<PendingGpuSem> kept;
            kept.reserve(pending_sems_.size());
            bool snapped_vb_for_batch = false;
            for (const auto& s : pending_sems_) {
                const PendingGuard g = make_guard(s);
                bool can_flush_now = (s.point == gpu::ReleasePoint::InputsConsumed) &&
                                     s.gpu_va >= 0x100000ull &&
                                     !(s.long_report && s.payload == 0u);
                if (can_flush_now) {
                    for (const auto& prev : guards) {
                        if (conflicts_with(prev, g)) {
                            can_flush_now = false;
                            break;
                        }
                    }
                }
                if (can_flush_now) {
                    if (!snapped_vb_for_batch && stage1_ != nullptr) {
                        snapped_vb_for_batch = true;
                        stage1_->SnapshotUnsnapshottedVbRanges();
                    }
                    WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
                    if (sync_trace::Active()) {
                        sync_trace::Record(
                            sync_trace::Kind::SemPublished, gpu_present_submitted_ + 1ull, s.gpu_va,
                            sub_seq, 0u, static_cast<uint32_t>(s.channel_id),
                            sync_trace::PackSpScope(s.syncpt_id, 1u, s.producer_mask,
                                                    static_cast<uint8_t>(gpu::SyncVerdict::ReleaseInputConsumed)),
                            s.payload, 0u, 0u, 0u);
                    }
                } else {
                    guards.push_back(g);
                    kept.push_back(s);
                }
            }
            pending_sems_.swap(kept);
        }
    }
    const uint64_t end = platform::NowNs();
    const uint64_t ns = end - t_parse0 - progress.service_ns;
    if (stage1_ != nullptr) {
        stage1_->AddParseNs(ns);
        if (item.syncpt_id < kGpuSyncptEnd) {
            frame_sp_prod_mask_[item.syncpt_id] |= stage1_->ChannelProducerMask(item.channel);
        }
        if (sync_trace::Active()) {
            sync_trace::Record(
                sync_trace::Kind::SyncptSubmitted, gpu_present_submitted_ + 1ull, 0ull,
                sub_seq, 0u, static_cast<uint32_t>(item.channel),
                sync_trace::PackSpScope(static_cast<uint8_t>(item.syncpt_id),
                                        stage1_->CurrentChannelParked() ? 1u : 0u,
                                        stage1_->ChannelProducerMask(item.channel), 0u),
                item.post_syncpt1, static_cast<uint32_t>(item.words.size()),
                static_cast<uint32_t>(stage1_->Draws().size()),
                static_cast<uint32_t>(stage1_->Computes().size()));
        }
    }
    auto& p = parse_timing_;
    if (!p.count++) {
        p.first_submit = item.submit_ns;
        p.first_queued = item.queued_ns;
        p.begin = t_parse0;
    }
    if (p.end && t_parse0 > p.end && t_parse0 - p.end > p.gap_end - p.gap_start) {
        p.gap_start = p.end;
        p.gap_end = t_parse0;
    }
    p.last_begin = t_parse0;
    p.last_submit = item.submit_ns;
    // Parked channels often resume inside another submission. Attribute
    // the whole interval to the item that actually occupied the parser.
    if (ns > p.peak_end - p.peak_begin) {
        p.peak_submit = item.submit_ns;
        p.peak_queued = item.queued_ns;
        p.peak_begin = t_parse0;
        p.peak_end = end;
        p.peak_channel = static_cast<uint32_t>(item.channel);
        p.peak_words = static_cast<uint32_t>(item.words.size());
    }
    p.last_queued = item.queued_ns;
    p.end = end;
    p.ns += ns;
    if (t_parse0 >= item.queued_ns) p.max_wait = std::max(p.max_wait, t_parse0 - item.queued_ns);
    const bool parked = stage1_ && stage1_->CurrentChannelParked();
    if (stage1_ && dbg_state_ && dbg_state_->flag_profile_once.load(std::memory_order_relaxed) == 1u && p.count < 24u) {
        platform::Log("PROF_LIVE_SUBMIT: batch=%u sp=%u fence=%u parked=%u draws=%zu cs=%zu occ=%zu sem=%zu",
                      p.count, item.syncpt_id, item.post_syncpt1, static_cast<unsigned>(parked),
                      stage1_->Draws().size(), stage1_->Computes().size(), stage1_->OccQueries().size(),
                      pending_sems_.size());
    }
    p.parked += parked;
    auto* ch = std::find_if(std::begin(p.channels), std::end(p.channels),
                            [&](const auto& c) { return !c.count || c.id == item.channel; });
    if (ch == std::end(p.channels)) {
        ++p.extra;
    } else {
        ch->id = item.channel;
        if (!ch->count++) ch->first_fence = item.post_syncpt1;
        ch->last_fence = item.post_syncpt1;
        ch->ns += ns;
        ch->parked += parked;
    }
    const uint32_t sp = IsGpuSyncpt(item.syncpt_id) ? item.syncpt_id : 1u;
    if (item.post_syncpt1 > frame_max_gpu_syncpt_[sp]) {
        frame_max_gpu_syncpt_[sp] = item.post_syncpt1;
    }
    if (stage1_ == nullptr || !stage1_->HasParkedChannels()) {
        std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
        parked_since_ns_ = 0u;
    } else if (parked_min_gpu_syncpt_[sp] == 0u && item.post_syncpt1 > 0u) {
        parked_min_gpu_syncpt_[sp] = item.post_syncpt1;
    }
}

void IpcHle::PublishParseTiming(uint64_t seq) {
    const auto& p = parse_timing_;
    timeline::Set(seq, timeline::NumGpfifo, p.count);
    timeline::Set(seq, timeline::ParseNs, p.ns);
    timeline::Set(seq, timeline::ParkedSubmissions, p.parked);
    timeline::Set(seq, timeline::ForcedResumes, p.forced);
    timeline::Set(seq, timeline::ExtraChannelSubmissions, p.extra);
    if (p.count) {
        timeline::Set(seq, timeline::FirstGpfifo, p.first_submit);
        timeline::Set(seq, timeline::LastGpfifo, p.last_submit);
        timeline::Set(seq, timeline::FirstQueued, p.first_queued);
        timeline::Set(seq, timeline::LastQueued, p.last_queued);
        timeline::Set(seq, timeline::ParseBegin, p.begin);
        timeline::Set(seq, timeline::ParseEnd, p.end);
        timeline::Set(seq, timeline::LastParseBegin, p.last_begin);
        timeline::Set(seq, timeline::PeakGapStart, p.gap_start);
        timeline::Set(seq, timeline::PeakGapEnd, p.gap_end);
        timeline::Set(seq, timeline::QueueWaitMaxNs, p.max_wait);
        if (p.peak_end) {
            timeline::Set(seq, timeline::PeakChannel, p.peak_channel);
            timeline::Set(seq, timeline::PeakSubmit, p.peak_submit);
            timeline::Set(seq, timeline::PeakQueued, p.peak_queued);
            timeline::Set(seq, timeline::PeakBegin, p.peak_begin);
            timeline::Set(seq, timeline::PeakEnd, p.peak_end);
            timeline::Set(seq, timeline::PeakWords, p.peak_words);
        }
    }
    size_t field = timeline::Ch0Id;
    for (const auto& c : p.channels) {
        if (!c.count) break;
        const uint64_t data[] = {static_cast<uint32_t>(c.id), c.count, c.ns, c.first_fence, c.last_fence, c.parked};
        static_assert(std::size(data) == timeline::Ch1Id - timeline::Ch0Id);
        for (uint64_t value : data) timeline::Set(seq, static_cast<timeline::Field>(field++), value);
    }
    parse_timing_ = {};
}

void IpcHle::SampleMemoryTiming(uint64_t seq) {
#ifndef MARIACHII_PUBLIC_BUILD
    if (jit_) {
        const auto timing = jit_->TakeColdTiming();
        timeline::Set(seq, timeline::JitColdBlocks, timing.blocks);
        timeline::Set(seq, timeline::JitColdNs, timing.compile_ns);
        timeline::Set(seq, timeline::JitQueuedNs, timing.queued_ns);
    }
    uint64_t longest_run = 0, longest_wait = 0;
    for (auto& core : guest_timing_) {
        longest_run = std::max(longest_run, core.peak_run.exchange(0, std::memory_order_relaxed));
        longest_wait = std::max(longest_wait, core.peak_wait_ns.exchange(0, std::memory_order_relaxed));
    }
    timeline::Set(seq, timeline::LongestGuestRunNs, longest_run >> 16);
    timeline::Set(seq, timeline::LongestGuestCore, (longest_run >> 12) & 7u);
    timeline::Set(seq, timeline::LongestGuestThread, longest_run & 0xfffu);
    timeline::Set(seq, timeline::LongestCoreWaitNs, longest_wait);
#endif
    uint64_t jit_ns = 0, wait_ns = 0;
    for (size_t i = 0; i < std::size(guest_timing_); ++i) {
        const auto jit = guest_timing_[i].jit_ns.load(std::memory_order_relaxed);
        const auto wait = guest_timing_[i].wait_ns.load(std::memory_order_relaxed);
        jit_ns += jit;
        wait_ns += wait;
        if (i < std::size(previous_core_jit_)) {
            timeline::Set(seq, static_cast<timeline::Field>(timeline::Core0JitNs + i), jit - previous_core_jit_[i]);
            timeline::Set(seq, static_cast<timeline::Field>(timeline::Core0WaitNs + i), wait - previous_core_wait_[i]);
            previous_core_jit_[i] = jit;
            previous_core_wait_[i] = wait;
        }
    }
    timeline::Set(seq, timeline::GuestJitNs, jit_ns - previous_jit_ns_);
    timeline::Set(seq, timeline::GuestSchedWaitNs, wait_ns - previous_wait_ns_);
    previous_jit_ns_ = jit_ns;
    previous_wait_ns_ = wait_ns;
    uint64_t available = 0, largest = 0;
    if (platform::GetCachedDmStats(&available, &largest)) {
        timeline::Set(seq, timeline::DmFreeBytes, available);
        timeline::Set(seq, timeline::DmLargestBytes, largest);
    }
    if (!guest_mem_) return;
    // Deltas are across all guest and background threads since the previous
    // CPU completion. A blocked operation contributes when its counter posts.
    const auto s = guest_mem_->GetFaultStats();
    timeline::Set(seq, timeline::PackedUnits, s.packed_units);
    timeline::Set(seq, timeline::PackedSwapUnits, s.packed_swap_units);
    timeline::Set(seq, timeline::UnpackTotal, s.unpack_faults);
    const auto& prev = *previous_faults_;
    auto delta = [seq](timeline::Field field, uint64_t now, uint64_t before) {
        if (now >= before) timeline::Set(seq, field, now - before);
    };
    delta(timeline::SwapReads, s.swap_reads, prev.swap_reads);
    delta(timeline::SwapReadNs, s.swap_ns, prev.swap_ns);
    delta(timeline::SwapWrites, s.swap_writes, prev.swap_writes);
    delta(timeline::SwapWriteNs, s.writes_ns, prev.writes_ns);
    delta(timeline::LazySwapReads, s.lazy_reads, prev.lazy_reads);
    delta(timeline::LazySwapNs, s.lazy_swap_ns, prev.lazy_swap_ns);
    delta(timeline::FaultNs, s.signal_ns, prev.signal_ns);
    delta(timeline::RewarmFaults, s.rewarm_faults, prev.rewarm_faults);
    delta(timeline::BackingFaults, s.backing_faults, prev.backing_faults);
    delta(timeline::PinNs, s.pin_ns, prev.pin_ns);
    delta(timeline::LazyNs, s.lazy_ns, prev.lazy_ns);
    delta(timeline::UnitLockNs, s.lock_ns, prev.lock_ns);
    delta(timeline::MapNs, s.map_ns, prev.map_ns);
    delta(timeline::AllocNs, s.alloc_ns, prev.alloc_ns);
    delta(timeline::DecompNs, s.decomp_ns, prev.decomp_ns);
    *previous_faults_ = s;
}

// Only the renderer can publish a geometry job. The producer cannot
// consume another submission until the renderer opens the recording window.
bool IpcHle::ScheduleGeometry() {
    pthread_mutex_lock(&gpu_mtx_);
    const bool ready = !gpu_stop_ && frame_phase_ == FramePhase::Resolving;
    if (ready) {
        frame_phase_ = FramePhase::Geometry;
        pthread_cond_signal(&gpu_cv_);
    }
    pthread_mutex_unlock(&gpu_mtx_);
    return ready;
}

void IpcHle::JoinGeometry(uint64_t seq) {
    preflight_->residency.stop.store(true, std::memory_order_relaxed);
    timeline::Set(seq, timeline::GeometryJoin, platform::NowNs());
    pthread_mutex_lock(&gpu_mtx_);
    while (frame_phase_ == FramePhase::Geometry) pthread_cond_wait(&render_cv_, &gpu_mtx_);
    pthread_mutex_unlock(&gpu_mtx_);
    timeline::Set(seq, timeline::GeometryReady, platform::NowNs());
}

void IpcHle::CompletePresent() {
    const bool is_flush = recording_frame_.request.is_offscreen_flush;
    const auto seq = recording_frame_.request.present_seq;
    if (preflight_) preflight_->ResetPrefix();
    if (!is_flush) {
        SampleMemoryTiming(seq);
        timeline::Set(seq, timeline::CpuDone, platform::NowNs());
    }
    pthread_mutex_lock(&gpu_mtx_);
    if (!is_flush) ++gpu_present_done_;
#ifndef MARIACHII_HOST_BUILD
    if (!is_flush) {
        keyboard_idle_after_ = platform::NowNs() + 50'000'000ull;
        keyboard_redraw_ = false;
        keyboard_standalone_ = false;
    }
#endif
    frame_phase_ = FramePhase::Idle;
    if (recorder_ != nullptr &&
        (recorder_->PollSlotReadbacks(0u) || recorder_->PollSlotReadbacks(1u) ||
         recorder_->CpuRbEventReady(0u) || recorder_->CpuRbEventReady(1u))) {
        slot_ready_pending_.store(true, std::memory_order_release);
    }
    if (render_started_ && !is_flush && !gpu_stop_ && !cancel_prefix_ && !parse_busy_ && stage1_ != nullptr &&
        (HOT_PARAM(stage1_early_prefix) != 0u || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) &&
        (!dbg_state_ || dbg_state_->exp[7].load(std::memory_order_relaxed) == 0)) {
        const auto pfx = stage1_->CurrentDrawPrefix();
        if (pfx.count >= gpu::Stage1FrontEnd::kBatchDraws) {
            pending_prefix_ = pfx;
            if (!preparing_prefix_) pthread_cond_signal(&render_cv_);
        }
    }
    pthread_cond_broadcast(&gpu_done_cv_);
    pthread_cond_signal(&gpu_cv_);
    pthread_mutex_unlock(&gpu_mtx_);
}

void IpcHle::PublishDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input, void* user) {
    auto& self = *static_cast<IpcHle*>(user);
    if (HOT_PARAM(stage1_early_prefix) == 0u && !MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) return;
    if (self.dbg_state_ && self.dbg_state_->exp[7].load(std::memory_order_relaxed) != 0) return;
    if (pthread_mutex_trylock(&self.gpu_mtx_) != 0) return;
    if (!self.gpu_stop_ && !self.cancel_prefix_ && self.frame_phase_ == FramePhase::Idle) {
        // Only one notification can be pending. A newer prefix contains all
        // earlier batches. The producer never waits for planning to finish.
        self.pending_prefix_ = input;
        if (!self.preparing_prefix_) pthread_cond_signal(&self.render_cv_);
    }
    pthread_mutex_unlock(&self.gpu_mtx_);
}

bool IpcHle::PrepareDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input) {
    // The renderer predicts the next batch. Idle workers can consume
    // the previous one without waiting for the parser or reading guest RAM.
    cpu_trace::Span task(cpu_trace::Work::Preflight);
    if (!preflight_ || !geometry_ || !preflight_->pass_count ||
        (dbg_state_ && dbg_state_->req_mframe.load(std::memory_order_acquire))) return false;
    auto& plan = *preflight_;
    bool allow_prefix = (HOT_PARAM(stage1_early_prefix) != 0u);
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) {
        bool hot_ok = false;
        int32_t decision = -1;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::Stage1Prep, hot::HotStage1Ops, hot::HotReaderId::RenderThread,
            should_prepare_prefix, hot_ok, decision, input.count, plan.planned);
        if (hot_ok && decision == 0) return false;
        if (hot_ok && decision > 0) allow_prefix = true;
    }
#endif
    if (!allow_prefix) return false;
    const auto begin = platform::NowNs();
    if (!plan.planned) {
        geometry_->BeginPrefix();
        plan.constants.Begin();
        plan.index_plan.Begin();
        plan.map_count = indexed_map_count_.load(std::memory_order_acquire);
        plan.map_epoch = gpu_tlb_epoch_.load(std::memory_order_acquire);
        plan.source = input.draws;
        plan.resources = input.resources;
    }
    if (plan.source != input.draws || plan.resources != input.resources || input.count <= plan.planned) return false;
    auto& records = geometry_->records;
    // Bound the work that a seal can inherit from a coalesced notification.
    const auto requested = input.count;
    input.count = std::min(input.count, plan.planned + gpu::Stage1FrontEnd::kBatchDraws);
    if (records.size() < input.count) records.resize(input.count);
    VertexPreflight::Context ctx{this, nullptr, input, nullptr, records.data(), &plan, nullptr,
                                 recorder_->HasVk13DynState(), recorder_->HasDynVertexInput(), recorder_->Eds3DynMask(), 0};
    struct Batch {
        VertexPreflight::Context* ctx;
        gpu::GeometryPlan* geometry;
        uint32_t first, end, prior;
    } batch{&ctx, geometry_.get(), plan.planned, input.count,
            std::min(plan.planned, geometry_->prefix + gpu::Stage1FrontEnd::kBatchDraws)};
    auto prepare = [](uint32_t first, uint32_t end, uint32_t, void* user) {
        auto& b = *static_cast<Batch*>(user);
        for (auto i = first; i < end; ++i) {
            if (i == 0) {
                PrepareVertices<true>(b.first, b.end, 0, b.ctx);
            } else if (i == 1) {
                const auto* predictions = b.ctx->plan->candidates;
                b.geometry->AppendPrefix(b.prior, [predictions](size_t di) {
                    return predictions[di].geometry && predictions[di].pid != 0u;
                });
            } else {
                auto& prior = *b.ctx->plan;
                const auto* ipc = b.ctx->ipc;
                prior.constants.AppendBatch(b.first, gpu::Stage1FrontEnd::kBatchDraws,
                    b.ctx->input.resources, prior.candidates,
                    [ipc](uint32_t pid) { return ipc->recorder_->FindPipelineById(pid); },
                    [ipc](uint64_t gva, uint32_t bytes) -> uint64_t {
                        uint64_t span = 0;
                        const auto cpu = ipc->TranslateGpuVaSpanTS(gva, &span, kConstantLane);
                        return span >= bytes && cpu >= 0x100000ull && cpu <= 0x4000000000ull - bytes ? cpu : 0;
                    });
            }
        }
    };
    // Never wait for a parser readback. The seal will handle any backlog.
    if (!batch.first || !recorder_->TryRunParallelForExact(3, 3, prepare, &batch))
        prepare(0, 1, 0, &batch);
    plan.planned = input.count;
    plan.elapsed_ns += platform::NowNs() - begin;
    return input.count < requested;
}

void* IpcHle::RenderThreadEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto& self = *static_cast<IpcHle*>(arg);
    uint64_t applied_render_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
    if (scePthreadSetaffinity(pthread_self(), applied_render_mask) == 0) {
        self.renderer_mask_ = applied_render_mask;
    }
    scePthreadSetprio(pthread_self(), sched::kPrioFrameCritical);
    pthread_mutex_lock(&self.gpu_mtx_);
    for (;;) {
        cpu_trace::Span wait(cpu_trace::Work::WaitPrefix);
        while (self.frame_phase_ != FramePhase::Sealed &&
               (self.cancel_prefix_ || !self.pending_prefix_.count) && !self.gpu_stop_)
            pthread_cond_wait(&self.render_cv_, &self.gpu_mtx_);
        wait.Finish();
        const auto prefix = self.pending_prefix_;
        self.pending_prefix_ = {};
        if (self.frame_phase_ == FramePhase::Idle && !self.gpu_stop_ && !self.cancel_prefix_ && prefix.count) {
            self.preparing_prefix_ = true;
            pthread_mutex_unlock(&self.gpu_mtx_);
            const bool more = self.PrepareDrawPrefix(prefix);
            pthread_mutex_lock(&self.gpu_mtx_);
            self.preparing_prefix_ = false;
            if (more && !self.gpu_stop_ && !self.cancel_prefix_ &&
                self.frame_phase_ == FramePhase::Idle && !self.pending_prefix_.count) {
                self.pending_prefix_ = prefix;
            }
            // A flush may already own gpu_busy_ while waiting for this prefix.
            pthread_cond_broadcast(&self.gpu_done_cv_);
            continue;
        }
        if (self.gpu_stop_) break;
        if (self.frame_phase_ != FramePhase::Sealed) continue;
        self.frame_phase_ = FramePhase::Resolving;
        pthread_mutex_unlock(&self.gpu_mtx_);
        {
            const uint64_t want_mask =
                sched::SanitizeAffinityMask(HOT_PARAM(aff_render_mask), sched::kRendererCpuMask);
            if (want_mask != applied_render_mask) {
                applied_render_mask = want_mask;
                if (scePthreadSetaffinity(pthread_self(), applied_render_mask) == 0) {
                    self.renderer_mask_ = applied_render_mask;
                }
            }
        }
        self.RenderSealedFrame();
        self.CompletePresent();
        pthread_mutex_lock(&self.gpu_mtx_);
    }
    pthread_mutex_unlock(&self.gpu_mtx_);
    return nullptr;
}

// The producer never hands off a partially parsed submission. It can plan
// geometry during resolve and consume the next frame during recording. Fence
// polling, semaphore fallback and arena recycling require an idle renderer.
void IpcHle::ServiceRenderer() {
    while (frame_phase_ != FramePhase::Idle) {
        if (frame_phase_ == FramePhase::Geometry) {
            cpu_trace::Span task(cpu_trace::Work::Geometry);
            // A published job must be acknowledged even during shutdown.
            const auto seq = recording_frame_.request.present_seq;
            pthread_mutex_unlock(&gpu_mtx_);
            timeline::Set(seq, timeline::GeometryBegin, platform::NowNs());
            geometry_->Build(recording_frame_.draws, preflight_->validated);
            const auto t_probe = platform::NowNs();
            preflight_->residency.Assist(
                [&](uint64_t version, auto fn) { return recorder_->TryReadGuestVersion(version, fn); },
                [&](uint64_t cpu, uint64_t size) { return recorder_->IsDirtyPageRange(cpu, size); });
            timeline::Set(seq, timeline::GeometryProbeNs, platform::NowNs() - t_probe);
            timeline::Set(seq, timeline::GeometryEnd, platform::NowNs());
            pthread_mutex_lock(&gpu_mtx_);
            frame_phase_ = FramePhase::Resolving;
            pthread_cond_signal(&render_cv_);
        } else if (frame_phase_ == FramePhase::Recording && !gpu_stop_ &&
                   !gpu_queue_.empty() && !gpu_queue_.front().is_present) {
            auto item = std::move(gpu_queue_.front());
            gpu_queue_.pop_front();
            parse_busy_ = true;
            const uint64_t my_gen = overlap_gen_;
            const uint64_t begin = platform::NowNs();
            parallel_parse_cur_begin_ns_ = begin;
            pthread_mutex_unlock(&gpu_mtx_);
            // The renderer owns the slot tables and workers during recording.
            ParseSubmission(item, /*can_retire=*/false);
            const uint64_t end = platform::NowNs();
            pthread_mutex_lock(&gpu_mtx_);
            if (my_gen == overlap_gen_) {
                parallel_parse_ns_ += end - begin;
                parallel_parse_end_ns_ = end;
            }
            parallel_parse_cur_begin_ns_ = 0;
            parse_busy_ = false;
            if (gpu_free_pool_.size() < 24u) gpu_free_pool_.push_back(std::move(item));
            if (frame_phase_ == FramePhase::Retiring) pthread_cond_signal(&render_cv_);
            if (frame_phase_ == FramePhase::Idle && !gpu_stop_ && !cancel_prefix_ &&
                stage1_ != nullptr && !pending_prefix_.count && !preparing_prefix_ &&
                (HOT_PARAM(stage1_early_prefix) != 0u || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::Stage1Prep)) &&
                (!dbg_state_ || dbg_state_->exp[7].load(std::memory_order_relaxed) == 0)) {
                const auto pfx = stage1_->CurrentDrawPrefix();
                if (pfx.count >= gpu::Stage1FrontEnd::kBatchDraws) {
                    pending_prefix_ = pfx;
                    pthread_cond_signal(&render_cv_);
                }
            }
            pthread_cond_broadcast(&gpu_done_cv_);
        } else {
            cpu_trace::Span wait(cpu_trace::Work::WaitRenderer, static_cast<uint32_t>(frame_phase_));
            pthread_cond_wait(&gpu_cv_, &gpu_mtx_);
        }
    }
}

} // namespace mariachii::kernel

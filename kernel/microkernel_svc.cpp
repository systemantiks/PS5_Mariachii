// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "kernel/microkernel_internal.h"
#include "gpu/parallel_recorder.h"
#include "kernel/clock_domains.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#ifndef MARIACHII_PUBLIC_BUILD
#include "shader/compiler_interface.h"
#endif
#include "platform/mcrash.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>

#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <sched.h>
#include <unistd.h>

namespace mariachii::kernel {

bool Microkernel::FastSvcCallback(cpu::CpuState* state, uint32_t svc_num, void* user) {
    auto* self = static_cast<Microkernel*>(user);
    if (__builtin_expect(self->stop_requested_.load(std::memory_order_acquire), 0)) {
        return false;
    }
    if (__builtin_expect(self->any_activity_paused_.load(std::memory_order_acquire) != 0u, 0) &&
        self->IsStateActivityPaused(*state)) {
        return false;
    }
    const uint32_t c = state->core_id & 7u;
    if (__builtin_expect(self->CorePreemptRequested(c), 0)) {
        return false;
    }
    if (__builtin_expect(self->HasCoreWaiters(c), 0)) {
        if (svc_num == kSvcSleepThread || svc_num == kSvcSynchronizePreemptionState) {
            return false;
        }
        if ((++self->core_stats_[c].fast_svc_waiters & 255u) == 0u) {
            return false;
        }
    } else {
        self->core_stats_[c].fast_svc_waiters = 0u;
    }
    state->svc_num = svc_num;
    if (svc_num == kSvcSynchronizePreemptionState) {
        self->core_stats_[c].svc_total.fetch_add(1, std::memory_order_relaxed);
        self->WriteTlsInterruptFlag(*state, 0u);
        state->excl_valid = 0;
        return true;
    }
    if (self->TryHandleFastSvc(*state, c)) {
        state->excl_valid = 0;
        return true;
    }
    return false;
}

bool Microkernel::TryHandleFastSvc(cpu::CpuState& state, uint32_t cur_core) {
    auto& cs_stat = core_stats_[cur_core & 7u];
    switch (state.svc_num) {
    case kSvcSleepThread: {
        const int64_t ns = static_cast<int64_t>(state.x[0]);
        if (ns <= 0 && !HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            cs_stat.sleep_yield.fetch_add(1, std::memory_order_relaxed);
            _mm_pause();
            state.x[0] = kResultSuccess;
            return true;
        }
        return false;
    }
    case kSvcGetCurrentProcessorNumber:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = cur_core;
        return true;
    case kSvcGetSystemTick: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint64_t hz = jit_ ? jit_->GuestCounterHz() : cpu::A64Jit::kSwitch2CounterHz;
        state.x[0] = jit_ ? jit_->CurrentGuestTick() : NsToTicks(platform::NowNs(), hz);
        return true;
    }
    case kSvcClearEvent: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
            state.x[0] = kResultSuccess;
        } else {
            state.x[0] = kResultInvalidHandle;
        }
        return true;
    }
    case kSvcResetSignal: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            const bool was_signaled =
                event_signaled_[h - 0x50000u].exchange(false, std::memory_order_acq_rel);
            state.x[0] = was_signaled ? kResultSuccess : kResultInvalidState;
        } else if (h == 0xFFFF8001u) {
            state.x[0] = kResultInvalidState;
        } else {
            state.x[0] = kResultInvalidHandle;
        }
        return true;
    }
    case kSvcGetProcessId: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        HandleGetProcessIdSvc(state);
        return true;
    }
    case kSvcGetThreadId: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        HandleGetThreadIdSvc(state);
        return true;
    }
    case kSvcArbitrateLock: {
        const auto* word = reinterpret_cast<const std::atomic<uint32_t>*>(fastmem_base_ + state.x[1]);
        // The owner may already have handed off the lock after userspace
        // marked it contended. The caller rechecks the owner on return.
        if (word->load(std::memory_order_acquire) ==
            (static_cast<uint32_t>(state.x[0]) | 0x40000000u)) return false;
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcArbitrateUnlock:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        ReleaseGuestMutex(state.x[0], &state);
        state.x[0] = kResultSuccess;
        return true;
    case kSvcSignalProcessWideKey:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        SignalProcessWideKeyImpl(state.x[0], static_cast<int32_t>(state.x[1]));
        state.x[0] = kResultSuccess;
        return true;
    case kSvcWaitForAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t arb_type = static_cast<uint32_t>(state.x[1]);
        if ((addr & 3ull) != 0ull || addr == 0ull || addr + 3ull >= memory::kFastmemSize) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultInvalidAddress;
            return true;
        }
        if (arb_type > kArbWaitIfEqual64) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultInvalidEnumValue;
            return true;
        }
        if (arb_type == kArbWaitIfEqual64 && ((addr & 7ull) != 0ull || addr + 7ull >= memory::kFastmemSize)) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultInvalidAddress;
            return true;
        }
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        const bool can_spin = (timeout_ns != 0 && !HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core));
        if (arb_type == kArbWaitIfEqual64) {
            const int64_t val64 = static_cast<int64_t>(state.x[2]);
            auto* dword = reinterpret_cast<std::atomic<int64_t>*>(fastmem_base_ + addr);
            const uint32_t spins = can_spin ? 24u : 1u;
            for (uint32_t sp = 0u; sp < spins; ++sp) {
                if (dword->load(std::memory_order_acquire) != val64) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    cs_stat.wait_addr.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultInvalidState;
                    return true;
                }
                if (sp + 1u < spins) _mm_pause();
            }
            return false;
        }
        const int32_t value = static_cast<int32_t>(state.x[2]);
        auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
        const uint32_t spins = can_spin ? 24u : 1u;
        for (uint32_t sp = 0u; sp < spins; ++sp) {
            const int32_t cur = word->load(std::memory_order_acquire);
            if ((arb_type == kArbWaitIfEqual && cur != value) ||
                (arb_type == kArbWaitIfLessThan && cur >= value) ||
                (arb_type == kArbDecrementAndWaitIfLessThan && cur >= value)) {
                cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                cs_stat.wait_addr.fetch_add(1, std::memory_order_relaxed);
                state.x[0] = kResultInvalidState;
                return true;
            }
            if (sp + 1u < spins) _mm_pause();
        }
        return false;
    }
    case kSvcSignalToAddress:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = SvcSignalToAddress(state.x[0], static_cast<uint32_t>(state.x[1]),
                                        static_cast<int32_t>(state.x[2]), static_cast<int32_t>(state.x[3]), cur_core);
        return true;
    case kSvcSignalEvent: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            pthread_mutex_lock(&event_mtx_);
            event_signaled_[h - 0x50000u].store(true, std::memory_order_release);
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            ipc_.OnSyncptRequestEvent(h);
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcCancelSynchronization: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        size_t target_slot = kMaxGuestThreads + 1u;
        if (h == 0xFFFF8000u) {
            target_slot =
                (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                 state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                    ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                    : kMaxGuestThreads;
        } else if (h == 0x00028001u) {
            target_slot = kMaxGuestThreads;
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) target_slot = static_cast<size_t>(slot);
        }
        if (target_slot <= kMaxGuestThreads) {
            pthread_mutex_lock(&event_mtx_);
            sync_cancelled_[target_slot] = true;
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultSuccess;
            return true;
        }
        return false;
    }
    case kSvcWaitSynchronization: {
        const uint64_t handles_va = state.x[1];
        const uint32_t count = static_cast<uint32_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        if (count > 64u) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultOutOfRange;
            return true;
        }
        if (count == 0u || handles_va == 0ull) {
            if (timeout_ns == 0) {
                cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                state.x[0] = kResultTimedOut;
                return true;
            }
            return false;
        }
        if (handles_va < 0x100000ull || handles_va + count * 4ull > memory::kFastmemSize) {
            return false;
        }
        const auto* handles = reinterpret_cast<const uint32_t*>(fastmem_base_ + handles_va);
        bool all_known = true;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t hi = handles[i];
            if (hi == 0u) {
                cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                state.x[0] = kResultInvalidHandle;
                return true;
            } else if (hi >= 0x50000u && hi < 0x50000u + kMaxEvents) {
                if (event_signaled_[hi - 0x50000u].load(std::memory_order_acquire)) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            } else if (hi == 0xFFFF8000u || hi == 0x00028001u) {
                // Running current/main thread handle is valid and unsignaled.
            } else if (IsThreadHandle(hi)) {
                if (DecodeThreadHandle(hi) < 0) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultInvalidHandle;
                    return true;
                }
                if (ThreadHandleSignaled(hi)) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            } else {
                all_known = false;
            }
        }
        if (all_known && timeout_ns == 0) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultTimedOut;
            return true;
        }
        return false;
    }
    case kSvcGetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        int32_t prio = main_thread_prio_;
        if (h == 0xFFFF8000u) {
            prio = CurrentThreadPriority(state);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) prio = __atomic_load_n(&guest_threads_[slot].priority, __ATOMIC_ACQUIRE);
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(static_cast<uint32_t>(prio));
        return true;
    }
    case kSvcGetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[2]);
        uint32_t ideal_u = 0;
        uint64_t mask = 0x1u;
        if (h == 0xFFFF8000u) {
            CurrentThreadIdealAndMask(state, &ideal_u, &mask);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                ideal_u = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
                mask = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE);
            } else {
                ideal_u = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
                mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            }
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(ideal_u);
        state.x[2] = mask;
        return true;
    }
    case kSvcGetInfo: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        HandleGetInfoSvc(state, false);
        return true;
    }
    default:
        return false;
    }
}

void Microkernel::HandleGetProcessIdSvc(cpu::CpuState& state) const {
    const uint32_t h = static_cast<uint32_t>(state.x[1]);
    if (h == 0xFFFF8001u || h == 0xFFFF8000u || h == 0x00028001u || DecodeThreadHandle(h) >= 0) {
        state.x[0] = kResultSuccess;
        state.x[1] = 0x50ull;
        return;
    }
    state.x[0] = kResultInvalidHandle;
}

void Microkernel::HandleGetThreadIdSvc(cpu::CpuState& state) const {
    const uint32_t h = static_cast<uint32_t>(state.x[1]);
    if (h == 0xFFFF8000u) {
        state.x[0] = kResultSuccess;
        if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
            state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
            const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
            state.x[1] = 0x30000ull | (static_cast<uint64_t>(guest_threads_[slot].gen) << 8) | slot;
        } else {
            state.x[1] = 1ull;
        }
        return;
    }
    if (h == 0x00028001u) {
        state.x[0] = kResultSuccess;
        state.x[1] = 1ull;
        return;
    }
    if (DecodeThreadHandle(h) >= 0) {
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(h);
        return;
    }
    state.x[0] = kResultInvalidHandle;
}

void Microkernel::HandleGetInfoSvc(cpu::CpuState& state, bool log_mem) const {
    const uint32_t info_type = static_cast<uint32_t>(state.x[1]);
    const uint32_t handle = static_cast<uint32_t>(state.x[2]);
    const uint64_t sub_id = state.x[3];
    if (info_type == 19u || info_type >= 39u) {
        state.x[0] = kResultInvalidEnumValue;
        return;
    }
    const bool is_sys = (info_type == 8u || info_type == 9u || info_type == 10u ||
                         info_type == 11u || info_type == 35u);
    if (is_sys) {
        if (handle != 0u) {
            state.x[0] = kResultInvalidHandle;
            return;
        }
        if ((info_type == 11u && sub_id >= 4ull) || (info_type != 11u && sub_id != 0ull)) {
            state.x[0] = kResultInvalidCombination;
            return;
        }
    } else if (info_type == 25u || info_type == 27u || info_type == 34u) {
        if ((info_type == 27u || info_type == 34u) && sub_id != 0ull) {
            state.x[0] = kResultInvalidCombination;
            return;
        }
        if (handle != 0xFFFF8000u && handle != 0x00028001u && DecodeThreadHandle(handle) < 0) {
            state.x[0] = kResultInvalidHandle;
            return;
        }
        if (sub_id != 0ull) {
            state.x[0] = kResultInvalidCombination;
            return;
        }
    } else if (info_type == 26u) {
        if (handle == 0u) {
            state.x[0] = kResultInvalidCombination;
            return;
        }
        if (handle != 0xFFFF8000u && handle != 0x00028001u && DecodeThreadHandle(handle) < 0) {
            state.x[0] = kResultInvalidHandle;
            return;
        }
    } else {
        if (sub_id != 0ull) {
            state.x[0] = kResultInvalidCombination;
            return;
        }
        if (handle != 0xFFFF8001u) {
            state.x[0] = kResultInvalidHandle;
            return;
        }
    }
    uint64_t val = 0;
    switch (info_type) {
    case 0: val = allowed_core_mask_; break;
    case 1: val = 0x0FFFFFFFF0000000ull; break;
    case 2: val = kAliasBaseVa; break;
    case 3: val = kAliasRegionSize; break;
    case 4: val = kHeapBaseVa; break;
    case 5: val = kHeapRegionSize; break;
    case 6: val = guest_total_mem_; break;
    case 7: {
        const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
        val = (used < guest_total_mem_) ? used : guest_total_mem_;
        break;
    }
    case 9:
        // InfoType_ResourceLimit: return a closable pseudo-handle matching Horizon OS semantics.
        val = 0x00028009ull;
        break;
    case 8: case 10: case 17: case 28: case 35: case 37: case 38:
        val = 0;
        break;
    case 31: val = 0x06000000ull; break;
    case 32: val = 0x01300000ull; break;
    case 11: val = 0x9e3779b97f4a7c15ull ^ (sub_id * 0x100000001b3ull) ^ state.pc; break;
    case 12: val = 0x08000000ull; break;
    case 13: val = 0x3800000000ull; break;
    case 14: val = kStackRegionVa; break;
    case 15: val = kStackRegionSize; break;
    case 16: val = system_resource_size_; break;
    case 18: val = program_id_; break;
    case 20: val = kUserExceptionCtxVa; break;
    case 21: val = (guest_total_mem_ > system_resource_size_) ? (guest_total_mem_ - system_resource_size_) : 0ull; break;
    case 22: {
        const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
        val = (used < guest_total_mem_) ? used : guest_total_mem_;
        break;
    }
    case 23: case 26: val = 1; break;
    case 24: val = 96; break;
    case 29: val = is_nro_ ? 0ull : (kAliasBaseVa + kAliasRegionSize / 2); break;
    case 30: val = is_nro_ ? 0ull : (kAliasRegionSize / 2); break;
    case 33: val = 0x1000ull; break;
    case 36: val = 0x8000000000ull; break;
    default: val = 0; break;
    }
    if (log_mem && (info_type == 6 || info_type == 7 || info_type == 16 || info_type == 17 ||
                    info_type == 21 || info_type == 22 || (info_type >= 29 && info_type <= 33))) {
        static uint32_t s_gi_logs = 0;
        if (s_gi_logs < 32u) {
            ++s_gi_logs;
            platform::Log("kernel: GetInfo(type=%u sub=%llu) -> 0x%llx (%.1f MiB)",
                          info_type, static_cast<unsigned long long>(sub_id),
                          static_cast<unsigned long long>(val),
                          static_cast<double>(val) / (1024.0 * 1024.0));
        }
    }
    state.x[0] = kResultSuccess;
    state.x[1] = val;
}

uint16_t Microkernel::ReadTlsDisableCount(const cpu::CpuState& state) const {
    if (fastmem_base_ == nullptr || state.tpidrro_el0 < 0x1000ull ||
        state.tpidrro_el0 + 0x104ull > memory::kFastmemSize) {
        return 0u;
    }
    uint16_t v = 0;
    std::memcpy(&v, fastmem_base_ + state.tpidrro_el0 + 0x100ull, sizeof(v));
    return v;
}

void Microkernel::WriteTlsInterruptFlag(const cpu::CpuState& state, uint16_t val) {
    if (fastmem_base_ == nullptr || state.tpidrro_el0 < 0x1000ull ||
        state.tpidrro_el0 + 0x104ull > memory::kFastmemSize) {
        return;
    }
    std::memcpy(fastmem_base_ + state.tpidrro_el0 + 0x102ull, &val, sizeof(val));
}

bool Microkernel::TryHandleYieldSvc(cpu::CpuState& state, uint32_t& cur_core, int32_t& cur_prio,
                                    bool force_starve, bool* out_yielded) {
    if (out_yielded != nullptr) *out_yielded = false;
    if (state.svc_num == kSvcSynchronizePreemptionState) {
        auto& cs_stat = core_stats_[cur_core & 7u];
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        WriteTlsInterruptFlag(state, 0u);
        if (!HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
            return true;
        }
        uint32_t ideal = cur_core % 6u;
        uint64_t cmask = 1ull << ideal;
        CurrentThreadIdealAndMask(state, &ideal, &cmask);
        const bool evicted = ((cmask & (1ull << (cur_core % 6u))) == 0u);
        const uint64_t alt_mask = (cmask & 0x3Fu) & ~(1ull << (cur_core % 6u));
        if (evicted || (alt_mask != 0u && AnyCoreIdleInMask(alt_mask))) {
            state.excl_valid = 0;
            UnlockCore(cur_core, cur_prio);
            cur_prio = CurrentThreadPriority(state);
            cur_core = LockCore(evicted ? ideal : sched::NextCoreCcxAware(cur_core, cmask), cmask, cur_prio, state, &cur_prio);
            if (out_yielded != nullptr) *out_yielded = true;
            return true;
        }
        const bool yielded = YieldSlice(cur_core, cur_prio, state, /*force_starve=*/false);
        if (out_yielded != nullptr) *out_yielded = yielded;
        return true;
    }
    if (state.svc_num != kSvcSleepThread) return false;
    const int64_t ns = static_cast<int64_t>(state.x[0]);
    if (ns > 0) return false;
    auto& cs_stat = core_stats_[cur_core & 7u];
    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
    cs_stat.sleep_yield.fetch_add(1, std::memory_order_relaxed);
    state.x[0] = kResultSuccess;
    if (!HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
        _mm_pause();
        return true;
    }
    uint32_t ideal = cur_core % 6u;
    uint64_t cmask = 1ull << ideal;
    CurrentThreadIdealAndMask(state, &ideal, &cmask);
    const uint64_t alt_mask = (cmask & 0x3Fu) & ~(1ull << (cur_core % 6u));
    if (alt_mask != 0u && AnyCoreIdleInMask(alt_mask)) {
        state.excl_valid = 0;
        UnlockCore(cur_core, cur_prio);
        cur_prio = CurrentThreadPriority(state);
        cur_core = LockCore(sched::NextCoreCcxAware(cur_core, cmask), cmask, cur_prio, state, &cur_prio);
        if (out_yielded != nullptr) *out_yielded = true;
        return true;
    }
    const bool yielded = YieldSlice(cur_core, cur_prio, state, /*force_starve=*/(ns <= -2 || force_starve));
    if (out_yielded != nullptr) *out_yielded = yielded;
    return true;
}


bool Microkernel::HandleSvc(cpu::CpuState& state) {
    cpu_trace::Span task(cpu_trace::Work::Service, state.svc_num);
#ifndef MARIACHII_PUBLIC_BUILD
    uint32_t mcrash_th = 0x00028001u;
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t tslot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        mcrash_th = 0x30000u | (static_cast<uint32_t>(guest_threads_[tslot].gen) << 8) | static_cast<uint32_t>(tslot);
    }
    struct SvcMcrashGuard {
        const cpu::CpuState& st;
        uint32_t svc_num;
        uint32_t core_id;
        uint32_t th;
        uint64_t in_args[4];
        bool active;
        ~SvcMcrashGuard() {
            if (!active) return;
            const uint64_t out_args[2] = {st.x[1], st.x[2]};
            platform::mcrash::RecordSvcIpc(
                platform::mcrash::RecordKind::Svc, core_id, th, svc_num, 0u,
                static_cast<uint32_t>(st.x[0]), 0u, in_args, out_args, nullptr);
        }
    } mcrash_svc_guard{
        state, state.svc_num, state.core_id, mcrash_th,
        {state.x[0], state.x[1], state.x[2], state.x[3]},
        state.svc_num != kSvcSendSyncRequest && state.svc_num != kSvcSendSyncRequestWithUserBuffer
    };
#endif
    const uint64_t n = core_stats_[state.core_id & 7u].svc_total.fetch_add(1, std::memory_order_relaxed);
    if (state.core_id != 0 && n < 256 && HOT_PARAM(hle_log_level) >= hot::kHleTraceLevel) {
        platform::Log("kernel[core %u]: SVC 0x%02x at pc=0x%llx | x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx",
                      state.core_id, state.svc_num, static_cast<unsigned long long>(state.pc),
                      static_cast<unsigned long long>(state.x[0]), static_cast<unsigned long long>(state.x[1]),
                      static_cast<unsigned long long>(state.x[2]), static_cast<unsigned long long>(state.x[3]));
    }
    switch (state.svc_num) {
    case kSvcSetHeapSize: {
        const uint64_t req_bytes = state.x[1];
        const size_t req_units = static_cast<size_t>((req_bytes + memory::kUnitSize - 1) / memory::kUnitSize);
        const bool ok = (guest_mem_ != nullptr) && (req_bytes <= kHeapRegionSize);
        if (ok) {
            if (req_units < heap_mapped_units_) {
                const uint64_t keep_bytes = static_cast<uint64_t>(req_units) * memory::kUnitSize;
                const uint64_t old_bytes = static_cast<uint64_t>(heap_mapped_units_) * memory::kUnitSize;
                ipc_.OnCpuMemoryUnmap(kHeapBaseVa + keep_bytes, old_bytes - keep_bytes);
            }
            guest_mem_->SetLazyFastmemRange(kHeapBaseVa, req_bytes, kHeapFirstUnit);
            heap_mapped_units_ = req_units;
            platform::Log("kernel: SetHeapSize(%.1f MiB) -> 0x%llx (lazy touch-on-demand)",
                          static_cast<double>(req_bytes) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(kHeapBaseVa));
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        state.x[1] = ok ? kHeapBaseVa : 0;
        return true;
    }

    case kSvcSetMemoryPermission: {
        const uint64_t addr = state.x[0], size = state.x[1];
        const uint32_t perm = static_cast<uint32_t>(state.x[2]);
        if ((addr & 0xfffull) != 0ull) {
            state.x[0] = kResultInvalidAddress;
            return true;
        }
        if (size == 0ull || (size & 0xfffull) != 0ull || addr + size <= addr) {
            state.x[0] = kResultInvalidSize;
            return true;
        }
        if (perm != 0 && perm != 1 && perm != 3) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        // QueryMemory metadata only. Keep the host fastmem mapping intact.
        pthread_mutex_lock(&mem_mtx_);
        UpdateSpanLocked(mem_perm_spans_, addr, size, UINT32_MAX, perm + 1u);
        has_mem_meta_spans_.store(
            (!mem_perm_spans_.empty() || !mem_attr_spans_.empty() || !mem_svc80_spans_.empty()) ? 1u : 0u,
            std::memory_order_release);
        pthread_mutex_unlock(&mem_mtx_);
        ipc_.NotifyCpuMemMetaChanged();
        if (perm == 0u) {
            static std::atomic<uint32_t> s_perm0_logs{0};
            if (s_perm0_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: SetMemoryPermission(Perm_None) va=0x%llx sz=0x%llx",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(size));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcSetMemoryAttribute: {
        // x0 = addr, x1 = size, x2 = mask, x3 = value
        const uint64_t addr = state.x[0];
        const uint64_t sz = state.x[1];
        const uint32_t mask = static_cast<uint32_t>(state.x[2]);
        const uint32_t val = static_cast<uint32_t>(state.x[3]);
        if ((addr & 0xFFFull) != 0ull) {
            state.x[0] = kResultInvalidAddress;
            return true;
        }
        if (sz == 0ull || (sz & 0xFFFull) != 0ull || addr + sz <= addr) {
            state.x[0] = kResultInvalidSize;
            return true;
        }
        if (mask != 0u) {
            pthread_mutex_lock(&mem_mtx_);
            UpdateSpanLocked(mem_attr_spans_, addr, sz, mask, val);
            has_mem_meta_spans_.store(
                (!mem_perm_spans_.empty() || !mem_attr_spans_.empty() || !mem_svc80_spans_.empty()) ? 1u : 0u,
                std::memory_order_release);
            pthread_mutex_unlock(&mem_mtx_);
            ipc_.NotifyCpuMemMetaChanged();
            static std::atomic<uint32_t> s_attr_logs{0};
            if (s_attr_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: SetMemoryAttribute va=0x%llx sz=0x%llx mask=0x%x val=0x%x",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(sz), mask, val);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcMapMemory: {
        // x0 = dst_addr, x1 = src_addr, x2 = size
        const uint64_t dst = state.x[0];
        const uint64_t src = state.x[1];
        const size_t sz = static_cast<size_t>(state.x[2]);
        if (dst == 0 || sz == 0 || dst + sz < dst) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        // Check overlap and reserve the region slot atomically so concurrent ASLR probes cannot race.
        pthread_mutex_lock(&mem_mtx_);
        const bool overlap = HasOverlappingRegionLocked(dst, sz);
        const bool inserted = !overlap && InsertMemoryRegionLocked(dst, sz, 11, 3); // Stack/Alias RW
        pthread_mutex_unlock(&mem_mtx_);
        if (overlap || !inserted) {
            if (!overlap) {
                static std::atomic<bool> s_logged_map_full{false};
                if (!s_logged_map_full.exchange(true, std::memory_order_relaxed)) {
                    platform::Log("kernel: MapMemory FAIL | mem_regions_ full (%zu)", kMaxMemRegions);
                }
            }
            state.x[0] = overlap ? kResultInvalidMemoryRegion : kResultInvalidState;
            return true;
        }
        constexpr uint64_t kU = memory::kUnitSize;
        bool can_alias = false;
        if ((dst & (kU - 1)) == 0 && (src & (kU - 1)) == 0 && (sz & (kU - 1)) == 0) {
            pthread_mutex_lock(&mem_mtx_);
            can_alias = CanAliasRangeLocked(src, sz);
            pthread_mutex_unlock(&mem_mtx_);
        }
        bool ok = false;
        if (can_alias) {
            ok = AliasHeapRangeToFastmem(dst, src, sz);
            if (ok) {
                pthread_mutex_lock(&mem_mtx_);
                if (hw_alias_count_ < kMaxHwAliases) {
                    hw_aliases_[hw_alias_count_++] = {dst, src, sz};
                }
                if (recorder_ != nullptr) {
                    recorder_->AddHwAliasRange(dst, src, sz);
                }
                pthread_mutex_unlock(&mem_mtx_);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst, sz);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), src, sz);
            }
        } else {
            ok = EnsureFastmemRangeMapped(dst, sz);
            if (ok && src != 0) {
                std::memcpy(fastmem_base_ + dst, fastmem_base_ + src, sz);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst, sz);
            }
        }
        if (ok) {
            static uint32_t s_big_map_logs = 0;
            if (sz >= 1024u * 1024u && s_big_map_logs < 16u) {
                ++s_big_map_logs;
                platform::Log("kernel: MapMemory dst=0x%llx src=0x%llx sz=%.1f MiB (%s)",
                              static_cast<unsigned long long>(dst), static_cast<unsigned long long>(src),
                              static_cast<double>(sz) / (1024.0 * 1024.0), can_alias ? "hw-alias" : "copy");
            }
        } else {
            pthread_mutex_lock(&mem_mtx_);
            (void)RemoveMemoryRegionRangeLocked(dst, sz, 11);
            pthread_mutex_unlock(&mem_mtx_);
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcUnmapMemory: {
        const uint64_t dst = state.x[0];
        const uint64_t src = state.x[1];
        const size_t sz = static_cast<size_t>(state.x[2]);
        if (dst == 0 || sz == 0 || dst + sz < dst) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        pthread_mutex_lock(&mem_mtx_);
        const bool valid_region = IsRangeCoveredByTypeLocked(dst, sz, 11);
        pthread_mutex_unlock(&mem_mtx_);
        if (!valid_region) {
            static uint32_t s_bad_unmap_logs = 0;
            if (s_bad_unmap_logs < 8u) {
                ++s_bad_unmap_logs;
                platform::Log("kernel: UnmapMemory reject uncovered range dst=0x%llx src=0x%llx sz=0x%zx",
                              static_cast<unsigned long long>(dst), static_cast<unsigned long long>(src), sz);
            }
            state.x[0] = kResultInvalidState;
            return true;
        }
        const bool aliased = IsHeapAliasedVa(dst);
        if (!aliased && src != 0 && sz <= 0x10000000ull) {
            std::memcpy(fastmem_base_ + src, fastmem_base_ + dst, sz);
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), src, sz);
        }
        const bool should_release = true;
        if (should_release) {
            // Exact range, not whole units: a 64 KiB unit freed in 4 KiB pieces is released with the last piece.
            ipc_.OnCpuMemoryUnmap(dst, sz);
        }
        // Keep the region removal and fastmem release under the same mem_mtx_ acquisition so no concurrent
        // svcMapMemory can reuse dst while its old PTEs/pins are still being torn down.
        pthread_mutex_lock(&mem_mtx_);
        const bool removed = RemoveMemoryRegionRangeLocked(dst, sz, 11);
        if (removed) {
            RemoveHwAliasSubrangeLocked(dst, sz);
            if (should_release) {
                ReleaseFastmemRangeLocked(dst, sz);
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        state.x[0] = removed ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcExitProcess:
        platform::Log("kernel: guest called svcExitProcess on core %u (pc=0x%llx lr=0x%llx)",
                      state.core_id, static_cast<unsigned long long>(state.pc),
                      static_cast<unsigned long long>(state.x[30]));
#ifndef MARIACHII_PUBLIC_BUILD
        if (capture_exit_process_mcrash_) {
            if (mcrash_svc_guard.active) {
                const uint64_t out_args[2] = {0ull, 0ull};
                platform::mcrash::RecordSvcIpc(
                    platform::mcrash::RecordKind::Svc, state.core_id, mcrash_th, state.svc_num, 0u,
                    0u, platform::mcrash::kRecordFlagFailed, mcrash_svc_guard.in_args, out_args, nullptr);
                mcrash_svc_guard.active = false;
            }
            const size_t written = platform::mcrash::CaptureCpuFault(
                platform::mcrash::FaultKind::FatalAbort, state, mcrash_th, 0ull,
                static_cast<uint64_t>(kSvcExitProcess));
            platform::Log("kernel: captured svcExitProcess .mcrash (%zu bytes) -> %s",
                          written, platform::mcrash::OutputPath());
        }
#endif
        guest_exited_process_.store(true, std::memory_order_release);
        RequestStop();
        return false;

    case kSvcQueryMemory: {
        // x0 = MemoryInfo* out_va, x2 = query_addr
        struct HorizonMemoryInfo {
            uint64_t base_addr;
            uint64_t size;
            uint32_t type;
            uint32_t attr;
            uint32_t perm;
            uint32_t ipc_ref;
            uint32_t device_ref;
            uint32_t pad;
        };
        const uint64_t out_va = state.x[0];
        const uint64_t addr = state.x[2];
        HorizonMemoryInfo info{};
        bool found = false;
        if (addr >= kHeapBaseVa && addr < kHeapBaseVa + heap_mapped_units_ * memory::kUnitSize) {
            info.base_addr = kHeapBaseVa;
            info.size = heap_mapped_units_ * memory::kUnitSize;
            info.type = 5; // Heap
            info.perm = 3; // RW
            pthread_mutex_lock(&mem_mtx_);
            ApplyMemoryAttributeQueryLocked(addr, &info.base_addr, &info.size, &info.attr, &info.perm);
            pthread_mutex_unlock(&mem_mtx_);
            found = true;
        } else {
            pthread_mutex_lock(&mem_mtx_);
            if (!mem_regions_.empty()) {
                if (mem_regions_disjoint_) {
                    size_t lo = 0;
                    size_t hi = mem_regions_.size();
                    while (lo < hi) {
                        const size_t mid = lo + (hi - lo) / 2;
                        if (mem_regions_[mid].base <= addr) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo > 0 && addr < mem_regions_[lo - 1].base + mem_regions_[lo - 1].size) {
                        const auto& r = mem_regions_[lo - 1];
                        info.base_addr = r.base;
                        info.size = r.size;
                        info.type = r.type;
                        info.perm = r.perm;
                    } else {
                        const uint64_t prev_end = (lo > 0) ? (mem_regions_[lo - 1].base + mem_regions_[lo - 1].size) : 0;
                        info.base_addr = prev_end;
                        info.size = (lo < mem_regions_.size())
                                        ? (mem_regions_[lo].base - prev_end)
                                        : ((0x8000000000ull > prev_end) ? (0x8000000000ull - prev_end) : 0x10000);
                        info.type = 0; // Free / Unmapped
                        info.perm = 0;
                    }
                    found = true;
                } else {
                    uint64_t prev_end = 0;
                    for (const auto& r : mem_regions_) {
                        if (addr < r.base) {
                            info.base_addr = prev_end;
                            info.size = r.base - prev_end;
                            info.type = 0; // Free / Unmapped
                            info.perm = 0;
                            found = true;
                            break;
                        }
                        if (addr >= r.base && addr < r.base + r.size) {
                            info.base_addr = r.base;
                            info.size = r.size;
                            info.type = r.type;
                            info.perm = r.perm;
                            found = true;
                            break;
                        }
                        if (r.base + r.size > prev_end) prev_end = r.base + r.size;
                    }
                    if (!found) {
                        info.base_addr = prev_end;
                        info.size = (0x8000000000ull > prev_end) ? (0x8000000000ull - prev_end) : 0x10000;
                        info.type = 0; // Free / Unmapped
                        info.perm = 0;
                        found = true;
                    }
                }
            }
            if (found && info.type != 0u) {
                ApplyMemoryAttributeQueryLocked(addr, &info.base_addr, &info.size, &info.attr, &info.perm);
            }
            pthread_mutex_unlock(&mem_mtx_);
        }
        if (!found) {
            info.base_addr = addr & ~0xFFFull;
            info.size = 0x10000;
            info.type = 3; // CodeStatic
            info.perm = 5; // RX
        }
        std::memcpy(fastmem_base_ + out_va, &info, sizeof(info));
        state.x[0] = kResultSuccess;
        state.x[1] = 0; // page_info
        return true;
    }

    case kSvcCreateThread: {
        // x1 = entry, x2 = arg, x3 = stack_top, x4 = prio, x5 = core_id
        pthread_mutex_lock(&thread_mtx_);
        if (!tls_pool_mapped_ && guest_mem_ != nullptr) {
            bool ok = true;
            for (size_t u = 0; u < kThreadTlsUnits; ++u) {
                if (!guest_mem_->EnsureWarm(thread_tls_first_unit_ + u) ||
                    !guest_mem_->MapFastmemUnit(kThreadTlsBaseVa + u * memory::kUnitSize, thread_tls_first_unit_ + u)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                std::memset(fastmem_base_ + kThreadTlsBaseVa, 0, memory::kUnitSize * kThreadTlsUnits);
                tls_pool_mapped_ = true;
            }
        }
        // Reap slots whose handle was closed while the thread was still running and that have exited since.
        for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
            auto& t = guest_threads_[i];
            if (t.used && t.closed && t.started && __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) {
                FreeThreadSlotLocked(i);
            }
        }
        uint32_t handle = 0;
        for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
            if (!guest_threads_[i].used) {
                guest_threads_[i].used = true;
                guest_threads_[i].started = false;
                guest_threads_[i].joined = false;
                guest_threads_[i].closed = false;
                guest_threads_[i].last_break_reason = 0;
                guest_threads_[i].last_break_res = 0;
                guest_threads_[i].hit_break = false;
                guest_threads_[i].hit_exit_svc = false;
                guest_threads_[i].handle.exit_reason = cpu::HaltReason::None;
                guest_threads_[i].core_mask = 0x3Fu;
                guest_threads_[i].handle.finished = false; // else a reused slot reads as exited until SpawnThread
                // A reused slot must look like a fresh thread: clean TLS and no stale cancel flag.
                if (tls_pool_mapped_) std::memset(fastmem_base_ + kThreadTlsBaseVa + i * 0x1000ull, 0, 0x1000);
                pthread_mutex_lock(&event_mtx_);
                sync_cancelled_[i] = false;
                pthread_mutex_unlock(&event_mtx_);
                guest_threads_[i].entry_pc = state.x[1];
                guest_threads_[i].arg0 = state.x[2];
                guest_threads_[i].sp = state.x[3];
                guest_threads_[i].tls_va = tls_pool_mapped_ ? (kThreadTlsBaseVa + i * 0x1000ull) : 0ull;
                guest_threads_[i].priority = static_cast<int32_t>(state.x[4]);
                __atomic_store_n(&guest_threads_[i].inherited_prio, 64, __ATOMIC_RELEASE);
                __atomic_store_n(&guest_threads_[i].waiting_mutex_owner, 0u, __ATOMIC_RELEASE);
                const int32_t cid = static_cast<int32_t>(state.x[5]);
                // Horizon OS (KThread::Initialize / svcCreateThread): IdealCoreUseProcessValue (-2)
                // maps to the process default core (core 0) with a single-core affinity mask (1 << core_id);
                // only explicit svcSetThreadCoreMask widens core_mask.
                const uint32_t init_core = (cid >= 0 && cid < 6) ? static_cast<uint32_t>(cid) : 0u;
                __atomic_store_n(&guest_threads_[i].core_id, init_core, __ATOMIC_RELEASE);
                __atomic_store_n(&guest_threads_[i].core_mask, 1ull << init_core, __ATOMIC_RELEASE);
                guest_threads_[i].gen = static_cast<uint8_t>((guest_threads_[i].gen + 1u) & 0xFFu);
                handle = 0x30000u | (static_cast<uint32_t>(guest_threads_[i].gen) << 8) | i;
                __atomic_store_n(&guest_threads_[i].open_handle, handle, __ATOMIC_RELEASE);
                if (tls_pool_mapped_) {
                    // Horizon NX2 ThreadLocalRegion::current_thread_handle (+0x110)
                    std::memcpy(fastmem_base_ + guest_threads_[i].tls_va + 0x110, &handle, sizeof(handle));
                }
                platform::Log("kernel: CreateThread(h=0x%x entry=0x%llx arg=0x%llx sp=0x%llx prio=%d cid=%d->core=%u mask=0x%llx)",
                              handle, static_cast<unsigned long long>(guest_threads_[i].entry_pc),
                              static_cast<unsigned long long>(guest_threads_[i].arg0),
                              static_cast<unsigned long long>(guest_threads_[i].sp),
                              guest_threads_[i].priority, cid, guest_threads_[i].core_id,
                              static_cast<unsigned long long>(guest_threads_[i].core_mask));
                break;
            }
        }
        pthread_mutex_unlock(&thread_mtx_);
        if (handle == 0) {
            static std::atomic<bool> logged_full{false};
            if (!logged_full.exchange(true, std::memory_order_relaxed)) {
                platform::Log("kernel: CreateThread FAIL | all %zu thread slots in use", kMaxGuestThreads);
            }
        }
        state.x[0] = handle != 0 ? kResultSuccess : kResultInvalidState;
        state.x[1] = handle;
        return true;
    }

    case kSvcStartThread: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int slot = DecodeThreadHandle(h);
        if (slot < 0) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        auto& t = guest_threads_[slot];
        if (!t.used || t.started) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        t.started = true;
        const bool ok = SpawnThread(t.handle, t.core_id, t.entry_pc, t.sp, t.arg0, 0, t.tls_va);
        if (!ok) t.started = false; // no host thread: keep the slot closable/reusable
        // Defense-in-depth on non-timesharing SCHED_FIFO: if the new child targets the
        // caller's own virtual core, yield once while the virtual core is unlocked so the
        // child enters GuestThreadEntry before a synchronous HLE burst can starve it.
        if (ok && (t.core_mask & (1ull << (state.core_id % 6u))) != 0u) {
            sched_yield();
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcMapSharedMemory: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const uint64_t addr = state.x[1];
        const size_t size = static_cast<size_t>(state.x[2]);
        const uint32_t req_perm = static_cast<uint32_t>(state.x[3]) & 7u;
        const uint32_t reg_perm = req_perm ? req_perm : 3u;
        if (h == IpcHle::kHidShmemHandle && (addr & (memory::kUnitSize - 1)) == 0) {
            const uint64_t rc = ipc_.MapSharedMemory(h, addr, size);
            if (rc == kResultSuccess) {
                RegisterMemoryRegion(addr, size, 6, reg_perm);
            }
            state.x[0] = rc;
            return true;
        }
        if (h >= 0x20000u && h < 0x20100u && addr != 0 && size != 0) {
            const bool ok = EnsureFastmemRangeMapped(addr, size);
            if (ok) {
                ipc_.PopulateSharedMemory(h, addr, size);
                RegisterMemoryRegion(addr, size, 6, reg_perm);
            }
            state.x[0] = ok ? kResultSuccess : kResultInvalidState;
            return true;
        }
        state.x[0] = ipc_.MapSharedMemory(h, addr, size);
        return true;
    }

    case 0x80u: { // Switch 2 SetMemoryAttribute (GpuAccessible) — PS5 unified memory is natively GPU-accessible
        const uint64_t addr = state.x[0];
        const uint64_t sz = state.x[1];
        const uint32_t mask = static_cast<uint32_t>(state.x[2]);
        const uint32_t val = static_cast<uint32_t>(state.x[3]);
        if (sz > 0 && addr + sz > addr && ((addr | sz) & 0xFFFull) == 0ull) {
            const uint32_t eff_mask = (mask != 0u) ? mask : UINT32_MAX;
            const uint32_t eff_val = (mask != 0u) ? val : 1u;
            pthread_mutex_lock(&mem_mtx_);
            UpdateSpanLocked(mem_svc80_spans_, addr, sz, eff_mask, eff_val);
            has_mem_meta_spans_.store(1u, std::memory_order_release);
            pthread_mutex_unlock(&mem_mtx_);
            ipc_.NotifyCpuMemMetaChanged();
            static std::atomic<uint32_t> s_svc80_logs{0};
            if (s_svc80_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: Svc0x80 va=0x%llx sz=0x%llx x2=0x%x x3=0x%x",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(sz), mask, val);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcUnmapSharedMemory: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const uint64_t addr = state.x[1];
        const size_t size = static_cast<size_t>(state.x[2]);
        if (h >= 0x20000u && h < 0x20100u && addr != 0 && size != 0 && addr + size >= addr) {
            ipc_.UnmapSharedMemory(h, addr);
            pthread_mutex_lock(&mem_mtx_);
            (void)RemoveMemoryRegionRangeLocked(addr, size, 6);
            pthread_mutex_unlock(&mem_mtx_);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitSynchronization: {
        // x1 = handles_va, x2 = count, x3 = timeout_ns
        const uint64_t handles_va = state.x[1];
        const uint32_t count = static_cast<uint32_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        const size_t cur_slot =
            (state.tpidrro_el0 >= kThreadTlsBaseVa &&
             state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                : kMaxGuestThreads;

        if (count > 64u) {
            state.x[0] = kResultOutOfRange;
            return true;
        }
        // Horizon nn::os::WaitAny calls WaitSynchronization(count=0) for user-space MultiWait
        // and wakes it via svcCancelSynchronization(thread_handle) -> ResultCancelled (0xEC01)!
        if (count == 0 || handles_va == 0) {
            // Horizon KSynchronizationObject::Wait checks timeout==0 before consuming wait_cancelled.
            if (timeout_ns == 0) {
                state.x[0] = kResultTimedOut;
                return true;
            }
            pthread_mutex_lock(&event_mtx_);
            if (sync_cancelled_[cur_slot]) {
                sync_cancelled_[cur_slot] = false;
                pthread_mutex_unlock(&event_mtx_);
                state.x[0] = kResultCancelled;
                return true;
            }
            const int64_t deadline = static_cast<int64_t>(GuestDeadline(timeout_ns));
            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (sync_cancelled_[cur_slot]) {
                    sync_cancelled_[cur_slot] = false;
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultCancelled;
                    state.x[1] = 0xFFFFFFFFull;
                    return true;
                }
                if (Pausing()) {
                    Park(state, WaitSite::Sync, deadline, &event_mtx_);
                    continue;
                }
                if (timeout_ns < 0) {
                    MARIACHII_COND_WAIT(&event_cv_, &event_mtx_, "WaitSync_Zero");
                    continue;
                }
                const int64_t now_ns = static_cast<int64_t>(ipc_.GuestNowNs());
                if (timeout_ns > 0 && now_ns >= deadline) {
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultTimedOut;
                    state.x[1] = 0xFFFFFFFFull;
                    return true;
                }
                const int64_t rem_ns = HostDuration(deadline - now_ns);
                constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
                constexpr int64_t kSpinWindowNs = 220'000ll;
                const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
                if (can_spin && rem_ns <= kSpinWindowNs) {
                    pthread_mutex_unlock(&event_mtx_);
                    while (!stop_requested_.load(std::memory_order_acquire) &&
                           CanSpinOnCore(state.core_id) &&
                           static_cast<int64_t>(ipc_.GuestNowNs()) < deadline) {
                        _mm_pause();
                    }
                    pthread_mutex_lock(&event_mtx_);
                    continue;
                }
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                int64_t wait_ns = rem_ns;
                if (can_spin && wait_ns > kSpinWindowNs) {
                    wait_ns -= 180'000ll;
                }
                if (wait_ns > 500'000'000ll) wait_ns = 500'000'000ll;
                ts.tv_sec += wait_ns / 1'000'000'000ll;
                ts.tv_nsec += wait_ns % 1'000'000'000ll;
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                MARIACHII_COND_TIMEDWAIT(&event_cv_, &event_mtx_, &ts, "WaitSync_ZeroTimed");
            }
            pthread_mutex_unlock(&event_mtx_);
            return false;
        }
        const auto* handles = reinterpret_cast<const uint32_t*>(fastmem_base_ + handles_va);
        const uint32_t first_h = handles[0];
        if (state.tpidrro_el0 == kThreadTlsBaseVa + 0x1000ull) {
            static uint32_t s_t1_ws_logs = 0u;
            if (s_t1_ws_logs < 8u) {
                ++s_t1_ws_logs;
                platform::Log("kernel[t1]: WaitSync(h0=0x%x, count=%u, timeout=%lld) lr=0x%llx",
                              first_h, count, static_cast<long long>(timeout_ns),
                              static_cast<unsigned long long>(state.x[30]));
            }
        }
        // Thread handles are waited on like events (signaled when the thread exits), honouring the
        // timeout and the other handles in the list. This used to be a blocking join on handles[0].
        bool has_event = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (handles[i] == 0u) {
                state.x[0] = kResultInvalidHandle;
                return true;
            }
            if (handles[i] == 0xFFFF8000u || handles[i] == 0x00028001u) {
                has_event = true;
                continue;
            }
            if (IsThreadHandle(handles[i])) {
                if (DecodeThreadHandle(handles[i]) < 0) {
                    state.x[0] = kResultInvalidHandle;
                    return true;
                }
                has_event = true;
                if (ThreadHandleSignaled(handles[i])) {
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            }
            if (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents) {
                has_event = true;
                if (event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire)) {
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            }
        }
        if (has_event) {
            if (timeout_ns == 0) {
                state.x[0] = kResultTimedOut;
                return true;
            }
            bool has_gpu_syncpt_ev = false;
            if (timeout_ns > 0) {
                for (uint32_t i = 0; i < count; ++i) {
                    if (ipc_.IsGpuSyncptEventHandle(handles[i])) {
                        has_gpu_syncpt_ev = true;
                        break;
                    }
                }
            }
            pthread_mutex_lock(&event_mtx_);
            if (sync_cancelled_[cur_slot]) {
                sync_cancelled_[cur_slot] = false;
                pthread_mutex_unlock(&event_mtx_);
                state.x[0] = kResultCancelled;
                return true;
            }
            int64_t deadline = static_cast<int64_t>(GuestDeadline(timeout_ns));
            const int64_t compile_cap_deadline =
                (timeout_ns > 0) ? (deadline + 60'000'000'000ll) : 0ll;
            uint64_t seen_compile_epoch =
                has_gpu_syncpt_ev
                    ? sched::g_deadline_budget.blocking_compile_epoch.load(std::memory_order_acquire)
                    : 0ull;
            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (sync_cancelled_[cur_slot]) {
                    sync_cancelled_[cur_slot] = false;
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultCancelled;
                    state.x[1] = 0xFFFFFFFFull;
                    return true;
                }
                for (uint32_t i = 0; i < count; ++i) {
                    if (IsThreadHandle(handles[i])) {
                        if (DecodeThreadHandle(handles[i]) < 0) {
                            pthread_mutex_unlock(&event_mtx_);
                            state.x[0] = kResultInvalidHandle;
                            state.x[1] = 0;
                            return true;
                        }
                        if (ThreadHandleSignaled(handles[i])) {
                            pthread_mutex_unlock(&event_mtx_);
                            state.x[0] = kResultSuccess;
                            state.x[1] = i;
                            return true;
                        }
                    }
                    if (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents &&
                        event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire)) {
                        pthread_mutex_unlock(&event_mtx_);
                        state.x[0] = kResultSuccess;
                        state.x[1] = i;
                        return true;
                    }
                }
                if (Pausing()) {
                    Park(state, WaitSite::Sync, deadline, &event_mtx_);
                    continue;
                }
                if (timeout_ns < 0) {
                    MARIACHII_COND_WAIT(&event_cv_, &event_mtx_, "WaitSync_Event");
                } else {
                    const int64_t now_ns = static_cast<int64_t>(ipc_.GuestNowNs());
                    if (now_ns >= deadline) {
                        uint64_t compile_ext_ns = 0ull;
                        if (has_gpu_syncpt_ev && now_ns < compile_cap_deadline) {
                            compile_ext_ns = sched::g_deadline_budget.ComputeCompileWaitExtensionNs(
                                static_cast<uint64_t>(timeout_ns), platform::NowNs(), seen_compile_epoch);
                        }
                        if (compile_ext_ns > 0ull) {
                            // Do not expire a guest GPU fence wait while (or immediately after)
                            // host cold-cache SPIR-V/ACO pipeline compilation steals the wait window.
                            const int64_t capped = std::min<int64_t>(
                                compile_cap_deadline, now_ns + static_cast<int64_t>(compile_ext_ns));
                            if (capped > now_ns) {
                                deadline = capped;
                            } else {
                                pthread_mutex_unlock(&event_mtx_);
                                state.x[0] = kResultTimedOut;
                                state.x[1] = 0xFFFFFFFFull;
                                return true;
                            }
                        } else {
                            pthread_mutex_unlock(&event_mtx_);
                            state.x[0] = kResultTimedOut;
                            state.x[1] = 0xFFFFFFFFull;
                            return true;
                        }
                    }
                    const int64_t rem_ns = HostDuration(deadline - now_ns);
                    constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
                    constexpr int64_t kSpinWindowNs = 220'000ll;
                    const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
                    if (can_spin && rem_ns <= kSpinWindowNs) {
                        pthread_mutex_unlock(&event_mtx_);
                        while (!stop_requested_.load(std::memory_order_acquire)) {
                            for (uint32_t i = 0; i < count; ++i) {
                                if ((IsThreadHandle(handles[i]) && ThreadHandleSignaled(handles[i])) ||
                                    (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents &&
                                     event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire))) {
                                    state.x[0] = kResultSuccess;
                                    state.x[1] = i;
                                    return true;
                                }
                            }
                            if (!CanSpinOnCore(state.core_id)) break;
                            if (static_cast<int64_t>(ipc_.GuestNowNs()) >= deadline) break;
                            _mm_pause();
                        }
                        pthread_mutex_lock(&event_mtx_);
                        continue;
                    }
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    int64_t wait_ns = rem_ns;
                    if (can_spin && wait_ns > kSpinWindowNs) {
                        wait_ns -= 180'000ll;
                    }
                    if (wait_ns > 500'000'000ll) wait_ns = 500'000'000ll;
                    ts.tv_sec += wait_ns / 1'000'000'000ll;
                    ts.tv_nsec += wait_ns % 1'000'000'000ll;
                    if (ts.tv_nsec >= 1'000'000'000l) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1'000'000'000l;
                    }
                    MARIACHII_COND_TIMEDWAIT(&event_cv_, &event_mtx_, &ts, "WaitSync_EventTimed");
                }
            }
            pthread_mutex_unlock(&event_mtx_);
            return false;
        }
        static std::atomic<uint32_t> s_untracked_wait_logs{0};
        if (s_untracked_wait_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
            platform::Log("kernel[core %u]: WaitSync UNTRACKED h0=0x%x count=%u timeout=%lld lr=0x%llx",
                          state.core_id, first_h, count, static_cast<long long>(timeout_ns),
                          static_cast<unsigned long long>(state.x[30]));
        }
        if (first_h == 0u) {
            state.x[0] = 0xE401ull; // Kernel::ResultInvalidHandle
            state.x[1] = 0;
            return true;
        }
        state.x[0] = kResultSuccess;
        state.x[1] = 0;
        return true;
    }

    case kSvcGetInfo: {
        HandleGetInfoSvc(state, true);
        return true;
    }

    case kSvcGetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        int32_t prio = main_thread_prio_;
        if (h == 0xFFFF8000u) {
            prio = CurrentThreadPriority(state);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) prio = guest_threads_[slot].priority;
        }
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(static_cast<uint32_t>(prio));
        return true;
    }

    case kSvcSetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int32_t prio = static_cast<int32_t>(state.x[1]);
        if (h == 0xFFFF8000u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                if (guest_threads_[slot].used) guest_threads_[slot].priority = prio;
            } else {
                main_thread_prio_ = prio;
            }
            scePthreadSetprio(pthread_self(), HorizonToPs5Prio(prio));
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                __atomic_store_n(&guest_threads_[slot].priority, prio, __ATOMIC_RELEASE);
                if (guest_threads_[slot].started) {
                    scePthreadSetprio(guest_threads_[slot].handle.host_thread, HorizonToPs5Prio(prio));
                }
                WakeCoresInMask(__atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE));
            } else {
                main_thread_prio_ = prio;
                scePthreadSetprio(pthread_self(), HorizonToPs5Prio(prio));
                WakeCoresInMask(__atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[2]);
        uint32_t ideal_u = 0;
        uint64_t mask = 0x1u;
        if (h == 0xFFFF8000u) {
            CurrentThreadIdealAndMask(state, &ideal_u, &mask);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                ideal_u = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
                mask = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE);
            } else {
                ideal_u = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
                mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            }
        }
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(ideal_u);
        state.x[2] = mask;
        return true;
    }

    case kSvcSetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int32_t ideal = static_cast<int32_t>(state.x[1]);
        const uint64_t mask = state.x[2];
        int slot = -1;
        if (h == 0xFFFF8000u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                if (guest_threads_[idx].used) slot = static_cast<int>(idx);
            }
        } else {
            slot = DecodeThreadHandle(h);
        }
        auto apply_core_mask = [&](uint32_t cur_ideal, uint64_t cur_mask, uint32_t* out_ideal, uint64_t* out_mask) {
            uint32_t ni = cur_ideal % 6u;
            uint64_t nm = cur_mask & 0x3Fu;
            if (ideal == -2) {
                // Horizon IdealCoreUseProcessValue: pin to process default core (core 0)
                ni = 0u;
                nm = 1ull << 0u;
            } else {
                if (ideal >= 0 && ideal < 6) {
                    ni = static_cast<uint32_t>(ideal);
                }
                if ((mask & 0x3Fu) != 0u) {
                    nm = mask & 0x3Fu;
                    if ((nm & (1ull << ni)) == 0u) {
                        ni = static_cast<uint32_t>(__builtin_ctzll(nm));
                    }
                } else if (ideal >= 0 && ideal < 6) {
                    nm = 1ull << ni;
                }
            }
            if (nm == 0u) nm = 1ull << ni;
            *out_ideal = ni;
            *out_mask = nm;
        };
        uint64_t wake_mask = 0u;
        uint64_t evicted_mask = 0u;
        if (slot >= 0) {
            const uint32_t old_i = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
            const uint64_t old_m = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE) & 0x3Fu;
            uint32_t ni = 0;
            uint64_t nm = 1u;
            apply_core_mask(old_i, old_m, &ni, &nm);
            __atomic_store_n(&guest_threads_[slot].core_id, ni, __ATOMIC_RELEASE);
            __atomic_store_n(&guest_threads_[slot].core_mask, nm, __ATOMIC_RELEASE);
            if (nm != old_m || ni != old_i) {
                wake_mask = old_m | nm;
                evicted_mask = old_m & ~nm;
            }
            static std::atomic<uint32_t> s_cm_logs{0};
            if (s_cm_logs.fetch_add(1, std::memory_order_relaxed) < 64u) {
                platform::Log("kernel: SetThreadCoreMask(slot=%d ideal=%d in_mask=0x%llx -> core=%u mask=0x%llx prio=%d)",
                              slot, ideal, static_cast<unsigned long long>(mask), ni,
                              static_cast<unsigned long long>(nm), guest_threads_[slot].priority);
            }
            const uint64_t hm = HostAffinityMaskForCoreMask(nm, ni);
            if (h == 0xFFFF8000u) {
                scePthreadSetaffinity(pthread_self(), hm);
            } else if (guest_threads_[slot].started) {
                scePthreadSetaffinity(guest_threads_[slot].handle.host_thread, hm);
            }
        } else {
            const uint32_t old_i = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
            const uint64_t old_m = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE) & 0x3Fu;
            uint32_t ni = 0;
            uint64_t nm = 1u;
            apply_core_mask(old_i, old_m, &ni, &nm);
            __atomic_store_n(&main_thread_ideal_core_, static_cast<int32_t>(ni), __ATOMIC_RELEASE);
            __atomic_store_n(&main_thread_core_mask_, nm, __ATOMIC_RELEASE);
            if (nm != old_m || ni != old_i) {
                wake_mask = old_m | nm;
                evicted_mask = old_m & ~nm;
            }
            scePthreadSetaffinity(pthread_self(), HostAffinityMaskForCoreMask(nm, ni));
        }
        if (evicted_mask != 0u) {
            for (uint32_t c = 0u; c < 6u; ++c) {
                if ((evicted_mask & (1ull << c)) == 0u) continue;
                CoreSched& cs = core_sched_[c];
                pthread_mutex_lock(&cs.mtx);
                if (cs.active_cnt > 0u) {
                    SetCorePreemptLocked(c, true);
                }
                pthread_mutex_unlock(&cs.mtx);
            }
        }
        if (wake_mask != 0u) {
            WakeCoresInMask(wake_mask);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetCurrentProcessorNumber:
        state.x[0] = state.core_id;
        return true;

    case kSvcSignalEvent: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            pthread_mutex_lock(&event_mtx_);
            event_signaled_[h - 0x50000u].store(true, std::memory_order_release);
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            ipc_.OnSyncptRequestEvent(h);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcClearEvent: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
            state.x[0] = kResultSuccess;
        } else {
            state.x[0] = kResultInvalidHandle;
        }
        return true;
    }

    case kSvcResetSignal: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            const bool was_signaled =
                event_signaled_[h - 0x50000u].exchange(false, std::memory_order_acq_rel);
            state.x[0] = was_signaled ? kResultSuccess : kResultInvalidState;
        } else if (h == 0xFFFF8001u) {
            state.x[0] = kResultInvalidState;
        } else {
            state.x[0] = kResultInvalidHandle;
        }
        return true;
    }

    case kSvcCancelSynchronization: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        size_t target_slot = kMaxGuestThreads + 1u;
        if (h == 0xFFFF8000u) {
            target_slot =
                (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                 state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                    ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                    : kMaxGuestThreads;
        } else if (h == 0x00028001u) {
            target_slot = kMaxGuestThreads;
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) target_slot = static_cast<size_t>(slot);
        }
        if (target_slot <= kMaxGuestThreads) {
            pthread_mutex_lock(&event_mtx_);
            sync_cancelled_[target_slot] = true;
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
        } else {
            static std::atomic<uint32_t> s_bad_cancel{0};
            if (s_bad_cancel.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: CancelSynchronization UNMATCHED handle=0x%x lr=0x%llx",
                              h, static_cast<unsigned long long>(state.x[30]));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcSetThreadActivity: {
        const uint32_t handle = static_cast<uint32_t>(state.x[0]);
        const uint32_t activity = static_cast<uint32_t>(state.x[1]);
        if (activity > 1u) {
            state.x[0] = 0xF001u; // ResultInvalidEnumValue
            return true;
        }
        const uint32_t caller_slot = ThreadSlotForState(state);
        uint32_t target_slot = kMaxGuestThreads + 1u;
        if (handle == 0xFFFF8000u) {
            state.x[0] = 0xE801u; // ResultBusy (cannot suspend self)
            return true;
        } else if (handle == 0x00028001u) {
            target_slot = static_cast<uint32_t>(kMaxGuestThreads);
        } else {
            const int decoded = DecodeThreadHandle(handle);
            if (decoded < 0) {
                state.x[0] = 0xE401u; // ResultInvalidHandle
                return true;
            }
            target_slot = static_cast<uint32_t>(decoded);
        }
        if (target_slot == caller_slot) {
            state.x[0] = 0xE801u; // ResultBusy (cannot suspend self)
            return true;
        }
        if (activity == 1u) { // Paused
            pthread_mutex_lock(&activity_mtx_);
            if (!thread_activity_[target_slot].paused.exchange(true, std::memory_order_acq_rel)) {
                any_activity_paused_.fetch_add(1u, std::memory_order_acq_rel);
            }
            while (thread_activity_[target_slot].on_core.load(std::memory_order_seq_cst) &&
                   !stop_requested_.load(std::memory_order_acquire)) {
                pthread_mutex_unlock(&activity_mtx_);
                for (uint32_t ci = 0u; ci < 6u; ++ci) {
                    CoreSched& cs = core_sched_[ci];
                    pthread_mutex_lock(&cs.mtx);
                    if (cs.active_slot == target_slot) {
                        SetCorePreemptLocked(ci, true);
                    }
                    pthread_mutex_unlock(&cs.mtx);
                }
                pthread_mutex_lock(&activity_mtx_);
                if (!thread_activity_[target_slot].on_core.load(std::memory_order_seq_cst) ||
                    stop_requested_.load(std::memory_order_acquire)) {
                    break;
                }
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 500'000l;
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                pthread_cond_timedwait(&activity_cv_, &activity_mtx_, &ts);
            }
            pthread_mutex_unlock(&activity_mtx_);
        } else { // Runnable
            pthread_mutex_lock(&activity_mtx_);
            if (thread_activity_[target_slot].paused.exchange(false, std::memory_order_acq_rel)) {
                any_activity_paused_.fetch_sub(1u, std::memory_order_acq_rel);
                pthread_cond_broadcast(&activity_cv_);
            }
            pthread_mutex_unlock(&activity_mtx_);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcCreateTransferMemory: {
        const uint64_t addr = state.x[1];
        const uint64_t size = state.x[2];
        pthread_mutex_lock(&mem_mtx_);
        const uint32_t h = next_tmem_handle_++;
        for (size_t i = 0; i < kMaxTransferMems; ++i) {
            if (tmem_entries_[i].handle == 0) {
                tmem_entries_[i] = {h, addr, size};
                break;
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        state.x[0] = kResultSuccess;
        state.x[1] = h;
        return true;
    }

    case kSvcArbitrateLock: {
        // x0 = wait_thread_handle, x1 = address, x2 = tag
        state.x[0] = AcquireGuestMutex(state.x[1], static_cast<uint32_t>(state.x[2]), state,
                                       static_cast<uint32_t>(state.x[0]));
        return true;
    }

    case kSvcArbitrateUnlock: {
        ReleaseGuestMutex(state.x[0], &state);
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitProcessWideKeyAtomic: {
        // x0 = mutex_addr, x1 = cv_addr, x2 = tag, x3 = timeout_ns
        const uint64_t mutex_addr = state.x[0];
        const uint64_t cv_addr = state.x[1];
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        auto* cv_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + cv_addr);
        CvBucket& cb = CvBucketFor(cv_addr);
        pthread_mutex_lock(&cb.mtx);
        const int32_t cur_prio = CurrentThreadPriority(state);
        CvWaiter node{cv_addr, cur_prio, false, nullptr, nullptr};
        // Horizon KConditionVariable::Wait always marks *cv_addr = 1 before releasing mutex
        // (even on timeout_ns == 0) and only Signal clears it when no waiters remain.
        cv_word->store(1u, std::memory_order_release);
        if (timeout_ns != 0) {
            node.wake_cv = PrivateWaitCv(state, PrivateCvKind::Condition);
            node.prev = cb.tail;
            if (cb.tail != nullptr) cb.tail->next = &node;
            else cb.head = &node;
            cb.tail = &node;
        }
        // Strict lock hierarchy: cv_bucket -> mtx_bucket (never reversed), zero global lock contention!
        ReleaseGuestMutex(mutex_addr, &state);
        return FinishConditionWait(cb, node, state, GuestDeadline(timeout_ns), timeout_ns);
    }
    case kSvcSignalProcessWideKey: {
        SignalProcessWideKeyImpl(state.x[0], static_cast<int32_t>(state.x[1]));
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetSystemTick: {
        const uint64_t hz = jit_ ? jit_->GuestCounterHz() : cpu::A64Jit::kSwitch2CounterHz;
        state.x[0] = jit_ ? jit_->CurrentGuestTick() : NsToTicks(platform::NowNs(), hz);
        return true;
    }

    case kSvcSendSyncRequestWithUserBuffer: {
        // x0 = buf_va, x1 = buf_size, x2 = session_handle
#ifndef MARIACHII_PUBLIC_BUILD
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[2]), state.x[0],
                                          state.core_id, mcrash_th, &state);
#else
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[2]), state.x[0], 0, 0, &state);
#endif
        return true;
    }

    case kSvcGetProcessId: {
        HandleGetProcessIdSvc(state);
        return true;
    }

    case kSvcGetThreadId: {
        HandleGetThreadIdSvc(state);
        return true;
    }

    case kSvcBreak: {
        auto can_read_break_va = [&](uint64_t gva, size_t len) -> bool {
            if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize ||
                len > memory::kFastmemSize - gva) {
                return false;
            }
#ifndef MARIACHII_HOST_BUILD
            uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
            const uintptr_t end_req = cur + len;
            while (cur < end_req) {
                void* seg_start = nullptr;
                void* seg_end = nullptr;
                uint32_t prot = 0;
                if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                    return false;
                }
                if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
                const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                if (se <= cur) return false;
                cur = se;
            }
            return true;
#else
            return (gva >= loader::MultiNsoLoader::kBaseVa && gva < loader::MultiNsoLoader::kCodeRegionEndVa) ||
                   (gva >= kStackRegionVa && gva < kStackRegionVa + kStackRegionSize);
#endif
        };
        const uint32_t reason = static_cast<uint32_t>(state.x[0]);
        uint32_t res_word = 0;
        if (state.x[2] == 4 && can_read_break_va(state.x[1], 4)) {
            std::memcpy(&res_word, fastmem_base_ + state.x[1], 4);
        }
        platform::Log("kernel: svcBreak(reason=0x%x, info1=0x%llx, info2=0x%llx, res=0x%08x mod=%u desc=%u) core=%u pc=0x%llx lr=0x%llx sp=0x%llx x19=0x%llx tls=0x%llx",
                      reason, static_cast<unsigned long long>(state.x[1]),
                      static_cast<unsigned long long>(state.x[2]),
                      res_word, res_word & 0x1FFu, (res_word >> 9) & 0x1FFFu,
                      state.core_id, static_cast<unsigned long long>(state.pc),
                      static_cast<unsigned long long>(state.x[30]),
                      static_cast<unsigned long long>(state.sp),
                      static_cast<unsigned long long>(state.x[19]),
                      static_cast<unsigned long long>(state.tpidrro_el0));
        if (state.x[19] >= 0x08000000ull && state.x[19] < 0x3000000000ull &&
            can_read_break_va(state.x[19], 88)) {
            uint32_t mw[8]{};
            std::memcpy(mw, fastmem_base_ + state.x[19], sizeof(mw));
            uint32_t m56[8]{};
            std::memcpy(m56, fastmem_base_ + state.x[19] + 56, sizeof(m56));
            platform::Log("kernel:   [x19+0..31]: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          mw[0], mw[1], mw[2], mw[3], mw[4], mw[5], mw[6], mw[7]);
            platform::Log("kernel:   [x19+56..87]: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          m56[0], m56[1], m56[2], m56[3], m56[4], m56[5], m56[6], m56[7]);
        }
        // Scan readable guest stack around sp for diagnostic/abort ASCII or UTF-16LE strings.
        size_t scan_len = 0;
        if (fastmem_base_ != nullptr && state.sp >= kStackRegionVa && state.sp < kStackRegionVa + kStackRegionSize) {
            for (size_t chunk = 0; chunk < 0x800u; chunk += 0x100u) {
                if (!can_read_break_va(state.sp + chunk, 0x100u)) break;
                scan_len = chunk + 0x100u;
            }
        }
        if (scan_len >= 32u) {
            const uint8_t* sp_ptr = fastmem_base_ + state.sp;
            int printed = 0;
            char buf[192];
            for (size_t off = 0; off + 16 < scan_len && printed < 6; ) {
                size_t len = 0;
                while (off + len < scan_len && len + 1 < sizeof(buf) &&
                       sp_ptr[off + len] >= 0x20u && sp_ptr[off + len] <= 0x7Eu) {
                    buf[len] = static_cast<char>(sp_ptr[off + len]);
                    ++len;
                }
                if (len >= 16u) {
                    buf[len] = '\0';
                    platform::Log("kernel:   sp+0x%zx: \"%s\"", off, buf);
                    ++printed;
                    off += len;
                    continue;
                }
                ++off;
            }
            for (size_t off = 0; off + 32 < scan_len && printed < 10; ) {
                size_t len = 0;
                while (off + len * 2u + 1u < scan_len && len + 1 < sizeof(buf) &&
                       sp_ptr[off + len * 2u] >= 0x20u && sp_ptr[off + len * 2u] <= 0x7Eu &&
                       sp_ptr[off + len * 2u + 1u] == 0u) {
                    buf[len] = static_cast<char>(sp_ptr[off + len * 2u]);
                    ++len;
                }
                if (len >= 16u) {
                    buf[len] = '\0';
                    platform::Log("kernel:   sp+0x%zx (u16): \"%s\"", off, buf);
                    ++printed;
                    off += len * 2u;
                    continue;
                }
                off += 2u;
            }
        }
        uint64_t fp = state.x[29];
        for (int f = 0; f < 20 && fp >= kStackRegionVa && fp < kStackRegionVa + kStackRegionSize && (fp & 7ull) == 0 &&
                        can_read_break_va(fp, 16); ++f) {
            uint64_t next_fp = 0, ret_lr = 0;
            std::memcpy(&next_fp, fastmem_base_ + fp, 8);
            std::memcpy(&ret_lr, fastmem_base_ + fp + 8, 8);
            ret_lr &= 0x0000FFFFFFFFFFFFull;
            platform::Log("kernel:   bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp),
                          static_cast<unsigned long long>(ret_lr));
            if ((f == 3 || f == 4) && ret_lr >= loader::MultiNsoLoader::kBaseVa + 0x40ull &&
                ret_lr < loader::MultiNsoLoader::kCodeRegionEndVa &&
                can_read_break_va(ret_lr - 64ull, 64)) {
                const auto* w = reinterpret_cast<const uint32_t*>(fastmem_base_ + ret_lr);
                platform::Log("kernel:   bt%d-64: %08x %08x %08x %08x | %08x %08x %08x %08x", f,
                              w[-16], w[-15], w[-14], w[-13], w[-12], w[-11], w[-10], w[-9]);
                platform::Log("kernel:   bt%d-32: %08x %08x %08x %08x | %08x %08x %08x %08x", f,
                              w[-8], w[-7], w[-6], w[-5], w[-4], w[-3], w[-2], w[-1]);
            }
            if (next_fp <= fp) break;
            fp = next_fp;
        }
        if ((reason & 0x80000000u) != 0) {
            state.x[0] = kResultSuccess;
            return true; // NotificationOnlyFlag -> continue execution
        }
#ifndef MARIACHII_PUBLIC_BUILD
        {
            // Flush svcBreak into the ring BEFORE writing the .mcrash bundle so it is the final entry.
            if (mcrash_svc_guard.active) {
                const uint64_t out_args[2] = {state.x[1], state.x[2]};
                platform::mcrash::RecordSvcIpc(
                    platform::mcrash::RecordKind::Svc, state.core_id, mcrash_th, state.svc_num, 0u,
                    res_word, platform::mcrash::kRecordFlagFailed, mcrash_svc_guard.in_args, out_args, nullptr);
                mcrash_svc_guard.active = false;
            }
            const size_t written = platform::mcrash::CaptureCpuFault(
                platform::mcrash::FaultKind::FatalSvcBreak, state, mcrash_th, 0ull,
                reason, res_word, state.x[1], state.x[2]);
            if (written > 0u) {
                platform::Log("mcrash: wrote %s (%zu bytes) on fatal svcBreak(reason=0x%x res=0x%08x)",
                              platform::mcrash::OutputPath(), written, reason, res_word);
            }
        }
#endif
        if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
            state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
            const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
            pthread_mutex_lock(&thread_mtx_);
            if (guest_threads_[slot].used) {
                guest_threads_[slot].last_break_reason = reason;
                guest_threads_[slot].last_break_res = res_word;
                guest_threads_[slot].hit_break = true;
            }
            pthread_mutex_unlock(&thread_mtx_);
        } else {
            GuestThreadHandle tmp{};
            tmp.state = state;
            tmp.core_id = state.core_id;
            tmp.exit_reason = cpu::HaltReason::Return;
            RecordExitedThread(0xFFFFu, 0x28001u, tmp, reason, res_word, true, false);
        }
        return false;
    }

    case kSvcMapPhysicalMemory: {
        // x0 = addr, x1 = size. Horizon KPageTableBase::MapPhysicalMemory is gap-filling over
        // already-mapped pages and returns Kernel::ResultLimitReached (0x10801) when the process
        // physical memory budget is reached.
        constexpr uint64_t kResultLimitReached = (132ull << 9) | 1ull; // 0x10801
        const uint64_t addr = state.x[0];
        const size_t sz = static_cast<size_t>(state.x[1]);
        constexpr uint64_t kU = memory::kUnitSize;
        if (addr == 0 || sz == 0 || addr + sz <= addr || addr + sz > memory::kFastmemSize ||
            ((addr | sz) & 0xFFFull) != 0ull) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        std::vector<std::pair<uint64_t, uint64_t>> gaps;
        uint64_t needed_bytes = 0;
        const uint64_t req_end = addr + sz;
        pthread_mutex_lock(&mem_mtx_);
        uint64_t cur = addr;
        for (const auto& r : mem_regions_) {
            const uint64_t re = r.base + r.size;
            if (re <= cur) continue;
            if (r.base >= req_end) break;
            if (r.base > cur) {
                gaps.push_back({cur, r.base});
                needed_bytes += (r.base - cur);
            }
            if (re > cur) cur = re;
            if (cur >= req_end) break;
        }
        if (cur < req_end) {
            gaps.push_back({cur, req_end});
            needed_bytes += (req_end - cur);
        }
        const uint64_t used_bytes = (heap_mapped_units_ + lazy_phys_mapped_units_) * kU;
        const bool over_budget =
            (needed_bytes > 0 && guest_total_mem_ > 0 && used_bytes + needed_bytes > guest_total_mem_);
        if (needed_bytes == 0) {
            pthread_mutex_unlock(&mem_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        if (over_budget) {
            pthread_mutex_unlock(&mem_mtx_);
            static uint32_t s_limit_logs = 0;
            if (s_limit_logs < 8u) {
                ++s_limit_logs;
                platform::Log("kernel: MapPhysicalMemory limit reached (used=%.1f + need=%.1f > total=%.1f MiB) va=0x%llx",
                              static_cast<double>(used_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(needed_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(guest_total_mem_) / (1024.0 * 1024.0),
                              static_cast<unsigned long long>(addr));
            }
            state.x[0] = kResultLimitReached;
            return true;
        }
        auto map_eager_sub_locked = [&](uint64_t g0, uint64_t g1) -> bool {
            const size_t len = static_cast<size_t>(g1 - g0);
            if (len == 0) return true;
            const size_t phys_cap = (kHeapFirstUnit > phys_first_unit_) ? (kHeapFirstUnit - phys_first_unit_) : 0u;
            if (len > phys_cap * kU || !EnsureFastmemRangeMappedLocked(g0, len, /*zero_if_already=*/true)) return false;
            return InsertMemoryRegionLocked(g0, len, 5, 3);
        };
        uint64_t res = kResultSuccess;
        for (const auto& [g0, g1] : gaps) {
            const uint64_t m0 = (g0 + kU - 1) & ~(kU - 1);
            const uint64_t m1 = g1 & ~(kU - 1);
            // Reserve lazy touch-on-demand slots for >= 1 MiB slabs; small scattered mappings
            // (< 1 MiB) map eagerly so they never exhaust the lazy range table.
            if (guest_mem_ != nullptr && m1 > m0 && (m1 - m0) >= (1024ull * 1024ull)) {
                if (m0 > g0 && !map_eager_sub_locked(g0, m0)) {
                    res = kResultLimitReached;
                    break;
                }
                bool slots_full = false;
                bool limit_hit = false;
                const size_t mid_sz = static_cast<size_t>(m1 - m0);
                if (!MapLazyPhysicalRangeLocked(m0, mid_sz, &slots_full, &limit_hit)) {
                    if (limit_hit) {
                        res = kResultLimitReached;
                        break;
                    }
                    if (!(mid_sz <= 64ull * 1024 * 1024 && map_eager_sub_locked(m0, m1))) {
                        res = slots_full ? kResultLimitReached : kResultInvalidState;
                        break;
                    }
                }
                if (g1 > m1 && !map_eager_sub_locked(m1, g1)) {
                    res = kResultLimitReached;
                    break;
                }
            } else {
                if (!map_eager_sub_locked(g0, g1)) {
                    res = kResultLimitReached;
                    break;
                }
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        if (res != kResultSuccess) {
            static uint32_t s_err_logs = 0;
            if (s_err_logs < 8u) {
                ++s_err_logs;
                platform::Log("kernel: MapPhysicalMemory FAIL res=0x%llx va=0x%llx sz=0x%zx",
                              static_cast<unsigned long long>(res),
                              static_cast<unsigned long long>(addr), sz);
            }
        }
        state.x[0] = res;
        return true;
    }

    case kSvcUnmapPhysicalMemory: {
        // x0 = addr, x1 = size. Give the backing units back so a later MapPhysicalMemory reuses them
        // (zeroed) instead of growing phys_next_unit_ forever.
        const uint64_t addr = state.x[0];
        const size_t sz = static_cast<size_t>(state.x[1]);
        if (addr != 0 && sz > 0 && addr + sz > addr && addr + sz <= memory::kFastmemSize) {
            // Exact range, not whole units: a 64 KiB unit freed in 4 KiB pieces is released with the last piece.
            ipc_.OnCpuMemoryUnmap(addr, sz);
            pthread_mutex_lock(&mem_mtx_);
            const size_t before_u = lazy_phys_mapped_units_;
            const bool removed_reg = RemoveMemoryRegionsOfTypeInRangeLocked(addr, sz, 5);
            const bool unmapped_lazy = UnmapLazyPhysicalRangeLocked(addr, sz);
            if (removed_reg || unmapped_lazy) {
                ReleaseFastmemRangeLocked(addr, sz);
            }
            const size_t after_u = lazy_phys_mapped_units_;
            pthread_mutex_unlock(&mem_mtx_);
            static uint32_t s_unmap_logs = 0;
            if (s_unmap_logs < 24u) {
                ++s_unmap_logs;
                platform::Log("kernel: UnmapPhysicalMemory(va=0x%llx sz=0x%zx) lazy=%u units=%zu->%zu",
                              static_cast<unsigned long long>(addr), sz, unmapped_lazy ? 1u : 0u,
                              before_u, after_u);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetThreadContext3: {
        const uint64_t out_va = state.x[0];
        const uint32_t handle = static_cast<uint32_t>(state.x[1]);
        const uint32_t caller_slot = ThreadSlotForState(state);
        uint32_t target_slot = kMaxGuestThreads + 1u;
        if (handle == 0xFFFF8000u) {
            state.x[0] = 0xE801u; // ResultBusy
            return true;
        } else if (handle == 0x00028001u) {
            target_slot = static_cast<uint32_t>(kMaxGuestThreads);
        } else {
            const int decoded = DecodeThreadHandle(handle);
            if (decoded < 0) {
                state.x[0] = 0xE401u; // ResultInvalidHandle
                return true;
            }
            target_slot = static_cast<uint32_t>(decoded);
        }
        if (target_slot == caller_slot) {
            state.x[0] = 0xE801u; // ResultBusy
            return true;
        }
        if (!thread_activity_[target_slot].paused.load(std::memory_order_acquire)) {
            state.x[0] = 0xFA01u; // ResultInvalidState (must be suspended via SetThreadActivity)
            return true;
        }
        struct HorizonThreadContext {
            uint64_t r[29];
            uint64_t fp;
            uint64_t lr;
            uint64_t sp;
            uint64_t pc;
            uint32_t pstate;
            uint32_t padding;
            uint64_t v[32][2];
            uint32_t fpcr;
            uint32_t fpsr;
            uint64_t tpidr;
        };
        static_assert(sizeof(HorizonThreadContext) == 0x320);
        HorizonThreadContext ctx{};
        const cpu::CpuState* ts = (target_slot < kMaxGuestThreads)
                                      ? &guest_threads_[target_slot].handle.state
                                      : thread_activity_[kMaxGuestThreads].cpu_state.load(std::memory_order_acquire);
        if (ts != nullptr) {
            for (uint32_t ri = 0u; ri < 29u; ++ri) ctx.r[ri] = ts->x[ri];
            ctx.fp = ts->x[29];
            ctx.lr = ts->x[30];
            ctx.sp = ts->sp;
            ctx.pc = ts->pc;
            ctx.pstate = ts->nzcv & 0xF0000000u;
            ctx.padding = 0u;
            std::memcpy(ctx.v, ts->v, sizeof(ctx.v));
            ctx.fpcr = ts->fpcr;
            ctx.fpsr = ts->fpsr;
            ctx.tpidr = ts->tpidr_el0;
        }
        if (out_va != 0ull && fastmem_base_ != nullptr && out_va + sizeof(ctx) <= memory::kFastmemSize) {
            std::memcpy(fastmem_base_ + out_va, &ctx, sizeof(ctx));
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcExitThread:
        if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
            state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
            const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
            pthread_mutex_lock(&thread_mtx_);
            if (guest_threads_[slot].used) {
                guest_threads_[slot].hit_exit_svc = true;
            }
            pthread_mutex_unlock(&thread_mtx_);
        }
        return false;

    case kSvcSleepThread: {
        const int64_t ns = static_cast<int64_t>(state.x[0]);
        if (ns <= 0) {
            core_stats_[state.core_id & 7u].sleep_yield.fetch_add(1, std::memory_order_relaxed);
            _mm_pause();
            if (HasCoreWaiters(state.core_id)) {
                sched_yield();
            }
        } else {
            // UnlockCore has released the logical CPU, but an awakened host
            // thread may not yet have had a turn to enter LockCore.
            const uint64_t deadline = GuestDeadline(ns);
            // A FIFO peer can start while the sleeper is in usleep or
            // yielding its host timeslice. Arrange at most one safe point
            // if that lower-priority peer is still running past the deadline.
            const uint32_t grace = HOT_PARAM(sleeper_grace_us);
            CoreSched::SleepHint hint{};
            CoreSched* owner = nullptr;
            if (grace && state.core_id < 6 && static_cast<uint64_t>(ns) <= sched::SleepSpinBudget::kTailNs) {
                owner = &core_sched_[state.core_id];
                hint.due_ns = platform::NowNs() + HostDuration(ns) + 1000ull * grace;
                hint.priority = CurrentThreadPriority(state);
                pthread_mutex_lock(&owner->mtx);
                hint.next = owner->sleepers;
                owner->sleepers = &hint;
                ArmSleepHintLocked(state.core_id);
                pthread_mutex_unlock(&owner->mtx);
            }
            bool host_parked = false;
            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (Pausing()) {
                    Park(state, WaitSite::Sleep, deadline);
                    continue;
                }
                const auto virtual_now = ipc_.GuestNowNs();
                if (virtual_now >= deadline) break;
                const auto rem_ns = HostDuration(deadline - virtual_now);
                const uint64_t now = platform::NowNs();
                const uint64_t target_ns = now + rem_ns;
                const bool idle = CanSpinOnCore(state.core_id);
                if (idle && sleep_spin_[state.core_id].TryReserve(
                                now, target_ns, HOT_PARAM(proportional_sleep_budget) != 0)) {
                    if (!host_parked) sched_yield();
                    while (CanSpinOnCore(state.core_id) && !stop_requested_.load(std::memory_order_acquire)
                           && platform::NowNs() < target_ns)
                        _mm_pause();
                    continue;
                }
                const bool margin = idle && rem_ns > sched::SleepSpinBudget::kTailNs;
                const auto wait_us = margin ? (rem_ns - 180'000ull) / 1000ull : (rem_ns + 999ull) / 1000ull;
                usleep(static_cast<useconds_t>(std::min(20'000ull, wait_us)));
                host_parked = true;
            }
            if (owner) {
                pthread_mutex_lock(&owner->mtx);
                auto** link = &owner->sleepers;
                while (*link != &hint) link = &(*link)->next;
                *link = hint.next;
                pthread_mutex_unlock(&owner->mtx);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcCloseHandle: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h == 0x00028009u) {
            state.x[0] = kResultSuccess;
            return true;
        }
        if (IsThreadHandle(h)) {
            pthread_mutex_lock(&thread_mtx_);
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                auto& t = guest_threads_[slot];
                t.closed = true;
                __atomic_store_n(&t.open_handle, 0u, __ATOMIC_RELEASE);
                if (!t.started || __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) {
                    FreeThreadSlotLocked(static_cast<uint32_t>(slot));
                }
            }
            pthread_mutex_unlock(&thread_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        if ((h & 0xFFFF0000u) == 0x40000u) {
            pthread_mutex_lock(&mem_mtx_);
            for (size_t i = 0; i < kMaxTransferMems; ++i) {
                if (tmem_entries_[i].handle == h) {
                    tmem_entries_[i] = {};
                    break;
                }
            }
            pthread_mutex_unlock(&mem_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        state.x[0] = ipc_.CloseHandle(h);
        return true;
    }

    case kSvcConnectToNamedPort: {
        uint32_t out_handle = 0;
        const uint64_t rc = ipc_.ConnectToNamedPort(&out_handle, state.x[1]);
        state.x[0] = rc;
        state.x[1] = out_handle;
        return true;
    }

    case kSvcSendSyncRequest:
#ifndef MARIACHII_PUBLIC_BUILD
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[0]), state.tpidrro_el0,
                                          state.core_id, mcrash_th, &state);
#else
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[0]), state.tpidrro_el0, 0, 0, &state);
#endif
        return true;

    case kSvcOutputDebugString: {
        const uint64_t ptr = state.x[0];
        const size_t len = static_cast<size_t>(state.x[1]);
        char buf[256];
        const size_t n = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
        std::memcpy(buf, fastmem_base_ + ptr, n);
        buf[n] = '\0';
        platform::Log("guest_dbg[core %u]: %s", state.core_id, buf);
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitForAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t arb_type = static_cast<uint32_t>(state.x[1]);
        const int64_t value = static_cast<int64_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        state.x[0] = SvcWaitForAddress(addr, arb_type, value, timeout_ns, CurrentThreadPriority(state), state);
        return true;
    }

    case kSvcSignalToAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t sig_type = static_cast<uint32_t>(state.x[1]);
        const int32_t value = static_cast<int32_t>(state.x[2]);
        const int32_t count = static_cast<int32_t>(state.x[3]);
        state.x[0] = SvcSignalToAddress(addr, sig_type, value, count, state.core_id);
        return true;
    }

    case kSvcSynchronizePreemptionState:
        WriteTlsInterruptFlag(state, 0u);
        return true;

    default:
        platform::Log("kernel: unhandled SVC 0x%x on core %u at pc=0x%llx",
                      state.svc_num, state.core_id, static_cast<unsigned long long>(state.pc));
        state.x[0] = kResultInvalidState;
        return false;
    }
}


} // namespace mariachii::kernel

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "kernel/microkernel_internal.h"
#include "kernel/clock_domains.h"
#include "kernel/cpu_trace.h"
#include "platform/hot_config.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#if !defined(MARIACHII_PUBLIC_BUILD) && defined(MARIACHII_HOST_BUILD)
#include <cstdlib>
#endif
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <sched.h>
#include <unistd.h>

namespace mariachii::kernel {

namespace {

#ifndef MARIACHII_PUBLIC_BUILD
enum class DevCondClass : uint8_t {
    Unbound = 0,
    Fixed = 1,
    CoreSched = 2,
    ArbBucket = 3,
    MtxBucket = 4,
    CvBucket = 5,
};

struct CondBindSlot {
    std::atomic<uintptr_t> cv{0};
    std::atomic<uintptr_t> fixed_mtx{0};
    std::atomic<uint64_t> active_packed{0}; // [63:48] = active waiters, [47:0] = bound mutex ptr
    std::atomic<uint8_t> cv_class{0};
};

constexpr size_t kDevCondTableSize = 16384u; // power of 2; covers all kernel CVs with <45% load
constexpr size_t kDevCondTableMask = kDevCondTableSize - 1u;
constexpr uint64_t kDevPtr48Mask = 0x0000FFFFFFFFFFFFull;

CondBindSlot g_dev_cond_table[kDevCondTableSize]{};
std::atomic<uint32_t> g_dev_cond_instances{0u};
std::atomic<uint64_t> g_dev_cond_binding_violations{0u};

size_t HashCondPtr(uintptr_t ptr) {
    uint64_t x = static_cast<uint64_t>(ptr);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<size_t>(x) & kDevCondTableMask;
}

CondBindSlot* FindOrInsertCondSlot(const pthread_cond_t* cv) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(cv);
    if (key == 0u) return nullptr;
    const size_t start = HashCondPtr(key);
    for (size_t probe = 0u; probe < kDevCondTableSize; ++probe) {
        CondBindSlot& slot = g_dev_cond_table[(start + probe) & kDevCondTableMask];
        uintptr_t cur = slot.cv.load(std::memory_order_acquire);
        if (cur == key) return &slot;
        if (cur == 0u) {
            if (slot.cv.compare_exchange_strong(cur, key, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                return &slot;
            }
            if (cur == key) return &slot;
        }
    }
    return nullptr;
}

CondBindSlot* FindCondSlot(const pthread_cond_t* cv) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(cv);
    if (key == 0u) return nullptr;
    const size_t start = HashCondPtr(key);
    for (size_t probe = 0u; probe < kDevCondTableSize; ++probe) {
        CondBindSlot& slot = g_dev_cond_table[(start + probe) & kDevCondTableMask];
        const uintptr_t cur = slot.cv.load(std::memory_order_acquire);
        if (cur == key) return &slot;
        if (cur == 0u) return nullptr;
    }
    return nullptr;
}

void ClearAllCondSlots() {
    for (size_t i = 0u; i < kDevCondTableSize; ++i) {
        g_dev_cond_table[i].active_packed.store(0ull, std::memory_order_relaxed);
        g_dev_cond_table[i].fixed_mtx.store(0u, std::memory_order_relaxed);
        g_dev_cond_table[i].cv_class.store(0u, std::memory_order_relaxed);
        g_dev_cond_table[i].cv.store(0u, std::memory_order_release);
    }
}

void ReportCondBindingViolation(const char* site, const char* reason,
                                const pthread_cond_t* cv,
                                const pthread_mutex_t* mtx,
                                const pthread_mutex_t* prev_mtx) {
    const uint64_t count =
        g_dev_cond_binding_violations.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (count <= 32u || (count & 1023u) == 0u) {
        platform::Log("FATAL/INVARIANT [microkernel]: condvar-mutex binding violation at %s (%s): "
                      "cv=%p mtx=%p prev_mtx=%p violations=%llu",
                      site ? site : "?", reason ? reason : "?",
                      static_cast<const void*>(cv), static_cast<const void*>(mtx),
                      static_cast<const void*>(prev_mtx),
                      static_cast<unsigned long long>(count));
    }
#ifdef MARIACHII_HOST_BUILD
    std::fprintf(stderr,
                 "FATAL/INVARIANT [microkernel]: condvar-mutex binding violation at %s (%s): "
                 "cv=%p mtx=%p prev_mtx=%p violations=%llu\n",
                 site ? site : "?", reason ? reason : "?",
                 static_cast<const void*>(cv), static_cast<const void*>(mtx),
                 static_cast<const void*>(prev_mtx),
                 static_cast<unsigned long long>(count));
    std::fflush(stderr);
    __builtin_trap();
#endif
}
#endif // !MARIACHII_PUBLIC_BUILD


} // namespace

#ifndef MARIACHII_PUBLIC_BUILD
namespace detail {

void NoteCondInstanceCreated() {
    g_dev_cond_instances.fetch_add(1u, std::memory_order_acq_rel);
}

void NoteCondInstanceDestroyed() {
    if (g_dev_cond_instances.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        ClearAllCondSlots();
    }
}

} // namespace detail
#endif

#ifndef MARIACHII_PUBLIC_BUILD
uint64_t Microkernel::DevCondBindingViolations() {
    return g_dev_cond_binding_violations.load(std::memory_order_relaxed);
}

Microkernel::ScopedCondMutexBinding::~ScopedCondMutexBinding() {
    if (!active || slot == nullptr) return;
    auto* s = static_cast<CondBindSlot*>(slot);
    uint64_t cur = s->active_packed.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t waiters = static_cast<uint32_t>(cur >> 48);
        if (waiters <= 1u) {
            if (s->active_packed.compare_exchange_weak(
                    cur, 0ull, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        } else {
            const uint64_t next =
                (static_cast<uint64_t>(waiters - 1u) << 48) | (cur & kDevPtr48Mask);
            if (s->active_packed.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
    }
}

Microkernel::ScopedCondMutexBinding Microkernel::AssertCondMutexBinding(
    pthread_cond_t* cv, pthread_mutex_t* mtx, const char* site) {
    if (cv == nullptr || mtx == nullptr) {
        ReportCondBindingViolation(site, "null condvar or mutex pointer", cv, mtx, nullptr);
        return ScopedCondMutexBinding{nullptr, false};
    }

    const auto cv_addr = reinterpret_cast<uintptr_t>(cv);
    const auto mtx_addr = reinterpret_cast<uintptr_t>(mtx);

    auto is_core_sched_mtx = [&]() -> bool {
        const auto b = reinterpret_cast<uintptr_t>(&core_sched_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&core_sched_[8]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &core_sched_[(mtx_addr - b) / sizeof(CoreSched)].mtx;
    };
    auto is_arb_bucket_mtx = [&]() -> bool {
        if (buckets_ == nullptr) return false;
        const auto b = reinterpret_cast<uintptr_t>(&buckets_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&buckets_[kArbBuckets]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &buckets_[(mtx_addr - b) / sizeof(ArbBucket)].mtx;
    };
    auto is_mtx_bucket_mtx = [&]() -> bool {
        const auto b = reinterpret_cast<uintptr_t>(&mtx_buckets_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&mtx_buckets_[kSyncBuckets]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &mtx_buckets_[(mtx_addr - b) / sizeof(MtxBucket)].mtx;
    };

    // Determine expected wait class and verify immediate ownership invariants.
    DevCondClass expected_class = DevCondClass::Fixed;
    if (cv == &main_sched_cv_) {
        expected_class = DevCondClass::CoreSched;
    } else if (cv == &main_addr_cv_) {
        expected_class = DevCondClass::ArbBucket;
    } else if (cv == &main_mutex_cv_) {
        expected_class = DevCondClass::MtxBucket;
    } else {
        const auto gt_b = reinterpret_cast<uintptr_t>(&guest_threads_[0]);
        const auto gt_e = reinterpret_cast<uintptr_t>(&guest_threads_[kMaxGuestThreads]);
        if (cv_addr >= gt_b && cv_addr < gt_e) {
            const size_t idx = (cv_addr - gt_b) / sizeof(ManagedThread);
            if (cv == &guest_threads_[idx].sched_cv) expected_class = DevCondClass::CoreSched;
            else if (cv == &guest_threads_[idx].addr_cv) expected_class = DevCondClass::ArbBucket;
            else if (cv == &guest_threads_[idx].mutex_cv) expected_class = DevCondClass::MtxBucket;
            else if (cv == &guest_threads_[idx].condition_cv) expected_class = DevCondClass::CvBucket;
        }
    }

    if (expected_class == DevCondClass::CoreSched) {
        if (!is_core_sched_mtx()) {
            ReportCondBindingViolation(site, "sched_cv waited with non-CoreSched mutex", cv, mtx, nullptr);
        }
    } else if (expected_class == DevCondClass::ArbBucket) {
        if (!is_arb_bucket_mtx()) {
            ReportCondBindingViolation(site, "addr_cv waited with non-ArbBucket mutex", cv, mtx, nullptr);
        }
    } else if (expected_class == DevCondClass::MtxBucket) {
        if (!is_mtx_bucket_mtx()) {
            ReportCondBindingViolation(site, "mutex_cv waited with non-MtxBucket mutex", cv, mtx, nullptr);
        }
    } else if (expected_class == DevCondClass::CvBucket) {
        const auto b = reinterpret_cast<uintptr_t>(&cv_buckets_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&cv_buckets_[kSyncBuckets]);
        if (mtx_addr < b || mtx_addr >= e || mtx != &cv_buckets_[(mtx_addr - b) / sizeof(CvBucket)].mtx)
            ReportCondBindingViolation(site, "condition_cv waited with non-CvBucket mutex", cv, mtx, nullptr);
    } else {
        if (cv == &event_cv_ && mtx != &event_mtx_) {
            ReportCondBindingViolation(site, "event_cv_ waited with wrong mutex", cv, mtx, &event_mtx_);
        } else if (cv == &rescue_cv_ && mtx != &rescue_mtx_) {
            ReportCondBindingViolation(site, "rescue_cv_ waited with wrong mutex", cv, mtx, &rescue_mtx_);
        } else if (buckets_ != nullptr) {
            const auto b = reinterpret_cast<uintptr_t>(&buckets_[0]);
            const auto e = reinterpret_cast<uintptr_t>(&buckets_[kArbBuckets]);
            if (cv_addr >= b && cv_addr < e) {
                const size_t idx = (cv_addr - b) / sizeof(ArbBucket);
                if (cv == &buckets_[idx].cv && mtx != &buckets_[idx].mtx) {
                    ReportCondBindingViolation(site, "ArbBucket::cv waited with wrong mutex",
                                               cv, mtx, &buckets_[idx].mtx);
                }
            }
        }
        const auto mb_b = reinterpret_cast<uintptr_t>(&mtx_buckets_[0]);
        const auto mb_e = reinterpret_cast<uintptr_t>(&mtx_buckets_[kSyncBuckets]);
        if (cv_addr >= mb_b && cv_addr < mb_e) {
            const size_t idx = (cv_addr - mb_b) / sizeof(MtxBucket);
            if (cv == &mtx_buckets_[idx].cv && mtx != &mtx_buckets_[idx].mtx) {
                ReportCondBindingViolation(site, "MtxBucket::cv waited with wrong mutex",
                                           cv, mtx, &mtx_buckets_[idx].mtx);
            }
        }
        const auto cb_b = reinterpret_cast<uintptr_t>(&cv_buckets_[0]);
        const auto cb_e = reinterpret_cast<uintptr_t>(&cv_buckets_[kSyncBuckets]);
        if (cv_addr >= cb_b && cv_addr < cb_e) {
            const size_t idx = (cv_addr - cb_b) / sizeof(CvBucket);
            if (cv == &cv_buckets_[idx].cv && mtx != &cv_buckets_[idx].mtx) {
                ReportCondBindingViolation(site, "CvBucket::cv waited with wrong mutex",
                                           cv, mtx, &cv_buckets_[idx].mtx);
            }
        }
    }

    CondBindSlot* slot = FindOrInsertCondSlot(cv);
    if (slot == nullptr) {
        return ScopedCondMutexBinding{nullptr, false};
    }

    uint8_t cur_cls = slot->cv_class.load(std::memory_order_acquire);
    if (cur_cls == 0u) {
        if (slot->cv_class.compare_exchange_strong(cur_cls, static_cast<uint8_t>(expected_class),
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
            cur_cls = static_cast<uint8_t>(expected_class);
        }
    }
    if (cur_cls != static_cast<uint8_t>(expected_class)) {
        ReportCondBindingViolation(site, "condvar wait-class changed across calls", cv, mtx, nullptr);
    }

    // For fixed-mutex condvars, lock in the exact first mutex permanently until Clear/Shutdown.
    if (expected_class == DevCondClass::Fixed) {
        uintptr_t cur_fixed = slot->fixed_mtx.load(std::memory_order_acquire);
        if (cur_fixed == 0u) {
            if (slot->fixed_mtx.compare_exchange_strong(cur_fixed, mtx_addr,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
                cur_fixed = mtx_addr;
            }
        }
        if (cur_fixed != mtx_addr) {
            ReportCondBindingViolation(site, "fixed condvar waited with different mutex",
                                       cv, mtx, reinterpret_cast<const pthread_mutex_t*>(cur_fixed));
        }
    }

    // For ALL condvars (fixed and per-thread private), enforce POSIX dynamic single-mutex
    // binding across any concurrent waiters via lock-free 64-bit packed CAS.
    const uint64_t mtx64 = static_cast<uint64_t>(mtx_addr);
    if ((mtx64 & ~kDevPtr48Mask) == 0ull) {
        uint64_t cur = slot->active_packed.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t waiters = static_cast<uint32_t>(cur >> 48);
            const uint64_t bound48 = cur & kDevPtr48Mask;
            if (waiters == 0u) {
                const uint64_t next = (1ull << 48) | mtx64;
                if (slot->active_packed.compare_exchange_weak(
                        cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return ScopedCondMutexBinding{slot, true};
                }
                continue;
            }
            if (bound48 != mtx64) {
                ReportCondBindingViolation(
                    site, "concurrent wait on same condvar with different mutex",
                    cv, mtx,
                    reinterpret_cast<const pthread_mutex_t*>(static_cast<uintptr_t>(bound48)));
                return ScopedCondMutexBinding{nullptr, false};
            }
            if (waiters >= 0xFFFFu) {
                return ScopedCondMutexBinding{nullptr, false};
            }
            const uint64_t next = (static_cast<uint64_t>(waiters + 1u) << 48) | bound48;
            if (slot->active_packed.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return ScopedCondMutexBinding{slot, true};
            }
        }
    }
    return ScopedCondMutexBinding{nullptr, false};
}

void Microkernel::ClearCondMutexBinding(pthread_cond_t* cv) {
    CondBindSlot* slot = FindCondSlot(cv);
    if (slot == nullptr) return;
    const uint64_t active = slot->active_packed.exchange(0ull, std::memory_order_acq_rel);
    if (active != 0ull) {
        ReportCondBindingViolation(
            "ClearCondMutexBinding", "condvar destroyed while waiters still active",
            cv, nullptr,
            reinterpret_cast<const pthread_mutex_t*>(
                static_cast<uintptr_t>(active & kDevPtr48Mask)));
    }
    slot->fixed_mtx.store(0u, std::memory_order_release);
    slot->cv_class.store(0u, std::memory_order_release);
}

int Microkernel::CondWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx, const char* site) {
#ifdef MARIACHII_HOST_BUILD
    const auto guard = AssertCondMutexBinding(cv, mtx, site);
#else
    (void)site;
#endif
    return pthread_cond_wait(cv, mtx);
}

int Microkernel::CondTimedWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx,
                                      const struct timespec* ts, const char* site) {
#ifdef MARIACHII_HOST_BUILD
    const auto guard = AssertCondMutexBinding(cv, mtx, site);
#else
    (void)site;
#endif
    return pthread_cond_timedwait(cv, mtx, ts);
}
#endif // MARIACHII_PUBLIC_BUILD


void Microkernel::SignalIpcEventLocked(void* ctx, uint32_t handle) {
    if (handle < 0x50000u || handle >= 0x50000u + kMaxEvents) return;
    auto& self = *static_cast<Microkernel*>(ctx);
    self.event_signaled_[handle - 0x50000u].store(true, std::memory_order_release);
    pthread_cond_broadcast(&self.event_cv_);
}

void Microkernel::SignalIpcEvent(void* ctx, uint32_t handle) {
    if (handle < 0x50000u || handle >= 0x50000u + kMaxEvents) return;
    auto& self = *static_cast<Microkernel*>(ctx);
    pthread_mutex_lock(&self.event_mtx_);
    SignalIpcEventLocked(ctx, handle);
    pthread_mutex_unlock(&self.event_mtx_);
}


int32_t Microkernel::CurrentThreadPriority(const cpu::CpuState& state) const {
    int32_t base = main_thread_prio_;
    int32_t inh = __atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_ACQUIRE);
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used) {
            base = __atomic_load_n(&guest_threads_[idx].priority, __ATOMIC_ACQUIRE);
            inh = __atomic_load_n(&guest_threads_[idx].inherited_prio, __ATOMIC_ACQUIRE);
        }
    }
    return (inh < base) ? inh : base;
}

void Microkernel::CurrentThreadIdealAndMask(const cpu::CpuState& state, uint32_t* out_ideal, uint64_t* out_mask) const {
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used) {
            if (out_ideal) *out_ideal = __atomic_load_n(&guest_threads_[idx].core_id, __ATOMIC_ACQUIRE) % 6u;
            if (out_mask) *out_mask = __atomic_load_n(&guest_threads_[idx].core_mask, __ATOMIC_ACQUIRE);
            return;
        }
    }
    if (out_ideal) *out_ideal = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE)) % 6u;
    if (out_mask) *out_mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
}

// Both queues are intrusive and the nodes live on the sleeping thread's stack.
// The bucket lock protects membership, including the timeout and shutdown paths.
template <class Bucket, class Node>
static void DetachWaiter(Bucket& b, Node& node) {
    if (node.prev) node.prev->next = node.next;
    else b.head = node.next;
    if (node.next) node.next->prev = node.prev;
    else b.tail = node.prev;
    b.waiter_count.fetch_sub(1u, std::memory_order_release);
}

bool Microkernel::PollQueuedGrant(pthread_mutex_t& lock, uint32_t core, bool& polling,
                                  const std::atomic<bool>& granted) {
    const uint32_t steps = HOT_PARAM(handoff_spin_steps);
    if (steps == 0 || !CanSpinOnCore(core)) return false;
    // Already queued, with no guest core held. A grant detaches this node before
    // publication. On a miss resume the condition wait with the same predicate.
    polling = true;
    pthread_mutex_unlock(&lock);
    for (uint32_t i = 0; i < steps; ++i) {
        if (granted.load(std::memory_order_acquire)) return true;
        if ((i & 63u) == 63u &&
            (!CanSpinOnCore(core) || stop_requested_.load(std::memory_order_relaxed) || Pausing())) {
            break;
        }
        _mm_pause();
    }
    if (granted.load(std::memory_order_acquire)) return true;
    pthread_mutex_lock(&lock);
    if (granted.load(std::memory_order_acquire)) {
        pthread_mutex_unlock(&lock);
        return true;
    }
    polling = false;
    return false;
}

bool Microkernel::FinishConditionWait(CvBucket& cb, CvWaiter& node, cpu::CpuState& state,
                                       uint64_t deadline, int64_t timeout_ns) {
    const auto cv_addr = node.cv_addr;
    auto* const cv = node.wake_cv ? node.wake_cv : &cb.cv;
    const auto mutex_addr = state.x[0];
    const auto tag = static_cast<uint32_t>(state.x[2]);
    auto* cv_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + cv_addr);
    bool timed_out = false;
    if (timeout_ns == 0) {
        timed_out = true;
    } else {
        while (!node.signaled && !stop_requested_.load(std::memory_order_acquire)) {
            if (Pausing()) {
                Park(state, WaitSite::Condition, deadline, &cb.mtx, nullptr, &node.signaled, &node);
                continue;
            }
            if (timeout_ns < 0) {
                MARIACHII_COND_WAIT(cv, &cb.mtx, "WaitProcessWideKey");
                continue;
            }
            const uint64_t now_ns = ipc_.GuestNowNs();
            if (now_ns >= deadline) {
                timed_out = true;
                break;
            }
            const uint64_t rem_ns = HostDuration(deadline - now_ns);
            constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
            constexpr uint64_t kSpinWindowNs = 220'000ull;
            const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
            if (can_spin && rem_ns <= kSpinWindowNs) {
                pthread_mutex_unlock(&cb.mtx);
                while (!__atomic_load_n(&node.signaled, __ATOMIC_ACQUIRE) &&
                       !stop_requested_.load(std::memory_order_acquire) &&
                       CanSpinOnCore(state.core_id) &&
                       ipc_.GuestNowNs() < deadline) {
                    _mm_pause();
                }
                pthread_mutex_lock(&cb.mtx);
                continue;
            }
            struct timespec ts {};
            clock_gettime(CLOCK_REALTIME, &ts);
            uint64_t wait_ns = rem_ns;
            if (can_spin && wait_ns > kSpinWindowNs) {
                wait_ns -= 180'000ull;
            }
            if (wait_ns > 500'000'000ull) wait_ns = 500'000'000ull;
            ts.tv_sec += static_cast<time_t>(wait_ns / 1'000'000'000ull);
            ts.tv_nsec += static_cast<long>(wait_ns % 1'000'000'000ull);
            if (ts.tv_nsec >= 1000000000) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000; }
            MARIACHII_COND_TIMEDWAIT(cv, &cb.mtx, &ts, "WaitProcessWideKeyTimed");
        }
        if (node.prev != nullptr) node.prev->next = node.next;
        else cb.head = node.next;
        if (node.next != nullptr) node.next->prev = node.prev;
        else cb.tail = node.prev;
        // Horizon KConditionVariable::Wait leaves *cv_word = 1 on timeout; only Signal clears it.
        if (!timed_out) {
            bool any_left = false;
            for (CvWaiter* w = cb.head; w != nullptr; w = w->next) {
                if (w->cv_addr == cv_addr && !w->signaled) {
                    any_left = true;
                    break;
                }
            }
            if (!any_left) cv_word->store(0u, std::memory_order_release);
        }
    }
    pthread_mutex_unlock(&cb.mtx);
    // Horizon ABI: svcWaitProcessWideKeyAtomic only re-acquires the mutex on ResultSuccess.
    // On ResultTimedOut, userspace (nn::os::TimedWaitConditionVariable) re-acquires it itself.
    if (!timed_out && !stop_requested_.load(std::memory_order_acquire)) {
        (void)AcquireGuestMutex(mutex_addr, tag, state);
    }
    state.x[0] = timed_out ? kResultTimedOut : kResultSuccess;
    return true;
}

uint64_t Microkernel::SvcWaitForAddress(uint64_t addr, uint32_t arb_type, int64_t value,
                                        int64_t timeout_ns, int32_t priority, const cpu::CpuState& state) {
    const uint32_t core_id = state.core_id;
    core_stats_[core_id & 7u].wait_addr.fetch_add(1, std::memory_order_relaxed);
    if ((addr & 3ull) != 0ull || addr == 0ull || addr + 3ull >= memory::kFastmemSize) {
        return kResultInvalidAddress;
    }
    if (arb_type > kArbWaitIfEqual64) {
        return kResultInvalidEnumValue;
    }
    if (arb_type == kArbWaitIfEqual64 && ((addr & 7ull) != 0ull || addr + 7ull >= memory::kFastmemSize)) {
        return kResultInvalidAddress;
    }
    const int32_t value32 = static_cast<int32_t>(value);
    auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
    auto* dword = reinterpret_cast<std::atomic<int64_t>*>(fastmem_base_ + addr);
    ArbBucket& b = BucketFor(addr);
    auto check_and_prep = [&]() -> bool {
        if (arb_type == kArbWaitIfEqual64) {
            return dword->load(std::memory_order_acquire) == value;
        }
        int32_t cur = word->load(std::memory_order_acquire);
        if (arb_type == kArbWaitIfEqual) {
            return cur == value32;
        }
        if (arb_type == kArbWaitIfLessThan) {
            return cur < value32;
        }
        if (arb_type == kArbDecrementAndWaitIfLessThan) {
            while (cur < value32) {
                if (word->compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                    return true;
                }
            }
            return false;
        }
        return false;
    };

    // Lockless early exit when the target memory value already mismatches (never decrements).
    if (arb_type == kArbWaitIfEqual64) {
        if (dword->load(std::memory_order_acquire) != value) return kResultInvalidState;
    } else {
        const int32_t cur = word->load(std::memory_order_acquire);
        if ((arb_type == kArbWaitIfEqual && cur != value32) ||
            ((arb_type == kArbWaitIfLessThan || arb_type == kArbDecrementAndWaitIfLessThan) && cur >= value32)) {
            return kResultInvalidState;
        }
    }

    // Brief adaptive spin after UnlockCore when bucket has no queued waiters: avoids ~20 us kernel
    // umtx sleep/wake round-trips on rapid multi-core job-queue handoffs without blocking any guest core.
    if (timeout_ns != 0 &&
        (arb_type == kArbWaitIfEqual || arb_type == kArbWaitIfEqual64 || arb_type == kArbWaitIfLessThan) &&
        b.waiter_count.load(std::memory_order_relaxed) == 0u) {
        const uint32_t spins = HOT_PARAM(arb_spin_steps);
        for (uint32_t spin = 0; spin < spins; ++spin) {
            if (arb_type == kArbWaitIfEqual64) {
                if (dword->load(std::memory_order_acquire) != value) return kResultInvalidState;
            } else {
                const int32_t cur = word->load(std::memory_order_acquire);
                if ((arb_type == kArbWaitIfEqual && cur != value32) ||
                    (arb_type == kArbWaitIfLessThan && cur >= value32)) {
                    return kResultInvalidState;
                }
            }
            if (b.waiter_count.load(std::memory_order_relaxed) != 0u) break;
            _mm_pause();
        }
    }

    pthread_mutex_lock(&b.mtx);
    // Dekker ordering: publish waiter_count BEFORE checking *word so lockless kSigSignal fast-empty cannot miss us.
    b.waiter_count.fetch_add(1u, std::memory_order_seq_cst);
    if (!check_and_prep()) {
        b.waiter_count.fetch_sub(1u, std::memory_order_release);
        pthread_mutex_unlock(&b.mtx);
        return kResultInvalidState;
    }

    if (timeout_ns == 0) {
        b.waiter_count.fetch_sub(1u, std::memory_order_release);
        pthread_mutex_unlock(&b.mtx);
        return kResultTimedOut;
    }

    auto* const wake_cv = PrivateWaitCv(state, PrivateCvKind::Addr);
    ArbBucket::Waiter node{addr, priority, false, b.tail, nullptr, wake_cv};
    node.core = static_cast<uint8_t>(core_id);
    if (b.tail != nullptr) b.tail->next = &node;
    else b.head = &node;
    b.tail = &node;

    if (timeout_ns < 0 && PollQueuedGrant(b.mtx, core_id, node.polling, node.woken)) {
        node.stamp.Finish(static_cast<uint8_t>(priority));
        return kResultSuccess;
    }
    return FinishAddressWait(b, node, state, GuestDeadline(timeout_ns), timeout_ns);
}

uint64_t Microkernel::FinishAddressWait(ArbBucket& b, ArbBucket::Waiter& node,
                                        const cpu::CpuState& state, uint64_t deadline, int64_t timeout_ns) {
    auto* const cv = node.wake_cv ? node.wake_cv : &b.cv;
    const auto priority = node.priority;
    const auto core_id = state.core_id;
    bool timed_out = false;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        if (node.woken) {
            break;
        }
        if (Pausing()) {
            Park(state, WaitSite::Address, deadline, &b.mtx, &node.woken, nullptr, &node);
            continue;
        }
        if (timeout_ns < 0) {
            MARIACHII_COND_WAIT(cv, &b.mtx, "SvcWaitForAddress");
            continue;
        }
        const uint64_t now_ns = ipc_.GuestNowNs();
        if (now_ns >= deadline) {
            timed_out = true;
            break;
        }
        const uint64_t rem_ns = HostDuration(deadline - now_ns);
        constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
        constexpr uint64_t kSpinWindowNs = 220'000ull;
        const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(core_id));
        if (can_spin && rem_ns <= kSpinWindowNs) {
            pthread_mutex_unlock(&b.mtx);
            while (!node.woken.load(std::memory_order_acquire) &&
                   !stop_requested_.load(std::memory_order_acquire) &&
                   CanSpinOnCore(core_id) &&
                   ipc_.GuestNowNs() < deadline) {
                _mm_pause();
            }
            pthread_mutex_lock(&b.mtx);
            continue;
        }
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        uint64_t wait_ns = rem_ns;
        if (can_spin && wait_ns > kSpinWindowNs) {
            wait_ns -= 180'000ull;
        }
        if (wait_ns > 500'000'000ull) wait_ns = 500'000'000ull;
        ts.tv_sec += static_cast<time_t>(wait_ns / 1'000'000'000ull);
        ts.tv_nsec += static_cast<long>(wait_ns % 1'000'000'000ull);
        if (ts.tv_nsec >= 1000000000) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000; }
        MARIACHII_COND_TIMEDWAIT(cv, &b.mtx, &ts, "SvcWaitForAddressTimed");
    }
    if (!node.woken) DetachWaiter(b, node);
    pthread_mutex_unlock(&b.mtx);
    node.stamp.Finish(static_cast<uint8_t>(priority));
    return timed_out ? kResultTimedOut : kResultSuccess;
}

uint64_t Microkernel::SvcSignalToAddress(uint64_t addr, uint32_t sig_type, int32_t value,
                                         int32_t count, uint32_t core_id) {
    core_stats_[core_id & 7u].signal_addr.fetch_add(1, std::memory_order_relaxed);
    if ((addr & 3ull) != 0ull || addr == 0ull || addr + 3ull >= memory::kFastmemSize) {
        return kResultInvalidAddress;
    }
    if (sig_type > kSigSignalAndModifyByWaitingCountIfEqual) {
        return kResultInvalidEnumValue;
    }
    auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
    ArbBucket& b = BucketFor(addr);

    if (sig_type == kSigSignal) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (b.waiter_count.load(std::memory_order_relaxed) == 0u) {
            core_stats_[core_id & 7u].signal_fast_empty.fetch_add(1, std::memory_order_relaxed);
            return kResultSuccess;
        }
    }

    pthread_mutex_lock(&b.mtx);
    int32_t waiting = 0;
    ArbBucket::Waiter* first = nullptr;
    for (ArbBucket::Waiter* w = b.head; w != nullptr; w = w->next) {
        if (w->addr == addr) {
            if (!first || (count > 0 && w->priority < first->priority)) first = w;
            ++waiting;
        }
    }

    if (sig_type == kSigSignalAndIncrementIfEqual) {
        int32_t expected = value;
        if (!word->compare_exchange_strong(expected, value + 1, std::memory_order_acq_rel)) {
            pthread_mutex_unlock(&b.mtx);
            return kResultInvalidState;
        }
    } else if (sig_type == kSigSignalAndModifyByWaitingCountIfEqual) {
        int32_t expected = value;
        int32_t new_value = value;
        if (count <= 0) {
            new_value = (waiting > 0) ? (value - 2) : (value + 1);
        } else {
            if (waiting == 0) new_value = value + 1;
            else if (waiting <= count) new_value = value - 1;
            else new_value = value;
        }
        if (new_value != value) {
            if (!word->compare_exchange_strong(expected, new_value, std::memory_order_acq_rel)) {
                pthread_mutex_unlock(&b.mtx);
                return kResultInvalidState;
            }
        } else if (word->load(std::memory_order_acquire) != value) {
            pthread_mutex_unlock(&b.mtx);
            return kResultInvalidState;
        }
    }

    if (waiting == 0) {
        pthread_mutex_unlock(&b.mtx);
        core_stats_[core_id & 7u].signal_fast_empty.fetch_add(1, std::memory_order_relaxed);
        return kResultSuccess;
    }

    bool shared = false;
    uint32_t notify = 0;
    auto wake = [&](ArbBucket::Waiter& w) {
        DetachWaiter(b, w);
        w.stamp.Start();
        if (!w.polling) {
            notify |= WakeTarget(w.core, w.priority);
            if (w.wake_cv) pthread_cond_signal(w.wake_cv);
            else shared = true;
        }
        w.woken.store(true, std::memory_order_release); // final access
    };
    if (waiting == 1) {
        wake(*first);
    } else if (count <= 0 || count >= waiting) {
        for (auto* w = b.head; w;) {
            auto* next = w->next;
            if (w->addr == addr) wake(*w);
            w = next;
        }
    } else {
        // Reuse the priority/FIFO winner found while counting the waiters.
        wake(*first);
        for (int32_t woke = 1; woke < count; ++woke) {
            ArbBucket::Waiter* best = nullptr;
            for (auto* w = b.head; w; w = w->next) {
                if (w->addr == addr && (!best || w->priority < best->priority))
                    best = w;
            }
            if (!best) break;
            wake(*best);
        }
    }
    if (shared) pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mtx);
    NotifyReadyHosts(notify);
    return kResultSuccess;
}


void Microkernel::SignalProcessWideKeyImpl(uint64_t cv_addr, int32_t count) {
    auto* cv_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + cv_addr);
    CvBucket& cb = CvBucketFor(cv_addr);
    pthread_mutex_lock(&cb.mtx);
    bool shared = false;
    auto wake = [&](CvWaiter& w) {
        __atomic_store_n(&w.signaled, true, __ATOMIC_RELEASE);
        if (w.wake_cv) pthread_cond_signal(w.wake_cv);
        else shared = true;
    };
    // The condition mutex pins every selected node until this signal returns.
    // Select in priority/FIFO order for partial signals, visit each node once
    // for wake-all. Never wake a private waiter on a different guest key.
    bool any_left = false;
    for (;;) {
        CvWaiter* best = nullptr;
        any_left = false;
        for (CvWaiter* w = cb.head; w != nullptr; w = w->next) {
            if (w->cv_addr != cv_addr || w->signaled) continue;
            if (count <= 0) {
                wake(*w);
                continue;
            }
            if (best) any_left = true;
            if (!best || w->priority < best->priority) best = w;
        }
        if (!best) break;
        wake(*best);
        if (!any_left || --count == 0) break;
    }
    if (!any_left) cv_word->store(0u, std::memory_order_release);
    if (shared) pthread_cond_broadcast(&cb.cv);
    pthread_mutex_unlock(&cb.mtx);
}

void Microkernel::BoostMutexOwner(uint32_t owner_h, int32_t waiter_prio) {
    const int32_t wp = (waiter_prio < 0) ? 0 : ((waiter_prio > 63) ? 63 : waiter_prio);
    uint32_t cur_h = owner_h & 0x3FFFFFFFu;
    for (uint32_t depth = 0u; depth < 8u && cur_h != 0u; ++depth) {
        const int oslot = DecodeThreadHandle(cur_h);
        int32_t* inh_ptr = nullptr;
        int32_t base_prio = 64;
        uint64_t omask = 0;
        uint32_t next_h = 0u;
        if (oslot >= 0) {
            inh_ptr = &guest_threads_[oslot].inherited_prio;
            base_prio = __atomic_load_n(&guest_threads_[oslot].priority, __ATOMIC_ACQUIRE);
            omask = __atomic_load_n(&guest_threads_[oslot].core_mask, __ATOMIC_ACQUIRE);
            next_h = __atomic_load_n(&guest_threads_[oslot].waiting_mutex_owner, __ATOMIC_ACQUIRE);
        } else if (cur_h == 0x28001u || cur_h == 1u) {
            inh_ptr = &main_thread_inherited_prio_;
            base_prio = main_thread_prio_;
            omask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            next_h = __atomic_load_n(&main_waiting_mutex_owner_, __ATOMIC_ACQUIRE);
        } else {
            break;
        }
        if (wp < base_prio) {
            int32_t cur = __atomic_load_n(inh_ptr, __ATOMIC_ACQUIRE);
            bool boosted = false;
            while (wp < cur) {
                if (__atomic_compare_exchange_n(inh_ptr, &cur, wp, false, __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)) {
                    boosted = true;
                    break;
                }
            }
            if (boosted) {
                WakeCoresInMask(omask);
            }
        }
        next_h &= 0x3FFFFFFFu;
        if (next_h == 0u || next_h == cur_h) break;
        cur_h = next_h;
    }
}

void Microkernel::ClearInheritedPriority(const cpu::CpuState* caller_state) {
    if (caller_state == nullptr) return;
    if (caller_state->tpidrro_el0 >= kThreadTlsBaseVa &&
        caller_state->tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((caller_state->tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used &&
            __atomic_load_n(&guest_threads_[idx].inherited_prio, __ATOMIC_RELAXED) != 64) {
            __atomic_store_n(&guest_threads_[idx].inherited_prio, 64, __ATOMIC_RELEASE);
        }
    } else if (__atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_RELAXED) != 64) {
        __atomic_store_n(&main_thread_inherited_prio_, 64, __ATOMIC_RELEASE);
    }
}

// A blocked guest has already left LockCore. Each wait class uses its own private
// condvar (never shared with CoreSched's cs.mtx or across Mutex/Addr buckets) so
// FreeBSD libthr umtx never binds one pthread_cond_t to distinct mutexes concurrently.
// Pin the route at enqueue so live configuration changes cannot strand a waiter.
// Non-guest/main callers (tpidrro_el0 < kThreadTlsBaseVa) return nullptr and wait on
// the bucket's own mutex-bound condvar (main_mutex_cv_/main_addr_cv_ are never shared
// across unrelated callers with tpidrro_el0 == 0).
pthread_cond_t* Microkernel::PrivateWaitCv(const cpu::CpuState& state, PrivateCvKind kind) {
    if (HOT_PARAM(arb_direct_wake) && state.tpidrro_el0 >= kThreadTlsBaseVa) {
        const uint64_t slot = (state.tpidrro_el0 - kThreadTlsBaseVa) >> 12;
        if (slot < kMaxGuestThreads && &guest_threads_[slot].handle.state == &state) {
            if (kind == PrivateCvKind::Condition) return &guest_threads_[slot].condition_cv;
            return (kind == PrivateCvKind::Mutex) ? &guest_threads_[slot].mutex_cv
                                                  : &guest_threads_[slot].addr_cv;
        }
    }
    return nullptr;
}

uint64_t Microkernel::AcquireGuestMutex(uint64_t addr, uint32_t tag, const cpu::CpuState& state,
                                        uint32_t expected_owner) {
    auto* word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + addr);
    // A condition-variable wake reacquires the mutex. ArbitrateLock only
    // waits on the exact owner userspace observed, including the wait bit.
    const bool reacquire = expected_owner == UINT32_MAX;
    const uint32_t self = tag & 0x3fffffffu;
    MtxBucket& mb = MtxBucketFor(addr);
    if (reacquire && mb.waiter_count.load(std::memory_order_acquire) == 0u) {
        uint32_t free = 0;
        if (word->compare_exchange_strong(free, tag, std::memory_order_acq_rel)) return kResultSuccess;
    } else if (!reacquire && ((expected_owner & 0x3fffffffu) == 0u ||
                              word->load(std::memory_order_acquire) != (expected_owner | 0x40000000u))) {
        return kResultSuccess;
    }
    pthread_mutex_lock(&mb.mtx);
    uint32_t cur = word->load(std::memory_order_acquire);
    for (;;) {
        if (!reacquire && ((expected_owner & 0x3fffffffu) == 0u ||
                           cur != (expected_owner | 0x40000000u))) {
            pthread_mutex_unlock(&mb.mtx);
            return kResultSuccess;
        }
        // Match Horizon KConditionVariable::WaitForAddress: if the observed owner handle
        // is invalid or closed, return ResultInvalidHandle instead of waiting forever.
        if (!reacquire) {
            const uint32_t owner_h = expected_owner & 0x3fffffffu;
            const bool is_main_h = (owner_h == 0x28001u || owner_h == 1u);
            const bool is_pseudo_h = (expected_owner == 0xFFFF8000u || expected_owner == 0xFFFF8001u);
            if (!is_main_h && !is_pseudo_h && owner_h != self) {
                const bool owner_valid = IsThreadHandle(owner_h) &&
                                         ((owner_h & 0xFFu) < kMaxGuestThreads) &&
                                         __atomic_load_n(&guest_threads_[owner_h & 0xFFu].open_handle, __ATOMIC_ACQUIRE) == owner_h;
                if (!owner_valid) {
                    pthread_mutex_unlock(&mb.mtx);
                    return kResultInvalidHandle;
                }
            }
        }
        if ((cur & 0x3fffffffu) == 0u) {
            // Preserve kHasWaiters (0x40000000u) whenever any waiter for addr exists
            // in mb.head so reacquiring over *word == 0 or 0x40000000u cannot strand waiters.
            bool has_waiters = false;
            int32_t inherited = 64;
            for (auto* w = mb.head; w != nullptr; w = w->next) {
                if (w->addr != addr) continue;
                has_waiters = true;
                inherited = std::min(inherited, CurrentThreadPriority(*w->state));
            }
            const uint32_t desired = tag | (has_waiters ? 0x40000000u : 0u);
            if (!word->compare_exchange_strong(cur, desired, std::memory_order_acq_rel)) continue;
            if (has_waiters) {
                const uint32_t owner_tag = tag & 0x3fffffffu;
                for (auto* w = mb.head; w != nullptr; w = w->next) {
                    if (w->addr != addr) continue;
                    if (w->waiting_owner) __atomic_store_n(w->waiting_owner, owner_tag, __ATOMIC_RELEASE);
                }
                if (inherited < 64) BoostMutexOwner(owner_tag, inherited);
            }
            pthread_mutex_unlock(&mb.mtx);
            return kResultSuccess;
        }
        if ((cur & 0x40000000u) != 0u ||
            word->compare_exchange_strong(cur, cur | 0x40000000u, std::memory_order_acq_rel)) break;
    }

    const uint32_t owner = cur & 0x3fffffffu;
    uint32_t* waiting_owner = nullptr;
    const int slot = DecodeThreadHandle(self);
    if (slot >= 0) waiting_owner = &guest_threads_[slot].waiting_mutex_owner;
    else if (self == 0x28001u || self == 1u) waiting_owner = &main_waiting_mutex_owner_;
    if (waiting_owner) __atomic_store_n(waiting_owner, owner, __ATOMIC_RELEASE);
    MtxWaiter node{addr, mb.tail, nullptr, &state, PrivateWaitCv(state, PrivateCvKind::Mutex),
                   waiting_owner, tag};
    if (mb.tail) mb.tail->next = &node;
    else mb.head = &node;
    mb.tail = &node;
    mb.waiter_count.fetch_add(1u, std::memory_order_release);
    const int32_t priority = CurrentThreadPriority(state);
    if (owner != self) BoostMutexOwner(owner, priority);
    if (PollQueuedGrant(mb.mtx, state.core_id, node.polling, node.granted)) {
        node.stamp.Finish(static_cast<uint8_t>(priority));
        return kResultSuccess;
    }
    return FinishMutexWait(mb, node, state, priority);
}

uint64_t Microkernel::FinishMutexWait(MtxBucket& mb, MtxWaiter& node, const cpu::CpuState& state,
                                      int32_t priority) {
    auto* const waiting_owner = node.waiting_owner;
    while (!node.granted && !stop_requested_.load(std::memory_order_acquire)) {
        if (Pausing()) {
            Park(state, WaitSite::Mutex, 0, &mb.mtx, &node.granted, nullptr, &node);
            continue;
        }
        MARIACHII_COND_WAIT(node.wake_cv ? node.wake_cv : &mb.cv, &mb.mtx, "AcquireGuestMutex");
    }
    if (!node.granted) {
        if (waiting_owner) __atomic_store_n(waiting_owner, 0u, __ATOMIC_RELEASE);
        DetachWaiter(mb, node);
    }
    pthread_mutex_unlock(&mb.mtx);
    node.stamp.Finish(static_cast<uint8_t>(priority));
    return kResultSuccess;
}

void Microkernel::ReleaseGuestMutex(uint64_t addr, const cpu::CpuState* caller_state) {
    auto* word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + addr);
    MtxBucket& mb = MtxBucketFor(addr);
    pthread_mutex_lock(&mb.mtx);
    // Choose by effective guest priority, FIFO on ties.
    MtxWaiter* next = nullptr;
    int32_t best = 65;
    for (auto* w = mb.head; w; w = w->next) {
        if (w->addr != addr) continue;
        const int32_t priority = CurrentThreadPriority(*w->state);
        if (!next || priority < best) {
            next = w;
            best = priority;
        }
    }
    ClearInheritedPriority(caller_state);
    uint32_t notify = 0;
    if (!next) {
        word->store(0u, std::memory_order_seq_cst);
    } else {
        const uint32_t owner = next->tag & 0x3fffffffu;
        DetachWaiter(mb, *next);
        if (next->waiting_owner) __atomic_store_n(next->waiting_owner, 0u, __ATOMIC_RELEASE);
        int32_t inherited = 64;
        bool more = false;
        for (auto* w = mb.head; w; w = w->next) {
            if (w->addr != addr) continue;
            more = true;
            if (w->waiting_owner) __atomic_store_n(w->waiting_owner, owner, __ATOMIC_RELEASE);
            inherited = std::min(inherited, CurrentThreadPriority(*w->state));
        }
        if (inherited < 64) BoostMutexOwner(owner, inherited);
        // Publish the successor directly. A transient zero lets a newcomer
        // bypass the sleeping owner and breaks priority inheritance.
        word->store(next->tag | (more ? 0x40000000u : 0u), std::memory_order_seq_cst);
        next->stamp.Start();
        if (!next->polling) {
            notify = WakeTarget(next->state->core_id, best);
            if (next->wake_cv) pthread_cond_signal(next->wake_cv);
            else pthread_cond_broadcast(&mb.cv);
        }
        next->granted.store(true, std::memory_order_release); // final access
    }
    pthread_mutex_unlock(&mb.mtx);
    NotifyReadyHosts(notify);
}


} // namespace mariachii::kernel

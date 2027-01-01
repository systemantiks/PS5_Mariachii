// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/microkernel.h"
#include "kernel/clock_domains.h"

#include <algorithm>

namespace mariachii::kernel {
uint64_t Microkernel::GuestDeadline(int64_t ns) const {
    return ComputeGuestDeadlineNs(ipc_.GuestNowNs(), ns);
}

uint64_t Microkernel::HostDuration(uint64_t ns) const {
    return ScaleGuestDurationToHostNs(ns, GuestRate());
}

// A native waiter's stack stays valid until it leaves this barrier. Keep the
// guest waiter queued while releasing its host mutex. A late handoff from an
// in-flight SVC is then observed exactly once after the mutex is reacquired.
void Microkernel::Park(const cpu::CpuState& state, WaitSite site, uint64_t deadline, pthread_mutex_t* held,
                       const std::atomic<bool>* grant, const bool* signal, const void* waiter) {
    if (held) pthread_mutex_unlock(held);
    const auto idx = (state.tpidrro_el0 - kThreadTlsBaseVa) >> 12;
    const auto slot =
        idx < kMaxGuestThreads && &guest_threads_[idx].handle.state == &state ? idx : kMaxGuestThreads;
    pthread_mutex_lock(&pause_mtx_);
    auto& record = parked_[slot];
    record = {&state, site, deadline, grant, signal, waiter};
    while (Pausing() && !StopRequested()) pthread_cond_wait(&pause_cv_, &pause_mtx_);
    record = {};
    pthread_mutex_unlock(&pause_mtx_);
    if (held) pthread_mutex_lock(held);
}

void Microkernel::ParkDispatcher(cpu::CpuState& state) {
    if (Pausing()) Park(state, WaitSite::Ready);
    if (__builtin_expect(any_activity_paused_.load(std::memory_order_acquire) != 0u, 0)) {
        WaitWhileActivityPaused(ThreadSlotForState(state));
    }
}

bool Microkernel::NotifyPause() {
    // A busy producer may itself need the next display tick. Wake every
    // available waiter now and retry incomplete notifications next tick.
    bool complete = ipc_.TryNotifyBsdPause();
    auto acquire = [&](pthread_mutex_t& mutex) {
        if (pthread_mutex_trylock(&mutex) == 0) return true;
        complete = false;
        return false;
    };
    if (acquire(event_mtx_)) {
        pthread_cond_broadcast(&event_cv_);
        pthread_mutex_unlock(&event_mtx_);
    }
    auto wake = [&](auto& bucket) {
        if (!bucket.waiter_count.load(std::memory_order_acquire)) return;
        if (!acquire(bucket.mtx)) return;
        for (auto* w = bucket.head; w; w = w->next)
            if (w->wake_cv) pthread_cond_signal(w->wake_cv);
        pthread_cond_broadcast(&bucket.cv);
        pthread_mutex_unlock(&bucket.mtx);
    };
    if (buckets_)
        for (size_t i = 0; i < kArbBuckets; ++i) wake(buckets_[i]);
    for (auto& mb : mtx_buckets_) wake(mb);
    for (auto& cb : cv_buckets_) {
        if (!acquire(cb.mtx)) continue;
        if (cb.head) pthread_cond_broadcast(&cb.cv);
        pthread_mutex_unlock(&cb.mtx);
    }
    return complete;
}

bool Microkernel::TryFreeze(cpu::CpuState& main) {
    if (!Pausing() || StopRequested()) return false;
    if (Frozen()) return true;
    if (!pause_announced_) pause_announced_ = NotifyPause();
    // Sleeping threads have no core. They acknowledge separately from the
    // dispatcher, so six quiet cores alone can never authorize a snapshot.
    bool ready = pause_announced_;
    for (unsigned c = 0; c < 6; ++c) {
        auto& core = core_sched_[c];
        if (pthread_mutex_trylock(&core.mtx)) {
            ready = false;
            continue;
        }
        if (!core.is_idle.load(std::memory_order_acquire)) SetCorePreemptLocked(c, true);
        pthread_mutex_unlock(&core.mtx);
    }
    if (!ready || pthread_mutex_trylock(&thread_mtx_)) return false;
    if (pthread_mutex_trylock(&pause_mtx_)) {
        pthread_mutex_unlock(&thread_mtx_);
        return false;
    }
    ready = parked_[kMaxGuestThreads].state == &main && Pausing() && !StopRequested();
    for (size_t i = 0; ready && i < kMaxGuestThreads; ++i) {
        const auto& t = guest_threads_[i];
        if (t.used && t.started && !__atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE))
            ready = parked_[i].state == &t.handle.state;
    }
    if (ready) {
        if (jit_) jit_->FreezeCounter();
        frozen_.store(true, std::memory_order_release);
    }
    pthread_mutex_unlock(&pause_mtx_);
    pthread_mutex_unlock(&thread_mtx_);
    return ready;
}

bool Microkernel::FrozenInBsdWait() {
    if (!Frozen()) return false;
    pthread_mutex_lock(&pause_mtx_);
    const bool waiting = std::any_of(std::begin(parked_), std::end(parked_), [](const ParkRecord& p) {
        return p.state && p.site == WaitSite::Bsd;
    });
    pthread_mutex_unlock(&pause_mtx_);
    return waiting;
}

bool Microkernel::TryAbortPause() {
    if (StopRequested() || !Pausing()) return true;
    if (pthread_mutex_trylock(&pause_mtx_)) return false;
    // Do not change input, restart audio or wake parked guests unless the
    // handoff can finish in this tick. Shutdown always owns the final wake.
    const bool done = StopRequested() || !Pausing() || ipc_.TryReleaseQuickCapture();
    if (done && Pausing() && !StopRequested()) {
        const unsigned rate = GuestRate();
        (void)ipc_.TrySetPlayback(rate);
        ResumeGuestLocked(rate);
    }
    pthread_mutex_unlock(&pause_mtx_);
    return done;
}

void Microkernel::ResumeGuest(unsigned speed) {
    pthread_mutex_lock(&pause_mtx_);
    ResumeGuestLocked(speed);
    pthread_mutex_unlock(&pause_mtx_);
}

void Microkernel::ResumeGuestLocked(unsigned speed) {
    if (Frozen()) {
        speed = std::clamp(speed, 1u, 16u);
        guest_rate_.store(speed, std::memory_order_release);
        if (jit_) {
            jit_->ResumeCounter(jit_->CurrentGuestTick(), speed);
            // Every record points at a dispatcher-owned, writable CpuState.
            for (const auto& p : parked_)
                if (p.state) jit_->SyncCounter(*const_cast<cpu::CpuState*>(p.state));
        }
        frozen_.store(false, std::memory_order_release);
    }
    pause_announced_ = false;
    pause_requested_.store(false, std::memory_order_release);
    pthread_cond_broadcast(&pause_cv_);
}

bool Microkernel::FreezeQuiescentAtBoot(cpu::CpuState& main) {
    if (StopRequested()) return false;
    pthread_mutex_lock(&thread_mtx_);
    pthread_mutex_lock(&pause_mtx_);
    for (size_t i = 0; i < kMaxGuestThreads; ++i) {
        const auto& t = guest_threads_[i];
        if (t.used && t.started && !__atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) {
            pthread_mutex_unlock(&pause_mtx_);
            pthread_mutex_unlock(&thread_mtx_);
            return false;
        }
    }
    pause_requested_.store(true, std::memory_order_release);
    parked_[kMaxGuestThreads] = {&main, WaitSite::Ready, 0, nullptr, nullptr, nullptr};
    if (jit_) jit_->FreezeCounter();
    frozen_.store(true, std::memory_order_release);
    pthread_mutex_unlock(&pause_mtx_);
    pthread_mutex_unlock(&thread_mtx_);
    return true;
}

void Microkernel::UnfreezeQuiescentAtBoot() {
    pthread_mutex_lock(&pause_mtx_);
    parked_[kMaxGuestThreads] = {};
    if (Frozen()) {
        if (jit_) jit_->ResumeCounter(jit_->CurrentGuestTick(), GuestRate());
        frozen_.store(false, std::memory_order_release);
    }
    pause_announced_ = false;
    pause_requested_.store(false, std::memory_order_release);
    pthread_cond_broadcast(&pause_cv_);
    pthread_mutex_unlock(&pause_mtx_);
}

// All wait queues have been reconstructed before any restored guest runs.
// Resume after the side effect that admitted this waiter (decrementing the
// address or releasing a condition mutex), never by re-executing that SVC.
void Microkernel::ContinueLoadedWait(cpu::CpuState& state) {
    if (!loaded_waits_) return;
    pthread_mutex_lock(&pause_mtx_);
    while (installing_state_ && !StopRequested()) pthread_cond_wait(&pause_cv_, &pause_mtx_);
    pthread_mutex_unlock(&pause_mtx_);
    if (StopRequested()) return;

    const auto idx = (state.tpidrro_el0 - kThreadTlsBaseVa) >> 12;
    const auto slot =
        idx < kMaxGuestThreads && &guest_threads_[idx].handle.state == &state ? idx : kMaxGuestThreads;
    auto& w = loaded_waits_[slot];
    const auto site = w.site;
    w.site = WaitSite::Ready;
    if (site == WaitSite::Ready) return;
    const auto now = ipc_.GuestNowNs();
    const int64_t left = w.deadline == uint64_t(INT64_MAX) ? -1 : int64_t(w.deadline > now ? w.deadline - now : 0);
    switch (site) {
    case WaitSite::Ready:
        return;
    case WaitSite::Bsd:
        // The native IPC stack is gone, but the handler had not yet replied:
        // the request in the message buffer and x0..x2 are as the guest sent
        // them. Send it again and let its wait take the saved deadline and wake.
        w.bsd_resume = true;
        HandleSvc(state);
        w.bsd_resume = false;
        return;
    case WaitSite::Address: {
        if (w.released) {
            state.x[0] = 0;
            return;
        }
        auto& b = BucketFor(w.address.addr);
        pthread_mutex_lock(&b.mtx);
        state.x[0] = FinishAddressWait(b, w.address, state, w.deadline, left);
        return;
    }
    case WaitSite::Mutex: {
        if (w.released) {
            state.x[0] = 0;
            return;
        }
        auto& b = MtxBucketFor(w.mutex.addr);
        pthread_mutex_lock(&b.mtx);
        state.x[0] = FinishMutexWait(b, w.mutex, state, CurrentThreadPriority(state));
        return;
    }
    case WaitSite::Condition: {
        auto& b = CvBucketFor(w.condition.cv_addr);
        pthread_mutex_lock(&b.mtx);
        // Even an expired queued waiter must unlink, and a late signal wins.
        FinishConditionWait(b, w.condition, state, w.deadline, left == 0 ? 1 : left);
        return;
    }
    case WaitSite::Sleep:
        state.x[0] = left < 0 ? uint64_t(INT64_MAX) : uint64_t(left);
        if (left) HandleSvc(state);
        return;
    case WaitSite::Sync: {
        const auto original = state.x[3];
        state.x[3] = uint64_t(left);
        HandleSvc(state);
        state.x[3] = original;
        return;
    }
    }
}

// The saved deadline is never later than one computed now: guest time resumed
// from the snapshot, which was taken after the request was first sent.
void Microkernel::TakeLoadedBsdWait(const cpu::CpuState& state, uint64_t& deadline, IpcHle::BsdWaitStart& start) {
    if (!loaded_waits_) return;
    const auto idx = (state.tpidrro_el0 - kThreadTlsBaseVa) >> 12;
    const auto slot =
        idx < kMaxGuestThreads && &guest_threads_[idx].handle.state == &state ? idx : kMaxGuestThreads;
    auto& w = loaded_waits_[slot];
    if (!w.bsd_resume) return;
    w.bsd_resume = false;
    deadline = std::min(deadline, w.deadline);
    start = w.bsd;
}
} // namespace mariachii::kernel

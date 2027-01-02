// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/process.h"

#include "cpu/a64_fp_exact.h"
#include "kernel/microkernel.h"

#include <algorithm>
#include <array>
#include <numeric>

namespace mariachii::state {
using K = kernel::Microkernel;
namespace {
template <class W> uint32_t Rank(const W* w) {
    uint32_t rank = 0;
    while (w && w->prev && rank <= K::kMaxGuestThreads) {
        ++rank;
        w = w->prev;
    }
    return rank;
}
template <class B, class N> void Enqueue(B& b, N& n) {
    n.prev = b.tail;
    if (b.tail)
        b.tail->next = &n;
    else
        b.head = &n;
    b.tail = &n;
}
bool ValidAddress(uint64_t addr) { return addr && addr <= memory::kFastmemSize - 4 && !(addr & 3u); }
} // namespace

bool Process::Thread(Archive& a, K& k, cpu::CpuState& st, size_t id) {
    using Site = K::WaitSite;
    const auto& parked = k.parked_[id];
    if (a.Reading())
        k.jit_->InitState(st, 0, 0, 0);
    else if (!a.Require(parked.state == &st, "A thread is still running"))
        return false;
    if (!a(st.x, st.sp, st.pc, st.nzcv, st.svc_num, st.core_id, st.tpidr_el0, st.tpidrro_el0, st.v,
           st.fpcr, st.fpsr, st.guest_mxcsr) ||
        !a.Require(st.core_id < 6 && ValidAddress(st.pc) && st.sp <= memory::kFastmemSize &&
                   st.tpidrro_el0 < memory::kFastmemSize &&
                   (id == K::kMaxGuestThreads || st.tpidrro_el0 == K::kThreadTlsBaseVa + id * 4096)))
        return false;
    if (a.Reading()) {
        st.fpcr &= cpu::fp_exact::kFpcrWriteMask;
        st.fpsr &= cpu::fp_exact::kFpsrWriteMask;
        st.guest_mxcsr = cpu::fp_exact::FpcrToMxcsr(st.fpcr) | cpu::fp_exact::kMxcsrMaskAll;
        st.excl_addr = 0;
        st.excl_val = 0;
        st.excl_val_hi = 0;
        st.excl_valid = 0;
        st.jit_flags = 0;
    }
    auto site = parked.site;
    auto deadline = parked.deadline;
    uint32_t order = 0, tag = 0;
    int32_t priority = 0;
    uint64_t addr = 0;
    bool released = false;
    if (!a.Reading()) {
        released = (parked.granted && parked.granted->load(std::memory_order_acquire)) ||
                   (parked.signaled && *parked.signaled);
        if (site == Site::Mutex) {
            auto& n = *static_cast<const K::MtxWaiter*>(parked.waiter);
            addr = n.addr;
            tag = n.tag;
            if (!released) order = Rank(&n);
        } else if (site == Site::Address) {
            auto& n = *static_cast<const K::ArbBucket::Waiter*>(parked.waiter);
            addr = n.addr;
            priority = n.priority;
            if (!released) order = Rank(&n);
        } else if (site == Site::Condition) {
            auto& n = *static_cast<const K::CvWaiter*>(parked.waiter);
            addr = n.cv_addr;
            priority = n.priority;
            order = Rank(&n);
        } else if (site == Site::Bsd) {
            // The request itself is still unanswered in guest memory. Record
            // only a write or close that its parked waiter has not yet seen.
            tag = k.ipc_.BsdWakeSince(*static_cast<const kernel::IpcHle::BsdWaitStart*>(parked.waiter));
            released = tag != 0;
        }
    }
    if (!a(site, deadline, released, order, addr, tag, priority) ||
        !a.Require(site >= Site::Ready && site <= Site::Bsd && order <= K::kMaxGuestThreads && priority >= 0 &&
                   priority < 64 && deadline <= INT64_MAX))
        return false;
    if (!a.Reading()) return true;
    auto& pending = k.loaded_waits_[id];
    pending.site = site;
    pending.deadline = deadline;
    pending.released = released;
    pending.order = order;
    switch (site) {
    case Site::Sync:
        return a.Require(st.svc_num == kernel::kSvcWaitSynchronization && st.x[2] <= 64 &&
                         (!st.x[2] || st.x[1] <= memory::kFastmemSize - st.x[2] * 4));
    case Site::Sleep:
        return a.Require(st.svc_num == kernel::kSvcSleepThread);
    case Site::Address:
        pending.address.addr = addr;
        pending.address.priority = priority;
        pending.address.core = uint8_t(st.core_id);
        return a.Require(st.svc_num == kernel::kSvcWaitForAddress && ValidAddress(addr) && addr == st.x[0]);
    case Site::Condition:
        pending.condition.cv_addr = addr;
        pending.condition.priority = priority;
        pending.condition.signaled = released;
        return a.Require(st.svc_num == kernel::kSvcWaitProcessWideKeyAtomic && ValidAddress(addr) &&
                         addr == st.x[1] && ValidAddress(st.x[0]));
    case Site::Mutex:
        pending.mutex.addr = addr;
        pending.mutex.tag = tag;
        return a.Require(ValidAddress(addr) && tag == uint32_t(st.x[2]) &&
                         ((st.svc_num == kernel::kSvcArbitrateLock && addr == st.x[1]) ||
                          (st.svc_num == kernel::kSvcWaitProcessWideKeyAtomic && addr == st.x[0])));
    case Site::Bsd:
        pending.bsd_wake = tag;
        return a.Require((st.svc_num == kernel::kSvcSendSyncRequest ||
                          st.svc_num == kernel::kSvcSendSyncRequestWithUserBuffer) &&
                         tag <= (kernel::IpcHle::kBsdWakeWrite | kernel::IpcHle::kBsdWakeClose) &&
                         released == (tag != 0) && !order && !addr && !priority);
    default:
        return true;
    }
}

bool Process::Transfer(Archive& a, K& k, cpu::CpuState& main) {
    bool can_load = true;
    if (a.Reading() && k.loaded_waits_) {
        for (size_t i = 0; i <= K::kMaxGuestThreads; ++i) {
            if (k.loaded_waits_[i].site != K::WaitSite::Ready) {
                can_load = false;
                break;
            }
        }
    }
    if (!a.Require(k.jit_ && k.buckets_ && (a.Reading() ? can_load : k.Frozen()),
                   a.Reading() ? "Guest wait state is still active" : "Process is not frozen") ||
        !a.Tag(0x31555043))
        return false;
    if (!a.Reading()) a.SetFlags(a.Flags() | kSecCpu);
    auto hz = k.jit_->GuestCounterHz();
    auto pid = k.ProgramId();
    tick_ = k.jit_->CurrentGuestTick();
    bool fpcr_exact = !a.Reading() && k.jit_->IsFpcrExactMode();
    int32_t main_prio = k.main_thread_prio_;
    int32_t main_inh = k.main_thread_inherited_prio_;
    uint32_t main_mtx = k.main_waiting_mutex_owner_;
    int32_t main_core = k.main_thread_ideal_core_;
    uint64_t main_mask = k.main_thread_core_mask_;
    if (!a(hz, pid, tick_, fpcr_exact, main_prio, main_inh, main_mtx, main_core, main_mask) ||
        !a.Require(hz == k.jit_->GuestCounterHz() && pid == k.ProgramId() && main_prio >= 0 &&
                   main_prio <= 63 && main_inh >= 0 && main_inh <= 64 && main_core >= -1 && main_core < 6))
        return false;
    if (a.Reading()) {
        k.main_thread_prio_ = main_prio;
        k.main_thread_inherited_prio_ = main_inh;
        k.main_waiting_mutex_owner_ = main_mtx;
        k.main_thread_ideal_core_ = main_core;
        k.main_thread_core_mask_ = main_mask;
        k.jit_->FreezeCounterAt(tick_);
        if (fpcr_exact) k.jit_->EnableFpcrExactMode();
        k.loaded_waits_.reset();
        k.loaded_waits_ = std::make_unique<K::LoadedWait[]>(K::kMaxGuestThreads + 1);
    }
    for (auto& b : k.sync_cancelled_)
        if (!a(b)) return false;
    for (auto& event : k.event_signaled_)
        if (!a.Atomic(event)) return false;
    if (!Thread(a, k, main, K::kMaxGuestThreads)) return false;
    for (size_t i = 0; i < K::kMaxGuestThreads; ++i) {
        auto& t = k.guest_threads_[i];
        if (!a(t.gen, t.used)) return false;
        if (!t.used) continue;
        auto& h = t.handle;
        if (!a(t.started, t.closed, t.open_handle, t.entry_pc, t.arg0, t.sp, t.tls_va, t.core_id, t.priority,
               t.inherited_prio, t.waiting_mutex_owner, t.core_mask, h.finished, h.core_id, h.exit_reason))
            return false;
        // A restored native thread is joinable only after pthread_create.
        if (a.Reading()) t.joined = t.started;
        if (!a.Require(t.core_id < 6 && t.priority >= 0 && t.priority <= 63 && t.inherited_prio >= 0 &&
                       t.inherited_prio <= 64 && t.tls_va == K::kThreadTlsBaseVa + i * 4096))
            return false;
        if (t.started && !h.finished && !Thread(a, k, h.state, i)) return false;
    }
    loaded_ = a.Reading();
    return a.Good();
}

bool Process::Queue(K& k, cpu::CpuState& main) {
    using Site = K::WaitSite;
    std::array<size_t, K::kMaxGuestThreads + 1> ids{};
    std::iota(ids.begin(), ids.end(), size_t(0));
    std::sort(ids.begin(), ids.end(),
              [&](size_t l, size_t r) { return k.loaded_waits_[l].order < k.loaded_waits_[r].order; });
    for (size_t i : ids) {
        auto& item = k.loaded_waits_[i];
        auto& state = i == K::kMaxGuestThreads ? main : k.guest_threads_[i].handle.state;
        if (item.site == Site::Address && !item.released) {
            auto& b = k.BucketFor(item.address.addr);
            if (item.order != b.waiter_count.load()) return false;
            item.address.wake_cv = k.PrivateWaitCv(state, K::PrivateCvKind::Addr);
            Enqueue(b, item.address);
            ++b.waiter_count;
        } else if (item.site == Site::Mutex && !item.released) {
            auto& b = k.MtxBucketFor(item.mutex.addr);
            if (item.order != b.waiter_count.load()) return false;
            item.mutex.state = &state;
            item.mutex.wake_cv = k.PrivateWaitCv(state, K::PrivateCvKind::Mutex);
            item.mutex.waiting_owner =
                i == K::kMaxGuestThreads ? &k.main_waiting_mutex_owner_ : &k.guest_threads_[i].waiting_mutex_owner;
            Enqueue(b, item.mutex);
            ++b.waiter_count;
        } else if (item.site == Site::Condition) {
            auto& b = k.CvBucketFor(item.condition.cv_addr);
            if (item.order != Rank(b.tail) + (b.tail ? 1u : 0u)) return false;
            item.condition.wake_cv = k.PrivateWaitCv(state, K::PrivateCvKind::Condition);
            Enqueue(b, item.condition);
        } else if (item.site == Site::Bsd) {
            // Socket waiters have no queue. Fix their starting point now so
            // that a wake from a thread that restarts first is not lost.
            item.bsd = k.ipc_.RebaseBsdWait(item.bsd_wake);
        }
    }
    return true;
}

bool Process::Prepare(K& k, cpu::CpuState& main) {
    if (!loaded_ || !k.loaded_waits_ || k.StopRequested() || !Queue(k, main)) return false;
    k.installing_state_ = true;
    for (auto& t : k.guest_threads_) {
        if (!t.used || !t.started || t.handle.finished) continue;
        if (!k.StartHostThread(t.handle)) {
            k.RequestStop();
            return false;
        }
        t.joined = false;
    }
    return true;
}

void Process::Start(K& k, cpu::CpuState& main) {
    if (!loaded_ || !k.installing_state_) return;
    pthread_mutex_lock(&k.pause_mtx_);
    k.jit_->ResumeCounter(tick_, 1);
    k.jit_->SyncCounter(main);
    for (auto& t : k.guest_threads_)
        if (t.used && t.started && !t.handle.finished) k.jit_->SyncCounter(t.handle.state);
    k.installing_state_ = false;
    pthread_cond_broadcast(&k.pause_cv_);
    pthread_mutex_unlock(&k.pause_mtx_);
    loaded_ = false;
}
} // namespace mariachii::state

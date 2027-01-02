// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder.h"
#include "kernel/deadline_sched.h"
#include "kernel/microkernel.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace mariachii;

namespace mariachii::gpu {
struct PresentShutdownTest {
    static bool Run() {
        VkContext vk{};
        vk.has_swapchain = true;
        vk.swapchain_image_count = 3;
        vk.QueuePresentKHR = [](VkQueue, const VkPresentInfoKHR*) { return VK_SUCCESS; };
        std::vector<uint8_t> ram(0x100000);
        auto rec = std::make_unique<ParallelRecorder>();
        auto ipc = std::make_unique<kernel::IpcHle>();
        ipc->Init(ram.data(), nullptr, nullptr, rec.get(), nullptr);
        rec->ctx_ = &vk;

        // Hold one present in the pacing hook until shutdown stops the worker.
        struct Gate {
            ParallelRecorder& recorder;
            unsigned paced = 0;
            unsigned completed = 0;
            bool ordered = true;
        } gate{*rec};
        rec->SetPresentPaceHook([](uint64_t tick, void* user) {
            auto& g = *static_cast<Gate*>(user);
            auto& r = g.recorder;
            pthread_mutex_lock(&r.present_mtx_);
            g.ordered &= tick == ++g.paced;
            pthread_cond_broadcast(&r.present_space_cv_);
            while (!r.present_stop_) pthread_cond_wait(&r.present_work_cv_, &r.present_mtx_);
            pthread_mutex_unlock(&r.present_mtx_);
        }, &gate);
        rec->SetPresentDoneHook([](uint64_t seq, uint64_t, double, void* user) {
            auto& g = *static_cast<Gate*>(user);
            g.ordered &= seq == ++g.completed && seq == g.paced;
        }, &gate);
        for (uint32_t i = 0; i < 2; ++i) {
            if (!rec->EnqueueAsyncPresent(i, VK_NULL_HANDLE, i + 1, i + 1, true)) {
                ipc->Shutdown();
                return false;
            }
        }
        pthread_mutex_lock(&rec->present_mtx_);
        while (!gate.paced) pthread_cond_wait(&rec->present_space_cv_, &rec->present_mtx_);
        pthread_mutex_unlock(&rec->present_mtx_);

        ipc->Shutdown();
        const bool drained = !rec->present_thread_running_ &&
                             !rec->present_pace_fn_ && !rec->present_pace_user_ &&
                             !rec->present_done_fn_ && !rec->present_done_user_;
        ipc->Shutdown();
        rec->Shutdown();
        return drained && gate.ordered && gate.completed == 2;
    }
};
} // namespace mariachii::gpu

namespace mariachii::kernel {
struct ConditionWakeTest {
    static bool Run() {
        auto k = std::make_unique<Microkernel>();
        std::atomic<uint32_t> mem[16384]{};
        if (!k->Init(nullptr, reinterpret_cast<uint8_t*>(mem))) return false;
        constexpr uint64_t key = 0x2000, mutex = 0x1000;
        uint64_t other = key + 4;
        auto& bucket = k->CvBucketFor(key);
        while (other < sizeof(mem) && &k->CvBucketFor(other) != &bucket) other += 4;
        if (other >= sizeof(mem)) return false;
        cpu::CpuState main{}, fallback{};
        cpu::CpuState* states[6]{};
        for (unsigned i = 0; i < 6; ++i) {
            main.svc_num = kSvcCreateThread;
            main.x[1] = 0x1000;
            main.x[2] = 0;
            main.x[3] = 0x8000;
            main.x[4] = (i == 1 || i == 2) ? 25 : 38;
            main.x[5] = i;
            if (!k->HandleSvc(main) || main.x[0]) return false;
            const unsigned slot = main.x[1] & 255u;
            auto& gt = k->guest_threads_[slot];
            // A copied state must use the shared route even with matching TLS.
            states[i] = i == 2 ? &fallback : &gt.handle.state;
            states[i]->tpidrro_el0 = Microkernel::kThreadTlsBaseVa + slot * 4096;
            states[i]->core_id = i;
            states[i]->x[2] = main.x[1];
            if (k->PrivateWaitCv(*states[i], Microkernel::PrivateCvKind::Condition) !=
                (i == 2 ? nullptr : &gt.condition_cv)) return false;
        }
        auto wait = [&](unsigned i, uint64_t ns) {
            auto& s = *states[i];
            s.svc_num = kSvcWaitProcessWideKeyAtomic;
            s.x[0] = mutex + 4 * i;
            s.x[1] = i == 5 ? other : key;
            s.x[3] = ns;
            return k->HandleSvc(s);
        };
        mem[mutex / 4] = states[0]->x[2];
        if (!wait(0, 1'000'000) || states[0]->x[0] != 0xea01 || mem[key / 4] != 1 ||
            mem[mutex / 4] != 0 || bucket.head) return false;

        std::atomic<unsigned> done{0};
        std::vector<std::thread> threads;
        auto until = [](auto ready) {
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!ready()) {
                if (std::chrono::steady_clock::now() >= limit) return false;
                std::this_thread::yield();
            }
            return true;
        };
        bool ok = true;
        for (unsigned i = 0; i < 6 && ok; ++i) {
            mem[mutex / 4 + i] = states[i]->x[2];
            threads.emplace_back([&, i] {
                if (wait(i, 5'000'000'000ull) && states[i]->x[0] == 0 &&
                    (i == 5 || mem[mutex / 4 + i] == states[i]->x[2])) done.fetch_or(1u << i);
            });
            // Unlock is published after enqueue, under the condition lock.
            ok = until([&] { return mem[mutex / 4 + i] == 0; });
        }
        auto signal = [&](int count, unsigned expected) {
            k->SignalProcessWideKeyImpl(key, count);
            return until([&] { return done == expected; }) &&
                   mem[key / 4] == (expected == 31 ? 0u : 1u) && mem[other / 4] == 1;
        };
        // FIFO on equal priority, mixed wake routes, then all except the colliding key.
        ok = ok && signal(1, 2) && signal(2, 7) && signal(0, 31);
        k->RequestStop();
        for (auto& t : threads) t.join();
        ok = ok && done == 63 && !bucket.head && !bucket.tail;
        k->Shutdown();
        return ok;
    }
};
} // namespace mariachii::kernel

namespace {

int TestHomebrewIdentity() {
    auto kernel = std::make_unique<mariachii::kernel::Microkernel>();
    const uint64_t fallback = kernel->ProgramId();
    if (fallback != mariachii::kernel::IpcHle::kHomebrewProgramId ||
        (fallback >> 56) == 1 || (fallback >> 56) == 4 || !fallback) return 1;
    constexpr uint64_t supplied = 0x53414d504c450001ull;
    kernel->SetProgramId(supplied);
    return kernel->ProgramId() == supplied ? 0 : 1;
}

// Exercise the same single-batch entry point used by the main thread. A FIFO
// wake must interrupt the loop once, then let the following batch finish.
int TestMainBatchWake() {
    constexpr uint64_t base = 0x10000000ull;
    constexpr uint64_t addr = base + 0x8000;
    std::vector<uint32_t> code(64u * 1024u);
    code[0] = 0x51000400; // sub w0, w0, #1
    code[1] = 0x35ffffe0; // cbnz w0, -4
    code[2] = 0xd4000001; // svc #0
    auto* const fastmem = reinterpret_cast<uint8_t*>(code.data()) - base;
    auto jit = std::make_unique<cpu::A64Jit>();
    auto k = std::make_unique<kernel::Microkernel>();
    if (!jit->Init(fastmem, 4u << 20) || !k->Init(jit.get(), fastmem)) return 1;
    k->SetMainThreadPriority(32);
    cpu::CpuState running{}, waiter{}, signal{};
    jit->InitState(running, 0, base, base + 0x10000);
    running.x[0] = 4;
    const uint32_t c = k->LockCore(0, 1u, 52, running);
    waiter.svc_num = kernel::kSvcWaitForAddress;
    waiter.x[0] = addr;
    waiter.x[1] = kernel::kArbDecrementAndWaitIfLessThan;
    waiter.x[2] = 1;
    waiter.x[3] = UINT64_MAX;
    std::thread t([&] { k->HandleSvc(waiter); });
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto& word = code[(addr - base) / 4];
    while (__atomic_load_n(&word, __ATOMIC_ACQUIRE) != UINT32_MAX &&
           std::chrono::steady_clock::now() < end) std::this_thread::yield();
    signal.svc_num = kernel::kSvcSignalToAddress;
    signal.x[0] = addr;
    signal.x[1] = kernel::kSigSignal;
    signal.x[3] = 1;
    const bool posted = __atomic_load_n(&word, __ATOMIC_ACQUIRE) == UINT32_MAX &&
                        k->HandleSvc(signal) && signal.x[0] == 0;
    if (!posted) k->RequestStop();
    t.join();
    bool ok = posted && waiter.x[0] == 0 &&
                    k->RunGuestBatch(running) == cpu::HaltReason::SliceDone &&
                    k->RunGuestBatch(running) == cpu::HaltReason::Svc && running.x[0] == 0;
    // A timer wake can occur before another host has entered LockCore.
    // Use a bounded loop so a missed interrupt fails without hanging CTest.
    running.pc = base;
    running.x[0] = 300'000'000u;
    std::atomic<bool> done{false};
    std::thread pulse([&] {
        while (!done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            k->PulseTimeSliceQuantum();
        }
    });
    const auto reason = k->RunGuestBatch(running);
    done.store(true, std::memory_order_release);
    pulse.join();
    ok = ok && reason == cpu::HaltReason::SliceDone && running.x[0] != 0 &&
         running.x[0] < 300'000'000u && !k->CorePreemptRequested(c);
    // Interrupt another long batch using the ticker alone. The interrupted
    // register state must resume normally without any guest preemption.
    done.store(false, std::memory_order_release);
    std::thread ticker([&] {
        while (!done.load(std::memory_order_acquire))
            k->WaitUntilSchedulerTick(platform::NowNs() + 4'000'000ull);
    });
    const auto before = running.x[0];
    const auto tick_reason = k->RunGuestBatch(running);
    done.store(true, std::memory_order_release);
    ticker.join();
    ok = ok && tick_reason == cpu::HaltReason::SliceDone && running.x[0] != 0 &&
         running.x[0] < before && !k->CorePreemptRequested(c);
    running.x[0] = 4;
    ok = ok && k->RunGuestBatch(running) == cpu::HaltReason::Svc && running.x[0] == 0;
    k->UnlockCore(c, 52);
    if (!ok) return 1;
    std::printf("PASS: TestMainBatchWake\n");
    return 0;
}

int TestAddressHandoff() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::atomic<int32_t> mem[16384]{};
    if (!k->Init(nullptr, reinterpret_cast<uint8_t*>(mem))) return 1;
    constexpr uint64_t addr = 0x2000;
    auto& word = mem[addr / 4];
    cpu::CpuState main{}, waiters[4]{};
    for (unsigned i = 0; i < 4; ++i) {
        main.svc_num = kernel::kSvcCreateThread;
        main.x[1] = 0x1000;
        main.x[2] = 0;
        main.x[3] = 0x8000;
        main.x[4] = (i == 1 || i == 2) ? 25 : 40;
        main.x[5] = i;
        if (!k->HandleSvc(main) || main.x[0]) return 1;
        waiters[i].tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (main.x[1] & 255u) * 4096;
        waiters[i].core_id = i;
    }
    auto signal = [&](unsigned count) {
        main.svc_num = kernel::kSvcSignalToAddress;
        main.x[0] = addr;
        main.x[1] = kernel::kSigSignal;
        main.x[2] = 0;
        main.x[3] = count;
        return k->HandleSvc(main) && !main.x[0];
    };
    for (unsigned round = 0; round < 32; ++round) {
        std::atomic<unsigned> returned{0};
        std::vector<std::thread> threads;
        word = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        auto await = [&](auto&& ready) {
            while (!ready()) {
                if (std::chrono::steady_clock::now() >= deadline) return false;
                std::this_thread::yield();
            }
            return true;
        };
        bool ok = true;
        for (int i = 0; i < 4 && ok; ++i) {
            threads.emplace_back([&, i] {
                auto& s = waiters[i];
                s.svc_num = kernel::kSvcWaitForAddress;
                s.x[0] = addr;
                s.x[1] = kernel::kArbDecrementAndWaitIfLessThan;
                s.x[2] = 1;
                s.x[3] = UINT64_MAX;
                if (k->HandleSvc(s) && !s.x[0]) returned.fetch_or(1u << i);
            });
            // Decrement is under the bucket lock, before publication.
            ok = await([&] { return word == -1 - i; });
        }
        // Two equal-priority waiters in FIFO order, then detach both remaining nodes.
        ok = ok && signal(1) && await([&] { return returned == 2; }) &&
             signal(1) && await([&] { return returned == 6; }) &&
             signal(0) && await([&] { return returned == 15; });
        if (!ok) k->RequestStop();
        for (auto& thread : threads) thread.join();
        if (!ok || word != -4) return 1;
    }
    std::printf("PASS: TestAddressHandoff\n");
    return 0;
}

int TestMutexHandoff() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::atomic<uint32_t> mem[16384]{};
    if (!k->Init(nullptr, reinterpret_cast<uint8_t*>(mem))) return 1;
    constexpr uint32_t owner = 0x28001, wait_bit = 1u << 30;
    constexpr uint64_t addr = 0x2000;
    auto& word = mem[addr / 4u];
    cpu::CpuState main{}, waiters[3]{};
    k->SetMainThreadPriority(55);
    auto arbitrate = [&](cpu::CpuState& s, uint32_t tag, bool fast) {
        s.svc_num = kernel::kSvcArbitrateLock;
        s.x[0] = owner;
        s.x[1] = addr;
        s.x[2] = tag;
        return (fast ? k->TryHandleFastSvc(s, 0) : k->HandleSvc(s)) && !s.x[0];
    };
    auto release = [&](cpu::CpuState& s) {
        s.svc_num = kernel::kSvcArbitrateUnlock;
        s.x[0] = addr;
        return k->HandleSvc(s) && !s.x[0];
    };
    // A late lock request must never take a free mutex or enqueue on a
    // successor which acquired it after the syscall was issued.
    for (uint32_t v : {0u, 7u, 7u | wait_bit}) {
        word.store(v);
        if (!arbitrate(main, 3u, true) || word != v ||
            !arbitrate(main, 3u, false) || word != v) return 1;
    }
    uint32_t tags[3]{};
    for (int i = 0; i < 3; ++i) {
        main.svc_num = kernel::kSvcCreateThread;
        main.x[1] = 0x1000;
        main.x[2] = 0;
        main.x[3] = 0x8000;
        main.x[4] = 40 - 10 * i;
        main.x[5] = 0;
        if (!k->HandleSvc(main) || main.x[0]) return 1;
        tags[i] = static_cast<uint32_t>(main.x[1]);
        waiters[i].tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (tags[i] & 0xffu) * 0x1000ull;
    }
    auto inherited = [&](int32_t prio) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (k->CurrentThreadPriority(main) != prio) {
            if (std::chrono::steady_clock::now() >= end) return false;
            std::this_thread::yield();
        }
        return true;
    };
    std::atomic<bool> failed{false};
    for (int round = 0; round < 20; ++round) {
        word.store(owner | wait_bit);
        std::atomic<int> order{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 3; ++i) {
            threads.emplace_back([&, i] {
                auto& s = waiters[i];
                const uint32_t expected = tags[i] | (i ? wait_bit : 0u);
                if (!arbitrate(s, tags[i], false) || word.load() != expected ||
                    order.fetch_add(1) != 2 - i || !release(s)) {
                    failed = true;
                    k->RequestStop();
                }
            });
            if (!inherited(40 - 10 * i)) {
                k->RequestStop();
                failed = true;
                break;
            }
        }
        if (!release(main)) failed = true;
        for (auto& thread : threads) thread.join();
        if (failed || word != 0 || order != 3 || k->CurrentThreadPriority(main) != 55) return 1;
    }
    word.store(owner | wait_bit);
    std::thread blocked([&] { arbitrate(waiters[0], tags[0], false); });
    const bool queued = inherited(40);
    k->RequestStop();
    blocked.join();
    if (!queued || word.load() != (owner | wait_bit)) return 1;
    std::printf("PASS: TestMutexHandoff\n");
    return 0;
}

// Reproduces the CoreSched::LockCore lost-wakeup deadlock:
//   - Core 0 is held by a high-priority thread H0.
//   - Core 1 is held by H1.
//   - A lower-priority pinned thread L (core 0, mask 0x1, prio 44) waits on Core 0.
//   - A higher-priority multi-core thread M (core 0, mask 0x3, prio 30) also waits on Core 0,
//     setting Core 0's best_waiter_prio = 30.
//   - H0 unlocks Core 0 AND H1 unlocks Core 1 concurrently.
//   - If L wakes first, sees p (44) > best_waiter_prio (30), and goes back to sleep, then M wakes,
//     sees Core 1 idle, unregisters from Core 0 WITHOUT broadcasting Core 0's condvar, and steals
//     Core 1 — L sleeps forever on an idle Core 0!
int TestAltCoreStealWakeup() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }

    std::atomic<bool> done{false};
    std::atomic<uint32_t> completed_iters{0};
    constexpr uint32_t kIters = 1500;

    // Watchdog thread so a regression fails fast instead of hanging CI.
    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestAltCoreStealWakeup DEADLOCKED at iter %u/%u!\n",
                         completed_iters.load(std::memory_order_relaxed), kIters);
            kernel->RequestStop();
            std::_Exit(2);
        }
    });

    for (uint32_t iter = 0; iter < kIters; ++iter) {
        cpu::CpuState st_h0{}, st_h1{}, st_l{}, st_m{};
        st_h0.core_id = 0;
        st_h1.core_id = 1;
        st_l.core_id = 0;
        st_m.core_id = 0;

        int32_t p_h0 = 20, p_h1 = 20;
        uint32_t c_h0 = kernel->LockCore(0, 0x1u, 20, st_h0, &p_h0);
        uint32_t c_h1 = kernel->LockCore(1, 0x2u, 20, st_h1, &p_h1);

        std::atomic<int> l_started{0}, m_started{0};
        std::atomic<int> l_done{0}, m_done{0};

        std::thread thr_l([&]() {
            l_started.store(1, std::memory_order_release);
            int32_t p = 44;
            uint32_t c = kernel->LockCore(0, 0x1u, 44, st_l, &p);
            kernel->UnlockCore(c, p);
            l_done.store(1, std::memory_order_release);
        });
        std::thread thr_m([&]() {
            m_started.store(1, std::memory_order_release);
            int32_t p = 30;
            uint32_t c = kernel->LockCore(0, 0x3u, 30, st_m, &p);
            kernel->UnlockCore(c, p);
            m_done.store(1, std::memory_order_release);
        });

        while (!l_started.load(std::memory_order_acquire) || !m_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Wait until both L and M are registered as waiters on core 0.
        for (int spin = 0; spin < 200; ++spin) {
            if (kernel->HasCoreWaiters(0)) break;
            std::this_thread::yield();
        }
        // Tiny skew so both L and M settle in pthread_cond_wait on Core 0.
        if ((iter & 3u) == 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }

        // Release Core 0 and Core 1 in alternating order to maximize race coverage.
        if ((iter & 1u) == 0u) {
            kernel->UnlockCore(c_h0, p_h0);
            kernel->UnlockCore(c_h1, p_h1);
        } else {
            kernel->UnlockCore(c_h1, p_h1);
            kernel->UnlockCore(c_h0, p_h0);
        }

        thr_l.join();
        thr_m.join();
        if (!l_done.load() || !m_done.load()) {
            std::fprintf(stderr, "FAIL: threads did not complete on iter %u\n", iter);
            done.store(true, std::memory_order_release);
            watchdog.join();
            return 1;
        }
        completed_iters.store(iter + 1, std::memory_order_release);
    }

    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestAltCoreStealWakeup (%u iterations)\n", kIters);
    return 0;
}

// Reproduces the YieldPreempted + alt-core-steal race:
//   - Pinned thread L (prio 44) holds Core 0, then gets preempted onto Core 0's stack by M (prio 30, mask 0x3).
//   - Before M runs, Core 1 becomes idle and M steals Core 1 instead of running on Core 0.
//   - L MUST immediately resume from YieldPreempted instead of sleeping forever on an idle Core 0.
int TestYieldPreemptedAltCoreSteal() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }

    std::atomic<bool> done{false};
    std::atomic<uint32_t> completed_iters{0};
    constexpr uint32_t kIters = 800;

    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestYieldPreemptedAltCoreSteal DEADLOCKED at iter %u/%u!\n",
                         completed_iters.load(std::memory_order_relaxed), kIters);
            kernel->RequestStop();
            std::_Exit(3);
        }
    });

    for (uint32_t iter = 0; iter < kIters; ++iter) {
        cpu::CpuState st_h1{}, st_l{}, st_m{};
        st_h1.core_id = 1;
        st_l.core_id = 0;
        st_m.core_id = 0;

        int32_t p_h1 = 20, p_l = 44;
        uint32_t c_h1 = kernel->LockCore(1, 0x2u, 20, st_h1, &p_h1);
        uint32_t c_l = kernel->LockCore(0, 0x1u, 44, st_l, &p_l);

        std::atomic<int> m_ready{0};
        std::thread thr_m([&]() {
            m_ready.store(1, std::memory_order_release);
            int32_t p = 30;
            uint32_t c = kernel->LockCore(0, 0x3u, 30, st_m, &p);
            kernel->UnlockCore(c, p);
        });

        while (!m_ready.load(std::memory_order_acquire)) std::this_thread::yield();
        for (int spin = 0; spin < 5000 && !kernel->CorePreemptRequested(0); ++spin) {
            std::this_thread::yield();
        }
        std::thread thr_rel1([&]() {
            kernel->UnlockCore(c_h1, p_h1);
        });
        kernel->YieldPreempted(c_l, p_l, st_l);
        kernel->UnlockCore(c_l, p_l);
        thr_rel1.join();
        thr_m.join();
        completed_iters.store(iter + 1, std::memory_order_release);
    }

    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestYieldPreemptedAltCoreSteal (%u iterations)\n", kIters);
    return 0;
}

// Reproduces equal-priority pinned-waiter starvation behind a migratable multi-core worker:
//   - Multi-core thread M (mask 0x3f, prio 44) holds Core 0 while Cores 1..5 are idle.
//   - Pinned thread L (mask 0x1, prio 44) waits on Core 0.
//   - CorePreemptRequested(0) MUST assert immediately so M migrates to an idle core and L runs.
int TestEqualPrioIdleCoreMigration() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }

    cpu::CpuState st_m{}, st_l{};
    st_m.core_id = 0;
    st_l.core_id = 0;
    int32_t p_m = 44;
    uint32_t c_m = kernel->LockCore(0, 0x3Fu, 44, st_m, &p_m);
    if (c_m != 0u) {
        std::fprintf(stderr, "FAIL: expected initial core 0, got %u\n", c_m);
        return 1;
    }

    std::atomic<bool> l_acquired{false};
    std::thread thr_l([&]() {
        int32_t p_l = 44;
        uint32_t c_l = kernel->LockCore(0, 0x1u, 44, st_l, &p_l);
        l_acquired.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        kernel->UnlockCore(c_l, p_l);
    });

    bool preempt_seen = false;
    for (int i = 0; i < 2000; ++i) {
        if (kernel->CorePreemptRequested(0)) {
            preempt_seen = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (!preempt_seen) {
        std::fprintf(stderr, "FAIL: CorePreemptRequested(0) did not assert for equal-prio waiter behind migratable worker!\n");
        kernel->UnlockCore(c_m, p_m);
        thr_l.join();
        return 1;
    }
    kernel->UnlockCore(c_m, p_m);
    c_m = kernel->LockCore((c_m + 1u) % 6u, 0x3Fu, 44, st_m, &p_m);
    if (c_m == 0u) {
        std::fprintf(stderr, "FAIL: migrated worker re-claimed core 0 despite idle alt cores!\n");
        kernel->UnlockCore(c_m, p_m);
        thr_l.join();
        return 1;
    }
    thr_l.join();
    kernel->UnlockCore(c_m, p_m);
    if (!l_acquired.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "FAIL: pinned waiter L never ran!\n");
        return 1;
    }
    std::printf("PASS: TestEqualPrioIdleCoreMigration\n");
    return 0;
}

// Reproduces equal-priority pinned svcSleepThread(0) yield handoff without self-reacquire starvation.
int TestEqualPrioYieldHandoff() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }

    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestEqualPrioYieldHandoff STARVED!\n");
            kernel->RequestStop();
            std::_Exit(4);
        }
    });

    for (int iter = 0; iter < 300; ++iter) {
        cpu::CpuState st_a{}, st_b{};
        st_a.core_id = 0;
        st_b.core_id = 0;
        int32_t p_a = 44;
        uint32_t c_a = kernel->LockCore(0, 0x1u, 44, st_a, &p_a);
        std::atomic<bool> b_ran{false};
        std::thread thr_b([&]() {
            int32_t p_b = 44;
            uint32_t c_b = kernel->LockCore(0, 0x1u, 44, st_b, &p_b);
            b_ran.store(true, std::memory_order_release);
            kernel->UnlockCore(c_b, p_b);
        });
        while (!b_ran.load(std::memory_order_acquire)) {
            st_a.svc_num = kernel::kSvcSleepThread;
            st_a.x[0] = 0;
            kernel->TryHandleYieldSvc(st_a, c_a, p_a);
        }
        kernel->UnlockCore(c_a, p_a);
        thr_b.join();
    }
    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestEqualPrioYieldHandoff (300 iterations)\n");
    return 0;
}

// Verifies kSvcSleepThread honors short sub-millisecond and millisecond deadlines accurately.
int TestSleepThreadDeadline() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }
    cpu::CpuState st{};
    st.core_id = 0;
    for (int64_t req_ns : {100'000ll, 200'000ll, 1'000'000ll}) {
        const auto t0 = std::chrono::steady_clock::now();
        st.svc_num = kernel::kSvcSleepThread;
        st.x[0] = static_cast<uint64_t>(req_ns);
        if (!kernel->HandleSvc(st) || st.x[0] != 0u) {
            std::fprintf(stderr, "FAIL: HandleSvc(SleepThread %lld) failed\n", static_cast<long long>(req_ns));
            return 1;
        }
        const auto dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        if (dt_ns < req_ns) {
            std::fprintf(stderr, "FAIL: SleepThread(%lld ns) returned early after %lld ns\n",
                         static_cast<long long>(req_ns), static_cast<long long>(dt_ns));
            return 1;
        }
    }
    // Overlapping timers can expire, be superseded or be removed in either
    // order. No hint is allowed to admit a sleeping guest or release the owner.
    kernel->SetMainThreadPriority(32);
    cpu::CpuState busy{};
    const auto core = kernel->LockCore(0, 1, 54, busy);
    std::atomic<unsigned> early{0};
    auto sleep = [&](uint64_t ns) {
        cpu::CpuState s{};
        for (int i = 0; i < 64; ++i) {
            s.core_id = 0;
            s.svc_num = kernel::kSvcSleepThread;
            s.x[0] = ns;
            const auto start = platform::NowNs();
            if (!kernel->HandleSvc(s) || s.x[0] || platform::NowNs() - start < ns ||
                kernel->CanSpinOnCore(0))
                ++early;
        }
    };
    std::thread ticker([&] { kernel->WaitUntilSchedulerTick(platform::NowNs() + 20'000'000ull); });
    std::thread short_wait(sleep, 12'000ull);
    std::thread long_wait(sleep, 180'000ull);
    short_wait.join();
    long_wait.join();
    ticker.join();
    kernel->UnlockCore(core, 54);
    if (early.load()) return 1;
    std::printf("PASS: TestSleepThreadDeadline\n");
    return 0;
}

// Verifies YieldSlice(..., force_starve=true) actually arms starve_rescue_budget and lets a
// lower-priority waiter run instead of self-reacquiring the core immediately.
int TestForceStarveYieldRescuesLowerPrio(bool hold_rescue) {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }
    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestForceStarveYieldRescuesLowerPrio STARVED!\n");
            kernel->RequestStop();
            std::_Exit(5);
        }
    });

    // Register two real guest thread slots pinned to core 5 (prio 44 and prio 47) so
    // CurrentThreadIdealAndMask / CurrentThreadPriority reflect both threads accurately
    // and st_hi cannot migrate away to an idle core instead of rescuing st_lo.
    constexpr uint64_t kTestThreadTlsBaseVa = kernel::Microkernel::kThreadTlsBaseVa;
    cpu::CpuState st_hi{}, st_lo{};
    st_hi.core_id = 5;
    st_hi.svc_num = kernel::kSvcCreateThread;
    st_hi.x[1] = 0x1000;
    st_hi.x[2] = 0;
    st_hi.x[3] = 0x8000;
    st_hi.x[4] = 44;
    st_hi.x[5] = 5;
    if (!kernel->HandleSvc(st_hi) || st_hi.x[0] != 0u) {
        std::fprintf(stderr, "FAIL: CreateThread for higher-priority worker failed\n");
        done.store(true, std::memory_order_release);
        watchdog.join();
        return 1;
    }
    const uint32_t hi_slot = static_cast<uint32_t>(st_hi.x[1] & 0xFFu);
    st_hi.tpidrro_el0 = kTestThreadTlsBaseVa + static_cast<uint64_t>(hi_slot) * 0x1000ull;

    st_hi.svc_num = kernel::kSvcCreateThread;
    st_hi.x[1] = 0x1000;
    st_hi.x[2] = 0;
    st_hi.x[3] = 0x8000;
    st_hi.x[4] = 47;
    st_hi.x[5] = 5;
    if (!kernel->HandleSvc(st_hi) || st_hi.x[0] != 0u) {
        std::fprintf(stderr, "FAIL: CreateThread for lower-priority worker failed\n");
        done.store(true, std::memory_order_release);
        watchdog.join();
        return 1;
    }
    const uint32_t lo_slot = static_cast<uint32_t>(st_hi.x[1] & 0xFFu);
    st_lo.core_id = 5;
    st_lo.tpidrro_el0 = kTestThreadTlsBaseVa + static_cast<uint64_t>(lo_slot) * 0x1000ull;

    int32_t p_hi = 44;
    uint32_t c_hi = kernel->LockCore(5, 1ull << 5, 44, st_hi, &p_hi);

    std::atomic<bool> lo_ran{false};
    std::atomic<bool> deadline_preempt{false};
    std::thread ticker([&]() {
        // Supply no VBlank pulses. Only an expiring rescue can cause preemption.
        while (!done.load(std::memory_order_acquire))
            kernel->WaitUntilSchedulerTick(platform::NowNs() + 5'000'000ull);
    });
    std::thread thr_lo([&]() {
        int32_t p_lo = 47;
        uint32_t c_lo = kernel->LockCore(5, 1ull << 5, 47, st_lo, &p_lo);
        lo_ran.store(true, std::memory_order_release);
        if (hold_rescue) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (!kernel->CorePreemptRequested(c_lo) && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            deadline_preempt.store(kernel->CorePreemptRequested(c_lo), std::memory_order_release);
        }
        kernel->UnlockCore(c_lo, p_lo);
    });

    // Wait until lower-priority waiter is registered on core 5, then issue force_starve yield.
    while (!kernel->HasCoreWaiters(5)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    st_hi.svc_num = kernel::kSvcSleepThread;
    st_hi.x[0] = static_cast<uint64_t>(-2ll); // YieldWithCoreMigration / force_starve
    bool yielded = false;
    kernel->TryHandleYieldSvc(st_hi, c_hi, p_hi, false, &yielded);
    const bool rescued_before_unlock = lo_ran.load(std::memory_order_acquire);
    if (!hold_rescue) std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const bool stale_preempt = kernel->CorePreemptRequested(c_hi);
    done.store(true, std::memory_order_release);
    kernel->UnlockCore(c_hi, p_hi);
    thr_lo.join();
    ticker.join();
    watchdog.join();
    if (stale_preempt || deadline_preempt.load(std::memory_order_acquire) != hold_rescue) {
        std::fprintf(stderr, "FAIL: rescue timer hold=%d stale=%d\n", hold_rescue, stale_preempt);
        return 1;
    }
    if (!yielded || !rescued_before_unlock) {
        std::fprintf(stderr, "FAIL: TestForceStarveYieldRescuesLowerPrio yielded=%d rescued_before_unlock=%d\n",
                     yielded ? 1 : 0, rescued_before_unlock ? 1 : 0);
        return 1;
    }
    std::printf("PASS: TestForceStarveYieldRescuesLowerPrio\n");
    return 0;
}

// Verifies kSvcSetThreadCoreMask wakes a thread parked in LockCore and migrates it to an idle core.
int TestSetThreadCoreMaskMigratesWaiter() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy_mem(64 * 1024, 0);
    if (!kernel->Init(nullptr, dummy_mem.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }
    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestSetThreadCoreMaskMigratesWaiter DEADLOCKED!\n");
            kernel->RequestStop();
            std::_Exit(6);
        }
    });

    cpu::CpuState st_h{}, st_w{};
    st_h.core_id = 0;
    st_h.svc_num = kernel::kSvcCreateThread;
    st_h.x[1] = 0x1000;
    st_h.x[2] = 0;
    st_h.x[3] = 0x8000;
    st_h.x[4] = 44;
    st_h.x[5] = 0;
    if (!kernel->HandleSvc(st_h) || st_h.x[0] != 0u) {
        done.store(true, std::memory_order_release);
        watchdog.join();
        return 1;
    }
    constexpr uint64_t kTestThreadTlsBaseVa = kernel::Microkernel::kThreadTlsBaseVa;
    const uint32_t wh = static_cast<uint32_t>(st_h.x[1]);
    st_w.core_id = 0;
    st_w.tpidrro_el0 = kTestThreadTlsBaseVa + static_cast<uint64_t>(wh & 0xFFu) * 0x1000ull;

    int32_t p_h = 20;
    uint32_t c_h = kernel->LockCore(0, 0x1u, 20, st_h, &p_h);

    std::atomic<uint32_t> ran_core{99u};
    std::thread thr_w([&]() {
        int32_t p_w = 44;
        uint32_t c_w = kernel->LockCore(0, 0x1u, 44, st_w, &p_w);
        ran_core.store(c_w, std::memory_order_release);
        kernel->UnlockCore(c_w, p_w);
    });

    while (!kernel->HasCoreWaiters(0)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    // Move parked waiter from busy Core 0 to idle Core 3 while Core 0 stays locked!
    st_h.svc_num = kernel::kSvcSetThreadCoreMask;
    st_h.x[0] = wh;
    st_h.x[1] = 3;
    st_h.x[2] = 1ull << 3;
    kernel->HandleSvc(st_h);

    thr_w.join();
    kernel->UnlockCore(c_h, p_h);
    done.store(true, std::memory_order_release);
    watchdog.join();
    if (ran_core.load(std::memory_order_acquire) != 3u) {
        std::fprintf(stderr, "FAIL: TestSetThreadCoreMaskMigratesWaiter ran_core=%u (want 3)\n",
                     ran_core.load());
        return 1;
    }
    std::printf("PASS: TestSetThreadCoreMaskMigratesWaiter\n");
    return 0;
}

// Verifies periodic higher-priority LIFO preemptions (e.g. prio 43 audio interrupts every ~4 ms)
// cannot reset round-robin quantum accounting and starve equal-priority prio-44 peers on the same core.
int TestEqualPrioPreemptedNoStarvation() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAIL: TestEqualPrioPreemptedNoStarvation timed out (equal-prio starvation!)\n");
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    cpu::CpuState st_a{}, st_b{}, st_hi{};
    int32_t pa = 44;
    uint32_t ca = kernel->LockCore(5, 1ull << 5, 44, st_a, &pa);
    std::atomic<bool> b_ran{false};
    std::atomic<bool> stop_threads{false};

    std::thread thr_b([&]() {
        int32_t pb = 44;
        uint32_t cb = kernel->LockCore(5, 1ull << 5, 44, st_b, &pb);
        b_ran.store(true, std::memory_order_release);
        kernel->UnlockCore(cb, pb);
    });
    while (!kernel->HasCoreWaiters(5)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // Higher-priority thread repeatedly preempts Core 5 every 2 ms (bumping claim_gen every tick).
    std::thread thr_hi([&]() {
        while (!stop_threads.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            int32_t ph = 43;
            uint32_t ch = kernel->LockCore(5, 1ull << 5, 43, st_hi, &ph);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            kernel->UnlockCore(ch, ph);
        }
    });

    // Pulse time-slice quantum every 8 ms while thread A honors preempt_ptr via YieldSlice (just like JIT).
    std::thread thr_pulse([&]() {
        while (!stop_threads.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            kernel->PulseTimeSliceQuantum();
        }
    });

    while (!b_ran.load(std::memory_order_acquire)) {
        if (st_a.preempt_ptr && *st_a.preempt_ptr != 0u) {
            kernel->YieldSlice(ca, pa, st_a, false);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    stop_threads.store(true, std::memory_order_release);
    kernel->UnlockCore(ca, pa);
    thr_b.join();
    thr_hi.join();
    thr_pulse.join();
    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestEqualPrioPreemptedNoStarvation\n");
    return 0;
}

// Verifies that when starve_rescue rescues a lower-priority thread (e.g. p=51) while a higher-priority
// thread (e.g. p=31) is waiting on the same core, the rescued thread is NOT immediately preempted
// on claim before executing work (starve_grace_until_ns protects its rescue slice).
int TestStarveRescueGrantsGraceSlice() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAIL: TestStarveRescueGrantsGraceSlice timed out (zero-progress rescue!)\n");
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    cpu::CpuState st_hi{}, st_lo{};
    int32_t phi = 31;
    uint32_t chi = kernel->LockCore(1, 1ull << 1, 31, st_hi, &phi);
    std::atomic<uint32_t> lo_work{0};
    std::atomic<bool> stop_threads{false};

    std::thread thr_lo([&]() {
        int32_t plo = 51;
        uint32_t clo = kernel->LockCore(1, 1ull << 1, 51, st_lo, &plo);
        while (lo_work.load(std::memory_order_relaxed) < 20u) {
            // Mimic real JIT back-edge: check preempt_ptr BEFORE doing any work.
            if (st_lo.preempt_ptr && *st_lo.preempt_ptr != 0u) {
                kernel->YieldPreempted(clo, plo, st_lo);
                continue;
            }
            lo_work.fetch_add(1u, std::memory_order_release);
        }
        kernel->UnlockCore(clo, plo);
    });
    while (!kernel->HasCoreWaiters(1)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    std::thread thr_pulse([&]() {
        while (!stop_threads.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            kernel->PulseTimeSliceQuantum();
        }
    });

    while (lo_work.load(std::memory_order_acquire) < 20u) {
        if (st_hi.preempt_ptr && *st_hi.preempt_ptr != 0u) {
            kernel->YieldSlice(chi, phi, st_hi, false);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    stop_threads.store(true, std::memory_order_release);
    kernel->UnlockCore(chi, phi);
    thr_lo.join();
    thr_pulse.join();
    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestStarveRescueGrantsGraceSlice\n");
    return 0;
}

// Verifies per-priority starvation tracking: when prio 31 spins continuously AND prio 44 wakes
// periodically on the same core, prio 51 is STILL rescued (prio 44 cannot indefinitely reset
// prio 51's starvation clock).
int TestMultiTierStarveRescue() {
    auto kernel = std::make_unique<kernel::Microkernel>();
    std::atomic<bool> done{false};
    std::thread watchdog([&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAIL: TestMultiTierStarveRescue timed out (prio 51 starved behind prio 31+44!)\n");
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    cpu::CpuState st_hi{}, st_mid{}, st_lo{};
    int32_t phi = 31;
    uint32_t chi = kernel->LockCore(1, 1ull << 1, 31, st_hi, &phi);
    std::atomic<uint32_t> lo_work{0};
    std::atomic<bool> stop_threads{false};

    std::thread thr_mid([&]() {
        while (!stop_threads.load(std::memory_order_acquire)) {
            int32_t pm = 44;
            uint32_t cm = kernel->LockCore(1, 1ull << 1, 44, st_mid, &pm);
            kernel->UnlockCore(cm, pm);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });

    std::thread thr_lo([&]() {
        int32_t plo = 51;
        uint32_t clo = kernel->LockCore(1, 1ull << 1, 51, st_lo, &plo);
        while (lo_work.load(std::memory_order_relaxed) < 10u) {
            if (st_lo.preempt_ptr && *st_lo.preempt_ptr != 0u) {
                kernel->YieldPreempted(clo, plo, st_lo);
                continue;
            }
            lo_work.fetch_add(1u, std::memory_order_release);
        }
        kernel->UnlockCore(clo, plo);
    });

    while (!kernel->HasCoreWaiters(1)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    std::thread thr_pulse([&]() {
        while (!stop_threads.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            kernel->PulseTimeSliceQuantum();
        }
    });

    while (lo_work.load(std::memory_order_acquire) < 10u) {
        if (st_hi.preempt_ptr && *st_hi.preempt_ptr != 0u) {
            kernel->YieldSlice(chi, phi, st_hi, false);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    stop_threads.store(true, std::memory_order_release);
    kernel->UnlockCore(chi, phi);
    thr_lo.join();
    thr_mid.join();
    thr_pulse.join();
    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("PASS: TestMultiTierStarveRescue\n");
    return 0;
}

// Verifies real guest threads running with arb_direct_wake=1 (distinct private sched_cv,
// mutex_cv, and addr_cv per GuestThread) complete concurrent WaitForAddress + SleepThread(0)
// + ArbitrateLock/ArbitrateUnlock handoffs without dropped wakeups or POSIX condvar-mutex UB.
int TestDirectWakeSeparateCvs() {
    if (HOT_PARAM(arb_direct_wake) != 1u) {
        std::fprintf(stderr, "FAIL: expected arb_direct_wake=1\n");
        return 1;
    }
    auto mem = std::make_unique<memory::GuestMemory>();
    if (!mem->Init()) {
        std::fprintf(stderr, "FAIL: GuestMemory::Init\n");
        return 1;
    }
    constexpr uint64_t kCodeBase = 0x10000000ull;
    constexpr size_t kCodeUnit = static_cast<size_t>(kCodeBase / memory::kUnitSize);
    if (!mem->EnsureWarm(kCodeUnit) || !mem->MapFastmemUnit(kCodeBase, kCodeUnit)) {
        std::fprintf(stderr, "FAIL: MapFastmemUnit for TestDirectWakeSeparateCvs\n");
        mem->Shutdown();
        return 1;
    }
    auto* fastmem = mem->FastmemBase();
    constexpr uint64_t kMutexAddr = kCodeBase + 0x4000ull;
    constexpr uint64_t kWaitAddr = kCodeBase + 0x4004ull;
    constexpr uint64_t kParamBase = kCodeBase + 0x4100ull;
    constexpr uint32_t kOwnerTag = 0x28001u;
    constexpr uint32_t kWaitBit = 0x40000000u;
    constexpr uint32_t kWorkers = 4u;
    constexpr uint32_t kRounds = 40u;

    // Guest worker (x0 = param struct):
    //   [x19+0x00] w: self_tag, [x19+0x04] w: rounds,
    //   [x19+0x08] x: mutex_addr, [x19+0x10] x: wait_addr,
    //   [x19+0x18] w: owner_tag, [x19+0x1c] w: done_round
    const uint32_t program[] = {
        0xAA0003F3u, // mov  x19, x0
        0xB9400674u, // ldr  w20, [x19, #0x04]   ; rounds
        0xB9400275u, // ldr  w21, [x19, #0x00]   ; self_tag
        0xF9400676u, // ldr  x22, [x19, #0x08]   ; mutex_addr
        0xF9400A77u, // ldr  x23, [x19, #0x10]   ; wait_addr
        0xB9401A78u, // ldr  w24, [x19, #0x18]   ; owner_tag
        0x52800019u, // mov  w25, #0             ; completed = 0
        // loop (idx 7):
        0xAA1703E0u, // mov  x0, x23             ; wait_addr
        0x52800021u, // mov  w1, #1              ; kArbDecrementAndWaitIfLessThan
        0x52800022u, // mov  w2, #1              ; value
        0x92800003u, // movn x3, #0              ; timeout_ns = UINT64_MAX
        0xD4000681u, // svc  #0x34               ; kSvcWaitForAddress (addr_cv)
        0xD2800000u, // mov  x0, #0              ; yield
        0xD4000161u, // svc  #0x0b               ; kSvcSleepThread (sched_cv)
        0x2A1803E0u, // mov  w0, w24             ; owner_tag
        0xAA1603E1u, // mov  x1, x22             ; mutex_addr
        0x2A1503E2u, // mov  w2, w21             ; self_tag
        0xD4000341u, // svc  #0x1a               ; kSvcArbitrateLock (mutex_cv)
        0xAA1603E0u, // mov  x0, x22             ; mutex_addr
        0xD4000361u, // svc  #0x1b               ; kSvcArbitrateUnlock (mutex_cv)
        0x11000739u, // add  w25, w25, #1        ; ++completed
        0xD5033BBFu, // dmb  ish
        0xB9001E79u, // str  w25, [x19, #0x1c]   ; done_round = completed
        0x51000694u, // sub  w20, w20, #1
        0x35FFFDF4u, // cbnz w20, loop (-17 insns)
        0xD4000141u, // svc  #0x0a               ; kSvcExitThread
    };
    std::memcpy(fastmem + kCodeBase, program, sizeof(program));

    auto jit = std::make_unique<cpu::A64Jit>();
    auto k = std::make_unique<kernel::Microkernel>();
    if (!jit->Init(fastmem, 4u << 20) ||
        !k->Init(jit.get(), fastmem, nullptr, nullptr, nullptr, mem.get())) {
        jit->Shutdown();
        mem->Shutdown();
        return 1;
    }
    k->SetMainThreadPriority(55);
    k->RegisterMemoryRegion(kCodeBase, memory::kUnitSize, 3, 5);

    auto* mutex_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem + kMutexAddr);
    auto* wait_word = reinterpret_cast<std::atomic<int32_t>*>(fastmem + kWaitAddr);
    mutex_word->store(0u, std::memory_order_release);
    wait_word->store(0, std::memory_order_release);

    struct alignas(64) WorkerParam {
        uint32_t self_tag;
        uint32_t rounds;
        uint64_t mutex_addr;
        uint64_t wait_addr;
        uint32_t owner_tag;
        std::atomic<uint32_t> done_round;
    };
    cpu::CpuState ctl{};
    uint32_t handles[kWorkers]{};
    for (uint32_t i = 0u; i < kWorkers; ++i) {
        const uint64_t pva = kParamBase + static_cast<uint64_t>(i) * 0x40ull;
        const uint64_t sp = kCodeBase + 0x9000ull + static_cast<uint64_t>(i) * 0x1000ull;
        auto* p = reinterpret_cast<WorkerParam*>(fastmem + pva);
        p->self_tag = 0u;
        p->rounds = kRounds;
        p->mutex_addr = kMutexAddr;
        p->wait_addr = kWaitAddr;
        p->owner_tag = kOwnerTag;
        p->done_round.store(0u, std::memory_order_relaxed);
        ctl.svc_num = kernel::kSvcCreateThread;
        ctl.x[1] = kCodeBase;
        ctl.x[2] = pva;
        ctl.x[3] = sp;
        ctl.x[4] = 30;
        ctl.x[5] = i % 2u; // share cores 0 & 1 for CoreSched sched_cv contention
        if (!k->HandleSvc(ctl) || ctl.x[0] != 0u) {
            k->Shutdown();
            jit->Shutdown();
            mem->Shutdown();
            return 1;
        }
        handles[i] = static_cast<uint32_t>(ctl.x[1]);
        p->self_tag = handles[i];
    }

    std::atomic<bool> done{false};
    std::atomic<uint32_t> cur_round{0u};
    std::thread watchdog([&]() {
        for (int ms = 0; ms < 4000; ms += 10) {
            if (done.load(std::memory_order_acquire)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FAIL: TestDirectWakeSeparateCvs DEADLOCKED at round %u/%u!\n",
                         cur_round.load(std::memory_order_relaxed), kRounds);
            k->RequestStop();
            std::_Exit(7);
        }
    });
    std::thread pulse([&]() {
        while (!done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            k->PulseTimeSliceQuantum();
        }
    });

    for (uint32_t i = 0u; i < kWorkers; ++i) {
        ctl.svc_num = kernel::kSvcStartThread;
        ctl.x[0] = handles[i];
        if (!k->HandleSvc(ctl) || ctl.x[0] != 0u) {
            done.store(true, std::memory_order_release);
            pulse.join();
            watchdog.join();
            k->Shutdown();
            jit->Shutdown();
            mem->Shutdown();
            return 1;
        }
    }

    bool ok = true;
    for (uint32_t r = 1u; r <= kRounds && ok; ++r) {
        cur_round.store(r, std::memory_order_relaxed);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (wait_word->load(std::memory_order_acquire) != -static_cast<int32_t>(kWorkers)) {
            if (std::chrono::steady_clock::now() >= deadline) { ok = false; break; }
            std::this_thread::yield();
        }
        if (!ok) break;
        mutex_word->store(kOwnerTag | kWaitBit, std::memory_order_release);
        wait_word->store(0, std::memory_order_release);
        ctl.svc_num = kernel::kSvcSignalToAddress;
        ctl.x[0] = kWaitAddr;
        ctl.x[1] = kernel::kSigSignal;
        ctl.x[2] = 0;
        ctl.x[3] = 0; // wake all 4 waiters via private addr_cv
        if (!k->HandleSvc(ctl) || ctl.x[0] != 0u) { ok = false; break; }
        // Wait briefly for at least one worker to block on mutex_cv (boosting main priority).
        while (k->CurrentThreadPriority(ctl) != 30) {
            if (std::chrono::steady_clock::now() >= deadline) { ok = false; break; }
            std::this_thread::yield();
        }
        if (!ok) break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        ctl.svc_num = kernel::kSvcArbitrateUnlock;
        ctl.x[0] = kMutexAddr;
        if (!k->HandleSvc(ctl) || ctl.x[0] != 0u) { ok = false; break; }
        for (uint32_t i = 0u; i < kWorkers; ++i) {
            const uint64_t pva = kParamBase + static_cast<uint64_t>(i) * 0x40ull;
            auto* p = reinterpret_cast<WorkerParam*>(fastmem + pva);
            while (p->done_round.load(std::memory_order_acquire) < r) {
                if (std::chrono::steady_clock::now() >= deadline) { ok = false; break; }
                std::this_thread::yield();
            }
            if (!ok) break;
        }
        if (ok && mutex_word->load(std::memory_order_acquire) != 0u) ok = false;
    }

    done.store(true, std::memory_order_release);
    if (!ok) k->RequestStop();
    pulse.join();
    watchdog.join();
    k->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    if (!ok) {
        std::fprintf(stderr, "FAIL: TestDirectWakeSeparateCvs round=%u\n", cur_round.load());
        return 1;
    }
    std::printf("PASS: TestDirectWakeSeparateCvs (%u rounds x %u workers)\n", kRounds, kWorkers);
    return 0;
}

// Verifies the non-overlapping Stack/TLS layout, dynamic backing-unit placement for large-BSS
// module chains, and A64Jit execution of code placed above 0x40000000 (hash-table fallback).
int TestLargeBssLayoutAndHighPc() {
    auto mem = std::make_unique<memory::GuestMemory>();
    if (!mem->Init()) {
        std::fprintf(stderr, "FAIL: GuestMemory::Init\n");
        return 1;
    }
    auto* fastmem = mem->FastmemBase();
    auto jit = std::make_unique<cpu::A64Jit>();
    if (!jit->Init(fastmem, 4u << 20, 0x10000000ull)) {
        std::fprintf(stderr, "FAIL: A64Jit::Init\n");
        mem->Shutdown();
        return 1;
    }
    auto k = std::make_unique<kernel::Microkernel>();
    if (!k->Init(jit.get(), fastmem, nullptr, nullptr, nullptr, mem.get())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        jit->Shutdown();
        mem->Shutdown();
        return 1;
    }

    // Check GetInfo (both fast and slow SVC paths) reports the non-overlapping StackRegion.
    auto check_get_info = [&](uint32_t info_type, uint64_t want) -> bool {
        cpu::CpuState s_fast{}, s_slow{};
        s_fast.svc_num = kernel::kSvcGetInfo;
        s_fast.x[1] = info_type;
        s_fast.x[2] = 0xFFFF8001ull;
        s_slow.svc_num = kernel::kSvcGetInfo;
        s_slow.x[1] = info_type;
        s_slow.x[2] = 0xFFFF8001ull;
        return k->TryHandleFastSvc(s_fast, 0) && s_fast.x[0] == 0u && s_fast.x[1] == want &&
               k->HandleSvc(s_slow) && s_slow.x[0] == 0u && s_slow.x[1] == want;
    };
    const bool info_ok =
        check_get_info(2, kernel::Microkernel::kAliasBaseVa) &&
        check_get_info(3, 0x2000000000ull) &&
        check_get_info(4, kernel::Microkernel::kHeapBaseVa) &&
        check_get_info(14, kernel::Microkernel::kStackRegionVa) &&
        check_get_info(15, kernel::Microkernel::kStackRegionSize) &&
        check_get_info(20, kernel::Microkernel::kUserExceptionCtxVa) &&
        kernel::Microkernel::kAliasRegionSize == 0x2000000000ull &&
        kernel::Microkernel::kStackRegionVa == 0x2500000000ull &&
        kernel::Microkernel::kStackRegionVa >= loader::MultiNsoLoader::kCodeRegionEndVa &&
        kernel::Microkernel::kAliasBaseVa + kernel::Microkernel::kAliasRegionSize <= kernel::Microkernel::kHeapBaseVa &&
        kernel::Microkernel::kHeapBaseVa + kernel::Microkernel::kHeapRegionSize <= kernel::Microkernel::kStackRegionVa &&
        kernel::Microkernel::kStackRegionVa + kernel::Microkernel::kStackRegionSize <= memory::kFastmemSize;

    // Small chain retains default unit floors; overflowing unit is rejected; large-BSS unit shifts both cursors.
    const bool layout_small_ok =
        k->ConfigureBackingLayout(33000) &&
        k->ThreadTlsFirstUnit() == kernel::Microkernel::kDefaultThreadTlsFirstUnit &&
        k->PhysFirstUnit() == kernel::Microkernel::kDefaultPhysFirstUnit;
    const bool layout_reject_ok = !k->ConfigureBackingLayout(kernel::Microkernel::kHeapFirstUnit);
    constexpr size_t kLargeBssNextUnit = 54100;
    const bool layout_large_ok =
        k->ConfigureBackingLayout(kLargeBssNextUnit) &&
        k->ThreadTlsFirstUnit() == kLargeBssNextUnit &&
        k->PhysFirstUnit() >= kLargeBssNextUnit + kernel::Microkernel::kThreadTlsUnits &&
        k->PhysFirstUnit() < kernel::Microkernel::kHeapFirstUnit;

    // Simulate the last NSO unit (54099) holding executable code at 0x55ba0000 (> 0x40000000).
    constexpr size_t kHighCodeUnit = kLargeBssNextUnit - 1;
    constexpr uint64_t kHighCodeVa = 0x55ba0000ull;
    constexpr size_t kStackUnit = kHighCodeUnit - 1;
    constexpr uint64_t kHighStackVa = loader::MultiNsoLoader::kStackVa;
    const bool map_ok =
        mem->EnsureWarm(kHighCodeUnit) && mem->MapFastmemUnit(kHighCodeVa, kHighCodeUnit) &&
        mem->EnsureWarm(kStackUnit) && mem->MapFastmemUnit(kHighStackVa, kStackUnit);

    bool exec_ok = false;
    bool no_overlap_ok = false;
    if (info_ok && layout_small_ok && layout_reject_ok && layout_large_ok && map_ok) {
        const uint32_t high_code[] = {
            0x52824680u, // mov  w0, #0x1234
            0x11015800u, // add  w0, w0, #0x56
            0xD4000001u, // svc  #0
        };
        std::memcpy(fastmem + kHighCodeVa, high_code, sizeof(high_code));
        constexpr uint64_t kSentinel = 0xA5A55A5ADEADBEEFull;
        std::memcpy(fastmem + kHighCodeVa + 0x1000, &kSentinel, sizeof(kSentinel));

        // CreateThread maps the TLS pool starting at kLargeBssNextUnit (must not touch kHighCodeUnit).
        cpu::CpuState ctl{};
        ctl.svc_num = kernel::kSvcCreateThread;
        ctl.x[1] = kHighCodeVa;
        ctl.x[2] = 0;
        ctl.x[3] = kHighStackVa + 0x8000;
        ctl.x[4] = 44;
        ctl.x[5] = 0;
        const bool thread_ok = k->HandleSvc(ctl) && ctl.x[0] == 0u;
        const uint32_t th = static_cast<uint32_t>(ctl.x[1]);
        uint64_t sentinel_after = 0;
        std::memcpy(&sentinel_after, fastmem + kHighCodeVa + 0x1000, sizeof(sentinel_after));
        uint32_t tls_handle = 0;
        std::memcpy(&tls_handle, fastmem + kernel::Microkernel::kThreadTlsBaseVa + 0x110, sizeof(tls_handle));

        // MapPhysicalMemory draws from PhysFirstUnit (must not touch TLS slot 0 handle).
        constexpr uint64_t kPhysTestVa = 0x100000000ull + 0x100000ull; // inside AliasRegion
        cpu::CpuState map_st{};
        map_st.svc_num = kernel::kSvcMapPhysicalMemory;
        map_st.x[0] = kPhysTestVa;
        map_st.x[1] = memory::kUnitSize;
        const bool phys_ok = k->HandleSvc(map_st) && map_st.x[0] == 0u;
        if (phys_ok) {
            std::memset(fastmem + kPhysTestVa, 0x77, memory::kUnitSize);
        }
        uint32_t tls_handle_after = 0;
        std::memcpy(&tls_handle_after, fastmem + kernel::Microkernel::kThreadTlsBaseVa + 0x110, sizeof(tls_handle_after));
        no_overlap_ok = thread_ok && phys_ok && sentinel_after == kSentinel &&
                        tls_handle == th && tls_handle_after == th;

        // Execute code placed above 0x40000000 through A64Jit::RunUntilHalt (hash-table fallback).
        cpu::CpuState run{};
        jit->InitState(run, 0, kHighCodeVa, kHighStackVa + 0x8000);
        const auto reason = jit->RunUntilHalt(run);
        exec_ok = (reason == cpu::HaltReason::Svc && run.x[0] == 0x128Au);
    }

    k->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    if (!info_ok || !layout_small_ok || !layout_reject_ok || !layout_large_ok ||
        !map_ok || !no_overlap_ok || !exec_ok) {
        std::fprintf(stderr,
                     "FAIL: TestLargeBssLayoutAndHighPc info=%d small=%d rej=%d large=%d map=%d no_ovl=%d exec=%d\n",
                     info_ok ? 1 : 0, layout_small_ok ? 1 : 0, layout_reject_ok ? 1 : 0,
                     layout_large_ok ? 1 : 0, map_ok ? 1 : 0, no_overlap_ok ? 1 : 0, exec_ok ? 1 : 0);
        return 1;
    }
    std::printf("PASS: TestLargeBssLayoutAndHighPc\n");
    return 0;
}

extern "C" void MariachiiSimdNarrowWiden(cpu::CpuState* st, uint32_t insn);

// Differential test for inline SQXTUN/SQXTUN2/SQXTN/SQXTN2 (8H->8B/16B, 4S->4H/8H)
// and fallback parity for UQXTN and 2D->2S forms.
int TestSimdSatNarrow() {
    constexpr uint64_t kBase = 0x10000000ull;
    constexpr uint64_t kStack = kBase + 0xF000ull;
    std::vector<uint32_t> code(16u * 1024u, 0xD4000001u); // default SVC #0
    auto* const fastmem = reinterpret_cast<uint8_t*>(code.data()) - kBase;
    auto jit = std::make_unique<cpu::A64Jit>();
    if (!jit->Init(fastmem, 4u << 20)) {
        std::fprintf(stderr, "FAIL: TestSimdSatNarrow A64Jit::Init\n");
        return 1;
    }

    auto encode = [](bool q, bool u, uint32_t size, uint32_t opc, uint32_t rn, uint32_t rd) -> uint32_t {
        return 0x0E200800u |
               (static_cast<uint32_t>(q) << 30) |
               (static_cast<uint32_t>(u) << 29) |
               ((size & 3u) << 22) |
               ((opc & 0x1Fu) << 12) |
               ((rn & 31u) << 5) |
               (rd & 31u);
    };

    const int16_t h_inputs[2][8] = {
        {-32768, -129, -128, -1, 0, 127, 128, 255},
        {256, 300, -32767, 1000, -200, 126, 254, 32767},
    };
    const int32_t s_inputs[3][4] = {
        {-2147483647 - 1, -32769, -32768, -1},
        {0, 32767, 32768, 65535},
        {65536, 100000, -100, 2147483647},
    };
    const uint64_t d_inputs[2][2] = {
        {0xFFFFFFFF80000000ull, 0x0000000100000000ull},
        {0x8000000000000000ull, 0x000000007FFFFFFFull},
    };

    struct RegPair { uint32_t rn; uint32_t rd; };
    const RegPair pairs[] = {
        {0, 1},   // pinned != pinned (XMM8 -> XMM9)
        {7, 8},   // pinned XMM15 -> XMM6 boundary
        {1, 1},   // pinned == pinned (XMM9)
        {9, 9},   // pinned == pinned (XMM7)
        {2, 16},  // pinned -> unpinned
        {16, 2},  // unpinned -> pinned
        {17, 22}, // unpinned != unpinned
        {25, 25}, // unpinned == unpinned
    };
    struct Form { bool q; bool u; uint32_t size; uint32_t opc; const char* name; };
    const Form forms[] = {
        {false, true,  0, 0x12u, "sqxtun.8b"},
        {true,  true,  0, 0x12u, "sqxtun2.16b"},
        {false, true,  1, 0x12u, "sqxtun.4h"},
        {true,  true,  1, 0x12u, "sqxtun2.8h"},
        {false, false, 0, 0x14u, "sqxtn.8b"},
        {true,  false, 0, 0x14u, "sqxtn2.16b"},
        {false, false, 1, 0x14u, "sqxtn.4h"},
        {true,  false, 1, 0x14u, "sqxtn2.8h"},
        // Fallback parity checks (stay on MariachiiSimdNarrowWiden):
        {false, true,  2, 0x12u, "sqxtun.2s"},
        {true,  false, 2, 0x14u, "sqxtn2.4s"},
        {false, true,  0, 0x14u, "uqxtn.8b"},
        {true,  true,  1, 0x14u, "uqxtn2.8h"},
    };

    constexpr uint64_t kSentinelLo = 0x1122334455667788ull;
    constexpr uint64_t kSentinelHi = 0x99AABBCCDDEEFF01ull;
    constexpr uint64_t kCanaryLo   = 0xCAFEBABEDEADBEEFull;
    constexpr uint64_t kCanaryHi   = 0x0123456789ABCDEFull;

    uint32_t case_idx = 0;
    uint32_t checks = 0;

    auto run_case = [&](const Form& f, const RegPair& p, const void* src_bytes) -> bool {
        const uint32_t insn = encode(f.q, f.u, f.size, f.opc, p.rn, p.rd);
        const uint32_t pc_off = case_idx * 2u;
        ++case_idx;
        if (pc_off + 2u >= code.size()) {
            std::fprintf(stderr, "FAIL: TestSimdSatNarrow code buffer exhausted\n");
            return false;
        }
        code[pc_off] = insn;
        code[pc_off + 1u] = 0xD4000001u; // svc #0

        cpu::CpuState st_jit{}, st_ref{};
        jit->InitState(st_jit, 0, kBase + static_cast<uint64_t>(pc_off) * 4ull, kStack);
        for (uint32_t v = 0; v < 32u; ++v) {
            st_jit.v[v][0] = kCanaryLo ^ (static_cast<uint64_t>(v) * 0x0101010101010101ull);
            st_jit.v[v][1] = kCanaryHi ^ (static_cast<uint64_t>(v) * 0x1010101010101010ull);
        }
        st_jit.v[p.rd][0] = kSentinelLo;
        st_jit.v[p.rd][1] = kSentinelHi;
        std::memcpy(st_jit.v[p.rn], src_bytes, 16);

        st_ref = st_jit;
        MariachiiSimdNarrowWiden(&st_ref, insn);

        // Independent scalar check for inline SQXTUN/SQXTN forms
        if (((f.opc == 0x12u && f.u) || (f.opc == 0x14u && !f.u)) && f.size <= 1u) {
            const uint64_t want_lo = f.q ? ((p.rd == p.rn) ? st_jit.v[p.rn][0] : kSentinelLo) : 0ull;
            uint8_t packed[8]{};
            if (f.size == 0u) {
                int16_t lanes[8]{};
                std::memcpy(lanes, src_bytes, 16);
                for (int i = 0; i < 8; ++i) {
                    if (f.u) {
                        const int v = lanes[i] < 0 ? 0 : (lanes[i] > 255 ? 255 : lanes[i]);
                        packed[i] = static_cast<uint8_t>(v);
                    } else {
                        const int v = lanes[i] < -128 ? -128 : (lanes[i] > 127 ? 127 : lanes[i]);
                        packed[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            } else {
                int32_t lanes[4]{};
                std::memcpy(lanes, src_bytes, 16);
                for (int i = 0; i < 4; ++i) {
                    uint16_t out_w = 0;
                    if (f.u) {
                        const int64_t v = lanes[i] < 0 ? 0 : (lanes[i] > 65535 ? 65535 : lanes[i]);
                        out_w = static_cast<uint16_t>(v);
                    } else {
                        const int64_t v = lanes[i] < -32768 ? -32768 : (lanes[i] > 32767 ? 32767 : lanes[i]);
                        out_w = static_cast<uint16_t>(static_cast<int16_t>(v));
                    }
                    std::memcpy(packed + i * 2, &out_w, 2);
                }
            }
            uint64_t packed64 = 0;
            std::memcpy(&packed64, packed, 8);
            const uint64_t ref_lo = f.q ? want_lo : packed64;
            const uint64_t ref_hi = f.q ? packed64 : 0ull;
            if (st_ref.v[p.rd][0] != ref_lo || st_ref.v[p.rd][1] != ref_hi) {
                std::fprintf(stderr, "FAIL: TestSimdSatNarrow oracle mismatch %s rn=%u rd=%u\n",
                             f.name, p.rn, p.rd);
                return false;
            }
        }

        const auto reason = jit->RunUntilHalt(st_jit);
        if (reason != cpu::HaltReason::Svc) {
            std::fprintf(stderr, "FAIL: TestSimdSatNarrow halt=%u for %s rn=%u rd=%u\n",
                         static_cast<unsigned>(reason), f.name, p.rn, p.rd);
            return false;
        }
        if (st_jit.v[p.rd][0] != st_ref.v[p.rd][0] || st_jit.v[p.rd][1] != st_ref.v[p.rd][1]) {
            std::fprintf(stderr,
                         "FAIL: TestSimdSatNarrow %s rn=%u rd=%u got={%016llx,%016llx} want={%016llx,%016llx}\n",
                         f.name, p.rn, p.rd,
                         static_cast<unsigned long long>(st_jit.v[p.rd][0]),
                         static_cast<unsigned long long>(st_jit.v[p.rd][1]),
                         static_cast<unsigned long long>(st_ref.v[p.rd][0]),
                         static_cast<unsigned long long>(st_ref.v[p.rd][1]));
            return false;
        }
        for (uint32_t v = 0; v < 32u; ++v) {
            if (v == p.rd) continue;
            if (st_jit.v[v][0] != st_ref.v[v][0] || st_jit.v[v][1] != st_ref.v[v][1]) {
                std::fprintf(stderr, "FAIL: TestSimdSatNarrow clobbered v%u on %s rn=%u rd=%u\n",
                             v, f.name, p.rn, p.rd);
                return false;
            }
        }
        ++checks;
        return true;
    };

    bool ok = true;
    for (const auto& f : forms) {
        for (const auto& p : pairs) {
            if (f.size == 0u) {
                for (const auto& vec : h_inputs) {
                    if (!run_case(f, p, vec)) { ok = false; break; }
                }
            } else if (f.size == 1u) {
                for (const auto& vec : s_inputs) {
                    if (!run_case(f, p, vec)) { ok = false; break; }
                }
            } else {
                for (const auto& vec : d_inputs) {
                    if (!run_case(f, p, vec)) { ok = false; break; }
                }
            }
            if (!ok) break;
        }
        if (!ok) break;
    }

    jit->Shutdown();
    if (!ok) return 1;
    std::printf("PASS: TestSimdSatNarrow (%u differential checks)\n", checks);
    return 0;
}

int TestArbitrateLockInvalidOwner() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::atomic<uint32_t> mem[16384]{};
    if (!k->Init(nullptr, reinterpret_cast<uint8_t*>(mem))) return 1;
    constexpr uint64_t kResultInvalidHandle = 0xE401ull;
    constexpr uint32_t kWaitBit = 0x40000000u;
    constexpr uint64_t kAddr = 0x2000ull;
    auto& word = mem[kAddr / 4u];

    auto create_thr = [&](int32_t prio, uint32_t* out_h) -> bool {
        cpu::CpuState s{};
        s.svc_num = kernel::kSvcCreateThread;
        s.x[1] = 0x1000;
        s.x[2] = 0;
        s.x[3] = 0x8000;
        s.x[4] = static_cast<uint64_t>(prio);
        s.x[5] = 0;
        if (!k->HandleSvc(s) || s.x[0] != 0) return false;
        *out_h = static_cast<uint32_t>(s.x[1]);
        return true;
    };
    auto close_h = [&](uint32_t h) -> bool {
        cpu::CpuState s{};
        s.svc_num = kernel::kSvcCloseHandle;
        s.x[0] = h;
        return k->HandleSvc(s) && s.x[0] == 0;
    };

    uint32_t temp_h = 0, reused_h = 0, waiter_h = 0;
    if (!create_thr(55, &temp_h) || !close_h(temp_h) ||
        !create_thr(55, &reused_h) || !create_thr(30, &waiter_h)) {
        std::fprintf(stderr, "FAIL: TestArbitrateLockInvalidOwner thread setup\n");
        return 1;
    }

    // Invalid/bogus, unused-slot, and closed/stale-generation handles must return 0xE401.
    const uint32_t bad_owners[] = {0x12345u, 0x301FEu, temp_h};
    for (uint32_t bad : bad_owners) {
        word.store(bad | kWaitBit, std::memory_order_release);
        cpu::CpuState s{};
        s.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (waiter_h & 0xFFu) * 0x1000ull;
        s.svc_num = kernel::kSvcArbitrateLock;
        s.x[0] = bad;
        s.x[1] = kAddr;
        s.x[2] = waiter_h;
        if (k->TryHandleFastSvc(s, 0)) {
            std::fprintf(stderr, "FAIL: TryHandleFastSvc unexpectedly accepted bad owner=0x%x\n", bad);
            return 1;
        }
        if (!k->HandleSvc(s) || s.x[0] != kResultInvalidHandle) {
            std::fprintf(stderr, "FAIL: expected 0xE401 for bad owner=0x%x, got 0x%llx\n",
                         bad, static_cast<unsigned long long>(s.x[0]));
            return 1;
        }
    }

    // If memory no longer matches (owner | wait_bit), return ResultSuccess even for a closed handle.
    word.store(0u, std::memory_order_release);
    {
        cpu::CpuState s{};
        s.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (waiter_h & 0xFFu) * 0x1000ull;
        s.svc_num = kernel::kSvcArbitrateLock;
        s.x[0] = temp_h;
        s.x[1] = kAddr;
        s.x[2] = waiter_h;
        if (!k->HandleSvc(s) || s.x[0] != 0ull) {
            std::fprintf(stderr, "FAIL: expected ResultSuccess on tag mismatch, got 0x%llx\n",
                         static_cast<unsigned long long>(s.x[0]));
            return 1;
        }
    }

    // Valid live owner handle must enqueue, inherit priority, and succeed on ArbitrateUnlock.
    cpu::CpuState owner_st{}, waiter_st{};
    owner_st.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (reused_h & 0xFFu) * 0x1000ull;
    waiter_st.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (waiter_h & 0xFFu) * 0x1000ull;
    word.store(reused_h | kWaitBit, std::memory_order_release);
    std::atomic<bool> waiter_ok{false};
    std::thread thr([&] {
        waiter_st.svc_num = kernel::kSvcArbitrateLock;
        waiter_st.x[0] = reused_h;
        waiter_st.x[1] = kAddr;
        waiter_st.x[2] = waiter_h;
        waiter_ok.store(k->HandleSvc(waiter_st) && waiter_st.x[0] == 0ull,
                        std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool inherited = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (k->CurrentThreadPriority(owner_st) == 30) {
            inherited = true;
            break;
        }
        std::this_thread::yield();
    }
    cpu::CpuState rel{};
    rel.svc_num = kernel::kSvcArbitrateUnlock;
    rel.x[0] = kAddr;
    const bool unlocked = k->HandleSvc(rel) && rel.x[0] == 0ull;
    if (!inherited || !unlocked) k->RequestStop();
    thr.join();
    if (!inherited || !unlocked || !waiter_ok.load(std::memory_order_acquire) ||
        word.load(std::memory_order_acquire) != waiter_h) {
        std::fprintf(stderr, "FAIL: TestArbitrateLockInvalidOwner live owner handoff failed "
                             "(inherited=%d unlocked=%d ok=%d word=0x%x want=0x%x)\n",
                     inherited ? 1 : 0, unlocked ? 1 : 0,
                     waiter_ok.load(std::memory_order_acquire) ? 1 : 0,
                     word.load(std::memory_order_acquire), waiter_h);
        return 1;
    }
    std::printf("PASS: TestArbitrateLockInvalidOwner\n");
    return 0;
}

// Regression test for TransferMemory & ReadGuestBuffer across both lazy heap
// (SetHeapSize -> kHeapBaseVa, e.g. hid cmd=3139 InitializeNmouse2) and
// pre-mapped NSO .bss regions (must never clobber neighboring bytes in the
// same 64 KiB unit).
int TestTransferMemoryHeapAndBss() {
    auto mem = std::make_unique<memory::GuestMemory>();
    if (!mem->Init()) {
        std::fprintf(stderr, "FAIL: GuestMemory::Init in TestTransferMemoryHeapAndBss\n");
        return 1;
    }
    auto* fastmem = mem->FastmemBase();
    auto k = std::make_unique<kernel::Microkernel>();
    if (!k->Init(nullptr, fastmem, nullptr, nullptr, nullptr, mem.get())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init in TestTransferMemoryHeapAndBss\n");
        mem->Shutdown();
        return 1;
    }

    // 1. Pre-mapped NSO .bss 64 KiB unit at 0x9d50000 with sentinel globals on both sides
    //    of a 48 KiB (0xc000) TransferMemory subrange [0x9d51000..0x9d5d000).
    constexpr uint64_t kBssBase = 0x9d50000ull;
    constexpr size_t kBssUnit = static_cast<size_t>(kBssBase / memory::kUnitSize);
    if (!mem->EnsureWarm(kBssUnit) || !mem->MapFastmemUnit(kBssBase, kBssUnit)) {
        std::fprintf(stderr, "FAIL: MapFastmemUnit for .bss in TestTransferMemoryHeapAndBss\n");
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    k->RegisterMemoryRegion(kBssBase, memory::kUnitSize, 4u /*CodeMutable*/, 3u /*RW*/);
    constexpr uint64_t kSentinelA = 0xDEADBEEFCAFEBABEull;
    constexpr uint64_t kSentinelB = 0x1122334455667788ull;
    std::memcpy(fastmem + kBssBase + 0x20u, &kSentinelA, sizeof(kSentinelA));
    std::memcpy(fastmem + kBssBase + 0xE020u, &kSentinelB, sizeof(kSentinelB));

    cpu::CpuState st{};
    st.svc_num = kernel::kSvcCreateTransferMemory;
    st.x[1] = kBssBase + 0x1000ull;
    st.x[2] = 0xc000ull;
    st.x[3] = 3u;
    if (!k->HandleSvc(st) || st.x[0] != 0ull || st.x[1] == 0ull) {
        std::fprintf(stderr, "FAIL: CreateTransferMemory(.bss) rc=0x%llx\n",
                     static_cast<unsigned long long>(st.x[0]));
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    const uint32_t bss_copy = k->CopyTransferMemory(static_cast<uint32_t>(st.x[1]), 0xc000u);
    uint64_t read_a = 0, read_b = 0;
    std::memcpy(&read_a, fastmem + kBssBase + 0x20u, sizeof(read_a));
    std::memcpy(&read_b, fastmem + kBssBase + 0xE020u, sizeof(read_b));
    if (bss_copy == 0u || read_a != kSentinelA || read_b != kSentinelB) {
        std::fprintf(stderr, "FAIL: .bss CopyTransferMemory copy=0x%x a=0x%llx b=0x%llx\n",
                     bss_copy, static_cast<unsigned long long>(read_a),
                     static_cast<unsigned long long>(read_b));
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    k->ReleaseTransferMemory(bss_copy);

    // 2. Lazy heap TransferMemory (SetHeapSize -> kHeapBaseVa) + untouched ReadGuestBuffer.
    st = {};
    st.svc_num = kernel::kSvcSetHeapSize;
    st.x[1] = 4ull * 1024ull * 1024ull;
    if (!k->HandleSvc(st) || st.x[0] != 0ull || st.x[1] != kernel::Microkernel::HeapBaseVa()) {
        std::fprintf(stderr, "FAIL: SetHeapSize rc=0x%llx va=0x%llx\n",
                     static_cast<unsigned long long>(st.x[0]),
                     static_cast<unsigned long long>(st.x[1]));
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    const uint64_t heap_tmem_va = kernel::Microkernel::HeapBaseVa() + 0x20000ull;
    st = {};
    st.svc_num = kernel::kSvcCreateTransferMemory;
    st.x[1] = heap_tmem_va;
    st.x[2] = 0xE800ull;
    st.x[3] = 3u;
    if (!k->HandleSvc(st) || st.x[0] != 0ull || st.x[1] == 0ull) {
        std::fprintf(stderr, "FAIL: CreateTransferMemory(heap) rc=0x%llx\n",
                     static_cast<unsigned long long>(st.x[0]));
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    const uint32_t heap_copy = k->CopyTransferMemory(static_cast<uint32_t>(st.x[1]), 0xc000u);
    if (heap_copy == 0u) {
        std::fprintf(stderr, "FAIL: heap CopyTransferMemory returned 0\n");
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    // Verify the lazy heap transfer memory is now resident and writable without faulting.
    std::memset(fastmem + heap_tmem_va, 0x5A, 0xc000u);
    uint8_t check_buf[16]{};
    const uint64_t untouched_heap_va = kernel::Microkernel::HeapBaseVa() + 0x100000ull;
    if (!k->ReadGuestBuffer(untouched_heap_va, check_buf, sizeof(check_buf))) {
        std::fprintf(stderr, "FAIL: ReadGuestBuffer on untouched lazy heap failed\n");
        k->Shutdown();
        mem->Shutdown();
        return 1;
    }
    k->ReleaseTransferMemory(heap_copy);
    k->Shutdown();
    mem->Shutdown();
    std::printf("PASS: TestTransferMemoryHeapAndBss\n");
    return 0;
}

int TestSwitch2OracleKernelAbi() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> mem(2u << 20, 0);
    // Place fastmem buffer at guest VA 0x100000
    uint8_t* fastmem = mem.data() - 0x100000ull;
    if (!k->Init(nullptr, fastmem)) return 1;

    // 1. SVC 0x24 (GetProcessId) & SVC 0x25 (GetThreadId)
    cpu::CpuState st{};
    st.svc_num = kernel::kSvcGetProcessId;
    st.x[1] = 0xFFFF8001ull;
    if (!k->HandleSvc(st) || st.x[0] != 0 || st.x[1] == 0) return 1;
    st.x[1] = 0xDEADu;
    if (!k->HandleSvc(st) || st.x[0] != 0xE401ull || st.x[1] != 0xDEADu) return 1;

    st.svc_num = kernel::kSvcGetThreadId;
    st.x[1] = 0xFFFF8001ull; // CUR_PROCESS must be rejected on GetThreadId!
    if (!k->HandleSvc(st) || st.x[0] != 0xE401ull || st.x[1] != 0xFFFF8001ull) return 1;
    st.x[1] = 0xFFFF8000ull; // CUR_THREAD succeeds
    if (!k->HandleSvc(st) || st.x[0] != 0 || st.x[1] == 0) return 1;

    // 2. SVC 0x29 (GetInfo) Switch 2 error precedence + preserve x1 on error
    auto gi = [&](uint32_t t, uint32_t h, uint64_t sub, uint64_t exp_rc) -> bool {
        cpu::CpuState s{};
        s.svc_num = kernel::kSvcGetInfo;
        s.x[1] = t; s.x[2] = h; s.x[3] = sub;
        if (!k->HandleSvc(s) || s.x[0] != exp_rc) return false;
        if (exp_rc != 0 && s.x[1] != t) return false;
        return true;
    };
    if (!gi(0u, 0xFFFF8001u, 0u, 0u)) return 1;
    if (!gi(0u, 0xFFFF8001u, 1u, 0xE801ull)) return 1;
    if (!gi(0u, 0u, 0u, 0xE401ull)) return 1;
    if (!gi(0u, 0u, 1u, 0xE801ull)) return 1;
    if (!gi(8u, 0u, 0u, 0u)) return 1;
    if (!gi(8u, 0xFFFF8001u, 0u, 0xE401ull)) return 1;
    if (!gi(11u, 0u, 3u, 0u)) return 1;
    if (!gi(11u, 0u, 4u, 0xE801ull)) return 1;
    if (!gi(19u, 0xFFFF8001u, 0u, 0xF001ull)) return 1;
    if (!gi(27u, 0xFFFF8001u, 1u, 0xE801ull)) return 1;
    if (!gi(27u, 0u, 1u, 0xE801ull)) return 1; // sub_id checked before invalid handle
    if (!gi(34u, 0xFFFF8001u, 1u, 0xE801ull)) return 1;
    if (!gi(34u, 0u, 1u, 0xE801ull)) return 1;
    if (!gi(35u, 0u, 0u, 0u)) return 1;
    if (!gi(36u, 0xFFFF8001u, 0u, 0u)) return 1;
    if (!gi(39u, 0xFFFF8001u, 0u, 0xF001ull)) return 1;

    // 3. WaitForAddress & SignalToAddress alignment / invalid enum validation (alignment precedes enum)
    st = {};
    st.svc_num = kernel::kSvcWaitForAddress;
    st.x[0] = 0x100001ull; st.x[1] = 2u; st.x[2] = 0u; st.x[3] = 0u;
    if (!k->HandleSvc(st) || st.x[0] != 0xCC01ull) return 1;
    st.x[0] = 0x100001ull; st.x[1] = 4u; // unaligned + invalid enum -> 0xCC01 (align before enum)
    if (!k->HandleSvc(st) || st.x[0] != 0xCC01ull) return 1;
    st.x[0] = 0x100004ull; st.x[1] = 3u; // WaitIfEqual64 requires 8-byte alignment
    if (!k->HandleSvc(st) || st.x[0] != 0xCC01ull) return 1;
    st.x[0] = 0x100000ull; st.x[1] = 4u; // aligned + invalid enum -> 0xF001
    if (!k->HandleSvc(st) || st.x[0] != 0xF001ull) return 1;

    st = {};
    st.svc_num = kernel::kSvcSignalToAddress;
    st.x[0] = 0x100002ull; st.x[1] = 0u; st.x[2] = 0u; st.x[3] = 1u;
    if (!k->HandleSvc(st) || st.x[0] != 0xCC01ull) return 1;
    st.x[0] = 0x100002ull; st.x[1] = 3u; // unaligned + invalid enum -> 0xCC01 (align before enum)
    if (!k->HandleSvc(st) || st.x[0] != 0xCC01ull) return 1;
    st.x[0] = 0x100000ull; st.x[1] = 3u; // aligned + invalid enum -> 0xF001
    if (!k->HandleSvc(st) || st.x[0] != 0xF001ull) return 1;

    // 4. WaitProcessWideKeyAtomic: sets *cv_word = 1 even on timeout_ns == 0 and preserves it on timeout
    constexpr uint64_t kMtxVa = 0x101000ull;
    constexpr uint64_t kCvVa = 0x101004ull;
    *reinterpret_cast<uint32_t*>(fastmem + kMtxVa) = 1u;
    *reinterpret_cast<uint32_t*>(fastmem + kCvVa) = 0u;
    st = {};
    st.svc_num = kernel::kSvcWaitProcessWideKeyAtomic;
    st.x[0] = kMtxVa; st.x[1] = kCvVa; st.x[2] = 1u; st.x[3] = 0ull;
    if (!k->HandleSvc(st) || st.x[0] != 0xEA01ull) return 1;
    if (*reinterpret_cast<uint32_t*>(fastmem + kCvVa) != 1u) return 1;

    // 5. WaitSynchronization: count > 64 -> 0xEE01, CUR_THREAD_HANDLE timeout & out_index behavior
    constexpr uint64_t kHVa = 0x102000ull;
    *reinterpret_cast<uint32_t*>(fastmem + kHVa) = 0xFFFF8000u;
    st = {};
    st.svc_num = kernel::kSvcWaitSynchronization;
    st.x[1] = kHVa; st.x[2] = 65u; st.x[3] = 0ull;
    if (!k->HandleSvc(st) || st.x[0] != 0xEE01ull || st.x[1] != kHVa) return 1;
    st.x[1] = kHVa; st.x[2] = 1u; st.x[3] = 0ull; // immediate timeout preserves x1
    if (!k->HandleSvc(st) || st.x[0] != 0xEA01ull || st.x[1] != kHVa) return 1;
    st.x[1] = kHVa; st.x[2] = 1u; st.x[3] = 100'000ull; // blocking timeout writes -1
    if (!k->HandleSvc(st) || st.x[0] != 0xEA01ull || st.x[1] != 0xFFFFFFFFull) return 1;

    k->Shutdown();
    std::printf("PASS: TestSwitch2OracleKernelAbi\n");
    return 0;
}

int TestCcxLocalityAndCrossCcxWakeup() {
    // 1. Validate scheduler CCX helpers (CCX 0 = cores 0..3, CCX 1 = cores 4..5).
    for (uint32_t c = 0; c < 4u; ++c) {
        if (sched::CoreCcx(c) != 0u) return 1;
    }
    if (sched::CoreCcx(4u) != 1u || sched::CoreCcx(5u) != 1u) return 1;
    if (sched::CcxCoreMask(0u) != 0x0Fu || sched::CcxCoreMask(1u) != 0x30u) return 1;
    if (sched::CoreCcx(sched::NextCoreCcxAware(2u, 0x3Full)) != 0u) return 1;
    if (sched::CoreCcx(sched::NextCoreCcxAware(2u, 0x3Full & ~0x0Full)) != 1u) return 1;
    if (sched::CoreCcx(sched::NextCoreCcxAware(4u, 0x3Full)) != 1u) return 1;
    if (sched::CoreCcx(sched::NextCoreCcxAware(4u, 0x3Full & ~0x30ull)) != 0u) return 1;

    // 2. Validate Microkernel::LockCore prefers same-CCX idle cores before crossing CCXs.
    auto k = std::make_unique<kernel::Microkernel>();
    std::vector<uint32_t> mem_vec(64u * 1024u, 0u);
    auto* fastmem = reinterpret_cast<uint8_t*>(mem_vec.data());
    if (!k->Init(nullptr, fastmem)) return 1;
    k->SetMainThreadPriority(40);

    cpu::CpuState cs[5]{};
    uint32_t cores[5]{};
    cores[0] = k->LockCore(2u, 0x3Fu, 32, cs[0]);
    if (cores[0] != 2u) { k->Shutdown(); return 1; }
    uint32_t used_mask = (1u << cores[0]);
    for (int i = 1; i < 4; ++i) {
        cores[i] = k->LockCore(2u, 0x3Fu, 32, cs[i]);
        if (sched::CoreCcx(cores[i]) != 0u || (used_mask & (1u << cores[i])) != 0u) {
            for (int j = i; j >= 0; --j) k->UnlockCore(cores[j], 32);
            k->Shutdown();
            return 1;
        }
        used_mask |= (1u << cores[i]);
    }
    if (used_mask != 0x0Fu) {
        for (int j = 3; j >= 0; --j) k->UnlockCore(cores[j], 32);
        k->Shutdown();
        return 1;
    }
    // With all of CCX 0 busy, a new thread requesting pref_core=2 spills cleanly to CCX 1.
    cores[4] = k->LockCore(2u, 0x3Fu, 32, cs[4]);
    const bool spilled_to_ccx1 = (sched::CoreCcx(cores[4]) == 1u);
    for (int j = 4; j >= 0; --j) k->UnlockCore(cores[j], 32);
    if (!spilled_to_ccx1) { k->Shutdown(); return 1; }

    // 3. Lockless WaitForAddress mismatch fast exit + empty SignalToAddress.
    constexpr uint64_t kTurnVa = 0x4000ull;
    constexpr uint64_t kLockVa = 0x4008ull;
    auto* turn_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem + kTurnVa);
    auto* lock_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem + kLockVa);
    turn_word->store(42u, std::memory_order_release);

    cpu::CpuState creator{};
    creator.svc_num = kernel::kSvcCreateThread;
    creator.x[1] = 0x1000; creator.x[2] = 0; creator.x[3] = 0x8000; creator.x[4] = 32; creator.x[5] = 1;
    if (!k->HandleSvc(creator) || creator.x[0] != 0) { k->Shutdown(); return 1; }
    const uint32_t tag_ccx0 = static_cast<uint32_t>(creator.x[1]);

    creator.svc_num = kernel::kSvcCreateThread;
    creator.x[1] = 0x1000; creator.x[2] = 0; creator.x[3] = 0x8000; creator.x[4] = 32; creator.x[5] = 4;
    if (!k->HandleSvc(creator) || creator.x[0] != 0) { k->Shutdown(); return 1; }
    const uint32_t tag_ccx1 = static_cast<uint32_t>(creator.x[1]);

    cpu::CpuState st0{}, st1{};
    st0.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (tag_ccx0 & 0xffu) * 0x1000ull;
    st0.core_id = 1u;
    st1.tpidrro_el0 = kernel::Microkernel::kThreadTlsBaseVa + (tag_ccx1 & 0xffu) * 0x1000ull;
    st1.core_id = 4u;

    st0.svc_num = kernel::kSvcWaitForAddress;
    st0.x[0] = kTurnVa; st0.x[1] = kernel::kArbWaitIfEqual; st0.x[2] = 99u; st0.x[3] = UINT64_MAX;
    if (!k->HandleSvc(st0) || st0.x[0] != 0xFA01ull) { k->Shutdown(); return 1; }

    st1.svc_num = kernel::kSvcSignalToAddress;
    st1.x[0] = kTurnVa; st1.x[1] = kernel::kSigSignal; st1.x[2] = 0; st1.x[3] = 1;
    if (!k->HandleSvc(st1) || st1.x[0] != 0) { k->Shutdown(); return 1; }

    // 4. Cross-CCX WaitForAddress / SignalToAddress ping-pong (CCX 0 core 1 <-> CCX 1 core 4).
    constexpr uint32_t kIters = 200u;
    turn_word->store(0u, std::memory_order_release);
    std::atomic<bool> failed{false};
    std::atomic<bool> watchdog_stop{false};
    std::thread watchdog([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!watchdog_stop.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                failed.store(true, std::memory_order_release);
                k->RequestStop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    std::thread th0([&] {
        for (uint32_t i = 0; i < kIters && !failed.load(std::memory_order_acquire); ++i) {
            const uint32_t my_turn = 2u * i;
            const uint32_t next_turn = my_turn + 1u;
            while (turn_word->load(std::memory_order_acquire) != my_turn &&
                   !failed.load(std::memory_order_acquire)) {
                st0.svc_num = kernel::kSvcWaitForAddress;
                st0.x[0] = kTurnVa; st0.x[1] = kernel::kArbWaitIfEqual;
                st0.x[2] = (my_turn == 0u) ? 0u : (my_turn - 1u);
                st0.x[3] = UINT64_MAX;
                if (!k->HandleSvc(st0) || (st0.x[0] != 0 && st0.x[0] != 0xFA01ull)) {
                    failed.store(true, std::memory_order_release);
                    k->RequestStop();
                    return;
                }
            }
            turn_word->store(next_turn, std::memory_order_release);
            st0.svc_num = kernel::kSvcSignalToAddress;
            st0.x[0] = kTurnVa; st0.x[1] = kernel::kSigSignal; st0.x[2] = 0; st0.x[3] = 1;
            if (!k->HandleSvc(st0) || st0.x[0] != 0) {
                failed.store(true, std::memory_order_release);
                k->RequestStop();
                return;
            }
        }
    });
    std::thread th1([&] {
        for (uint32_t i = 0; i < kIters && !failed.load(std::memory_order_acquire); ++i) {
            const uint32_t my_turn = 2u * i + 1u;
            const uint32_t next_turn = my_turn + 1u;
            while (turn_word->load(std::memory_order_acquire) != my_turn &&
                   !failed.load(std::memory_order_acquire)) {
                st1.svc_num = kernel::kSvcWaitForAddress;
                st1.x[0] = kTurnVa; st1.x[1] = kernel::kArbWaitIfEqual;
                st1.x[2] = my_turn - 1u;
                st1.x[3] = UINT64_MAX;
                if (!k->HandleSvc(st1) || (st1.x[0] != 0 && st1.x[0] != 0xFA01ull)) {
                    failed.store(true, std::memory_order_release);
                    k->RequestStop();
                    return;
                }
            }
            turn_word->store(next_turn, std::memory_order_release);
            st1.svc_num = kernel::kSvcSignalToAddress;
            st1.x[0] = kTurnVa; st1.x[1] = kernel::kSigSignal; st1.x[2] = 0; st1.x[3] = 1;
            if (!k->HandleSvc(st1) || st1.x[0] != 0) {
                failed.store(true, std::memory_order_release);
                k->RequestStop();
                return;
            }
        }
    });
    th0.join();
    th1.join();

    // 5. Cross-CCX ArbitrateLock / ArbitrateUnlock handoff loop.
    lock_word->store(0u, std::memory_order_release);
    std::atomic<uint32_t> shared_counter{0u};
    auto lock_fn = [&](cpu::CpuState& s, uint32_t tag) {
        uint32_t cur = 0u;
        if (lock_word->compare_exchange_strong(cur, tag, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
        for (;;) {
            const uint32_t expected = cur | (1u << 30);
            if ((cur & (1u << 30)) == 0u &&
                !lock_word->compare_exchange_strong(cur, expected, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
                if (cur == 0u && lock_word->compare_exchange_strong(cur, tag, std::memory_order_acq_rel,
                                                                    std::memory_order_acquire)) {
                    return true;
                }
                continue;
            }
            s.svc_num = kernel::kSvcArbitrateLock;
            s.x[0] = expected & ~(1u << 30);
            s.x[1] = kLockVa;
            s.x[2] = tag;
            if (!k->HandleSvc(s) || s.x[0] != 0) return false;
            if ((lock_word->load(std::memory_order_acquire) & ~(1u << 30)) == tag) return true;
            cur = lock_word->load(std::memory_order_acquire);
            if (cur == 0u && lock_word->compare_exchange_strong(cur, tag, std::memory_order_acq_rel,
                                                                std::memory_order_acquire)) {
                return true;
            }
        }
    };
    auto unlock_fn = [&](cpu::CpuState& s, uint32_t tag) {
        uint32_t cur = tag;
        if (lock_word->compare_exchange_strong(cur, 0u, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
        s.svc_num = kernel::kSvcArbitrateUnlock;
        s.x[0] = kLockVa;
        return k->HandleSvc(s) && s.x[0] == 0;
    };
    std::thread lx0([&] {
        for (uint32_t i = 0; i < kIters && !failed.load(std::memory_order_acquire); ++i) {
            if (!lock_fn(st0, tag_ccx0)) { failed.store(true); k->RequestStop(); return; }
            shared_counter.fetch_add(1u, std::memory_order_relaxed);
            if (!unlock_fn(st0, tag_ccx0)) { failed.store(true); k->RequestStop(); return; }
        }
    });
    std::thread lx1([&] {
        for (uint32_t i = 0; i < kIters && !failed.load(std::memory_order_acquire); ++i) {
            if (!lock_fn(st1, tag_ccx1)) { failed.store(true); k->RequestStop(); return; }
            shared_counter.fetch_add(1u, std::memory_order_relaxed);
            if (!unlock_fn(st1, tag_ccx1)) { failed.store(true); k->RequestStop(); return; }
        }
    });
    lx0.join();
    lx1.join();
    watchdog_stop.store(true, std::memory_order_release);
    watchdog.join();

    k->Shutdown();
    if (failed.load(std::memory_order_acquire) ||
        turn_word->load(std::memory_order_acquire) != 2u * kIters ||
        shared_counter.load(std::memory_order_acquire) != 2u * kIters ||
        lock_word->load(std::memory_order_acquire) != 0u) {
        return 1;
    }
    std::printf("PASS: TestCcxLocalityAndCrossCcxWakeup\n");
    return 0;
}

// Regression test for SVC 0x32 (SetThreadActivity) and SVC 0x33 (GetThreadContext3):
// Verifies cooperative safe-point pause stops guest mutator execution, GetThreadContext3
// requires paused state and returns exact live parked registers, and resume completes cleanly.
int TestSetThreadActivityAndGetContext3() {
    constexpr uint64_t kCodeBase = 0x10000000ull;
    constexpr uint64_t kDataOff = 0x4000ull; // counter at kCodeBase + 0x4000, stop_flag at +0x4008, ctx at +0x5000
    constexpr uint64_t kStackTop = kCodeBase + 0xF000ull;
    std::vector<uint8_t> mem(256u * 1024u, 0);
    auto* fastmem = mem.data() - kCodeBase;

    // Worker A64 loop:
    //   x0 = counter_va, x1 = stop_flag_va
    //   movz x19, #0xBEEF
    //   movk x19, #0xCAFE, lsl #16
    // loop:
    //   ldr  x2, [x0]
    //   add  x2, x2, #1
    //   str  x2, [x0]
    //   ldr  w3, [x1]
    //   cbz  w3, loop
    //   svc  #0x0A (ExitThread)
    const uint32_t prog[] = {
        0xD297DDF3u, // movz x19, #0xBEEF
        0xF2B95FD3u, // movk x19, #0xCAFE, lsl #16
        0xF9400002u, // ldr  x2, [x0]
        0x91000442u, // add  x2, x2, #1
        0xF9000002u, // str  x2, [x0]
        0xB9400023u, // ldr  w3, [x1]
        0x34FFFF83u, // cbz  w3, -16 (back to ldr x2, [x0])
        0xD4000141u, // svc  #0x0A (ExitThread)
    };
    std::memcpy(mem.data(), prog, sizeof(prog));

    auto jit = std::make_unique<cpu::A64Jit>();
    auto k = std::make_unique<kernel::Microkernel>();
    if (!jit->Init(fastmem, 4u << 20) || !k->Init(jit.get(), fastmem)) return 1;

    cpu::CpuState main{};
    jit->InitState(main, 0, kCodeBase, kStackTop);
    main.svc_num = kernel::kSvcCreateThread;
    main.x[1] = kCodeBase;
    main.x[2] = kCodeBase + kDataOff;
    main.x[3] = kStackTop - 0x2000ull;
    main.x[4] = 40;
    main.x[5] = 1;
    if (!k->HandleSvc(main) || main.x[0] != 0) return 1;
    const uint32_t th = static_cast<uint32_t>(main.x[1]);

    // Pass stop_flag_va in x1 via memory? Simpler: store stop_flag at counter + 8 -> patch ldr w3, [x0, #8]!
    const uint32_t ldr_w3_x0_8 = 0xB9400803u; // ldr w3, [x0, #8]
    std::memcpy(mem.data() + 5u * 4u, &ldr_w3_x0_8, 4u);

    main.svc_num = kernel::kSvcStartThread;
    main.x[0] = th;
    if (!k->HandleSvc(main) || main.x[0] != 0) return 1;

    auto* counter = reinterpret_cast<std::atomic<uint64_t>*>(mem.data() + kDataOff);
    auto* stop_flag = reinterpret_cast<std::atomic<uint32_t>*>(mem.data() + kDataOff + 8u);
    const auto t0 = std::chrono::steady_clock::now();
    while (counter->load(std::memory_order_acquire) < 64ull) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
            k->RequestStop();
            k->Shutdown();
            return 1;
        }
        std::this_thread::yield();
    }

    // 1. GetThreadContext3 while running MUST fail with ResultInvalidState (0xFA01).
    const uint64_t ctx_va = kCodeBase + 0x5000ull;
    main.svc_num = kernel::kSvcGetThreadContext3;
    main.x[0] = ctx_va;
    main.x[1] = th;
    if (!k->HandleSvc(main) || main.x[0] != 0xFA01u) {
        k->RequestStop();
        k->Shutdown();
        return 1;
    }

    // 2. SetThreadActivity(self, Paused) MUST fail with ResultBusy (0xE801).
    main.svc_num = kernel::kSvcSetThreadActivity;
    main.x[0] = 0xFFFF8000u;
    main.x[1] = 1u;
    if (!k->HandleSvc(main) || main.x[0] != 0xE801u) {
        k->RequestStop();
        k->Shutdown();
        return 1;
    }

    // 3. Pause worker via SetThreadActivity(th, 1).
    main.svc_num = kernel::kSvcSetThreadActivity;
    main.x[0] = th;
    main.x[1] = 1u;
    if (!k->HandleSvc(main) || main.x[0] != 0) {
        k->RequestStop();
        k->Shutdown();
        return 1;
    }

    // 4. Verify worker completely stopped mutating guest memory while paused!
    const uint64_t c_paused = counter->load(std::memory_order_acquire);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const uint64_t c_after = counter->load(std::memory_order_acquire);
    if (c_after != c_paused) {
        std::fprintf(stderr, "FAIL: TestSetThreadActivityAndGetContext3 mutated while paused (%llu -> %llu)\n",
                     static_cast<unsigned long long>(c_paused), static_cast<unsigned long long>(c_after));
        k->RequestStop();
        k->Shutdown();
        return 1;
    }

    // 5. GetThreadContext3 while paused MUST succeed and return exact parked X19, SP, and PC!
    std::memset(mem.data() + 0x5000u, 0, 0x320);
    main.svc_num = kernel::kSvcGetThreadContext3;
    main.x[0] = ctx_va;
    main.x[1] = th;
    if (!k->HandleSvc(main) || main.x[0] != 0) {
        k->RequestStop();
        k->Shutdown();
        return 1;
    }
    uint64_t reg_x19 = 0, reg_sp = 0, reg_pc = 0;
    std::memcpy(&reg_x19, mem.data() + 0x5000u + 19u * 8u, 8u);
    std::memcpy(&reg_sp, mem.data() + 0x5000u + 0xF8u, 8u);
    std::memcpy(&reg_pc, mem.data() + 0x5000u + 0x100u, 8u);
    if (reg_x19 != 0xCAFEBEEFull || reg_sp != kStackTop - 0x2000ull ||
        reg_pc < kCodeBase || reg_pc >= kCodeBase + sizeof(prog)) {
        std::fprintf(stderr, "FAIL: TestSetThreadActivityAndGetContext3 bad ctx x19=0x%llx sp=0x%llx pc=0x%llx\n",
                     static_cast<unsigned long long>(reg_x19), static_cast<unsigned long long>(reg_sp),
                     static_cast<unsigned long long>(reg_pc));
        k->RequestStop();
        k->Shutdown();
        return 1;
    }

    // 6. Resume worker, verify counter advances, then signal stop and wait for clean exit.
    main.svc_num = kernel::kSvcSetThreadActivity;
    main.x[0] = th;
    main.x[1] = 0u;
    if (!k->HandleSvc(main) || main.x[0] != 0) {
        k->RequestStop();
        k->Shutdown();
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    while (counter->load(std::memory_order_acquire) <= c_after + 32ull) {
        if (std::chrono::steady_clock::now() - t1 > std::chrono::seconds(2)) {
            k->RequestStop();
            k->Shutdown();
            return 1;
        }
        std::this_thread::yield();
    }
    stop_flag->store(1u, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    k->RequestStop();
    k->Shutdown();
    std::printf("PASS: TestSetThreadActivityAndGetContext3\n");
    return 0;
}

// Verifies that a higher-priority multi-core thread running on Core 1 gets preempted to
// migrate onto an idle allowed core when a lower-priority pinned Core-1 waiter arrives.
int TestHigherPrioMultiCoreMigratesForPinnedWaiter() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy(64 * 1024, 0);
    if (!k->Init(nullptr, dummy.data())) return 1;

    cpu::CpuState st_hi{}, st_lo{};
    int32_t p_hi = 32;
    const uint32_t c_hi = k->LockCore(1, 0x3Fu, 32, st_hi, &p_hi);
    if (c_hi != 1u) return 1;

    std::atomic<bool> lo_got_core{false};
    std::thread thr_lo([&] {
        int32_t p_lo = 44;
        const uint32_t c_lo = k->LockCore(1, 1ull << 1, 44, st_lo, &p_lo);
        if (c_lo == 1u) lo_got_core.store(true, std::memory_order_release);
        k->UnlockCore(c_lo, p_lo);
    });

    const auto t0 = std::chrono::steady_clock::now();
    while (!k->CorePreemptRequested(1) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1)) {
        std::this_thread::yield();
    }
    const bool preempted = k->CorePreemptRequested(1);
    k->UnlockCore(c_hi, p_hi);
    const uint32_t c_migrated = k->LockCore(sched::NextCoreCcxAware(c_hi, 0x3Fu), 0x3Fu, 32, st_hi, &p_hi);
    thr_lo.join();
    k->UnlockCore(c_migrated, p_hi);
    k->Shutdown();
    if (!preempted || !lo_got_core.load(std::memory_order_acquire) || c_migrated == 1u) {
        std::fprintf(stderr, "FAIL: TestHigherPrioMultiCoreMigratesForPinnedWaiter preempt=%d lo=%d c_mig=%u\n",
                     preempted ? 1 : 0, lo_got_core.load() ? 1 : 0, c_migrated);
        return 1;
    }
    std::printf("PASS: TestHigherPrioMultiCoreMigratesForPinnedWaiter\n");
    return 0;
}

// Regression test for unaligned 4 KiB svcMapPhysicalMemory / svcUnmapPhysicalMemory cycles,
// tracked-unit re-warming when a fastmem PTE was reserved PROT_NONE, and >256 MiB lazy-range
// coherence over previously tracked eager units.
int TestUnalignedPhysRemapAndLargeLazyCoherence() {
    auto mem = std::make_unique<memory::GuestMemory>();
    if (!mem->Init()) {
        std::fprintf(stderr, "FAIL: TestUnalignedPhysRemapAndLargeLazyCoherence GuestMemory::Init\n");
        return 1;
    }
    auto* const fastmem = mem->FastmemBase();
    auto jit = std::make_unique<cpu::A64Jit>();
    if (!jit->Init(fastmem, 4u << 20, 0x10000000ull)) {
        std::fprintf(stderr, "FAIL: TestUnalignedPhysRemapAndLargeLazyCoherence A64Jit::Init\n");
        mem->Shutdown();
        return 1;
    }
    auto k = std::make_unique<kernel::Microkernel>();
    if (!k->Init(jit.get(), fastmem, nullptr, nullptr, nullptr, mem.get())) {
        std::fprintf(stderr, "FAIL: TestUnalignedPhysRemapAndLargeLazyCoherence Microkernel::Init\n");
        jit->Shutdown();
        mem->Shutdown();
        return 1;
    }

    auto call_svc = [&](uint32_t svc, uint64_t a0, uint64_t a1, uint64_t a2 = 0) -> uint64_t {
        cpu::CpuState st{};
        st.svc_num = svc;
        st.x[0] = a0;
        st.x[1] = a1;
        st.x[2] = a2;
        if (!k->HandleSvc(st)) return UINT64_MAX;
        return st.x[0];
    };

    // 1) Shared 64 KiB boundary unit: keep [base, base+0xb000) resident while repeatedly mapping
    //    and unmapping unaligned [base+0xb000, base+0x8c000), and verify recovery even if the
    //    shared unit's fastmem PTE was reserved PROT_NONE before a remap.
    constexpr uint64_t kEdgeUnit = 0x31faa0000ull;
    constexpr uint64_t kNeighborSz = 0xb000ull;
    constexpr uint64_t kUnalignedVa = kEdgeUnit + kNeighborSz;
    constexpr uint64_t kUnalignedSz = 0x81000ull;
    bool ok = (call_svc(kernel::kSvcMapPhysicalMemory, kEdgeUnit, kNeighborSz) == 0u);
    if (ok) {
        std::memset(fastmem + kEdgeUnit, 0xA5, kNeighborSz);
        ok = (call_svc(kernel::kSvcMapPhysicalMemory, kUnalignedVa, kUnalignedSz) == 0u);
    }
    if (ok) {
        std::memset(fastmem + kUnalignedVa, 0x5A, kUnalignedSz);
        ok = (call_svc(kernel::kSvcUnmapPhysicalMemory, kUnalignedVa, kUnalignedSz) == 0u);
    }
    // Simulate a reserved PROT_NONE fastmem PTE on the still-tracked boundary unit before remap.
    if (ok) {
        ok = mem->ReserveFastmemRange(kEdgeUnit, memory::kUnitSize) &&
             (call_svc(kernel::kSvcMapPhysicalMemory, kUnalignedVa, kUnalignedSz) == 0u);
    }
    if (ok) {
        for (size_t i = 0; i < kNeighborSz; i += 0x1000u) {
            if (fastmem[kEdgeUnit + i] != 0xA5) ok = false;
        }
        for (size_t i = 0; i < 0x5000u; i += 0x1000u) {
            if (fastmem[kUnalignedVa + i] != 0x00) ok = false;
        }
        ok = ok &&
             (call_svc(kernel::kSvcUnmapPhysicalMemory, kUnalignedVa, kUnalignedSz) == 0u) &&
             (call_svc(kernel::kSvcUnmapPhysicalMemory, kEdgeUnit, kNeighborSz) == 0u);
    }

    // 2) > 256 MiB lazy physical mapping (num_units > 4096) over a VA whose region was previously
    //    mapped & unmapped must evict tracked_unit_vas_ so subsequent unmap + unaligned remap
    //    never hits a stale tracked entry pointing at a PROT_NONE fastmem PTE.
    constexpr uint64_t kBigBase = 0x340000000ull;
    constexpr uint64_t kBigSize = 300ull << 20; // 4800 units > 4096
    constexpr uint64_t kInnerVa = kBigBase + 0x1000000ull;
    if (ok) {
        ok = (call_svc(kernel::kSvcMapPhysicalMemory, kInnerVa, 0x40000ull) == 0u) &&
             (call_svc(kernel::kSvcUnmapPhysicalMemory, kInnerVa, 0x40000ull) == 0u) &&
             (call_svc(kernel::kSvcMapPhysicalMemory, kBigBase, kBigSize) == 0u) &&
             (call_svc(kernel::kSvcUnmapPhysicalMemory, kBigBase, kBigSize) == 0u) &&
             (call_svc(kernel::kSvcMapPhysicalMemory, kInnerVa + 0xb000ull, kUnalignedSz) == 0u);
        if (ok) {
            fastmem[kInnerVa + 0xb000ull] = 0x3C;
            ok = (fastmem[kInnerVa + 0xb000ull] == 0x3C) &&
                 (call_svc(kernel::kSvcUnmapPhysicalMemory, kInnerVa + 0xb000ull, kUnalignedSz) == 0u);
        }
    }

    k->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    if (!ok) {
        std::fprintf(stderr, "FAIL: TestUnalignedPhysRemapAndLargeLazyCoherence\n");
        return 1;
    }
    std::printf("PASS: TestUnalignedPhysRemapAndLargeLazyCoherence\n");
    return 0;
}

int TestResetSignalVsClearEvent() {
    auto k = std::make_unique<kernel::Microkernel>();
    std::vector<uint8_t> dummy(64u * 1024u, 0u);
    if (!k->Init(nullptr, dummy.data())) return 1;

    constexpr uint32_t kEv = 0x5000bu;
    bool ok = true;

    auto run_path = [&](bool fast, uint32_t svc, uint32_t h, uint64_t expected) {
        cpu::CpuState st{};
        st.svc_num = svc;
        st.x[0] = h;
        const bool handled = fast ? k->TryHandleFastSvc(st, 0u) : k->HandleSvc(st);
        if (!handled || st.x[0] != expected) {
            std::fprintf(stderr,
                         "FAIL: TestResetSignalVsClearEvent fast=%d svc=0x%x h=0x%x got=0x%llx exp=0x%llx\n",
                         fast ? 1 : 0, svc, h, static_cast<unsigned long long>(st.x[0]),
                         static_cast<unsigned long long>(expected));
            ok = false;
        }
    };

    for (bool fast : {true, false}) {
        // 1. Unsignaled event: ResetSignal -> ResultInvalidState (0xFA01), ClearEvent -> Success (0).
        run_path(fast, kernel::kSvcResetSignal, kEv, 0xFA01ull);
        run_path(fast, kernel::kSvcClearEvent, kEv, 0ull);

        // 2. Signaled event: first ResetSignal clears & returns 0; second returns 0xFA01.
        run_path(fast, kernel::kSvcSignalEvent, kEv, 0ull);
        run_path(fast, kernel::kSvcResetSignal, kEv, 0ull);
        run_path(fast, kernel::kSvcResetSignal, kEv, 0xFA01ull);

        // 3. Signaled event cleared by ClearEvent: ClearEvent returns 0; subsequent ResetSignal returns 0xFA01.
        run_path(fast, kernel::kSvcSignalEvent, kEv, 0ull);
        run_path(fast, kernel::kSvcClearEvent, kEv, 0ull);
        run_path(fast, kernel::kSvcResetSignal, kEv, 0xFA01ull);

        // 4. Invalid handles -> 0xE401; current-process pseudo-handle on ResetSignal -> 0xFA01.
        run_path(fast, kernel::kSvcClearEvent, 0u, 0xE401ull);
        run_path(fast, kernel::kSvcClearEvent, 0x1234u, 0xE401ull);
        run_path(fast, kernel::kSvcResetSignal, 0u, 0xE401ull);
        run_path(fast, kernel::kSvcResetSignal, 0x1234u, 0xE401ull);
        run_path(fast, kernel::kSvcResetSignal, 0xFFFF8001u, 0xFA01ull);
    }

    k->Shutdown();
    if (!ok) return 1;
    std::printf("PASS: TestResetSignalVsClearEvent\n");
    return 0;
}

} // namespace

int RunCoreSchedSelfTest() {
    if (!gpu::PresentShutdownTest::Run()) {
        std::fprintf(stderr, "FAIL: shutdown did not drain pending presents before detaching callbacks\n");
        return 1;
    }
    if (TestHomebrewIdentity() != 0) return 1;
    if (TestMainBatchWake() != 0) return 1;
    if (TestAddressHandoff() != 0) return 1;
    if (!kernel::ConditionWakeTest::Run()) {
        std::fprintf(stderr, "FAIL: ConditionWakeTest\n");
        return 1;
    }
    std::printf("PASS: ConditionWakeTest\n");
    if (TestMutexHandoff() != 0) return 1;
    if (TestArbitrateLockInvalidOwner() != 0) return 1;
    if (TestTransferMemoryHeapAndBss() != 0) return 1;
    if (TestSwitch2OracleKernelAbi() != 0) return 1;
    if (TestDirectWakeSeparateCvs() != 0) return 1;
    if (TestLargeBssLayoutAndHighPc() != 0) return 1;
    if (TestSimdSatNarrow() != 0) return 1;
    if (TestAltCoreStealWakeup() != 0) return 1;
    if (TestYieldPreemptedAltCoreSteal() != 0) return 1;
    if (TestEqualPrioIdleCoreMigration() != 0) return 1;
    if (TestEqualPrioYieldHandoff() != 0) return 1;
    if (TestSleepThreadDeadline() != 0) return 1;
    if (TestForceStarveYieldRescuesLowerPrio(false) != 0) return 1;
    if (TestForceStarveYieldRescuesLowerPrio(true) != 0) return 1;
    if (TestSetThreadCoreMaskMigratesWaiter() != 0) return 1;
    if (TestEqualPrioPreemptedNoStarvation() != 0) return 1;
    if (TestStarveRescueGrantsGraceSlice() != 0) return 1;
    if (TestMultiTierStarveRescue() != 0) return 1;
    if (TestCcxLocalityAndCrossCcxWakeup() != 0) return 1;
    if (TestSetThreadActivityAndGetContext3() != 0) return 1;
    if (TestHigherPrioMultiCoreMigratesForPinnedWaiter() != 0) return 1;
    if (TestUnalignedPhysRemapAndLargeLazyCoherence() != 0) return 1;
    if (TestResetSignalVsClearEvent() != 0) return 1;
    return 0;
}

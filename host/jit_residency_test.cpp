// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sys/mman.h>
#include <thread>

using namespace mariachii::cpu;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int CheckPatchReplacement() {
    a64_jit_internal::PatchCache<uint32_t, 8> cache;
    cache.Init();
    for (uint32_t i = 0; i < 8; ++i) cache.GetOrInsert(i) = i + 1;
    CHECK(cache.GetOrInsert(3) == 4);
    CHECK(cache.GetOrInsert(8) == 0);
    CHECK(cache.Take(0) == 0);
    CHECK(cache.Take(3) == 4 && cache.Take(3) == 0);
    cache.GetOrInsert(9) = 10;
    CHECK(cache.Take(1) == 2 && cache.Take(9) == 10);
    cache.Clear();
    CHECK(cache.Take(2) == 0 && cache.GetOrInsert(2) == 0);
    return 0;
}

#ifndef MARIACHII_PUBLIC_BUILD
static int CheckWarmDispatch(A64Jit& jit, uint32_t* code, uint64_t base, bool profile) {
    constexpr size_t entries = 256;
    for (size_t i = 0; i < entries; ++i) {
        code[2*i] = 0x91000400u;
        code[2*i+1] = 0xd4000001u;
        CHECK(jit.GetOrCompile(base + i * 8));
        jit.NoteWarmedBlockCompiled(base + i * 8);
    }
    // An unused warm block keeps tracking active throughout the test.
    jit.NoteWarmedBlockCompiled(base + (1u << 20));
    const size_t iterations = profile ? 250000 : entries;
    std::array<std::thread, 4> cores;
    std::atomic<bool> failed{false};
    const auto start = std::chrono::steady_clock::now();
    for (auto& core : cores) {
        core = std::thread([&] {
            for (size_t i = 0; i < iterations; ++i) {
                if (!jit.GetOrCompile(base + (i % entries) * 8)) failed = true;
            }
        });
    }
    for (auto& core : cores) core.join();
    CHECK(!failed && jit.WarmedBlocksExecuted() == entries);
    if (profile) {
        std::printf("JIT warm dispatch %zu lookups in %.3f ms\n", iterations * cores.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    CpuState st{};
    jit.InitState(st, 0, base, base + (2u << 20));
    for (size_t i = 0; i < entries; ++i) {
        st.pc = base + i * 8;
        CHECK(jit.RunUntilHalt(st) == HaltReason::Svc);
        CHECK(st.mcrash_pc_idx == i + 1);
        CHECK(st.mcrash_pc_ring[i % CpuState::kMcrashPcRingEntries] == base + i * 8);
    }
    if (!profile) {
        CHECK(jit.ReclaimColdCacheNow());
        jit.NoteWarmedBlockExecuted(base + (1u << 20));
        CHECK(jit.WarmedBlocksExecuted() == entries);
    }
    return 0;
}
#endif

// Exercise both forward references and direct chains beyond the patch table
// limits. Check old and new callers on either side of a Tier-2 invalidation.
static int ProfilePatches() {
    constexpr uint64_t base = 0x08000000;
    constexpr size_t count = 131072 + 128, bytes = 4u << 20, target = count * 4;
    auto* code = static_cast<uint32_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(code != MAP_FAILED);
    auto jit = std::make_unique<A64Jit>();
    auto* fast = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(code) - base);
    CHECK(jit->Init(fast, 96u << 20, base + bytes));
    for (size_t i = 0; i < count; ++i) {
        code[4*i] = 0x91000400u; // add x0, x0, #1
        code[4*i+1] = 0x91000800u;
        code[4*i+2] = 0x14000000u | static_cast<uint32_t>(target + i - (4*i + 2));
        code[target + i] = 0xd4000001u; // svc #0
    }
    for (unsigned pass = 0; pass < 2; ++pass) {
        if (pass) {
            for (size_t i = 0; i < count; ++i) CHECK(jit->GetOrCompile(base + (target + i) * 4));
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        double worst = 0, boundary = 0;
        size_t peak = 0;
        for (size_t i = 0; i < count; i += 64) {
            const auto before = Clock::now();
            for (size_t j = i; j < i + 64; ++j) CHECK(jit->GetOrCompile(base + j * 16));
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - before).count();
            if (ms > worst) { worst = ms; peak = i; }
            if (i == 65536 || i == 131072) boundary = std::max(boundary, ms);
        }
        std::printf("JIT %s total=%.3f ms worst64=%.3f ms at %zu boundary=%.3f ms\n", pass ? "direct" : "forward",
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count(), worst, peak, boundary);
        for (size_t i : {0u, 65535u, 65536u, 131071u, 131072u, 131199u}) {
            const auto dest = base + (target + i) * 4;
            CHECK(jit->GetOrCompile(dest));
            CHECK(jit->CompileRegionTier2(dest));
            for (int phase = 0; phase < 2; ++phase) {
                CpuState st{};
                jit->InitState(st, 0, base + i * 16, base + bytes);
                st.x[0] = i;
                CHECK(jit->RunUntilHalt(st) == HaltReason::Svc);
                CHECK(st.x[0] == i + 3 && st.pc == dest + 4);
                if (!phase) CHECK(jit->InvalidateCache(1));
            }
        }
        CHECK(jit->ReclaimColdCacheNow());
    }
    jit->Shutdown();
    CHECK(munmap(code, bytes) == 0);
    return 0;
}

// Exercise thunks at distinct guest addresses, including a mismatched native
// return stack, an indirect call that resumes locally and a chain across epochs.
int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--profile-patches") == 0) return ProfilePatches();
    CHECK(CheckPatchReplacement() == 0);
    constexpr size_t count = 8192, stride = 16;
    constexpr size_t bytes = 2u << 20;
    constexpr uint64_t base = 0x08000000;
    constexpr uint32_t svc = 0xd4000001, ret = 0xd65f03c0;
    auto* code = static_cast<uint32_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(code != MAP_FAILED);
    auto jit = std::make_unique<A64Jit>();
    auto* fast = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(code) - base);
    CHECK(jit->Init(fast, 16u << 20, base + bytes));
    const uint64_t prefix = jit->GetStats().code_bytes;
#ifndef MARIACHII_PUBLIC_BUILD
    const bool profile = argc == 2 && std::strcmp(argv[1], "--profile-dispatch") == 0;
    CHECK(CheckWarmDispatch(*jit, code, base, profile) == 0);
    if (profile) {
        jit->Shutdown();
        CHECK(munmap(code, bytes) == 0);
        return 0;
    }
#endif
    for (unsigned epoch = 0; epoch < 3; ++epoch) {
        for (size_t i = 0; i < count; ++i) {
            auto* p = code + i * stride;
            p[0] = 0x91000400u; // add x0, x0, #1
            switch ((i + epoch) % 6) {
            case 0: p[1] = ret; break;
            case 1: p[1] = 0xd61f00c0; break; // br x6
            case 2: p[1] = 0x14000007; break; // b +28
            case 3: p[1] = 0xd63f00c0; break; // blr x6
            case 4: p[1] = 0x94000007; break; // bl +28
            default: p[1] = svc; break;
            }
            p[2] = 0x91000800u; // add x0, x0, #2
            p[3] = svc;
            p[8] = (i + epoch) % 6 == 4 ? 0x910013deu : 0x91001000u; // add x30,#4 or x0,#4
            p[9] = (i + epoch) % 6 >= 3 ? ret : svc;
        }
        const auto start = std::chrono::steady_clock::now();
        for (unsigned pass = 0; pass < 3; ++pass) {
            for (size_t i = 0; i < count; ++i) {
                const size_t n = (pass == 1) ? count - i - 1 : i;
                const uint64_t pc = base + n * stride * sizeof(uint32_t);
                CpuState state{};
                jit->InitState(state, n & 3u, pc, base + bytes);
                state.x[6] = pc + 32;
                state.x[30] = pc + 8;
                state.x[0] = n;
                CHECK(jit->RunUntilHalt(state) == HaltReason::Svc);
                constexpr uint64_t adds[] = {3, 5, 5, 7, 1, 1};
                CHECK(state.x[0] == n + adds[(n + epoch) % 6]);
            }
        }
        const auto used = jit->GetStats().code_bytes - prefix;
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("JIT epoch %u, %zu sites, %llu bytes, %.2f ms\n", epoch, count,
                    static_cast<unsigned long long>(used), std::chrono::duration<double, std::milli>(elapsed).count());
        CHECK(used > 0 && used < count * 256u);
        CHECK(jit->ReclaimColdCacheNow() == used);
        CHECK(jit->GetStats().code_bytes == prefix);
    }
    // Exceed the bounded patch list for two distant destinations. Late
    // branches must still hit the dispatch table and preserve their PCs.
    constexpr size_t target = bytes / 8, sources = 256;
    for (unsigned epoch = 0; epoch < 2; ++epoch) {
        for (size_t i = 0; i < 2; ++i) {
            code[target + i * stride] = (i ^ epoch) ? 0x91000800u : 0x91000400u;
            code[target + i * stride + 1] = svc;
        }
        for (size_t i = 0; i < sources; ++i) {
            const size_t delta = target + (i % 2) * stride - i * stride;
            code[i * stride] = 0x14000000u | static_cast<uint32_t>(delta);
            CHECK(jit->GetOrCompile(base + i * stride * 4));
        }
        for (size_t n = 0; n < sources; ++n) {
            const size_t i = sources - n - 1;
            CpuState st{};
            jit->InitState(st, 0, base + i * stride * 4, base + bytes);
            st.x[0] = i;
            CHECK(jit->RunUntilHalt(st) == HaltReason::Svc);
            CHECK(st.x[0] == i + 1 + ((i % 2) ^ epoch));
            CHECK(st.pc == base + (target + (i % 2) * stride + 2) * 4);
        }
        volatile uint32_t preempt = 1;
        jit->SetCorePreempt(0, true);
        for (size_t i = sources; i < sources + 32; ++i) {
            auto* p = code + i * stride;
            p[0] = 0x91000400u; // add x0, x0, #1
            p[1] = 0xf1000421u; // subs x1, x1, #1
            p[2] = 0x54ffffc1u; // b.ne -8
            p[3] = svc;
            CpuState st{};
            const auto pc = base + i * stride * 4;
            jit->InitState(st, 0, pc, base + bytes);
            st.preempt_ptr = &preempt;
            st.x[1] = 5;
            CHECK(jit->RunUntilHalt(st) == HaltReason::SliceDone && st.pc == pc);
        }
        jit->SetCorePreempt(0, false);
        CHECK(jit->ReclaimColdCacheNow() && jit->GetStats().code_bytes == prefix);
    }
    jit->Shutdown();
    CHECK(munmap(code, bytes) == 0);
    return ProfilePatches();
}

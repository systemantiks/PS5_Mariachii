// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "memory/guest_memory.h"
#include "memory/idle_page.h"
#include "memory/scene_residency.h"
#include "platform/hot_config.h"
#include "platform/memory_account.h"

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            return false;                                                         \
        }                                                                         \
    } while (0)

namespace mariachii::memory {

struct ResidencyUnitTest {
    static constexpr uint64_t kBase = 0x100000000ull;
    static constexpr size_t kFirst = 64u;
    static constexpr size_t kPages = 64u;

    static void FillPattern(uint8_t* dst, size_t page_id) {
        // Compressible yet uniquely keyed 64 KiB payload so Flex-Zstd packing succeeds reliably.
        for (size_t i = 0; i < kUnitSize; ++i) {
            dst[i] = static_cast<uint8_t>(((page_id * 37u) + (i >> 6)) & 0xFFu);
        }
        std::memcpy(dst, &page_id, sizeof(page_id));
        const uint64_t tail_tag = 0xA55A000000000000ull | page_id;
        std::memcpy(dst + kUnitSize - sizeof(tail_tag), &tail_tag, sizeof(tail_tag));
    }

    static bool InjectPackedFlex(GuestMemory& mem, size_t page, size_t slot_idx, const uint8_t* raw64k) {
        const size_t u = kFirst + page;
        std::vector<uint8_t> comp(ZSTD_compressBound(kUnitSize));
        const size_t csz = ZSTD_compress(comp.data(), comp.size(), raw64k, kUnitSize, 1);
        CHECK(!ZSTD_isError(csz) && csz > 0u && csz <= PackedSlab::kMaxPayload);
        uint8_t* copy = static_cast<uint8_t*>(std::malloc(csz));
        CHECK(copy != nullptr);
        std::memcpy(copy, comp.data(), csz);

        auto& slot = mem.packed_slots_[slot_idx];
        slot.data = copy;
        slot.size = static_cast<uint32_t>(csz);
        slot.slab_idx = GuestMemory::kFlexSlabMalloc;
        slot.state.store(1u, std::memory_order_release);

        mem.packed_bytes_.fetch_add(csz, std::memory_order_relaxed);
        mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t pw = (static_cast<uint64_t>(slot_idx) << GuestMemory::kPhysShift) |
                            static_cast<uint64_t>(UnitState::Packed);
        mem.unit_table_[u].store(pw, std::memory_order_release);
        return true;
    }

    static bool TestPrefetchResidency() {
        constexpr uint64_t mib = 1ull << 20;
        mariachii_host_set_dm_pool_bytes(1024ull * mib);
        platform::UpdateCachedDmStats(1024ull * mib, 1024ull * mib, 1024ull * mib);

        GuestMemory mem;
        CHECK(mem.Init());
        // Stop packer thread for deterministic state control while keeping stock + prefetch threads active.
        mem.SetPackerMode(2u);
        mem.SetLazyFastmemRange(kBase, kPages * kUnitSize, kFirst);

        // Wait briefly for stock thread to stock well above kPrefetchMinStockUnits so warming 6+ units never trips the reserve floor.
        for (int i = 0; i < 500 && mem.StockCount() < GuestMemory::kPrefetchMinStockUnits + 64u; ++i) {
            usleep(1000);
        }
        CHECK(mem.StockCount() >= GuestMemory::kPrefetchMinStockUnits + 64u);

        std::vector<uint8_t> expected(kUnitSize);
        std::vector<uint8_t> scratch(kUnitSize);

        // 1. Coalescing, deduplication & stale-epoch cancellation while worker is paused by demand fault.
        for (size_t p = 0; p < 12u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(InjectPackedFlex(mem, p, p, expected.data()));
        }
        // Hold fault_active_ so queued items stay in prefetch_q_ for coalescing & cancellation assertions.
        mem.fault_active_.store(1u, std::memory_order_release);
        const uint64_t ep0 = mem.CurrentPrefetchEpoch();
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 3u, 2u, ep0));
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 2u, 4u, 1u, ep0)); // overlaps/adjacent -> coalesced to [0..6) prio 1
        CHECK(mem.residency_.prefetch_enqueued.load(std::memory_order_relaxed) == 1u);
        CHECK(mem.residency_.prefetch_coalesced.load(std::memory_order_relaxed) >= 1u);

        // Stale epoch rejected immediately.
        const uint64_t canc_before = mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed);
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 6u, 2u, 1u, ep0 + 99u));
        CHECK(mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed) == canc_before + 1u);

        // CancelPendingPrefetch bumps epoch and drops queued requests.
        mem.CancelPendingPrefetch();
        CHECK(mem.CurrentPrefetchEpoch() == ep0 + 1u);
        CHECK(mem.residency_.prefetch_cancelled.load(std::memory_order_relaxed) >= canc_before + 2u);

        // 2. Demand preemption under low DM (< 512 MiB) & recovery when headroom returns.
        mem.fault_active_.store(0u, std::memory_order_release);
        mariachii_host_set_dm_pool_bytes(384ull * mib);
        platform::UpdateCachedDmStats(384ull * mib, 256ull * mib, 128ull * mib);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 2u, 1u));
        for (int i = 0; i < 300 && mem.residency_.prefetch_preempted.load(std::memory_order_relaxed) == 0u; ++i) {
            usleep(1000);
        }
        CHECK(mem.residency_.prefetch_preempted.load(std::memory_order_relaxed) >= 1u);
        CHECK(mem.GetUnitState(kFirst + 0u) == UnitState::Packed);

        // Restore healthy DM headroom and asynchronously decompress Packed Flex units [0..6).
        mariachii_host_set_dm_pool_bytes(1024ull * mib);
        platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);
        CHECK(mem.PrefetchFastmemRange(mem.FastmemBase() + kBase, 6u * kUnitSize, 0u));
        for (int i = 0; i < 1000; ++i) {
            bool all_warm = true;
            for (size_t p = 0; p < 6u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
            if (all_warm) break;
            usleep(1000);
        }
        for (size_t p = 0; p < 6u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            const uint8_t* ptr = mem.ReadFastmemNoUnpack(
                mem.FastmemBase() + kBase + p * kUnitSize, kUnitSize,
                scratch.data(), scratch.size(), nullptr, nullptr);
            CHECK(ptr == mem.FastmemBase() + kBase + p * kUnitSize); // zero-copy Warm hit!
            CHECK(std::memcmp(ptr, expected.data(), kUnitSize) == 0);
        }
        const auto st_after_pack = mem.GetFaultStats();
        CHECK(st_after_pack.prefetch_warmed >= 6u);
        CHECK(st_after_pack.prefetch_useful >= 6u);

        // 3. Parked rewarm via predictive prefetch.
        CHECK(mem.CoolRange(kFirst + 0u, 4u) == 4u);
        for (size_t p = 0; p < 4u; ++p) CHECK(mem.GetUnitState(kFirst + p) == UnitState::Parked);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 0u, 4u, 1u));
        for (int i = 0; i < 1000; ++i) {
            bool all_warm = true;
            for (size_t p = 0; p < 4u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
            if (all_warm) break;
            usleep(1000);
        }
        for (size_t p = 0; p < 4u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }

        // 4. Sequential stride detector: 2 consecutive faults (p=6, p=7) trigger prefetch of p=8..11.
        CHECK(mem.EnsureWarm(kFirst + 6u, kBase + 6u * kUnitSize));
        CHECK(mem.EnsureWarm(kFirst + 7u, kBase + 7u * kUnitSize));
        for (int i = 0; i < 1000; ++i) {
            bool stride_warm = true;
            for (size_t p = 8u; p < 12u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    stride_warm = false;
                    break;
                }
            }
            if (stride_warm) break;
            usleep(1000);
        }
        for (size_t p = 8u; p < 12u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }

        // 5. Concurrent demand faults + async prefetch stress on Packed Flex units [16..39].
        for (size_t p = 16u; p < 40u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(InjectPackedFlex(mem, p, p, expected.data()));
        }
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 16u, 16u, 0u));
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 32u, 8u, 0u));
        std::atomic<bool> stress_ok{true};
        std::thread workers[4];
        for (int t = 0; t < 4; ++t) {
            workers[t] = std::thread([&, t] {
                std::vector<uint8_t> exp(kUnitSize);
                for (size_t p = 16u + static_cast<size_t>(t); p < 40u; p += 4u) {
                    if (!mem.EnsureWarm(kFirst + p, kBase + p * kUnitSize)) {
                        stress_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    FillPattern(exp.data(), p);
                    if (std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, exp.data(), kUnitSize) != 0) {
                        stress_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        CHECK(stress_ok.load());

        // 6. Useful vs wasted automatic rate throttling (< 50% usefulness throttles priority 1/2, allows prio 0).
        mem.residency_.prefetch_useful.store(10u, std::memory_order_relaxed);
        mem.residency_.prefetch_wasted.store(26u, std::memory_order_relaxed);
        FillPattern(expected.data(), 45u);
        CHECK(InjectPackedFlex(mem, 45u, 45u, expected.data()));
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 2u));
        CHECK(!mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 1u));
        CHECK(mem.residency_.prefetch_throttled.load(std::memory_order_relaxed) >= 2u);
        CHECK(mem.EnqueuePrefetchUnits(kFirst + 45u, 1u, 0u)); // priority 0 demand-ahead always allowed!

        // 7. Lock-free MarkGpuActiveUnits protects active GPU-referenced units.
        mem.MarkGpuActiveUnits(kBase, 4u * kUnitSize, 100u);
        for (size_t p = 0; p < 4u; ++p) {
            CHECK(mem.history_[kFirst + p].no_swap_until.load(std::memory_order_relaxed) >= 160u);
            CHECK(mem.park_sec_[kFirst + p].load(std::memory_order_relaxed) >= 130u);
            CHECK(!mem.IsUnitTexCold(kFirst + p));
        }

        mem.Shutdown();
        return true;
    }

    static bool TestResidencyHysteresis() {
        constexpr uint64_t mib = 1ull << 20;
        mariachii_host_set_dm_pool_bytes(256ull * mib);

        // Exercise both edges of the 512 MiB gameplay band, including exact equality.
        constexpr uint64_t enter = GuestMemory::kGameplayColdEnterWater;
        constexpr uint64_t exit = GuestMemory::kGameplayColdExitWater;
        static_assert(exit - enter == 512 * mib);
        static_assert(GuestMemory::kGameplayColdWater == (enter + exit) / 2);
        GuestMemory mem;
        CHECK(mem.Init());
        mem.SetPackerMode(2u);
        CHECK(mem.UpdateGameplayColdBand(5800ull * mib, /*gameplay=*/false));
        CHECK(!mem.UpdateGameplayColdBand(4500ull * mib, /*gameplay=*/true)); // PS5 Pro steady gameplay
        CHECK(!mem.UpdateGameplayColdBand(enter, true));
        CHECK(mem.UpdateGameplayColdBand(enter - 1, true));
        CHECK(mem.UpdateGameplayColdBand(GuestMemory::kGameplayColdWater, true));
        CHECK(mem.UpdateGameplayColdBand(exit, true));
        CHECK(!mem.UpdateGameplayColdBand(exit + 1, true));
        CHECK(GuestMemory::KeepActiveMappings(true, false, 3328*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, false, 3327*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, false, 4500*mib, 63*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(true, true, 4500*mib, 64*mib, 3328));
        CHECK(!GuestMemory::KeepActiveMappings(false, false, 4500*mib, 64*mib, 3328));

        // Background writes stop at the configured gameplay watermark on both hardware profiles.
        constexpr uint64_t cap = GuestMemory::kGameplaySwapCapWater;
        const uint64_t now = platform::NowNs();
        mem.swap_preallocated_.store(true, std::memory_order_release);
        CHECK(!mem.BackgroundWriteAllowed(now, 4500ull * mib, /*transition=*/false, /*gameplay=*/true));
        CHECK(!mem.BackgroundWriteAllowed(now, cap, /*transition=*/false, /*gameplay=*/true));
        CHECK(mem.BackgroundWriteAllowed(now, cap - mib, /*transition=*/false, /*gameplay=*/true));
        // Boot/load (!gameplay) retains full 6144 MiB preallocated headroom behavior.
        CHECK(mem.BackgroundWriteAllowed(now, 6143ull * mib, /*transition=*/false, /*gameplay=*/false));
        CHECK(!mem.BackgroundWriteAllowed(now, 6144ull * mib, /*transition=*/false, /*gameplay=*/false));
        mem.Shutdown();

        // The idle reserve never moves the pressure thresholds for storage or mappings.
        memory::ColdReserve reserve;
        constexpr auto quiet = memory::ColdReserve::kQuietNs;
        CHECK(!reserve.Update(true, 4864*mib, quiet, 0));
        CHECK(reserve.Update(true, 4863*mib, quiet, 0));
        CHECK(reserve.Update(true, 5376*mib, quiet, 0));
        CHECK(!reserve.Update(true, 5377*mib, quiet, 0));
        CHECK(!reserve.Update(true, 5120*mib, quiet, 0));
        CHECK(!reserve.Update(true, 1535*mib, quiet, 0));
        CHECK(!reserve.Update(true, 1536*mib, quiet, 1));
        CHECK(!reserve.Update(true, 1536*mib, 2*quiet-1, 1));
        CHECK(reserve.Update(true, 1536*mib, 2*quiet, 1));
        CHECK(!reserve.Update(false, 3072*mib, 2*quiet, 1));
        CHECK(!reserve.Update(true, UINT64_MAX, 2*quiet, 1));
        CHECK(!reserve.Eligible(51, 0, 0));
        CHECK(!reserve.Eligible(51, UINT32_MAX, 0));
        CHECK(!reserve.Eligible(51, 2, 0));
        CHECK(!reserve.Eligible(51, 1, 52));
        CHECK(reserve.Eligible(51, 1, 51));
        CHECK(reserve.SlabBudget(1535*mib) == 0);
        CHECK(reserve.SlabBudget(1536*mib) == 0);
        CHECK(reserve.SlabBudget(1538*mib - 1) == 0);
        CHECK(reserve.SlabBudget(1538*mib) == 2*mib);
        CHECK(reserve.SlabBudget(2559*mib) == 1022*mib);
        CHECK(reserve.SlabBudget(3072*mib) == 1536*mib);
        CHECK(reserve.SlabBudget(5120*mib) == 1536*mib);
        CHECK(reserve.SlabBudget(UINT64_MAX) == 0);
        CHECK(reserve.kMaxPayload == memory::kUnitSize / 2);
        CHECK(reserve.Update(true, 2048*mib, 10*quiet, 2, 0) == false);
        CHECK(reserve.Update(true, 2048*mib, 11*quiet, 2, 0));
        CHECK(!reserve.Returning(11*quiet));
        CHECK(!reserve.Update(true, 2048*mib, 12*quiet, 18, 16));
        CHECK(reserve.Returning(12*quiet) && reserve.Returning(13*quiet - 1));
        CHECK(!reserve.Returning(13*quiet));
        CHECK(!reserve.Update(true, 2048*mib, 12*quiet + 29'999'999'999ull, 18, 16));
        CHECK(reserve.Update(true, 2048*mib, 12*quiet + 30'000'000'000ull, 18, 16));

        // 3. TextureCache GameplayWatermarkState hysteresis & universal SceneResidency streaming guards.
        using Wm = gpu::TextureCache::GameplayWatermarkState;
        Wm wm{};
        const uint64_t soft_vram = 2750ull * mib;
        InitialLoadReserve boot{};
        CHECK(!boot.Observe(false, 11u, 1024u * mib));
        CHECK(!boot.Observe(false, 12u, UINT64_MAX));
        CHECK(!boot.Observe(false, 12u, 4096u * mib));
        CHECK(!boot.Observe(false, 0u, 2048u * mib, 119u));
        CHECK(InitialLoadReserve::LightFrame(0u, 20u, 80u, 4u));
        CHECK(!InitialLoadReserve::LightFrame(1u, 2u, 1u, 0u));
        CHECK(!InitialLoadReserve::LightFrame(0u, 1u, 1u, 17u));
        CHECK(!InitialLoadReserve::LightFrame(0u, 12u, 256u, 4u));
        auto early = boot;
        CHECK(early.Observe(false, 0u, 4095u * mib, 120u));
        CHECK(!early.Observe(false, 15u, 4095u * mib, 200u));
        CHECK(boot.Observe(false, 13u, 3072u * mib));
        CHECK(!boot.Observe(false, 14u, 256u * mib));
        boot = {};
        CHECK(!boot.Observe(true, 0u, 2048u * mib));
        CHECK(!boot.Observe(false, 60u, 512u * mib));
        // Both short fades keep their mappings. Even after the old 12-frame
        // trigger the scene should still be resident when 3D returns.
        for (const auto frames : {35u, 43u}) {
            for (uint32_t f = 1; f <= frames; ++f)
                CHECK(!SceneResidency::ShouldPurge(f, f, 0, 1630 * mib, 18 * mib));
        }
        CHECK(!SceneResidency::ShouldPurge(7, 7, 64 * mib, 768 * mib, 16 * mib));
        CHECK(SceneResidency::ShouldPurge(0, 8, 32 * mib, 4096 * mib, 192 * mib));
        CHECK(!SceneResidency::ShouldPurge(12, 12, 32 * mib - 1, 2048 * mib, 64 * mib));
        CHECK(!SceneResidency::ShouldPurge(11, 11, 0, 256 * mib, 8 * mib));
        CHECK(SceneResidency::ShouldPurge(12, 12, 0, 1024 * mib - 1, 64 * mib));
        CHECK(SceneResidency::ShouldPurge(12, 12, 0, 1400 * mib, 16 * mib));
        CHECK(!SceneResidency::ShouldPurge(12, 12, 0, 1024 * mib, 32 * mib));
        CHECK(SceneResidency::ShouldPurge(12, 12, 0, UINT64_MAX, UINT64_MAX));
        CHECK(!SceneResidency::ShouldPurge(119, 119, 0, 4096 * mib, 128 * mib));
        CHECK(SceneResidency::ShouldPurge(120, 120, 0, 4096 * mib, 128 * mib));
        CHECK(!SceneResidency::Steady(19, 0, false));
        CHECK(SceneResidency::Steady(20, 0, false));
        CHECK(!SceneResidency::Steady(100, 1, false));
        CHECK(!SceneResidency::Steady(100, 0, true));
        CHECK(SceneResidency::Early(true, 3584 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(false, 3584 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(true, 3583 * mib, 192 * mib, 3));
        CHECK(!SceneResidency::Early(true, 4096 * mib, 191 * mib, 3));
        CHECK(!SceneResidency::Early(true, 4096 * mib, 192 * mib, 2));
        CHECK(!SceneResidency::Early(true, UINT64_MAX, UINT64_MAX, 3));
        CHECK(SceneResidency::Early(true, 3328 * mib, 192 * mib, 7));   // policy&4 exits early at 3.25 GiB + 192 MiB contig
        CHECK(!SceneResidency::Early(true, 3327 * mib, 192 * mib, 7));  // heavy map load stays protected by boot reclaim
        CHECK(!SceneResidency::Early(true, 3328 * mib, 191 * mib, 7));
        CHECK(!SceneResidency::Early(true, 3328 * mib, UINT64_MAX, 7));
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 3328) == 3200);
        CHECK(SceneResidency::ParkReserve(true, 191 * mib, 7, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(false, 192 * mib, 7, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 3, 3328) == 3328);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 2048) == 1920);
        CHECK(SceneResidency::ParkReserve(true, 192 * mib, 7, 2560) == 2560);
        const auto default_stable = SceneResidency::TextureLimits(true, true, 128 * mib, 1600 * mib,
                                                                  soft_vram, 2560, 2816, 3);
        CHECK(default_stable.low == 2304 * mib && default_stable.high == 2560 * mib);
        CHECK(!wm.Update(2560 * mib, true, default_stable.low, default_stable.high));
        CHECK(!wm.Update(4500 * mib, true, default_stable.low, default_stable.high));
        const auto stable = SceneResidency::TextureLimits(true, true, 128 * mib, 1600 * mib,
                                                          soft_vram, 1024, 1280, 3);
        CHECK(stable.low == 800 * mib && stable.high == 928 * mib);
        CHECK(wm.Update(799 * mib, true, stable.low, stable.high));
        CHECK(wm.Update(900 * mib, true, stable.low, stable.high));
        CHECK(!wm.Update(929 * mib, true, stable.low, stable.high));
        CHECK(SceneResidency::TextureLimits(true, true, 128 * mib, soft_vram, soft_vram,
                                            1024, 1280, 3).low == 1024 * mib);
        CHECK(SceneResidency::TextureLimits(true, true, 127 * mib, 0, soft_vram,
                                            1024, 1280, 3).low == 1024 * mib);
        CHECK(SceneResidency::TextureLimits(true, true, 128 * mib, 0, soft_vram,
                                            1152, 896, 3).high == 1152 * mib);
        // Steady 3.0 GiB-free gameplay with 1.5 GiB VRAM: zero soft pressure, >= 1800f stale age, no cold slab drain.
        CHECK(!wm.Update(3072ull * mib, /*gameplay_active=*/true));
        CHECK(wm.EffectiveStaleAge(3072ull * mib, 1500ull * mib, soft_vram, 300u, true) >= 1800u);
        CHECK(!wm.AllowColdSlabDrain(3072ull * mib, 1500ull * mib, soft_vram, 160ull * mib, true));
        CHECK(wm.AllowColdSlabDrain(3072ull * mib, 1500ull * mib, soft_vram, 200ull * mib, true));
        // Hysteresis transitions: enter < 2560 MiB, stay active through 2816 MiB, exit > 2816 MiB.
        CHECK(!wm.Update(2560ull * mib, true));
        CHECK(wm.Update(2559ull * mib, true));
        CHECK(wm.Update(2700ull * mib, true));
        CHECK(wm.Update(2816ull * mib, true));
        CHECK(!wm.Update(2817ull * mib, true));
        // Boot (!gameplay_active) still tracks 6144 MiB target.
        CHECK(wm.Update(4096ull * mib, false));
        CHECK(!wm.Update(6144ull * mib, false));
        CHECK(gpu::TextureCache::kTexCreditFreeFloorBytes == 1024ull * mib);

        // 4. Exact platform::MemoryAccount scoreboard reconciliation (0 residual error).
        using namespace platform::MemoryAccount;
        using platform::MemPool;
        CHECK(platform::IsDirectMemoryPool(MemPool::JitDirect));
        CHECK(platform::IsDirectMemoryPool(MemPool::ShaderReserve));
        CHECK(platform::IsDirectMemoryPool(MemPool::VolPool));
        CHECK(platform::IsDirectMemoryPool(MemPool::DepthDedicated));
        CHECK(!platform::IsDirectMemoryPool(MemPool::FlexPack));
        CHECK(!platform::IsDirectMemoryPool(MemPool::JitReserved));
        CHECK(!platform::IsDirectMemoryPool(MemPool::JitFlex));
        CHECK(!platform::IsDirectMemoryPool(MemPool::SparseReserved));
        CHECK(!platform::IsDirectMemoryPool(MemPool::TexRetired));

        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        const uint64_t dm_total = 13120ull * mib;
        SetPoolBytes(MemPool::GuestWarm, 6135ull * mib);
        SetPoolBytes(MemPool::GuestPoolFree, 32ull * mib);
        SetPoolBytes(MemPool::TexSlabsUsed, 811ull * mib);
        SetPoolBytes(MemPool::TexSlabsFree, 46ull * mib);
        SetPoolBytes(MemPool::TexDedicated, 710ull * mib);
        SetPoolBytes(MemPool::RtArenasUsed, 526ull * mib);
        SetPoolBytes(MemPool::RtArenasFree, 114ull * mib);
        SetPoolBytes(MemPool::GpuFixedRings, 43ull * mib);
        SetPoolBytes(MemPool::GpuSparseChunks, 520ull * mib);
        SetPoolBytes(MemPool::HeapPw, 169ull * mib);
        SetPoolBytes(MemPool::PackedDm, 0ull);
        SetPoolBytes(MemPool::JitDirect, 290ull * mib);
        SetPoolBytes(MemPool::ShaderReserve, 32ull * mib);
        SetPoolBytes(MemPool::VolPool, 128ull * mib);
        SetPoolBytes(MemPool::DepthDedicated, 96ull * mib);
        // Non-DM informational pools must NOT be charged to tracked_dm_bytes.
        SetPoolBytes(MemPool::FlexPack, 250ull * mib);
        SetPoolBytes(MemPool::JitReserved, 1030ull * mib);
        SetPoolBytes(MemPool::JitFlex, 64ull * mib);
        SetPoolBytes(MemPool::SparseReserved, 2064ull * mib);
        SetPoolBytes(MemPool::TexRetired, 12ull * mib);

        const uint64_t expected_dm =
            (6135ull + 32ull + 811ull + 46ull + 710ull + 526ull + 114ull + 43ull +
             520ull + 169ull + 0ull + 290ull + 32ull + 128ull + 96ull) * mib;
        OnDmStatsRefreshed(dm_total, dm_total - expected_dm, 1138ull * mib);
        const auto snap = Snapshot(1);
        CHECK(snap.tracked_dm_bytes == expected_dm);
        CHECK(snap.untracked_dm_bytes == 0ull);
        CHECK(snap.budget.free_bytes == dm_total - expected_dm);
        CHECK(snap.budget.largest_free_bytes == 1138ull * mib);
        LogScoreboard("residency_test", 1);

        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        return true;
    }

    static bool TestFatSlimSimulator() {
        constexpr uint64_t mib = 1ull << 20;
        // 1. HotConfig parsing, range validation & JSON serialization for sim_dm_ballast_mib / sim_gpu_scale_pct.
        auto& hc = hot::GlobalHotConfig();
        std::string err;
        CHECK(hot::HotConfigManager::IsKnownKey("sim_dm_ballast_mib"));
        CHECK(hot::HotConfigManager::IsKnownKey("sim_gpu_scale_pct"));
        CHECK(!hc.StageTransaction({{"sim_dm_ballast_mib", "8192"}}, &err));
        CHECK(!hc.StageTransaction({{"sim_gpu_scale_pct", "99"}}, &err));
        CHECK(!hc.StageTransaction({{"sim_gpu_scale_pct", "251"}}, &err));
        CHECK(hc.StageTransaction({{"sim_dm_ballast_mib", "2048"}, {"sim_gpu_scale_pct", "145"}}, &err));
        CHECK(hc.CommitAtFrameBoundary(10ull));
        CHECK(HOT_PARAM(sim_dm_ballast_mib) == 2048u);
        CHECK(HOT_PARAM(sim_gpu_scale_pct) == 145u);
        const std::string j = hc.FormatJson();
        CHECK(j.find("\"sim_dm_ballast_mib\":2048") != std::string::npos);
        CHECK(j.find("\"sim_gpu_scale_pct\":145") != std::string::npos);
        CHECK(hc.StageReset() && hc.CommitAtFrameBoundary(11ull));
        CHECK(HOT_PARAM(sim_dm_ballast_mib) == 0u && HOT_PARAM(sim_gpu_scale_pct) == 100u);

        // 2. Real kernel Direct Memory ballast reservation & full release on shrink/0.
        mariachii_host_set_dm_pool_bytes(512ull * mib);
        GuestMemory mem;
        CHECK(mem.Init());
        mem.SetPackerMode(2u);
        struct ps5_memory_stats before{}, mid{}, after{};
        CHECK(ps5_memory_query(&before));
        const uint32_t held = mem.SyncSimDmBallast(128u);
        CHECK(held == 128u && mem.SimDmBallastMiB() == 128u);
        CHECK(hc.TelemetrySnapshot().sim_dm_ballast_actual_mib == 128u);
        CHECK(ps5_memory_query(&mid));
        CHECK(before.free_bytes >= mid.free_bytes + (128ull * mib));
        // Partial shrink to 64 MiB
        CHECK(mem.SyncSimDmBallast(64u) == 64u);
        // Full release to 0 MiB
        CHECK(mem.SyncSimDmBallast(0u) == 0u && mem.SimDmBallastMiB() == 0u);
        CHECK(hc.TelemetrySnapshot().sim_dm_ballast_actual_mib == 0u);
        CHECK(ps5_memory_query(&after));
        CHECK(after.free_bytes + (4ull * mib) >= before.free_bytes);
        mem.Shutdown();
        return true;
    }

    static bool TestEventDrivenPrefetchAndCoalescedRun() {
        constexpr uint64_t mib = 1ull << 20;
        mariachii_host_set_dm_pool_bytes(1024ull * mib);
        platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);

        GuestMemory mem;
        CHECK(mem.Init());
        CHECK(mem.prefetch_sem_ready_.load(std::memory_order_acquire));
        mem.SetPackerMode(2u);
        mem.SetLazyFastmemRange(kBase, kPages * kUnitSize, kFirst);

        for (int i = 0; i < 500 && mem.StockCount() < GuestMemory::kPrefetchMinStockUnits + 64u; ++i) {
            usleep(1000);
        }
        CHECK(mem.StockCount() >= GuestMemory::kPrefetchMinStockUnits + 64u);

        std::vector<uint8_t> expected(kUnitSize);
        for (size_t p = 0; p < 16u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(InjectPackedFlex(mem, p, p, expected.data()));
        }

        // Hold demand fault_active_ while enqueueing 16 contiguous Packed units [0..16).
        // Verify prefetch stays paused, then wakes immediately via NotifyDemandQuiet() (sem_post)
        // when fault_active_ clears, coalescing the contiguous run cleanly.
        mem.fault_active_.fetch_add(1u, std::memory_order_acq_rel);
        CHECK(mem.EnqueuePrefetchUnits(kFirst, 16u, 0u));
        for (int i = 0; i < 200 && mem.prefetch_waiting_demand_.load(std::memory_order_acquire) == 0u; ++i) {
            usleep(500);
        }
        CHECK(mem.GetUnitState(kFirst) == UnitState::Packed);

        if (mem.fault_active_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            mem.NotifyDemandQuiet();
        }

        for (int i = 0; i < 1000; ++i) {
            bool all_warm = true;
            for (size_t p = 0; p < 16u; ++p) {
                if (mem.GetUnitState(kFirst + p) != UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
            if (all_warm) break;
            usleep(1000);
        }
        for (size_t p = 0; p < 16u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }
        const auto st = mem.GetFaultStats();
        CHECK(st.prefetch_warmed >= 16u);
        CHECK(st.unpack_faults == 0u);
        CHECK(mem.residency_.errors.load(std::memory_order_relaxed) == 0u);

        // Verify reserve_only coalesced PrefetchUnitRun is skipped while scene_transition_reclaim_ is active,
        // then completes cleanly once EndSceneTransitionReclaim() clears the transition flag.
        std::vector<uint8_t> idle_comp(IdlePage::kLimit + IdlePage::kPad);
        std::vector<uint8_t> idle_masks(IdlePage::kMaskBytes);
        for (size_t p = 16u; p < 20u; ++p) {
            FillPattern(expected.data(), p);
            const uint32_t csz = IdlePage::Store(expected.data(), idle_comp.data(), idle_masks.data());
            CHECK(csz > 0u && csz <= ColdReserve::kMaxPayload);
            uint8_t* copy = static_cast<uint8_t*>(std::malloc(csz));
            CHECK(copy != nullptr);
            std::memcpy(copy, idle_comp.data(), csz);
            auto& slot = mem.packed_slots_[p];
            slot.data = copy;
            slot.size = csz;
            slot.slab_idx = GuestMemory::kFlexSlabMalloc;
            slot.idle_reserve = true;
            slot.state.store(1u, std::memory_order_release);
            mem.packed_bytes_.fetch_add(csz, std::memory_order_relaxed);
            mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
            const uint64_t pw = (static_cast<uint64_t>(p) << GuestMemory::kPhysShift) |
                                static_cast<uint64_t>(UnitState::Packed) |
                                GuestMemory::kReserveRamBit;
            mem.unit_table_[kFirst + p].store(pw, std::memory_order_release);
        }
        mem.BeginSceneTransitionReclaim();
        (void)mem.PrefetchUnitRun(kFirst + 16u, 4u, mem.CurrentPrefetchEpoch(), /*reserve_only=*/true);
        for (size_t p = 16u; p < 20u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Packed);
        }
        mem.EndSceneTransitionReclaim();
        for (int i = 0; i < 500 && mem.StockCount() < GuestMemory::kPrefetchMinStockUnits + 16u; ++i) {
            usleep(1000);
        }
        const uint64_t tr_ep = mem.CurrentPrefetchEpoch();
        for (size_t k = 0u; k < 4u;) {
            const size_t step = mem.PrefetchUnitRun(kFirst + 16u + k, 4u - k, tr_ep, /*reserve_only=*/true);
            CHECK(step >= 1u && k + step <= 4u);
            k += step;
        }
        for (size_t p = 16u; p < 20u; ++p) {
            CHECK(mem.GetUnitState(kFirst + p) == UnitState::Warm);
            FillPattern(expected.data(), p);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }

        mem.Shutdown();
        CHECK(!mem.prefetch_sem_ready_.load(std::memory_order_acquire));
        return true;
    }

    static bool TestFatSlimTransitionAndSwapStormGuard() {
        constexpr uint64_t mib = 1ull << 20;
        // 1. Verify SceneResidency / ColdReserve stay protective across the 1.2+ GiB Fat/Slim window.
        CHECK(SceneResidency::ParkReserve(true, 1024ull * mib, 7u, 2048u) >= 1200u);
        CHECK(ColdReserve::StorageCapped(1600ull * mib, ColdReserve::kFastWrites));
        CHECK(!ColdReserve::StorageCapped(1408ull * mib, ColdReserve::kFastWrites));

        // 2. Verify all GuestMemory PI mutexes initialize & lock cleanly, and scene-transition reclaim
        // preserves protected active pages with zero unpack/swap-storm faults on Warm working sets.
        mariachii_host_set_dm_pool_bytes(768ull * mib);
        platform::UpdateCachedDmStats(768ull * mib, 700ull * mib, 700ull * mib);
        GuestMemory mem;
        CHECK(mem.Init());
        CHECK(pthread_mutex_trylock(&mem.read_staging_mtx_) == 0);
        pthread_mutex_unlock(&mem.read_staging_mtx_);
        CHECK(pthread_mutex_trylock(&mem.clean_ro_fd_mtx_) == 0);
        pthread_mutex_unlock(&mem.clean_ro_fd_mtx_);
#ifndef MARIACHII_PUBLIC_BUILD
        CHECK(pthread_mutex_trylock(&mem.sim_dm_ballast_mtx_) == 0);
        pthread_mutex_unlock(&mem.sim_dm_ballast_mtx_);
#endif

        mem.SetLazyFastmemRange(kBase, kPages * kUnitSize, kFirst);
        std::vector<uint8_t> expected(kUnitSize);
        for (size_t p = 0; p < 16u; ++p) {
            CHECK(mem.EnsureWarm(kFirst + p, kBase + p * kUnitSize));
            FillPattern(expected.data(), p);
            std::memcpy(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize);
        }
        // Protect pages [0..8) as active GPU-referenced pages while allowing transition reclaim on cold [8..16).
        mem.MarkGpuActiveUnits(kBase, 8u * kUnitSize, 120u);
        mem.BeginSceneTransitionReclaim();
        mem.EndSceneTransitionReclaim();

        for (size_t p = 0; p < 8u; ++p) {
            FillPattern(expected.data(), p);
            CHECK(mem.EnsureWarm(kFirst + p, kBase + p * kUnitSize));
            CHECK(std::memcmp(mem.FastmemBase() + kBase + p * kUnitSize, expected.data(), kUnitSize) == 0);
        }
        const auto st = mem.GetFaultStats();
        CHECK(st.swap_reads == 0u);
        CHECK(st.swap_writes == 0u);
        CHECK(mem.residency_.shortages.load(std::memory_order_relaxed) == 0u);
        CHECK(mem.residency_.errors.load(std::memory_order_relaxed) == 0u);

        // 3. Verify RegisterExternalDmReclaimHook / RequestExternalDmReclaim round-trip & Shutdown cleanup.
        CHECK(platform::RequestExternalDmReclaim(64ull * mib, 4ull * mib));
        mem.Shutdown();
        CHECK(!platform::RequestExternalDmReclaim(64ull * mib, 4ull * mib));

        // 4. Verify FlexPackAlloc(FlexOnly) on a clean pool preserves the 224 MiB Flex floor for
        //    PS5_Mesa / async ACO, FlexPackAlloc(Regular) still allocates 2 MiB packed_dm slabs
        //    under low DM (8:1 net DM gain), BackgroundWriteAllowed bypasses write_after_ns_
        //    strictly under ext_wait, and ReclaimForExternalDm is time-capped <= 250 ms when stalled.
        mariachii_host_set_dm_pool_bytes(512ull * mib);
        GuestMemory flex_mem;
        CHECK(flex_mem.Init());
        flex_mem.SetPackerMode(2u);
        usleep(5000);
        mariachii_host_set_flex_available(180ull * mib);
        size_t flex_avail_chk = 0u;
        uint16_t slab_chk = UINT16_MAX;
        CHECK(flex_mem.FlexPackAlloc(kFirst + 32u, expected.data(), 4096u, &slab_chk, &flex_avail_chk,
                                     GuestMemory::SlabGrowth::FlexOnly) == nullptr);
        mariachii_host_set_flex_available(200ull * mib);
        CHECK(flex_mem.FlexPackAlloc(kFirst + 32u, expected.data(), 4096u, &slab_chk, &flex_avail_chk,
                                     GuestMemory::SlabGrowth::FlexOnly) == nullptr);
        platform::UpdateCachedDmStats(10800ull * mib, 64ull * mib, 4ull * mib);
        uint8_t* dm_slab_ptr = flex_mem.FlexPackAlloc(kFirst + 32u, expected.data(), 4096u, &slab_chk,
                                                      &flex_avail_chk, GuestMemory::SlabGrowth::Regular);
        CHECK(dm_slab_ptr != nullptr);
        flex_mem.FlexPackFree(dm_slab_ptr, slab_chk, 4096u);
        const uint64_t t_ext0 = platform::NowNs();
        (void)flex_mem.ReclaimForExternalDm(102400ull * mib, 1024ull * mib);
        const uint64_t ext_dt_ms = (platform::NowNs() - t_ext0) / 1'000'000ull;
        CHECK(ext_dt_ms <= 250ull);
        flex_mem.swap_preallocated_.store(true, std::memory_order_release);
        flex_mem.host_io_active_.store(1u, std::memory_order_release);
        const uint64_t now_bg = platform::NowNs();
        platform::UpdateCachedDmStats(768ull * mib, 700ull * mib, 700ull * mib);
        CHECK(!flex_mem.BackgroundWriteAllowed(now_bg, 1024ull * mib, false, true)); // < 6 GiB pool respects host_io_active_
        platform::UpdateCachedDmStats(10800ull * mib, 1024ull * mib, 256ull * mib);
        CHECK(!flex_mem.BackgroundWriteAllowed(now_bg, 2048ull * mib, false, false));
        CHECK(flex_mem.BackgroundWriteAllowed(now_bg, 1024ull * mib, false, true));
        flex_mem.write_after_ns_.store(now_bg + 500'000'000ull, std::memory_order_relaxed);
        CHECK(!flex_mem.BackgroundWriteAllowed(now_bg, 512ull * mib, false, true));
        CHECK(!flex_mem.BackgroundWriteAllowed(now_bg, 192ull * mib, false, true));
        flex_mem.BeginExternalDmWait();
        CHECK(flex_mem.BackgroundWriteAllowed(now_bg, 512ull * mib, false, true));
        CHECK(flex_mem.BackgroundWriteAllowed(now_bg, 192ull * mib, false, true));
        flex_mem.EndExternalDmWait();
        flex_mem.write_after_ns_.store(0ull, std::memory_order_relaxed);
        platform::UpdateCachedDmStats(768ull * mib, 700ull * mib, 700ull * mib);
        flex_mem.host_io_active_.store(0u, std::memory_order_release);
        flex_mem.swap_preallocated_.store(false, std::memory_order_release);
        mariachii_host_set_flex_available(512ull * mib);
        flex_mem.Shutdown();

        struct HookProbe {
            size_t got_free = 0u;
            size_t got_largest = 0u;
            int calls = 0;
        } probe{};
        platform::RegisterExternalDmReclaimHook(
            [](size_t min_free, size_t min_largest, void* ctx) -> bool {
                auto* p = static_cast<HookProbe*>(ctx);
                p->got_free = min_free;
                p->got_largest = min_largest;
                ++p->calls;
                return min_free == (256ull << 20) && min_largest == (32ull << 20);
            },
            &probe);
        CHECK(platform::RequestExternalDmReclaim(256ull * mib, 32ull * mib));
        CHECK(probe.calls == 1 && probe.got_free == 256ull * mib && probe.got_largest == 32ull * mib);
        platform::RegisterExternalDmReclaimHook(nullptr, nullptr);
        CHECK(!platform::RequestExternalDmReclaim(256ull * mib, 32ull * mib));

        // 5. Verify strict no_swap_until protection remains intact even under Fat/Slim low DM
        //    (858 MiB free on >= 6 GiB DM) regardless of touch_sec age, preventing live
        //    swap-storm regressions; units drain cleanly only after no_swap_until expires.
        {
            mariachii_host_set_dm_pool_bytes(512ull * mib);
            GuestMemory drain_mem;
            CHECK(drain_mem.Init());
            for (int i = 0; i < 500 && !drain_mem.swap_preallocated_.load(std::memory_order_acquire); ++i) {
                usleep(1000);
            }
            CHECK(drain_mem.swap_preallocated_.load(std::memory_order_acquire));
            drain_mem.SetPackerMode(2u);
            usleep(5000);
            drain_mem.SetLazyFastmemRange(kBase, kPages * kUnitSize, kFirst);

            int64_t dm_phys = -1;
            CHECK(sceKernelAllocateDirectMemory(0, 512ull * mib, GuestMemory::kFlexPackSlabBytes,
                                                GuestMemory::kFlexPackSlabBytes, 0, &dm_phys) == 0);
            void* dm_va = nullptr;
            CHECK(sceKernelMapDirectMemory(&dm_va, GuestMemory::kFlexPackSlabBytes,
                                           PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                           0, dm_phys, GuestMemory::kFlexPackSlabBytes) == 0 && dm_va != nullptr);
            size_t slab_idx = GuestMemory::kMaxFlexPackSlabs;
            for (size_t i = 0; i < GuestMemory::kMaxFlexPackSlabs; ++i) {
                if (!drain_mem.flex_slabs_[i].pool.Base()) {
                    slab_idx = i;
                    break;
                }
            }
            CHECK(slab_idx < GuestMemory::kMaxFlexPackSlabs);
            drain_mem.flex_slabs_[slab_idx].pool.Init(static_cast<uint8_t*>(dm_va));
            drain_mem.flex_slabs_[slab_idx].dm_phys = dm_phys;
            drain_mem.flex_slabs_[slab_idx].dm_sub_count = 0u;
            ++drain_mem.flex_slab_count_;
            drain_mem.packed_dm_bytes_.fetch_add(GuestMemory::kFlexPackSlabBytes, std::memory_order_relaxed);
            platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, GuestMemory::kFlexPackSlabBytes);

            ZSTD_CCtx* cctx = ZSTD_createCCtx();
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            CHECK(cctx && dctx);
            std::vector<uint8_t> ctmp(ZSTD_compressBound(kUnitSize));
            std::vector<uint8_t> gtmp(kUnitSize), batch_buf(8u * kUnitSize);
            uint32_t slots[3]{};
            for (size_t k = 0; k < 3u; ++k) {
                FillPattern(expected.data(), k);
                const size_t zsz = ZSTD_compressCCtx(cctx, ctmp.data(), ctmp.size(), expected.data(), kUnitSize, 1);
                CHECK(!ZSTD_isError(zsz) && zsz > 0u && zsz <= PackedSlab::kMaxPayload);
                uint8_t* stored = drain_mem.flex_slabs_[slab_idx].pool.Store(ctmp.data(), static_cast<uint32_t>(zsz));
                CHECK(stored != nullptr);
                uint32_t sidx = UINT32_MAX;
                for (uint32_t s = 0; s < GuestMemory::kMaxPackedSlots; ++s) {
                    if (drain_mem.packed_slots_[s].state.load(std::memory_order_acquire) == 0u) {
                        sidx = s;
                        break;
                    }
                }
                CHECK(sidx != UINT32_MAX);
                slots[k] = sidx;
                drain_mem.packed_slots_[sidx].data = stored;
                drain_mem.packed_slots_[sidx].slab_idx = static_cast<uint16_t>(slab_idx);
                drain_mem.packed_slots_[sidx].size = static_cast<uint32_t>(zsz);
                drain_mem.packed_slots_[sidx].state.store(1u, std::memory_order_release);
                const size_t u = kFirst + k;
                drain_mem.unit_table_[u].store((static_cast<uint64_t>(sidx) << GuestMemory::kPhysShift) |
                                                    static_cast<uint64_t>(UnitState::Packed),
                                                std::memory_order_release);
                drain_mem.packed_units_.fetch_add(1u, std::memory_order_relaxed);
                drain_mem.packed_bytes_.fetch_add(zsz, std::memory_order_relaxed);
                drain_mem.history_[u].no_swap_until.store(500u, std::memory_order_relaxed);
            }
            // Unit 0: touch_sec=60s (>30s old), Unit 1: touch_sec=85s (<=30s), Unit 2: ts==0.
            // All three have no_swap_until=500 > cur_now_sec=100 -> all 3 MUST stay protected!
            drain_mem.history_[kFirst + 0u].touch_sec.store(60u, std::memory_order_relaxed);
            drain_mem.history_[kFirst + 1u].touch_sec.store(85u, std::memory_order_relaxed);
            drain_mem.history_[kFirst + 2u].touch_sec.store(0u, std::memory_order_relaxed);

            GuestMemory::LazyRangeSnap rsnap{kBase, kPages * kUnitSize, kFirst, kPages, 0u};
            platform::UpdateCachedDmStats(10800ull * mib, 858ull * mib, 3ull * mib);
            drain_mem.last_swap_read_ns_.store(0u, std::memory_order_relaxed);
            CHECK(drain_mem.DrainPackedDmToSwapStep(
                      dctx, gtmp.data(), ctmp.data(), batch_buf.data(), 8u, &rsnap, 1u,
                      /*cur_now_sec=*/100u, /*dm_free_bytes=*/858ull * mib,
                      /*max_slabs=*/4u, /*max_units=*/32u, /*pace_sleep=*/false,
                      /*allow_flex_rotate=*/false, /*gameplay=*/true) == 0u);
            CHECK(drain_mem.PackedDmBytes() == GuestMemory::kFlexPackSlabBytes);

            // Once no_swap_until expires on unit 0 (<= 100), only unit 0 drains.
            drain_mem.history_[kFirst + 0u].no_swap_until.store(100u, std::memory_order_relaxed);
            CHECK(drain_mem.DrainPackedDmToSwapStep(
                      dctx, gtmp.data(), ctmp.data(), batch_buf.data(), 8u, &rsnap, 1u,
                      /*cur_now_sec=*/100u, /*dm_free_bytes=*/858ull * mib,
                      /*max_slabs=*/4u, /*max_units=*/32u, /*pace_sleep=*/false,
                      /*allow_flex_rotate=*/false, /*gameplay=*/true) == 1u);
            CHECK(GuestMemory::IsSwapCompSize(drain_mem.packed_slots_[slots[0]].size));
            CHECK(!GuestMemory::IsAnySwapSize(drain_mem.packed_slots_[slots[1]].size));
            CHECK(!GuestMemory::IsAnySwapSize(drain_mem.packed_slots_[slots[2]].size));

            // Expire remaining units -> entire 2 MiB DM slab empties & returns to 0!
            drain_mem.history_[kFirst + 1u].no_swap_until.store(0u, std::memory_order_relaxed);
            drain_mem.history_[kFirst + 2u].no_swap_until.store(0u, std::memory_order_relaxed);
            CHECK(drain_mem.DrainPackedDmToSwapStep(
                      dctx, gtmp.data(), ctmp.data(), batch_buf.data(), 8u, &rsnap, 1u,
                      /*cur_now_sec=*/100u, /*dm_free_bytes=*/858ull * mib,
                      /*max_slabs=*/4u, /*max_units=*/32u, /*pace_sleep=*/false,
                      /*allow_flex_rotate=*/false, /*gameplay=*/true) == 2u);
            CHECK(drain_mem.PackedDmBytes() == 0u);
            CHECK(!drain_mem.flex_slabs_[slab_idx].pool.Base());

            drain_mem.ReleaseLazyUnits(kFirst, 3u);
            drain_mem.ReapPackedSlots();
            ZSTD_freeDCtx(dctx);
            ZSTD_freeCCtx(cctx);
            drain_mem.Shutdown();
            platform::UpdateCachedDmStats(768ull * mib, 700ull * mib, 700ull * mib);
        }
        return true;
    }

    static bool TestPageCodecKsmAndBurst() {
        constexpr uint64_t mib = 1ull << 20;

        auto fill_uniform64 = [](uint8_t* dst, uint64_t pat) {
            for (size_t i = 0; i < kUnitSize; i += 8u) {
                std::memcpy(dst + i, &pat, sizeof(pat));
            }
        };
        auto fill_sparse64b = [](uint8_t* dst, uint64_t seed) {
            std::memset(dst, 0, kUnitSize);
            for (size_t k = 0; k < 24u; ++k) {
                const size_t line = (k * 41u + static_cast<size_t>(seed)) % PageCodec::kSparseNumLines;
                uint8_t* lp = dst + line * PageCodec::kSparseLineBytes;
                for (size_t w = 0; w < 8u; ++w) {
                    const uint64_t v = (seed * 0x9e3779b97f4a7c15ull) ^ (k * 131u + w + 1u);
                    std::memcpy(lp + w * 8u, &v, sizeof(v));
                }
            }
        };
        auto fill_float32_shuf4 = [](uint8_t* dst, uint32_t seed) {
            // Byte 3 stays in {0x3F..0x42} (try_shuffle4=true), upper 16 bits vary >32 ways
            // (try_shuffle8=false), and per-element interleaving keeps unshuffled LZ4 > 16 KiB
            // while Shuffle4 + LZ4 compresses cleanly.
            uint32_t st = seed ? seed : 0x12345678u;
            auto next32 = [&]() {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                return st;
            };
            for (size_t i = 0; i < kUnitSize / 4u; ++i) {
                const uint32_t r = next32();
                const uint8_t b0 = static_cast<uint8_t>(((i * 5u) + (r & 0x03u)) & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(((i >> 2) * 13u) & 0xFFu);
                const uint8_t b2 = static_cast<uint8_t>(((i * 17u) & 0xF0u) | ((r >> 16) & 0x07u));
                const uint8_t b3 = static_cast<uint8_t>(0x3Fu + ((i + (r >> 24)) & 3u));
                const uint32_t word = uint32_t{b0} | (uint32_t{b1} << 8) |
                                      (uint32_t{b2} << 16) | (uint32_t{b3} << 24);
                std::memcpy(dst + i * 4u, &word, sizeof(word));
            }
        };
        auto fill_ptr64_shuf8 = [](uint8_t* dst, uint64_t seed) {
            constexpr size_t kPtrs = kUnitSize / sizeof(uint64_t);
            uint64_t st = seed ? seed : 0xCAFEBABE12345678ull;
            for (size_t i = 0; i < kPtrs; ++i) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                // Lower 32 bits span all 256 values in byte lanes 0..3 (try_shuffle4=false),
                // while upper 16 bits stay in <= 4 values (try_shuffle8=true) and 8-byte
                // transpose exposes smooth per-lane byte streams to Zstd-1.
                const uint32_t noise = static_cast<uint32_t>((st >> 32) & 0x03030303ull);
                const uint32_t lo32 =
                    (static_cast<uint32_t>(i * 0x0D0B0703ull) ^ noise);
                const uint32_t hi32 = 0x00080000u + (static_cast<uint32_t>((i >> 3) & 0xFFu)) +
                                      (static_cast<uint32_t>(i & 3u) << 16);
                const uint64_t val = (uint64_t{hi32} << 32) | uint64_t{lo32};
                std::memcpy(dst + i * sizeof(uint64_t), &val, sizeof(val));
            }
        };
        auto fill_random_incomp = [](uint8_t* dst, uint64_t seed) {
            uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ull;
            for (size_t i = 0; i < kUnitSize; i += 8u) {
                uint64_t x = st;
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                st = x;
                const uint64_t v = x * 0x2545F4914F6CDD1Dull;
                std::memcpy(dst + i, &v, sizeof(v));
            }
        };

        auto wait_packed = [](GuestMemory& mem, size_t first_u, size_t count, int timeout_ms = 3000) -> bool {
            for (int ms = 0; ms < timeout_ms; ++ms) {
                bool all_packed = true;
                for (size_t i = 0; i < count; ++i) {
                    if (mem.GetUnitState(first_u + i) != UnitState::Packed) {
                        all_packed = false;
                        break;
                    }
                }
                if (all_packed) return true;
                usleep(1000);
            }
            return false;
        };

        // =====================================================================
        // Subtest 1: Tiered Codec Integration through GuestMemory
        // =====================================================================
        {
            // Verify synthetic Float32 & Ptr64 patterns match expected PageCodec tiers/flags.
            PageCodec::EncoderContext chk_enc;
            CHECK(chk_enc.Init());
            std::vector<uint8_t> tmp_src(kUnitSize), tmp_dst(PageCodec::kEncodeScratchBytes);
            fill_float32_shuf4(tmp_src.data(), 1u);
            const auto flt_res = PageCodec::EncodePage(tmp_src.data(), tmp_dst.data(), tmp_dst.size(),
                                                       chk_enc, PageCodec::Mode::FastLatency,
                                                       PackedSlab::kMaxPayload);
            CHECK(flt_res.tier == PageCodec::Tier::Lz4 && (flt_res.flags & PageCodec::kFlagShuffled4) != 0u);
            fill_ptr64_shuf8(tmp_src.data(), 1u);
            const auto ptr_res = PageCodec::EncodePage(tmp_src.data(), tmp_dst.data(), tmp_dst.size(),
                                                       chk_enc, PageCodec::Mode::MaxRatio,
                                                       PackedSlab::kMaxPayload);
            CHECK(ptr_res.tier == PageCodec::Tier::Zstd && (ptr_res.flags & PageCodec::kFlagShuffled8) != 0u);
            chk_enc.Shutdown();

            mariachii_host_set_dm_pool_bytes(1024ull * mib);
            mariachii_host_set_flex_available(512ull * mib);
            platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);

            GuestMemory mem;
            CHECK(mem.Init());
            mem.launch_ns_ = platform::NowNs() - 100'000'000'000ull;
            mem.SetPackerMode(1u);
            constexpr size_t kSub1Units = 23u; // 3 per tier (21) + 2 contiguous run-prefetch units
            mem.SetLazyFastmemRange(kBase, kSub1Units * kUnitSize, kFirst);

            std::vector<std::vector<uint8_t>> expected(kSub1Units, std::vector<uint8_t>(kUnitSize));
            for (size_t i = 0; i < kSub1Units; ++i) {
                uint8_t* p = expected[i].data();
                if (i < 3u) {
                    std::memset(p, 0, kUnitSize);
                } else if (i < 6u) {
                    const uint64_t pat32 = 0x1111111111111111ull * static_cast<uint64_t>(i);
                    fill_uniform64(p, pat32);
                } else if (i < 9u) {
                    fill_uniform64(p, 0x1122334455667788ull + static_cast<uint64_t>(i) * 0x0100020003000401ull);
                } else if (i < 12u) {
                    fill_sparse64b(p, i + 1u);
                } else if (i < 15u) {
                    fill_ptr64_shuf8(p, i + 10u);
                } else if (i < 18u) {
                    fill_random_incomp(p, i + 100u);
                } else if (i < 21u) {
                    fill_float32_shuf4(p, static_cast<uint32_t>(i + 1u));
                } else if (i == 21u) {
                    fill_uniform64(p, 0xDEADBEEFDEADBEEFull);
                } else {
                    fill_sparse64b(p, 99u);
                }
            }

            // Batch A: units [0..18) + [21..23) packed under steady MaxRatio mode.
            auto stage_units = [&](size_t begin_i, size_t end_i, uint32_t no_swap_sec) -> bool {
                for (size_t i = begin_i; i < end_i; ++i) {
                    const size_t u = kFirst + i;
                    mem.park_sec_[u].store(999999u, std::memory_order_relaxed);
                    CHECK(mem.EnsureWarm(u, kBase + i * kUnitSize));
                    std::memcpy(mem.FastmemBase() + kBase + i * kUnitSize, expected[i].data(), kUnitSize);
                    mem.history_[u].no_swap_until.store(no_swap_sec, std::memory_order_relaxed);
                }
                CHECK(mem.CoolRange(kFirst + begin_i, end_i - begin_i) == (end_i - begin_i));
                for (size_t i = begin_i; i < end_i; ++i) {
                    mem.park_sec_[kFirst + i].store(1u, std::memory_order_release);
                }
                return true;
            };

            CHECK(stage_units(0u, 15u, 500u));
            CHECK(stage_units(15u, 18u, 0u)); // Incompressible -> swap spill + IsUnitIncompressible
            CHECK(stage_units(21u, 23u, 500u));
            CHECK(wait_packed(mem, kFirst, 18u));
            CHECK(wait_packed(mem, kFirst + 21u, 2u));

            // Batch B: Float32 units [18..21) packed via FastLatency (external DM wait burst).
            CHECK(stage_units(18u, 21u, 500u));
            mem.BeginExternalDmWait();
            CHECK(wait_packed(mem, kFirst + 18u, 3u));
            mem.EndExternalDmWait();
            for (int w = 0; w < 500 && mem.burst_active_workers_.load(std::memory_order_acquire) != 0u; ++w) {
                usleep(1000);
            }
            mem.SetPackerMode(2u);
            usleep(10000);

            // Verify every tier count and inspect Shuffled4/Shuffled8 encoded headers on Flex slots.
            const auto res1 = mem.GetResidency();
            CHECK(res1.errors == 0u);
            for (size_t t = 0u; t < 7u; ++t) {
                CHECK(res1.codec_tier_counts[t] >= 3u);
            }
            for (size_t i = 15u; i < 18u; ++i) {
                CHECK(mem.IsUnitIncompressible(kFirst + i));
            }
            {
                std::vector<uint8_t> gather_tmp(kUnitSize);
                auto verify_slot_tier = [&](size_t idx, PageCodec::Tier exp_tier, uint8_t exp_flag) {
                    const uint64_t pw = mem.unit_table_[kFirst + idx].load(std::memory_order_acquire);
                    CHECK(static_cast<UnitState>(pw & GuestMemory::kStateMask) == UnitState::Packed);
                    const uint32_t sidx = static_cast<uint32_t>(pw >> GuestMemory::kPhysShift);
                    CHECK(sidx < GuestMemory::kMaxPackedSlots);
                    const auto& ps = mem.packed_slots_[sidx];
                    CHECK(ps.size > 0u && !GuestMemory::IsAnySwapSize(ps.size));
                    const uint8_t* raw = mem.PackedSource(ps, gather_tmp.data(), gather_tmp.size());
                    CHECK(raw != nullptr);
                    PageCodec::Header hdr{};
                    CHECK(PageCodec::VerifyHeaderAndPayload(raw, ps.size, &hdr));
                    CHECK(hdr.tier == static_cast<uint8_t>(exp_tier));
                    CHECK((hdr.flags & exp_flag) == exp_flag);
                    return true;
                };
                CHECK(verify_slot_tier(12u, PageCodec::Tier::Zstd, PageCodec::kFlagShuffled8));
                CHECK(verify_slot_tier(18u, PageCodec::Tier::Lz4, PageCodec::kFlagShuffled4));
            }

            // Wait for sufficient stock before Prefetch checks.
            platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);
            for (int i = 0; i < 500 && mem.StockCount() < GuestMemory::kPrefetchMinStockUnits + 16u; ++i) {
                usleep(1000);
            }
            CHECK(mem.StockCount() >= GuestMemory::kPrefetchMinStockUnits + 16u);

            std::vector<uint8_t> read_scratch(kUnitSize);
            // Path 1: ReadFastmemNoUnpack (units 0, 3, 6, 9, 12, 15, 18) -> stays Packed!
            for (size_t base_i : {size_t{0}, size_t{3}, size_t{6}, size_t{9}, size_t{12}, size_t{15}, size_t{18}}) {
                const uint8_t* fptr = mem.FastmemBase() + kBase + base_i * kUnitSize;
                const uint8_t* got = mem.ReadFastmemNoUnpack(fptr, kUnitSize, read_scratch.data(),
                                                             read_scratch.size(), nullptr, nullptr);
                CHECK(got == read_scratch.data());
                CHECK(std::memcmp(got, expected[base_i].data(), kUnitSize) == 0);
                CHECK(mem.GetUnitState(kFirst + base_i) == UnitState::Packed);
            }

            // Path 2: PrefetchSingleUnit (units 1, 4, 7, 10, 13, 16, 19) + PrefetchUnitRun (units 21..22).
            const uint64_t pf_ep = mem.CurrentPrefetchEpoch();
            for (size_t base_i : {size_t{1}, size_t{4}, size_t{7}, size_t{10}, size_t{13}, size_t{16}, size_t{19}}) {
                CHECK(mem.PrefetchSingleUnit(kFirst + base_i, pf_ep, false));
                CHECK(mem.GetUnitState(kFirst + base_i) == UnitState::Warm);
                CHECK(std::memcmp(mem.FastmemBase() + kBase + base_i * kUnitSize,
                                  expected[base_i].data(), kUnitSize) == 0);
            }
            CHECK(mem.EnqueuePrefetchUnits(kFirst + 21u, 2u, 0u, pf_ep));
            for (int ms = 0; ms < 1000; ++ms) {
                if (mem.GetUnitState(kFirst + 21u) == UnitState::Warm &&
                    mem.GetUnitState(kFirst + 22u) == UnitState::Warm) {
                    break;
                }
                usleep(1000);
            }
            CHECK(mem.GetUnitState(kFirst + 21u) == UnitState::Warm);
            CHECK(mem.GetUnitState(kFirst + 22u) == UnitState::Warm);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + 21u * kUnitSize, expected[21].data(), kUnitSize) == 0);
            CHECK(std::memcmp(mem.FastmemBase() + kBase + 22u * kUnitSize, expected[22].data(), kUnitSize) == 0);

            // Path 3: EnsureWarm demand-fault path (units 2, 5, 8, 11, 14, 17, 20).
            for (size_t base_i : {size_t{2}, size_t{5}, size_t{8}, size_t{11}, size_t{14}, size_t{17}, size_t{20}}) {
                CHECK(mem.EnsureWarm(kFirst + base_i, kBase + base_i * kUnitSize));
                CHECK(mem.GetUnitState(kFirst + base_i) == UnitState::Warm);
                CHECK(std::memcmp(mem.FastmemBase() + kBase + base_i * kUnitSize,
                                  expected[base_i].data(), kUnitSize) == 0);
            }
            CHECK(mem.GetResidency().errors == 0u);
            mem.Shutdown();
        }

        // =====================================================================
        // Subtest 2: KSM 128-bit Dedup + CoW + Refcount Reclaim (Deterministic)
        // =====================================================================
        uint64_t ksm_hits_report = 0u;
        uint64_t ksm_saved_report = 0u;
        {
            mariachii_host_set_dm_pool_bytes(1024ull * mib);
            mariachii_host_set_flex_available(512ull * mib);
            platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);

            GuestMemory mem;
            CHECK(mem.Init());
            mem.launch_ns_ = platform::NowNs() - 100'000'000'000ull;
            mem.SetPackerMode(1u); // Steady single-packer mode
            mem.SetLazyFastmemRange(kBase, 12u * kUnitSize, kFirst);

            std::vector<uint8_t> page_orig(kUnitSize), page_bitflip(kUnitSize), page_distinct(kUnitSize);
            fill_ptr64_shuf8(page_orig.data(), 777u);
            page_bitflip = page_orig;
            page_bitflip[12345u] ^= 0x01u; // Single-bit flip must NOT dedup!
            fill_sparse64b(page_distinct.data(), 4242u);

            // Step A: Pack unit 0 first so it establishes the canonical KSM entry.
            mem.park_sec_[kFirst + 0u].store(999999u, std::memory_order_relaxed);
            CHECK(mem.EnsureWarm(kFirst + 0u, kBase));
            std::memcpy(mem.FastmemBase() + kBase, page_orig.data(), kUnitSize);
            mem.history_[kFirst + 0u].no_swap_until.store(500u, std::memory_order_relaxed);
            CHECK(mem.CoolRange(kFirst + 0u, 1u) == 1u);
            mem.park_sec_[kFirst + 0u].store(1u, std::memory_order_release);
            CHECK(wait_packed(mem, kFirst + 0u, 1u));

            const uint64_t pw0 = mem.unit_table_[kFirst + 0u].load(std::memory_order_acquire);
            const uint32_t slot0 = static_cast<uint32_t>(pw0 >> GuestMemory::kPhysShift);
            CHECK(slot0 < GuestMemory::kMaxPackedSlots);
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot0) == 1u);
            const uint32_t gen0 = mem.GetPackedSlotMetaGenForTest(slot0);
            const uint32_t slot0_sz = mem.packed_slots_[slot0].size;
            const uint16_t slot0_slab = mem.packed_slots_[slot0].slab_idx;
            CHECK(slot0_sz > 0u && !GuestMemory::IsAnySwapSize(slot0_sz));
            CHECK(mem.GetResidency().packed_bytes == slot0_sz);

            // Step B: Pack 7 duplicates [1..7], 1 single-bit-flipped [8], and 1 distinct [9].
            for (size_t i = 1u; i < 10u; ++i) {
                const size_t u = kFirst + i;
                mem.park_sec_[u].store(999999u, std::memory_order_relaxed);
                CHECK(mem.EnsureWarm(u, kBase + i * kUnitSize));
                const uint8_t* src = (i < 8u) ? page_orig.data()
                                              : ((i == 8u) ? page_bitflip.data() : page_distinct.data());
                std::memcpy(mem.FastmemBase() + kBase + i * kUnitSize, src, kUnitSize);
                mem.history_[u].no_swap_until.store(500u, std::memory_order_relaxed);
            }
            CHECK(mem.CoolRange(kFirst + 1u, 9u) == 9u);
            for (size_t i = 1u; i < 10u; ++i) {
                mem.park_sec_[kFirst + i].store(1u, std::memory_order_release);
            }
            CHECK(wait_packed(mem, kFirst + 1u, 9u));

            // Verify 8-way sharing on slot0 and isolation of bitflip & distinct pages.
            for (size_t i = 0u; i < 8u; ++i) {
                const uint64_t pwi = mem.unit_table_[kFirst + i].load(std::memory_order_acquire);
                CHECK(static_cast<UnitState>(pwi & GuestMemory::kStateMask) == UnitState::Packed);
                CHECK(static_cast<uint32_t>(pwi >> GuestMemory::kPhysShift) == slot0);
            }
            const uint32_t slot8 =
                static_cast<uint32_t>(mem.unit_table_[kFirst + 8u].load(std::memory_order_acquire) >>
                                      GuestMemory::kPhysShift);
            const uint32_t slot9 =
                static_cast<uint32_t>(mem.unit_table_[kFirst + 9u].load(std::memory_order_acquire) >>
                                      GuestMemory::kPhysShift);
            CHECK(slot8 != slot0 && slot9 != slot0 && slot8 != slot9);
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot0) == 8u);
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot8) == 1u);
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot9) == 1u);
            if (slot0_slab < GuestMemory::kMaxFlexPackSlabs) {
                CHECK(mem.IsSlabKsmSharedForTest(slot0_slab));
            }
            const auto res_ksm = mem.GetResidency();
            CHECK(res_ksm.ksm_hits >= 7u);
            CHECK(res_ksm.ksm_saved_bytes >= 7ull * slot0_sz);
            CHECK(res_ksm.ksm_collisions == 0u);
            const uint64_t expected_total_bytes =
                uint64_t{slot0_sz} + mem.packed_slots_[slot8].size + mem.packed_slots_[slot9].size;
            CHECK(res_ksm.packed_bytes == expected_total_bytes);
            ksm_hits_report = res_ksm.ksm_hits;
            ksm_saved_report = res_ksm.ksm_saved_bytes;

            // Step C: CoW unpack isolation on unit 0 + mutation + verify siblings intact.
            mem.SetPackerMode(2u);
            usleep(10000);
            CHECK(mem.EnsureWarm(kFirst + 0u, kBase));
            CHECK(std::memcmp(mem.FastmemBase() + kBase, page_orig.data(), kUnitSize) == 0);
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot0) == 7u);
            std::memset(mem.FastmemBase() + kBase, 0xCC, 4096u); // Mutate unpacked unit 0!

            std::vector<uint8_t> verify_buf(kUnitSize);
            for (size_t i = 1u; i < 8u; ++i) {
                const uint8_t* got = mem.ReadFastmemNoUnpack(
                    mem.FastmemBase() + kBase + i * kUnitSize, kUnitSize,
                    verify_buf.data(), verify_buf.size(), nullptr, nullptr);
                CHECK(got == verify_buf.data());
                CHECK(std::memcmp(got, page_orig.data(), kUnitSize) == 0);
            }
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot0) == 7u);
            CHECK(mem.EnsureWarm(kFirst + 8u, kBase + 8u * kUnitSize));
            CHECK(std::memcmp(mem.FastmemBase() + kBase + 8u * kUnitSize, page_bitflip.data(), kUnitSize) == 0);
            CHECK(mem.EnsureWarm(kFirst + 9u, kBase + 9u * kUnitSize));
            CHECK(std::memcmp(mem.FastmemBase() + kBase + 9u * kUnitSize, page_distinct.data(), kUnitSize) == 0);

            // Release remaining lazy units + reap -> refcnt==0, gen incremented, packed_bytes==0.
            mem.ReleaseLazyUnits(kFirst, 10u);
            mem.ReapPackedSlots();
            CHECK(mem.GetPackedSlotMetaRefCountForTest(slot0) == 0u);
            CHECK(mem.GetPackedSlotMetaGenForTest(slot0) == gen0 + 1u);
            CHECK(mem.packed_slots_[slot0].state.load(std::memory_order_acquire) == 0u);
            CHECK(mem.GetResidency().packed_bytes == 0u);
            CHECK(mem.GetResidency().packed_units == 0u);
            CHECK(mem.GetResidency().errors == 0u);
            mem.Shutdown();
        }

        // =====================================================================
        // Subtest 3: Burst Multi-Core Transition & External-DM Reclaim Stress
        // =====================================================================
        uint64_t burst_units_report = 0u;
        double burst_ms_report = 0.0;
        double burst_mbps_report = 0.0;
        {
            mariachii_host_set_dm_pool_bytes(1024ull * mib);
            mariachii_host_set_flex_available(512ull * mib);
            platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);

            GuestMemory mem;
            CHECK(mem.Init());
            CHECK(mem.GetBurstHelperCount() == 3u);
            mem.launch_ns_ = platform::NowNs() - 100'000'000'000ull;

            // 3A: Verify packer_mode == 2 ("Off") keeps burst_packed_units == 0.
            mem.SetPackerMode(2u);
            constexpr size_t kBurstUnits = 256u;
            mem.SetLazyFastmemRange(kBase, kBurstUnits * kUnitSize, kFirst);

            std::vector<std::vector<uint8_t>> expected(kBurstUnits, std::vector<uint8_t>(kUnitSize));
            for (size_t i = 0u; i < 32u; ++i) {
                fill_sparse64b(expected[i].data(), i + 1u);
                CHECK(mem.EnsureWarm(kFirst + i, kBase + i * kUnitSize));
                std::memcpy(mem.FastmemBase() + kBase + i * kUnitSize, expected[i].data(), kUnitSize);
                mem.history_[kFirst + i].no_swap_until.store(500u, std::memory_order_relaxed);
            }
            mem.BeginSceneTransitionReclaim();
            usleep(20000);
            mem.EndSceneTransitionReclaim();
            (void)mem.ReclaimForExternalDm(512ull * mib, 256ull * mib);
            CHECK(mem.GetResidency().burst_packed_units == 0u);

            // 3B: Populate 256 cold compressible units across Float32/Ptr64/Sparse/identical pages,
            // run overlapping transition + external-DM burst reclaim with packer_mode != 2u.
            for (size_t i = 0u; i < kBurstUnits; ++i) {
                uint8_t* p = expected[i].data();
                if ((i & 3u) == 0u) {
                    fill_float32_shuf4(p, static_cast<uint32_t>(i / 16u + 1u));
                } else if ((i & 3u) == 1u) {
                    fill_ptr64_shuf8(p, (i / 16u) + 50u);
                } else if ((i & 3u) == 2u) {
                    fill_sparse64b(p, (i / 8u) + 100u);
                } else {
                    fill_uniform64(p, 0xA0A0B0B0C0C0D0D0ull + ((i / 16u) & 3u));
                }
                CHECK(mem.EnsureWarm(kFirst + i, kBase + i * kUnitSize));
                std::memcpy(mem.FastmemBase() + kBase + i * kUnitSize, p, kUnitSize);
                mem.history_[kFirst + i].no_swap_until.store(500u, std::memory_order_relaxed);
            }

            mem.SetPackerMode(0u);
            const auto t0 = std::chrono::steady_clock::now();
            mem.BeginSceneTransitionReclaim();
            // Trigger overlapping external-DM reclaim while transition burst is active.
            (void)mem.ReclaimForExternalDm(1024ull * mib, 1024ull * mib);
            for (int ms = 0; ms < 3000; ++ms) {
                if (mem.transition_pass_done_.load(std::memory_order_acquire) != 0u) {
                    bool all_done = true;
                    for (size_t i = 0u; i < kBurstUnits; ++i) {
                        if (mem.GetUnitState(kFirst + i) != UnitState::Packed) {
                            all_done = false;
                            break;
                        }
                    }
                    if (all_done) break;
                }
                usleep(1000);
            }
            mem.EndSceneTransitionReclaim();
            const auto t1 = std::chrono::steady_clock::now();

            CHECK(wait_packed(mem, kFirst, kBurstUnits));
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double total_mb = static_cast<double>(kBurstUnits * kUnitSize) / (1024.0 * 1024.0);
            burst_ms_report = dt_ms;
            burst_mbps_report = (dt_ms > 0.0) ? (total_mb / (dt_ms / 1000.0)) : 0.0;

            const auto res_burst = mem.GetResidency();
            CHECK(res_burst.burst_packed_units > 0u);
            CHECK(res_burst.errors == 0u);
            burst_units_report = res_burst.burst_packed_units;

            // Pause packer and verify bit-exact restore on EnsureWarm for all 256 units.
            mem.SetPackerMode(2u);
            usleep(10000);
            for (size_t i = 0u; i < kBurstUnits; ++i) {
                CHECK(mem.EnsureWarm(kFirst + i, kBase + i * kUnitSize));
                CHECK(std::memcmp(mem.FastmemBase() + kBase + i * kUnitSize,
                                  expected[i].data(), kUnitSize) == 0);
            }
            CHECK(mem.GetResidency().errors == 0u);
            mem.Shutdown();

            struct ps5_memory_stats after{};
            CHECK(ps5_memory_query(&after));
            CHECK(after.free_bytes == after.total_bytes);
        }

        // =====================================================================
        // Subtest 4: CleanRoMeta 128-bit Digest Verification & Expanded Capacity
        // =====================================================================
        {
            mariachii_host_set_dm_pool_bytes(1024ull * mib);
            mariachii_host_set_flex_available(512ull * mib);
            platform::UpdateCachedDmStats(1024ull * mib, 960ull * mib, 960ull * mib);

            constexpr size_t kRoFds = 80u; // > 64 (validates kMaxCleanRoFds = 128 expansion)
            std::vector<int> fds(kRoFds, -1);
            auto close_fds = [&]() {
                for (int& fd : fds) {
                    if (fd >= 0) {
                        close(fd);
                        fd = -1;
                    }
                }
            };
            std::vector<std::vector<uint8_t>> ro_pages(kRoFds, std::vector<uint8_t>(kUnitSize));
            for (size_t i = 0u; i < kRoFds; ++i) {
                fds[i] = memfd_create("mariachii_clean_ro_test", 0);
                if (fds[i] < 0) {
                    close_fds();
                    CHECK(false);
                }
                fill_sparse64b(ro_pages[i].data(), 9000u + i);
                std::memcpy(ro_pages[i].data(), &i, sizeof(i));
                const ssize_t wr = pwrite(fds[i], ro_pages[i].data(), kUnitSize, 0);
                if (wr != static_cast<ssize_t>(kUnitSize)) {
                    close_fds();
                    CHECK(false);
                }
            }

            GuestMemory mem;
            if (!mem.Init()) {
                close_fds();
                CHECK(false);
            }
            mem.launch_ns_ = platform::NowNs() - 100'000'000'000ull;
            mem.SetPackerMode(1u);
            mem.SetLazyFastmemRange(kBase, kRoFds * kUnitSize, kFirst);

            for (size_t i = 0u; i < kRoFds; ++i) {
                const size_t u = kFirst + i;
                mem.park_sec_[u].store(999999u, std::memory_order_relaxed);
                if (!mem.EnsureWarm(u, kBase + i * kUnitSize)) {
                    mem.Shutdown();
                    close_fds();
                    CHECK(false);
                }
                if (i == kRoFds - 1u) {
                    // Exercise split-read Digest128Stream path on FD > 64 using BeginHostIoRange/EndHostIoRange.
                    for (size_t off = 0u; off < kUnitSize; off += 16384u) {
                        const uint64_t gva = kBase + i * kUnitSize + off;
                        GuestMemory::HostIoPin pin{};
                        if (!mem.BeginHostIoRange(gva, 16384u, &pin)) {
                            mem.Shutdown();
                            close_fds();
                            CHECK(false);
                        }
                        std::memcpy(mem.FastmemBase() + gva, ro_pages[i].data() + off, 16384u);
                        mem.NoteCleanRoRead(gva, 16384u, fds[i], 1ull, 0ull,
                                            ro_pages[i].data() + off);
                        mem.EndHostIoRange(pin);
                    }
                } else {
                    std::memcpy(mem.FastmemBase() + kBase + i * kUnitSize, ro_pages[i].data(), kUnitSize);
                    mem.NoteCleanRoRead(kBase + i * kUnitSize, kUnitSize, fds[i], 1ull, 0ull,
                                        ro_pages[i].data());
                }
                mem.history_[u].no_swap_until.store(0u, std::memory_order_relaxed);
            }
            CHECK(mem.clean_ro_fd_count_.load(std::memory_order_acquire) == kRoFds);
            CHECK(mem.CoolRange(kFirst, kRoFds) == kRoFds);
            for (size_t i = 0u; i < kRoFds; ++i) {
                mem.park_sec_[kFirst + i].store(1u, std::memory_order_release);
            }
            if (!wait_packed(mem, kFirst, kRoFds)) {
                mem.Shutdown();
                close_fds();
                CHECK(false);
            }
            mem.SetPackerMode(2u);
            usleep(10000);

            const auto res_ro = mem.GetResidency();
            CHECK(res_ro.clean_ro_discards >= kRoFds);
            CHECK(res_ro.errors == 0u);
            for (size_t i = 0u; i < kRoFds; ++i) {
                const uint64_t pw = mem.unit_table_[kFirst + i].load(std::memory_order_acquire);
                CHECK(static_cast<UnitState>(pw & GuestMemory::kStateMask) == UnitState::Packed);
                const uint32_t sidx = static_cast<uint32_t>(pw >> GuestMemory::kPhysShift);
                CHECK(sidx < GuestMemory::kMaxPackedSlots);
                CHECK(mem.packed_slots_[sidx].size == GuestMemory::kCleanRoMarker);
            }

            // Valid reload on FD slots >= 64 (full unit 70 + split-read unit 79).
            std::vector<uint8_t> ro_scratch(kUnitSize);
            const uint8_t* ptr70 = mem.ReadFastmemNoUnpack(
                mem.FastmemBase() + kBase + 70u * kUnitSize, kUnitSize,
                ro_scratch.data(), ro_scratch.size(), nullptr, nullptr);
            CHECK(ptr70 == ro_scratch.data());
            CHECK(std::memcmp(ptr70, ro_pages[70].data(), kUnitSize) == 0);
            CHECK(mem.EnsureWarm(kFirst + 79u, kBase + 79u * kUnitSize));
            CHECK(std::memcmp(mem.FastmemBase() + kBase + 79u * kUnitSize, ro_pages[79].data(), kUnitSize) == 0);
            CHECK(mem.GetResidency().clean_ro_reads >= 2u);
            CHECK(mem.GetResidency().errors == 0u);

            // Corrupt backing FD data on slots 71 and 72 -> digest verification MUST reject cleanly!
            uint8_t corrupt_chunk[64]{};
            std::memset(corrupt_chunk, 0xA5, sizeof(corrupt_chunk));
            CHECK(pwrite(fds[71], corrupt_chunk, sizeof(corrupt_chunk), 4096) ==
                  static_cast<ssize_t>(sizeof(corrupt_chunk)));
            CHECK(pwrite(fds[72], corrupt_chunk, sizeof(corrupt_chunk), 8192) ==
                  static_cast<ssize_t>(sizeof(corrupt_chunk)));

            const uint8_t* fptr71 = mem.FastmemBase() + kBase + 71u * kUnitSize;
            const uint8_t* bad_read = mem.ReadFastmemNoUnpack(
                fptr71, kUnitSize, ro_scratch.data(), ro_scratch.size(), nullptr, nullptr);
            CHECK(bad_read == fptr71); // Failed ReadFastmemNoUnpack returns fastmem_ptr, never dst_buf!
            CHECK(mem.GetResidency().errors >= 1u);

            const uint64_t errs_before = mem.GetResidency().errors;
            CHECK(!mem.EnsureWarm(kFirst + 72u, kBase + 72u * kUnitSize));
            CHECK(mem.GetResidency().errors > errs_before);

            mem.Shutdown();
            close_fds();
        }

        // Restore host shim defaults for subsequent tests.
        mariachii_host_set_dm_pool_bytes(12ull << 30);
        mariachii_host_set_flex_available(512ull << 20);
        platform::UpdateCachedDmStats(12ull << 30, 12ull << 30, 12ull << 30);

        std::printf("page_codec_residency: KSM hits=%llu saved=%llu bytes | "
                    "Burst packed=%llu units in %.2f ms (%.1f MB/s)\n",
                    static_cast<unsigned long long>(ksm_hits_report),
                    static_cast<unsigned long long>(ksm_saved_report),
                    static_cast<unsigned long long>(burst_units_report),
                    burst_ms_report,
                    burst_mbps_report);
        return true;
    }
};

} // namespace mariachii::memory

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : nullptr;
    if (!filter || std::strcmp(filter, "prefetch") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestPrefetchResidency()) return 1;
        if (!mariachii::memory::ResidencyUnitTest::TestEventDrivenPrefetchAndCoalescedRun()) return 1;
    }
    if (!filter || std::strcmp(filter, "hysteresis") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestResidencyHysteresis()) return 1;
    }
    if (!filter || std::strcmp(filter, "fatslim") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestFatSlimSimulator()) return 1;
        if (!mariachii::memory::ResidencyUnitTest::TestFatSlimTransitionAndSwapStormGuard()) return 1;
    }
    if (!filter || std::strcmp(filter, "codec") == 0) {
        if (!mariachii::memory::ResidencyUnitTest::TestPageCodecKsmAndBurst()) return 1;
    }
    std::printf("residency_tests: PASS (%s)\n", filter ? filter : "all");
    return 0;
}

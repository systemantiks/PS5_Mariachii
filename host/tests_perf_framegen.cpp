// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tests_main_internal.h"
#include "gpu/volume_upload.h"

void TestPhase3MemoryInvariants() {
    std::printf("[Test] Phase 3 Direct Memory invariants (ShaderReserve, JitMemory, TextureCache)...\n");
    // 1. ShaderReserve stays trimmed to 4 x 8 MiB = 32 MiB (1 arena per CCX-1 worker, never 64 MiB bloat).
    CHECK(platform::ShaderReserve::kCount == 4u, "ShaderReserve::kCount == 4 (32 MiB)");
    CHECK(platform::ShaderReserve::kCount * platform::ShaderReserve::kArena == 32u * 1024u * 1024u,
          "ShaderReserve total == 32 MiB");

    // 2. JitMemory demand-paged anonymous mmap hash table supports Lookup/Publish cleanly.
    {
        cpu::JitMemory jm;
        CHECK(jm.Init(4u * 1024u * 1024u), "JitMemory::Init(4 MiB)");
        CHECK(jm.Lookup(0x08001000ull) == nullptr, "empty JitMemory lookup returns null");
        const cpu::JitSlice sl = jm.Reserve(64u);
        CHECK(sl.rx != nullptr && sl.rw != nullptr, "JitMemory::Reserve(64)");
        jm.Commit(sl, 16u);
        CHECK(jm.Publish(0x08001000ull, sl.rx), "JitMemory::Publish");
        CHECK(jm.Lookup(0x08001000ull) == sl.rx, "JitMemory::Lookup returns published block");
        CHECK(jm.Publish(0x10002000ull, sl.rx), "JitMemory::Publish above flat window");
        CHECK(jm.Lookup(0x10002000ull) == sl.rx, "JitMemory::Lookup above flat window via mmap table_");
        jm.Shutdown();
    }

    // 3. TextureCache slab class sizes and total slab bytes stay bounded to avoid trapped fragmentation.
    CHECK(gpu::TextureCache::SlabTotalBytes(0u) <= 4u * 1024u * 1024u, "small slab <= 4 MiB");
    CHECK(gpu::TextureCache::SlabClassForReq(64u * 1024u, 4096u) < gpu::TextureCache::kSlabClasses,
          "64 KiB texture maps to a slab class");
    CHECK(gpu::TextureCache::SlabClassForReq(4u * 1024u * 1024u, 65536u) < gpu::TextureCache::kSlabClasses,
          "4 MiB texture maps to a slab class");

    // 4. Tier-2 Lever 2: TextureCache adaptive off-camera stale age feedback controller.
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        CHECK(ctrl.stale_age == 300u, "adaptive_stale_age starts at 300f");
        // Quiet frames stay at 300f floor.
        for (uint32_t f = 1u; f <= 125u; ++f) ctrl.OnFrameEnd(f, (f == 50u) ? 2u : 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames keep adaptive_stale_age at 300f floor");
        // Post-transition grace ignores entrance-walk bursts without ratcheting stale_age.
        ctrl.OnFrameEnd(126u, 16u, /*in_transition_grace=*/true);
        CHECK(ctrl.stale_age == 300u, "transition grace suppresses stale_age ratchet");
        // Real burst (>= 6/frame) outside grace -> immediate +120f backoff and 120f cooldown.
        ctrl.OnFrameEnd(127u, 6u);
        CHECK(ctrl.stale_age == 420u, "reupload burst >=6/f backs off to 420f");
        CHECK(ctrl.backoff_until == 127u + 120u, "reupload burst arms 120f cooldown");
        // Heavy sustained reuploads (>48/64f) cap cleanly at 720f.
        for (uint32_t i = 0; i < 64u; ++i) ctrl.OnFrameEnd(128u + i, 2u);
        CHECK(ctrl.stale_age == 720u, "heavy sustained reuploads cap backoff at 720f");
    }
    {
        using Cache = gpu::TextureCache;
        constexpr uint64_t m = 1ull << 20;
        CHECK(Cache::ReuseAge(150, 150) == 0 && Cache::ReuseAge(2100, 180) == 0 &&
              Cache::ReuseAge(401, 1) == 900 && Cache::ReuseAge(681, 1) == 1360 &&
              Cache::ReuseAge(1020, 1) == 1800, "only recent refaults get bounded protection");
        gpu::CachedTexture e{};
        e.last_frame = 50;
        CHECK(!Cache::KeepReused(e, 400), "one-shot texture remains reclaimable");
        e.reuse_age = Cache::ReuseAge(50, UINT32_MAX - 449u);
        CHECK(Cache::KeepReused(e, 1050) && !Cache::KeepReused(e, 1051),
              "reuse window expires across frame wrap");
        e.sparse_idx = 0;
        CHECK(!Cache::KeepReused(e, 400), "sparse residency stays independent");
        auto eligible = [](bool playing, uint64_t free, uint64_t largest, uint64_t slack,
                           uint64_t total, size_t slots) {
            return Cache::AllowReuse(playing, free*m, largest*m, slack*m, total*m, 2750*m, slots);
        };
        CHECK(eligible(true, 1024, 512, 60, 1550, 1024) &&
              !eligible(false, 1024, 512, 60, 1550, 1024) &&
              !eligible(true, 895, 512, 60, 1550, 1024) &&
              !eligible(true, 1024, 64, 60, 1550, 1024) &&
              !eligible(true, 1024, 512, 161, 1550, 1024) &&
              !eligible(true, 1024, 512, 60, 2750, 1024) &&
              !eligible(true, 1024, 512, 60, 1550, 16384),
              "load, pressure, fragmentation and slot limits take precedence");
        CHECK(Cache::AllowReuse(true, 640*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 639*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 191*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 256*m, 32*m, 2500*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, UINT64_MAX, 32*m, 1600*m, 2750*m, 1024, true),
              "retention in the soft-pressure band needs verified spare capacity");
        CHECK(Cache::CameraReturnAge(360, true, true, 704*m, 192*m, 1600*m, 2750*m) == 900 &&
              Cache::CameraReturnAge(360, true, true, 703*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(360, false, true, 900*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(1100, true, true, 900*m, 192*m, 1600*m, 2750*m) == 1100,
              "protect the initial return without extending pressure or shortening learned lifetimes");
    }

    // 5. Tier-2 Lever 3: Quiesced-epoch A64Jit cold cache reclamation under 4 concurrent threads.
    {
        constexpr uint64_t mib = 1ull << 20;
        CHECK(!cpu::A64Jit::ShouldReclaimCode(1106 * mib, 284 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(320 * mib, 448 * mib, false),
              "retain hot code during gameplay with sufficient free memory");
        CHECK(cpu::A64Jit::ShouldReclaimCode(319 * mib, 192 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(319 * mib, 191 * mib, false),
              "only reset a substantial cache under sustained pressure");
        CHECK(cpu::A64Jit::ShouldReclaimCode(1106 * mib, 160 * mib, true) &&
              !cpu::A64Jit::ShouldReclaimCode(8192 * mib, 160 * mib, true),
              "preserve transition reclamation and ample-memory exemption");
        constexpr uint64_t kFlatVa = 0x08000000ull;
        constexpr size_t kMapSz = 4u << 20;
        void* raw = mmap(nullptr, kMapSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap guest window for JIT reclaim test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kFlatVa;
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 8u << 20), "A64Jit::Init for reclaim test");
            // Helper at kFlatVa + 0x100: add x0, x0, #3; ret
            const uint32_t helper[] = {
                0x91000C00u, // add x0, x0, #3
                0xD65F03C0u, // ret
            };
            // Indirect helper at kFlatVa + 0x140: add x0, x0, #5; ret
            const uint32_t ind_helper[] = {
                0x91001400u, // add x0, x0, #5
                0xD65F03C0u, // ret
            };
            // Loop at kFlatVa + 0x000:
            //   x19 = count, x20 = &ind_helper, x0 = acc
            // loop:
            //   bl +0x100 (helper: acc += 3)
            //   blr x20   (ind_helper: acc += 5, exercises icache + RSB!)
            //   subs x19, x19, #1
            //   b.ne loop
            //   svc #0
            const uint32_t main_prog[] = {
                0x94000040u, // bl +0x100 -> 0x08000100
                0xD63F0280u, // blr x20   -> 0x08000140
                0xF1000673u, // subs x19, x19, #1
                0x54FFFFA1u, // b.ne -12 (back to bl)
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kFlatVa, main_prog, sizeof(main_prog));
            std::memcpy(fastmem + kFlatVa + 0x100u, helper, sizeof(helper));
            std::memcpy(fastmem + kFlatVa + 0x140u, ind_helper, sizeof(ind_helper));

            constexpr uint64_t kIters = 120000ull;
            struct WorkerArg {
                cpu::A64Jit* jit;
                uint32_t core;
                uint64_t sp;
                uint64_t acc_out;
                cpu::HaltReason halt;
                std::atomic<bool>* done;
            };
            std::atomic<bool> done_flags[4]{};
            WorkerArg args[4]{};
            pthread_t tids[4]{};
            for (uint32_t c = 0; c < 4u; ++c) {
                args[c] = {&jit, c, kFlatVa + (1u << 20) + c * 0x10000u, 0, cpu::HaltReason::None, &done_flags[c]};
                pthread_create(
                    &tids[c], nullptr,
                    [](void* p) -> void* {
                        auto* a = static_cast<WorkerArg*>(p);
                        cpu::CpuState st{};
                        a->jit->InitState(st, a->core, kFlatVa, a->sp);
                        st.x[0] = 0;
                        st.x[19] = kIters;
                        st.x[20] = kFlatVa + 0x140u;
                        a->halt = a->jit->RunUntilHalt(st);
                        a->acc_out = st.x[0];
                        a->done->store(true, std::memory_order_release);
                        return nullptr;
                    },
                    &args[c]);
            }
            uint32_t reclaims = 0u;
            size_t total_freed = 0u;
            for (int r = 0; r < 12; ++r) {
                usleep(3000);
                const size_t f = jit.ReclaimColdCacheNow();
                if (f > 0u) {
                    ++reclaims;
                    total_freed += f;
                }
                if (done_flags[0].load() && done_flags[1].load() &&
                    done_flags[2].load() && done_flags[3].load()) {
                    break;
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) pthread_join(tids[c], nullptr);
            CHECK(reclaims >= 1u && total_freed > 0u, "JIT cold cache reclaim freed bytes (reclaims=%u freed=%zu)",
                  reclaims, total_freed);
            CHECK(jit.JitEpoch() >= 1u, "JIT epoch advanced after reclaim");
            for (uint32_t c = 0; c < 4u; ++c) {
                CHECK(args[c].halt == cpu::HaltReason::Svc && args[c].acc_out == kIters * 8ull,
                      "JIT reclaim core %u exact result (halt=%u acc=%llu want=%llu)",
                      c, static_cast<unsigned>(args[c].halt),
                      static_cast<unsigned long long>(args[c].acc_out),
                      static_cast<unsigned long long>(kIters * 8ull));
            }
            jit.Shutdown();
            munmap(raw, kMapSz);
        }
    }
    std::printf("  PASS\n");
}

void TestFrameStatsCollector() {
    std::printf("[Test] FrameStatsCollector percentiles, top-5 spikes & ring wrap...\n");
    gpu::FrameStatsCollector fs{};
    // Empty dump must produce valid JSON with frames=0
    const std::string empty_json = fs.FormatJson();
    CHECK(empty_json.find("\"frames\":0") != std::string::npos, "empty frames=0");
    CHECK(empty_json.find("\"top5\":[]") != std::string::npos, "empty top5=[]");

    // Record 1000 frames: 988 at 16.67 ms, 10 at 20.00 ms, 1 at 35.00 ms, 1 huge spike at 42.50 ms
    for (uint32_t i = 0; i < 1000u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 100u + i;
        s.dt_ms = (i == 777u) ? 42.50f : ((i == 555u) ? 35.00f : ((i >= 990u) ? 20.00f : 16.67f));
        s.gc_ms = 8.0f;
        s.ps_ms = 5.0f;
        s.parse_ms = 4.0f;
        s.vb_ms = 0.5f;
        s.tex_ms = 2.0f;
        s.rec_ms = 1.5f;
        s.gpu_ms = 10.0f;
        s.overlap_eligible = true;
        s.overlap_active = ((i & 1u) == 0u);
        s.overlap_ms = s.overlap_active ? 1.0f : 0.0f;
        if (i == 777u) {
            s.faults = 14u;
            s.fault_ms = 6.25f;
            s.swap_reads = 3u;
            s.swap_read_ms = 4.10f;
            s.pso_compiles = 2u;
            s.pso_compile_ms = 12.00f;
            s.jit_compiles = 45u;
            s.jit_reclaims = 1u;
            s.spw_ms = 1.5f;
            s.spg_ms = 0.5f;
        }
        fs.Record(s);
    }
    const std::string j = fs.FormatJson();
    CHECK(fs.count == 1000u, "count=1000");
    CHECK(fs.drops == 12u, "drops=12 (got %u)", fs.drops);
    CHECK(fs.top5_count == 5u, "top5_count=5");
    CHECK(fs.top5[0].present_num == 877u && fs.top5[0].dt_ms == 42.50f, "top5[0] is 42.50ms spike");
    CHECK(fs.top5[1].present_num == 655u && fs.top5[1].dt_ms == 35.00f, "top5[1] is 35.00ms spike");
    CHECK(fs.top5[0].faults == 14u && fs.top5[0].swap_reads == 3u && fs.top5[0].pso_compiles == 2u,
          "top5[0] preserved spike counters");
    CHECK(j.find("\"frames\":1000") != std::string::npos, "json frames=1000");
    CHECK(j.find("\"p99_ms\":20.000") != std::string::npos, "json p99_ms=20.000");
    CHECK(j.find("\"p999_ms\":35.000") != std::string::npos, "json p999_ms=35.000");
    CHECK(j.find("\"max_ms\":42.500") != std::string::npos, "json max_ms=42.500");
    CHECK(j.find("\"overlap_pct\":50.00") != std::string::npos, "json overlap_pct=50.00");
    CHECK(j.find("\"syncpt_wait_ms\":2.00") != std::string::npos, "json syncpt_wait_ms=2.00");

    // Reset + wrap past 4096 entries
    fs.Reset();
    CHECK(fs.count == 0u && fs.drops == 0u && fs.top5_count == 0u, "Reset cleared state");
    for (uint32_t i = 0; i < 4200u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 2000u + i;
        s.dt_ms = 16.66f;
        fs.Record(s);
    }
    const std::string jw = fs.FormatJson();
    CHECK(jw.find("\"frames\":4200,\"ring_n\":4096") != std::string::npos, "ring wrap caps ring_n=4096");

    // Cold-cache hitch histogram (>33/>50/>100/>250ms) + compile_stall_ms + cold_compile JSON deltas
    fs.Reset();
    const auto before_def = shader::GetGlobalPsoCompileStats().async_deferred_draws;
    const auto before_done = shader::GetGlobalPsoCompileStats().async_completed_n;
    const float hitch_dts[] = {16.67f, 35.0f, 55.0f, 120.0f, 300.0f};
    for (uint32_t i = 0; i < 5u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 9000u + i;
        s.dt_ms = hitch_dts[i];
        s.pso_compile_ms = (i >= 1u) ? (hitch_dts[i] - 16.0f) : 0.0f;
        fs.Record(s);
    }
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncCompletedPso();
    CHECK(fs.hitch_gt33 == 4u && fs.hitch_gt50 == 3u && fs.hitch_gt100 == 2u && fs.hitch_gt250 == 1u,
          "hitch histogram (%u,%u,%u,%u)", fs.hitch_gt33, fs.hitch_gt50, fs.hitch_gt100, fs.hitch_gt250);
    const std::string jh = fs.FormatJson();
    CHECK(jh.find("\"hitch_gt33\":4,\"hitch_gt50\":3,\"hitch_gt100\":2,\"hitch_gt250\":1") != std::string::npos,
          "json hitch histogram");
    CHECK(jh.find("\"async_deferred_draws\":2,\"async_completed_n\":1") != std::string::npos,
          "json cold_compile async deltas");
    CHECK(shader::GetGlobalPsoCompileStats().async_deferred_draws == before_def + 2u &&
          shader::GetGlobalPsoCompileStats().async_completed_n == before_done + 1u,
          "GlobalPsoTelemetry async counters incremented");
    std::printf("  PASS\n");
}

void TestColdCacheInvariants() {
    std::printf("[TEST] Cold-Cache SPIR-V Set Rewrite & PendingAco Invariants...\n");
    // 1. RewriteSpirvDescriptorSet: OpDecorate <id> DescriptorSet 0 -> 1 preserves validity & bindings
    {
        std::vector<uint32_t> spv(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
        uint32_t ds_before = 0u, bind_before = 0u;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds_before;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_before;
            }
            i += wc;
        }
        CHECK(ds_before == 1u && bind_before == 1u, "kTestVertSpv has 1 DescriptorSet=0 and 1 Binding=0");
        shader::RewriteSpirvDescriptorSet(spv, 1u);
        uint32_t ds0_after = 0u, ds1_after = 0u, bind_after = 0u;
        i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds0_after;
                if (spv[i + 2u] == 34u && spv[i + 3u] == 1u) ++ds1_after;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_after;
            }
            i += wc;
        }
        CHECK(ds0_after == 0u && ds1_after == 1u && bind_after == 1u,
              "RewriteSpirvDescriptorSet rewrote only DescriptorSet 0->1");
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        CHECK(tools.Validate(spv), "Rewritten SPIR-V passes spirv-val");
    }
    // 2. PendingAcoJob preserves is_swapchain flag for Layer 3B critical-pass protection
    {
        shader::PipelineCache pc;
        shader::PipelineCache::PendingAcoJob j{};
        j.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j.pipeline_id = 7u;
        j.is_swapchain = true;
        pc.EnqueuePendingAco(std::move(j));
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 1u && taken[0].is_swapchain, "PendingAcoJob preserves is_swapchain");
    }
    // 3. Split-set non-GS VS+FS with sparse varyings (Generic0 + Generic2, skipping Generic1)
    //    must preserve Location 2 in BOTH VS output and FS input (guards against accidental
    //    geometry::Pack running on pre-translated non-GS FS IR) AND survive StageRamCache reuse.
    {
        struct Sm86Insn { uint32_t words[4]; };
        using Instruction = Sm86Insn;
        constexpr size_t kArenaSz = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap sparse-varying test arena");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kVsVa = 0x10000000ull;
            constexpr uint64_t kFsVa = 0x10001000ull;
            constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
            auto make_mov_f = [](uint32_t rd, uint32_t bits) -> Instruction {
                return Instruction{{0x00007802u | ((rd & 0xFFu) << 16), bits, 0x00000f00u, 0x000fe200u}};
            };
            auto make_ast = [](uint32_t addr, uint32_t reg, uint32_t comps) -> Instruction {
                return Instruction{{0xff007322u, (reg & 0xFFu) | ((addr & 0x3FFu) << 8),
                                    0x000000ffu | (((comps - 1u) & 3u) << 10), 0u}};
            };
            auto make_ipa = [](uint32_t rd, uint32_t addr) -> Instruction {
                return Instruction{{0x00007326u | ((rd & 0xFFu) << 16), 0x000000ffu,
                                    ((addr >> 2) & 0xFFu) | (7u << 17), 0u}};
            };

            // VS SPH (128B): sph_type=1, version=3, shader_type=1 (VertexB), omap Position + Generic0 + Generic2
            uint8_t vs_hdr[128]{};
            const uint32_t vs_c0 = 1u | (3u << 5) | (1u << 10);
            std::memcpy(vs_hdr + 0x00, &vs_c0, 4);
            vs_hdr[0x37] = 0xF0u; // omap_systemb position xyzw
            vs_hdr[0x38] = 0x0Fu; // omap_generic_vector[0] low nibble = Generic0 xyzw
            vs_hdr[0x39] = 0x0Fu; // omap_generic_vector[1] low nibble = Generic2 xyzw (Generic1 skipped!)
            std::memcpy(fm + kVsVa, vs_hdr, sizeof(vs_hdr));
            const Instruction vs_prog[] = {
                make_mov_f(0u, 0x3f800000u),
                make_mov_f(1u, 0x3f800000u),
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                make_ast(0x70u, 0u, 4u), // Position
                make_ast(0x80u, 0u, 1u), // Generic0.x
                make_ast(0xA0u, 1u, 1u), // Generic2.x (skipping Generic1 = 0x90)
                kExit,
            };
            std::memcpy(fm + kVsVa + 128u, vs_prog, sizeof(vs_prog));

            // FS SPH (128B): sph_type=2, version=3, shader_type=5 (Fragment), imap Generic0 & Generic2, omap RT0 RGBA
            uint8_t fs_hdr[128]{};
            const uint32_t fs_c0 = 2u | (3u << 5) | (5u << 10);
            std::memcpy(fs_hdr + 0x00, &fs_c0, 4);
            fs_hdr[0x18 + 0u] = 0x55u; // imap_generic_vector[0] Perspective
            fs_hdr[0x18 + 2u] = 0x55u; // imap_generic_vector[2] Perspective (Generic1 unused!)
            const uint32_t fs_omap_target = 0xFu;
            std::memcpy(fs_hdr + 0x48, &fs_omap_target, 4);
            std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
            const Instruction fs_prog[] = {
                make_ipa(0u, 0x80u), // R0 = Generic0.x (Location 0)
                make_ipa(1u, 0xA0u), // R1 = Generic2.x (Location 2)
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                kExit,
            };
            std::memcpy(fm + kFsVa + 128u, fs_prog, sizeof(fs_prog));

            shader::ShaderEnvContext env{};
            env.fastmem_base = fm;
            env.translate_va = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            env.split_descriptor_sets = true;
            shader::ClearStageRamCache();
            const auto pair1 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
            CHECK(pair1.ok, "Sparse-varying split-set VS+FS compile failed: %s", pair1.error);
            if (pair1.ok) {
                std::string vs_err, fs_err;
                CHECK(ValidateSpirv(pair1.vs_spirv, &vs_err), "Sparse-varying VS SPIR-V invalid: %s", vs_err.c_str());
                CHECK(ValidateSpirv(pair1.fs_spirv, &fs_err), "Sparse-varying FS SPIR-V invalid: %s", fs_err.c_str());
                auto collect_var_locations = [](const std::vector<uint32_t>& spv, uint32_t storage_cls) {
                    std::unordered_map<uint32_t, uint32_t> var_sc;
                    std::vector<uint32_t> locs;
                    size_t i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 59u && wc >= 4u) var_sc[spv[i + 2u]] = spv[i + 3u]; // OpVariable
                        i += wc;
                    }
                    i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 71u && wc == 4u && spv[i + 2u] == 30u) { // OpDecorate Location
                            auto it = var_sc.find(spv[i + 1u]);
                            if (it != var_sc.end() && it->second == storage_cls) locs.push_back(spv[i + 3u]);
                        }
                        i += wc;
                    }
                    std::sort(locs.begin(), locs.end());
                    return locs;
                };
                // StorageClass Input = 1, Output = 3
                const auto vs_out_locs = collect_var_locations(pair1.vs_spirv, 3u);
                const auto fs_in_locs = collect_var_locations(pair1.fs_spirv, 1u);
                const bool vs_has_loc2 = std::binary_search(vs_out_locs.begin(), vs_out_locs.end(), 2u);
                const bool fs_has_loc2 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 2u);
                const bool fs_has_loc1 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 1u);
                CHECK(vs_has_loc2 && fs_has_loc2 && !fs_has_loc1,
                      "Non-GS split-set FS must preserve Location 2 (not pack to Location 1): vs_has2=%d fs_has2=%d fs_has1=%d",
                      vs_has_loc2, fs_has_loc2, fs_has_loc1);
                // Compile a second time to exercise StageRamCache hit + ClearStageRamCache
                const auto pair2 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(pair2.ok && pair2.vs_spirv == pair1.vs_spirv && pair2.fs_spirv == pair1.fs_spirv,
                      "StageRamCache hit returned identical VS+FS SPIR-V");
                shader::ClearStageRamCache();
            }
            munmap(fm_raw, kArenaSz);
        }
    }
    std::printf("  PASS\n");
}

void TestSparseReadsAndCompilePolicy() {
    // Each layer is either contiguous, split across unrelated pages with
    // a hole, or served via scratch by a stand-in for the packed reader.
    constexpr uint32_t base = 1u << 20, bytes = 65536u, count = 32u;
    std::vector<uint8_t> memory(base + count * bytes), expected(count * bytes), actual(count * bytes);
    std::vector<uint8_t> scratch(4 * (bytes + 64), 0xCD);
    for (size_t i = base; i < memory.size(); ++i)
        memory[i] = static_cast<uint8_t>((i * 37u) ^ (i >> 11) ^ (i >> 16));
    std::atomic<bool> invalid{false};
    const auto translate = [](uint64_t va, uint64_t* span, uint32_t wid, void* raw) -> uint64_t {
        if (wid >= 4u) static_cast<std::atomic<bool>*>(raw)->store(true);
        const uint32_t layer = (va - base) / bytes;
        if (layer % 3u != 1u) {
            *span = bytes;
            return va;
        }
        *span = 4096u;
        return (va & 0xF000u) == 0x3000u ? 0u : va ^ 0x8000u;
    };
    const auto saved = platform::GlobalGuestRangeReader().fn.load();
    void* saved_ctx = platform::GlobalGuestRangeReader().ctx.load();
    platform::RegisterGuestRangeReader(
        [](const uint8_t* src, size_t n, uint8_t* dst, size_t cap, platform::GuestParallelForFn parallel,
           void*, void* raw) -> const uint8_t* {
            if (parallel || n > cap) static_cast<std::atomic<bool>*>(raw)->store(true);
            if (n == bytes && (src[0] & 1u) == 0u) return src;
            std::memcpy(dst, src, n);
            return dst;
        }, &invalid);
    gpu::SparseMipBatch::Job jobs[count]{};
    std::vector<uint8_t> linear(bytes);
    for (uint32_t layer = 0; layer < count; ++layer) {
        const uint32_t pos = layer * bytes;
        for (uint32_t i = 0; i < bytes; ++i) {
            const bool split = layer % 3u == 1u;
            linear[i] = split && i / 4096u == 3u ? 0u : memory[base + pos + (split ? i ^ 0x8000u : i)];
        }
        gpu::DeswizzleBlockLinearAligned(expected.data() + pos, linear.data(), 64, 64, 16, 4, 0, layer & 1u);
        jobs[layer] = {actual.data() + pos, nullptr, 64, 64, 16, 4, 0, bool(layer & 1u), base + pos, bytes};
    }
    gpu::SparseMipBatch batch{jobs, count, memory.data(), translate, &invalid, scratch.data(), bytes + 64u};
    std::thread workers[4];
    for (uint32_t i = 0; i < 4; ++i)
        workers[i] = std::thread(gpu::SparseMipBatch::Run, i * 8u, i * 8u + 8u, i, &batch);
    for (auto& worker : workers) worker.join();
    platform::RegisterGuestRangeReader(saved, saved_ctx);
    CHECK(!invalid.load() && expected == actual, "Sparse parallel reads must preserve all layer bytes");
    for (uint32_t i = 0; i < 4; ++i) {
        const auto guard = scratch.begin() + i * (bytes + 64) + bytes;
        CHECK(std::all_of(guard, guard + 64, [](uint8_t v) { return v == 0xCD; }), "Worker scratch bounds");
    }

    using Kind = shader::PipelineCache::PendingAcoKind;
    shader::PipelineCache::PendingAcoJob j{};
    constexpr auto mib = 1ull << 20;
    CHECK(!gpu::FastComputeBudget(511 * mib, 64 * mib, 0) &&
          !gpu::FastComputeBudget(512 * mib, 31 * mib, 0) &&
          !gpu::FastComputeBudget(512 * mib, 32 * mib, 32), "Memory or queue pressure disables fast compute");
    gpu::FirstBuildPolicy policy{2u, 0u, gpu::FastComputeBudget(512 * mib, 32 * mib, 31)};
    j.kind = Kind::Graphics;
    j.gfx_pair.fs_spirv.resize(32768);
    CHECK(!policy.AllowFast(j), "Compute mode preserves normal graphics compilation");
    j.kind = Kind::Mesh;
    j.mesh_bundle.mesh_cs_spirv.resize(32768);
    CHECK(!policy.AllowFast(j), "Compute mode excludes mesh emulation");
    j.kind = Kind::Compute;
    j.cs_out.spirv.resize(32767);
    CHECK(!policy.AllowFast(j), "Small compute compiles once");
    j.cs_out.spirv.resize(32768);
    j.oom_retries = 1u;
    CHECK(!policy.AllowFast(j), "No second fast attempt after OOM");
    j.oom_retries = 0u;
    j.is_tier1_upgrade = true;
    CHECK(!policy.AllowFast(j), "No recursive upgrade");
    j.is_tier1_upgrade = false;
    CHECK(policy.AllowFast(j) && !policy.AllowFast(j), "128 KiB boundary and remaining upgrade budget");
    policy = {0u, 1u, 8u};
    CHECK(!policy.AllowFast(j), "Disable switch");
    policy = {1u, 0u, 0u};
    CHECK(policy.AllowFast(j), "Explicit all-stage mode");
}

void TestWave4And5PerformanceInvariants() {
    std::printf("[TEST] Wave 4/5 Performance & Pipeline Invariants...\n");

    // 1. DeswizzleBlockLinearAlignedTiles multi-worker tile-range parity vs DeswizzleBlockLinearAligned
    {
        struct Case { uint32_t wb; uint32_t hb; uint32_t bpb; uint32_t bh; uint32_t gx_ov; bool maxwell; };
        const Case cases[] = {
            {64u, 64u, 4u, 1u, 0u, false},
            {143u, 382u, 16u, 4u, 0u, false}, // 1144x3056 ASTC/BCn-like non-pow2 tile geometry
            {96u, 72u, 8u, 2u, 16u, false},
            {48u, 40u, 16u, 8u, 0u, true},
        };
        for (const auto& c : cases) {
            const uint32_t min_gx = (c.wb * c.bpb + 63u) / 64u;
            const uint32_t gx = (c.gx_ov > min_gx) ? c.gx_ov : min_gx;
            const uint32_t bh_eff = c.bh > 0u ? c.bh : 1u;
            const uint32_t gobs_y = (c.hb + 7u) / 8u;
            const uint32_t by = (gobs_y + bh_eff - 1u) / bh_eff;
            const size_t src_sz = static_cast<size_t>(gx) * by * bh_eff * 512u;
            const size_t dst_sz = static_cast<size_t>(c.wb) * c.hb * c.bpb;
            std::vector<uint8_t> src(src_sz);
            for (size_t i = 0; i < src_sz; ++i) src[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));
            std::vector<uint8_t> ref_dst(dst_sz, 0xCCu);
            std::vector<uint8_t> par_dst(dst_sz, 0xCCu);
            gpu::DeswizzleBlockLinearAligned(ref_dst.data(), src.data(), c.wb, c.hb, c.bpb, c.bh, c.gx_ov, c.maxwell);
            const uint32_t tiles = gpu::BlockLinearTileCount(c.wb, c.hb, c.bpb, c.bh);
            CHECK(tiles == by * min_gx && tiles > 0u, "BlockLinearTileCount matches by*min_gx");
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t t0 = (tiles * w) / 4u;
                const uint32_t t1 = (tiles * (w + 1u)) / 4u;
                gpu::DeswizzleBlockLinearAlignedTiles(par_dst.data(), src.data(), c.wb, c.hb, c.bpb,
                                                      c.bh, c.gx_ov, t0, t1, c.maxwell);
            }
            CHECK(ref_dst == par_dst,
                  "DeswizzleBlockLinearAlignedTiles 4-slice parity failed (%ux%u bpb=%u bh=%u)",
                  c.wb, c.hb, c.bpb, c.bh);
        }
    }

    // Compile order is independent of completion order. Reordering cannot
    // duplicate an input, lose a compiled job or change identity on retry.
    {
        using Job = shader::PipelineCache::PendingAcoJob;
        using Kind = shader::PipelineCache::PendingAcoKind;
        shader::PipelineCache queue;
        std::vector<std::pair<size_t, uint32_t>> reference;
        for (uint32_t i = 0; i < 512; ++i) {
            Job job{};
            job.pipeline_id = i + 1;
            job.vs_gpu_va = 123u + i;
            const size_t words = 1u + (i * 9137u) % 43u;
            size_t weight = words;
            if (i % 3u == 0) {
                job.kind = Kind::Graphics;
                job.gfx_pair.tcs_spirv.resize(words, i);
            } else if (i % 3u == 1) {
                job.kind = Kind::Compute;
                job.cs_out.uses_hmma = i & 1u;
                if (job.cs_out.uses_hmma) weight *= 2;
                job.cs_out.spirv.resize(words, i);
            } else {
                job.kind = Kind::Mesh;
                job.mesh_bundle.dist_cs_spirv.resize(words, i);
            }
            queue.EnqueuePendingAco(std::move(job));
            reference.push_back({weight, i + 1});
        }
        std::stable_sort(reference.begin(), reference.end(),
                         [](auto a, auto b) { return a.first > b.first; });
        constexpr auto mib = 1ull << 20;
        CHECK(gpu::ForegroundCompilerLimit(4u, 100 * mib, 64 * mib) == 1u, "Small free pool");
        CHECK(gpu::ForegroundCompilerLimit(4u, 600 * mib, 8 * mib) == 1u, "Fragmentation");
        CHECK(gpu::ForegroundCompilerLimit(4u, 300 * mib, 128 * mib) == 2u, "Reserve");
        CHECK(gpu::ForegroundCompilerLimit(4u, 512 * mib, 64 * mib) == 4u, "Balanced");
        CHECK(!gpu::SeparateCompilerPeak(0, 0, 0), "no builds");
        CHECK(!gpu::SeparateCompilerPeak(2, 3200 * mib, 1300 * mib), "small warm batch overlaps");
        CHECK(!gpu::SeparateCompilerPeak(256, 6500 * mib, 3600 * mib), "unconstrained burst");
        CHECK(gpu::SeparateCompilerPeak(160, 3000 * mib, 1200 * mib), "cold load peak");
        CHECK(gpu::SeparateCompilerPeak(2, 512 * mib, mib), "fragmented image pool");
        CHECK(gpu::SeparateCompilerPeak(1, 300 * mib, 180 * mib), "low reserve");
        CHECK(gpu::Tier0Worthwhile(0, 0) && gpu::Tier0Worthwhile(1, 0), "No floor admits every cold build");
        CHECK(!gpu::Tier0Worthwhile(16383, 64) && gpu::Tier0Worthwhile(16384, 64),
              "Tier-0 floor counts SPIR-V bytes of the largest stage");
        {
            Job gfx{};
            gfx.kind = Kind::Graphics;
            gfx.gfx_pair.vs_spirv.resize(300);
            gfx.gfx_pair.fs_spirv.resize(5000);
            gfx.gfx_pair.gs_spirv.resize(40);
            Job cs{};
            cs.kind = Kind::Compute;
            cs.cs_out.uses_hmma = true;
            cs.cs_out.spirv.resize(700);
            Job mesh{};
            mesh.kind = Kind::Mesh;
            mesh.mesh_bundle.mesh_cs_spirv.resize(900);
            mesh.mesh_bundle.emul_vs_spirv.resize(120);
            mesh.mesh_bundle.fs_spirv.resize(800);
            CHECK(gpu::AcoLargestStageWords(gfx) == 5000 && gpu::AcoWorkWords(gfx) == 5340 &&
                  gpu::AcoLargestStageWords(cs) == 700 && gpu::AcoLargestStageWords(mesh) == 900 &&
                  gpu::AcoLargestStageWords(Job{}) == 0,
                  "Largest stage is one stage, not the build total");
        }
        auto& early = queue.EarlyAcoQueue();
        const auto* base = early.data();
        gpu::SortAcoJobs(early);
        gpu::SortAcoJobs(early);
        for (size_t i = 0; i < early.size(); ++i) {
            const auto id = reference[i].second;
            const auto& j = early[i];
            CHECK(j.pipeline_id == id && j.vs_gpu_va == 122u + id &&
                  gpu::AcoWorkWords(j) == reference[i].first, "Stable priority and retained input");
        }
        early.erase(early.begin(), early.begin() + 8);
        auto tail = queue.TakePendingAcoJobs();
        CHECK(tail.data() == base && tail.size() == 504, "Early dispatch reuses pending job storage");
        for (size_t i = 0; i < tail.size(); ++i) {
            auto& job = tail[i];
            job.ReleaseCompiledInputs();
            CHECK(gpu::AcoWorkWords(job) == 0 && job.pipeline_id == reference[i + 8].second,
                  "Input release retains publication identity");
        }
    }

    // 2. Two-Stage Cold PSO Split queue & CommitPendingAco OOM/out-of-range safety
    {
        shader::PipelineCache pc;
        CHECK(!pc.HasPendingAco() && pc.PendingAcoCount() == 0u, "PipelineCache starts with 0 pending ACO jobs");
        shader::PipelineCache::PendingAcoJob j1{};
        j1.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j1.pipeline_id = 1u;
        j1.vs_gpu_va = 0x10000000ull;
        shader::PipelineCache::PendingAcoJob j2{};
        j2.kind = shader::PipelineCache::PendingAcoKind::Compute;
        j2.pipeline_id = 2u;
        j2.vs_gpu_va = 0x20000000ull;
        pc.EnqueuePendingAco(std::move(j1));
        pc.EnqueuePendingAco(std::move(j2));
        CHECK(pc.HasPendingAco() && pc.PendingAcoCount() == 2u, "EnqueuePendingAco queued 2 jobs");
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 2u && !pc.HasPendingAco(), "TakePendingAcoJobs drains queue");
        CHECK(taken[0].kind == shader::PipelineCache::PendingAcoKind::Graphics &&
              taken[1].kind == shader::PipelineCache::PendingAcoKind::Compute,
              "TakePendingAcoJobs preserves FIFO order and kind");
    }

    // 2b. PipelineIndex::FailPermanent suppresses retries across frames until RemoveIf clears the key
    {
        gpu::PipelineIndex pi;
        pi.Reset();
        const gpu::PipelineIndex::Key k{0x1000ull, 0x2000ull, 0x3000ull};
        const auto l0 = pi.Begin(k, 10ull);
        CHECK(l0.compile && l0.pipeline == 0u, "PipelineIndex initial Begin compiles");
        pi.FailPermanent(l0.index);
        CHECK(!pi.Begin(k, 11ull).compile && !pi.Begin(k, 100000ull).compile,
              "PipelineIndex FailPermanent suppresses retries across frames");
        const uint32_t removed = pi.RemoveIf([](const gpu::PipelineIndex::Key& ek, uint32_t) {
            return ek.vs == 0x1000ull;
        });
        CHECK(removed == 1u && pi.Begin(k, 100001ull).compile,
              "PipelineIndex RemoveIf clears FailPermanent entry");
    }


    // 3. ImageRegistry::Find: 1-layer RT must not shadow 8-layer 2D_ARRAY or mismatched BPP
    {
        using namespace mariachii::gpu;
        ImageRegistry reg;
        reg.Clear();
        reg.AddRt(1u, 0x80000000ull, 1024u, 1024u, VK_FORMAT_R16_UNORM, 100ull, false, false, false, false, false);
        reg.AddVol(0u, 0x80000000ull, 1024u, 1024u, 1u, 8u, 4u, 5u, 0x2A8000ull, 0x200000ull,
                   VK_FORMAT_R16_UNORM, 100ull, false, false, 0x0Fu);
        reg.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x80000000ull;
        q.width = 1024u;
        q.height = 1024u;
        q.depth = 8u;
        q.tex_type = 5u; // 2D_ARRAY
        q.want_vk_fmt = VK_FORMAT_R16_UNORM;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Vol && m.slot == 0u,
              "8-layer 2D_ARRAY lookup must match Vol slot, not 1-layer Rt");
        // Mismatched BPP query (RGBA32F=16B vs R16_UNORM=2B) must reject
        SurfaceQuery qb{};
        qb.gpu_va = 0x80000000ull;
        qb.width = 1024u;
        qb.height = 1024u;
        qb.depth = 1u;
        qb.tex_type = 1u;
        qb.want_vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        CHECK(!reg.Find(qb).matched, "Mismatched BPP RT lookup must not falsely match");
    }

    // 4. Mme64Jit dynamic register compare-before-dirty (unchanged write must NOT re-dirty state_dirty_mask)
    {
        gpu::Mme64Interpreter interp;
        gpu::Mme64Jit jit;
        CHECK(jit.Init(512 * 1024), "Mme64Jit::Init for compare-before-dirty test");
        uint32_t le_words[6]{};
        // insn 0 (end=true): r1 = Load0(28) + Zero(0), emit method=Alu0(1) (dynamic R12), data=None(0)
        // insn 1 (delay):    r2 = Load1(29) + Zero(0), emit method=None(0 -> R12), data=Alu0(1)
        gpu::Mme64Interpreter::EncodeInsn(le_words + 0, true, 0, 1, 28, 0, 0u, 1, 0);
        gpu::Mme64Interpreter::EncodeInsn(le_words + 3, false, 0, 2, 29, 0, 0u, 0, 1);
        uint32_t be_words[6]{le_words[2], le_words[1], le_words[0], le_words[5], le_words[4], le_words[3]};
        uint32_t positions[16]{};
        for (auto& p : positions) p = 0xFFFFu;
        positions[3] = 0u;
        uint32_t regs[0x1000]{};
        uint8_t fast_action[0x1000]{};
        uint16_t fast_dirty[0x1000]{};
        fast_dirty[0x200] = 0x0040u;
        jit.SetFastActionTable(fast_action, 0x1000u);
        jit.SetFastDirtyTable(fast_dirty);
        interp.AttachJit(&jit);
        CHECK(interp.LoadSharedMacroBank(be_words, 6u, positions, 16u) == 1u, "LoadSharedMacroBank compare-before-dirty");
        auto fn = jit.GetSlot(3u);
        CHECK(fn != nullptr, "Mme64Jit compiled dynamic-method slot 3");
        if (fn != nullptr) {
            gpu::Mme64JitCtx ctx{};
            ctx.fast_regs = regs;
            ctx.fast_action = fast_action;
            ctx.fast_dirty = fast_dirty;
            ctx.fast_reg_count = 0x1000u;
            ctx.step_budget = 64u;
            ctx.read_fn = [](uint32_t m, void* u) -> uint32_t {
                return static_cast<uint32_t*>(u)[m & 0xFFFu];
            };
            ctx.emit_fn = [](uint32_t m, uint32_t v, void* u) {
                static_cast<uint32_t*>(u)[m & 0xFFFu] = v;
            };
            ctx.user = regs;
            const uint32_t params[2] = {0x200u, 0x12345678u};
            ctx.params = params;
            ctx.param_count = 2u;
            ctx.param_pos = 0u;
            // First write: 0 -> 0x12345678 MUST store and set state_dirty_mask bit 0x40
            fn(&ctx, params, 2u);
            CHECK(regs[0x200] == 0x12345678u, "dynamic write stored value");
            CHECK((ctx.state_dirty_mask & 0x0040u) == 0x0040u, "changed dynamic write dirtied mask");
            // Second identical write: 0x12345678 -> 0x12345678 MUST NOT falsely re-dirty state_dirty_mask!
            ctx.param_pos = 0u;
            ctx.end_next = 0u;
            ctx.stopped = 0u;
            ctx.step_budget = 64u;
            ctx.state_dirty_mask = 0u;
            fn(&ctx, params, 2u);
            CHECK(ctx.state_dirty_mask == 0u, "unchanged dynamic write skipped false dirtying");
        }
    }

    // 5. AdaptiveStaleController camera-spin thrash guard + steady quiet recovery (300f floor)
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        ctrl.OnFrameEnd(1u, 6u);
        CHECK(ctrl.stale_age == 420u, "burst >=6/f raises stale_age from 300f to 420f");
        // Drain moving window past 64 frames, then 2*90 quiet frames drops 420 -> 300
        for (uint32_t f = 2u; f <= 250u; ++f) ctrl.OnFrameEnd(f, 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames recover stale_age back to 300f floor (got %u)", ctrl.stale_age);
    }

    // 6. A64Jit SP (rn==31) dirty-page skip on STLR / STLUR + reg-offset SIMD stores
    {
        constexpr uint64_t kCodeVa = 0x08000000ull;
        constexpr size_t kMemSz = 4u << 20;
        void* raw = mmap(nullptr, kMemSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap for SP dirty-skip test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kCodeVa;
            std::vector<uint8_t> dp(cpu::kDirtyPageEntries, 0u);
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 4u << 20), "A64Jit::Init for SP dirty-skip test");
            jit.SetDirtyPageTable(dp.data());
            // Code at kCodeVa:
            //   stlr x2, [sp]          (0xC89FFE00 | (31<<5) | 2 = 0xC89FFFE2)
            //   stlr x2, [x0]          (0xC89FFE00 | (0<<5)  | 2 = 0xC89FFC02)
            //   str  s1, [sp, x1]      (0xBC206800 | (1<<16) | (31<<5) | 1 = 0xBC216BE1)
            //   str  s1, [x3, x1]      (0xBC206800 | (1<<16) | (3<<5)  | 1 = 0xBC216861)
            //   svc  #0                (0xD4000001)
            const uint32_t code[] = {
                0xC89FFFE2u, // stlr x2, [sp]
                0xC89FFC02u, // stlr x2, [x0]
                0xBC216BE1u, // str s1, [sp, x1]
                0xBC216861u, // str s1, [x3, x1]
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kCodeVa, code, sizeof(code));
            cpu::CpuState st{};
            jit.InitState(st, /*core_id=*/0u, kCodeVa, kCodeVa + 0x10000ull);
            st.dirty_pages = dp.data();
            st.x[0] = kCodeVa + 0x20000ull; // page 2 (non-SP STLR)
            st.x[3] = kCodeVa + 0x30000ull; // page 3 (non-SP SIMD reg-off)
            st.x[1] = 0x10ull;
            st.x[2] = 0xCAFEBABE11223344ull;
            st.v[1][0] = 0x3F800000ull;
            const auto hr = jit.RunUntilHalt(st);
            CHECK(hr == cpu::HaltReason::Svc, "SP dirty-skip block exited via SVC");
            uint64_t v_sp = 0, v_x0 = 0;
            uint32_t f_sp = 0, f_x3 = 0;
            std::memcpy(&v_sp, fastmem + st.sp, 8);
            std::memcpy(&v_x0, fastmem + st.x[0], 8);
            std::memcpy(&f_sp, fastmem + st.sp + 0x10ull, 4);
            std::memcpy(&f_x3, fastmem + st.x[3] + 0x10ull, 4);
            CHECK(v_sp == 0xCAFEBABE11223344ull && v_x0 == 0xCAFEBABE11223344ull, "STLR wrote both SP and X0");
            CHECK(f_sp == 0x3F800000u && f_x3 == 0x3F800000u, "SIMD reg-off STR wrote both SP and X3");
            const uint64_t p_sp = (st.sp >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x0 = (st.x[0] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3 = (st.x[3] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            CHECK(dp[p_sp] == 0u, "SP-based STLR and SIMD reg-off STR skipped dirty_pages mark");
            CHECK(dp[p_x0] == 1u && dp[p_x3] == 1u, "Non-SP STLR and SIMD reg-off STR marked dirty_pages");

            // Writeback pre/post-indexed STP & STR dirty-page coalescing across a 4 KiB page boundary
            std::fill(dp.begin(), dp.end(), 0u);
            const uint64_t kWbCodeVa = kCodeVa + 0x1000ull;
            const uint32_t wb_code[] = {
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xA8811404u, // stp x4, x5, [x0], #16
                0xF8008C64u, // str x4, [x3, #8]!
                0xF8008C64u, // str x4, [x3, #8]!
                0xF8008C64u, // str x4, [x3, #8]!
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kWbCodeVa, wb_code, sizeof(wb_code));
            cpu::CpuState wst{};
            jit.InitState(wst, /*core_id=*/0u, kWbCodeVa, kCodeVa + 0x10000ull);
            wst.dirty_pages = dp.data();
            const uint64_t x0_base = kCodeVa + 0x40000ull - 24ull; // straddles 0x40000 boundary
            const uint64_t x3_base = kCodeVa + 0x60000ull - 16ull; // pre-index +8,+16,+24 straddles 0x60000
            wst.x[0] = x0_base;
            wst.x[3] = x3_base;
            wst.x[4] = 0x1122334455667788ull;
            wst.x[5] = 0x99AABBCCDDEEFF00ull;
            const auto whr = jit.RunUntilHalt(wst);
            CHECK(whr == cpu::HaltReason::Svc, "writeback coalescing block exited via SVC");
            CHECK(wst.x[0] == x0_base + 64ull && wst.x[3] == x3_base + 24ull, "writeback updated base regs");
            const uint64_t p_x0_lo = (x0_base >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x0_hi = ((x0_base + 63ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3_lo = ((x3_base + 8ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3_hi = ((x3_base + 24ull) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            CHECK(p_x0_lo != p_x0_hi && dp[p_x0_lo] == 1u && dp[p_x0_hi] == 1u,
                  "Post-indexed STP coalescing marked both sides of page boundary");
            CHECK(p_x3_lo != p_x3_hi && dp[p_x3_lo] == 1u && dp[p_x3_hi] == 1u,
                  "Pre-indexed STR coalescing marked both sides of page boundary");
            jit.Shutdown();
            munmap(raw, kMemSz);
        }
    }

    std::printf("  PASS\n");
}

void TestAdaptiveFrameGen() {
    std::printf("[TEST] Adaptive Frame Generation (Config, Pure Adaptive Scheduler, LSFG 4 Loader + DXBC->SPIR-V)...\n");

    // Legacy profiles must lose the retired settings on save, without losing adjacent options.
    for (const char* mode : {"1", "2", "MihawkGen", "lsfg4", "invalid"}) {
        char path[] = "/tmp/mariachii-retired-options-XXXXXX";
        const int fd = mkstemp(path);
        CHECK(fd >= 0, "temporary profile");
        if (fd < 0) continue;
        dprintf(fd, "vsync_locked_60=0\nframe_gen_mode=%s\nframe_gen_target_fps=144\nclock24=1\n", mode);
        close(fd);
        ui::MariachiiConfig cfg{};
        CHECK(cfg.Load(path) && !cfg.vsync_locked_60 && cfg.clock24, "legacy profile %s", mode);
        CHECK(cfg.Save(path), "save migrated profile %s", mode);
        FILE* saved = std::fopen(path, "r");
        CHECK(saved, "read migrated profile");
        if (saved) {
            char line[256];
            while (std::fgets(line, sizeof(line), saved))
                CHECK(std::strncmp(line, "frame_gen_", 10) != 0, "retired option retained for %s", mode);
            std::fclose(saved);
        }
        std::remove(path);
    }

    // 2. Pure Adaptive Frame Generation Scheduler math (timestamps, fractional t in (0,1), NO x2/x3 multipliers).
    {
        // 2a. 60 FPS source -> 120 FPS target on 120 Hz display: 1 generated (t ~ 0.50) + 1 real per interval.
        gpu::AdaptiveFrameGenScheduler sched;
        gpu::AdaptiveFrameGenScheduler::Config cfg{};
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 120000u && sched.WantsHighRefreshOutput(),
              "120 target on 120 Hz display must run at 120 Hz");

        const uint64_t step60 = 1000000000ull / 60ull; // 16.6667 ms
        uint64_t t_ns = 1000000000ull;
        const auto p0 = sched.OnRealFrame(t_ns);
        using SlotKind = gpu::AdaptiveFrameGenScheduler::SlotKind;
        CHECK(p0.slot_count == 1u && p0.slots[0].kind == SlotKind::PassthroughCurr && p0.slots[0].t == 1.0f,
              "first frame must be passthrough (no history yet)");

        uint32_t gen_count_60 = 0u;
        for (int f = 1; f <= 30; ++f) {
            t_ns += step60;
            const auto plan = sched.OnRealFrame(t_ns);
            CHECK(plan.slot_count == 2u, "60->120 frame %d expected 2 slots (got %u)", f, plan.slot_count);
            CHECK(plan.slots[0].kind == SlotKind::Generated && std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "60->120 slot 0 expected t~0.50 (got %.3f)", plan.slots[0].t);
            CHECK(plan.slots[1].kind == SlotKind::PassthroughCurr && plan.slots[1].t == 1.0f,
                  "60->120 slot 1 expected real frame");
            gen_count_60 += plan.generated_count;
        }
        CHECK(gen_count_60 == 30u, "60->120 over 30 frames expected 30 generated frames (got %u)", gen_count_60);
        const auto tel60 = sched.GetTelemetry();
        CHECK(tel60.output_fps > 115.0f && tel60.output_fps < 125.0f,
              "60->120 output FPS should be ~120 (got %.1f)", tel60.output_fps);

        // 2b. Non-integer 48 FPS source -> 120 FPS target (2.5x adaptive ratio! Proves NO fixed x2/x3 logic).
        sched.Reset();
        const uint64_t step48 = 1000000000ull / 48ull; // 20.8333 ms (2.5x of 8.3333 ms)
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        std::vector<float> all_ts;
        uint32_t total_slots_48 = 0u;
        for (int f = 1; f <= 20; ++f) {
            t_ns += step48;
            const auto plan = sched.OnRealFrame(t_ns);
            total_slots_48 += plan.slot_count;
            for (uint32_t s = 0; s < plan.slot_count; ++s) {
                CHECK(plan.slots[s].t > 0.0f && plan.slots[s].t <= 1.0f,
                      "adaptive t must lie in (0, 1] (got %.4f)", plan.slots[s].t);
                if (s > 0) {
                    CHECK(plan.slots[s].t > plan.slots[s - 1].t,
                          "adaptive t must be strictly increasing within frame interval");
                }
                all_ts.push_back(plan.slots[s].t);
            }
        }
        // Over 20 intervals at 48 Hz (416.67 ms), 120 Hz target should produce exactly 50 presentation slots!
        CHECK(total_slots_48 == 50u,
              "48->120 adaptive pacing over 20 frames must emit 50 total slots (2.5x), got %u",
              total_slots_48);
        // Verify fractional non-half t values (~0.4, ~0.8, ~0.2, ~0.6) actually appeared!
        bool saw_frac_04 = false, saw_frac_08 = false, saw_frac_02 = false, saw_frac_06 = false;
        for (float tv : all_ts) {
            if (std::fabs(tv - 0.4f) < 0.04f) saw_frac_04 = true;
            if (std::fabs(tv - 0.8f) < 0.04f) saw_frac_08 = true;
            if (std::fabs(tv - 0.2f) < 0.04f) saw_frac_02 = true;
            if (std::fabs(tv - 0.6f) < 0.04f) saw_frac_06 = true;
        }
        CHECK(saw_frac_04 && saw_frac_08 && saw_frac_02 && saw_frac_06,
              "48->120 adaptive scheduler must produce fractional t={0.4, 0.8, 0.2, 0.6} (not fixed x2)");

        // 2c. Variable / jittering source FPS (38..57 FPS) -> steady ~120 FPS output.
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t jitter_dt[8] = {
            26315789ull, 17543860ull, 22222222ull, 18518518ull,
            25000000ull, 19230769ull, 21739130ull, 17857143ull
        };
        uint64_t total_dt_ns = 0u;
        uint32_t total_jitter_slots = 0u;
        for (int f = 0; f < 40; ++f) {
            const uint64_t dt = jitter_dt[f & 7];
            t_ns += dt;
            total_dt_ns += dt;
            const auto plan = sched.OnRealFrame(t_ns);
            total_jitter_slots += plan.slot_count;
            CHECK(plan.slot_count >= 1u && plan.slot_count <= gpu::AdaptiveFrameGenScheduler::kMaxPlanSlots,
                  "jitter slot count out of bounds");
        }
        const double avg_out_fps = static_cast<double>(total_jitter_slots) * 1e9 / static_cast<double>(total_dt_ns);
        CHECK(avg_out_fps > 116.0 && avg_out_fps < 124.0,
              "variable source FPS -> 120 target should average ~120 FPS (got %.2f)", avg_out_fps);

        // 2d. Display refresh fallback: 120 FPS target on a 60 Hz display caps to 60 Hz.
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 60000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 60000u && !sched.WantsHighRefreshOutput(),
              "120 target on 60 Hz display must cap to 60 Hz");

        // 60 FPS source on 60 Hz display -> zero generated frames (clean passthrough).
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        uint32_t gen_at_cap = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step60;
            gen_at_cap += sched.OnRealFrame(t_ns).generated_count;
        }
        CHECK(gen_at_cap == 0u, "60 FPS source at 60 Hz cap must emit 0 generated frames (got %u)", gen_at_cap);

        // 30 FPS source on 60 Hz display -> still adaptively lifts to 60 FPS (1 generated t=0.5 per frame)!
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t step30 = 1000000000ull / 30ull;
        uint32_t gen_30_to_60 = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step30;
            const auto plan = sched.OnRealFrame(t_ns);
            gen_30_to_60 += plan.generated_count;
            CHECK(plan.slot_count == 2u && plan.slots[0].kind == SlotKind::Generated &&
                      std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "30->60 on 60 Hz display should synthesize t=0.50");
        }
        CHECK(gen_30_to_60 == 15u, "30->60 expected 15 generated frames (got %u)", gen_30_to_60);

        // 2e. Discontinuity (>200 ms stall/scene load) must reset history cleanly with 0 generated frames.
        const uint64_t disc_before = sched.GetTelemetry().discontinuities;
        const auto p_disc = sched.OnRealFrame(t_ns + 350000000ull);
        CHECK(p_disc.passthrough_only && p_disc.generated_count == 0u && p_disc.slot_count == 1u &&
                  sched.GetTelemetry().discontinuities == disc_before + 1u,
              "350 ms gap must trigger discontinuity passthrough");

        // 2f. Disabled scheduler -> always passthrough.
        cfg.enabled = false;
        sched.Configure(cfg);
        const auto p_off = sched.OnRealFrame(t_ns + 366000000ull);
        CHECK(p_off.slot_count == 1u && p_off.slots[0].kind == SlotKind::PassthroughCurr &&
                  p_off.generated_count == 0u,
              "disabled scheduler must pass through untouched");

        // 2g. GPU-headroom dynamic cap (max_gen_override):
        //  - override=0 -> clean passthrough (heavy 60 FPS title with no GPU headroom).
        //  - override=1 on 30 FPS source @ 120 Hz target -> evenly paced t=0.50 @ +0ms,
        //    real @ +16.67ms (60 FPS) instead of 3x burst or bunched t=0.25.
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.max_generated_per_pair = 3u;
        sched.Configure(cfg);
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        t_ns += step60;
        const auto p_cap0 = sched.OnRealFrame(t_ns, 0u);
        CHECK(p_cap0.passthrough_only && p_cap0.slot_count == 1u && p_cap0.generated_count == 0u,
              "max_gen_override=0 must emit clean passthrough");
        sched.Reset();
        t_ns = 2000000000ull;
        sched.OnRealFrame(t_ns);
        for (int f = 1; f <= 8; ++f) {
            t_ns += step30;
            const auto p_cap1 = sched.OnRealFrame(t_ns, 1u);
            CHECK(p_cap1.slot_count == 2u && p_cap1.generated_count == 1u &&
                      p_cap1.slots[0].kind == SlotKind::Generated &&
                      std::fabs(p_cap1.slots[0].t - 0.5f) < 0.02f &&
                      p_cap1.slots[1].kind == SlotKind::PassthroughCurr &&
                      p_cap1.target_period_ns >= 16000000ull &&
                      p_cap1.target_period_ns <= 17000000ull,
                  "30 FPS capped to max_gen_override=1 must pace evenly at ~16.67 ms (t=0.50)");
        }
    }

    // 2h. At 35 Hz a one-frame generation budget can still cover all 60 output slots.
    {
        gpu::AdaptiveFrameGenScheduler sched;
        gpu::AdaptiveFrameGenScheduler::Config cfg{};
        cfg.enabled = true;
        cfg.target_fps = 60u;
        cfg.display_refresh_mhz = 60000u;
        sched.Configure(cfg);
        const uint64_t start = 1'000'000'000ull;
        sched.OnRealFrame(start);
        uint32_t slots = 0u;
        for (uint32_t i = 1; i <= 35; ++i) {
            const auto plan = sched.OnRealFrame(start + i * 1'000'000'000ull / 35u, 1u);
            CHECK(plan.generated_count <= 1u && plan.slot_count >= 1u && plan.slot_count <= 2u,
                  "fractional pacing exceeded the per-pair budget at %u", i);
            slots += plan.slot_count;
        }
        CHECK(slots == 60u, "expected 60 slots for 35 frames, got %u", slots);

        // A slightly longer interval puts the next tick within the previous endpoint's tolerance.
        sched.Reset();
        sched.OnRealFrame(start);
        sched.OnRealFrame(start + 32'400'000ull, 1u);
        const auto capped = sched.OnRealFrame(start + 65'980'000ull, 1u);
        const auto next = sched.OnRealFrame(start + 102'480'000ull, 1u);
        CHECK(capped.slot_count == 2u && capped.slots[1].t == 1.0f &&
              next.slot_count == 2u && next.slots[0].t > 0.0f,
              "repeated a real frame after the per-pair cap");
    }

    // 3. LSFG 4 User DLL Loader + SM 5.0 DXBC -> SPIR-V 1.5 Translator + spirv-val verification.
    {
        char tmp_dir[96];
        std::snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/mariachii_%ld_lsfg4", static_cast<long>(getpid()));
        const std::string missing_path = std::string(tmp_dir) + "_missing.dll";
        const std::string bad_path = std::string(tmp_dir) + "_bad.dll";
        const std::string v3_path = std::string(tmp_dir) + "_v3.dll";
        const std::string partial_path = std::string(tmp_dir) + "_partial.dll";
        const std::string valid_path = std::string(tmp_dir) + "_v4.dll";

        // 3a. Missing file
        const auto probe_missing = gpu::InspectLsfg4DllFile(missing_path);
        CHECK(probe_missing.status == gpu::Lsfg4Status::Missing && !probe_missing.IsReady(),
              "missing DLL must report Lsfg4Status::Missing");

        // 3b. Invalid/corrupt non-PE file
        if (FILE* f = std::fopen(bad_path.c_str(), "wb")) {
            const char junk[] = "NOT_A_PE_FILE_1234567890";
            std::fwrite(junk, 1, sizeof(junk), f);
            std::fclose(f);
        }
        const auto probe_bad = gpu::InspectLsfg4DllFile(bad_path);
        CHECK(probe_bad.status == gpu::Lsfg4Status::InvalidPe && !probe_bad.IsReady(),
              "non-PE file must report Lsfg4Status::InvalidPe");

        // Helper: build a valid minimal SM 5.0 DXBC compute shader (cs_5_0) containing
        // cb0, t0, s0, u0, vThreadID, sample_indexable, mad, store_uav_typed, ret.
        auto make_synthetic_cs5_dxbc = []() -> std::vector<uint8_t> {
            std::vector<uint32_t> shex;
            shex.push_back(0x00050050u); // cs_5_0 (type=5, major=5, minor=0)
            shex.push_back(0u);          // token count patched below

            auto emit = [&](std::initializer_list<uint32_t> words) {
                for (uint32_t w : words) shex.push_back(w);
            };
            // dcl_globalFlags refactoringAllowed (op=106, len=1)
            emit({106u | (1u << 24) | (1u << 11)});
            // dcl_constantbuffer cb0[2], immediateIndexed (op=89, len=4)
            // operand cb0[2]: 4-comp(2), mask(0), 1-comp-sel, type=CB(8), 2D index(2), imm32/imm32
            emit({89u | (4u << 24), 0x00208002u, 0u, 2u});
            // dcl_sampler s0, mode_default (op=90, len=3)
            emit({90u | (3u << 24), 0x00103000u, 0u});
            // dcl_resource_texture2d (float,float,float,float) t0 (op=88, dim=2(2D) in bits 11..15, len=4)
            emit({88u | (4u << 24) | (2u << 11), 0x00107000u, 0u, 0x00005555u});
            // dcl_uav_typed_texture2d (float,float,float,float) u0 (op=156, dim=2(2D) in bits 11..15, len=4)
            emit({156u | (4u << 24) | (2u << 11), 0x0011E000u, 0u, 0x00005555u});
            // dcl_input vThreadID.xy (op=95, len=2, type=32 ThreadID, mask xy = 0x3)
            emit({95u | (2u << 24), 0x00020032u});
            // dcl_temps 2 (op=104, len=2)
            emit({104u | (2u << 24), 2u});
            // dcl_thread_group 8, 8, 1 (op=155, len=4)
            emit({155u | (4u << 24), 8u, 8u, 1u});
            // utof r0.xy, vThreadID.xyxx (op=86, len=4)
            emit({86u | (4u << 24), 0x00100032u, 0u, 0x00020046u});
            // mad r0.xy, r0.xyxx, cb0[0].xyxx, cb0[0].zwzz (op=50, len=11)
            emit({50u | (11u << 24),
                  0x00100032u, 0u,             // dst r0.xy
                  0x00100046u, 0u,             // src0 r0.xyxx
                  0x00208046u, 0u, 0u,         // src1 cb0[0].xyxx
                  0x00208AE6u, 0u, 0u});       // src2 cb0[0].zwzz (swizzle z=2,w=3,z=2,z=2 -> 0xAE)
            // sample_l r1.xyzw, r0.xyxx, t0.xyzw, s0, l(0.0) (op=72, len=11)
            emit({72u | (11u << 24),
                  0x001000F2u, 1u,             // dst r1.xyzw
                  0x00100046u, 0u,             // coord r0.xyxx
                  0x00107E46u, 0u,             // t0.xyzw
                  0x00103000u, 0u,             // s0
                  0x00004001u, 0u});           // l(0.0f) scalar imm32
            // store_uav_typed u0.xyzw, vThreadID.xyyy, r1.xyzw (op=164, len=6)
            emit({164u | (6u << 24),
                  0x0011E0F2u, 0u,             // dst u0.xyzw
                  0x00020546u,                 // addr vThreadID.xyyy
                  0x00100E46u, 1u});           // val r1.xyzw
            // ret (op=62, len=1)
            emit({62u | (1u << 24)});

            shex[1] = static_cast<uint32_t>(shex.size());

            // Wrap SHEX chunk in a valid DXBC container.
            const uint32_t shex_bytes = static_cast<uint32_t>(shex.size() * 4u);
            const uint32_t chunk_off = 36u;
            const uint32_t total_sz = chunk_off + 8u + shex_bytes;
            std::vector<uint8_t> dxbc(total_sz, 0u);
            std::memcpy(dxbc.data(), "DXBC", 4u);
            const uint32_t ver1 = 1u, nchunks = 1u;
            std::memcpy(dxbc.data() + 20u, &ver1, 4u);
            std::memcpy(dxbc.data() + 24u, &total_sz, 4u);
            std::memcpy(dxbc.data() + 28u, &nchunks, 4u);
            std::memcpy(dxbc.data() + 32u, &chunk_off, 4u);
            std::memcpy(dxbc.data() + chunk_off, "SHEX", 4u);
            std::memcpy(dxbc.data() + chunk_off + 4u, &shex_bytes, 4u);
            std::memcpy(dxbc.data() + chunk_off + 8u, shex.data(), shex_bytes);
            return dxbc;
        };

        // Helper: build a synthetic PE32+ image with an `.rsrc` section holding given RT_RCDATA IDs
        // plus an RT_VERSION resource containing UTF-16LE FileVersion="3.3.0.0".
        auto build_synthetic_pe = [](const std::vector<std::pair<uint32_t, std::vector<uint8_t>>>& rcdata,
                                     const char* version_str) -> std::vector<uint8_t> {
            // Build UTF-16LE version blob
            std::vector<uint8_t> ver_blob(64u, 0u);
            auto append_u16_str = [&](const char* s) {
                for (size_t i = 0; s[i]; ++i) {
                    ver_blob.push_back(static_cast<uint8_t>(s[i]));
                    ver_blob.push_back(0u);
                }
                ver_blob.push_back(0u);
                ver_blob.push_back(0u);
                while (ver_blob.size() & 3u) ver_blob.push_back(0u);
            };
            append_u16_str("FileVersion");
            append_u16_str(version_str);
            append_u16_str("ProductName");
            append_u16_str("SyntheticTestDLL");

            const uint32_t kPeOff = 0x80u;
            const uint32_t kRsrcRawOff = 0x400u;
            const uint32_t kRsrcRva = 0x1000u;

            // Build `.rsrc` section bytes:
            //  Root dir (2 types: RT_RCDATA=10, RT_VERSION=16)
            //  Type10 dir (rcdata.size() entries)
            //  Type16 dir (1 entry: ID=1)
            //  Lang dirs (rcdata.size() + 1, each 1 entry -> DataEntry)
            //  DataEntries (rcdata.size() + 1, 16 bytes each)
            //  Raw payloads
            std::vector<uint8_t> rsrc;
            auto put32 = [&](size_t off, uint32_t v) { std::memcpy(rsrc.data() + off, &v, 4u); };
            auto put16 = [&](size_t off, uint16_t v) { std::memcpy(rsrc.data() + off, &v, 2u); };

            const uint32_t n_rc = static_cast<uint32_t>(rcdata.size());
            const uint32_t root_sz = 16u + 2u * 8u;
            const uint32_t t10_off = root_sz;
            const uint32_t t10_sz = 16u + n_rc * 8u;
            const uint32_t t16_off = t10_off + t10_sz;
            const uint32_t t16_sz = 16u + 1u * 8u;
            const uint32_t lang_base = t16_off + t16_sz;
            const uint32_t n_leaves = n_rc + 1u;
            const uint32_t data_entry_base = lang_base + n_leaves * 24u;
            const uint32_t payload_base = (data_entry_base + n_leaves * 16u + 15u) & ~15u;
            rsrc.resize(payload_base, 0u);

            // Root dir
            put16(14u, 2u);
            put32(16u, 10u);
            put32(20u, 0x80000000u | t10_off);
            put32(24u, 16u);
            put32(28u, 0x80000000u | t16_off);

            // Type 10 dir
            put16(t10_off + 14u, static_cast<uint16_t>(n_rc));
            for (uint32_t i = 0; i < n_rc; ++i) {
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put32(t10_off + 16u + i * 8u, rcdata[i].first);
                put32(t10_off + 16u + i * 8u + 4u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), rcdata[i].second.begin(), rcdata[i].second.end());
                while (rsrc.size() & 3u) rsrc.push_back(0u);
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(rcdata[i].second.size()));
            }
            // Type 16 dir (version)
            {
                const uint32_t i = n_rc;
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put16(t16_off + 14u, 1u);
                put32(t16_off + 16u, 1u);
                put32(t16_off + 20u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), ver_blob.begin(), ver_blob.end());
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(ver_blob.size()));
            }

            std::vector<uint8_t> pe(kRsrcRawOff + rsrc.size(), 0u);
            pe[0] = 'M'; pe[1] = 'Z';
            std::memcpy(pe.data() + 0x3cu, &kPeOff, 4u);
            std::memcpy(pe.data() + kPeOff, "PE\0\0", 4u);
            const uint16_t machine = 0x8664u, num_sec = 1u, opt_sz = 240u, opt_magic = 0x20bu;
            std::memcpy(pe.data() + kPeOff + 4u, &machine, 2u);
            std::memcpy(pe.data() + kPeOff + 6u, &num_sec, 2u);
            std::memcpy(pe.data() + kPeOff + 20u, &opt_sz, 2u);
            const uint32_t opt_off = kPeOff + 24u;
            std::memcpy(pe.data() + opt_off, &opt_magic, 2u);
            const uint32_t num_rva = 16u;
            std::memcpy(pe.data() + opt_off + 108u, &num_rva, 4u);
            const uint32_t rsrc_sz = static_cast<uint32_t>(rsrc.size());
            // Data directory entry #2 (Resource Table) at opt_off + 112 + 2*8
            std::memcpy(pe.data() + opt_off + 128u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + opt_off + 132u, &rsrc_sz, 4u);
            // Section header 0: `.rsrc`
            const uint32_t sec_off = opt_off + opt_sz;
            std::memcpy(pe.data() + sec_off, ".rsrc\0\0\0", 8u);
            std::memcpy(pe.data() + sec_off + 8u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 12u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + sec_off + 16u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 20u, &kRsrcRawOff, 4u);
            std::memcpy(pe.data() + kRsrcRawOff, rsrc.data(), rsrc.size());
            return pe;
        };

        const auto cs5 = make_synthetic_cs5_dxbc();
        auto write_bin = [](const std::string& p, const std::vector<uint8_t>& bytes) {
            if (FILE* f = std::fopen(p.c_str(), "wb")) {
                std::fwrite(bytes.data(), 1, bytes.size(), f);
                std::fclose(f);
            }
        };

        // 3c. Synthetic PE with only LSFG 3 resources (255..302) -> OlderVersionLsfg3Only
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 255u; id <= 276u; ++id) rc.emplace_back(id, cs5);
            write_bin(v3_path, build_synthetic_pe(rc, "3.1.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(v3_path);
            CHECK(p.status == gpu::Lsfg4Status::OlderVersionLsfg3Only && !p.IsReady() &&
                      p.file_version == "3.1.0.0",
                  "LSFG 3-only DLL must report OlderVersionLsfg3Only (got status=%u ver=%s)",
                  static_cast<unsigned>(p.status), p.file_version.c_str());
        }

        // 3d. Synthetic PE with incomplete LSFG 4 shaders (only 401..410) -> IncompleteShaders
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 401u; id <= 410u; ++id) rc.emplace_back(id, cs5);
            write_bin(partial_path, build_synthetic_pe(rc, "3.3.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(partial_path);
            CHECK(p.status == gpu::Lsfg4Status::IncompleteShaders && p.lsfg4_shader_count == 10u,
                  "partial LSFG 4 DLL must report IncompleteShaders with count=10 (got %u/%u)",
                  static_cast<unsigned>(p.status), p.lsfg4_shader_count);
        }

        // 3e. Complete synthetic LSFG 4 PE (all 32 cs_5_0 shaders 401..432) -> Ready + DXBC->SPIR-V + spirv-val!
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = gpu::Lsfg4Inspection::kFirstShaderId;
                 id <= gpu::Lsfg4Inspection::kLastShaderId; ++id) {
                rc.emplace_back(id, cs5);
            }
            write_bin(valid_path, build_synthetic_pe(rc, "3.3.0.0"));
            gpu::Lsfg4ShaderBundle bundle;
            CHECK(gpu::LoadLsfg4ShadersFromFile(valid_path, bundle) && bundle.info.IsReady() &&
                      bundle.info.lsfg4_shader_count == gpu::Lsfg4Inspection::kExpectedShaderCount &&
                      bundle.info.file_version == "3.3.0.0",
                  "valid synthetic LSFG 4 DLL must load 32/32 shaders (status=%u)",
                  static_cast<unsigned>(bundle.info.status));

            // Translate synthetic DXBC shader -> SPIR-V 1.5 and validate with SPIRV-Tools!
            const auto& blob0 = bundle.ShaderById(gpu::Lsfg4Inspection::kFirstShaderId);
            const auto spv = gpu::TranslateDxbcComputeToSpirv(blob0.data(), blob0.size());
            CHECK(spv.ok && !spv.spirv.empty() && spv.local_size_x == 8u && spv.local_size_y == 8u &&
                      spv.local_size_z == 1u && spv.uses_cb0 && spv.srv_mask == 1u &&
                      spv.uav_mask == 1u && spv.sampler_mask == 1u,
                  "TranslateDxbcComputeToSpirv failed: %s", spv.error.c_str());
            if (spv.ok) {
                std::string verr;
                CHECK(ValidateSpirv(spv.spirv, &verr), "translated DXBC->SPIR-V failed spirv-val: %s",
                      verr.c_str());
            }
        }

        std::remove(bad_path.c_str());
        std::remove(v3_path.c_str());
        std::remove(partial_path.c_str());
        std::remove(valid_path.c_str());
    }

    std::printf("  PASS\n");
}

void TestTruthfulSyncClassifier() {
    std::printf("[TEST] Truthful sync_classifier (kProdCpuReadSsbo + 2-page mirror InputsConsumed)...\n");
    constexpr uint64_t kPage1Va = 0x20000040ull;
    constexpr uint64_t kPage2Va = 0x20001040ull;

    gpu::CrossPageSemaphoreOrder order;

    // 1. Completion with kProdCpuReadSsbo under sync_mode=1 must defer (DeferCpuReadSsbo).
    gpu::SemClassifyInput in1{};
    in1.cpu_va = kPage2Va;
    in1.mirror_va = 0ull; // page-1 word is a direct word, so page-2 release does not mirror to page-1
    in1.point = gpu::ReleasePoint::Completion;
    in1.producer_mask = static_cast<uint8_t>(gpu::kProdGpuSsboWrite | gpu::kProdCpuReadSsbo);
    in1.slot_has_any_ssbo_rb = true;
    in1.slot_has_cpu_ssbo_rb = true;
    in1.snapshot_ready = true;
    in1.sync_mode = 1u;
    const auto r1 = gpu::ClassifySemaphore(in1, order);
    CHECK(r1.defer && r1.verdict == gpu::SyncVerdict::DeferCpuReadSsbo,
          "Expected DeferCpuReadSsbo for Completion+kProdCpuReadSsbo (defer=%u verdict=%u)",
          r1.defer ? 1u : 0u, static_cast<unsigned>(r1.verdict));

    // 2. InputsConsumed on the opposite 2-page mirror (mirror_va != cpu_va) must NOT be falsely alias-blocked.
    gpu::SemClassifyInput in2{};
    in2.cpu_va = kPage1Va;
    in2.mirror_va = kPage2Va;
    in2.point = gpu::ReleasePoint::InputsConsumed;
    in2.producer_mask = gpu::kProdGpuSsboWrite;
    in2.slot_has_any_ssbo_rb = true;
    in2.slot_has_cpu_ssbo_rb = true;
    in2.snapshot_ready = true;
    in2.sync_mode = 1u;
    const auto r2 = gpu::ClassifySemaphore(in2, order);
    CHECK(!r2.defer && r2.verdict == gpu::SyncVerdict::ReleaseInputConsumed,
          "Expected ReleaseInputConsumed on opposite 2-page mirror (defer=%u verdict=%u)",
          r2.defer ? 1u : 0u, static_cast<unsigned>(r2.verdict));

    // 3. InputsConsumed on the SAME address as the earlier deferred release must STILL block (DeferAliasOrder).
    gpu::SemClassifyInput in3{};
    in3.cpu_va = kPage2Va;
    in3.mirror_va = kPage1Va;
    in3.point = gpu::ReleasePoint::InputsConsumed;
    in3.producer_mask = gpu::kProdNone;
    in3.slot_has_any_ssbo_rb = true;
    in3.slot_has_cpu_ssbo_rb = true;
    in3.snapshot_ready = true;
    in3.sync_mode = 1u;
    const auto r3 = gpu::ClassifySemaphore(in3, order);
    CHECK(r3.defer && r3.verdict == gpu::SyncVerdict::DeferAliasOrder,
          "Expected DeferAliasOrder for same-address InputsConsumed overlap (defer=%u verdict=%u)",
          r3.defer ? 1u : 0u, static_cast<unsigned>(r3.verdict));

    // 4. Completion with only passive kProdGpuSsboWrite (no kProdCpuReadSsbo, no DMA) releases at Snapshot.
    gpu::SemClassifyInput in4{};
    in4.cpu_va = 0x20002040ull;
    in4.point = gpu::ReleasePoint::Completion;
    in4.producer_mask = gpu::kProdGpuSsboWrite;
    in4.slot_has_any_ssbo_rb = true;
    in4.snapshot_ready = true;
    in4.sync_mode = 1u;
    const auto r4 = gpu::ClassifySemaphore(in4, order);
    CHECK(!r4.defer && r4.verdict == gpu::SyncVerdict::ReleaseNoCpuReadback,
          "Expected ReleaseNoCpuReadback for passive SSBO write (defer=%u verdict=%u)",
          r4.defer ? 1u : 0u, static_cast<unsigned>(r4.verdict));

    // 5. InputsConsumed with kProdDmaReadback on its own channel must still defer (DeferDma).
    gpu::SemClassifyInput in5{};
    in5.cpu_va = 0x20003040ull;
    in5.point = gpu::ReleasePoint::InputsConsumed;
    in5.producer_mask = gpu::kProdDmaReadback;
    in5.slot_has_dma_rb = true;
    in5.snapshot_ready = true;
    in5.sync_mode = 1u;
    const auto r5 = gpu::ClassifySemaphore(in5, order);
    CHECK(r5.defer && r5.verdict == gpu::SyncVerdict::DeferDma,
          "Expected DeferDma for InputsConsumed with own-channel kProdDmaReadback (defer=%u verdict=%u)",
          r5.defer ? 1u : 0u, static_cast<unsigned>(r5.verdict));

    // 6. Completion with kProdOccQuery:
    //   - sync_mode <= 1 defers via DeferOccQuery so occlusion results land via mid-frame
    //     EmitOccQueryResultsCopy + cpu_rb_event_ (or prev_slot drain) without 60 Hz pop-in.
    //   - sync_mode >= 2 on presented frames (!slot_has_dma_rb) releases asynchronously via
    //     ReleaseNoCpuReadback.
    //   - Mid-frame flushes (slot_has_dma_rb == true) always defer via DeferDma.
    for (uint32_t sm : {0u, 1u, 2u}) {
        gpu::CrossPageSemaphoreOrder occ_ord;
        gpu::SemClassifyInput in_occ{};
        in_occ.cpu_va = 0x20004040ull;
        in_occ.point = gpu::ReleasePoint::Completion;
        in_occ.producer_mask = static_cast<uint8_t>(gpu::kProdOccQuery | gpu::kProdGpuSsboWrite);
        in_occ.slot_has_dma_rb = false;
        in_occ.slot_has_any_ssbo_rb = false;
        in_occ.slot_has_cpu_ssbo_rb = false;
        in_occ.snapshot_ready = true;
        in_occ.sync_mode = sm;
        const auto ro = gpu::ClassifySemaphore(in_occ, occ_ord);
        if (sm <= 1u) {
            CHECK(ro.defer && ro.verdict == gpu::SyncVerdict::DeferOccQuery,
                  "Expected DeferOccQuery for Completion+kProdOccQuery in sync_mode=%u (defer=%u verdict=%u)",
                  sm, ro.defer ? 1u : 0u, static_cast<unsigned>(ro.verdict));
        } else {
            CHECK(!ro.defer && ro.verdict == gpu::SyncVerdict::ReleaseNoCpuReadback,
                  "Expected ReleaseNoCpuReadback for presented Completion+kProdOccQuery in sync_mode=%u (defer=%u verdict=%u)",
                  sm, ro.defer ? 1u : 0u, static_cast<unsigned>(ro.verdict));
        }

        // Mid-frame flush (slot_has_dma_rb=true) with kProdOccQuery still defers via DeferDma!
        gpu::CrossPageSemaphoreOrder occ_flush_ord;
        gpu::SemClassifyInput in_occ_flush = in_occ;
        in_occ_flush.slot_has_dma_rb = true;
        const auto rf = gpu::ClassifySemaphore(in_occ_flush, occ_flush_ord);
        CHECK(rf.defer && rf.verdict == gpu::SyncVerdict::DeferDma,
              "Expected DeferDma for flushed Completion+kProdOccQuery in sync_mode=%u", sm);

        // Disjoint InputsConsumed on the same channel still releases cleanly at Snapshot.
        gpu::SemClassifyInput in_occ_ic = in_occ;
        in_occ_ic.cpu_va = 0x20004140ull;
        in_occ_ic.point = gpu::ReleasePoint::InputsConsumed;
        in_occ_ic.sync_mode = 1u;
        const auto ric = gpu::ClassifySemaphore(in_occ_ic, occ_ord);
        CHECK(!ric.defer && ric.verdict == gpu::SyncVerdict::ReleaseInputConsumed,
              "Expected ReleaseInputConsumed for disjoint InputsConsumed+kProdOccQuery");
    }

    std::printf("  PASS\n");
}

void TestNativeSpirvControlFlowAndPhi() {
    std::printf("[Test] Native SPIR-V Module OpSelectionMerge/OpPhi + LoopPhi/ClosePhi + SpirvBuilder...\n");
    using namespace shader::native;
    Module mod{16};
    mod.Execution(Mode::LocalSize, 1u, 1u, 1u);

    const Id val0 = mod.Constant(11u);
    const Id val1 = mod.Constant(22u);
    const Id then_lbl = mod.Fresh();
    const Id merge_lbl = mod.Fresh();

    mod.Emit(Op::OpSelectionMerge, merge_lbl, spv::SelectionControlMask::MaskNone);
    mod.Emit(Op::OpBranchConditional, mod.True, then_lbl, merge_lbl);
    mod.Emit(Op::OpLabel, then_lbl);
    mod.Emit(Op::OpBranch, merge_lbl);
    mod.Emit(Op::OpLabel, merge_lbl);
    const Id pairs[4] = {val0, mod.Entry, val1, then_lbl};
    const Id sel_phi = mod.Phi(mod.U32, pairs);

    // Loop with LoopPhi patched via ClosePhi at latch, exercising Prune() back-edge traversal.
    const Id hdr_lbl = mod.Fresh();
    const Id body_lbl = mod.Fresh();
    const Id latch_lbl = mod.Fresh();
    const Id after_lbl = mod.Fresh();
    mod.Emit(Op::OpBranch, hdr_lbl);
    mod.Emit(Op::OpLabel, hdr_lbl);
    const Id loop_phi = mod.LoopPhi(mod.U32, sel_phi, merge_lbl, mod.Constant(0u), latch_lbl);
    CHECK(mod.Open(loop_phi), "LoopPhi must start open before ClosePhi");
    const Id loop_cond = mod.Compare(Op::OpULessThan, loop_phi, mod.Constant(3u));
    mod.Emit(Op::OpLoopMerge, after_lbl, latch_lbl, spv::LoopControlMask::MaskNone);
    mod.Emit(Op::OpBranchConditional, loop_cond, body_lbl, after_lbl);
    mod.Emit(Op::OpLabel, body_lbl);
    const Id next_val = mod.Binary(Op::OpIAdd, loop_phi, mod.Constant(1u));
    mod.Emit(Op::OpBranch, latch_lbl);
    mod.Emit(Op::OpLabel, latch_lbl);
    mod.ClosePhi(loop_phi, next_val);
    CHECK(!mod.Open(loop_phi), "ClosePhi must seal LoopPhi");
    mod.Emit(Op::OpBranch, hdr_lbl);
    mod.Emit(Op::OpLabel, after_lbl);
    mod.Keep(loop_phi);
    mod.Emit(Op::OpReturn);
    mod.Prune();

    const std::vector<uint32_t> spv = mod.Assemble(Model::GLCompute);
    std::string spv_err;
    CHECK(ValidateSpirv(spv, &spv_err), "Native Module Phi SPIR-V invalid: %s", spv_err.c_str());

    // Also verify SpirvBuilder selection-merge + EmitPhi2 round-trip.
    shader::SpirvBuilder b;
    const uint32_t v_ty = b.TypeVoid();
    const uint32_t f_ty = b.TypeFunction(v_ty);
    const uint32_t b_ty = b.TypeBool();
    const uint32_t u_ty = b.TypeInt(32, 0);
    const uint32_t c_true = b.ConstTrue(b_ty);
    const uint32_t c11 = b.ConstU32(u_ty, 11u);
    const uint32_t c22 = b.ConstU32(u_ty, 22u);
    uint32_t entry_lbl = 0u;
    const uint32_t fn = b.BeginMain(v_ty, f_ty, &entry_lbl);
    b.SetEntryPoint(shader::SpirvBuilder::ExecGLCompute, fn, "main", {});
    b.SetLocalSize(fn, 1u, 1u, 1u);
    const uint32_t b_then = b.AllocId();
    const uint32_t b_merge = b.AllocId();
    b.EmitSelectionMerge(b_merge);
    b.EmitBranchConditional(c_true, b_then, b_merge);
    b.EmitLabel(b_then);
    b.EmitBranch(b_merge);
    b.EmitLabel(b_merge);
    const uint32_t b_phi = b.EmitPhi2(u_ty, c11, entry_lbl, c22, b_then);
    (void)b_phi;
    b.EndMain();
    std::string b_err;
    CHECK(ValidateSpirv(b.Finalize(), &b_err), "SpirvBuilder EmitPhi2 SPIR-V invalid: %s", b_err.c_str());
    std::printf("  PASS\n");
}

void TestMegaBuild5PkgB() {
    std::printf("[Test] Partial CB/SSBO overlap collection & vdec sticky post-EOS drain...\n");
    {
        struct TestRange {
            uint64_t gva = 0;
            uint64_t end = 0;
            uint64_t hva = 0;
            uint32_t entry_idx = 0;
            uint64_t prefix_max_end = 0;
            bool xfb_only = false;
        };
        // Synthetic ranges mimicking a cbuf [0x2000, 0x2400) partially overlapping a GPU-written
        // slice [0x2240, 0x2370), a second overlapping slice [0x2300, 0x2500), an xfb_only slice
        // that must be ignored, and disjoint neighbors.
        std::vector<TestRange> ranges{
            TestRange{0x1000ull, 0x1200ull, 0x50000ull, 0u, 0ull, false},
            TestRange{0x2100ull, 0x2200ull, 0x53000ull, 3u, 0ull, true},
            TestRange{0x2240ull, 0x2370ull, 0x51000ull, 1u, 0ull, false},
            TestRange{0x2300ull, 0x2500ull, 0x52000ull, 2u, 0ull, false},
            TestRange{0x3000ull, 0x3400ull, 0x54000ull, 4u, 0ull, false},
        };
        uint64_t max_e = 0ull;
        for (auto& r : ranges) {
            if (r.end > max_e) max_e = r.end;
            r.prefix_max_end = max_e;
        }
        const uint64_t min_g = ranges.front().gva;
        std::vector<const TestRange*> ovl;
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2000ull, 0x400u, ovl);
        CHECK(ovl.size() == 2u && ovl[0]->entry_idx == 1u && ovl[1]->entry_idx == 2u,
              "partial cbuf/SSBO overlap returned unexpected entries (cnt=%zu)", ovl.size());
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2000ull, 0u, ovl);
        CHECK(ovl.empty(), "zero-byte cbuf must return no overlaps");
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x1500ull, 0x400u, ovl);
        CHECK(ovl.empty(), "disjoint cbuf must return no overlaps");
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2240ull, 0x80u, ovl);
        CHECK(ovl.size() == 1u && ovl[0]->entry_idx == 1u,
              "single-slice overlap lookup failed (cnt=%zu)", ovl.size());
        gpu::ParallelRecorder::CollectOverlappingSortedRanges(ranges, min_g, max_e, 0x2240ull, 0x100u, ovl);
        CHECK(ovl.size() == 2u && ovl[0]->entry_idx == 1u && ovl[1]->entry_idx == 2u,
              "straddling two-slice lookup failed (cnt=%zu)", ovl.size());
    }
    {
        struct ProgState { uint32_t last_sp = 0; uint32_t calls = 0; } pst{};
        video::Nx2VideoEngine eng;
        eng.Init(nullptr, nullptr,
                 [](uint32_t sp, bool, void* u) {
                     auto* p = static_cast<ProgState*>(u);
                     p->last_sp = sp;
                     ++p->calls;
                 },
                 &pst);
        // Arm sticky waiter before EOS and verify RegisterOrReleaseBuffer + post-EOS drain.
        eng.ResetSession(10u);
        eng.NotifySyncptWaiter();
        CHECK(eng.TestSyncptWaiterPending(), "NotifySyncptWaiter must set sticky flag");
        const uint32_t sp1 = eng.RegisterOrReleaseBuffer(1u, true);
        CHECK(sp1 == 11u && eng.TestSyncptWaiterPending(), "waiter remains pending while syncpt < handed");
        eng.Flush();
        CHECK(!eng.TestSyncptWaiterPending(), "Flush must clear sticky waiter flag");
        eng.Stop();
        const std::string dbg = eng.FormatDebugState();
        CHECK(dbg.find("wp=0") != std::string::npos && dbg.find("sp=") != std::string::npos,
              "FormatDebugState missing expected fields: %s", dbg.c_str());
    }
    std::printf("  PASS\n");
}

void TestOracle15GpuAndShaderRegressions() {
    std::printf("[TEST] GPU and shader regressions (large-shadow cap, SM86 backward-BRA & BRA.U)...\n");

    // 1. Large-shadow full-range cap must cover >= 2 MiB transient ASTC/staging buffers (Codex Priority #3)
    CHECK(gpu::ParallelRecorder::kLargeShadowFullRangeMaxBytes >= (2u << 20),
          "large-shadow full-range cap must cover >=2 MiB ASTC/transient staging buffers");

    // 2. SM86 native compiler capture & control-flow regressions:
    //    - Backward-BRA loop shader without closing self-branch compiles cleanly
    //    - Closing self-branch after predicated exit still compiles cleanly
    //    - Unconditional BRA.U (0x547) backward-branch terminates cleanly
    {
        struct Sm86Insn { uint32_t words[4]; };
        constexpr Sm86Insn kNop{{0x00007918u, 0u, 0u, 0u}};
        constexpr Sm86Insn kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
        constexpr Sm86Insn kPredExit{{0x094du, 0u, 0x03800000u, 0u}};
        // BRA -48 bytes (from index 2 back to index 0)
        constexpr Sm86Insn kLoopBack{{0x7947u, 0xffffffd0u, 0x0383ffffu, 0u}};
        // BRA -16 bytes (closing self-branch at index 3 -> index 3)
        constexpr Sm86Insn kSelfBranch{{0x7947u, 0xfffffff0u, 0x0383ffffu, 0u}};
        // BRA.U PT, UPT, -48 bytes (opcode 0x547, upred=7, uneg=0, mode=1, bit91=1)
        constexpr Sm86Insn kLoopBackU{{0x07007547u, 0xffffffd1u, 0x0b83ffffu, 0u}};

        auto compile_native_cs = [](const auto& insns, const char* label) {
            shader::ShaderEnvContext env{};
            env.workgroup_size[0] = 32u;
            env.shared_mem_size = 0u;
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(insns.data()),
                insns.size() * sizeof(Sm86Insn),
                0x200000ull,
                shader::ProgramIsa::Sm86,
                shader::ProgramStage::Compute,
            };
            size_t total_bytes = insns.size() * sizeof(Sm86Insn);
            const auto readable = [](size_t pos, size_t len, void* u) {
                const size_t total = *static_cast<const size_t*>(u);
                return pos <= total && len <= total - pos;
            };
            const size_t measured = shader::MeasureProgram(view, readable, &total_bytes);
            CHECK(measured > 0u, "%s: MeasureProgram returned 0", label);
            const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
            CHECK(out.ok, "%s: native compile failed: %s", label, out.error);
            if (out.ok) {
                std::string err;
                CHECK(ValidateSpirv(out.spirv, &err), "%s: SPIR-V invalid: %s", label, err.c_str());
            }
        };

        compile_native_cs(std::array{kNop, kPredExit, kLoopBack}, "backward-BRA loop");
        compile_native_cs(std::array{kNop, kPredExit, kLoopBack, kSelfBranch, kNop}, "closing self-branch");
        compile_native_cs(std::array{kNop, kPredExit, kLoopBackU}, "backward BRA.U (0x547)");
        compile_native_cs(std::array{kNop, kExit}, "NOP+EXIT");
    }
    std::printf("  PASS\n");
}

void TestCompilerContract() {
    using namespace shader;
    CHECK(ParseCompilerBackend("native") == CompilerBackend::Native, "native selector");
    CHECK(ParseCompilerBackend("auto") == CompilerBackend::Invalid, "no implicit fallback");

    const uint32_t stream[] = {0x7918u, 0u, 0u, 0u, 0x794du, 0u, 7u << 23, 0u};
    std::array<uint8_t, sizeof(stream) + 1> bytes{};
    std::memcpy(bytes.data() + 1u, stream, sizeof(stream));
    ShaderEnvContext env{};
    env.workgroup_size[0] = 8;
    env.workgroup_size[1] = 4;
    env.shared_mem_size = 0;
    CompileInput in{{bytes.data() + 1, sizeof(stream), 0x200000u}, {}, &env};
    CHECK(in.program.Valid() && !in.program.Contains(SIZE_MAX, 1) &&
          !in.program.Contains(16, SIZE_MAX), "overflow-safe program views");
    const auto resident = [](size_t pos, size_t len, void* user) {
        const auto end = *static_cast<const size_t*>(user);
        return pos <= end && len <= end - pos;
    };
    size_t mapped = sizeof(stream) - 1;
    CHECK(!MeasureProgram(in.program, resident, &mapped), "reject torn capture");
    ++mapped;
    CHECK(MeasureProgram(in.program, resident, &mapped) == mapped, "bounded capture");
    const auto alt = CompileComputeWith(in, CompilerBackend::Native);
    CHECK(alt.ok && ValidateSpirv(alt.spirv), "native bounded translation: %s", alt.error);
    CHECK(CompareCompute(in, alt, alt, {}) == Comparison::NoValidator,
          "matching reflection still needs validation (invocations %u)", alt.invocations);
    ComputeVerifier verification{};
    verification.validate = [](const uint32_t* p, size_t n, void*) {
        return ValidateSpirv(std::vector<uint32_t>(p, p + n));
    };
    CHECK(CompareCompute(in, alt, alt, verification) == Comparison::NoExecution, "validation alone is insufficient");
    auto bad = alt;
    bad.cbuf_used_sizes[17] = 4;
    CHECK(CompareCompute(in, alt, bad, verification) == Comparison::Reflection, "binding mismatch");
    bad = alt;
    if (!bad.spirv.empty()) bad.spirv[0] = 0;
    CHECK(CompareCompute(in, alt, bad, verification) == Comparison::InvalidModule, "invalid module");
    verification.execute_pair = [](const CompileInput&, const Switch2SpirvOutput&,
                                    const Switch2SpirvOutput&, void*) { return false; };
    CHECK(CompareCompute(in, alt, alt, verification) == Comparison::Output, "readback mismatch");
    {
        auto test = in;
        test.program.size--;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "unaligned length");
        test.program.size = 16;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "non-terminated stream");
        test = in;
        test.abi.render_area_offset = 16;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "stale layout");
        test = in;
        test.program.isa = ProgramIsa::Maxwell;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "inconsistent environment");
        test = in;
        test.program.gpu_va = UINT64_MAX - 8;
        CHECK(!CompileComputeWith(test, CompilerBackend::Native).ok, "address overflow");
    }
    auto test_store = std::to_array(host::kComputeStore);
    ShaderEnvContext write_env{};
    write_env.workgroup_size[0] = 32;
    CompileInput write{{reinterpret_cast<const uint8_t*>(test_store.data()), sizeof(host::kComputeStore),
                        0x100000u}, {}, &write_env};
    const auto actual = CompileComputeWith(write, CompilerBackend::Native);
    CHECK(actual.ok && actual.ssbo_count == 1u && actual.cbuf_used_sizes[0] == 64u &&
          actual.bindings.size() == 2 && actual.bindings.back().is_written &&
          actual.bindings.back().cbuf_offset == 48 && actual.bindings.back().sec_shift_left == 4,
          "storage descriptor and byte extent: %s", actual.error);
    verification.execute_pair = nullptr;
    CHECK(CompareCompute(write, actual, actual, verification) == Comparison::NoExecution,
          "conditional loop reflection and validation");
    CHECK(actual.spirv == CompileComputeWith(write, CompilerBackend::Native).spirv,
          "stable SSA emission");
    test_store[9 * 4 + 1] = 0x10000;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject branch outside source");
    test_store[9 * 4 + 1] = 4;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject branch inside instruction");
    test_store[9 * 4 + 1] = 16;
    test_store[17 * 4] = 0xff007986u;
    test_store[17 * 4 + 2] = 0x0810a93fu;
    CHECK(!CompileComputeWith(write, CompilerBackend::Native).ok, "reject unresolved storage base");
    const auto assemble = [&](const auto& code) {
        CompileInput test = write;
        test.program.bytes = reinterpret_cast<const uint8_t*>(code.data());
        test.program.size = code.size()*sizeof(uint32_t);
        return CompileComputeWith(test, CompilerBackend::Native);
    };
    const auto check = [&](const auto& code, const char* description) {
        const auto result = assemble(code);
        CHECK(result.ok && ValidateSpirv(result.spirv), "%s: %s",description,result.error);
    };
    check(host::kIndexedBranch,"per-lane jump table");
    check(host::kIndexedUniform,"uniform jump table");
    check(host::kLoopEscape,"early loop escape");
    check(host::kTranspose,"matrix transpose");
    check(host::kMultiply,"matrix product");
    auto corrupt = host::kIndexedBranch;
    corrupt[12*4+1] = 16*1024;
    CHECK(!assemble(corrupt).ok,"unmapped indexed branch target");
    const auto selector = assemble(host::kImageSelector);
    CHECK(selector.ok && ValidateSpirv(selector.spirv) && selector.handle_programs.size()==1 &&
          selector.cbuf_mask==1 && selector.cbuf_used_sizes[0]==112,
          "image selector reflection: %s",selector.error);
    if (selector.handle_programs.size()==1) {
        const auto& code = selector.handle_programs[0];
        bool reads = false;
        uint32_t mask = 0;
        CHECK(descriptor::ScanPlan(code,&mask,nullptr,&reads) && reads && mask==1,
              "record selector's memory dependency");
        for (const uint64_t va : {0x820009000ull,0x200000008ull}) {
            unsigned count = 0;
            const auto result = descriptor::EvaluatePlan(code,
                [&](uint32_t bank, uint32_t off) {
                    return bank ? 0u : off==96 ? uint32_t(va) : off==100 ? uint32_t(va>>32) : 0u;
                },
                [&](uint64_t address) { ++count; return address==va-16 ? 0x90123u : 0u; });
            CHECK(count==1 && result==0x90123u,"signed offset and live 40-bit address");
        }
        auto malformed = code;
        malformed[1] |= 0xff00u;
        bool touched = false;
        CHECK(descriptor::EvaluatePlan(malformed,[](uint32_t,uint32_t){return 1u;},
              [&](uint64_t){touched=true; return 42u;})==0 && !touched,
              "invalid node cannot read memory");
    }
    bytes[18] = 0; // predicated exit must never be treated as unconditional
    CHECK(!CompileComputeWith(in, CompilerBackend::Native).ok, "unsupported predicate");
    {
        // Regression guard (Wave 7D):
        // 1) SM86 LDG 0x381 with Bit<91>()=1, Bit<72>()=0, untagged Ra=RZ and tagged uniform URb
        //    must resolve its GPU address from URb instead of rejecting "unresolved GPU address".
        // 2) SM86 LEA with shift=0, !x, !hi, !neg must preserve Ra's higher-rank pointer source.
        const std::array<uint32_t, 6 * 4> ldg_lea = {
            // ULDC.64 UR4, c[0][0x30]
            0x7ab9u | (4u << 16) | (255u << 24), (0x30u << 6), (5u << 9), 0u,
            // LDG.E.U32 R2, [RZ + UR4] (Bit<91>()=1, Bit<72>()=0)
            0x7381u | (2u << 16) | (255u << 24), 4u, (4u << 9) | (1u << 27), 0u,
            // LDC.64 R0, c[0][0x40]
            0x7b82u | (0u << 16) | (255u << 24), (0x40u << 6), (5u << 9), 0u,
            // LEA R6, R0, R2, 0 (Ra=R0 tagged base, Rb=R2 untagged offset, shift=0, pred=PT)
            0x7211u | (6u << 16) | (0u << 24), 2u, (7u << 17), 0u,
            // STG.E.U32 [R6], R2
            0x7386u | (6u << 24), 2u, (4u << 9), 0u,
            // EXIT
            0x794du, 0u, 7u << 23, 0u,
        };
        const auto res = assemble(ldg_lea);
        CHECK(res.ok && ValidateSpirv(res.spirv) && res.ssbo_count == 2u,
              "SM86 LDG 0x381 (bit72=0 URb) + LEA Ra pointer propagation: %s", res.error);
    }
}

void TestSpirvCacheDeterminismAndEnvProbes() {
    std::printf("[TEST] SPIR-V Cache Determinism (ShaderAbi) & TIC/Maxwell Env Probes...\n");
    namespace nc = shader::native_cache;
    char tmpl[] = "/tmp/mariachii_cache_reg_XXXXXX";
    CHECK(mkdtemp(tmpl) != nullptr, "mkdtemp for cache regression test");
    const std::string cache_dir(tmpl);
    struct Cleanup {
        std::string dir;
        ~Cleanup() {
            nc::SpirvDiskCache::Instance().ResetForTests();
            nc::SpirvDiskCache::Instance().SetCacheDirectory("");
            shader::ClearStageRamCache();
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{cache_dir};

    nc::SpirvDiskCache::Instance().ResetForTests();
    nc::SpirvDiskCache::Instance().SetCacheDirectory(cache_dir);
    shader::ClearStageRamCache();

    // 1. ShaderAbi tail-padding determinism across dirty stack memory
    {
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        auto compile_with_dirty_abi = [&](uint8_t fill) {
            alignas(shader::ShaderAbi) uint8_t raw_abi[sizeof(shader::ShaderAbi)];
            std::memset(raw_abi, fill, sizeof(raw_abi));
            auto* abi = new (raw_abi) shader::ShaderAbi{};
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(host::kComputeStore),
                sizeof(host::kComputeStore),
                0x100000ull,
                shader::ProgramIsa::Sm86,
                shader::ProgramStage::Compute,
            };
            return shader::CompileCompute({view, *abi, &env});
        };

        const auto s0 = shader::GetSpirvCompileStats();
        const auto out1 = compile_with_dirty_abi(0xAAu);
        const auto s1 = shader::GetSpirvCompileStats();
        CHECK(out1.ok && ValidateSpirv(out1.spirv), "dirty-stack kComputeStore #1 failed: %s", out1.error);
        CHECK(s1.cs_sass_compiles == s0.cs_sass_compiles + 1u &&
              s1.disk_misses == s0.disk_misses + 1u,
              "first compile expected 1 compile + 1 disk miss");

        const auto out2 = compile_with_dirty_abi(0x55u);
        const auto s2 = shader::GetSpirvCompileStats();
        CHECK(out2.ok && out2.spirv == out1.spirv, "dirty-stack kComputeStore #2 mismatch");
        CHECK(s2.cs_sass_compiles == s1.cs_sass_compiles &&
              s2.disk_hits == s1.disk_hits + 1u,
              "identical kComputeStore across dirty stacks must hit cache (compiles %llu->%llu, hits %llu->%llu)",
              static_cast<unsigned long long>(s1.cs_sass_compiles),
              static_cast<unsigned long long>(s2.cs_sass_compiles),
              static_cast<unsigned long long>(s1.disk_hits),
              static_cast<unsigned long long>(s2.disk_hits));

        shader::FlushSpirvDiskCache();
        nc::SpirvDiskCache::Instance().ResetForTests();
        nc::SpirvDiskCache::Instance().SetCacheDirectory(cache_dir);
        shader::PreloadSpirvDiskCache();

        const auto out3 = compile_with_dirty_abi(0xCCu);
        const auto s3 = shader::GetSpirvCompileStats();
        CHECK(out3.ok && out3.spirv == out1.spirv, "disk reload kComputeStore mismatch");
        CHECK(s3.cs_sass_compiles == s2.cs_sass_compiles &&
              s3.disk_hits == s2.disk_hits + 1u,
              "disk reload kComputeStore must hit disk cache");
    }

    // Shared arena for TIC & Maxwell graphics probe tests
    constexpr size_t kArenaSz = 0x02000000ull;
    void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap probe test arena");
    if (fm_raw != MAP_FAILED) {
        auto* fm = static_cast<uint8_t*>(fm_raw);
        constexpr uint64_t kTicPoolOff = 0x00200000ull;
        constexpr uint64_t kTicPoolGpu = 0x20000000ull;
        uint8_t cbuf0[64]{};
        const uint32_t handle1 = 1u;
        std::memcpy(cbuf0 + 16u, &handle1, 4u);

        shader::ShaderEnvContext env{};
        env.fastmem_base = fm;
        env.translate_va = [](uint64_t gva, void*) -> uint64_t {
            if (gva >= kTicPoolGpu && gva < kTicPoolGpu + 0x100000ull) {
                return (gva - kTicPoolGpu) + kTicPoolOff;
            }
            if (gva >= 0x10000000ull && gva < 0x12000000ull) {
                return gva - 0x10000000ull + 0x00400000ull;
            }
            return 0ull;
        };
        env.tic_pool_gpu_va = kTicPoolGpu;
        env.cbuf_ptrs[0][0] = cbuf0;
        env.cbuf_sizes[0][0] = sizeof(cbuf0);
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 0u;

        auto set_tic1 = [&](uint32_t w0, uint32_t w2, uint32_t w4, uint32_t w5, uint32_t w7) {
            uint32_t* t = reinterpret_cast<uint32_t*>(fm + kTicPoolOff + 32u);
            std::memset(t, 0, 32u);
            t[0] = w0;
            t[2] = w2;
            t[4] = w4;
            t[5] = w5;
            t[7] = w7;
        };

        // 2. Raw SUST (b.type == 3u) TIC format change: R16_FLOAT -> R32_UINT
        {
            const uint32_t sust_cs[8] = {
                0xffff7b9du, (3u << 29) | (4u << 8) | 255u, (4u << 9), 0u,
                0x0000794du, 0u, 0x03800000u, 0u,
            };
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(sust_cs), sizeof(sust_cs),
                0x300000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x1Bu | (7u << 7), 0u, 1u << 23, 1u << 31, 0u); // R16_FLOAT
            const auto st0 = shader::GetSpirvCompileStats();
            const auto r16 = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(r16.ok && ValidateSpirv(r16.spirv), "raw SUST R16_FLOAT failed: %s", r16.error);
            CHECK(st1.cs_sass_compiles == st0.cs_sass_compiles + 1u, "raw SUST #1 compiled");
            CHECK(r16.bindings.size() == 1u && r16.bindings[0].type == 3u && r16.bindings[0].img_format == 0u,
                  "raw SUST R16_FLOAT binding metadata");

            const auto r16_hit = shader::CompileCompute({view, {}, &env});
            CHECK(r16_hit.ok && r16_hit.spirv == r16.spirv &&
                  shader::GetSpirvCompileStats().cs_sass_compiles == st1.cs_sass_compiles,
                  "raw SUST identical TIC must hit cache");

            set_tic1(0x03u | (4u << 7), 0u, 1u << 23, 1u << 31, 0u); // R32_UINT raw_view
            const auto r32 = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(r32.ok && ValidateSpirv(r32.spirv), "raw SUST R32_UINT failed: %s", r32.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u,
                  "raw SUST TIC format change must invalidate cache");
            CHECK(r32.bindings.size() == 1u && r32.bindings[0].img_format == 5u &&
                  r32.spirv != r16.spirv,
                  "raw SUST R32_UINT must emit distinct raw SPIR-V");
        }

        // 3a. b.type == 2u unnormalized (tic2[23:21] != 0) TIC invalidation
        {
            const auto tex_cs = host::StoreFixture({
                0xff047b60u, (1u << 29) | (4u << 8) | 255u, (7u << 17) | (0xFu << 8) | 255u, 0u,
            });
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(tex_cs.data()), tex_cs.size() * sizeof(uint32_t),
                0x310000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 0u, 0u); // 2DRect normalized-bit clear, tic2=0
            const auto t_norm = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(t_norm.ok && ValidateSpirv(t_norm.spirv), "TEX norm failed: %s", t_norm.error);
            CHECK(std::any_of(t_norm.bindings.begin(), t_norm.bindings.end(),
                              [](const auto& b) { return b.type == 2u; }),
                  "TEX norm must keep sampled-image binding");

            set_tic1(0x08u | (2u << 7), 1u << 21, 1u << 23, 0u, 0u); // unnormalized tic2[23:21] != 0
            const auto t_unnorm = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(t_unnorm.ok && ValidateSpirv(t_unnorm.spirv), "TEX unnorm failed: %s", t_unnorm.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u &&
                  t_unnorm.spirv.size() > t_norm.spirv.size(),
                  "TIC tic2[23:21] unnormalized change must invalidate cache and emit size scaling");
        }

        // 3b. b.type == 2u MSAA (tic7[11:8] != 0) TIC invalidation
        {
            const auto txq_cs = host::StoreFixture({
                0xff047b6fu, (1u << 29) | (4u << 8) | 255u, (7u << 17) | (0xFu << 8) | 255u, 0u,
            });
            const shader::ProgramView view{
                reinterpret_cast<const uint8_t*>(txq_cs.data()), txq_cs.size() * sizeof(uint32_t),
                0x320000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 1u << 31, 0u); // non-MSAA 2D
            const auto q_1x = shader::CompileCompute({view, {}, &env});
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(q_1x.ok && ValidateSpirv(q_1x.spirv), "TXQ 1x failed: %s", q_1x.error);
            CHECK(std::any_of(q_1x.bindings.begin(), q_1x.bindings.end(),
                              [](const auto& b) { return b.type == 2u; }),
                  "TXQ 1x must keep sampled-image binding");

            set_tic1(0x08u | (2u << 7), 0u, 1u << 23, 1u << 31, 2u << 8); // MSAA 4x
            const auto q_ms = shader::CompileCompute({view, {}, &env});
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(q_ms.ok && ValidateSpirv(q_ms.spirv), "TXQ MSAA failed: %s", q_ms.error);
            CHECK(st2.cs_sass_compiles == st1.cs_sass_compiles + 1u && q_ms.spirv != q_1x.spirv,
                  "TIC tic7[11:8] MSAA change must invalidate cache");
        }

        // 4. Maxwell vtx_attrib_regs bit 6 (0x40u) cache invalidation
        {
            constexpr uint64_t kMxVsCpu = 0x00400000ull;
            constexpr uint64_t kMxVsGpu = 0x10000000ull;
            uint8_t vs_hdr[80]{};
            vs_hdr[0x37] = 0xF0u; // omap_systemb position xyzw
            std::memcpy(fm + kMxVsCpu, vs_hdr, sizeof(vs_hdr));
            const uint64_t mx_code[6] = {
                0ull,
                (0xEFD8ull << 48) | (255ull << 39) | (0x2FCull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
                (0xEFD8ull << 48) | (255ull << 39) | (0ull << 20) | (7ull << 16) | (0ull << 8) | 1ull,
                (0xEFF0ull << 48) | (255ull << 39) | (0x70ull << 20) | (7ull << 16) | (255ull << 8) | 1ull,
                0ull,
                (0xE300ull << 48) | (7ull << 16) | 15ull,
            };
            std::memcpy(fm + kMxVsCpu + 80u, mx_code, sizeof(mx_code));

            shader::ShaderEnvContext mx_env{};
            mx_env.fastmem_base = fm;
            mx_env.is_maxwell_sass = true;
            mx_env.has_vtx_attribs = true;
            mx_env.vtx_attrib_regs[1] = 0u;

            const auto st0 = shader::GetSpirvCompileStats();
            const auto p1 = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            const auto st1 = shader::GetSpirvCompileStats();
            CHECK(p1.ok && ValidateSpirv(p1.vs_spirv), "Maxwell indexed ALD VS #1 failed: %s", p1.error);
            CHECK(st1.gfx_sass_compiles == st0.gfx_sass_compiles + 1u, "Maxwell VS #1 compiled");

            const auto p1_hit = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            CHECK(p1_hit.ok && p1_hit.vs_spirv == p1.vs_spirv &&
                  shader::GetSpirvCompileStats().gfx_sass_compiles == st1.gfx_sass_compiles,
                  "Maxwell VS identical vtx_attrib_regs must hit cache");

            mx_env.vtx_attrib_regs[1] = 0x40u; // constant-attribute bit 6 disables attrib 1
            const auto p2 = shader::CompileSwitch2GraphicsPairToSpirv(
                fm, kMxVsCpu, kMxVsGpu, 0ull, 0ull, &mx_env);
            const auto st2 = shader::GetSpirvCompileStats();
            CHECK(p2.ok && ValidateSpirv(p2.vs_spirv), "Maxwell indexed ALD VS #2 failed: %s", p2.error);
            CHECK(st2.gfx_sass_compiles == st1.gfx_sass_compiles + 1u &&
                  p2.vs_spirv != p1.vs_spirv,
                  "Maxwell vtx_attrib_regs bit 6 (0x40) change must invalidate cache");
        }

        munmap(fm_raw, kArenaSz);
    }
    std::printf("  PASS\n");
}

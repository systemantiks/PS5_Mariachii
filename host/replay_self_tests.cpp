// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"
#include "shader/spirv_builder.h"

namespace mariachii::replay_detail {

int TestFenceResults() {
    static unsigned attempts = 0;
    const auto retry = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return ++attempts < 3 ? VK_TIMEOUT : VK_SUCCESS;
    };
    gpu::VkContext::WaitSubmitted(retry, VK_NULL_HANDLE, VK_NULL_HANDLE);
    if (attempts != 3) return 1;

    // The PS5 and Linux backends must never recycle a slot after device loss.
    const pid_t child = fork();
    if (child < 0) return 1;
    if (child == 0) {
        const auto lost = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
            return VK_ERROR_DEVICE_LOST;
        };
        gpu::VkContext::WaitSubmitted(lost, VK_NULL_HANDLE, VK_NULL_HANDLE);
        std::_Exit(0);
    }
    int status = 0;
    if (!(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1)) {
        return 1;
    }

    // Persistent GPU hang (3 consecutive 5 s VK_TIMEOUTs = 15 s) must also stop cleanly
    // instead of looping forever until the OS kills the process without a .mcrash bundle.
    const pid_t hang_child = fork();
    if (hang_child < 0) return 1;
    if (hang_child == 0) {
        const auto hung = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
            return VK_TIMEOUT;
        };
        gpu::VkContext::WaitSubmitted(hung, VK_NULL_HANDLE, VK_NULL_HANDLE, "test_hang");
        std::_Exit(0);
    }
    int hang_status = 0;
    return !(waitpid(hang_child, &hang_status, 0) == hang_child && WIFEXITED(hang_status) &&
             WEXITSTATUS(hang_status) == 1);
}


static bool TestSourceHints() {
    constexpr uint64_t m = 1ull << 20;
    gpu::TextureCache::SourceHints hints;
    std::vector<std::pair<uint64_t, uint32_t>> seen;
    auto collect = [&](uint64_t cpu, uint32_t bytes) { seen.emplace_back(cpu, bytes); };
    hints.Add(1, m, 512, 512, 0x40, 2, false);
    hints.Add((1ull << 38) - 64, m, 512, 512, 0x40, 2, false);
    hints.Add(m, 64, 512, 512, 0x40, 2, false);
    hints.Add(m, m, 512, 512, 0xff, 2, false);
    hints.Publish(collect);
    if (!seen.empty()) return false;
    hints.Add(m, m, 512, 512, 0x40, 2, false);
    hints.Add(m, m, 512, 512, 0x40, 2, true);
    hints.Publish(collect);
    // Duplicates across batches, clipped mappings and a bounded per-lane budget.
    hints.Add(m, m, 512, 512, 0x40, 2, false);
    hints.Add(2*m, m/4, 2048, 2048, 0x01, 2, false);
    hints.Add(3*m, 3*m, 2048, 2048, 0x01, 2, false);
    hints.Add(4*m, m, 2048, 2048, 0x01, 2, false);
    hints.Add(5*m, m, 2048, 2048, 0x01, 2, false);
    hints.Publish(collect);
    return seen == decltype(seen){{m, m/4}, {2*m, m/4}, {3*m, m}, {4*m, m/2}};
}

int RunStage1SelfTest() {
    if (!TestSourceHints()) {
        std::fprintf(stderr, "self-test: texture source hints failed\n");
        return 1;
    }
    auto header = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto fe_box = std::make_unique<gpu::Stage1FrontEnd>();
    auto& fe = *fe_box;
    fe.Init(nullptr, 256u);
    fe.BeginFrame(0);

    // Initialize semaphore at 0x10000 to 0 on channel 0.
    const uint32_t init_pb[] = {
        header(0x0004u, 4u, 0u), 0x00000000u, 0x00010000u, 0x00000000u, 0x00000002u,
    };
    fe.SelectChannel(0);
    fe.ProcessPushbuffer(init_pb, sizeof(init_pb) / sizeof(init_pb[0]), 0x18000ull);

    // Channel 1 acquires semaphore at 0x10000 == 1 before it is released -> must park.
    const uint32_t ch1_pb[] = {
        header(0x0004u, 4u, 0u), // GPFIFO semaphore A/B/C/D
        0x00000000u,
        0x00010000u,
        0x00000001u,
        0x00000001u, // ACQUIRE_EQUAL
        header(0x0004u, 4u, 0u), // Subsequent release to 0x10010 = 7 (must wait until resumed)
        0x00000000u,
        0x00010010u,
        0x00000007u,
        0x00000002u, // RELEASE
    };
    fe.SelectChannel(1);
    fe.ProcessPushbuffer(ch1_pb, sizeof(ch1_pb) / sizeof(ch1_pb[0]), 0x20000ull);
    if (!fe.HasParkedChannels()) {
        std::fprintf(stderr, "self-test FAIL: channel 1 did not park on unmet semaphore acquire\n");
        return 1;
    }

    // Channel 2 releases semaphore at 0x10000 = 1 -> must wake channel 1.
    const uint32_t ch2_pb[] = {
        header(0x0004u, 4u, 0u),
        0x00000000u,
        0x00010000u,
        0x00000001u,
        0x00000002u, // RELEASE
    };
    fe.SelectChannel(2);
    fe.ProcessPushbuffer(ch2_pb, sizeof(ch2_pb) / sizeof(ch2_pb[0]), 0x30000ull);
    fe.ResumeParkedChannels();
    if (fe.HasParkedChannels()) {
        std::fprintf(stderr, "self-test FAIL: channel 1 remained parked after channel 2 release\n");
        return 1;
    }
    fe.EndFrame();

    // Test NVC797_SET_MME_SHADOW_RAM_CONTROL (0x049) PASSTHROUGH/REPLAY + NVC797_MME_DMA_READ_FIFOED (0x158).
    {
        static uint8_t mem_page[4096]{};
        std::memset(mem_page, 0, sizeof(mem_page));
        const uint32_t init_w[2] = {1u, 0u};
        std::memcpy(mem_page, init_w, sizeof(init_w));
        auto fe2_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe2 = *fe2_box;
        fe2.Init(nullptr, 256u);
        fe2.SetGpuVaMapper(
            [](uint64_t gva, void*) -> uint8_t* {
                if (gva >= 0x200000ull && gva < 0x201000ull) return mem_page + (gva - 0x200000ull);
                return nullptr;
            },
            nullptr);
        fe2.BeginFrame(0);
        // Set RT0 = 0x300000 (128x128, RGBA8=0xD5), render_enable = FALSE (0x556=0), override = USE_RENDER_ENABLE (0x651=0).
        // Switch 0x049=2 (PASSTHROUGH), set 0x651=1 (ALWAYS_RENDER), emit ClearSurface + draw (must execute).
        // Switch 0x049=3 (REPLAY), write 0x651=1 (must restore 0 from shadow RAM), switch 0x049=1 (TRACK).
        // Switch RT0 = 0x310000 and emit ClearSurface (must be skipped because 0x651==0 && 0x556==0!).
        const uint32_t shadow_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00300000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0556u, 1u), 0x00000000u,
            header(0x0651u, 1u), 0x00000000u,
            header(0x0049u, 1u), 0x00000002u, // PASSTHROUGH
            header(0x0651u, 1u), 0x00000001u, // ALWAYS_RENDER (not tracked in shadow RAM)
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface RT0 RGBA -> executes!
            header(0x035Eu, 1u), 0x00000003u, // VertexCount = 3
            header(0x0586u, 1u), 0x00000004u, // DrawBegin (triangles)
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> executes!
            header(0x0049u, 1u), 0x00000003u, // REPLAY
            header(0x0651u, 1u), 0x00000001u, // replays saved 0 from shadow RAM!
            header(0x0049u, 1u), 0x00000001u, // TRACK_WITH_FILTER
            header(0x0200u, 2u), 0x00000000u, 0x00310000u,
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface RT0 RGBA -> must be SKIPPED!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> must also be SKIPPED!
        };
        fe2.ProcessPushbuffer(shadow_pb, sizeof(shadow_pb) / sizeof(shadow_pb[0]), 0x40000ull);
        fe2.EndFrame();
        const bool p1_cleared = (fe2.Passes().size() > 1u && fe2.Passes()[1].clear_on_load);
        if (fe2.Passes().empty() || !fe2.Passes()[0].clear_on_load || fe2.Passes()[0].rt_va != 0x300000ull ||
            p1_cleared || fe2.Draws().size() != 1u) {
            std::fprintf(stderr, "self-test FAIL: shadow RAM PASSTHROUGH/REPLAY failed (passes=%zu draws=%zu p1_clr=%d)\n",
                         fe2.Passes().size(), fe2.Draws().size(), p1_cleared ? 1 : 0);
            return 1;
        }
        // Test MME_DMA_READ_FIFOED (0x158) + op=7 inside an MME64 macro: reads 2 words from 0x200000,
        // emits 0x556 = (w0 ^ w1) != 0 ? 1 : 0 via XOR.
        uint32_t code[12]{};
        // i0: alu0 = ADD(LOAD0=param0, 0), out0_m = IMM0(5)=0x0158, out0_e = ALU0(1)
        gpu::Mme64Interpreter::EncodeInsn(code + 0, false, 0, 1, 28, 24, 0x0158u, 5, 1);
        // i1: alu0 = op 7 (EXTENDED)
        gpu::Mme64Interpreter::EncodeInsn(code + 3, false, 7, 24, 24, 24, 0, 0, 0);
        // i2 (end=true): alu0 = XOR(LOAD0=28, LOAD1=29) -> r2; out0_m = IMM0(5)=0x0556, out0_e = ALU0(1)
        gpu::Mme64Interpreter::EncodeInsn(code + 6, true, 15, 2, 28, 29, 0x0556u, 5, 1);
        // i3 (delay slot): NOP
        gpu::Mme64Interpreter::EncodeInsn(code + 9, false, 0, 24, 24, 24, 0, 0, 0);
        const uint32_t pos[1] = {0u};
        uint32_t be_code[12]{};
        for (uint32_t k = 0; k < 4u; ++k) {
            be_code[k * 3 + 0] = code[k * 3 + 2];
            be_code[k * 3 + 1] = code[k * 3 + 1];
            be_code[k * 3 + 2] = code[k * 3 + 0];
        }
        fe2.RestoreGraphicsMacros(be_code, 12u, pos, 1u);
        fe2.BeginFrame(1);
        const uint32_t dma_pb1[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00320000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0651u, 1u), 0x00000000u,
            header(0x0154u, 2u), 0x00000000u, 0x00200000u,
            header(0x0E00u, 1u), 0x00000002u, // macro 0: reads [1, 0] -> 1^0=1 -> 0x556=1!
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface -> executes!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> executes!
            // Release semaphore at 0x200000 = 0 so [0, 0] -> 0^0=0 -> 0x556=0!
            header(0x0004u, 4u), 0x00000000u, 0x00200000u, 0x00000000u, 0x00000002u,
            header(0x0E00u, 1u), 0x00000002u, // macro 0: reads [0, 0] -> 0^0=0 -> 0x556=0!
            header(0x0200u, 2u), 0x00000000u, 0x00330000u,
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface -> must be SKIPPED!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> must also be SKIPPED!
        };
        fe2.ProcessPushbuffer(dma_pb1, sizeof(dma_pb1) / sizeof(dma_pb1[0]), 0x50000ull);
        fe2.EndFrame();
        const bool dma_p1_cleared = (fe2.Passes().size() > 1u && fe2.Passes()[1].clear_on_load);
        if (fe2.Passes().empty() || !fe2.Passes()[0].clear_on_load || fe2.Passes()[0].rt_va != 0x320000ull ||
            dma_p1_cleared || fe2.Draws().size() != 1u) {
            std::fprintf(stderr, "self-test FAIL: MME_DMA_READ_FIFOED conditional clear failed (passes=%zu draws=%zu p1_clr=%d)\n",
                         fe2.Passes().size(), fe2.Draws().size(), dma_p1_cleared ? 1 : 0);
            return 1;
        }
    }

    // Repeated probes may cache a miss in the report table, but the CPU
    // mapping and mirrored region classification can change independently.
    {
        struct Memory {
            uint32_t words[2][4]{};
            unsigned bank = 0;
            bool mirror = false;
        } mem;
        auto parser = std::make_unique<gpu::Stage1FrontEnd>();
        parser->Init(nullptr, 256);
        parser->SetGpuVaMapper([](uint64_t addr, void* p) -> uint8_t* {
            auto& m = *static_cast<Memory*>(p);
            if (addr < 0x400000u || addr >= 0x400010u) return nullptr;
            return reinterpret_cast<uint8_t*>(m.words[m.bank]) + (addr - 0x400000u);
        }, &mem);
        parser->SetSemFirstPageCallback([](uint64_t addr, void* p) {
            return addr == 0x400008u && static_cast<Memory*>(p)->mirror;
        }, &mem);
        parser->BeginFrame(1);
        for (uint32_t ch = 0; ch < 3; ++ch) {
            parser->SelectChannel(1 + ch);
            const uint32_t wait[] = {header(4u, 4u), 0u, 0x400000u + 4 * ch, 7u, 0x1001u,
                                     header(4u, 4u), 0u, 0x420000u + 4 * ch, 13u, 2u};
            parser->ProcessPushbuffer(wait, std::size(wait), 0x800000u);
        }
        auto check = [&](unsigned pending) {
            for (int i = 0; i < 256; ++i) parser->ResumeParkedChannels();
            for (unsigned i = 0; i < 3; ++i) {
                parser->SelectChannel(1 + i);
                if (parser->CurrentChannelParked() != ((pending & (1u << i)) != 0u)) return false;
            }
            return parser->HasParkedChannels() == (pending != 0u);
        };
        if (!check(7u)) return 1;
        mem.words[0][1] = 7;
        if (!check(5u)) return 1;
        mem.words[1][0] = 7;
        mem.bank = 1;
        if (!check(4u)) return 1;
        parser->SelectChannel(4);
        const uint32_t report[] = {header(4u, 4u), 0u, 0x401008u, 7u, 2u};
        parser->ProcessPushbuffer(report, std::size(report), 0x800040u);
        if (!check(4u)) return 1;
        mem.mirror = true;
        if (!check(0u)) return 1;
        parser->EndFrame();
    }
    // 3. Cross-channel ACQUIRE_EQUAL must park even when the semaphore has never been GPU-released yet
    //    (guest RAM != want) AND must survive 1500+ unique query releases without sem_table_ eviction.
    {
        static uint8_t s_sync_mem[65536]{};
        std::memset(s_sync_mem, 0, sizeof(s_sync_mem));
        auto fe3_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe3 = *fe3_box;
        fe3.Init(nullptr, 256);
        fe3.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x400000ull && gva < 0x410000ull) return s_sync_mem + (gva - 0x400000ull);
            return nullptr;
        }, nullptr);
        fe3.BeginFrame(1);
        // Channel 2 arrives first and waits on 0x400000 == 0x42 (guest RAM is 0 -> must park!)
        fe3.SelectChannel(2);
        const uint32_t ch2_pb[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00400000u, 0x00000042u, 0x00001001u, // ACQUIRE_EQ
            header(0x0200u, 5u), 0x00000000u, 0x00520000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // Draw on 0x520000 (must run AFTER ch1's draw on 0x510000!)
        };
        fe3.ProcessPushbuffer(ch2_pb, sizeof(ch2_pb) / sizeof(ch2_pb[0]), 0x60000ull);
        if (!fe3.HasParkedChannels() || !fe3.Draws().empty()) {
            std::fprintf(stderr, "self-test FAIL: ch2 did not park on initial ACQUIRE_EQ (parked=%d draws=%zu)\n",
                         fe3.HasParkedChannels() ? 1 : 0, fe3.Draws().size());
            return 1;
        }
        // Channel 1 runs 1500 unique query releases (exceeding old kSemSlots/2=512), draws 0x510000, then releases 0x400000=0x42.
        fe3.SelectChannel(1);
        std::vector<uint32_t> ch1_pb;
        ch1_pb.reserve(1500 * 5 + 32);
        for (uint32_t q = 0; q < 1500u; ++q) {
            ch1_pb.push_back(header(0x06C0u, 4u));
            ch1_pb.push_back(0u);
            ch1_pb.push_back(0x00401000u + q * 16u);
            ch1_pb.push_back(0u);
            ch1_pb.push_back((21u << 23) | 2u); // op=2 rpt=21 (ZPASS_PIXEL_CNT64)
        }
        const uint32_t ch1_tail[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00510000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // Draw 0 on 0x510000
            header(0x06C0u, 4u), 0x00000000u, 0x00400000u, 0x00000042u, 0x1000F010u, // Release 0x400000 = 0x42
        };
        ch1_pb.insert(ch1_pb.end(), ch1_tail, ch1_tail + sizeof(ch1_tail) / sizeof(ch1_tail[0]));
        fe3.ProcessPushbuffer(ch1_pb.data(), ch1_pb.size(), 0x70000ull);
        fe3.EndFrame();
        if (fe3.Passes().size() != 2u || fe3.Passes()[0].rt_va != 0x510000ull ||
            fe3.Passes()[1].rt_va != 0x520000ull || fe3.Draws().size() != 2u) {
            std::fprintf(stderr, "self-test FAIL: ch1/ch2 ordering failed after 1500 queries (passes=%zu rt0=0x%llx rt1=0x%llx)\n",
                         fe3.Passes().size(),
                         fe3.Passes().empty() ? 0ull : static_cast<unsigned long long>(fe3.Passes()[0].rt_va),
                         fe3.Passes().size() < 2u ? 0ull : static_cast<unsigned long long>(fe3.Passes()[1].rt_va));
            return 1;
        }
    }

    // 4. A GPU copy emitted while passes_.back() is an empty un-cleared placeholder must run BEFORE
    //    subsequent draws that reuse that placeholder pass in place (no off-by-one into the next pass).
    {
        auto fe4_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe4 = *fe4_box;
        fe4.Init(nullptr, 256);
        fe4.BeginFrame(1);
        const uint32_t bp_pb[] = {
            // Pass 0: clear-only pass on 0x600000
            header(0x0200u, 5u), 0x00000000u, 0x00600000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0674u, 1u), 0x0000003Cu,
            // Change RT0 to 0x610000 -> opens empty un-cleared placeholder Pass 1
            header(0x0200u, 5u), 0x00000000u, 0x00610000u, 64u, 64u, 0x000000D5u,
            // Emit 1D DMA buffer copy (subch 4) BEFORE Pass 1's draws
            header(0x0100u, 4u, 4u), 0x00000000u, 0x00620000u, 0x00000000u, 0x00620100u,
            header(0x0106u, 1u, 4u), 64u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 7) | (1u << 8) | 2u, // LaunchDMA 1D non-pipelined pitch-to-pitch
            // Now draw into Pass 1 (0x610000)
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u,
        };
        static uint8_t s_bp_mem[4096]{};
        fe4.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x620000ull && gva < 0x621000ull) return s_bp_mem + (gva - 0x620000ull);
            return nullptr;
        }, nullptr);
        fe4.ProcessPushbuffer(bp_pb, sizeof(bp_pb) / sizeof(bp_pb[0]), 0x80000ull);
        fe4.EndFrame();
        if (fe4.Passes().size() != 2u || fe4.GpuCopies().empty() ||
            fe4.GpuCopies()[0].before_pass_index != 1u) {
            std::fprintf(stderr, "self-test FAIL: empty-placeholder before_pass_index wrong (passes=%zu copies=%zu bp=%u)\n",
                         fe4.Passes().size(), fe4.GpuCopies().size(),
                         fe4.GpuCopies().empty() ? 999u : fe4.GpuCopies()[0].before_pass_index);
            return 1;
        }
    }

    // 5. External CPU/display acquire (never GPU-released) on lower channel id (ch=8) must wake BEFORE
    //    higher channel id (ch=30) waiting on a GPU-released cross-channel semaphore, and must not stall
    //    ch=8 on subsequent frames once learned as external_unmet.
    {
        static uint8_t s_ext_mem[4096]{};
        std::memset(s_ext_mem, 0, sizeof(s_ext_mem));
        auto fe5_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe5 = *fe5_box;
        fe5.Init(nullptr, 256);
        fe5.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x700000ull && gva < 0x701000ull) return s_ext_mem + (gva - 0x700000ull);
            return nullptr;
        }, nullptr);
        // Frame 1: ch=30 arrives first waiting on GPU sem 0x700010 == 1; ch=8 arrives second waiting on external 0x700000 == 1.
        fe5.BeginFrame(1);
        fe5.SelectChannel(30);
        const uint32_t ch30_f1[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700010u, 0x00000001u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00720000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
        };
        fe5.ProcessPushbuffer(ch30_f1, sizeof(ch30_f1) / sizeof(ch30_f1[0]), 0x90000ull);
        fe5.SelectChannel(8);
        const uint32_t ch8_f1[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700000u, 0x00000001u, 0x00001001u, // external fence (RAM=0)
            header(0x0200u, 5u), 0x00000000u, 0x00710000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            header(0x06C0u, 4u), 0x00000000u, 0x00700010u, 0x00000001u, 0x1000F010u, // release ch=30
        };
        fe5.ProcessPushbuffer(ch8_f1, sizeof(ch8_f1) / sizeof(ch8_f1[0]), 0x91000ull);
        using Mode = gpu::Stage1FrontEnd::ResumeMode;
        fe5.ResumeParkedChannels(Mode::External);
        if (fe5.HasParkedChannels() || fe5.Stats().external_resumes != 1) {
            std::fprintf(stderr, "self-test FAIL: external release did not wake its dependent\n");
            return 1;
        }
        fe5.EndFrame();
        if (fe5.Passes().size() != 2u || fe5.Passes()[0].rt_va != 0x710000ull ||
            fe5.Passes()[1].rt_va != 0x720000ull) {
            std::fprintf(stderr, "self-test FAIL: external fence ch8/ch30 F1 ordering failed (passes=%zu rt0=0x%llx)\n",
                         fe5.Passes().size(),
                         fe5.Passes().empty() ? 0ull : static_cast<unsigned long long>(fe5.Passes()[0].rt_va));
            return 1;
        }
        // Frame 2: ch=8 must not park on learned external fence 0x700000, while ch=30 still waits for 0x700010 == 2.
        fe5.BeginFrame(2);
        fe5.SelectChannel(30);
        const uint32_t ch30_f2[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700010u, 0x00000002u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00720000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
        };
        fe5.ProcessPushbuffer(ch30_f2, sizeof(ch30_f2) / sizeof(ch30_f2[0]), 0x92000ull);
        fe5.ResumeParkedChannels(Mode::External);
        if (!fe5.HasParkedChannels() || !fe5.Passes().empty()) {
            std::fprintf(stderr, "self-test FAIL: idle interval bypassed a pending GPU release\n");
            return 1;
        }
        fe5.SelectChannel(8);
        const uint32_t ch8_f2[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700000u, 0x00000001u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00710000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            header(0x06C0u, 4u), 0x00000000u, 0x00700010u, 0x00000002u, 0x1000F010u,
        };
        fe5.ProcessPushbuffer(ch8_f2, sizeof(ch8_f2) / sizeof(ch8_f2[0]), 0x93000ull);
        if (fe5.HasParkedChannels() || fe5.Passes().size() != 2u ||
            fe5.Passes()[0].rt_va != 0x710000ull || fe5.Passes()[1].rt_va != 0x720000ull) {
            std::fprintf(stderr, "self-test FAIL: external fence ch8/ch30 F2 failed (parked=%d passes=%zu)\n",
                         fe5.HasParkedChannels() ? 1 : 0, fe5.Passes().size());
            return 1;
        }
        fe5.EndFrame();
        if (fe5.Stats().external_resumes || fe5.Stats().watchdog_resumes || fe5.Stats().seal_resumes) {
            std::fprintf(stderr, "self-test FAIL: matched release counted as forced\n");
            return 1;
        }
        for (uint32_t op : {4u, 8u}) {
            fe5.BeginFrame(op);
            fe5.SelectChannel(30);
            const uint32_t wait[] = {header(4u, 4u), 0u, 0x700010u, 4u, 0x1000u | op};
            const uint32_t tail[] = {header(6u, 1u), 0u};
            fe5.ProcessPushbuffer(wait, 5, 0x94000ull);
            fe5.ProcessPushbuffer(tail, 2, 0x95000ull);
            fe5.ResumeParkedChannels(Mode::External);
            if (!fe5.HasParkedChannels()) {
                std::fprintf(stderr, "self-test FAIL: split acquire bypassed op=%u\n", op);
                return 1;
            }
            if (op == 4u) fe5.ResumeParkedChannels(Mode::Watchdog);
            fe5.EndFrame();
            if (fe5.HasParkedChannels() || fe5.Stats().watchdog_resumes != (op == 4u) ||
                fe5.Stats().seal_resumes != (op == 8u) || fe5.Stats().external_resumes) {
                std::fprintf(stderr, "self-test FAIL: bounded drain accounting op=%u\n", op);
                return 1;
            }
        }
    }

    // 6. ClearSurface merging into an empty pass must pick up ZetaWidth/ZetaHeight written after RT0 Lo.
    {
        auto fe6_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe6 = *fe6_box;
        fe6.Init(nullptr, 256);
        fe6.BeginFrame(1);
        const uint32_t zdim_pb[] = {
            // Prior small depth pass: 256x144 at zeta 0x800000
            header(0x03F8u, 2u), 0x00000000u, 0x00800000u,
            header(0x048Au, 3u), 256u, 144u, 1u,
            header(0x0200u, 5u), 0x00000000u, 0x00810000u, 256u, 144u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            // Switch RT0 to 1920x1080 (opens empty placeholder with stale 256x144 zeta), then update ZetaWidth/Height, then ClearSurface(RGBA|Z).
            header(0x0200u, 5u), 0x00000000u, 0x00820000u, 1920u, 1080u, 0x000000E0u,
            header(0x03F8u, 2u), 0x00000000u, 0x00800000u,
            header(0x048Au, 3u), 1920u, 1080u, 1u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0674u, 1u), 0x0000003Du, // Clear RGBA + Z
        };
        fe6.ProcessPushbuffer(zdim_pb, sizeof(zdim_pb) / sizeof(zdim_pb[0]), 0x94000ull);
        fe6.EndFrame();
        if (fe6.Passes().size() < 2u || fe6.Passes()[1].zeta_width != 1920u ||
            fe6.Passes()[1].zeta_height != 1080u || !fe6.Passes()[1].clear_on_load ||
            !fe6.Passes()[1].clear_depth_on_load) {
            std::fprintf(stderr, "self-test FAIL: ClearSurface stale zeta dims (passes=%zu zw=%u zh=%u)\n",
                         fe6.Passes().size(),
                         fe6.Passes().size() < 2u ? 0u : fe6.Passes()[1].zeta_width,
                         fe6.Passes().size() < 2u ? 0u : fe6.Passes()[1].zeta_height);
            return 1;
        }
    }

    // 7. Stage 1 occlusion span partitioning (0x545/0x54C/0x6C3), shadow-RAM exclusion,
    //    and intra-frame MME_DMA_READ_FIFOED (0x158) occ_frame_table_ readback.
    {
        static uint8_t s_occ_mem[4096]{};
        std::memset(s_occ_mem, 0, sizeof(s_occ_mem));
        auto fe7_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe7 = *fe7_box;
        fe7.Init(nullptr, 256);
        fe7.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x900000ull && gva < 0x901000ull) return s_occ_mem + (gva - 0x900000ull);
            return nullptr;
        }, nullptr);
        // Macro 0: read 2 words from 0x154:0x155 via 0x158, write w0 to 0x556 (render_enable).
        uint32_t code[12]{};
        gpu::Mme64Interpreter::EncodeInsn(code + 0, false, 0, 1, 28, 24, 0x0158u, 5, 1);
        gpu::Mme64Interpreter::EncodeInsn(code + 3, false, 7, 24, 24, 24, 0, 0, 0);
        gpu::Mme64Interpreter::EncodeInsn(code + 6, true, 0, 2, 28, 24, 0x0556u, 5, 1); // ADD(LOAD0, 0) -> 0x556
        gpu::Mme64Interpreter::EncodeInsn(code + 9, false, 0, 24, 24, 24, 0, 0, 0);
        uint32_t be_code[12]{};
        for (uint32_t k = 0; k < 4u; ++k) {
            be_code[k * 3 + 0] = code[k * 3 + 2];
            be_code[k * 3 + 1] = code[k * 3 + 1];
            be_code[k * 3 + 2] = code[k * 3 + 0];
        }
        const uint32_t pos[1] = {0u};
        fe7.RestoreGraphicsMacros(be_code, 12u, pos, 1u);
        fe7.BeginFrame(1);
        const uint32_t occ_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00910000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0049u, 1u), 0x00000001u, // TRACK_WITH_FILTER (0x545/0x54C/0x6C3 excluded from shadow RAM)
            header(0x054Cu, 1u), 0x00000001u, // CLEAR_REPORT_VALUE (ZPASS)
            header(0x0545u, 1u), 0x00000001u, // SET_ZPASS_PIXEL_COUNT = 1
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 0
            header(0x0545u, 1u), 0x00000000u, // SET_ZPASS_PIXEL_COUNT = 0 -> closes span 0 [0,1)
            header(0x06C0u, 4u), 0x00000000u, 0x00900000u, 0x00000000u, (21u << 23) | 2u, // ZPASS_PIXEL_CNT64 -> 0x900000
            // Set report address 0x900010 while TRACKing, then switch to REPLAY (0x049=3):
            // 0x545/0x54C/0x6C3 are shadow-excluded so they must still execute cleanly under REPLAY!
            header(0x06C0u, 3u), 0x00000000u, 0x00900010u, 0x00000000u,
            header(0x0049u, 1u), 0x00000003u,
            header(0x054Cu, 1u), 0x00000001u,
            header(0x0545u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 1
            header(0x0545u, 1u), 0x00000000u, // closes span 1 [1,2)
            header(0x06C3u, 1u), (21u << 23) | 2u, // ZPASS_PIXEL_CNT64 -> 0x900010
            header(0x0049u, 1u), 0x00000001u,
            // Intra-frame MME_DMA_READ_FIFOED (0x158) from 0x900000 (RAM is still 0, occ_frame_table_ must yield 1!)
            header(0x0651u, 1u), 0x00000000u, // USE_RENDER_ENABLE
            header(0x0154u, 2u), 0x00000000u, 0x00900000u,
            header(0x0E00u, 1u), 0x00000001u, // macro 0 reads 0x900000 -> gets 1 from occ_frame_table_ -> 0x556=1!
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 2 executes!
        };
        fe7.ProcessPushbuffer(occ_pb, sizeof(occ_pb) / sizeof(occ_pb[0]), 0x95000ull);
        fe7.EndFrame();
        if (fe7.OccSpans().size() != 2u || fe7.OccQueries().size() != 2u ||
            fe7.OccSpans()[0].first_draw != 0u || fe7.OccSpans()[0].draw_count != 1u ||
            fe7.OccSpans()[1].first_draw != 1u || fe7.OccSpans()[1].draw_count != 1u ||
            fe7.OccQueries()[0].guest_va != 0x900000ull || fe7.OccQueries()[1].guest_va != 0x900010ull ||
            fe7.Draws().size() != 3u) {
            std::fprintf(stderr, "self-test FAIL: Stage1 occ spans/queries/intra-frame failed (spans=%zu qs=%zu draws=%zu)\n",
                         fe7.OccSpans().size(), fe7.OccQueries().size(), fe7.Draws().size());
            return 1;
        }
    }

    // 8. Partial-scissor ClearRectOp + GPU-timeline DmaBufferClear / DmaBufferCopy recording.
    {
        static uint8_t s_dma_mem[4096]{};
        std::memset(s_dma_mem, 0, sizeof(s_dma_mem));
        auto fe8_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe8 = *fe8_box;
        fe8.Init(nullptr, 256);
        fe8.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x950000ull && gva < 0x951000ull) return s_dma_mem + (gva - 0x950000ull);
            return nullptr;
        }, nullptr);
        fe8.BeginFrame(1);
        const uint32_t f_half = 0x3F000000u; // 0.5f
        const uint32_t f_one = 0x3F800000u;  // 1.0f
        const uint32_t clr_dma_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00960000u, 256u, 256u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            // Full clear to (0, 0, 0.5, 1)
            header(0x0360u, 4u), 0u, 0u, f_half, f_one,
            header(0x043Eu, 1u), 0u, // ClearControl: scissor off
            header(0x0674u, 1u), 0x0000003Cu,
            // Partial scissor [32..96, 48..112] clear to (0, 1, 0, 1) -> must append ClearRectOp!
            header(0x0380u, 3u), 1u, (96u << 16) | 32u, (112u << 16) | 48u,
            header(0x0360u, 4u), 0u, f_one, 0u, f_one,
            header(0x043Eu, 1u), 0x100u, // ClearControl: bit 8 = use_scissor
            header(0x0674u, 1u), 0x0000003Cu,
            // Subch 4 DmaBufferClear: fill 256 bytes at 0x950000 with 0xDEADBEEF
            header(0x01C0u, 3u, 4u), 0xDEADBEEFu, 0u, (3u << 16) | 4u, // remap CONST_A, comp_sz=4B, dst_x=CONST_A(4)
            header(0x0102u, 2u, 4u), 0x00000000u, 0x00950000u,
            header(0x0106u, 1u, 4u), 64u, // 64 * 4B = 256B
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 8) | 2u, // LaunchDMA remap + dst_pitch + non-pipelined
            // Subch 4 DmaBufferCopy: copy 256 bytes 0x950000 -> 0x950200
            header(0x0100u, 4u, 4u), 0x00000000u, 0x00950000u, 0x00000000u, 0x00950200u,
            header(0x0106u, 1u, 4u), 256u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 7) | (1u << 8) | 2u,
        };
        fe8.ProcessPushbuffer(clr_dma_pb, sizeof(clr_dma_pb) / sizeof(clr_dma_pb[0]), 0x96000ull);
        fe8.EndFrame();
        if (fe8.Passes().empty() || !fe8.Passes()[0].clear_on_load ||
            fe8.Passes()[0].clear_rect_count != 1u ||
            fe8.Passes()[0].clear_rects[0].x0 != 32u || fe8.Passes()[0].clear_rects[0].x1 != 96u ||
            fe8.Passes()[0].clear_rects[0].y0 != 48u || fe8.Passes()[0].clear_rects[0].y1 != 112u ||
            fe8.GpuCopies().size() != 2u ||
            fe8.GpuCopies()[0].kind != gpu::GpuCopyKind::DmaBufferClear ||
            fe8.GpuCopies()[0].clear_value != 0xDEADBEEFu ||
            fe8.GpuCopies()[0].copy_bytes != 256u ||
            fe8.GpuCopies()[1].kind != gpu::GpuCopyKind::DmaBufferCopy ||
            fe8.GpuCopies()[1].dst_va != 0x950200ull) {
            std::fprintf(stderr, "self-test FAIL: partial-scissor ClearRectOp / DmaBufferClear+Copy failed (cr=%u copies=%zu)\n",
                         fe8.Passes().empty() ? 0u : fe8.Passes()[0].clear_rect_count,
                         fe8.GpuCopies().size());
            return 1;
        }
    }

    // 9. Partial-scissor clear ordering: partial -> full clear must split into 2 passes so
    //    LOAD_OP_CLEAR runs AFTER vkCmdClearAttachments, and RT / Zeta / DMA transitions after
    //    an empty partial-clear pass must preserve its clear_rects on the original pass.
    {
        static uint8_t s_dma_mem9[4096]{};
        std::memset(s_dma_mem9, 0, sizeof(s_dma_mem9));
        auto fe9_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe9 = *fe9_box;
        fe9.Init(nullptr, 256);
        fe9.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x950000ull && gva < 0x951000ull) return s_dma_mem9 + (gva - 0x950000ull);
            return nullptr;
        }, nullptr);
        fe9.BeginFrame(1);
        const uint32_t f_one = 0x3F800000u;
        const uint32_t pb9[] = {
            // Bind 1280x720 RT_A = 0x970000
            header(0x0200u, 5u), 0x00000000u, 0x00970000u, 1280u, 720u, 0x000000CAu,
            header(0x0487u, 1u), 0x00000001u,
            // Partial scissor (0,0)-(640,360) clear to (0,0,0,0) -> Pass 0 (clear_rect_count=1, clear_on_load=false)
            header(0x0380u, 3u), 1u, (640u << 16) | 0u, (360u << 16) | 0u,
            header(0x0360u, 4u), 0u, 0u, 0u, 0u,
            header(0x043Eu, 1u), 0x101u, // ClearControl: respect_stencil_mask | use_scissor
            header(0x0674u, 1u), 0x0000003Cu,
            // Full scissor (0,0)-(1280,720) clear to (0,0,0,1) -> MUST start Pass 1 (not merge onto Pass 0!)
            header(0x0380u, 3u), 1u, (1280u << 16) | 0u, (720u << 16) | 0u,
            header(0x0360u, 4u), 0u, 0u, 0u, f_one,
            header(0x0674u, 1u), 0x0000003Cu,
            // Follow with another partial scissor on Pass 1, then switch RT to RT_B = 0x980000 -> MUST start Pass 2!
            header(0x0380u, 3u), 1u, (320u << 16) | 0u, (180u << 16) | 0u,
            header(0x0360u, 4u), f_one, 0u, 0u, f_one,
            header(0x0674u, 1u), 0x0000003Cu,
            header(0x0200u, 5u), 0x00000000u, 0x00980000u, 1280u, 720u, 0x000000CAu,
            // Partial scissor on RT_B (Pass 2, draw_count==0), then DMA clear -> before_pass_index MUST be 3 (after Pass 2)!
            header(0x0674u, 1u), 0x0000003Cu,
            header(0x01C0u, 3u, 4u), 0x12345678u, 0u, (3u << 16) | 4u,
            header(0x0102u, 2u, 4u), 0x00000000u, 0x00950000u,
            header(0x0106u, 1u, 4u), 16u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 8) | 2u,
            // Zeta switch after empty partial-clear pass -> MUST start Pass 3!
            header(0x03F8u, 2u), 0x00000000u, 0x00990000u,
        };
        fe9.ProcessPushbuffer(pb9, sizeof(pb9) / sizeof(pb9[0]), 0x97000ull);
        fe9.EndFrame();
        const auto& ps9 = fe9.Passes();
        if (ps9.size() < 4u ||
            ps9[0].rt_va != 0x970000ull || ps9[0].clear_on_load || ps9[0].clear_rect_count != 1u ||
            ps9[0].clear_rects[0].x1 != 640u || ps9[0].clear_rects[0].y1 != 360u ||
            ps9[1].rt_va != 0x970000ull || !ps9[1].clear_on_load || ps9[1].clear_color[3] != 1.0f ||
            ps9[1].clear_rect_count != 1u || ps9[1].clear_rects[0].x1 != 320u ||
            ps9[2].rt_va != 0x980000ull || ps9[2].clear_on_load || ps9[2].clear_rect_count != 1u ||
            ps9[3].clear_rect_count != 0u || ps9[3].zeta_va != 0x990000ull ||
            fe9.GpuCopies().size() != 1u || fe9.GpuCopies()[0].before_pass_index != 3u) {
            std::fprintf(stderr,
                         "self-test FAIL: partial-clear pass boundary ordering failed (passes=%zu copies=%zu bp=%u)\n",
                         ps9.size(), fe9.GpuCopies().size(),
                         fe9.GpuCopies().empty() ? 999u : fe9.GpuCopies()[0].before_pass_index);
            return 1;
        }
    }

    // Sub-test: Dual-mapped GMMU CPU-VA alias detection in IsRecentOrPassRt + rt_tile_info +
    // CopyBlockLinearToPitch remap src_bpp vs dst_bpp.
    {
        static uint8_t s_alias_mem[0x20000]{};
        std::memset(s_alias_mem, 0x11, 0x10000);         // stale RT RAM at cpu offset 0x0000..0xFFFF
        std::memset(s_alias_mem + 0x10000, 0x77, 0x10000); // sentinel staging RAM at cpu offset 0x10000..0x1FFFF
        constexpr uint64_t kCpuBase = 0x2000000ull;
        constexpr uint64_t kGpuAlias = 0x8120000000ull;
        constexpr uint64_t kStgVa = kCpuBase + 0x10000ull;
        auto fe10_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe10 = *fe10_box;
        fe10.Init(nullptr, 256u);
        fe10.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= kGpuAlias && gva < kGpuAlias + 0x10000ull) return s_alias_mem + (gva - kGpuAlias);
            if (gva >= kCpuBase && gva < kCpuBase + 0x20000ull) return s_alias_mem + (gva - kCpuBase);
            return nullptr;
        }, nullptr);
        fe10.BeginFrame(0);
        const uint32_t pb10[] = {
            header(0x0000u, 1u, 0u), 0xC797u, // Ampere3D (Switch 2 native GOB)
            header(0x0000u, 1u, 4u), 0xC7B5u, // CopyEngine
            // Render a 256x3 RGBA32F (0xC0) block-linear RT (tile_mode=0 -> bh=1) at kGpuAlias
            header(0x0200u, 9u, 0u), static_cast<uint32_t>(kGpuAlias >> 32), static_cast<uint32_t>(kGpuAlias),
            256u, 3u, 0xC0u, 0x00u, 1u, 0u, 0u,
            header(0x0487u, 1u, 0u), 1u,
            header(0x035Eu, 1u, 0u), 3u,
            header(0x0586u, 1u, 0u), 4u,
            header(0x0585u, 1u, 0u), 0u,
            // 1D !multi_line !remap DmaBufferCopy reading from 1:1 CPU alias kCpuBase -> kStgVa (4096 B).
            // Must recognize kCpuBase aliases RT kGpuAlias and skip CPU memcpy (preserving 0x77 sentinel).
            header(0x0100u, 7u, 4u), 0u, static_cast<uint32_t>(kCpuBase), 0u, static_cast<uint32_t>(kStgVa),
            0u, 0u, 4096u,
            header(0x00C0u, 1u, 4u), 0x182u, // src_pitch | dst_pitch | !multi_line | !remap
            // CopyBlockLinearToPitch with remap=1: src_num=1 (4B), dst_num=4 (16B), comp_sz=4 (bits 20..21=3).
            // gp.bpp MUST reflect src_bpp (4), not dst_bpp (16).
            header(0x01C2u, 1u, 4u), (0u << 0) | (0u << 4) | (0u << 8) | (0u << 12) | (3u << 16) | (0u << 20) | (3u << 24),
            header(0x0100u, 8u, 4u), static_cast<uint32_t>(kGpuAlias >> 32), static_cast<uint32_t>(kGpuAlias),
            0u, static_cast<uint32_t>(kStgVa), 0u, 256u * 16u, 256u, 3u,
            header(0x01CAu, 6u, 4u), 0u, 256u, 3u, 1u, 0u, 0u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 9) | (1u << 8) | 2u, // remap | multi_line | dst_pitch
        };
        fe10.ProcessPushbuffer(pb10, sizeof(pb10) / sizeof(pb10[0]), 0x98000ull);
        fe10.EndFrame();
        const bool tile_ok = !fe10.Passes().empty() &&
                             ((fe10.Passes()[0].rt_tile_info & 0x1Fu) == 0x08u); // bh_log2=0, valid=1, maxwell=0
        const bool alias_skip_ok = (fe10.GpuCopies().size() >= 2u &&
                                    fe10.GpuCopies()[0].kind == gpu::GpuCopyKind::DmaBufferCopy &&
                                    fe10.GpuCopies()[0].skip_cpu_copy == 1u &&
                                    s_alias_mem[0x10000] == 0x77u);
        const bool remap_bpp_ok = (fe10.GpuCopies().size() >= 2u &&
                                   fe10.GpuCopies()[1].kind == gpu::GpuCopyKind::DmaImageToBuffer &&
                                   fe10.GpuCopies()[1].bpp == 4u);
        if (!tile_ok || !alias_skip_ok || !remap_bpp_ok) {
            std::fprintf(stderr,
                         "self-test FAIL: dual-mapped alias/tile_info/remap_bpp failed (tile=0x%x skip=%d stg=0x%02x bpp=%u)\n",
                         fe10.Passes().empty() ? 0u : fe10.Passes()[0].rt_tile_info,
                         alias_skip_ok ? 1 : 0, s_alias_mem[0x10000],
                         fe10.GpuCopies().size() >= 2u ? fe10.GpuCopies()[1].bpp : 99u);
            return 1;
        }
    }

    // Test 11: Stage1FrontEnd::ParkWords partial-resume compaction & shrink regression test.
    {
        static std::vector<uint8_t> s_park_mem(0x40000u, 0u);
        std::memset(s_park_mem.data(), 0, s_park_mem.size());
        auto fe11_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe11 = *fe11_box;
        fe11.Init(nullptr, 256u);
        fe11.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            return (gva < s_park_mem.size()) ? (s_park_mem.data() + gva) : nullptr;
        }, nullptr);
        fe11.BeginFrame(0);
        constexpr uint32_t kSemOff = 0x1000u;
        constexpr uint32_t kBatches = 40u;
        std::vector<uint32_t> pb;
        pb.reserve(410u);
        for (uint32_t b = 1u; b <= kBatches; ++b) {
            pb.clear();
            pb.push_back(header(0x0010u, 4u, 0u));
            pb.push_back(0u);
            pb.push_back(kSemOff);
            pb.push_back(b);
            pb.push_back(3u);
            for (uint32_t n = 0; n < 200u; ++n) pb.push_back(header(0x0040u, 1u, 0u)), pb.push_back(n);
            fe11.ProcessPushbuffer(pb.data(), pb.size(), 0x20000ull + b * 0x1000ull);
            if (b >= 2u) {
                const uint32_t rel = b - 1u;
                std::memcpy(s_park_mem.data() + kSemOff, &rel, sizeof(rel));
                fe11.ResumeParkedChannels();
            }
        }
        const uint32_t rel_all = kBatches;
        std::memcpy(s_park_mem.data() + kSemOff, &rel_all, sizeof(rel_all));
        fe11.ResumeParkedChannels();
        fe11.EndFrame();
        if (fe11.HasParkedChannels()) {
            std::fprintf(stderr, "self-test FAIL: ParkWords partial-resume left channel parked\n");
            return 1;
        }
    }

    std::printf("self-test PASS: Stage1 semaphore parking, compaction, shadow RAM 0x049, DMA-FIFO 0x158, occ spans, partial clears & GPU DMA OK\n");
    return 0;
}

static void SetTier0Policy(uint32_t fast, uint32_t min_kib) {
    std::string err;
    (void)hot::GlobalHotConfig().StageTransaction(
        {{"pso_tier0_fast", std::to_string(fast)}, {"pso_tier0_min_kib", std::to_string(min_kib)}}, &err);
    (void)hot::GlobalHotConfig().CommitAtFrameBoundary(0ull);
}

bool TestEarlyPipelineBuilds(gpu::ParallelRecorder& rec, bool cache_control) {
    // Regression guard: concurrent RunParallelExact vs TryRunParallelForExact never hijacks workers.
    {
        struct StressCtx {
            std::atomic<uint64_t> sum{0};
            uint32_t magic = 0x5A5A1234u;
        };
        std::atomic<bool> stop_bg{false};
        std::atomic<uint32_t> bg_ok{1u};
        struct ThreadArg {
            gpu::ParallelRecorder* rec;
            std::atomic<bool>* stop;
            std::atomic<uint32_t>* ok;
        } targ{&rec, &stop_bg, &bg_ok};
        pthread_t th{};
        if (pthread_create(&th, nullptr, [](void* p) -> void* {
                auto* a = static_cast<ThreadArg*>(p);
                for (uint32_t iter = 0; iter < 300u && !a->stop->load(std::memory_order_relaxed); ++iter) {
                    StressCtx local{};
                    const uint32_t cnt = 64u + (iter & 31u);
                    const bool ran = a->rec->TryRunParallelForExact(
                        cnt, 4u,
                        [](uint32_t b, uint32_t e, uint32_t, void* u) {
                            auto* c = static_cast<StressCtx*>(u);
                            if (c->magic != 0x5A5A1234u) return;
                            c->sum.fetch_add(static_cast<uint64_t>(e - b), std::memory_order_relaxed);
                        },
                        &local);
                    if (ran && local.sum.load(std::memory_order_relaxed) != cnt) {
                        a->ok->store(0u, std::memory_order_relaxed);
                        break;
                    }
                    local.magic = 0u;
                }
                return nullptr;
            }, &targ) != 0) {
            return false;
        }
        for (uint32_t iter = 0; iter < 300u; ++iter) {
            StressCtx main_ctx{};
            const uint32_t cnt = 128u + (iter & 63u);
            rec.RunParallelExact(
                cnt, 4u,
                [](uint32_t b, uint32_t e, uint32_t, void* u) {
                    auto* c = static_cast<StressCtx*>(u);
                    if (c->magic != 0x5A5A1234u) return;
                    c->sum.fetch_add(static_cast<uint64_t>(e - b), std::memory_order_relaxed);
                },
                &main_ctx);
            if (main_ctx.sum.load(std::memory_order_relaxed) != cnt) {
                stop_bg.store(true, std::memory_order_relaxed);
                pthread_join(th, nullptr);
                return false;
            }
            main_ctx.magic = 0u;
        }
        stop_bg.store(true, std::memory_order_relaxed);
        pthread_join(th, nullptr);
        if (bg_ok.load(std::memory_order_relaxed) == 0u) return false;
    }

    auto& cache = rec.TestPipelineCache();
    rec.SetBgAsyncAcoEnabled(true);
    // Explicitly enable pso_tier0_fast for this unit test and restore the previous policy on exit.
    struct RestoreTier0Guard {
        uint32_t fast, min_kib;
        ~RestoreTier0Guard() { SetTier0Policy(fast, min_kib); }
    } restore_tier0_guard{HOT_PARAM(pso_tier0_fast), HOT_PARAM(pso_tier0_min_kib)};
    SetTier0Policy(1u, 0u);
    const auto& tier0_count = shader::GlobalPsoTelemetry().tier0_aco_n;
    const uint64_t t0_before = tier0_count.load(std::memory_order_relaxed);
    const uint64_t t1_before = shader::GlobalPsoTelemetry().tier1_upgrade_n.load(std::memory_order_relaxed);
    // Salt the float constant mantissa per run so driver disk caches (e.g. NVIDIA GLCache) cannot
    // turn this cold Tier-0 -> Tier-1 test into a warm hit on repeat runs.
    const uint32_t cold_salt = static_cast<uint32_t>((platform::NowNs() ^ (static_cast<uint64_t>(getpid()) << 16)) & 0x003FFFFFull);
    // Drive both a single worker and a batch larger than the early queue (kMaxBgAcoThreads * 4).
    // Also exercises Strategy 3 Tier-0 fast ACO -> Tier-1 background upgrade + safe epoch retirement.
    constexpr uint32_t kEarlyLimit = 16u; // kMaxBgAcoThreads (4) * 4
    enum class Tier0 { Unchecked, None, Used };
    const auto run_batch = [&](uint32_t n, uint64_t epoch, Tier0 expected,
                               bool mixed = false, bool early = true) -> bool {
        const uint64_t t0_start = tier0_count.load(std::memory_order_relaxed);
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < n; ++i) {
            shader::Switch2GraphicsSpirvPair pair{};
            pair.ok = true;
            pair.split_descriptor_sets = mixed;
            pair.frag_color_mask = 0xFu;
            pair.vs_spirv.assign(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
            pair.fs_spirv.assign(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
            for (auto& w : pair.vs_spirv) {
                if (w == 0xbf000000u) { w = 0xbf000000u | ((cold_salt + n * 32u + i) & 0x007FFFFFu); break; }
            }
            shader::DescriptorBindingSpec ubo{};
            ubo.count = 1u;
            ubo.stage_mask = 1u;
            pair.bindings.push_back(ubo);
            shader::PipelineCache::PendingAcoJob job{};
            shader::CompiledPipeline meta{};
            const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
            const uint64_t vs = 0x30000ull + n * 0x1000u + i * 0x100u;
            if (!cache.ReflectSwitch2Pipeline(vs, 0x20000ull, std::move(pair), nullptr, nullptr,
                    4u, 0u, fmt, 1u, 0u, 0xffffffffu, &fmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, true, &meta, &job)) return false;
            bool fresh = false;
            auto* cp = cache.PublishCompiledPipeline(std::move(meta), vs, 0u, 0x20000ull, true, &fresh);
            if (!cp || !fresh) return false;
            job.pipeline_id = cp->pipeline_id;
            ids.push_back(job.pipeline_id);
            cache.EnqueuePendingAco(std::move(job));
        }
        if (mixed) {
            // Place a cold compute module above the test floor and both graphics stages.
            shader::SpirvBuilder b;
            const uint32_t u32 = b.TypeInt(32, 0);
            const uint32_t constants = HOT_PARAM(pso_tier0_fast) == 0u ? 8192u : 192u;
            for (uint32_t i = 0; i < constants; ++i) b.ConstU32(u32, cold_salt + n * 256u + i);
            const uint32_t ret = b.TypeVoid();
            const uint32_t fn = b.BeginMain(ret, b.TypeFunction(ret));
            b.SetEntryPoint(shader::SpirvBuilder::ExecGLCompute, fn, "main", {});
            b.SetLocalSize(fn, 32, 1, 1);
            b.EndMain();
            shader::Switch2SpirvOutput cs{};
            cs.ok = true;
            cs.spirv = b.Finalize();
            const uint32_t wg[3]{32, 1, 1};
            const auto* meta = cache.ReflectAndEnqueueSwitch2Compute(0x50000ull + n * 0x100u, std::move(cs), wg);
            if (!meta || meta->pipeline) return false;
            ids.push_back(meta->pipeline_id);
        }
        if (early) rec.BeginPendingPipelineBuilds();
        if (rec.BgAcoPendingCount() != (early ? std::min<uint32_t>(ids.size(), kEarlyLimit) : 0u)) return false;
        for (uint32_t id : ids) if (rec.FindPipelineById(id)->pipeline) return false;
        rec.FinalizePendingPipelines();
        if (rec.BgAcoPendingCount() || cache.HasPendingAco()) return false;
        for (uint32_t id : ids) if (!rec.FindPipelineById(id)->pipeline) return false;
        // Every Tier-0 build finishes inside the join, so the count is settled here. Below the
        // floor a build is optimised from the start and has nothing left to upgrade.
        const bool used_tier0 = tier0_count.load(std::memory_order_relaxed) != t0_start;
        if (mixed) {
            for (uint32_t i = 0; i < n; ++i) if (rec.FindPipelineById(ids[i])->is_tier0) return false;
            if (used_tier0 && tier0_count.load(std::memory_order_relaxed) != t0_start + 1u) return false;
        }
        if (expected == Tier0::Used && !used_tier0) return false;
        if (expected == Tier0::None) {
            if (used_tier0) return false;
            for (uint32_t id : ids) if (rec.FindPipelineById(id)->is_tier0) return false;
        }
        // Give background Tier-1 upgrade workers a short window to promote Tier-0 -> Tier-1 and reap safely.
        for (int w = 0; w < 200; ++w) {
            rec.DrainCompletedBgAco();
            bool any_t0 = false;
            for (uint32_t id : ids) {
                if (rec.FindPipelineById(id)->is_tier0) { any_t0 = true; break; }
            }
            if (!any_t0) break;
            usleep(5000);
        }
        cache.AdvanceRetireEpoch(epoch);
        for (uint32_t id : ids) {
            const auto* fp = rec.FindPipelineById(id);
            if (!fp || !fp->pipeline || fp->is_tier0) return false;
        }
        return true;
    };
    for (uint32_t n : {1u, kEarlyLimit + 4u}) {
        if (!run_batch(n, 1000ull + n, Tier0::Unchecked)) return false;
    }
    const uint64_t t0_after = tier0_count.load(std::memory_order_relaxed);
    const uint64_t t1_after = shader::GlobalPsoTelemetry().tier1_upgrade_n.load(std::memory_order_relaxed);
    if (t0_after <= t0_before || t1_after <= t1_before) {
        std::fprintf(stderr, "vk-self-test FAIL: expected Tier-0 -> Tier-1 upgrades (t0=%llu t1=%llu)\n",
                     static_cast<unsigned long long>(t0_after - t0_before),
                     static_cast<unsigned long long>(t1_after - t1_before));
        return false;
    }
    // pso_tier0_min_kib: the largest stage of these builds is the 1,756 B vertex shader, so a
    // 2 KiB floor compiles them optimised once and a 1 KiB floor still starts them at Tier 0.
    static_assert(sizeof(gpu::kTestVertSpv) >= 1024u && sizeof(gpu::kTestVertSpv) < 2048u &&
                  sizeof(gpu::kTestFragSpv) < sizeof(gpu::kTestVertSpv));
    SetTier0Policy(1u, 2u);
    if (!run_batch(2u, 1102ull, Tier0::None)) {
        std::fprintf(stderr, "vk-self-test FAIL: build below pso_tier0_min_kib was not compiled optimised once\n");
        return false;
    }
    SetTier0Policy(1u, 1u);
    if (!run_batch(3u, 1103ull, Tier0::Used)) {
        std::fprintf(stderr, "vk-self-test FAIL: build at pso_tier0_min_kib did not start at Tier 0\n");
        return false;
    }
    SetTier0Policy(2u, 1u);
    const auto expected = cache_control && cache.DriverCache() ? Tier0::Used : Tier0::None;
    if (!run_batch(4u, 1104ull, expected, true, false) || !run_batch(5u, 1105ull, expected, true, true)) {
        std::fprintf(stderr, "vk-self-test FAIL: mixed compute and graphics publication or upgrade\n");
        return false;
    }
    SetTier0Policy(0u, 0u);
    if (!run_batch(6u, 1106ull, Tier0::None, true, false)) {
        std::fprintf(stderr, "vk-self-test FAIL: optimised compute and graphics join\n");
        return false;
    }
    return true;
}


} // namespace mariachii::replay_detail

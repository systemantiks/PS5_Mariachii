// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "stage1_inline_test_internal.h"

namespace mariachii::stage1_inline_test {

void RunStage1InlineMacroTests(DeviceBumpBuffer& ubo, Stage1FrontEnd* fe) {
    auto send = [&](std::initializer_list<uint32_t> words) {
        fe->ProcessPushbuffer(words.begin(), words.size());
    };
    auto draw = [&]() {
        send({packet(0x35e, 1), 3, packet(0x586, 1), 4, packet(0x585, 1), 0});
    };
    // Track B: MME64 MERGE folding, dead/duplicate pure write elision, compare-before-dirty,
    // shadow RAM coherency, cbuf bind/inline fast-path, and 30k-macro parse microbenchmark.
    {
        auto bfe = std::make_unique<Stage1FrontEnd>();
        bfe->Init(&ubo, 256u);
        bfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);

        auto pack_mme64 = [](std::vector<uint32_t>& bank, bool end,
                             uint32_t op0, uint32_t dst0, uint32_t xa0, uint32_t xb0, uint32_t imm0,
                             uint32_t op1, uint32_t dst1, uint32_t xa1, uint32_t xb1, uint32_t imm1,
                             uint32_t m0, uint32_t e0, uint32_t m1, uint32_t e1,
                             uint32_t pm = 0u, uint32_t pr = 0u) {
            using Wide = __uint128_t;
            auto alu = [](uint32_t op, uint32_t dst, uint32_t xa, uint32_t xb, uint32_t imm) -> Wide {
                return static_cast<Wide>(op & 31u) |
                       (static_cast<Wide>(dst & 31u) << 5) |
                       (static_cast<Wide>(xa & 31u) << 10) |
                       (static_cast<Wide>(xb & 31u) << 15) |
                       (static_cast<Wide>(imm & 0xFFFFu) << 20);
            };
            const Wide bits = (end ? Wide{1} : Wide{0}) |
                              (static_cast<Wide>(pm & 15u) << 1) |
                              (static_cast<Wide>(pr & 31u) << 5) |
                              (alu(op0, dst0, xa0, xb0, imm0) << 10) |
                              (alu(op1, dst1, xa1, xb1, imm1) << 46) |
                              (static_cast<Wide>(m0 & 7u) << 82) |
                              (static_cast<Wide>(e0 & 15u) << 85) |
                              (static_cast<Wide>(m1 & 7u) << 89) |
                              (static_cast<Wide>(e1 & 15u) << 92);
            bank.push_back(static_cast<uint32_t>(bits >> 64));
            bank.push_back(static_cast<uint32_t>(bits >> 32));
            bank.push_back(static_cast<uint32_t>(bits));
        };

        std::vector<uint32_t> mbank;
        std::array<uint32_t, 256> mpos{};
        mpos.fill(UINT32_MAX);

        // Slot 0: MERGE bitfield chain folding + dead & duplicate pure write elision -> 0x380..0x382 (scissor).
        //   r1 = MERGE(0x0230, Load0, src=0, w=4, dst=0)  [partial known bits]
        //   r2 = MERGE(r1, 0x5, src=0, w=4, dst=0)         [folds to constant 0x0235!]
        //   r6 = SLL(r2, 16)                               [folds to constant 0x02350000!]
        //   0x380 = 1 (dead: overwritten below), 0x381 = r6 (0x02350000)
        //   0x380 = 1 (live), 0x382 = Load1 (0x01000000)
        mpos[0] = 0u;
        const uint32_t merge_w4 = (0u << 10) | (4u << 5) | 0u;
        // 0: r3 = 0x0230, r4 = 5
        pack_mme64(mbank, false, 0u, 3u, 24u, 25u, 0x0230u, 0u, 4u, 24u, 25u, 5u, 0u, 0u, 0u, 0u);
        // 1: r1 = MERGE(r3, Load0, dst=0,w=4,src=0)
        pack_mme64(mbank, false, 16u, 1u, 3u, 28u, merge_w4, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        // 2: r2 = MERGE(r1, r4, dst=0,w=4,src=0) -> folds to 0x0235! ; r5 = 1
        pack_mme64(mbank, false, 16u, 2u, 1u, 4u, merge_w4, 0u, 5u, 24u, 25u, 1u, 0u, 0u, 0u, 0u);
        // 3: r6 = SLL(r2, 16) -> folds to 0x02350000!
        pack_mme64(mbank, false, 9u, 6u, 2u, 25u, 16u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        // 4: emit 0x380 (inc=1) = r5 (1) [dead: overwritten], emit 0x381 = r6 (0x02350000)
        pack_mme64(mbank, false, 0u, 24u, 5u, 24u, 0x1380u, 0u, 24u, 6u, 24u, 0u,
                   5u, 1u, 0u, 2u);
        // 5 (end): emit 0x380 = 1 (overwrites 0x380)
        pack_mme64(mbank, true, 0u, 24u, 24u, 25u, 0x0380u, 0u, 24u, 24u, 25u, 1u,
                   5u, 6u, 0u, 0u);
        // 6 (delay): emit 0x382 = Load0
        pack_mme64(mbank, false, 0u, 24u, 24u, 25u, 0x0382u, 0u, 24u, 28u, 24u, 0u,
                   5u, 3u, 0u, 0u);

        // Slot 1: Dynamic MERGE method write into 0x800 + (Load0 & 3) * 0x10 (non-dirty pure reg) + duplicate constant write to 0x380=1
        mpos[1] = static_cast<uint32_t>(mbank.size() / 3u);
        // 0: r1 = MERGE(0x800, Load0, dst=4,w=2,src=0) -> known_mask covers all bits except 4..5 -> pure range 0x800,0x810,0x820,0x830!
        pack_mme64(mbank, false, 0u, 1u, 24u, 25u, 0x0800u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        pack_mme64(mbank, false, 16u, 1u, 1u, 28u, (4u << 10) | (2u << 5) | 0u, 0u, 24u, 24u, 24u, 0u,
                   0u, 0u, 0u, 0u);
        // 2 (end): out0 method=A0(1), emit=L0(Load0); out1 method=I0(0x380), emit=I1(1)
        pack_mme64(mbank, true, 0u, 24u, 1u, 24u, 0x0380u, 0u, 24u, 24u, 25u, 1u,
                   1u, 3u, 5u, 6u);
        // 3 (delay): duplicate constant write 0x380 = 1 (elided by LinearPlan!)
        pack_mme64(mbank, false, 0u, 24u, 24u, 25u, 0x0380u, 0u, 24u, 24u, 25u, 1u,
                   5u, 6u, 0u, 0u);

        // Slot 2: Draw macro: 0x35D=Load0, 0x35E=Load1, 0x586=4 (Triangles), 0x585=0 (DrawEnd)
        mpos[2] = static_cast<uint32_t>(mbank.size() / 3u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 25u, 0x135Du, 0u, 24u, 24u, 24u, 0u,
                   5u, 3u, 0u, 4u);
        pack_mme64(mbank, true, 0u, 24u, 24u, 25u, 0x0586u, 0u, 24u, 24u, 25u, 4u,
                   5u, 6u, 0u, 0u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 25u, 0x0585u, 0u, 24u, 24u, 24u, 0u,
                   5u, 6u, 0u, 0u);

        // Slot 3: Pure leaf viewport macro (0x280..0x283 = 4 params)
        mpos[3] = static_cast<uint32_t>(mbank.size() / 3u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 25u, 0x1280u, 0u, 24u, 24u, 24u, 0u,
                   5u, 3u, 0u, 4u);
        pack_mme64(mbank, true, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u,
                   0u, 3u, 0u, 4u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

        // Slot 4: Inline cbuf upload macro (0x8E4 = Load0, Load1)
        mpos[4] = static_cast<uint32_t>(mbank.size() / 3u);
        pack_mme64(mbank, true, 0u, 24u, 24u, 25u, 0x08E4u, 0u, 24u, 24u, 24u, 0u,
                   5u, 3u, 0u, 4u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

        // Slot 5: Leaf-mode DWRITE + DREAD -> pure static 0x810 write (zero calls, ctx_reg check!)
        mpos[5] = static_cast<uint32_t>(mbank.size() / 3u);
        // 0: DWRITE data_ram_[5] = Load0
        pack_mme64(mbank, false, 31u, 24u, 25u, 28u, 5u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        // 1: r1 = DREAD data_ram_[5]
        pack_mme64(mbank, false, 30u, 1u, 25u, 24u, 5u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        // 2 (end): r2 = r1 + 1
        pack_mme64(mbank, true, 0u, 2u, 1u, 25u, 1u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
        // 3 (delay): emit 0x810 = r2
        pack_mme64(mbank, false, 0u, 24u, 2u, 24u, 0x0810u, 0u, 24u, 24u, 24u, 0u,
                   5u, 1u, 0u, 0u);

        // Slot 6: kAmpereDrawTopology macro: 0x65C = Load0
        mpos[6] = static_cast<uint32_t>(mbank.size() / 3u);
        pack_mme64(mbank, true, 0u, 24u, 24u, 25u, 0x065Cu, 0u, 24u, 24u, 24u, 0u,
                   5u, 3u, 0u, 0u);
        pack_mme64(mbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

        bfe->RestoreGraphicsMacros(mbank.data(), mbank.size(), mpos.data(), mpos.size());

        auto bsend = [&](std::initializer_list<uint32_t> words) {
            bfe->ProcessPushbuffer(words.begin(), words.size());
        };
        const uint32_t cb_bench = base + 0x1E000u;
        std::memset(guest.data() + (cb_bench - base), 0, 256u);
        bfe->BeginFrame();
        bfe->SelectChannel(0);
        bsend({
            packet(0x000u, 1u), 0xC797u,
            packet(0x200u, 5u), 0u, 0x650000u, 640u, 360u, 0xD5u,
            packet(0x487u, 1u), 1u,
            packet(0x65Cu, 1u), 4u,
            packet(0x8E0u, 4u), 256u, 0u, cb_bench, 0u,
            packet(0x904u, 1u), 1u,
            packet(0xE00u, 2u, 5u), 0xFu, 0x01000000u, // Slot 0: MERGE fold -> sc_w=0x235=565, sc_h=256
            packet(0xE02u, 2u, 5u), 2u, 0x11223344u,   // Slot 1: dynamic MERGE 0x820
            packet(0xE04u, 2u, 5u), 0u, 3u,            // Draw 0
            packet(0x487u, 1u), 1u,                    // flush trailing macro
        });
        CHECK(bfe->DrawResourcesList().size() == 1u);
        const DrawRenderState* st0 = bfe->DrawResourcesList()[0].state;
        const DrawCbufBlock* cb0 = bfe->DrawResourcesList()[0].cbufs;
        CHECK(st0 != nullptr && st0->has_scissor && st0->sc_w == 0x235u && st0->sc_h == 256u);

        // Re-emit identical scissor/viewport/cbuf-bind via MME64 AND ParseWords mode 1/3/4/5:
        // compare-before-dirty + EmitCbBind elision MUST reuse st0 and cb0!
        bsend({
            packet(0xE00u, 2u, 5u), 0x9u, 0x01000000u,         // Slot 0 again (0x02350000, 0x01000000)
            packet(0x380u, 3u, 1u), 1u, 0x02350000u, 0x01000000u, // mode 1 incr (3 words unchanged)
            packet(0x380u, 1u, 1u), 1u,                        // mode 1 n==1 unchanged
            packet(0x380u, 1u, 4u),                            // mode 4 inline unchanged
            packet(0x381u, 1u, 3u), 0x02350000u,               // mode 3 non-incr unchanged
            packet(0x381u, 2u, 5u), 0x02350000u, 0x01000000u,  // mode 5 incr-once unchanged
            packet(0x904u, 1u, 1u), 1u,                        // unchanged cbuf bind
            packet(0xE04u, 2u, 5u), 0u, 3u,                    // Draw 1
            packet(0x487u, 1u), 1u,
        });
        CHECK(bfe->DrawResourcesList().size() == 2u);
        CHECK(bfe->DrawResourcesList()[1].state == st0);
        CHECK(bfe->DrawResourcesList()[1].cbufs == cb0);

        // Change scissor via mode 1 and verify new DrawRenderState is emitted!
        bsend({
            packet(0x382u, 1u, 1u), 0x00800000u,
            packet(0xE04u, 2u, 5u), 0u, 3u,
            packet(0x487u, 1u), 1u,
        });
        CHECK(bfe->DrawResourcesList().size() == 3u);
        CHECK(bfe->DrawResourcesList()[2].state != st0);
        CHECK(bfe->DrawResourcesList()[2].state->sc_h == 128u);

        // Shadow RAM coherency test (PASSTHROUGH=2 -> write -> REPLAY=3 -> write):
        bsend({
            packet(0x049u, 1u), 2u,              // PASSTHROUGH: saves pre-existing 0x382 (0x00800000)
            packet(0x382u, 1u), 0x00400000u,     // updates regs_[0x382] = 0x00400000
            packet(0xE04u, 2u, 5u), 0u, 3u,      // Draw 3: sees sc_h=64
            packet(0x049u, 1u), 3u,              // REPLAY
            packet(0x382u, 1u), 0x00F00000u,     // ignored: replays saved 0x00800000 (sc_h=128)!
            packet(0xE04u, 2u, 5u), 0u, 3u,      // Draw 4: sees sc_h=128
            packet(0x049u, 1u), 1u,              // restore TRACK_WITH_FILTER
        });
        CHECK(bfe->DrawResourcesList().size() == 5u);
        CHECK(bfe->DrawResourcesList()[3].state->sc_h == 64u);
        CHECK(bfe->DrawResourcesList()[4].state->sc_h == 128u);

        // UploadInlineWords single-page fast-path verification
        bsend({
            packet(0x8E0u, 4u), 256u, 0u, cb_bench, 0u,
            packet(0x8E4u, 2u, 1u), 0x11111111u, 0x22222222u,
            packet(0x8E4u, 2u, 3u), 0x33333333u, 0x44444444u,
            packet(0xE04u, 2u, 5u), 0u, 3u,
            packet(0x487u, 1u), 1u,
        });
        CHECK(bfe->DrawResourcesList().size() == 6u);
        CHECK(snapshot(bfe->DrawResourcesList()[5], 0u, 0u, 0u) == 0x11111111u);
        CHECK(snapshot(bfe->DrawResourcesList()[5], 0u, 0u, 4u) == 0x22222222u);
        CHECK(snapshot(bfe->DrawResourcesList()[5], 0u, 0u, 8u) == 0x33333333u);
        CHECK(snapshot(bfe->DrawResourcesList()[5], 0u, 0u, 12u) == 0x44444444u);

        // Leaf-mode DWRITE + DREAD regression test (ctx_reg == RDI, zero calls)
        bsend({
            packet(0xE0Au, 1u, 5u), 0x12345000u,
            packet(0x487u, 1u), 1u,
        });
        {
            MframeStage1Snapshot snap;
            bfe->CaptureStateSnapshot(snap);
            CHECK(snap.channels[0].dram[5] == 0x12345000u);
            CHECK(snap.channels[0].regs[0x810u] == 0x12345001u);
        }

        // Shadow RAM coherency regression for dyn_pure_zero_dirty (0x800) & 0x65C (topo)
        // after !shadow_mode compilation in Slot 1 & Slot 6
        bsend({
            packet(0xE02u, 2u, 5u), 0u, 0xAAAAAAAAu, // 0x800 = 0xAAAAAAAA
            packet(0xE0Cu, 1u, 5u), 4u,              // 0x65C = 4 (TRIANGLES)
            packet(0x049u, 1u), 2u,                  // PASSTHROUGH
            packet(0xE02u, 2u, 5u), 0u, 0xBBBBBBBBu, // 0x800 saves 0xAAAAAAAA, writes 0xBBBBBBBB
            packet(0xE0Cu, 1u, 5u), 3u,              // 0x65C saves 4, writes 3 (LINE_STRIP)
            packet(0x049u, 1u), 3u,                  // REPLAY
            packet(0xE02u, 2u, 5u), 0u, 0xCCCCCCCCu, // must replay 0xAAAAAAAA!
            packet(0xE0Cu, 1u, 5u), 3u,              // must replay 4 -> topo=4!
            packet(0x35Eu, 1u), 9u,
            packet(0x585u, 1u), 0u,                  // draw under REPLAY
            packet(0x049u, 1u), 1u,                  // restore TRACK_WITH_FILTER
        });
        CHECK(bfe->Draws().size() == 7u);
        CHECK(bfe->Draws()[6].topology == 4u);
        CHECK(bfe->Draws()[6].vertex_count == 9u);
        {
            MframeStage1Snapshot snap;
            bfe->CaptureStateSnapshot(snap);
            CHECK(snap.channels[0].regs[0x800u] == 0xAAAAAAAAu);
            CHECK(snap.channels[0].regs[0x65Cu] == 4u);
            CHECK(snap.channels[0].regs[0x586u] == 4u);
        }
        bfe->EndFrame();

        // Direct Mme64Jit shadow_slots_ isolation & guard verification across all fast-paths
        {
            std::vector<uint32_t> jbank;
            std::array<uint32_t, 256> jpos{};
            jpos.fill(UINT32_MAX);
            // Slot 0: dyn_pure_zero_dirty 0x800 + (Load0 & 3)*0x10 = Load1
            jpos[0] = 0u;
            pack_mme64(jbank, false, 0u, 1u, 24u, 25u, 0x0800u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            pack_mme64(jbank, false, 16u, 1u, 1u, 28u, (4u << 10) | (2u << 5) | 0u, 0u, 24u, 24u, 24u, 0u,
                       0u, 0u, 0u, 0u);
            pack_mme64(jbank, true, 0u, 24u, 1u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 1u, 3u, 0u, 0u);
            pack_mme64(jbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            // Slots 1..6: single-method Load0 emits for 0x65C, 0x35E, 0x5F8, 0x09A, 0x09C, 0x904
            const uint32_t spec_m[6] = {0x065Cu, 0x035Eu, 0x05F8u, 0x009Au, 0x009Cu, 0x0904u};
            for (uint32_t s = 0; s < 6u; ++s) {
                jpos[1u + s] = static_cast<uint32_t>(jbank.size() / 3u);
                pack_mme64(jbank, true, 0u, 24u, 24u, 25u, spec_m[s], 0u, 24u, 24u, 24u, 0u,
                           5u, 3u, 0u, 0u);
                pack_mme64(jbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            }
            Mme64Interpreter jinterp;
            Mme64Jit jjit;
            CHECK(jjit.Init(2 * 1024 * 1024));
            std::array<uint8_t, 4096> jact{};
            std::array<uint8_t, 4096> jall_act{};
            std::array<uint16_t, 4096> jdirty{};
            std::array<uint32_t, 4096> jregs{};
            jall_act.fill(1u);
            for (uint32_t m : spec_m) jact[m] = 1u;
            jjit.SetFastActionTable(jact.data(), jact.size());
            jjit.SetFastDirtyTable(jdirty.data());
            jjit.SetEnableCbFastFns(true);
            jjit.SetTrustFastTables(true);
            jinterp.AttachJit(&jjit);
            CHECK(jinterp.LoadSharedMacroBank(jbank.data(), jbank.size(), jpos.data(), jpos.size()) == 7u);
            const uint32_t expect_m[7] = {0x0800u, 0x065Cu, 0x035Eu, 0x05F8u, 0x009Au, 0x009Cu, 0x0904u};
            struct ShadowProbeUser {
                uint32_t calls = 0u;
                uint32_t last_m = 0u;
                uint32_t last_v = 0u;
            };
            for (uint32_t s = 0; s < 7u; ++s) {
                Mme64JitFn fn_norm = jjit.GetSlot(s);
                Mme64JitFn fn_shad = jjit.GetOrCompileShadowSlot(s, jinterp.SharedCode(),
                                                                 jinterp.SharedCodeSize(), jinterp.SlotStartPc(s));
                CHECK(fn_norm != nullptr && fn_shad != nullptr);
                CHECK(fn_shad != fn_norm);
                ShadowProbeUser u{};
                const uint32_t p[2] = {0u, 0x5A5A5A5Au};
                Mme64JitCtx ctx{};
                ctx.params = p;
                ctx.param_count = 2u;
                ctx.step_budget = 4096;
                ctx.fast_regs = jregs.data();
                ctx.fast_reg_count = jregs.size();
                ctx.fast_action = jall_act.data();
                ctx.fast_dirty = jdirty.data();
                ctx.shadow_ram_mode_plus1 = 4u; // REPLAY
                ctx.user = &u;
                ctx.emit_fn = [](uint32_t m, uint32_t v, void* ptr) {
                    auto* pu = static_cast<ShadowProbeUser*>(ptr);
                    ++pu->calls;
                    pu->last_m = m;
                    pu->last_v = v;
                };
                ctx.emit_cb_bind_fn = [](uint32_t, uint32_t, void*) {};
                fn_shad(&ctx, p, 2u);
                CHECK(u.calls == 1u && u.last_m == expect_m[s]);
            }

            // Verify bit-1-zero 0x049 + SLL+ADD 0x904+(Load1&7)*8 doesn't poison written_blk_mask_
            jbank.clear();
            jpos.fill(UINT32_MAX);
            jpos[0] = 0u;
            // 0: r1 = AND(Load0, 1)
            pack_mme64(jbank, false, 12u, 1u, 28u, 25u, 1u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            // 1: r2 = AND(Load1, 7)
            pack_mme64(jbank, false, 12u, 2u, 29u, 25u, 7u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            // 2: r2 = SLL(r2, 3), r3 = ADD(r2, 0)
            pack_mme64(jbank, false, 9u, 2u, 2u, 25u, 3u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            // 3 (end): out0: method=I0(0x049), emit=A1(r1)
            pack_mme64(jbank, true, 0u, 24u, 24u, 24u, 0x0049u, 0u, 24u, 1u, 24u, 0u, 5u, 2u, 0u, 0u);
            // 4 (delay): A0 = r2 + 0x0904; out0: method=A0, emit=I1(0x11)
            pack_mme64(jbank, false, 0u, 3u, 2u, 25u, 0x0904u, 0u, 24u, 24u, 25u, 0x11u,
                       1u, 6u, 0u, 0u);
            CHECK(jinterp.LoadSharedMacroBank(jbank.data(), jbank.size(), jpos.data(), jpos.size()) == 1u);
            CHECK(jjit.SlotWrittenBlkMask(0u) != ~0ull);
        }

        // Verify split-header [mode 5 + mode 3], mode 1 Incr (n=2), and mode 3 NonIncr macro fast paths
        bfe->BeginFrame();
        bsend({
            packet(0xE00u, 2u, 1u), 0xFu, 0x01000000u,              // mode 1 Incr 2 words
            packet(0xE02u, 2u, 3u), 0u, 0x77778888u,                // mode 3 NonIncr 2 words
            packet(0xE04u, 1u, 5u), 0u, packet(0xE05u, 1u, 3u), 5u, // split-header draw (vcnt=5)
            packet(0x487u, 1u), 1u,
        });
        CHECK(bfe->Stats().macro_calls == 3u);
        CHECK(bfe->Draws().size() == 1u);
        CHECK(bfe->Draws()[0].vertex_count == 5u);
        {
            MframeStage1Snapshot snap;
            bfe->CaptureStateSnapshot(snap);
            CHECK(snap.channels[0].regs[0x800u] == 0x77778888u);
        }
        bfe->EndFrame();

        // A run of complete macros must yield at the progress boundary, then
        // leave the split draw for its continuation, even across entries.
        for (bool split : {false, true}) {
            bfe->BeginFrame();
            std::vector<uint32_t> run;
            for (unsigned i = 0; i < 700; ++i) {
                run.insert(run.end(), {packet(0xE00u, 2u, 5u), i & 15u, 0x01000000u});
            }
            run.insert(run.end(), {packet(0xE04u, 1u, 5u), 0u,
                                   packet(0xE05u, 1u, 3u), 9u, packet(0x487u, 1u), 1u});
            const uint32_t lengths[] = {static_cast<uint32_t>(run.size()) - (split ? 4u : 0u), 4u};
            const uint64_t gvas[] = {0x410000ull, 0x420000ull};
            std::atomic<bool> pending{true};
            struct Probe { Stage1FrontEnd* fe; uint32_t at; } probe{bfe.get(), 0u};
            Stage1FrontEnd::Progress progress{pending, [](void* p) {
                auto& probe = *static_cast<Probe*>(p);
                probe.at = probe.fe->Stats().macro_calls;
            }, &probe};
            bfe->ProcessSubmissionEntries(run.data(), run.size(), lengths, gvas, 2u, split ? 2u : 1u, &progress);
            CHECK(probe.at == 683u);
            CHECK(bfe->Stats().macro_calls == 701u);
            CHECK(bfe->Draws().size() == 1u && bfe->Draws()[0].vertex_count == 9u);
            bfe->EndFrame();
        }

        // 30,000-macro Stage-1 parse microbenchmark (3,000 draws across 30 passes, 10 macros/draw)
        std::vector<uint32_t> pb30k;
        std::vector<uint32_t> len30k;
        pb30k.reserve(3000u * 34u);
        len30k.reserve(3000u);
        const uint32_t vp_words[4] = {0x44200000u, 0x43B40000u, 0x3F000000u, 0x44200000u};
        for (uint32_t d = 0u; d < 3000u; ++d) {
            const size_t entry_start = pb30k.size();
            if ((d % 100u) == 0u) {
                pb30k.push_back(packet(0x200u, 5u));
                pb30k.push_back(0u);
                pb30k.push_back(0x660000u + (d / 100u) * 0x10000u);
                pb30k.push_back(1280u);
                pb30k.push_back(720u);
                pb30k.push_back(0xD5u);
            }
            // 10 macro calls per draw (30,000 macros total)
            for (uint32_t k = 0u; k < 3u; ++k) {
                pb30k.push_back(packet(0xE06u, 4u, 5u)); // Slot 3: leaf viewport write (unchanged!)
                pb30k.push_back(vp_words[0]);
                pb30k.push_back(vp_words[1]);
                pb30k.push_back(vp_words[2]);
                pb30k.push_back(vp_words[3]);
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                pb30k.push_back(packet(0xE00u, 2u, 5u)); // Slot 0: MERGE scissor macro
                pb30k.push_back(k);
                pb30k.push_back(0x01000000u);
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                pb30k.push_back(packet(0xE08u, 2u, 5u)); // Slot 4: inline cbuf 0x8E4
                pb30k.push_back(0xAAAA0000u | d);
                pb30k.push_back(0xBBBB0000u | k);
            }
            pb30k.push_back(packet(0xE04u, 2u, 5u));     // Slot 2: Ampere draw macro
            pb30k.push_back(0u);
            pb30k.push_back(3u);
            if (d + 1u == 3000u) {
                pb30k.push_back(packet(0x487u, 1u));
                pb30k.push_back(1u);
            }
            len30k.push_back(static_cast<uint32_t>(pb30k.size() - entry_start));
        }

        // Warmup + timed 30k-macro run
        for (int run = 0; run < 2; ++run) {
            bfe->BeginFrame();
            const uint32_t reset_cb[] = {packet(0x8E0u, 4u), 256u, 0u, cb_bench, 0u};
            bfe->ProcessPushbuffer(reset_cb, std::size(reset_cb));
            const auto t0 = std::chrono::steady_clock::now();
            bfe->ProcessSubmissionEntries(pb30k.data(), pb30k.size(), len30k.data(), nullptr, 0u, len30k.size());
            const auto t1 = std::chrono::steady_clock::now();
            bfe->EndFrame();
            CHECK(bfe->Stats().macro_calls == 30000u);
            CHECK(bfe->Draws().size() == 3000u);
            CHECK(bfe->Passes().size() == 30u);
            if (run == 1) {
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("Stage 1 30k-macro microbench: %.3f ms (%u macros, %zu draws, %zu passes)\n",
                            ms, bfe->Stats().macro_calls, bfe->Draws().size(), bfe->Passes().size());
            }
        }

        // Track B2: Non-linear MME64 JIT (LOOP + SLL+ADD dynamic cbuf bind, counted-loop 0x8E4 bulk burst,
        // and Lazy 3D/2D Channel Ownership across 8 interleaved channels + OnSubmitBoundary cbuf preservation).
        {
            std::vector<uint32_t> nbank;
            std::array<uint32_t, 256> npos{};
            npos.fill(UINT32_MAX);

            // Slot 0: Non-linear LOOP(Load0) counted-loop bulk 0x8E4 inline cbuf upload!
            // 0: ALU0 = LOOP(xa=Load0(28), imm0=2 -> skip to step 2); out0: method=I1(m0=6, imm1=0x08E4, inc=0)
            // 1: ALU0 = ADD(Load0, 0); out0: emit=Load0 (e0=3)
            // 2 (end): NOP
            // 3 (delay): NOP
            npos[0] = 0u;
            pack_mme64(nbank, false, 23u, 24u, 28u, 24u, 2u, 0u, 24u, 24u, 24u, 0x08E4u, 6u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 24u, 28u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 3u, 0u, 0u);
            pack_mme64(nbank, true, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

            // Slot 1: Non-linear BEQ branch + SLL/ADD dynamic cbuf bind (0x904 + (Load1 & 7) * 8)
            // 0: r1 = AND(Load0, 1); r2 = AND(Load1, 7)
            // 1: ALU0 = BEQ(r1, 0, off=+2, eq=0x8000) -> skip to step 3 if r1==0; r2 = SLL(r2, 3)
            // 2: ALU0 = ADD(r2, 0x0904); out0: method=A0, emit=I1(0x11 -> slot 1 enable)
            // 3 (end): NOP
            // 4 (delay): NOP
            npos[1] = static_cast<uint32_t>(nbank.size() / 3u);
            pack_mme64(nbank, false, 12u, 1u, 28u, 25u, 1u, 12u, 2u, 29u, 25u, 7u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 29u, 24u, 1u, 24u, 0x8002u, 9u, 2u, 2u, 25u, 3u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 3u, 2u, 25u, 0x0904u, 0u, 24u, 24u, 25u, 0x11u, 1u, 6u, 0u, 0u);
            pack_mme64(nbank, true, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

            // Slot 2: Pure leaf write to 0x800 (unchanged vs changed + PASSTHROUGH/REPLAY coherency)
            npos[2] = static_cast<uint32_t>(nbank.size() / 3u);
            pack_mme64(nbank, true, 0u, 24u, 24u, 24u, 0x0800u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

            // Slot 3: direct_branch STOP (0x1000) with inert ALU1 PAIR immediate (0xe02 step [42] pattern)
            // 0: r1 = Load0
            // 1: ALU0 = BLT(r1, PAIR(8), off=-4096 [STOP if !(r1 < 8)]), ALU1 = ADD(r24, ZERO, ZERO, 8)
            // 2 (end): emit 0x800 = r1
            // 3 (delay): NOP
            npos[3] = static_cast<uint32_t>(nbank.size() / 3u);
            pack_mme64(nbank, false, 0u, 1u, 28u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, false, 25u, 24u, 1u, 26u, 0x1000u, 0u, 24u, 24u, 24u, 8u, 0u, 0u, 0u, 0u);
            pack_mme64(nbank, true, 0u, 24u, 1u, 24u, 0x0800u, 0u, 24u, 24u, 24u, 0u, 5u, 1u, 0u, 0u);
            pack_mme64(nbank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);

            auto bfe2 = std::make_unique<Stage1FrontEnd>();
            bfe2->Init(&ubo, 256u);
            bfe2->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
                return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
            }, nullptr);
            bfe2->RestoreGraphicsMacros(nbank.data(), nbank.size(), npos.data(), npos.size());

            const uint64_t bulk_cb_va = base + 0x18000u;
            std::memset(guest.data() + (bulk_cb_va - base), 0, 256u);

            bfe2->BeginFrame();
            bfe2->SelectChannel(0);
            const std::vector<uint32_t> pb_ch0_run = {
                packet(0x000u, 1u, 1u), 0xC797u,
                packet(0x200u, 5u, 1u), 0u, 0x660000u, 1280u, 720u, 0xD5u,
                packet(0x8E0u, 4u, 1u), 256u, static_cast<uint32_t>(bulk_cb_va >> 32), static_cast<uint32_t>(bulk_cb_va), 0u,
                packet(0xE00u, 5u, 5u), 4u, 0x10101010u, 0x20202020u, 0x30303030u, 0x40404040u,
                packet(0xE02u, 2u, 5u), 1u, 2u,
                packet(0xE04u, 1u, 5u), 0xCAFEBABEu,
                packet(0xE06u, 1u, 5u), 9u, // !(9 < 8) -> direct_branch STOP! 0x800 stays 0xCAFEBABE
                packet(0x35Eu, 1u, 1u), 3u,
                packet(0x586u, 1u, 1u), 4u,
                packet(0x585u, 1u, 1u), 0u,
            };
            bfe2->ProcessPushbuffer(pb_ch0_run.data(), pb_ch0_run.size());
            uint32_t bulk_out[4]{};
            std::memcpy(bulk_out, guest.data() + (bulk_cb_va - base), sizeof(bulk_out));
            CHECK(bulk_out[0] == 0x10101010u && bulk_out[1] == 0x20202020u &&
                  bulk_out[2] == 0x30303030u && bulk_out[3] == 0x40404040u);
            CHECK(bfe2->BoundCbufVa(3u, 1u) == bulk_cb_va); // 0x914 -> TE stage 3, slot 1 bound via non-linear SLL+ADD!

            // Interleave 7 other channels (Compute/DMA/Puller/2D) and return to Channel 0 with OnSubmitBoundary()
            for (int c = 1; c <= 7; ++c) {
                bfe2->SelectChannel(c);
                bfe2->OnSubmitBoundary();
                if (c == 1) {
                    const uint32_t cmp_pb[] = {packet(0x000u, 1u, 1u) | (1u << 13), 0xC6C0u};
                    bfe2->ProcessPushbuffer(cmp_pb, std::size(cmp_pb));
                } else if (c == 3) {
                    const uint32_t twod_pb[] = {
                        packet(0x000u, 1u, 1u) | (3u << 13), 0x902Du,
                        packet(0x080u, 1u, 1u) | (3u << 13), 0x55AAu,
                    };
                    bfe2->ProcessPushbuffer(twod_pb, std::size(twod_pb));
                } else {
                    const uint32_t sem_pb[] = {packet(0x004u, 2u, 1u), 0u, static_cast<uint32_t>(base + 0x100u)};
                    bfe2->ProcessPushbuffer(sem_pb, std::size(sem_pb));
                }
            }
            // Return to Channel 0: non-inline cbuf block & 3D state MUST remain intact!
            bfe2->SelectChannel(0);
            bfe2->OnSubmitBoundary();
            const std::vector<uint32_t> pb_ch0_after = {
                packet(0xE02u, 2u, 5u), 0u, 4u, // Branch SKIPPED path (r1 == 0 -> BEQ taken)
                packet(0x35Eu, 1u, 1u), 3u,
                packet(0x586u, 1u, 1u), 4u,
                packet(0x585u, 1u, 1u), 0u,
            };
            bfe2->ProcessPushbuffer(pb_ch0_after.data(), pb_ch0_after.size());
            // Verify Channel 0 kept 0x800 == 0xCAFEBABE, Channel 3 kept 2D reg[0x80] == 0x55AA,
            // and Second 3D Channel (Channel 4) gets isolated 3D state on Swap3dOwner!
            {
                MframeStage1Snapshot snap2;
                bfe2->CaptureStateSnapshot(snap2);
                CHECK(snap2.channels[0].regs[0x800u] == 0xCAFEBABEu);
                CHECK(snap2.channels[3].fermi2d_regs[0x80u] == 0x55AAu);
            }
            bfe2->SelectChannel(4);
            const std::vector<uint32_t> pb_ch4 = {
                packet(0x000u, 1u, 1u), 0xC797u,
                packet(0xE04u, 1u, 5u), 0x12345678u,
                packet(0x487u, 1u, 1u), 1u,
            };
            bfe2->ProcessPushbuffer(pb_ch4.data(), pb_ch4.size());
            {
                MframeStage1Snapshot snap3;
                bfe2->CaptureStateSnapshot(snap3);
                CHECK(snap3.channels[0].regs[0x800u] == 0xCAFEBABEu);
                CHECK(snap3.channels[4].regs[0x800u] == 0x12345678u);
                // Round-trip RestoreStateSnapshot
                bfe2->RestoreStateSnapshot(snap3);
                MframeStage1Snapshot snap4;
                bfe2->CaptureStateSnapshot(snap4);
                CHECK(snap4.channels[0].regs[0x800u] == 0xCAFEBABEu);
                CHECK(snap4.channels[4].regs[0x800u] == 0x12345678u);
                CHECK(snap4.channels[3].fermi2d_regs[0x80u] == 0x55AAu);
            }
            bfe2->SelectChannel(0);
            const uint32_t flush_pb[] = {packet(0xE06u, 1u, 5u), 5u, packet(0x487u, 1u), 1u};
            bfe2->ProcessPushbuffer(flush_pb, std::size(flush_pb));
            {
                MframeStage1Snapshot snap5;
                bfe2->CaptureStateSnapshot(snap5);
                CHECK(snap5.channels[0].regs[0x800u] == 5u);
            }
            CHECK(bfe2->Draws().size() == 2u);
            bfe2->EndFrame();

            // Regression: P3 (TTUU) ALU-only predication must NOT force cursor=true on static compute QMD
            // methods (0xC7..0x107 0xe76 pattern), and dirtied-slot cbuf_tpl_cache_ must re-snapshot cleanly!
            {
                std::vector<uint32_t> p3bank;
                std::array<uint32_t, 256> p3pos{};
                p3pos.fill(UINT32_MAX);
                p3pos[0] = 0u;
                // 0: r3 = DREAD(0x2C); NOP
                // 1: m = 0xC7, inc = 1, emit Load0 (writes 0xC7)
                // 2: P3(r3, TTUU): ALU0 r2=0 (predicated!), ALU1 NOP | O0 emit Load0 (0xC8), O1 emit Load1 (0xC9) (UNPREDICATED!)
                // 3 (end): emit Load0 (0xCA)
                // 4 (delay): emit 0x107 (inline QMD style direct pure check: emit 0xCB)
                pack_mme64(p3bank, false, 30u, 3u, 25u, 24u, 0x2Cu, 0u, 24u, 24u, 24u, 0u, 0u, 0u, 0u, 0u);
                pack_mme64(p3bank, false, 0u, 24u, 24u, 24u, 0x10C7u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
                pack_mme64(p3bank, false, 0u, 2u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 3u, 0u, 4u, 3u, 3u);
                pack_mme64(p3bank, true, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 3u, 0u, 0u);
                pack_mme64(p3bank, false, 0u, 24u, 24u, 24u, 0u, 0u, 24u, 24u, 24u, 0u, 0u, 3u, 0u, 0u);

                auto cfe = std::make_unique<Stage1FrontEnd>();
                cfe->Init(&ubo, 256u);
                cfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
                    return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
                }, nullptr);
                cfe->BeginFrame();
                cfe->SelectChannel(1);
                // Upload custom compute MME64 bank via MMIO 0x45..0x48 and launch 0xE00
                std::vector<uint32_t> cpb = {packet(0x000u, 1u, 1u) | (1u << 13), 0xC6C0u,
                                             packet(0x045u, 1u, 1u) | (1u << 13), 0u,
                                             packet(0x046u, static_cast<uint32_t>(p3bank.size()), 3u) | (1u << 13)};
                cpb.insert(cpb.end(), p3bank.begin(), p3bank.end());
                cpb.push_back(packet(0x047u, 1u, 1u) | (1u << 13)); cpb.push_back(0u);
                cpb.push_back(packet(0x048u, 1u, 1u) | (1u << 13)); cpb.push_back(0u);
                cpb.push_back(packet(0xE00u, 5u, 5u) | (1u << 13));
                cpb.push_back(0xA1u); cpb.push_back(0xB2u); cpb.push_back(0xC3u); cpb.push_back(0xD4u); cpb.push_back(0xE5u);
                cpb.push_back(packet(0x004u, 2u, 1u)); cpb.push_back(0u); cpb.push_back(static_cast<uint32_t>(base + 0x100u));
                cfe->ProcessPushbuffer(cpb.data(), cpb.size());
                MframeStage1Snapshot csnap;
                cfe->CaptureStateSnapshot(csnap);
                CHECK(csnap.channels[1].compute_regs[0xC7u] == 0xA1u &&
                      csnap.channels[1].compute_regs[0xC8u] == 0xB2u &&
                      csnap.channels[1].compute_regs[0xC9u] == 0xC3u &&
                      csnap.channels[1].compute_regs[0xCAu] == 0xD4u &&
                      csnap.channels[1].compute_regs[0xCBu] == 0xE5u);
                cfe->EndFrame();

                // Dirtied-slot cbuf_tpl_cache_ reuse test across alternating shaders
                cfe->BeginFrame();
                cfe->SelectChannel(0);
                const uint64_t vs_a = 0x1000000ull, fs_a = 0x1010000ull;
                const uint64_t vs_b = 0x1020000ull, fs_b = 0x1030000ull;
                const uint64_t cb_dVA = base + 0x18100u;
                const uint32_t init_cbw = 0x77770001u, upd_cbw = 0x77770099u;
                std::memcpy(guest.data() + (cb_dVA - base), &init_cbw, 4u);
                auto bind_prog = [&](uint64_t vs, uint64_t fs) {
                    const uint32_t p[] = {
                        packet(0x810u + 5u, 2u, 1u), static_cast<uint32_t>(vs >> 32), static_cast<uint32_t>(vs),
                        packet(0x850u, 1u, 1u), 1u,
                        packet(0x850u + 5u, 2u, 1u), static_cast<uint32_t>(fs >> 32), static_cast<uint32_t>(fs),
                    };
                    cfe->ProcessPushbuffer(p, std::size(p));
                };
                const uint32_t init_draw[] = {
                    packet(0x000u, 1u, 1u), 0xC797u,
                    packet(0x200u, 5u, 1u), 0u, 0x660000u, 1280u, 720u, 0xD5u,
                    packet(0x8E0u, 4u, 1u), 256u, static_cast<uint32_t>(cb_dVA >> 32), static_cast<uint32_t>(cb_dVA), 0u,
                    packet(0x904u, 1u, 1u), 0x01u,
                    packet(0x8E4u, 1u, 1u), init_cbw,
                };
                cfe->ProcessPushbuffer(init_draw, std::size(init_draw));
                bind_prog(vs_a, fs_a);
                const uint32_t do_draw[] = {packet(0x35Eu, 1u, 1u), 3u, packet(0x586u, 1u, 1u), 4u, packet(0x585u, 1u, 1u), 0u};
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 0: Shader A caches tpl
                bind_prog(vs_b, fs_b);
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 1: Shader B evicts last_cbuf_block_
                bind_prog(vs_a, fs_a);
                cfe->OnSubmitBoundary(); // Marks inline cbuf dirty cleanly
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 2: Hit tpl with dirty bit, unchanged HVA!
                const uint32_t upd_pb[] = {packet(0x8E3u, 2u, 1u), 0u, upd_cbw};
                cfe->ProcessPushbuffer(upd_pb, std::size(upd_pb));   // Inline modify!
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 3: Hit tpl with dirty bit + new HVA!
                // Cross-shader dirty clear + rebind check on tpl_cache:
                // Shader B snapshots cb_dVA after inline write -> clears dirty_mask; Shader A returns -> catches stale host_va; then rebinds cb_alt!
                const uint64_t cb_altVA = base + 0x18200u;
                const uint32_t alt_cbw = 0x88880011u;
                std::memset(guest.data() + (cb_altVA - base), 0, 16u);
                const uint32_t upd_pb2[] = {packet(0x8E3u, 2u, 1u), 0u, 0x55550002u};
                cfe->ProcessPushbuffer(upd_pb2, std::size(upd_pb2));
                bind_prog(vs_b, fs_b);
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 4: Shader B snapshots 0x55550002 and clears dirty_mask
                bind_prog(vs_a, fs_a);
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 5: Shader A hits tpl and detects stale host_va -> sees 0x55550002!
                const uint32_t reb_pb[] = {
                    packet(0x8E0u, 4u, 1u), 256u, static_cast<uint32_t>(cb_altVA >> 32), static_cast<uint32_t>(cb_altVA), 0u,
                    packet(0x904u, 1u, 1u), 0x01u,
                    packet(0x8E4u, 1u, 1u), alt_cbw,
                };
                cfe->ProcessPushbuffer(reb_pb, std::size(reb_pb));
                cfe->ProcessPushbuffer(do_draw, std::size(do_draw)); // Draw 6: Rebind cb_alt on tpl_cache!
                CHECK(cfe->DrawResourcesList().size() == 7u);
                CHECK(snapshot(cfe->DrawResourcesList()[0], 0u, 0u, 0u) == init_cbw);
                CHECK(snapshot(cfe->DrawResourcesList()[2], 0u, 0u, 0u) == init_cbw);
                CHECK(snapshot(cfe->DrawResourcesList()[3], 0u, 0u, 0u) == upd_cbw);
                CHECK(snapshot(cfe->DrawResourcesList()[5], 0u, 0u, 0u) == 0x55550002u);
                CHECK(snapshot(cfe->DrawResourcesList()[6], 0u, 0u, 0u) == alt_cbw);
                cfe->EndFrame();
            }

            // Realistic Workload-C shape microbenchmark:
            // ~3,600 interleaved pushbuffers across 8 channels (OnSubmitBoundary between switches),
            // 2,400 draws, ~28,800 macros (mix of non-linear LOOP/branch & leaf macros)!
            struct PbChunk { int ch; std::vector<uint32_t> words; };
            std::vector<PbChunk> wc_chunks;
            wc_chunks.reserve(4000u);
            for (uint32_t d = 0u; d < 2400u; ++d) {
                if ((d % 24u) == 0u) {
                    wc_chunks.push_back({0, {
                        packet(0x200u, 5u, 1u), 0u, 0x660000u + (d / 24u) * 0x10000u, 1280u, 720u, 0xD5u,
                    }});
                }
                if ((d & 1u) == 0u) {
                    wc_chunks.push_back({1 + static_cast<int>((d >> 1) % 7u), {
                        packet(0x004u, 2u, 1u), 0u, static_cast<uint32_t>(base + 0x100u),
                    }});
                }
                std::vector<uint32_t> dw;
                dw.reserve(48u);
                if ((d & 15u) == 0u) {
                    dw.push_back(packet(0x8E3u, 1u, 1u));
                    dw.push_back(0u);
                }
                for (uint32_t k = 0u; k < 4u; ++k) {
                    dw.push_back(packet(0xE00u, 3u, 5u));
                    dw.push_back(2u);
                    dw.push_back(0x11110000u | d);
                    dw.push_back(0x22220000u | k);
                    dw.push_back(packet(0xE02u, 2u, 5u));
                    dw.push_back(1u);
                    dw.push_back(k & 3u);
                    dw.push_back(packet(0xE04u, 1u, 5u));
                    dw.push_back(0xCAFEBABEu);
                }
                dw.push_back(packet(0x35Eu, 1u, 1u)); dw.push_back(3u);
                dw.push_back(packet(0x586u, 1u, 1u)); dw.push_back(4u);
                dw.push_back(packet(0x585u, 1u, 1u)); dw.push_back(0u);
                wc_chunks.push_back({0, std::move(dw)});
                if (d + 1u == 2400u) {
                    wc_chunks.push_back({0, {packet(0x487u, 1u), 1u}});
                }
            }
            for (int run = 0; run < 2; ++run) {
                bfe2->BeginFrame();
                bfe2->SelectChannel(0);
                const uint32_t setup_cb[] = {
                    packet(0x8E0u, 4u, 1u), 256u, static_cast<uint32_t>(bulk_cb_va >> 32),
                    static_cast<uint32_t>(bulk_cb_va), 0u,
                };
                bfe2->ProcessPushbuffer(setup_cb, std::size(setup_cb));
                const auto wt0 = std::chrono::steady_clock::now();
                for (const auto& c : wc_chunks) {
                    bfe2->SelectChannel(c.ch);
                    bfe2->OnSubmitBoundary();
                    bfe2->ProcessPushbuffer(c.words.data(), c.words.size());
                }
                const auto wt1 = std::chrono::steady_clock::now();
                bfe2->EndFrame();
                CHECK(bfe2->Draws().size() == 2400u);
                if (run == 1) {
                    const double ms = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
                    std::printf("Stage 1 Workload-C-shape microbench (%zu pushbufs, %u macros, %zu draws): %.3f ms\n",
                                wc_chunks.size(), bfe2->Stats().macro_calls, bfe2->Draws().size(), ms);
                }
            }

            // Regression: inline kM3dDrawBegin (0x586) instanced subsequent-draw coalescing via MME64 macro
            {
                std::vector<uint32_t> inst_bank;
                std::array<uint32_t, 256> inst_pos{};
                inst_pos.fill(UINT32_MAX);
                inst_pos[0] = 0u;
                pack_mme64(inst_bank, false, 0u, 24u, 24u, 24u, 0x0586u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
                pack_mme64(inst_bank, true, 0u, 24u, 24u, 24u, 0x035Eu, 0u, 24u, 24u, 24u, 3u, 5u, 6u, 0u, 0u);
                pack_mme64(inst_bank, false, 0u, 24u, 24u, 24u, 0x0585u, 0u, 24u, 24u, 24u, 0u, 5u, 6u, 0u, 0u);
                bfe2->BeginFrame();
                bfe2->SelectChannel(0);
                std::vector<uint32_t> pb = {
                    packet(0x045u, 1u, 1u), 0u,
                    packet(0x046u, static_cast<uint32_t>(inst_bank.size()), 3u),
                };
                pb.insert(pb.end(), inst_bank.begin(), inst_bank.end());
                pb.push_back(packet(0x047u, 1u, 1u));
                pb.push_back(0u);
                pb.push_back(packet(0x048u, 1u, 1u));
                pb.push_back(0u);
                const uint32_t draws[] = {
                    packet(0x200u, 5u, 1u), 0u, 0x660000u, 1280u, 720u, 0xD5u,
                    packet(0xE00u, 1u, 5u), 0x00000004u,         // inst_id=0 -> draw 0 (instance_count=1)
                    packet(0xE00u, 1u, 5u), (1u << 26) | 4u,     // inst_id=1 -> coalesces draw 0 (instance_count=2)
                    packet(0xE00u, 1u, 5u), (1u << 26) | 4u,     // inst_id=1 -> coalesces draw 0 (instance_count=3)
                    packet(0xE00u, 1u, 5u), (2u << 26) | 4u,     // inst_id=2 -> new draw 1 (instance_count=1)
                    packet(0x487u, 1u), 1u,
                };
                pb.insert(pb.end(), std::begin(draws), std::end(draws));
                // Also verify RT pass change prevents folding into prior pass's draw, and indexed 0x5F8 folds/breaks on vcnt diff
                std::vector<uint32_t> inst_idx_bank;
                pack_mme64(inst_idx_bank, false, 0u, 24u, 24u, 24u, 0x0586u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
                pack_mme64(inst_idx_bank, true, 0u, 24u, 24u, 24u, 0x05F8u, 0u, 24u, 24u, 24u, 0u, 5u, 4u, 0u, 0u);
                pack_mme64(inst_idx_bank, false, 0u, 24u, 24u, 24u, 0x0585u, 0u, 24u, 24u, 24u, 0u, 5u, 6u, 0u, 0u);
                pb.push_back(packet(0x200u, 5u, 1u));
                pb.push_back(0u); pb.push_back(0x770000u); pb.push_back(1280u); pb.push_back(720u); pb.push_back(0xD5u);
                pb.push_back(packet(0xE00u, 1u, 5u));
                pb.push_back((1u << 26) | 4u); // new RT pass -> must NOT fold into prior pass's draw 1!
                pb.push_back(packet(0x045u, 1u, 1u)); pb.push_back(0u);
                pb.push_back(packet(0x046u, static_cast<uint32_t>(inst_idx_bank.size()), 3u));
                pb.insert(pb.end(), inst_idx_bank.begin(), inst_idx_bank.end());
                pb.push_back(packet(0x047u, 1u, 1u)); pb.push_back(0u);
                pb.push_back(packet(0x048u, 1u, 1u)); pb.push_back(0u);
                pb.push_back(packet(0xE00u, 2u, 5u)); pb.push_back(4u); pb.push_back(12u);              // indexed draw 3 (vcnt=12, inst=1)
                pb.push_back(packet(0xE00u, 2u, 5u)); pb.push_back((1u << 26) | 4u); pb.push_back(12u); // folds draw 3 (inst=2)
                pb.push_back(packet(0xE00u, 2u, 5u)); pb.push_back((1u << 26) | 4u); pb.push_back(18u); // different vcnt -> draw 4 (vcnt=18)
                pb.push_back(packet(0x487u, 1u)); pb.push_back(1u);
                bfe2->ProcessPushbuffer(pb.data(), pb.size());
                CHECK(bfe2->Draws().size() == 5u);
                CHECK(bfe2->Draws()[0].instance_count == 3u);
                CHECK(bfe2->Draws()[1].instance_count == 1u);
                CHECK(bfe2->Draws()[2].instance_count == 1u);
                CHECK(bfe2->Draws()[3].instance_count == 2u);
                CHECK(bfe2->Draws()[4].instance_count == 1u);

                // Regression: shadow_mode 0x586 slow path preserves regs_[0x586] and wipes pending cb_fast_rem,
                // and ExecuteIndirectMacro after a direct draw must NOT fold into the direct draw.
                std::vector<uint32_t> shad_ind_bank;
                std::array<uint32_t, 256> shad_ind_pos{};
                shad_ind_pos.fill(UINT32_MAX);
                shad_ind_pos[0] = 0u;
                // Slot 0 (0xE00): 0x8E3 = 0 (sets pending_cb_rem_wipe), 0x586 = Load0, 0x35E = 3, 0x585 = 0
                pack_mme64(shad_ind_bank, false, 0u, 24u, 24u, 24u, 0x08E3u, 0u, 24u, 24u, 24u, 0u, 5u, 6u, 0u, 0u);
                pack_mme64(shad_ind_bank, false, 0u, 24u, 24u, 24u, 0x0586u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
                pack_mme64(shad_ind_bank, true, 0u, 24u, 24u, 24u, 0x035Eu, 0u, 24u, 24u, 24u, 3u, 5u, 6u, 0u, 0u);
                pack_mme64(shad_ind_bank, false, 0u, 24u, 24u, 24u, 0x0585u, 0u, 24u, 24u, 24u, 0u, 5u, 6u, 0u, 0u);
                // Slot 1 (0xE02): DrawArraysIndirect (5 params): 0x586 = Load0, 0x35E = Load1, 0x585 = 0
                shad_ind_pos[1] = static_cast<uint32_t>(shad_ind_bank.size() / 3u);
                pack_mme64(shad_ind_bank, false, 0u, 24u, 24u, 24u, 0x0586u, 0u, 24u, 24u, 24u, 0u, 5u, 3u, 0u, 0u);
                pack_mme64(shad_ind_bank, true, 0u, 24u, 24u, 24u, 0x035Eu, 0u, 24u, 24u, 24u, 0u, 5u, 4u, 0u, 0u);
                pack_mme64(shad_ind_bank, false, 0u, 24u, 24u, 24u, 0x0585u, 0u, 24u, 24u, 24u, 0u, 5u, 6u, 0u, 0u);

                std::vector<uint32_t> pb_sh = {
                    packet(0x045u, 1u, 1u), 0u,
                    packet(0x046u, static_cast<uint32_t>(shad_ind_bank.size()), 3u),
                };
                pb_sh.insert(pb_sh.end(), shad_ind_bank.begin(), shad_ind_bank.end());
                pb_sh.push_back(packet(0x047u, 1u, 1u)); pb_sh.push_back(0u);
                pb_sh.push_back(packet(0x048u, 1u, 1u)); pb_sh.push_back(shad_ind_pos[0]);
                pb_sh.push_back(packet(0x047u, 1u, 1u)); pb_sh.push_back(1u);
                pb_sh.push_back(packet(0x048u, 1u, 1u)); pb_sh.push_back(shad_ind_pos[1]);
                // PASSTHROUGH (0x049 = 2): capture/write 0x586 = 4 (TRIANGLES)
                pb_sh.push_back(packet(0x049u, 1u, 1u)); pb_sh.push_back(2u);
                pb_sh.push_back(packet(0xE00u, 1u, 5u)); pb_sh.push_back(4u);
                // REPLAY (0x049 = 3): pass 5 (TRIANGLE_STRIP) -> 0x586 is shadow_excluded_, must update regs_[0x586] to 5
                pb_sh.push_back(packet(0x049u, 1u, 1u)); pb_sh.push_back(3u);
                pb_sh.push_back(packet(0xE00u, 1u, 5u)); pb_sh.push_back(5u);
                // Disable shadow RAM, emit a direct draw (vcnt=3) so subseq_fold_ is armed
                pb_sh.push_back(packet(0x049u, 1u, 1u)); pb_sh.push_back(0u);
                pb_sh.push_back(packet(0xE00u, 1u, 5u)); pb_sh.push_back(4u);
                pb_sh.push_back(packet(0x487u, 1u, 1u)); pb_sh.push_back(1u);
                bfe2->ProcessPushbuffer(pb_sh.data(), pb_sh.size());
                CHECK(bfe2->Draws().size() == 8u);
                CHECK(bfe2->Draws()[5].topology == 4u);
                CHECK(bfe2->Draws()[6].topology == 5u);
                CHECK(bfe2->Draws()[7].topology == 4u);

                // Verify direct shadow_mode 0x586 JIT slow path writes regs_[0x586] AND clears cb_fast_rem
                {
                    Mme64Interpreter sitp;
                    Mme64Jit sjit;
                    CHECK(sjit.Init(1024 * 1024));
                    std::array<uint8_t, 4096> sact{};
                    std::array<uint8_t, 4096> rt_act{};
                    std::array<uint16_t, 4096> sdirty{};
                    std::array<uint32_t, 4096> sregs{};
                    sact.fill(0u);
                    sact[0x586] = 1u;
                    sact[0x35E] = 1u;
                    sact[0x585] = 1u;
                    rt_act = sact;
                    rt_act[0x586] = 3u; // forces 0x586 onto slow586 while 0x8E3 uses inline pending_cb_rem_wipe!
                    sjit.SetFastActionTable(sact.data(), sact.size());
                    sjit.SetFastDirtyTable(sdirty.data());
                    sjit.SetEnableCbFastFns(true);
                    sjit.SetInlineM3dDrawBegin(true);
                    sjit.SetTrustFastTables(true);
                    sitp.AttachJit(&sjit);
                    CHECK(sitp.LoadSharedMacroBank(shad_ind_bank.data(), shad_ind_bank.size(),
                                                   shad_ind_pos.data(), shad_ind_pos.size()) == 2u);
                    Mme64JitFn fn_shad = sjit.GetOrCompileShadowSlot(0u, sitp.SharedCode(),
                                                                     sitp.SharedCodeSize(), sitp.SlotStartPc(0u));
                    CHECK(fn_shad != nullptr);
                    struct Shadow586User {
                        uint32_t* regs;
                        Mme64JitCtx* ctx;
                    } su{sregs.data(), nullptr};
                    const uint32_t sp[1] = {4u};
                    Mme64JitCtx sctx{};
                    su.ctx = &sctx;
                    sctx.params = sp;
                    sctx.param_count = 1u;
                    sctx.step_budget = 4096;
                    sctx.fast_regs = sregs.data();
                    sctx.fast_reg_count = sregs.size();
                    sctx.fast_action = rt_act.data();
                    sctx.fast_dirty = sdirty.data();
                    sctx.shadow_ram_mode_plus1 = 2u; // TRACK with fast_action[0x586]=3 -> slow586!
                    sctx.cb_fast_rem = 16u;
                    sctx.user = &su;
                    sctx.emit_fn = [](uint32_t m, uint32_t v, void* ptr) {
                        auto* u = static_cast<Shadow586User*>(ptr);
                        if (m < 4096u) u->regs[m] = v;
                        if (m == 0x586u) {
                            const uint32_t iid = (v >> 26) & 3u;
                            u->ctx->cur_draw_subsequent = (iid == 1u) ? 1u : 0u;
                        }
                    };
                    sctx.emit_m3d_draw_fn = [](uint32_t, uint32_t, void*) {};
                    fn_shad(&sctx, sp, 1u);
                    CHECK(sregs[0x586] == 4u);
                    CHECK(sctx.cb_fast_rem == 0u);
                }

                // Now invoke DrawArraysIndirect (inst_id=1, vcnt=3 matching Draw 7) across split pushbuffers
                const uint32_t ind_hdr[] = {packet(0xE02u, 5u, 5u), (1u << 26) | 4u};
                const uint32_t ind_args[] = {3u, 1u, 0u, 0u};
                const uint32_t flush_draw[] = {packet(0x487u, 1u, 1u), 1u};
                bfe2->ProcessPushbuffer(ind_hdr, std::size(ind_hdr), base + 0x2000u);
                bfe2->ProcessPushbuffer(ind_args, std::size(ind_args), base + 0x1000u, packet(0x35Eu, 1u, 1u));
                bfe2->ProcessPushbuffer(flush_draw, std::size(flush_draw), base + 0x2100u);
                CHECK(bfe2->Draws().size() == 9u);
                CHECK(bfe2->Draws()[7].instance_count == 1u);
                CHECK(bfe2->DrawResourcesList()[8].indirect_gpu_va == base + 0x1000u);
                bfe2->EndFrame();
            }
        }
    }

    // Regression guard 1: MME64 counted burst loop crossing 0x8E0..0x8E3 must NOT treat 0x8E0..0x8E3
    // as a pure-register safe stride (which would skip clearing cb_fast_rem and corrupt inline CB writes).
    {
        Mme64Interpreter itp;
        Mme64Jit jit;
        CHECK(jit.Init(1024 * 1024));
        std::array<uint8_t, 4096> act{};
        std::array<uint16_t, 4096> dirty{};
        std::array<uint32_t, 4096> regs{};
        act.fill(0u);
        dirty.fill(0u);
        jit.SetFastActionTable(act.data(), act.size());
        jit.SetFastDirtyTable(dirty.data());
        jit.SetEnableCbFastFns(true);
        jit.SetTrustFastTables(true);
        itp.AttachJit(&jit);

        // Macro: maddr = (1 << 12) | 0x8DF; LOOP(param0) { emit(param_next); }
        std::vector<uint32_t> code_words;
        auto push_insn = [&](bool end_next, uint32_t op0, uint32_t dst0, uint32_t src0,
                             uint32_t src1, uint32_t imm0, uint32_t m0, uint32_t e0) {
            uint32_t b[3]{};
            Mme64Interpreter::EncodeInsn(b, end_next, op0, dst0, src0, src1, imm0, m0, e0);
            code_words.push_back(b[2]);
            code_words.push_back(b[1]);
            code_words.push_back(b[0]);
        };
        // Step 0: m0 = IMM0((1<<12)|0x8DF) -> sets maddr=0x8DF, inc=1
        push_insn(false, 0u, 24u, 24u, 24u, (1u << 12) | 0x8DFu, 5u, 0u);
        // Step 1: LOOP(src0=Load0(28)), imm=+2 (loop body is step 2)
        push_insn(false, 23u, 24u, 28u, 24u, 2u, 0u, 0u);
        // Step 2: r1 = Load0(28) + ZERO(24), e0=ALU0(1) -> emits param to 0x8DF, 0x8E0, 0x8E1
        push_insn(false, 0u, 1u, 28u, 24u, 0u, 0u, 1u);
        // Step 3: END_NEXT NOP
        push_insn(true, 0u, 24u, 24u, 24u, 0u, 0u, 0u);
        // Step 4: delay slot NOP
        push_insn(false, 0u, 24u, 24u, 24u, 0u, 0u, 0u);

        const uint32_t pos[1] = {0u};
        CHECK(itp.LoadSharedMacroBank(code_words.data(), code_words.size(), pos, 1u) == 1u);
        Mme64JitFn fn = jit.CompileSlot(0u, itp.SharedCode(), itp.SharedCodeSize(), itp.SlotStartPc(0u));
        CHECK(fn != nullptr);

        const uint32_t params[4] = {3u, 0x11u, 0x22u, 0x33u};
        Mme64JitCtx ctx{};
        ctx.params = params;
        ctx.param_count = 4u;
        ctx.step_budget = 4096;
        ctx.fast_regs = regs.data();
        ctx.fast_reg_count = regs.size();
        ctx.fast_action = act.data();
        ctx.fast_dirty = dirty.data();
        ctx.cb_fast_rem = 16u;
        ctx.user = &regs;
        ctx.emit_fn = [](uint32_t m, uint32_t v, void* u) {
            auto* r = static_cast<std::array<uint32_t, 4096>*>(u);
            if (m < r->size()) (*r)[m] = v;
        };
        fn(&ctx, params, 4u);
        CHECK(regs[0x8DF] == 0x11u);
        CHECK(regs[0x8E0] == 0x22u);
        CHECK(regs[0x8E1] == 0x33u);
        CHECK(ctx.cb_fast_rem == 0u);
    }

    // Regression guard 2: A -> (inline CB update) -> B (CbufTplSlot dirty clears cbuf_dirty_mask_) -> A
    // must NOT reuse stale L0 last_cbuf_block_ on the second draw of A.
    {
        fe->SelectChannel(50);
        fe->BeginFrame();
        constexpr uint32_t cb_va = base + 0x1E000u;
        constexpr uint32_t vs_a = 0x410000u, fs_a = 0x420000u;
        constexpr uint32_t vs_b = 0x430000u, fs_b = 0x440000u;
        constexpr uint32_t val1 = 0x11223344u, val2 = 0x55667788u;
        std::memset(guest.data() + (cb_va - base), 0, 256);
        auto set_prog = [&](uint32_t vs, uint32_t fs) {
            send({packet(0x810, 7), 1u, 0u, 0u, 0u, 0u, 0u, vs,
                  packet(0x850, 7), 1u, 0u, 0u, 0u, 0u, 0u, fs});
        };
        // Bind cb_va to VS slot 1 + inline-write val1 so slot 1 is marked inline.
        send({packet(0x8E0, 4), 256u, 0u, cb_va, 0u,
              packet(0x904, 1), 0x11u,
              packet(0x8E4, 1), val1});
        set_prog(vs_a, fs_a);
        draw(); // Draw 0: A (val1)
        set_prog(vs_b, fs_b);
        draw(); // Draw 1: B (val1) — populates CbufTplSlot for B
        set_prog(vs_a, fs_a);
        draw(); // Draw 2: A (val1) — populates L0 last_cbuf_block_ for A
        // Inline update cb_va to val2, then draw B (hits CbufTplSlot dirty, clears cbuf_dirty_mask_[0] bit 1!)
        send({packet(0x8E0, 4), 256u, 0u, cb_va, 0u,
              packet(0x8E4, 1), val2});
        set_prog(vs_b, fs_b);
        draw(); // Draw 3: B (val2)
        set_prog(vs_a, fs_a);
        draw(); // Draw 4: A (MUST see val2, NOT stale val1!)

        const auto& dl = fe->DrawResourcesList();
        CHECK(dl.size() == 5u);
        CHECK(snapshot(dl[0], 0u, 1u, 0u) == val1);
        CHECK(snapshot(dl[1], 0u, 1u, 0u) == val1);
        CHECK(snapshot(dl[2], 0u, 1u, 0u) == val1);
        CHECK(snapshot(dl[3], 0u, 1u, 0u) == val2);
        CHECK(snapshot(dl[4], 0u, 1u, 0u) == val2);
        fe->EndFrame();
    }

    // Regression guard 3: Instanced GPU-indirect macro (DrawElementsIndirect, slot 40 / m=0xe50)
    // looping on params[2] (instanceCount=160) must clamp params[2]=1 during Stage-1 macro execution
    // so exactly ONE vkCmdDrawIndexedIndirect is emitted (avoiding N^2 quadratic overdraw).
    {
        fe->SelectChannel(51);
        fe->BeginFrame();
        std::vector<uint32_t> code_words;
        auto push_i = [&](bool end_next, uint32_t alu0, uint32_t dst0, uint32_t s0, uint32_t s1,
                          uint32_t imm0, uint32_t m0, uint32_t e0) {
            uint32_t b[3]{};
            Mme64Interpreter::EncodeInsn(b, end_next, alu0, dst0, s0, s1, imm0, m0, e0);
            code_words.push_back(b[2]);
            code_words.push_back(b[1]);
            code_words.push_back(b[0]);
        };
        // Macro slot 40 (m=0xe50):
        //   r1 = p0 (topo), r2 = p1 (indexCount), r3 = p2 (instanceCount), r4 = p3, r5 = p4, r6 = p5
        //   LOOP r3 times: emit IndexCount(0x5F8)=r2, DrawBegin(0x586)=r1, DrawEnd(0x585)=0
        push_i(false, 0u, 1u, 28u, 24u, 0u, 0u, 0u);                  // 0: r1 = Load0 (p0: topo)
        push_i(false, 0u, 2u, 28u, 24u, 0x5F8u, 5u, 1u);              // 1: r2 = Load0 (p1: idxCnt), emit 0x5F8=r2
        push_i(false, 0u, 3u, 28u, 24u, 0u, 0u, 0u);                  // 2: r3 = Load0 (p2: instCnt)
        push_i(false, 0u, 4u, 28u, 24u, 0u, 0u, 0u);                  // 3: r4 = Load0 (p3)
        push_i(false, 0u, 5u, 28u, 24u, 0u, 0u, 0u);                  // 4: r5 = Load0 (p4)
        push_i(false, 0u, 6u, 28u, 24u, 0u, 0u, 0u);                  // 5: r6 = Load0 (p5)
        push_i(false, 23u, 24u, 3u, 24u, 3u, 0u, 0u);                 // 6: LOOP(r3), target=+3 (steps 7,8)
        push_i(false, 0u, 24u, 1u, 24u, 0x586u, 5u, 1u);              // 7: emit DrawBegin(0x586)=r1
        push_i(false, 0u, 24u, 24u, 24u, 0x585u, 5u, 1u);             // 8: emit DrawEnd(0x585)=0
        push_i(true, 0u, 24u, 24u, 24u, 0u, 0u, 0u);                  // 9: END_NEXT
        push_i(false, 0u, 24u, 24u, 24u, 0u, 0u, 0u);                 // 10: delay slot

        std::array<uint32_t, 256> pos{};
        pos.fill(UINT32_MAX);
        pos[40] = 0u;
        fe->RestoreGraphicsMacros(code_words.data(), code_words.size(), pos.data(), pos.size());

        const uint64_t pb_va = base + 0x1F000u;
        const uint64_t ind_va = base + 0x1F400u;
        // Call 1 (probe + execute) & Call 2 (JIT ExecuteIndirectMacro fast-path) with instanceCount=160.
        for (int iter = 0; iter < 2; ++iter) {
            const uint32_t seg0[3] = {packet(0xe50, 1, 3), 4u, packet(0xe51, 5, 3)};
            const uint32_t seg1[5] = {6u, 160u, 0u, 0u, 0u};
            fe->ProcessPushbuffer(seg0, 3u, pb_va, 0u);
            fe->ProcessPushbuffer(seg1, 5u, ind_va, 0u);
            // Flush pending macro with a benign non-macro method.
            send({packet(0x040, 1), 0u});
        }
        CHECK(fe->Draws().size() == 2u);
        CHECK(fe->DrawResourcesList().size() == 2u);
        CHECK(fe->DrawResourcesList()[0].indirect_gpu_va == ind_va);
        CHECK(fe->DrawResourcesList()[1].indirect_gpu_va == ind_va);
        fe->EndFrame();
    }

    // Regression guard 4: 3D-volume RT (rt_is_volume=1, depth=64) must use rt_layer_stride
    // as total volume bytes (not depth * rt_layer_stride), clamp CPU-VA alias spans to the
    // contiguous GMMU mapping, and never false-match after the RT GPU VA is unmapped.
    {
        auto fe4 = std::make_unique<Stage1FrontEnd>();
        fe4->Init(&ubo, 256);
        constexpr uint64_t kVolGpuVa = 0x8109620000ull;
        constexpr uint64_t kSrcGpuVa = 0x0ab8950000ull;
        constexpr uint64_t kDstGpuVa = 0x0ac55c0000ull;
        // Allocate a contiguous host arena so src_ram sits right after vol_ram (+0x4000)
        // to prove an oversized 64*stride CPU-VA projection would have swallowed src_ram!
        std::vector<uint8_t> arena(0x10000u, 0u);
        std::memset(arena.data() + 0x4000u, 0x5Au, 0x2000u);
        struct Map4 {
            uint8_t* base = nullptr;
            bool vol_mapped = true;
        } m4{arena.data(), true};
        auto map_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint8_t* {
            auto* m = static_cast<Map4*>(u);
            if (m->vol_mapped && gva >= kVolGpuVa && gva < kVolGpuVa + 0x4000ull) {
                const uint64_t off = gva - kVolGpuVa;
                if (out_c) *out_c = 0x4000ull - off;
                return m->base + off;
            }
            if (gva >= kSrcGpuVa && gva < kSrcGpuVa + 0x2000ull) {
                const uint64_t off = gva - kSrcGpuVa;
                if (out_c) *out_c = 0x2000ull - off;
                return m->base + 0x4000ull + off;
            }
            if (gva >= kDstGpuVa && gva < kDstGpuVa + 0x2000ull) {
                const uint64_t off = gva - kDstGpuVa;
                if (out_c) *out_c = 0x2000ull - off;
                return m->base + 0x8000ull + off;
            }
            if (out_c) *out_c = 0ull;
            return nullptr;
        };
        auto map_pt = [](uint64_t gva, void* u) -> uint8_t* {
            uint64_t c = 0ull;
            auto* m = static_cast<Map4*>(u);
            if (m->vol_mapped && gva >= kVolGpuVa && gva < kVolGpuVa + 0x4000ull) {
                return m->base + (gva - kVolGpuVa);
            }
            if (gva >= kSrcGpuVa && gva < kSrcGpuVa + 0x2000ull) {
                return m->base + 0x4000ull + (gva - kSrcGpuVa);
            }
            if (gva >= kDstGpuVa && gva < kDstGpuVa + 0x2000ull) {
                return m->base + 0x8000ull + (gva - kDstGpuVa);
            }
            (void)c;
            return nullptr;
        };
        fe4->SetGpuVaMapper(map_pt, &m4);
        fe4->SetGpuVaSpanMapper(map_span, &m4);

        auto send4 = [&](std::initializer_list<uint32_t> words) {
            fe4->ProcessPushbuffer(words.begin(), words.size());
        };
        auto packet_sc4 = [](uint32_t method, uint32_t count, uint32_t subch, uint32_t mode = 1) {
            return (mode << 29) | (count << 16) | ((subch & 7u) << 13) | method;
        };

        fe4->BeginFrame();
        fe4->SelectChannel(60);
        // Bind a 3D volume RT (depth=64, array_mode bit16=1 => rt_is_volume=1, layer_stride=0x4000/4=0x1000 words)
        // Old bug computed 64 * 0x4000 = 0x100000 and projected CPU VA past +0x4000 into kSrcGpuVa!
        send4({
            packet(0x000, 1), 0xC797u,
            packet(0x200, 8),
                static_cast<uint32_t>(kVolGpuVa >> 32), static_cast<uint32_t>(kVolGpuVa & 0xFFFFFFFFu),
                64u, 64u, 0xC1u /*RGBA16F*/, (1u << 16) /*volume*/, 64u | (1u << 16) /*depth=64, is_volume*/,
                0x1000u /*layer_stride in words = 0x4000 bytes*/,
            packet(0x487, 1), 1u,
            packet(0x35e, 1), 3u, packet(0x586, 1), 4u, packet(0x585, 1), 0u,
        });
        CHECK(fe4->Passes().size() == 1u);
        CHECK(fe4->Passes()[0].rt_is_volume != 0u);
        CHECK(fe4->Passes()[0].rt_depth == 64u);
        CHECK(fe4->Passes()[0].rt_layer_stride == 0x4000u);

        // Now run a multi-line 2D pitch->pitch LaunchDMA from kSrcGpuVa -> kDstGpuVa (256x16 = 4096 bytes).
        // Must NOT set skip_cpu_copy=1 and MUST copy all 0x5A bytes into kDstGpuVa!
        send4({
            packet_sc4(0x000, 1, 4), 0xC7B5u,
            packet_sc4(0x100, 2, 4), static_cast<uint32_t>(kSrcGpuVa >> 32), static_cast<uint32_t>(kSrcGpuVa & 0xFFFFFFFFu),
            packet_sc4(0x102, 2, 4), static_cast<uint32_t>(kDstGpuVa >> 32), static_cast<uint32_t>(kDstGpuVa & 0xFFFFFFFFu),
            packet_sc4(0x104, 2, 4), 256u, 256u,
            packet_sc4(0x106, 2, 4), 256u, 16u,
            packet_sc4(0x0C0, 1, 4), 0x386u, // xfer=2, src_pitch=1, dst_pitch=1, multi_line=1
        });
        CHECK(!fe4->GpuCopies().empty());
        CHECK(fe4->GpuCopies().back().skip_cpu_copy == 0u);
        CHECK(arena[0x8000u] == 0x5Au && arena[0x8FFFu] == 0x5Au);

        // Next frame: unmap the old 3D volume GPU VA and reuse its backing CPU RAM (arena+0) as a DMA source.
        fe4->EndFrame();
        m4.vol_mapped = false;
        std::memset(arena.data(), 0xA5u, 0x1000u);
        std::memset(arena.data() + 0x8000u, 0x00u, 0x1000u);
        constexpr uint64_t kRecycledSrcVa = 0x0ab9000000ull;
        fe4->SetGpuVaMapper(
            [](uint64_t gva, void* u) -> uint8_t* {
                auto* m = static_cast<Map4*>(u);
                if (gva >= kRecycledSrcVa && gva < kRecycledSrcVa + 0x1000ull) return m->base + (gva - kRecycledSrcVa);
                if (gva >= kDstGpuVa && gva < kDstGpuVa + 0x2000ull) return m->base + 0x8000ull + (gva - kDstGpuVa);
                return nullptr;
            },
            &m4);
        fe4->SetGpuVaSpanMapper(
            [](uint64_t gva, uint64_t* out_c, void* u) -> uint8_t* {
                auto* m = static_cast<Map4*>(u);
                if (gva >= kRecycledSrcVa && gva < kRecycledSrcVa + 0x1000ull) {
                    const uint64_t off = gva - kRecycledSrcVa;
                    if (out_c) *out_c = 0x1000ull - off;
                    return m->base + off;
                }
                if (gva >= kDstGpuVa && gva < kDstGpuVa + 0x2000ull) {
                    const uint64_t off = gva - kDstGpuVa;
                    if (out_c) *out_c = 0x2000ull - off;
                    return m->base + 0x8000ull + off;
                }
                if (out_c) *out_c = 0ull;
                return nullptr;
            },
            &m4);
        fe4->BeginFrame();
        fe4->SelectChannel(60);
        send4({
            packet_sc4(0x100, 2, 4), static_cast<uint32_t>(kRecycledSrcVa >> 32), static_cast<uint32_t>(kRecycledSrcVa & 0xFFFFFFFFu),
            packet_sc4(0x102, 2, 4), static_cast<uint32_t>(kDstGpuVa >> 32), static_cast<uint32_t>(kDstGpuVa & 0xFFFFFFFFu),
            packet_sc4(0x104, 2, 4), 256u, 256u,
            packet_sc4(0x106, 2, 4), 256u, 16u,
            packet_sc4(0x0C0, 1, 4), 0x386u,
        });
        CHECK(!fe4->GpuCopies().empty());
        CHECK(fe4->GpuCopies().back().skip_cpu_copy == 0u);
        CHECK(arena[0x8000u] == 0xA5u && arena[0x8FFFu] == 0xA5u);
        fe4->EndFrame();
    }
    // Wave 12B regression: 6-param direct-draw HLE {BaseVertex, BaseInstance} cbuf elision (0xea0 pattern).
    // Verifies that two consecutive direct indexed macro draws with distinct (bv, bi) elide the cbuf
    // writes/resets into the bound VS driver cbuf, share the same UBO snapshot offset, stamp hle_bv_off/hle_bi_off,
    // and preserve exact base_vertex / first_instance on the emitted DrawPacket/DrawResources.
    {
        auto hfe = std::make_unique<Stage1FrontEnd>();
        hfe->Init(&ubo, 256u);
        hfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        std::memset(guest.data(), 0, guest.size());
        constexpr uint32_t kDrvCbOff = 0x6000u;
        constexpr uint64_t kDrvCbVa = base + kDrvCbOff;
        constexpr uint32_t kMarkerWord = 0x13572468u;
        std::memcpy(guest.data() + kDrvCbOff + 0x10u, &kMarkerWord, 4);

        auto pkt3d = [](uint32_t method, uint32_t count, uint32_t mode = 1u) -> uint32_t {
            return (mode << 29) | (count << 16) | method;
        };
        // Encode a 6-param direct indexed draw macro (slot 0x50 -> method 0xEA0):
        //   params: p0=topo, p1=index_count, p2=instance_count, p3=first_index, p4=base_vertex, p5=base_instance
        //   Writes kM3dCbPos=0x640, kM3dCbData=p4, kM3dCbData=p5, kM3dGlobalBaseVertex=p4, kM3dGlobalBaseInstance=p5,
        //   kM3dIndexFirst=p3, kM3dIndexCount=p1, kM3dInstanceCount=p2, kM3dDrawBegin=p0, kM3dDrawEnd=0,
        //   then restores kM3dCbPos=0x640, kM3dCbData=0, kM3dCbData=0.
        // Helper to push 1 MME64 instruction (12 words = 4 insns? No, 3 words/insn):
        std::vector<uint32_t> prog;
        auto push_insn = [&](bool end_next, uint32_t dst0, uint32_t src0a, uint32_t src0b,
                             uint32_t imm0, uint32_t m0, uint32_t e0) {
            uint32_t w[3]{};
            Mme64Interpreter::EncodeInsn(w, end_next, 0, dst0, src0a, src0b, imm0, m0, e0);
            prog.push_back(w[2]);
            prog.push_back(w[1]);
            prog.push_back(w[0]);
        };
        // ALU op 0 = Add: dst = src0 + src1; reg 24 = Zero, reg 25 = Imm0, reg 28 = Load0 (next param).
        // Method source: 5=Imm0, 0=None; Emit source: 1=Alu0, 0=None.
        // 1. Read p0..p5 into R1..R6:
        push_insn(false, 1, 28, 24, 0, 0, 0); // R1 = p0 (topo)
        push_insn(false, 2, 28, 24, 0, 0, 0); // R2 = p1 (icnt)
        push_insn(false, 3, 28, 24, 0, 0, 0); // R3 = p2 (inst)
        push_insn(false, 4, 28, 24, 0, 0, 0); // R4 = p3 (first_idx)
        push_insn(false, 5, 28, 24, 0, 0, 0); // R5 = p4 (bv)
        push_insn(false, 6, 28, 24, 0, 0, 0); // R6 = p5 (bi)
        // 2. Write kM3dCbPos (0x8E3) = 0x640 (set R7 = 0x640 via imm, emit to 0x8E3):
        push_insn(false, 7, 25, 24, 0x640u, 0, 0);         // R7 = 0x640
        push_insn(false, 24, 7, 24, 0x8E3u, 5, 1);         // method 0x8E3 = R7
        push_insn(false, 24, 5, 24, 0x8E4u, 5, 1);         // method 0x8E4 = R5 (bv)
        push_insn(false, 24, 6, 24, 0x8E4u, 5, 1);         // method 0x8E4 = R6 (bi)
        // 3. Emit draw registers & draw kick:
        push_insn(false, 24, 5, 24, 0x50Du, 5, 1);         // kM3dGlobalBaseVertex = R5
        push_insn(false, 24, 6, 24, 0x50Eu, 5, 1);         // kM3dGlobalBaseInstance = R6
        push_insn(false, 24, 4, 24, 0x5F7u, 5, 1);         // kM3dIndexFirst = R4
        push_insn(false, 24, 2, 24, 0x5F8u, 5, 1);         // kM3dIndexCount = R2
        push_insn(false, 24, 3, 24, 0x35Du, 5, 1);         // kM3dInstanceCount = R3
        push_insn(false, 24, 1, 24, 0x586u, 5, 1);         // kM3dDrawBegin = R1
        push_insn(false, 24, 24, 24, 0x585u, 5, 1);        // kM3dDrawEnd = 0
        // 4. Restore kM3dCbPos = 0x640, kM3dCbData = 0, kM3dCbData = 0:
        push_insn(false, 24, 7, 24, 0x8E3u, 5, 1);         // method 0x8E3 = 0x640
        push_insn(false, 24, 24, 24, 0x8E4u, 5, 1);        // method 0x8E4 = 0
        push_insn(true,  24, 24, 24, 0x8E4u, 5, 1);        // method 0x8E4 = 0 (end_next)
        push_insn(false, 24, 24, 24, 0, 0, 0);             // delay slot nop

        std::vector<uint32_t> pb;
        pb.push_back(pkt3d(0x000u, 1u, 1u)); pb.push_back(0x0000C797u);
        pb.push_back(pkt3d(0x045u, 1u, 1u)); pb.push_back(0u);
        pb.push_back(pkt3d(0x046u, static_cast<uint32_t>(prog.size()), 3u));
        pb.insert(pb.end(), prog.begin(), prog.end());
        pb.push_back(pkt3d(0x047u, 1u, 1u)); pb.push_back(0x50u); // slot 0x50 -> method 0xEA0
        pb.push_back(pkt3d(0x048u, 1u, 1u)); pb.push_back(0u);
        // Bind driver cbuf (2048 bytes at kDrvCbVa) to VS bank 0, seed one normal inline write at 0x10
        // (matching real frames where driver cbuf is inline-snapshotted), and set IB address + format:
        pb.push_back(pkt3d(0x8E0u, 4u, 1u));
        pb.push_back(2048u); pb.push_back(static_cast<uint32_t>(kDrvCbVa >> 32));
        pb.push_back(static_cast<uint32_t>(kDrvCbVa & 0xFFFFFFFFu)); pb.push_back(0x10u);
        pb.push_back(pkt3d(0x904u, 1u, 1u)); pb.push_back(1u); // bind VS bank 0
        pb.push_back(pkt3d(0x8E4u, 1u, 1u)); pb.push_back(kMarkerWord ^ 1u);
        pb.push_back(pkt3d(0x5F2u, 2u, 1u));
        pb.push_back(static_cast<uint32_t>((base + 0x7000ull) >> 32));
        pb.push_back(static_cast<uint32_t>((base + 0x7000ull) & 0xFFFFFFFFu));
        pb.push_back(pkt3d(0x5F6u, 1u, 1u)); pb.push_back(1u); // U16 IB
        // Draw 1: 0xEA0(topo=4, icnt=6, inst=1, first_idx=0, bv=10, bi=20)
        pb.push_back(pkt3d(0xEA0u, 1u, 1u)); pb.push_back(4u);
        pb.push_back(pkt3d(0xEA1u, 5u, 3u)); pb.push_back(6u); pb.push_back(1u); pb.push_back(0u); pb.push_back(10u); pb.push_back(20u);
        // Draw 2: 0xEA0(topo=4, icnt=12, inst=2, first_idx=6, bv=30, bi=40)
        pb.push_back(pkt3d(0xEA0u, 1u, 1u)); pb.push_back(4u);
        pb.push_back(pkt3d(0xEA1u, 5u, 3u)); pb.push_back(12u); pb.push_back(2u); pb.push_back(6u); pb.push_back(30u); pb.push_back(40u);
        // Flush pending macro:
        pb.push_back(pkt3d(0x8E3u, 1u, 1u)); pb.push_back(0u);

        hfe->BeginFrame(0u);
        hfe->SelectChannel(0);
        hfe->ProcessPushbuffer(pb.data(), pb.size());
        CHECK(hfe->Draws().size() == 2u);
        CHECK(hfe->DrawResourcesList().size() == 2u);
        const auto& d0 = hfe->Draws()[0];
        const auto& d1 = hfe->Draws()[1];
        const auto& r0 = hfe->DrawResourcesList()[0];
        const auto& r1 = hfe->DrawResourcesList()[1];
        CHECK(r0.hle_cb_bank == 0u && r0.hle_bv_off == 0x640u && r0.hle_bi_off == 0x644u);
        CHECK(r1.hle_cb_bank == 0u && r1.hle_bv_off == 0x640u && r1.hle_bi_off == 0x644u);
        CHECK(r0.base_vertex == 10 && d0.first_instance == 20u);
        CHECK(r1.base_vertex == 30 && d1.first_instance == 40u);
        // Both draws must reuse the EXACT same UBO ring snapshot (no cbuf re-copy/invalidation between draws!).
        CHECK((r0.CbufValidMask(0) & 1u) != 0u && (r1.CbufValidMask(0) & 1u) != 0u);
        CHECK(r0.CbufGpuVa(0, 0) == r1.CbufGpuVa(0, 0));
        // Guest driver cbuf slots [0x640..0x648) must remain untouched (0).
        uint32_t g_bv = 0xFFFFFFFFu, g_bi = 0xFFFFFFFFu;
        std::memcpy(&g_bv, guest.data() + kDrvCbOff + 0x640u, 4);
        std::memcpy(&g_bi, guest.data() + kDrvCbOff + 0x644u, 4);
        CHECK(g_bv == 0u && g_bi == 0u);
        hfe->EndFrame();

        // Real Switch 2 looping 0xEA0 (kind=1, fast=1) & 0xE52 (kind=3, fast=1) C++ fast-path test:
        // verifies inst=0 (no draw), inst=1, inst=3, exact base_vertex/first_instance, and cbuf invariance.
        auto encode_loop_draw_macro = [&](bool with_hle_cb) {
            std::vector<uint32_t> mp;
            auto emit_op = [&](bool end_next, uint32_t op0, uint32_t dst0, uint32_t src0a, uint32_t src0b,
                               uint32_t imm0, uint32_t m0, uint32_t e0) {
                uint32_t w[3]{};
                Mme64Interpreter::EncodeInsn(w, end_next, op0, dst0, src0a, src0b, imm0, m0, e0);
                mp.push_back(w[2]);
                mp.push_back(w[1]);
                mp.push_back(w[0]);
            };
            emit_op(false, 0, 1, 28, 24, 0, 0, 0);     // R1 = p0 (topo)
            emit_op(false, 0, 2, 28, 24, 0, 0, 0);     // R2 = p1 (icnt)
            emit_op(false, 0, 3, 28, 24, 0, 0, 0);     // R3 = p2 (inst)
            emit_op(false, 0, 4, 28, 24, 0, 0, 0);     // R4 = p3 (first_idx)
            emit_op(false, 0, 5, 28, 24, 0, 0, 0);     // R5 = p4 (bv)
            emit_op(false, 0, 6, 28, 24, 0, 0, 0);     // R6 = p5 (bi)
            emit_op(false, 0, 8, 25, 24, 1u, 0, 0);    // R8 = 1
            emit_op(false, 0, 9, 25, 24, 26u, 0, 0);   // R9 = 26
            emit_op(false, 9, 8, 8, 9, 0u, 0, 0);      // R8 = 1 << 26 (SLL)
            emit_op(false, 0, 24, 4, 24, 0x5F7u, 5, 1); // kM3dIndexFirst = R4
            emit_op(false, 0, 24, 5, 24, 0x50Du, 5, 1); // kM3dGlobalBaseVertex = R5
            emit_op(false, 0, 24, 6, 24, 0x50Eu, 5, 1); // kM3dGlobalBaseInstance = R6
            if (with_hle_cb) {
                emit_op(false, 0, 7, 25, 24, 0x640u, 0, 0);
                emit_op(false, 0, 24, 7, 24, 0x8E3u, 5, 1);
                emit_op(false, 0, 24, 5, 24, 0x8E4u, 5, 1);
                emit_op(false, 0, 24, 6, 24, 0x8E4u, 5, 1);
            }
            emit_op(false, 23, 24, 3, 24, 5u, 0, 0);   // LOOP(R3, +5)
            emit_op(false, 0, 24, 1, 24, 0x586u, 5, 1); // kM3dDrawBegin = R1
            emit_op(false, 0, 24, 2, 24, 0x5F8u, 5, 1); // kM3dIndexCount = R2
            emit_op(false, 0, 24, 24, 24, 0x585u, 5, 1); // kM3dDrawEnd = 0
            emit_op(false, 14, 1, 1, 8, 0u, 0, 0);     // R1 = R1 | (1 << 26)
            emit_op(false, 0, 24, 24, 24, 0x50Du, 5, 1); // clear BaseVertex
            if (with_hle_cb) {
                emit_op(false, 0, 24, 24, 24, 0x50Eu, 5, 1); // clear BaseInstance
                emit_op(false, 0, 24, 7, 24, 0x8E3u, 5, 1);
                emit_op(false, 0, 24, 24, 24, 0x8E4u, 5, 1);
                emit_op(true,  0, 24, 24, 24, 0x8E4u, 5, 1);
            } else {
                emit_op(true,  0, 24, 24, 24, 0x50Eu, 5, 1); // clear BaseInstance (end_next)
            }
            emit_op(false, 0, 24, 24, 24, 0, 0, 0);    // delay slot nop
            return mp;
        };
        auto mp_ea0 = encode_loop_draw_macro(true);
        auto mp_e52 = encode_loop_draw_macro(false);
        const uint32_t e52_pc = static_cast<uint32_t>(mp_ea0.size() / 3u);
        std::vector<uint32_t> pb2;
        pb2.push_back(pkt3d(0x000u, 1u, 1u)); pb2.push_back(0x0000C797u);
        pb2.push_back(pkt3d(0x045u, 1u, 1u)); pb2.push_back(0u);
        pb2.push_back(pkt3d(0x046u, static_cast<uint32_t>(mp_ea0.size()), 3u));
        pb2.insert(pb2.end(), mp_ea0.begin(), mp_ea0.end());
        pb2.push_back(pkt3d(0x046u, static_cast<uint32_t>(mp_e52.size()), 3u));
        pb2.insert(pb2.end(), mp_e52.begin(), mp_e52.end());
        pb2.push_back(pkt3d(0x047u, 1u, 1u)); pb2.push_back(0x50u); // 0xEA0
        pb2.push_back(pkt3d(0x048u, 1u, 1u)); pb2.push_back(0u);
        pb2.push_back(pkt3d(0x047u, 1u, 1u)); pb2.push_back(0x29u); // 0xE52
        pb2.push_back(pkt3d(0x048u, 1u, 1u)); pb2.push_back(e52_pc);
        pb2.push_back(pkt3d(0x8E0u, 4u, 1u));
        pb2.push_back(2048u); pb2.push_back(static_cast<uint32_t>(kDrvCbVa >> 32));
        pb2.push_back(static_cast<uint32_t>(kDrvCbVa & 0xFFFFFFFFu)); pb2.push_back(0x10u);
        pb2.push_back(pkt3d(0x904u, 1u, 1u)); pb2.push_back(1u);
        pb2.push_back(pkt3d(0x8E4u, 1u, 1u)); pb2.push_back(kMarkerWord ^ 2u);
        pb2.push_back(pkt3d(0x5F2u, 2u, 1u));
        pb2.push_back(static_cast<uint32_t>((base + 0x7000ull) >> 32));
        pb2.push_back(static_cast<uint32_t>((base + 0x7000ull) & 0xFFFFFFFFu));
        pb2.push_back(pkt3d(0x5F6u, 1u, 1u)); pb2.push_back(1u);
        // 0xEA0 inst=0 (must emit 0 draws), inst=1, inst=3:
        pb2.push_back(pkt3d(0xEA0u, 1u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt3d(0xEA1u, 5u, 3u)); pb2.push_back(9u); pb2.push_back(0u); pb2.push_back(0u); pb2.push_back(5u); pb2.push_back(6u);
        pb2.push_back(pkt3d(0xEA0u, 1u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt3d(0xEA1u, 5u, 3u)); pb2.push_back(9u); pb2.push_back(1u); pb2.push_back(3u); pb2.push_back(11u); pb2.push_back(22u);
        pb2.push_back(pkt3d(0xEA0u, 1u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt3d(0xEA1u, 5u, 3u)); pb2.push_back(15u); pb2.push_back(3u); pb2.push_back(12u); pb2.push_back(33u); pb2.push_back(44u);
        // 0xE52 inst=0 (must emit 0 draws), inst=4:
        pb2.push_back(pkt3d(0xE52u, 1u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt3d(0xE53u, 5u, 3u)); pb2.push_back(18u); pb2.push_back(0u); pb2.push_back(0u); pb2.push_back(7u); pb2.push_back(8u);
        pb2.push_back(pkt3d(0xE52u, 1u, 1u)); pb2.push_back(4u);
        pb2.push_back(pkt3d(0xE53u, 5u, 3u)); pb2.push_back(18u); pb2.push_back(4u); pb2.push_back(27u); pb2.push_back(55u); pb2.push_back(66u);
        pb2.push_back(pkt3d(0x8E3u, 1u, 1u)); pb2.push_back(0u);

        hfe = std::make_unique<Stage1FrontEnd>();
        hfe->Init(&ubo, 256u);
        hfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        hfe->BeginFrame(0u);
        hfe->SelectChannel(0);
        hfe->ProcessPushbuffer(pb2.data(), pb2.size());
        CHECK(hfe->Draws().size() == 3u);
        CHECK(hfe->Draws()[0].vertex_count == 9u && hfe->Draws()[0].instance_count == 1u &&
              hfe->Draws()[0].first_vertex == 3u && hfe->Draws()[0].first_instance == 22u &&
              hfe->DrawResourcesList()[0].base_vertex == 11 &&
              hfe->DrawResourcesList()[0].hle_bv_off == 0x640u && hfe->DrawResourcesList()[0].hle_bi_off == 0x644u);
        CHECK(hfe->Draws()[1].vertex_count == 15u && hfe->Draws()[1].instance_count == 3u &&
              hfe->Draws()[1].first_vertex == 12u && hfe->Draws()[1].first_instance == 44u &&
              hfe->DrawResourcesList()[1].base_vertex == 33 &&
              hfe->DrawResourcesList()[0].CbufGpuVa(0, 0) == hfe->DrawResourcesList()[1].CbufGpuVa(0, 0));
        CHECK(hfe->Draws()[2].vertex_count == 18u && hfe->Draws()[2].instance_count == 4u &&
              hfe->Draws()[2].first_vertex == 27u && hfe->Draws()[2].first_instance == 66u &&
              hfe->DrawResourcesList()[2].base_vertex == 55 &&
              hfe->DrawResourcesList()[2].hle_bv_off == UINT32_MAX);
        hfe->EndFrame();

        // 5-param indexed+IB draw macro (0xE04 style, dk=4, fast=1):
        // p0=topo, p1=ib_hi, p2=ib_lo, p3=ib_fmt, p4=index_count
        std::vector<uint32_t> mp_e04;
        {
            auto emit_op = [&](bool end_next, uint32_t op0, uint32_t dst0, uint32_t src0a, uint32_t src0b,
                               uint32_t imm0, uint32_t m0, uint32_t e0) {
                uint32_t w[3]{};
                Mme64Interpreter::EncodeInsn(w, end_next, op0, dst0, src0a, src0b, imm0, m0, e0);
                mp_e04.push_back(w[2]);
                mp_e04.push_back(w[1]);
                mp_e04.push_back(w[0]);
            };
            emit_op(false, 0, 24, 28, 24, 0x586u, 5, 1); // kM3dDrawBegin = p0
            emit_op(false, 0, 24, 28, 24, 0x5F2u, 5, 1); // kM3dIndexAddrHi = p1
            emit_op(false, 0, 24, 28, 24, 0x5F3u, 5, 1); // kM3dIndexAddrLo = p2
            emit_op(false, 0, 24, 28, 24, 0x5F6u, 5, 1); // kM3dIndexFormat = p3
            emit_op(false, 0, 24, 24, 24, 0x5F7u, 5, 1); // kM3dIndexFirst = 0
            emit_op(false, 0, 24, 28, 24, 0x5F8u, 5, 1); // kM3dIndexCount = p4
            emit_op(true,  0, 24, 24, 24, 0x585u, 5, 1); // kM3dDrawEnd = 0
            emit_op(false, 0, 24, 24, 24, 0, 0, 0);      // delay slot nop
        }
        std::vector<uint32_t> pb3;
        pb3.push_back(pkt3d(0x000u, 1u, 1u)); pb3.push_back(0x0000C797u);
        pb3.push_back(pkt3d(0x045u, 1u, 1u)); pb3.push_back(0u);
        pb3.push_back(pkt3d(0x046u, static_cast<uint32_t>(mp_e04.size()), 3u));
        pb3.insert(pb3.end(), mp_e04.begin(), mp_e04.end());
        pb3.push_back(pkt3d(0x047u, 1u, 1u)); pb3.push_back(2u); // slot 2 -> 0xE04
        pb3.push_back(pkt3d(0x048u, 1u, 1u)); pb3.push_back(0u);
        const uint64_t ib_va1 = base + 0x7100ull;
        const uint64_t ib_va2 = base + 0x7200ull;
        pb3.push_back(pkt3d(0xE04u, 1u, 1u)); pb3.push_back(4u);
        pb3.push_back(pkt3d(0xE05u, 4u, 3u));
        pb3.push_back(static_cast<uint32_t>(ib_va1 >> 32)); pb3.push_back(static_cast<uint32_t>(ib_va1 & 0xFFFFFFFFu));
        pb3.push_back(1u); pb3.push_back(36u);
        pb3.push_back(pkt3d(0xE04u, 1u, 1u)); pb3.push_back(4u);
        pb3.push_back(pkt3d(0xE05u, 4u, 3u));
        pb3.push_back(static_cast<uint32_t>(ib_va2 >> 32)); pb3.push_back(static_cast<uint32_t>(ib_va2 & 0xFFFFFFFFu));
        pb3.push_back(2u); pb3.push_back(48u);
        pb3.push_back(pkt3d(0x8E3u, 1u, 1u)); pb3.push_back(0u);

        hfe = std::make_unique<Stage1FrontEnd>();
        hfe->Init(&ubo, 256u);
        hfe->SetGpuVaMapper([](uint64_t address, void*) -> uint8_t* {
            return address >= base && address - base < guest.size() ? guest.data() + address - base : nullptr;
        }, nullptr);
        hfe->BeginFrame(0u);
        hfe->SelectChannel(0);
        hfe->ProcessPushbuffer(pb3.data(), pb3.size());
        CHECK(hfe->Draws().size() == 2u);
        CHECK(hfe->Draws()[0].vertex_count == 36u && hfe->Draws()[0].instance_count == 1u &&
              hfe->Draws()[0].first_vertex == 0u &&
              hfe->DrawResourcesList()[0].ib_gpu_va == ib_va1 && hfe->DrawResourcesList()[0].ib_format == 1u);
        CHECK(hfe->Draws()[1].vertex_count == 48u && hfe->Draws()[1].instance_count == 1u &&
              hfe->Draws()[1].first_vertex == 0u &&
              hfe->DrawResourcesList()[1].ib_gpu_va == ib_va2 && hfe->DrawResourcesList()[1].ib_format == 2u);
        hfe->EndFrame();
    }
    {
        // Regression: 16-slot daisy-chained dependent QMD fence ring across > 5,000 compute QMDs
        // (with clustered/non-contiguous 256B-aligned addresses that overflowed the old 4096-slot
        // 64-probe table) + ADD+1 QMD reductions across two interleaved queues must drop 0 QMDs,
        // keep exact fence semaphore progression, and never lose reduction increments.
        constexpr uint64_t kQmdBase = 0x10000000ull;
        constexpr size_t kQmdMemSz = 4u * 1024u * 1024u; // 4 MiB arena
        std::vector<uint8_t> qmem(kQmdMemSz, 0u);
        struct QmdMemCtx {
            uint8_t* ptr;
            uint64_t base;
            size_t sz;
            uint64_t fence_addr[2];
            uint32_t fence_val[2];
            uint64_t red_addr[2];
            uint32_t red_val[2];
        } qctx{qmem.data(), kQmdBase, qmem.size(),
               {kQmdBase + 0x2000ull, kQmdBase + 0x2010ull}, {0u, 0u},
               {kQmdBase + 0x2100ull, kQmdBase + 0x2110ull}, {0u, 0u}};

        auto q_fe = std::make_unique<Stage1FrontEnd>();
        DeviceBumpBuffer q_ubo;
        q_fe->Init(&q_ubo, 256u);
        q_fe->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
            auto* c = static_cast<QmdMemCtx*>(u);
            if (addr >= c->base && addr - c->base < c->sz) return c->ptr + (addr - c->base);
            return nullptr;
        }, &qctx);
        q_fe->SetSemaphoreCallback([](uint64_t va, uint32_t payload, bool, ReleasePoint, void* u) {
            auto* c = static_cast<QmdMemCtx*>(u);
            for (int q = 0; q < 2; ++q) {
                if (va == c->fence_addr[q]) c->fence_val[q] = payload;
                if (va == c->red_addr[q]) c->red_val[q] = payload;
            }
            if (va >= c->base && va + 4ull - c->base <= c->sz) {
                std::memcpy(c->ptr + (va - c->base), &payload, 4u);
            }
        }, &qctx);

        auto write_qmd = [&](uint64_t addr, const uint32_t w[64]) {
            CHECK(addr >= kQmdBase && addr + 256ull - kQmdBase <= kQmdMemSz);
            std::memcpy(qmem.data() + (addr - kQmdBase), w, 256u);
        };
        auto pkt_sc1 = [](uint32_t method, uint32_t count, uint32_t mode) {
            return (mode << 29) | (count << 16) | (1u << 13) | method;
        };
        // Initialize 16-slot fence QMD ring for queue 1
        constexpr uint64_t kRingBase = kQmdBase + 0x4000ull;
        uint32_t ring_seq = 0u;
        auto prep_fence = [&](uint32_t slot, uint32_t seq) {
            uint32_t w[64]{};
            const uint64_t next_addr = kRingBase + static_cast<uint64_t>((slot + 1u) & 15u) * 256ull;
            w[4] = (2u << 14); // init_deps = 2 (prev fence + PCAS2(3) / self)
            w[15] = static_cast<uint32_t>(next_addr >> 8);
            w[16] = 1u | (4u << 1); // dep_en=1, act=4 (DECREMENT_DEPENDENCY)
            w[18] = 0x30u; // QMD v3.0
            w[24] = static_cast<uint32_t>(qctx.fence_addr[1]);
            w[25] = (1u << 23) | (1u << 30) | static_cast<uint32_t>(qctx.fence_addr[1] >> 32);
            w[26] = seq;
            write_qmd(kRingBase + static_cast<uint64_t>(slot) * 256ull, w);
        };
        for (uint32_t s = 0u; s < 16u; ++s) prep_fence(s, 0u);

        q_fe->BeginFrame(0u);
        q_fe->SelectChannel(1);
        std::vector<uint32_t> qpb;
        qpb.push_back(pkt_sc1(0x000u, 1u, 1u));
        qpb.push_back(0x0000C7C0u);
        q_fe->ProcessPushbuffer(qpb.data(), qpb.size());

        // Match the real 16-slot ring protocol: slot[c] loads init_deps=2, each compute QMD
        // brackets (+1, -1), and end-of-batch sends PCAS2(action=7) (-1). Pre-seed slot[0] once
        // for the bootstrap slot[-1] -> slot[0] link.
        qpb.assign({pkt_sc1(0x0ADu, 1u, 1u), static_cast<uint32_t>(kRingBase >> 8), pkt_sc1(0x0B0u, 7u, 4u)});
        q_fe->ProcessPushbuffer(qpb.data(), qpb.size());

        // Emit 5,500 compute QMDs across 550 fence cycles (10 QMDs per fence), using distinct
        // 256B-aligned QMD addresses with stride 512B across a 3 MiB window (> old 4096 cap)
        // plus ADD+1 reduction on both queues.
        constexpr uint32_t kCycles = 550u;
        constexpr uint32_t kQmdsPerCycle = 10u;
        uint32_t expected_q1_red = 0u;
        uint32_t expected_q0_red = 0u;
        uint32_t next_q0_idx = 0u;
        for (uint32_t c = 0u; c < kCycles; ++c) {
            const uint32_t fslot = c & 15u;
            const uint64_t faddr = kRingBase + static_cast<uint64_t>(fslot) * 256ull;
            ++ring_seq;
            prep_fence(fslot, ring_seq);

            qpb.clear();
            q_fe->SelectChannel(1);
            // Schedule fence QMD (action=3)
            qpb.push_back(pkt_sc1(0x0ADu, 1u, 1u));
            qpb.push_back(static_cast<uint32_t>(faddr >> 8));
            qpb.push_back(pkt_sc1(0x0B0u, 3u, 4u));
            for (uint32_t k = 0u; k < kQmdsPerCycle; ++k) {
                const uint32_t global_idx = c * kQmdsPerCycle + k;
                // Mix low/mid bits so addresses span > 4096 distinct slots with clustering.
                const uint64_t qaddr = kQmdBase + 0x10000ull +
                                       static_cast<uint64_t>(global_idx) * 512ull;
                uint32_t w[64]{};
                w[15] = static_cast<uint32_t>(faddr >> 8);
                w[16] = 1u | (4u << 1); // dep_en=1, act=4 (DECREMENT_DEPENDENCY on fence QMD)
                w[18] = 0x30u;
                w[24] = static_cast<uint32_t>(qctx.red_addr[1]);
                w[25] = (1u << 23) | (1u << 26) | (1u << 30) | static_cast<uint32_t>(qctx.red_addr[1] >> 32);
                w[26] = 1u; // ADD +1
                write_qmd(qaddr, w);
                // Increment fence dependency (+1)
                qpb.push_back(pkt_sc1(0x0ADu, 1u, 1u));
                qpb.push_back(static_cast<uint32_t>(faddr >> 8));
                qpb.push_back(pkt_sc1(0x0B0u, 12u, 4u));
                // Launch compute QMD (action=3)
                qpb.push_back(pkt_sc1(0x0ADu, 1u, 1u));
                qpb.push_back(static_cast<uint32_t>(qaddr >> 8));
                qpb.push_back(pkt_sc1(0x0B0u, 3u, 4u));
                ++expected_q1_red;
            }
            // End-of-batch decrement on current fence QMD (pairs with previous fence's chain dec)
            qpb.push_back(pkt_sc1(0x0ADu, 1u, 1u));
            qpb.push_back(static_cast<uint32_t>(faddr >> 8));
            qpb.push_back(pkt_sc1(0x0B0u, 7u, 4u));
            q_fe->ProcessPushbuffer(qpb.data(), qpb.size());

            // Also interleave queue 0 ADD+1 QMD reductions every cycle
            q_fe->SelectChannel(0);
            std::vector<uint32_t> q0pb;
            if (c == 0u) {
                q0pb.push_back(pkt_sc1(0x000u, 1u, 1u));
                q0pb.push_back(0x0000C7C0u);
            }
            const uint64_t q0addr = kQmdBase + 0x300000ull + static_cast<uint64_t>(next_q0_idx++ & 1023u) * 256ull;
            uint32_t w0[64]{};
            w0[18] = 0x30u;
            w0[24] = static_cast<uint32_t>(qctx.red_addr[0]);
            w0[25] = (1u << 23) | (1u << 26) | (1u << 30) | static_cast<uint32_t>(qctx.red_addr[0] >> 32);
            w0[26] = 1u;
            write_qmd(q0addr, w0);
            q0pb.push_back(pkt_sc1(0x0ADu, 1u, 1u));
            q0pb.push_back(static_cast<uint32_t>(q0addr >> 8));
            q0pb.push_back(pkt_sc1(0x0B0u, 3u, 4u));
            q_fe->ProcessPushbuffer(q0pb.data(), q0pb.size());
            ++expected_q0_red;
        }
        q_fe->EndFrame();
        CHECK(qctx.fence_val[1] == ring_seq);
        CHECK(qctx.red_val[1] == expected_q1_red);
        CHECK(qctx.red_val[0] == expected_q0_red);
    }
    {
        // Regression: sem_table_ high-cardinality churn (> 8,192 distinct addresses) must grow
        // instead of wiping active ADD+1 reduction counters back to stale guest RAM.
        constexpr uint64_t kSemBase = 0x20000000ull;
        constexpr uint64_t kCounterVa = kSemBase + 0x100ull;
        std::vector<uint8_t> smem(128u * 1024u, 0u);
        uint32_t last_counter = 0u;
        auto s_fe = std::make_unique<Stage1FrontEnd>();
        DeviceBumpBuffer s_ubo;
        s_fe->Init(&s_ubo, 256u);
        s_fe->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
            auto* m = static_cast<std::vector<uint8_t>*>(u);
            if (addr >= kSemBase && addr - kSemBase < m->size()) return m->data() + (addr - kSemBase);
            return nullptr;
        }, &smem);
        s_fe->SetSemaphoreCallback([](uint64_t va, uint32_t pay, bool, ReleasePoint, void* u) {
            if (va == kCounterVa) *static_cast<uint32_t*>(u) = pay;
        }, &last_counter);
        s_fe->BeginFrame(0u);
        s_fe->SelectChannel(0);
        auto pkt_h = [](uint32_t m, uint32_t c, uint32_t mode) { return (mode << 29) | (c << 16) | m; };
        std::vector<uint32_t> spb;
        spb.push_back(pkt_h(0x000u, 1u, 1u));
        spb.push_back(0x0000C7C0u);
        // NOTE: deliberately do NOT write kCounterVa into smem via the callback so any wipe of
        // sem_table_ immediately loses all accumulated increments!
        uint32_t expected = 0u;
        for (uint32_t i = 0u; i < 10000u; ++i) {
            const uint64_t unique_va = kSemBase + 0x100000ull + static_cast<uint64_t>(i) * 16ull;
            spb.push_back(pkt_h(0x017u, 4u, 1u));
            spb.push_back(static_cast<uint32_t>(unique_va));
            spb.push_back(static_cast<uint32_t>(unique_va >> 32));
            spb.push_back(i + 1u);
            spb.push_back(0u);
            spb.push_back(pkt_h(0x01Bu, 1u, 1u)); // RELEASE (mode=1, 32-bit arg)
            spb.push_back(1u | (1u << 20));
            // ADD +1 reduction to kCounterVa (op=6, red_op=5 IADD -> ADD, unsigned=bit31)
            spb.push_back(pkt_h(0x017u, 4u, 1u));
            spb.push_back(static_cast<uint32_t>(kCounterVa));
            spb.push_back(static_cast<uint32_t>(kCounterVa >> 32));
            spb.push_back(1u);
            spb.push_back(0u);
            spb.push_back(pkt_h(0x01Bu, 1u, 1u));
            spb.push_back(6u | (1u << 20) | (5u << 27) | (1u << 31));
            ++expected;
        }
        s_fe->ProcessPushbuffer(spb.data(), spb.size());
        s_fe->EndFrame();
        CHECK(last_counter == expected);
    }
    {
        // Regression: same-frame first-use GPU-written scratch/counter buffer zeroed via I2M
        // between two compute dispatches with an EMPTY start-of-frame SetGpuWrittenFilter MUST
        // emit a chronological GpuCopyKind::InlineBufferWrite at before_compute_index == 1.
        constexpr uint64_t kI2mBase = 0x30000000ull;
        constexpr uint64_t kCountersVa = kI2mBase + 0x2a80ull;
        std::vector<uint8_t> mem(64u * 1024u, 0xABu);
        auto c_fe = std::make_unique<Stage1FrontEnd>();
        DeviceBumpBuffer c_ubo;
        c_fe->Init(&c_ubo, 256u);
        c_fe->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
            auto* m = static_cast<std::vector<uint8_t>*>(u);
            if (addr >= kI2mBase && addr - kI2mBase < m->size()) return m->data() + (addr - kI2mBase);
            return nullptr;
        }, &mem);
        // Deliberately leave SetGpuWrittenFilter empty (simulates first frame using a new BVH buffer).
        c_fe->SetGpuWrittenFilter(nullptr, false, 0ull, 0ull, nullptr, 0u);
        c_fe->BeginFrame(0u);
        c_fe->SelectChannel(0);
        auto pkt1 = [](uint32_t m, uint32_t c, uint32_t mode) { return (mode << 29) | (c << 16) | (1u << 13) | m; };
        std::vector<uint32_t> pb = {
            pkt1(0x000u, 1u, 1u), 0x0000C7C0u,
            pkt1(0x0C8u + 18u, 1u, 1u), (32u << 16) | 0x30u,
            pkt1(0x0C8u + 19u, 1u, 1u), (1u << 16) | 1u,
            pkt1(0x0C8u + 48u, 1u, 1u), static_cast<uint32_t>(kI2mBase + 0x1000u),
            pkt1(0x0C8u + 49u, 1u, 1u), 0u,
            pkt1(0x0A7u, 1u, 1u), (1u << 24),
            // CS[0]
            pkt1(0x0C8u + 12u, 3u, 1u), 1u, 1u, 1u,
            pkt1(0x107u, 1u, 1u), 0u,
            // I2M zeroing 44 bytes (11 words) at kCountersVa between CS[0] and CS[1]
            pkt1(0x060u, 4u, 1u), 44u, 1u, static_cast<uint32_t>(kCountersVa >> 32), static_cast<uint32_t>(kCountersVa),
            pkt1(0x06Cu, 1u, 1u), 1u,
            pkt1(0x06Du, 11u, 3u), 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            // CS[1]
            pkt1(0x0C8u + 12u, 3u, 1u), 3u, 1u, 1u,
            pkt1(0x107u, 1u, 1u), 0u,
        };
        c_fe->ProcessPushbuffer(pb.data(), pb.size());
        c_fe->EndFrame();
        CHECK(c_fe->Computes().size() == 2u);
        bool found_zero_copy = false;
        for (const auto& gp : c_fe->GpuCopies()) {
            if (gp.kind == GpuCopyKind::InlineBufferWrite &&
                gp.dst_va == kCountersVa &&
                gp.copy_bytes == 44u &&
                gp.before_compute_index == 1u) {
                found_zero_copy = true;
                CHECK(gp.src_va + 44u <= c_fe->InlineCopyData().size());
                for (uint32_t b = 0u; b < 44u; ++b) {
                    CHECK(c_fe->InlineCopyData()[gp.src_va + b] == 0u);
                }
            }
        }
        CHECK(found_zero_copy);
    }

    // Regression test: IsInlineCbuf() 15-bit bloom collision must NOT snapshot unrelated UBOs
    // too early (prevents stale F-2 shadow-matrix flicker in motion).
    {
        constexpr uint64_t kColBase = 0x100000ull;
        constexpr uint64_t kAddrA = 0x128000ull;
        constexpr uint64_t kAddrB = kAddrA ^ 0x800800ull; // 0x928800, same 15-bit bloom hash
        const uint32_t hA = static_cast<uint32_t>(((kAddrA >> 8) ^ (kAddrA >> 20)) & 0x7FFFu);
        const uint32_t hB = static_cast<uint32_t>(((kAddrB >> 8) ^ (kAddrB >> 20)) & 0x7FFFu);
        CHECK(hA == hB);

        constexpr size_t kColMem = 0x900000u;
        std::vector<uint8_t> cmem(kColMem, 0u);
        auto write_w = [&](uint64_t gva, uint32_t v) {
            std::memcpy(cmem.data() + (gva - kColBase), &v, 4u);
        };
        auto read_host_w = [&](uint64_t hva) -> uint32_t {
            const uint64_t off = hva - ubo.GpuBase();
            uint32_t v = 0u;
            std::memcpy(&v, ubo.MappedBase() + off, 4u);
            return v;
        };
        auto c_fe = std::make_unique<Stage1FrontEnd>();
        c_fe->Init(&ubo, 256u);
        c_fe->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
            auto* m = static_cast<std::vector<uint8_t>*>(u);
            return (addr >= kColBase && addr - kColBase < m->size())
                       ? (m->data() + (addr - kColBase))
                       : nullptr;
        }, &cmem);

        auto bind_cb = [](std::vector<uint32_t>& pb, uint32_t slot, uint64_t va, uint32_t sz) {
            pb.push_back(packet(0x8E0u, 3u)); // kM3dCbSize
            pb.push_back(sz);
            pb.push_back(static_cast<uint32_t>(va >> 32));
            pb.push_back(static_cast<uint32_t>(va));
            pb.push_back(packet(0x904u, 1u)); // VS cbuf bind (slot << 4 | 1)
            pb.push_back((slot << 4) | 1u);
        };
        auto inline_write = [](std::vector<uint32_t>& pb, uint64_t va, uint32_t val) {
            pb.push_back(packet(0x8E0u, 3u));
            pb.push_back(256u);
            pb.push_back(static_cast<uint32_t>(va >> 32));
            pb.push_back(static_cast<uint32_t>(va));
            pb.push_back(packet(0x8E3u, 1u)); // kM3dCbPos
            pb.push_back(0u);
            pb.push_back(packet(0x8E4u, 1u)); // kM3dCbDataFirst
            pb.push_back(val);
        };
        auto emit_draw = [&](std::vector<uint32_t>& pb) {
            pb.push_back(packet(0x35Eu, 1u));
            pb.push_back(3u);
            pb.push_back(packet(0x586u, 1u));
            pb.push_back(4u);
            pb.push_back(packet(0x585u, 1u));
            pb.push_back(0u);
        };
        auto flush_deferred = [&](Stage1FrontEnd& fe) {
            for (const auto& dr : fe.DrawResourcesList()) {
                DrawCbufBlock* blk = dr.cbufs;
                if (!blk) continue;
                for (uint32_t st = 0; st < 3u; ++st) {
                    uint32_t pend = blk->guest_mask[st] & ~blk->valid_mask[st];
                    while (pend != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(pend));
                        pend &= pend - 1u;
                        auto& entry = blk->Entry(st, sl);
                        const uint8_t* src = cmem.data() + (entry.guest_va - kColBase);
                        uint64_t hva = 0ull;
                        CHECK(ubo.PushCopy(src, entry.size ? entry.size : 256u, 256u, &hva));
                        entry.host_va = hva;
                        blk->valid_mask[st] |= (1u << sl);
                    }
                }
            }
        };

        // 1) Same frame: inline write A, bind A & B, draw, mutate BOTH in guest RAM, flush deferred.
        //    A must keep inline-snapshotted 0xAAAA0001; B must defer and capture mutated 0xBBBB0002.
        write_w(kAddrA, 0xAAAA0000u);
        write_w(kAddrB, 0xBBBB0001u);
        {
            std::vector<uint32_t> pb = {packet(0x000u, 1u), 0xC797u,
                                        packet(0x200u, 6u), 0u, static_cast<uint32_t>(kColBase), 64u, 64u, 0xD5u, 0u,
                                        packet(0x487u, 1u), 1u};
            inline_write(pb, kAddrA, 0xAAAA0001u);
            bind_cb(pb, 2u, kAddrA, 256u);
            bind_cb(pb, 3u, kAddrB, 256u);
            emit_draw(pb);
            c_fe->BeginFrame(0u);
            c_fe->SelectChannel(0);
            c_fe->ProcessPushbuffer(pb.data(), pb.size());
            c_fe->EndFrame();
            write_w(kAddrA, 0xAAAA9999u);
            write_w(kAddrB, 0xBBBB0002u);
            flush_deferred(*c_fe);
            const auto& blk = *c_fe->DrawResourcesList()[0].cbufs;
            CHECK(read_host_w(blk.Entry(0u, 2u).host_va) == 0xAAAA0001u);
            CHECK(read_host_w(blk.Entry(0u, 3u).host_va) == 0xBBBB0002u);
        }

        // 2) Next frame (prev generation): A still snapshots inline, B still defers!
        write_w(kAddrA, 0xAAAA0010u);
        write_w(kAddrB, 0xBBBB0010u);
        {
            std::vector<uint32_t> pb;
            bind_cb(pb, 2u, kAddrA, 256u);
            bind_cb(pb, 3u, kAddrB, 256u);
            emit_draw(pb);
            c_fe->BeginFrame(0u);
            c_fe->ProcessPushbuffer(pb.data(), pb.size());
            c_fe->EndFrame();
            write_w(kAddrA, 0xAAAA0019u);
            write_w(kAddrB, 0xBBBB0019u);
            flush_deferred(*c_fe);
            const auto& blk = *c_fe->DrawResourcesList()[0].cbufs;
            CHECK(read_host_w(blk.Entry(0u, 2u).host_va) == 0xAAAA0010u);
            CHECK(read_host_w(blk.Entry(0u, 3u).host_va) == 0xBBBB0019u);
        }

        // 3) Second rollover (expired after 2 frames): A is now deferred too!
        write_w(kAddrA, 0xAAAA0020u);
        write_w(kAddrB, 0xBBBB0020u);
        {
            std::vector<uint32_t> pb;
            bind_cb(pb, 2u, kAddrA, 256u);
            bind_cb(pb, 3u, kAddrB, 256u);
            emit_draw(pb);
            c_fe->BeginFrame(0u);
            c_fe->ProcessPushbuffer(pb.data(), pb.size());
            c_fe->EndFrame();
            write_w(kAddrA, 0xAAAA0029u);
            write_w(kAddrB, 0xBBBB0029u);
            flush_deferred(*c_fe);
            const auto& blk = *c_fe->DrawResourcesList()[0].cbufs;
            CHECK(read_host_w(blk.Entry(0u, 2u).host_va) == 0xAAAA0029u);
            CHECK(read_host_w(blk.Entry(0u, 3u).host_va) == 0xBBBB0029u);
        }

        // 4) Two genuinely colliding inline writes (A and B) in the same frame: BOTH preserved inline!
        write_w(kAddrA, 0x11110000u);
        write_w(kAddrB, 0x22220000u);
        {
            std::vector<uint32_t> pb;
            inline_write(pb, kAddrA, 0x11110001u);
            inline_write(pb, kAddrB, 0x22220002u);
            bind_cb(pb, 2u, kAddrA, 256u);
            bind_cb(pb, 3u, kAddrB, 256u);
            emit_draw(pb);
            c_fe->BeginFrame(0u);
            c_fe->ProcessPushbuffer(pb.data(), pb.size());
            c_fe->EndFrame();
            write_w(kAddrA, 0x99990001u);
            write_w(kAddrB, 0x99990002u);
            flush_deferred(*c_fe);
            const auto& blk = *c_fe->DrawResourcesList()[0].cbufs;
            CHECK(read_host_w(blk.Entry(0u, 2u).host_va) == 0x11110001u);
            CHECK(read_host_w(blk.Entry(0u, 3u).host_va) == 0x22220002u);
        }
    }
    // Pre-allocated fast 0x6D inline-copy path tests: aligned multi-word upload, non-4B tail,
    // interrupted upload, and mid-upload compute/draw boundary.
    {
        constexpr uint64_t kI2mBase = 0x100000ull;
        constexpr uint64_t kDstVa = 0x140000ull;
        constexpr uint64_t kQmdVa = 0x150000ull;
        std::vector<uint8_t> mem(0x80000u, 0u);
        auto pkt_sc = [](uint32_t m, uint32_t c, uint32_t subch, uint32_t mode = 1u) {
            return (mode << 29) | (c << 16) | ((subch & 7u) << 13) | m;
        };
        auto setup_fe = [&]() {
            auto f = std::make_unique<Stage1FrontEnd>();
            f->Init(&ubo, 256u);
            f->SetGpuVaMapper([](uint64_t addr, void* u) -> uint8_t* {
                auto* m = static_cast<std::vector<uint8_t>*>(u);
                return (addr >= kI2mBase && addr - kI2mBase < m->size())
                           ? (m->data() + (addr - kI2mBase))
                           : nullptr;
            }, &mem);
            f->SetGpuVaSpanMapper([](uint64_t addr, uint64_t* cg, void* u) -> uint8_t* {
                auto* m = static_cast<std::vector<uint8_t>*>(u);
                if (addr < kI2mBase || addr - kI2mBase >= m->size()) {
                    *cg = 0ull;
                    return nullptr;
                }
                const uint64_t off = addr - kI2mBase;
                *cg = m->size() - off;
                return m->data() + off;
            }, &mem);
            return f;
        };
        // Seed a minimal valid compute QMD so computes_ becomes non-empty (arms record_inline_copy).
        uint32_t qmd[64]{};
        qmd[8] = 0x400u;
        qmd[12] = 1u;
        qmd[13] = (1u << 16) | 1u;
        qmd[18] = (1u << 16);
        qmd[19] = (1u << 16) | 1u;
        std::memcpy(mem.data() + (kQmdVa - kI2mBase), qmd, sizeof(qmd));

        auto launch_cs = [&](std::vector<uint32_t>& pb) {
            pb.push_back(pkt_sc(0x0ADu, 1u, 1u)); pb.push_back(static_cast<uint32_t>(kQmdVa >> 8));
            pb.push_back(pkt_sc(0x0AFu, 1u, 1u)); pb.push_back(0u);
        };
        auto start_i2m = [&](std::vector<uint32_t>& pb, uint32_t subch, uint64_t dst, uint32_t len) {
            pb.push_back(pkt_sc(0x060u, 5u, subch));
            pb.push_back(len); pb.push_back(1u);
            pb.push_back(static_cast<uint32_t>(dst >> 32)); pb.push_back(static_cast<uint32_t>(dst));
            pb.push_back(len);
            pb.push_back(pkt_sc(0x06Cu, 1u, subch)); pb.push_back(1u);
        };

        // 1) Aligned multi-word upload (16 B) on compute subchannel after a compute launch.
        {
            std::fill(mem.begin(), mem.end(), 0u);
            std::memcpy(mem.data() + (kQmdVa - kI2mBase), qmd, sizeof(qmd));
            auto f = setup_fe();
            f->BeginFrame();
            f->SelectChannel(0);
            std::vector<uint32_t> pb = {
                pkt_sc(0x000u, 1u, 1u), 0xB1C0u,
                pkt_sc(0x582u, 2u, 1u), 0u, 0x300000u,
            };
            launch_cs(pb);
            start_i2m(pb, 1u, kDstVa, 16u);
            const uint32_t w[4] = {0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u};
            pb.push_back(pkt_sc(0x06Du, 4u, 1u, 3u));
            for (uint32_t x : w) pb.push_back(x);
            f->ProcessPushbuffer(pb.data(), pb.size());
            f->EndFrame();
            CHECK(f->Computes().size() == 1u);
            CHECK(f->GpuCopies().size() == 1u);
            const auto& gp = f->GpuCopies()[0];
            CHECK(gp.kind == GpuCopyKind::InlineBufferWrite && gp.dst_va == kDstVa &&
                  gp.copy_bytes == 16u && gp.before_compute_index == 1u);
            CHECK(std::memcmp(f->InlineCopyData().data() + gp.src_va, w, 16u) == 0);
            CHECK(std::memcmp(mem.data() + (kDstVa - kI2mBase), w, 16u) == 0);
        }

        // 2) Non-4B tail (line_len = 10) via word-by-word 0x6D (mode=3 count=1 per word).
        {
            std::fill(mem.begin(), mem.end(), 0u);
            std::memcpy(mem.data() + (kQmdVa - kI2mBase), qmd, sizeof(qmd));
            auto f = setup_fe();
            f->BeginFrame();
            f->SelectChannel(0);
            std::vector<uint32_t> pb = {
                pkt_sc(0x000u, 1u, 1u), 0xB1C0u,
                pkt_sc(0x582u, 2u, 1u), 0u, 0x300000u,
            };
            launch_cs(pb);
            start_i2m(pb, 1u, kDstVa, 10u);
            const uint32_t w[3] = {0x11223344u, 0x55667788u, 0x99AABBCCu};
            for (uint32_t x : w) { pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(x); }
            f->ProcessPushbuffer(pb.data(), pb.size());
            f->EndFrame();
            CHECK(f->GpuCopies().size() == 1u);
            const auto& gp = f->GpuCopies()[0];
            CHECK(gp.copy_bytes == 10u && gp.dst_va == kDstVa);
            CHECK(std::memcmp(f->InlineCopyData().data() + gp.src_va, w, 10u) == 0);
            CHECK(std::memcmp(mem.data() + (kDstVa - kI2mBase), w, 10u) == 0);
            CHECK(mem[kDstVa - kI2mBase + 10u] == 0u);
        }

        // 3) Interrupted upload (8 of 16 bytes written before a new 0x6C starts).
        {
            std::fill(mem.begin(), mem.end(), 0u);
            std::memcpy(mem.data() + (kQmdVa - kI2mBase), qmd, sizeof(qmd));
            auto f = setup_fe();
            f->BeginFrame();
            f->SelectChannel(0);
            std::vector<uint32_t> pb = {
                pkt_sc(0x000u, 1u, 1u), 0xB1C0u,
                pkt_sc(0x582u, 2u, 1u), 0u, 0x300000u,
            };
            launch_cs(pb);
            start_i2m(pb, 1u, kDstVa, 16u);
            const uint32_t w0[2] = {0x01020304u, 0x05060708u};
            for (uint32_t x : w0) { pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(x); }
            start_i2m(pb, 1u, kDstVa + 0x100u, 8u);
            const uint32_t w1[2] = {0xA1A2A3A4u, 0xA5A6A7A8u};
            for (uint32_t x : w1) { pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(x); }
            f->ProcessPushbuffer(pb.data(), pb.size());
            f->EndFrame();
            CHECK(f->GpuCopies().size() == 2u);
            CHECK(f->GpuCopies()[0].copy_bytes == 8u && f->GpuCopies()[0].dst_va == kDstVa);
            CHECK(f->GpuCopies()[1].copy_bytes == 8u && f->GpuCopies()[1].dst_va == kDstVa + 0x100u);
            CHECK(std::memcmp(f->InlineCopyData().data() + f->GpuCopies()[0].src_va, w0, 8u) == 0);
            CHECK(std::memcmp(f->InlineCopyData().data() + f->GpuCopies()[1].src_va, w1, 8u) == 0);
        }

        // 4) Mid-upload compute dispatch boundary splits into two ordered GpuCopyPackets.
        {
            std::fill(mem.begin(), mem.end(), 0u);
            std::memcpy(mem.data() + (kQmdVa - kI2mBase), qmd, sizeof(qmd));
            auto f = setup_fe();
            f->BeginFrame();
            f->SelectChannel(0);
            std::vector<uint32_t> pb = {
                pkt_sc(0x000u, 1u, 1u), 0xB1C0u,
                pkt_sc(0x582u, 2u, 1u), 0u, 0x300000u,
            };
            launch_cs(pb);
            start_i2m(pb, 1u, kDstVa, 16u);
            const uint32_t w[4] = {0x10101010u, 0x20202020u, 0x30303030u, 0x40404040u};
            pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(w[0]);
            pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(w[1]);
            launch_cs(pb);
            pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(w[2]);
            pb.push_back(pkt_sc(0x06Du, 1u, 1u, 3u)); pb.push_back(w[3]);
            f->ProcessPushbuffer(pb.data(), pb.size());
            f->EndFrame();
            CHECK(f->Computes().size() == 2u);
            CHECK(f->GpuCopies().size() == 2u);
            CHECK(f->GpuCopies()[0].before_compute_index == 1u && f->GpuCopies()[0].copy_bytes == 8u);
            CHECK(f->GpuCopies()[1].before_compute_index == 2u && f->GpuCopies()[1].copy_bytes == 8u);
            CHECK(f->GpuCopies()[1].dst_va == kDstVa + 8u);
            CHECK(std::memcmp(f->InlineCopyData().data() + f->GpuCopies()[0].src_va, w, 8u) == 0);
            CHECK(std::memcmp(f->InlineCopyData().data() + f->GpuCopies()[1].src_va, w + 2, 8u) == 0);
        }
    }

}

} // namespace mariachii::stage1_inline_test

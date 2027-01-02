// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

namespace mariachii::replay_detail {

void RunVkSelfTestPart2(VkSelfTestCtx& ctx) {
    MARIACHII_UNPACK_VK_SELF_TEST_CTX(ctx);
    // ---- Pitch-Linear GPU->CPU Readback Self-Test (Linear RT + Fermi2D non-RT + DMA I2B + 2D-Array slices) ----
    {
        constexpr uint64_t kLinRtVa = 0x3100000ull;       // 16x4 RGBA16F pitch-linear RT (pitch=128)
        constexpr uint64_t kBlRtVa = 0x3110000ull;        // 10x4 RGBA16F block-linear RT
        constexpr uint64_t kFermiDstVa = 0x3120000ull;    // non-RT linear dst for Fermi2DBlit (pitch=128)
        constexpr uint64_t kDmaDstVa = 0x3130000ull;      // non-RT linear dst for DmaImageToBuffer (pitch=128)
        constexpr uint64_t kArrVa = 0x3140000ull;         // 10x4x3 RGBA16F 2D-array (layer_stride=0x2000)
        constexpr uint64_t kArrFermiDstVa = 0x3150000ull; // slice 1 via Fermi2DBlit(src_layer=1)
        constexpr uint64_t kArrDmaDstVa = 0x3160000ull;   // slice 2 via DmaImageToBuffer(src_layer=2)
        constexpr uint64_t kArrOffDstVa = 0x3170000ull;   // slice 2 via DmaImageToBuffer(src_va + 2*stride)
        constexpr uint32_t kArrStride = 0x2000u;
        constexpr uint32_t kPitch = 128u;
        constexpr uint32_t kH = 4u;

        std::memset(fastmem + kLinRtVa, 0x33, kPitch * kH);
        std::memset(fastmem + kFermiDstVa, 0x5A, kPitch * kH);
        std::memset(fastmem + kDmaDstVa, 0xA5, kPitch * kH);
        std::memset(fastmem + kArrFermiDstVa, 0x6B, kPitch * kH);
        std::memset(fastmem + kArrDmaDstVa, 0xB6, kPitch * kH);
        std::memset(fastmem + kArrOffDstVa, 0xC9, kPitch * kH);

        rec.BeginFrameSlot(1u);
        fe.BeginFrame(1u);
        const uint32_t pb_rb[] = {
            hdr(0x0000u, 1u, 0u), 0xC797u,
            hdr(0x0000u, 1u, 3u), 0x902Du,
            hdr(0x0000u, 1u, 4u), 0xC7B5u,
            hdr(0x043Eu, 1u, 0u), 0u, // clear_control = full clear
            hdr(0x0487u, 1u, 0u), 1u, // 1 color RT

            // Pass A: Pitch-linear Maxwell3D RGBA16F RT (pitch=128 -> 16x4), clear=(0.5, 1.0, -2.0, 0.25)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kLinRtVa), kPitch, kH, 0xCAu, (1u << 12), 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.5f), f32u(1.0f), f32u(-2.0f), f32u(0.25f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,

            // Pass B: Block-linear RGBA16F RT (10x4), clear=(2.0, -0.5, 0.125, 4.0)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kBlRtVa), 10u, kH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(2.0f), f32u(-0.5f), f32u(0.125f), f32u(4.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,

            // Fermi2DBlit: block-linear kBlRtVa -> non-RT linear kFermiDstVa (pitch=128)
            hdr(0x0080u, 10u, 3u), 0xCAu, 1u, 0u, 1u, 0u, kPitch, 10u, kH, 0u, static_cast<uint32_t>(kFermiDstVa),
            hdr(0x008Cu, 10u, 3u), 0xCAu, 0u, 0u, 1u, 0u, 0u, 10u, kH, 0u, static_cast<uint32_t>(kBlRtVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, 10u, kH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,

            // MaxwellDMA CopyBlockLinearToPitch: kBlRtVa (byte-addressed sw=80, bpp=1) -> kDmaDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kBlRtVa), 0u, static_cast<uint32_t>(kDmaDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // Pass C/D/E: Block-linear 10x4x3 RGBA16F 2D-array (vol_pool_), distinct color per slice!
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kArrVa), 10u, kH, 0xCAu, 0u, 3u, kArrStride / 4u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 0 (and initial all-slice clear)
            hdr(0x0208u, 1u, 0u), 1u,    // rt_base_layer = 1
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(2.0f), f32u(0.0f), f32u(0.5f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 1
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kArrVa + 2u * kArrStride), 10u, kH, 0xCAu, 0u, 1u, kArrStride / 4u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(-4.0f), f32u(0.25f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 2 via slice-offset VA

            // Fermi2DBlit slice 1 of 2D-array -> kArrFermiDstVa (pitch=128)
            hdr(0x0080u, 10u, 3u), 0xCAu, 1u, 0u, 1u, 0u, kPitch, 10u, kH, 0u, static_cast<uint32_t>(kArrFermiDstVa),
            hdr(0x008Cu, 10u, 3u), 0xCAu, 0u, 0u, 3u, 1u, 0u, 10u, kH, 0u, static_cast<uint32_t>(kArrVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, 10u, kH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,

            // MaxwellDMA CopyBlockLinearToPitch slice 2 by src_layer=2 -> kArrDmaDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kArrVa), 0u, static_cast<uint32_t>(kArrDmaDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 3u, 2u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // MaxwellDMA CopyBlockLinearToPitch slice 2 by slice-offset VA -> kArrOffDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kArrVa + 2u * kArrStride), 0u, static_cast<uint32_t>(kArrOffDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,
        };
        fe.ProcessPushbuffer(pb_rb, sizeof(pb_rb) / sizeof(pb_rb[0]), 0x1050000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft_rb = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                               translate_span_ts, false, 0.0, 0ull, false);
        auto check_fp16_rect = [&](const char* label, uint64_t dst_va, uint32_t w_px,
                                   uint16_t e0, uint16_t e1, uint16_t e2, uint16_t e3, uint8_t pad_sentinel) {
            bool ok = ft_rb.ok;
            uint16_t bad[4]{};
            uint32_t bad_x = 0, bad_y = 0;
            uint8_t bad_pad = pad_sentinel;
            for (uint32_t y = 0; y < kH && ok; ++y) {
                const uint8_t* row = fastmem + dst_va + static_cast<size_t>(y) * kPitch;
                for (uint32_t x = 0; x < w_px; ++x) {
                    uint16_t got[4]{};
                    std::memcpy(got, row + x * 8u, 8u);
                    if (got[0] != e0 || got[1] != e1 || got[2] != e2 || got[3] != e3) {
                        std::memcpy(bad, got, 8u);
                        bad_x = x; bad_y = y;
                        ok = false;
                        break;
                    }
                }
                for (uint32_t b = w_px * 8u; b < kPitch && ok; ++b) {
                    if (row[b] != pad_sentinel) {
                        bad_pad = row[b];
                        bad_x = b; bad_y = y;
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: linear readback %s mismatch at (%u,%u) got=[%04x,%04x,%04x,%04x] pad=0x%02x "
                             "(want=[%04x,%04x,%04x,%04x] pad=0x%02x)\n",
                             label, bad_x, bad_y, bad[0], bad[1], bad[2], bad[3], bad_pad, e0, e1, e2, e3, pad_sentinel);
                ++errs;
            }
        };
        // IEEE FP16 bit patterns: 0.5=0x3800, 1.0=0x3C00, -2.0=0xC000, 0.25=0x3400
        check_fp16_rect("LinearM3dRT", kLinRtVa, 16u, 0x3800u, 0x3C00u, 0xC000u, 0x3400u, 0x33u);
        // 2.0=0x4000, -0.5=0xB800, 0.125=0x3000, 4.0=0x4400
        check_fp16_rect("Fermi2D_NonRtDst", kFermiDstVa, 10u, 0x4000u, 0xB800u, 0x3000u, 0x4400u, 0x5Au);
        check_fp16_rect("DmaImageToBuffer_RT", kDmaDstVa, 10u, 0x4000u, 0xB800u, 0x3000u, 0x4400u, 0xA5u);
        // Slice 1: (0.0, 2.0, 0.0, 0.5) -> [0x0000, 0x4000, 0x0000, 0x3800]
        check_fp16_rect("Fermi2D_2DArray_Slice1", kArrFermiDstVa, 10u, 0x0000u, 0x4000u, 0x0000u, 0x3800u, 0x6Bu);
        // Slice 2: (0.0, 0.0, -4.0, 0.25) -> [0x0000, 0x0000, 0xC400, 0x3400]
        check_fp16_rect("DmaI2B_2DArray_Slice2_Layer", kArrDmaDstVa, 10u, 0x0000u, 0x0000u, 0xC400u, 0x3400u, 0xB6u);
        check_fp16_rect("DmaI2B_2DArray_Slice2_OffsetVA", kArrOffDstVa, 10u, 0x0000u, 0x0000u, 0xC400u, 0x3400u, 0xC9u);
        if (errs == 0) {
            std::printf("vk-self-test: LinearM3dRT + Fermi2D(non-RT & 2D-array) + DmaImageToBuffer(RT & 2D-array) readback PASS\n");
        }
    }

    // Sub-test: Partial-scissor clear followed by full-screen clear on same RT (draw_count == 0)
    // followed by a standalone partial-scissor clear on another RT. Verifies strict chronological
    // clear execution on Vulkan (full LOAD_OP_CLEAR must NOT execute before an earlier ClearRectOp).
    {
        constexpr uint64_t kPrtRtVa = 0x3500000ull;   // 64x32 RGBA16F: partial (0,0,0,0) -> full (0,0,0,1)
        constexpr uint64_t kPrtOutVa = 0x3540000ull;  // 64x32 linear readback (pitch = 512)
        constexpr uint64_t kSoloRtVa = 0x3580000ull;  // 64x32 RGBA16F: full (0,0,0,1) -> standalone partial (1,0,0,0)
        constexpr uint64_t kSoloOutVa = 0x35C0000ull; // 64x32 linear readback (pitch = 512)
        constexpr uint32_t kPW = 64u, kPH = 32u, kPPitch = 512u;
        std::memset(fastmem + kPrtOutVa, 0x55, kPPitch * kPH);
        std::memset(fastmem + kSoloOutVa, 0x66, kPPitch * kPH);

        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const uint32_t pb_clr_order[] = {
            // Bind kPrtRtVa (64x32 RGBA16F = 0xCA)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kPrtRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0487u, 1u, 0u), 1u,
            // 1) Partial scissor (0,0)-(32,16) clear to (0,0,0,0)
            hdr(0x0380u, 3u, 0u), 1u, (32u << 16) | 0u, (16u << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(0.0f),
            hdr(0x043Eu, 1u, 0u), 0x101u, // ClearControl: respect_stencil_mask | use_scissor
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // 2) Full scissor (0,0)-(64,32) clear to (0,0,0,1) -> MUST overwrite entire 64x32 including TL (0,0)-(32,16)!
            hdr(0x0380u, 3u, 0u), 1u, (kPW << 16) | 0u, (kPH << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // Read back kPrtRtVa -> kPrtOutVa via MaxwellDMA CopyBlockLinearToPitch
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kPrtRtVa), 0u, static_cast<uint32_t>(kPrtOutVa), 0u, kPPitch, kPW * 8u, kPH,
            hdr(0x01CAu, 6u, 4u), 0u, kPW * 8u, kPH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // Bind kSoloRtVa (64x32 RGBA16F): full clear (0,0,0,1) -> switch away & back -> standalone partial clear (1,0,0,0)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kSoloRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0380u, 3u, 0u), 1u, (kPW << 16) | 0u, (kPH << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kPrtRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kSoloRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0380u, 3u, 0u), 1u, (32u << 16) | 0u, (16u << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(0.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // Read back kSoloRtVa -> kSoloOutVa
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kSoloRtVa), 0u, static_cast<uint32_t>(kSoloOutVa), 0u, kPPitch, kPW * 8u, kPH,
            hdr(0x01CAu, 6u, 4u), 0u, kPW * 8u, kPH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,
        };
        fe.ProcessPushbuffer(pb_clr_order, sizeof(pb_clr_order) / sizeof(pb_clr_order[0]), 0x1060000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft_co = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                               translate_span_ts, false, 0.0, 0ull, false);
        auto chk_px = [&](const char* name, uint64_t va, uint32_t x, uint32_t y,
                          uint16_t e0, uint16_t e1, uint16_t e2, uint16_t e3) {
            uint16_t got[4]{};
            std::memcpy(got, fastmem + va + static_cast<size_t>(y) * kPPitch + x * 8u, 8u);
            if (!ft_co.ok || got[0] != e0 || got[1] != e1 || got[2] != e2 || got[3] != e3) {
                std::fprintf(stderr, "vk-self-test FAIL: %s (%u,%u) got=[%04x,%04x,%04x,%04x] want=[%04x,%04x,%04x,%04x]\n",
                             name, x, y, got[0], got[1], got[2], got[3], e0, e1, e2, e3);
                ++errs;
            }
        };
        // kPrtRtVa: BOTH top-left (inside earlier partial scissor) AND top-right must be (0,0,0,1)
        chk_px("PartialThenFull_TL", kPrtOutVa, 8u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("PartialThenFull_TR", kPrtOutVa, 48u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("PartialThenFull_BR", kPrtOutVa, 48u, 24u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        // kSoloRtVa: top-left must be (1,0,0,0), outside must remain (0,0,0,1)
        chk_px("StandalonePartial_TL", kSoloOutVa, 8u, 4u, 0x3C00u, 0x0000u, 0x0000u, 0x0000u);
        chk_px("StandalonePartial_TR", kSoloOutVa, 48u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("StandalonePartial_BR", kSoloOutVa, 48u, 24u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        if (errs == 0) {
            std::printf("vk-self-test: partial->full & standalone partial-scissor clear ordering PASS\n");
        }
    }

    // Sub-test: #3360 sub-page NativeOrderRanges mark/merge/split/clear + #3272b whole-surface
    // zero RT clear SSBO mirror (exact block-aligned unconditional zero clear zeroes overlapping
    // GPU-written SSBO; padded height or conditional render_enable leaves overlapping SSBO intact).
    {
        // 1) Sub-page NativeOrderRanges invariant check (#3360)
        const std::pair<uint64_t, uint64_t> m0[1] = {{0x4100000ull, 0x400ull}};
        const std::pair<uint64_t, uint64_t> m1[1] = {{0x4100400ull, 0x400ull}};
        const std::pair<uint64_t, uint64_t> hole[1] = {{0x4100200ull, 0x200ull}};
        const std::pair<uint64_t, uint64_t> all[1] = {{0x4100000ull, 0x800ull}};
        rec.MarkNativeOrderRanges(m0, 1u);
        if (!rec.IsNativeOrderRange(0x4100000ull, 0x400ull) || rec.IsNativeOrderRange(0x4100400ull, 0x400ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges sub-page isolation failed\n");
            ++errs;
        }
        rec.MarkNativeOrderRanges(m1, 1u);
        rec.ClearNativeOrderRanges(hole, 1u);
        if (!rec.IsNativeOrderRange(0x4100000ull, 0x200ull) || rec.IsNativeOrderRange(0x4100200ull, 0x200ull) ||
            !rec.IsNativeOrderRange(0x4100400ull, 0x400ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges merge/split failed\n");
            ++errs;
        }
        rec.ClearNativeOrderRanges(all, 1u);
        if (rec.IsNativeOrderRange(0x4100000ull, 0x800ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges full clear failed\n");
            ++errs;
        }

        // 2) Whole-surface zero RT clear -> overlapping GPU SSBO mirror (#3272b)
        constexpr uint64_t kZeroRtVa = 0x3600000ull; // 64x32 RGBA16F bh=4 (16384 B exact, unconditional)
        constexpr uint64_t kPadRtVa  = 0x3620000ull; // 64x24 RGBA16F bh=4 (16384 B tiled != 12288 B px)
        constexpr uint64_t kCondRtVa = 0x3640000ull; // 64x32 RGBA16F bh=4 (conditional re_mode=2)
        constexpr uint32_t kSz = 16384u;
        for (uint32_t w = 0u; w < kSz / 4u; ++w) {
            const uint32_t v0 = 0xDEADBEEFu, v1 = 0xCAFEBABEu, v2 = 0x11223344u;
            std::memcpy(fastmem + kZeroRtVa + w * 4u, &v0, 4u);
            std::memcpy(fastmem + kPadRtVa  + w * 4u, &v1, 4u);
            std::memcpy(fastmem + kCondRtVa + w * 4u, &v2, 4u);
        }
        const uint64_t h0 = rec.TestEnsureGwSsbo(fastmem, kZeroRtVa, kSz, translate_va, nullptr, translate_span);
        const uint64_t h1 = rec.TestEnsureGwSsbo(fastmem, kPadRtVa,  kSz, translate_va, nullptr, translate_span);
        const uint64_t h2 = rec.TestEnsureGwSsbo(fastmem, kCondRtVa, kSz, translate_va, nullptr, translate_span);
        if (h0 == 0ull || h1 == 0ull || h2 == 0ull) {
            std::fprintf(stderr, "vk-self-test FAIL: #3272b TestEnsureGwSsbo failed\n");
            ++errs;
        } else {
            uint64_t bloom[512]{};
            const std::pair<uint64_t, uint64_t> gw_ranges[3] = {
                {kZeroRtVa, kZeroRtVa + kSz},
                {kPadRtVa,  kPadRtVa  + kSz},
                {kCondRtVa, kCondRtVa + kSz},
            };
            fe.SetGpuWrittenFilter(bloom, true, kZeroRtVa, kCondRtVa + kSz, gw_ranges, 3u);

            rec.BeginFrameSlot(1u);
            fe.BeginFrame(1u);
            const uint32_t pb_zc[] = {
                hdr(0x0487u, 1u), 1u,
                hdr(0x043Eu, 1u), 0u, // ClearControl: full clear
                hdr(0x0360u, 4u), 0u, 0u, 0u, 0u, // RGBA = (0,0,0,0)
                // RT0 = kZeroRtVa (64x32 RGBA16F=0xCA, rmem=0x20 -> bh_gobs=4 -> 32 rows exact)
                hdr(0x0556u, 1u), 1u, hdr(0x0651u, 1u), 0u, // render_enable=True, override=None
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kZeroRtVa), 64u, 32u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                // RT0 = kPadRtVa (64x24 RGBA16F, bh_gobs=4 -> has 8 rows of tiling padding -> MUST NOT mirror!)
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kPadRtVa), 64u, 24u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                // RT0 = kCondRtVa (64x32 RGBA16F, bh_gobs=4, render_enable=Conditional -> MUST NOT mirror!)
                hdr(0x0556u, 1u), 2u, hdr(0x0651u, 1u), 0u,
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kCondRtVa), 64u, 32u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                hdr(0x0556u, 1u), 1u,
            };
            fe.ProcessPushbuffer(pb_zc, sizeof(pb_zc) / sizeof(pb_zc[0]), 0x1070000ull);
            fe.EndFrame();
            rec.UboRing().FlushWritten();
            rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                    translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                    nullptr, &fe.GpuCopies());
            const auto ft_zc = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                       &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
            rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, true);
            uint32_t z0 = 1u, z_last = 1u, p0 = 0u, c0 = 0u;
            std::memcpy(&z0,     fastmem + kZeroRtVa, 4u);
            std::memcpy(&z_last, fastmem + kZeroRtVa + kSz - 4u, 4u);
            std::memcpy(&p0,     fastmem + kPadRtVa, 4u);
            std::memcpy(&c0,     fastmem + kCondRtVa, 4u);
            if (!ft_zc.ok || z0 != 0u || z_last != 0u || p0 != 0xCAFEBABEu || c0 != 0x11223344u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: #3272b zero-clear mirror z0=0x%08x z_last=0x%08x p0=0x%08x c0=0x%08x\n",
                             z0, z_last, p0, c0);
                ++errs;
            } else {
                std::printf("vk-self-test: #3360 NativeOrderRanges + #3272b zero-clear SSBO mirror PASS\n");
            }
        }
    }

    // ---- Sub-test: Dual-mapped 256x3 RGBA32F Block-Linear Offscreen RT Direct CPU Readback & Same-CPU-VA Alias Copy ----
    // Verifies that compact GPU-rendered block-linear color RTs (e.g. 256x3 RGBA32F LUTs rendered on an offscreen sync flush)
    // swizzle bit-accurately back to guest RAM in Switch 2 native GOB order without clobbering unused GOB rows, AND that
    // same-cpu_va alias Fermi2DBlit(dst_linear=1) copies (0x81... -> 1:1 CPU alias) land linear pixels instead of dropping.
    {
        constexpr uint64_t kLutPoolGpu = 0x812ec80000ull;
        constexpr uint64_t kLutPoolCpu = 0x3700000ull;
        constexpr uint64_t kLut1GpuVa  = kLutPoolGpu + 0x0000ull; // 256x3 RGBA32F bh=1 (0x8000 B)
        constexpr uint64_t kLut1CpuVa  = kLutPoolCpu + 0x0000ull;
        constexpr uint64_t kLut2GpuVa  = kLutPoolGpu + 0x8000ull; // 256x3 RGBA32F bh=1 (0x8000 B)
        constexpr uint64_t kLut2CpuVa  = kLutPoolCpu + 0x8000ull;
        constexpr uint64_t kAliasGpuVa = kLutPoolGpu + 0x10000ull; // 16x4 RGBA32F same-cpu_va Fermi2DBlit(dst_linear=1)
        constexpr uint64_t kAliasCpuVa = kLutPoolCpu + 0x10000ull;
        constexpr uint32_t kLutW = 256u, kLutH = 3u, kLutBpp = 16u;
        constexpr uint32_t kAliasW = 16u, kAliasH = 4u, kAliasPitch = kAliasW * kLutBpp;

        auto fill_u32 = [&](uint64_t cpu_va, size_t bytes, uint32_t v) {
            for (size_t off = 0u; off < bytes; off += 4u) {
                std::memcpy(fastmem + cpu_va + off, &v, 4u);
            }
        };
        fill_u32(kLut1CpuVa, 0x8000u, 0xDEADBEEFu);
        fill_u32(kLut2CpuVa, 0x8000u, 0xBEEFCAFEu);
        fill_u32(kAliasCpuVa, 0x4000u, 0x55AA55AAu);

        auto dual_va = [](uint64_t gva, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                return kLutPoolCpu + (gva - kLutPoolGpu);
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return gva;
            return 0ull;
        };
        auto dual_span = [](uint64_t gva, uint64_t* out_contig, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                const uint64_t off = gva - kLutPoolGpu;
                if (out_contig) *out_contig = 0x20000ull - off;
                return kLutPoolCpu + off;
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
                if (out_contig) *out_contig = (kGuestLo + kGuestSize) - gva;
                return gva;
            }
            if (out_contig) *out_contig = 0ull;
            return 0ull;
        };
        auto dual_span_ts = [](uint64_t gva, uint64_t* out_contig, uint32_t, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                const uint64_t off = gva - kLutPoolGpu;
                if (out_contig) *out_contig = 0x20000ull - off;
                return kLutPoolCpu + off;
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
                if (out_contig) *out_contig = (kGuestLo + kGuestSize) - gva;
                return gva;
            }
            if (out_contig) *out_contig = 0ull;
            return 0ull;
        };
        fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                return static_cast<uint8_t*>(u) + kLutPoolCpu + (gva - kLutPoolGpu);
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
            return nullptr;
        }, fastmem);
        fe.SetGpuWrittenFilter(nullptr, false, 0ull, 0ull, nullptr, 0u);

        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const float sky1[4] = {0.258824f, 0.980392f, 1.647059f, 0.505882f};
        const float sky2[4] = {0.130934f, 0.495963f, 0.833218f, 0.505882f};
        const float alias_c[4] = {0.404700f, 0.575300f, 0.920500f, 1.000000f};
        const uint32_t pb_bl[] = {
            hdr(0x0000u, 1u, 0u), 0xC797u, // Ampere3D (Switch 2 native GOB)
            hdr(0x0000u, 1u, 3u), 0x902Du, // Fermi2D
            hdr(0x0380u, 3u, 0u), 0u, (kLutW << 16) | 0u, (kLutH << 16) | 0u, // disable stale scissor
            hdr(0x043Eu, 1u, 0u), 0u,      // ClearControl full
            hdr(0x0487u, 1u, 0u), 1u,      // 1 color RT

            // Pass 0: Render 256x3 RGBA32F (0xC0) block-linear LUT #1 at kLut1GpuVa (full draw, zero DMA copy!)
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kLut1GpuVa >> 32), static_cast<uint32_t>(kLut1GpuVa),
            kLutW, kLutH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(-1.0f), f32u(16.0f), f32u(16.0f),
                                 f32u(sky1[0]), f32u(sky1[1]), f32u(sky1[2]), f32u(sky1[3]),
            hdr(0x035Eu, 1u, 0u), 3u, hdr(0x0586u, 1u, 0u), 4u, hdr(0x0585u, 1u, 0u), 0u,

            // Pass 1: Render 256x3 RGBA32F (0xC0) block-linear LUT #2 at kLut2GpuVa (full draw, zero DMA copy!)
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kLut2GpuVa >> 32), static_cast<uint32_t>(kLut2GpuVa),
            kLutW, kLutH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(-1.0f), f32u(16.0f), f32u(16.0f),
                                 f32u(sky2[0]), f32u(sky2[1]), f32u(sky2[2]), f32u(sky2[3]),
            hdr(0x035Eu, 1u, 0u), 3u, hdr(0x0586u, 1u, 0u), 4u, hdr(0x0585u, 1u, 0u), 0u,

            // Pass 2: Clear-only 16x4 RGBA32F RT at kAliasGpuVa, then same-cpu_va Fermi2DBlit(dst_linear=1)
            // from kAliasGpuVa -> kAliasCpuVa (src_rt == dst_rt!). Clear-only ensures bl_dirty does NOT run on it;
            // ONLY the fixed same-cpu_va Fermi2DBlit(dst_linear=1) can populate linear pixels at kAliasCpuVa!
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kAliasGpuVa >> 32), static_cast<uint32_t>(kAliasGpuVa),
            kAliasW, kAliasH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(alias_c[0]), f32u(alias_c[1]), f32u(alias_c[2]), f32u(alias_c[3]),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr(0x0080u, 10u, 3u), 0xC0u, 1u, 0u, 1u, 0u, kAliasPitch, kAliasW, kAliasH,
            static_cast<uint32_t>(kAliasCpuVa >> 32), static_cast<uint32_t>(kAliasCpuVa),
            hdr(0x008Cu, 10u, 3u), 0xC0u, 0u, 0u, 1u, 0u, 0u, kAliasW, kAliasH,
            static_cast<uint32_t>(kAliasGpuVa >> 32), static_cast<uint32_t>(kAliasGpuVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, kAliasW, kAliasH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,
        };
        fe.ProcessPushbuffer(pb_bl, sizeof(pb_bl) / sizeof(pb_bl[0]), 0x1080000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                dual_va, nullptr, &fe.MutableComputes(), dual_span, dual_span_ts,
                                nullptr, &fe.GpuCopies());
        const auto ft_bl = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, dual_va, nullptr,
                                               dual_span_ts, false, 0.0, 0ull, false);

        // Deswizzle both 256x3 RGBA32F LUTs from guest RAM exactly as CPU nvnTextureReadTexels does!
        std::vector<uint8_t> dec1(kLutW * kLutH * kLutBpp, 0u);
        std::vector<uint8_t> dec2(kLutW * kLutH * kLutBpp, 0u);
        gpu::DeswizzleBlockLinear(dec1.data(), fastmem + kLut1CpuVa, kLutW, kLutH, kLutBpp, 1u, false);
        gpu::DeswizzleBlockLinear(dec2.data(), fastmem + kLut2CpuVa, kLutW, kLutH, kLutBpp, 1u, false);
        auto chk_lut = [&](const char* label, const std::vector<uint8_t>& dec, const float want[4]) {
            bool ok = ft_bl.ok;
            float got[4]{};
            uint32_t bx = 0u, by = 0u;
            for (uint32_t y = 0u; y < kLutH && ok; ++y) {
                for (const uint32_t x : {0u, 64u, 128u, 255u}) {
                    std::memcpy(got, dec.data() + (static_cast<size_t>(y) * kLutW + x) * kLutBpp, 16u);
                    for (int c = 0; c < 4; ++c) {
                        if (std::fabs(got[c] - want[c]) > 1e-4f) {
                            bx = x; by = y; ok = false; break;
                        }
                    }
                    if (!ok) break;
                }
            }
            if (!ok) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: block-linear RT readback %s (%u,%u) got=(%.5f,%.5f,%.5f,%.5f) want=(%.5f,%.5f,%.5f,%.5f)\n",
                             label, bx, by, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
                ++errs;
            }
        };
        chk_lut("SkyLut1_256x3_RGBA32F", dec1, sky1);
        chk_lut("SkyLut2_256x3_RGBA32F", dec2, sky2);
        // Verify unused GOB row y=3 in GOB 0 was NOT overwritten (sentinel 0xDEADBEEF preserved).
        const uint32_t tail_off = gpu::TegraIntraGobOffset(0u, 3u, false);
        uint32_t tail_w = 0u;
        std::memcpy(&tail_w, fastmem + kLut1CpuVa + tail_off, 4u);
        if (tail_w != 0xDEADBEEFu) {
            std::fprintf(stderr, "vk-self-test FAIL: block-linear RT readback clobbered unused GOB row y=3 (0x%08x)\n", tail_w);
            ++errs;
        }
        // Verify same-cpu_va alias Fermi2DBlit(dst_linear=1) wrote linear RGBA32F pixels into kAliasCpuVa!
        float got_al[4]{};
        std::memcpy(got_al, fastmem + kAliasCpuVa + (2u * kAliasW + 7u) * kLutBpp, 16u);
        if (!ft_bl.ok || std::fabs(got_al[0] - alias_c[0]) > 1e-4f || std::fabs(got_al[1] - alias_c[1]) > 1e-4f ||
            std::fabs(got_al[2] - alias_c[2]) > 1e-4f || std::fabs(got_al[3] - alias_c[3]) > 1e-4f) {
            std::fprintf(stderr,
                         "vk-self-test FAIL: same-cpu_va Fermi2DBlit(dst_linear) got=(%.5f,%.5f,%.5f,%.5f) want=(%.5f,%.5f,%.5f,%.5f)\n",
                         got_al[0], got_al[1], got_al[2], got_al[3], alias_c[0], alias_c[1], alias_c[2], alias_c[3]);
            ++errs;
        }
        // Restore standard Stage1 VA mapper for remaining sub-tests.
        fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
            return nullptr;
        }, fastmem);
        if (errs == 0) {
            std::printf("vk-self-test: dual-mapped 256x3 RGBA32F block-linear RT readback + same-cpu_va Fermi2DBlit PASS\n");
        }
    }

    // ---- Sub-test: WSI swapchain image release on primary CB end OOM (-2) ----
    // Verifies both VK_EXT_swapchain_maintenance1 release and QueuePresentKHR fallback drain img_avail_sem_
    // and never leak swapchain images across repeated primary CB allocation failures.
    {
        VkImage mock_img = VK_NULL_HANDLE;
        VkDeviceMemory mock_mem = VK_NULL_HANDLE;
        VkImageView mock_view = VK_NULL_HANDLE;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent = {W, H, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        bool mock_ok = (vk.CreateImage(vk.device, &ici, nullptr, &mock_img) == VK_SUCCESS);
        if (mock_ok) {
            VkMemoryRequirements mr{};
            vk.GetImageMemoryRequirements(vk.device, mock_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                     vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            mock_ok = (vk.AllocateMemory(vk.device, &mai, nullptr, &mock_mem) == VK_SUCCESS &&
                       vk.BindImageMemory(vk.device, mock_img, mock_mem, 0) == VK_SUCCESS);
        }
        if (mock_ok) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = mock_img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            mock_ok = (vk.CreateImageView(vk.device, &ivci, nullptr, &mock_view) == VK_SUCCESS);
        }
        if (!mock_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: WSI recovery mock image setup failed\n");
            ++errs;
        } else {
            struct MockWsiState {
                bool held[4]{};
                bool sem_signaled = false;
                bool pres_sem_signaled = false;
                VkSemaphore acq_sem = VK_NULL_HANDLE;
                VkSemaphore pres_sem = VK_NULL_HANDLE;
                uint32_t next_idx = 0;
                uint32_t acq_ok = 0;
                uint32_t rel_ok = 0;
                uint32_t pres_ok = 0;
                bool proto_err = false;
                PFN_vkEndCommandBuffer orig_end = nullptr;
                PFN_vkCmdPipelineBarrier orig_bar = nullptr;
            };
            static MockWsiState s_wsi;
            s_wsi = MockWsiState{};
            s_wsi.orig_end = vk.EndCommandBuffer;
            s_wsi.orig_bar = vk.CmdPipelineBarrier;

            const bool orig_has_sc = vk.has_swapchain;
            const VkSwapchainKHR orig_sc = vk.swapchain;
            const uint32_t orig_sc_cnt = vk.swapchain_image_count;
            const bool orig_can_dst = vk.swapchain_can_transfer_dst;
            const VkExtent2D orig_ext = vk.swapchain_extent;
            const auto orig_acq = vk.AcquireNextImageKHR;
            const auto orig_sub = vk.QueueSubmit;
            const auto orig_pres = vk.QueuePresentKHR;
            const auto orig_rel = vk.ReleaseSwapchainImagesEXT;
            const auto orig_end = vk.EndCommandBuffer;
            const auto orig_bar = vk.CmdPipelineBarrier;

            vk.has_swapchain = true;
            vk.swapchain = reinterpret_cast<VkSwapchainKHR>(0x1234ull);
            vk.swapchain_image_count = 4u;
            vk.swapchain_can_transfer_dst = true;
            vk.swapchain_extent = {W, H};
            vk.CmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
                                       VkDependencyFlags df, uint32_t mc, const VkMemoryBarrier* mb,
                                       uint32_t bc, const VkBufferMemoryBarrier* bb,
                                       uint32_t ic, const VkImageMemoryBarrier* ib) {
                if (ic > 0u && ib != nullptr) {
                    std::vector<VkImageMemoryBarrier> patched(ib, ib + ic);
                    for (auto& b : patched) {
                        if (b.oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                        if (b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    }
                    s_wsi.orig_bar(cb, ss, ds, df, mc, mb, bc, bb, ic, patched.data());
                    return;
                }
                s_wsi.orig_bar(cb, ss, ds, df, mc, mb, bc, bb, ic, ib);
            };
            for (uint32_t i = 0u; i < 4u; ++i) {
                vk.swapchain_images[i] = mock_img;
                vk.swapchain_views[i] = mock_view;
            }
            vk.AcquireNextImageKHR = [](VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore sem,
                                        VkFence, uint32_t* pIdx) -> VkResult {
                if (s_wsi.sem_signaled) { s_wsi.proto_err = true; return VK_ERROR_VALIDATION_FAILED_EXT; }
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t idx = (s_wsi.next_idx + k) % 4u;
                    if (!s_wsi.held[idx]) {
                        s_wsi.held[idx] = true;
                        s_wsi.sem_signaled = true;
                        s_wsi.acq_sem = sem;
                        s_wsi.next_idx = (idx + 1u) % 4u;
                        ++s_wsi.acq_ok;
                        *pIdx = idx;
                        return VK_SUCCESS;
                    }
                }
                return VK_TIMEOUT;
            };
            vk.EndCommandBuffer = [](VkCommandBuffer cb) -> VkResult {
                (void)s_wsi.orig_end(cb);
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            };
            vk.QueueSubmit = [](VkQueue, uint32_t count, const VkSubmitInfo* submits, VkFence) -> VkResult {
                if (count != 1u || submits[0].commandBufferCount != 0u ||
                    submits[0].waitSemaphoreCount != 1u || submits[0].pWaitSemaphores[0] != s_wsi.acq_sem ||
                    !s_wsi.sem_signaled) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.sem_signaled = false;
                if (submits[0].signalSemaphoreCount == 1u) {
                    s_wsi.pres_sem = submits[0].pSignalSemaphores[0];
                    s_wsi.pres_sem_signaled = true;
                }
                return VK_SUCCESS;
            };
            auto mock_release = [](VkDevice, const VkReleaseSwapchainImagesInfoEXT* info) -> VkResult {
                if (s_wsi.sem_signaled || !info || info->imageIndexCount != 1u) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                const uint32_t idx = info->pImageIndices[0];
                if (idx >= 4u || !s_wsi.held[idx]) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.held[idx] = false;
                ++s_wsi.rel_ok;
                return VK_SUCCESS;
            };
            vk.QueuePresentKHR = [](VkQueue, const VkPresentInfoKHR* info) -> VkResult {
                if (s_wsi.sem_signaled || !s_wsi.pres_sem_signaled || !info || info->swapchainCount != 1u ||
                    info->waitSemaphoreCount != 1u || info->pWaitSemaphores[0] != s_wsi.pres_sem) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                const uint32_t idx = info->pImageIndices[0];
                if (idx >= 4u || !s_wsi.held[idx]) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.pres_sem_signaled = false;
                s_wsi.held[idx] = false;
                ++s_wsi.pres_ok;
                return VK_SUCCESS;
            };

            auto run_oom_batch = [&](bool use_release_ext) {
                s_wsi = MockWsiState{};
                s_wsi.orig_end = orig_end;
                s_wsi.orig_bar = orig_bar;
                vk.ReleaseSwapchainImagesEXT = use_release_ext ? mock_release : nullptr;
                for (uint32_t iter = 0u; iter < 6u; ++iter) {
                    rec.BeginFrameSlot(iter & 1u, iter);
                    fe.BeginFrame(iter);
                    const uint32_t pb_oom[] = {
                        hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), 64u, 64u, 0x000000D5u,
                        hdr(0x0487u, 1u), 1u,
                        hdr(0x0360u, 4u), 0u, 0u, 0u, f32u(1.0f),
                        hdr(0x043Eu, 1u), 0u,
                        hdr(0x0674u, 1u), 0x3Cu,
                    };
                    fe.ProcessPushbuffer(pb_oom, sizeof(pb_oom) / sizeof(pb_oom[0]), 0x1090000ull);
                    fe.EndFrame();
                    rec.UboRing().FlushWritten();
                    rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                            translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
                    const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, true,
                                                            &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
                    if (ft.ok) s_wsi.proto_err = true;
                }
                const bool any_held = s_wsi.held[0] || s_wsi.held[1] || s_wsi.held[2] || s_wsi.held[3];
                const uint32_t want_rel = use_release_ext ? 6u : 0u;
                const uint32_t want_pres = use_release_ext ? 0u : 6u;
                if (s_wsi.proto_err || any_held || s_wsi.sem_signaled || s_wsi.pres_sem_signaled ||
                    s_wsi.acq_ok != 6u || s_wsi.rel_ok != want_rel || s_wsi.pres_ok != want_pres) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: WSI primary OOM recovery (ext=%d) proto=%d held=%d acq=%u rel=%u pres=%u\n",
                                 use_release_ext ? 1 : 0, s_wsi.proto_err ? 1 : 0, any_held ? 1 : 0,
                                 s_wsi.acq_ok, s_wsi.rel_ok, s_wsi.pres_ok);
                    ++errs;
                }
            };
            run_oom_batch(true);
            run_oom_batch(false);
            if (errs == 0) {
                std::printf("vk-self-test: WSI swapchain release on primary CB OOM (ext + present fallback) PASS\n");
            }

            vk.has_swapchain = orig_has_sc;
            vk.swapchain = orig_sc;
            vk.swapchain_image_count = orig_sc_cnt;
            vk.swapchain_can_transfer_dst = orig_can_dst;
            vk.swapchain_extent = orig_ext;
            for (uint32_t i = 0u; i < 4u; ++i) {
                vk.swapchain_images[i] = VK_NULL_HANDLE;
                vk.swapchain_views[i] = VK_NULL_HANDLE;
            }
            vk.AcquireNextImageKHR = orig_acq;
            vk.QueueSubmit = orig_sub;
            vk.QueuePresentKHR = orig_pres;
            vk.ReleaseSwapchainImagesEXT = orig_rel;
            vk.EndCommandBuffer = orig_end;
            vk.CmdPipelineBarrier = orig_bar;
        }
        vk.DeviceWaitIdle(vk.device);
        if (mock_view) vk.DestroyImageView(vk.device, mock_view, nullptr);
        if (mock_img) vk.DestroyImage(vk.device, mock_img, nullptr);
        if (mock_mem) vk.FreeMemory(vk.device, mock_mem, nullptr);
    }

    // Tier-1 TextureCache::DefragSparseSlabs validation + pixel-exact GPU-copy migration test
    {
        gpu::TextureCache dcache;
        if (!dcache.Init(&vk, 32ull * 1024 * 1024)) {
            std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs TextureCache::Init failed\n");
            ++errs;
        } else {
            VkCommandPool dpool = VK_NULL_HANDLE;
            VkCommandBuffer dcb = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            dpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            dpci.queueFamilyIndex = vk.graphics_queue_family;
            vk.CreateCommandPool(vk.device, &dpci, nullptr, &dpool);
            VkCommandBufferAllocateInfo dcai{};
            dcai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            dcai.commandPool = dpool;
            dcai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            dcai.commandBufferCount = 1;
            vk.AllocateCommandBuffers(vk.device, &dcai, &dcb);

            auto submit_dcb = [&]() {
                vk.EndCommandBuffer(dcb);
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &dcb;
                vk.QueueSubmit(vk.graphics_queue, 1, &si, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);
                vk.ResetCommandPool(vk.device, dpool, 0);
            };

            // Upload 4 x 1024x1024 RGBA8 pitch textures (4 MiB each -> class 14 -> 2 blocks per 8 MiB slab)
            constexpr uint32_t kDim = 1024u;
            constexpr uint32_t kPitch = kDim * 4u;
            constexpr uint32_t kColors[4] = {0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFF00FFFFu};
            std::vector<uint32_t> pix(kDim * kDim);
            dcache.SetFrame(10u);
            dcache.ResetStaging();
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vk.BeginCommandBuffer(dcb, &bi);
            // Populate the 3 reserved fallback slots (kReservedTextures = 3) before uploading test textures
            std::vector<uint32_t> tiny(16u, 0xFFFFFFFFu);
            for (uint32_t r = 0; r < 3u; ++r) {
                (void)dcache.UploadFromTic(
                    dcb, 0x40000000ull + static_cast<uint64_t>(r) * 0x10000ull,
                    reinterpret_cast<const uint8_t*>(tiny.data()), 4u, 4u,
                    /*tic_format=*/0x08u, false, /*block_linear=*/false, 1u, 16u);
            }
            const gpu::CachedTexture* texs[4]{};
            for (uint32_t t = 0; t < 4u; ++t) {
                std::fill(pix.begin(), pix.end(), kColors[t]);
                texs[t] = dcache.UploadFromTic(
                    dcb, 0x50000000ull + static_cast<uint64_t>(t) * 0x1000000ull,
                    reinterpret_cast<const uint8_t*>(pix.data()), kDim, kDim,
                    /*tic_format=*/0x08u /*A8B8G8R8*/, false, /*block_linear=*/false, 1u, kPitch);
            }
            dcache.FlushStaging();
            submit_dcb();
            if (!texs[0] || !texs[1] || !texs[2] || !texs[3] ||
                texs[0]->slab_id < 0 || texs[1]->slab_id != texs[0]->slab_id ||
                texs[2]->slab_id < 0 || texs[3]->slab_id != texs[2]->slab_id ||
                texs[0]->slab_id == texs[2]->slab_id) {
                std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs initial slab layout unexpected (%d,%d,%d,%d)\n",
                             texs[0] ? texs[0]->slab_id : -9, texs[1] ? texs[1]->slab_id : -9,
                             texs[2] ? texs[2]->slab_id : -9, texs[3] ? texs[3]->slab_id : -9);
                ++errs;
            } else {
                const int32_t slab0 = texs[0]->slab_id;
                const VkImage old_img3 = texs[3]->image;
                const VkImageView old_view3 = texs[3]->view;
                // Evict texture 0 (in slab 0) and texture 2 (in slab 1) -> both slabs 50% occupied!
                const std::pair<uint64_t, uint64_t> inv[2] = {
                    {0x50000000ull, 0x400000ull},
                    {0x52000000ull, 0x400000ull},
                };
                dcache.InvalidateRanges(inv, 2u);
                for (uint32_t f = 11u; f <= 16u; ++f) dcache.SetFrame(f);
                const size_t free_before = dcache.SlabFreeBytes();
                const uint32_t gen_before = dcache.Generation();

                bool defrag_open = false;
                struct DcbCtx { gpu::VkContext* vk; VkCommandBuffer cb; bool* open; } dctx{&vk, dcb, &defrag_open};
                const uint32_t migrated = dcache.DefragSparseSlabs(
                    [](void* u) -> VkCommandBuffer {
                        auto* c = static_cast<DcbCtx*>(u);
                        if (!*c->open) {
                            VkCommandBufferBeginInfo dbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                                         VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                            c->vk->BeginCommandBuffer(c->cb, &dbi);
                            *c->open = true;
                        }
                        return c->cb;
                    },
                    &dctx, /*max_textures=*/4u, /*max_bytes=*/16ull << 20, /*min_free_bytes=*/0ull);
                if (defrag_open) submit_dcb();

                // Advance 5 frames so retired old image is reaped and emptied slab 1 is freed!
                for (uint32_t f = 17u; f <= 22u; ++f) dcache.SetFrame(f);
                dcache.ReleaseEmptySlabs(false);

                const size_t free_after = dcache.SlabFreeBytes();
                const uint32_t gen_after = dcache.Generation();
                if (migrated != 1u || gen_after == gen_before || texs[3]->slab_id != slab0 ||
                    texs[3]->image == old_img3 || texs[3]->view == old_view3 ||
                    free_before == 0u || free_after >= free_before) {
                    std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs mig=%u gen=%u->%u slab=%d(want %d) free=%zu->%zu\n",
                                 migrated, gen_before, gen_after, texs[3]->slab_id, slab0, free_before, free_after);
                    ++errs;
                } else {
                    // Verify pixel-exact content survived vkCmdCopyImage migration!
                    gpu::DeviceBumpBuffer rb;
                    if (!rb.Init(&vk, kDim * kDim * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                        std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs readback init failed\n");
                        ++errs;
                    } else {
                        vk.BeginCommandBuffer(dcb, &bi);
                        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                texs[3]->image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                        vk.CmdPipelineBarrier(dcb, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                              0, 0, nullptr, 0, nullptr, 1, &b0);
                        VkBufferImageCopy bic{};
                        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        bic.imageExtent = {kDim, kDim, 1};
                        vk.CmdCopyImageToBuffer(dcb, texs[3]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                rb.Handle(), 1, &bic);
                        VkImageMemoryBarrier b1 = b0;
                        b1.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        vk.CmdPipelineBarrier(dcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                              0, 0, nullptr, 0, nullptr, 1, &b1);
                        submit_dcb();
                        const auto* out_px = reinterpret_cast<const uint32_t*>(rb.MappedBase());
                        if (out_px[0] != kColors[3] || out_px[kDim * 512u + 512u] != kColors[3]) {
                            std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs pixel mismatch got 0x%08x/0x%08x want 0x%08x\n",
                                         out_px[0], out_px[kDim * 512u + 512u], kColors[3]);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: TextureCache::DefragSparseSlabs GPU-copy migration + slab free + pixel check PASS\n");
                        }
                        rb.Shutdown();
                    }
                }
            }
            vk.DestroyCommandPool(vk.device, dpool, nullptr);
            dcache.Shutdown();
        }
    }

    // Cold-cache EDS3 key-collapse + GPL 4-part stage reuse + IsGplFastLinkReady validation test
    if (vk.has_vk13_dyn_state && vk.has_vertex_input_dynamic_state &&
        vk.has_eds3_blend && vk.has_eds3_color_write_mask &&
        vk.has_eds3_depth_clamp_enable && vk.has_eds3_alpha_to_coverage && vk.has_gpl_fast_link) {
        VkDescriptorSetLayout dummy_dsl = VK_NULL_HANDLE;
        VkPipelineLayout dummy_pl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dummy_dsl;
        if (vk.CreateDescriptorSetLayout(vk.device, &dci, nullptr, &dummy_dsl) == VK_SUCCESS &&
            vk.CreatePipelineLayout(vk.device, &plci, nullptr, &dummy_pl) == VK_SUCCESS) {
            shader::PipelineCache gpl_pc;
            if (!gpl_pc.Init(&vk, dummy_pl, VK_FORMAT_R8G8B8A8_UNORM, 0ull)) {
                std::fprintf(stderr, "vk-self-test FAIL: GPL PipelineCache::Init failed\n");
                ++errs;
            } else {
                std::vector<uint32_t> vs1(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
                std::vector<uint32_t> vs2 = vs1;
                for (auto& w : vs2) {
                    if (w == 0xbf000000u) { w = 0xbe800000u; break; }
                }
                std::vector<uint32_t> vs3 = vs1;
                for (auto& w : vs3) {
                    if (w == 0xbf000000u) { w = 0xbd800000u; break; }
                }
                std::vector<uint32_t> fs1(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
                std::vector<uint32_t> fs2 = fs1;
                for (auto& w : fs2) {
                    if (w == 0x5f74756fu) { w = 0x5f747561u; break; }
                }
                auto make_pair = [](const std::vector<uint32_t>& vs, const std::vector<uint32_t>& fs) {
                    shader::Switch2GraphicsSpirvPair p{};
                    p.ok = true;
                    p.split_descriptor_sets = true;
                    p.frag_color_mask = 0xFu;
                    p.vs_spirv = vs;
                    p.fs_spirv = fs;
                    shader::DescriptorBindingSpec ubo{};
                    ubo.binding = 0u;
                    ubo.type = 0u;
                    ubo.stage_mask = 1u;
                    ubo.cbuf_index = 0u;
                    ubo.count = 1u;
                    p.bindings.push_back(ubo);
                    return p;
                };
                const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
                const uint32_t blend_off[8]{0u};
                const uint32_t blend_on[8]{1u | (6u << 1) | (7u << 6) | (6u << 14) | (7u << 19)};
                const auto p0 = shader::GetGlobalPsoCompileStats();
                auto p11 = make_pair(vs1, fs1);
                const auto* cp_a = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x20000ull, p11, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto* cp_b = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x20000ull, p11, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0x00000007u, &fmt, blend_on, (1u << 25) | (1u << 26), VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p1 = shader::GetGlobalPsoCompileStats();
                auto p12 = make_pair(vs1, fs2);
                const auto* cp_12 = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x21000ull, p12, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p2 = shader::GetGlobalPsoCompileStats();
                auto p21 = make_pair(vs2, fs1);
                const auto* cp_21 = gpl_pc.GetOrCompileSwitch2(
                    0x11000ull, 0x20000ull, p21, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p3 = shader::GetGlobalPsoCompileStats();

                shader::PipelineCache::PendingAcoJob ready_job{};
                ready_job.kind = shader::PipelineCache::PendingAcoKind::Graphics;
                ready_job.gfx_pair = make_pair(vs2, fs2);
                const bool ready_22 = gpl_pc.IsGplFastLinkReady(ready_job);

                shader::PipelineCache::PendingAcoJob cold_job{};
                cold_job.kind = shader::PipelineCache::PendingAcoKind::Graphics;
                cold_job.gfx_pair = make_pair(vs3, fs2);
                const bool ready_32 = gpl_pc.IsGplFastLinkReady(cold_job);

                auto p22 = make_pair(vs2, fs2);
                const auto* cp_22 = gpl_pc.GetOrCompileSwitch2(
                    0x11000ull, 0x21000ull, p22, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p4 = shader::GetGlobalPsoCompileStats();

                const bool ok_eds3 = (cp_a != nullptr && cp_b != nullptr &&
                                      cp_a->pipeline_id == cp_b->pipeline_id && cp_a->uses_split_sets);
                const bool ok_reuse = (cp_12 != nullptr && cp_21 != nullptr && cp_22 != nullptr &&
                                       (p1.gpl_vs_lib_n - p0.gpl_vs_lib_n) == 1u &&
                                       (p1.gpl_fs_lib_n - p0.gpl_fs_lib_n) == 1u &&
                                       (p2.gpl_vs_lib_n - p1.gpl_vs_lib_n) == 0u &&
                                       (p2.gpl_fs_lib_n - p1.gpl_fs_lib_n) == 1u &&
                                       (p3.gpl_vs_lib_n - p2.gpl_vs_lib_n) == 1u &&
                                       (p3.gpl_fs_lib_n - p2.gpl_fs_lib_n) == 0u &&
                                       (p4.gpl_vs_lib_n - p3.gpl_vs_lib_n) == 0u &&
                                       (p4.gpl_fs_lib_n - p3.gpl_fs_lib_n) == 0u &&
                                       (p4.gpl_link_n - p0.gpl_link_n) == 4u &&
                                       ready_22 && !ready_32);
                if (!ok_eds3 || !ok_reuse) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: EDS3/GPL check failed (eds3=%d reuse=%d ready22=%d ready32=%d vs=%llu/%llu/%llu/%llu fs=%llu/%llu/%llu/%llu links=%llu)\n",
                                 ok_eds3 ? 1 : 0, ok_reuse ? 1 : 0, ready_22 ? 1 : 0, ready_32 ? 1 : 0,
                                 static_cast<unsigned long long>(p1.gpl_vs_lib_n - p0.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p2.gpl_vs_lib_n - p1.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p3.gpl_vs_lib_n - p2.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_vs_lib_n - p3.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p1.gpl_fs_lib_n - p0.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p2.gpl_fs_lib_n - p1.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p3.gpl_fs_lib_n - p2.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_fs_lib_n - p3.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_link_n - p0.gpl_link_n));
                    ++errs;
                } else {
                    std::printf("vk-self-test: EDS3 key-collapse + GPL 4-part stage reuse + IsGplFastLinkReady PASS\n");
                }
                gpl_pc.Shutdown();
            }
            vk.DestroyPipelineLayout(vk.device, dummy_pl, nullptr);
            vk.DestroyDescriptorSetLayout(vk.device, dummy_dsl, nullptr);
        }
    }

    if (!TestEarlyPipelineBuilds(rec, vk.has_pipeline_creation_cache_control)) {
        std::fprintf(stderr, "vk-self-test FAIL: early pipeline publication or join\n");
        ++errs;
    } else {
        std::printf("vk-self-test: required background pipelines + foreground join PASS\n");
    }
    // PipelineCache::entries_ pointer stability across >1024 pushes (prevents CsParSlot/last_cs_cp UAF)
    {
        shader::PipelineCache stab_pc;
        stab_pc.Init(&vk, VK_NULL_HANDLE, VK_FORMAT_B8G8R8A8_UNORM, 0ull);
        const uint32_t wg[3]{64u, 1u, 1u};
        shader::Switch2SpirvOutput cs0{};
        cs0.ok = true;
        cs0.spirv = {0x07230203u, 0x00010500u, 0u, 1u, 0u};
        const auto* first = stab_pc.ReflectAndEnqueueSwitch2Compute(0x140000000ull, std::move(cs0), wg);
        bool stab_ok = (first != nullptr && first->pipeline_id == 1u);
        for (uint32_t i = 1u; stab_ok && i < 1100u; ++i) {
            shader::Switch2SpirvOutput csi{};
            csi.ok = true;
            csi.spirv = {0x07230203u, 0x00010500u, 0u, 1u, i};
            const auto* p = stab_pc.ReflectAndEnqueueSwitch2Compute(
                0x140000000ull + static_cast<uint64_t>(i) * 0x100ull, std::move(csi), wg);
            if (p == nullptr || p->pipeline_id != i + 1u) stab_ok = false;
        }
        const auto* first_after = stab_pc.FindById(1u);
        if (!stab_ok || first_after != first || first_after->pipeline_id != 1u ||
            first_after->cs_gpu_va != 0x140000000ull) {
            std::fprintf(stderr, "vk-self-test FAIL: PipelineCache::entries_ pointer stability across >1024 entries\n");
            ++errs;
        } else {
            std::printf("vk-self-test: PipelineCache::entries_ pointer stability (>1024 entries) PASS\n");
        }
        stab_pc.Shutdown();
    }

    // Sub-test: RtSubCropSlot — GOB-padded RT (128x96, rows 0..63 colored, 64..95 black padding)
    // sampled by smaller logical 128x64 TIC at v=0.95 (row 60 on cropped 128x64 vs row 91 black on 128x96),
    // plus mid-frame RT overwrite + re-copy verification (Pass 1 GREEN -> Pass 3 BLUE).
    {
        static constexpr uint32_t kCropFsVertSpv[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000028u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000020u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
            0x00000078u, 0x00060005u, 0x0000000bu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00030005u,
            0x00000014u, 0x00000079u, 0x00060005u, 0x0000001eu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u,
            0x00060006u, 0x0000001eu, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001eu,
            0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001eu, 0x00000002u,
            0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000001eu, 0x00000003u, 0x435f6c67u,
            0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000020u, 0x00000000u, 0x00040047u, 0x0000000bu,
            0x0000000bu, 0x0000002au, 0x00030047u, 0x0000001eu, 0x00000002u, 0x00050048u, 0x0000001eu, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x0000001eu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x0000001eu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000001eu, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
            0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040015u, 0x00000009u, 0x00000020u,
            0x00000001u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu,
            0x00000001u, 0x0004002bu, 0x00000009u, 0x0000000du, 0x00000001u, 0x0004002bu, 0x00000009u, 0x0000000fu,
            0x00000002u, 0x0004002bu, 0x00000006u, 0x00000012u, 0x3f800000u, 0x00040017u, 0x0000001au, 0x00000006u,
            0x00000004u, 0x00040015u, 0x0000001bu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001bu, 0x0000001cu,
            0x00000001u, 0x0004001cu, 0x0000001du, 0x00000006u, 0x0000001cu, 0x0006001eu, 0x0000001eu, 0x0000001au,
            0x00000006u, 0x0000001du, 0x0000001du, 0x00040020u, 0x0000001fu, 0x00000003u, 0x0000001eu, 0x0004003bu,
            0x0000001fu, 0x00000020u, 0x00000003u, 0x0004002bu, 0x00000009u, 0x00000021u, 0x00000000u, 0x0004002bu,
            0x00000006u, 0x00000024u, 0x00000000u, 0x00040020u, 0x00000026u, 0x00000003u, 0x0000001au, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u,
            0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000014u, 0x00000007u, 0x0004003du, 0x00000009u,
            0x0000000cu, 0x0000000bu, 0x000500c7u, 0x00000009u, 0x0000000eu, 0x0000000cu, 0x0000000du, 0x000500c4u,
            0x00000009u, 0x00000010u, 0x0000000eu, 0x0000000fu, 0x0004006fu, 0x00000006u, 0x00000011u, 0x00000010u,
            0x00050083u, 0x00000006u, 0x00000013u, 0x00000011u, 0x00000012u, 0x0003003eu, 0x00000008u, 0x00000013u,
            0x0004003du, 0x00000009u, 0x00000015u, 0x0000000bu, 0x000500c7u, 0x00000009u, 0x00000016u, 0x00000015u,
            0x0000000fu, 0x000500c4u, 0x00000009u, 0x00000017u, 0x00000016u, 0x0000000du, 0x0004006fu, 0x00000006u,
            0x00000018u, 0x00000017u, 0x00050083u, 0x00000006u, 0x00000019u, 0x00000018u, 0x00000012u, 0x0003003eu,
            0x00000014u, 0x00000019u, 0x0004003du, 0x00000006u, 0x00000022u, 0x00000008u, 0x0004003du, 0x00000006u,
            0x00000023u, 0x00000014u, 0x00070050u, 0x0000001au, 0x00000025u, 0x00000022u, 0x00000023u, 0x00000024u,
            0x00000012u, 0x00050041u, 0x00000026u, 0x00000027u, 0x00000020u, 0x00000021u, 0x0003003eu, 0x00000027u,
            0x00000025u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kCropSampleFragSpv[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
            0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
            0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u,
            0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u,
            0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
            0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
            0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
            0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
            0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu,
            0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u,
            0x0004002bu, 0x00000006u, 0x00000010u, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x00000011u, 0x3f733333u,
            0x0005002cu, 0x0000000fu, 0x00000012u, 0x00000010u, 0x00000011u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du,
            0x00050057u, 0x00000007u, 0x00000013u, 0x0000000eu, 0x00000012u, 0x0003003eu, 0x00000009u, 0x00000013u,
            0x000100fdu, 0x00010038u,
        };
        shader::Switch2GraphicsSpirvPair cpair{};
        cpair.ok = true;
        cpair.frag_color_mask = 0xFu;
        cpair.vs_spirv.assign(std::begin(kCropFsVertSpv), std::end(kCropFsVertSpv));
        cpair.fs_spirv.assign(std::begin(kCropSampleFragSpv), std::end(kCropSampleFragSpv));
        shader::DescriptorBindingSpec samp{};
        samp.binding = 0u;
        samp.type = 2u; // SampledImage
        samp.stage_mask = 2u; // Fragment
        samp.cbuf_index = 0u;
        samp.cbuf_offset = 0u;
        samp.count = 1u;
        cpair.bindings.push_back(samp);
        shader::PipelineCache::PendingAcoJob cjob{};
        shader::CompiledPipeline cmeta{};
        const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        constexpr uint64_t kCropVsVa = 0x45000ull;
        constexpr uint64_t kCropFsVa = 0x46000ull;
        uint32_t crop_pid = 0u;
        if (rec.TestPipelineCache().ReflectSwitch2Pipeline(kCropVsVa, kCropFsVa, std::move(cpair), nullptr, nullptr,
                4u, 0u, cfmt, 1u, 0u, 0xffffffffu, &cfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                0u, false, &cmeta, &cjob)) {
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(std::move(cmeta), kCropVsVa, 0u, kCropFsVa, false, &fresh);
            if (cp != nullptr) {
                cjob.pipeline_id = cp->pipeline_id;
                rec.TestPipelineCache().EnqueuePendingAco(std::move(cjob));
                rec.FinalizePendingPipelines();
                crop_pid = cp->pipeline_id;
            }
        }
        if (crop_pid == 0u || !rec.FindPipelineById(crop_pid) || !rec.FindPipelineById(crop_pid)->pipeline) {
            std::fprintf(stderr, "vk-self-test FAIL: RtSubCropSlot pipeline creation failed\n");
            ++errs;
        } else {
            constexpr uint64_t kCropRtVa = 0x3600000ull;   // 128x96 RGBA8 GOB-padded RT
            constexpr uint64_t kCropOut1Va = 0x3620000ull; // 128x64 RGBA8 output after pass 0 (GREEN)
            constexpr uint64_t kCropOut2Va = 0x3640000ull; // 128x64 RGBA8 output after pass 2 (BLUE)
            constexpr uint64_t kCropRb1Va = 0x3660000ull;  // 128x64 RGBA8 readback 1
            constexpr uint64_t kCropRb2Va = 0x3680000ull;  // 128x64 RGBA8 readback 2
            constexpr uint64_t kCropTicVa = 0x36a0000ull;
            constexpr uint64_t kCropTscVa = 0x36a1000ull;
            constexpr uint64_t kCropCbVa = 0x36a2000ull;

            std::memset(fastmem + kCropRb1Va, 0xCC, 128u * 64u * 4u);
            std::memset(fastmem + kCropRb2Va, 0xCC, 128u * 64u * 4u);
            // TIC[0]: 128x64 RGBA8 (tic_fmt=0x08 UNORM), tex_type=1 (2D), RGBA swizzle (2,3,4,5), gpu_va=kCropRtVa
            uint32_t tic0[8]{};
            tic0[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                      (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
            tic0[1] = static_cast<uint32_t>(kCropRtVa & 0xFFFFFFFFull);
            tic0[2] = static_cast<uint32_t>((kCropRtVa >> 32) & 0xFFFFull) | (2u << 21); // block-linear hdr_ver=2
            tic0[3] = 0u;
            tic0[4] = (128u - 1u) | (1u << 23); // width=128, tex_type=1 (2D)
            tic0[5] = (64u - 1u);               // height=64 (< 96 RT height!)
            std::memcpy(fastmem + kCropTicVa + 32u, tic0, sizeof(tic0));
            // TSC[1]: clamp-to-edge + nearest
            uint32_t tsc0[8]{};
            tsc0[0] = (2u << 0) | (2u << 3) | (2u << 6);
            tsc0[1] = (1u << 0) | (1u << 4);
            std::memcpy(fastmem + kCropTscVa + 32u, tsc0, sizeof(tsc0));
            // cbuf[0][0] = handle (tic=1, tsc=1; tic_idx=0 is reserved as null handle)
            uint32_t cb0_val = 1u | (1u << 20);
            std::memcpy(fastmem + kCropCbVa, &cb0_val, sizeof(cb0_val));

            rec.BeginFrameSlot(0u);
            std::vector<gpu::PassBatch> cpasses(4);
            // Pass 0: kCropRtVa 128x96 full BLACK clear + partial (0,0,128,64) GREEN clear
            cpasses[0].pass_index = 0u;
            cpasses[0].rt_va = kCropRtVa;
            cpasses[0].rt_vas[0] = kCropRtVa;
            cpasses[0].rt_count = 1u;
            cpasses[0].width = 128u;
            cpasses[0].height = 96u;
            cpasses[0].rt0_fmt = 0xD5u;
            cpasses[0].rt_fmts[0] = 0xD5u;
            cpasses[0].clear_on_load = true;
            cpasses[0].rt_clear_mask = 1u;
            cpasses[0].clear_color[3] = 1.0f;
            cpasses[0].rt_clear_colors[0][3] = 1.0f;
            cpasses[0].clear_rect_count = 1u;
            cpasses[0].clear_rects[0].x0 = 0u;
            cpasses[0].clear_rects[0].y0 = 0u;
            cpasses[0].clear_rects[0].x1 = 128u;
            cpasses[0].clear_rects[0].y1 = 64u;
            cpasses[0].clear_rects[0].aspect_mask = 1u;
            cpasses[0].clear_rects[0].rt_index = 0u;
            cpasses[0].clear_rects[0].color[1] = 1.0f;
            cpasses[0].clear_rects[0].color[3] = 1.0f;
            // Pass 1: kCropOut1Va 128x64 draw sampling kCropRtVa via 128x64 TIC at (0.5, 0.95)
            cpasses[1].pass_index = 1u;
            cpasses[1].rt_va = kCropOut1Va;
            cpasses[1].rt_vas[0] = kCropOut1Va;
            cpasses[1].rt_count = 1u;
            cpasses[1].width = 128u;
            cpasses[1].height = 64u;
            cpasses[1].rt0_fmt = 0xD5u;
            cpasses[1].rt_fmts[0] = 0xD5u;
            cpasses[1].clear_on_load = true;
            cpasses[1].rt_clear_mask = 1u;
            cpasses[1].clear_color[0] = 1.0f; cpasses[1].clear_color[3] = 1.0f;
            cpasses[1].rt_clear_colors[0][0] = 1.0f; cpasses[1].rt_clear_colors[0][3] = 1.0f;
            cpasses[1].first_draw = 0u;
            cpasses[1].draw_count = 1u;
            // Pass 2: kCropRtVa 128x96 full BLACK clear + partial (0,0,128,64) BLUE clear
            cpasses[2].pass_index = 2u;
            cpasses[2].rt_va = kCropRtVa;
            cpasses[2].rt_vas[0] = kCropRtVa;
            cpasses[2].rt_count = 1u;
            cpasses[2].width = 128u;
            cpasses[2].height = 96u;
            cpasses[2].rt0_fmt = 0xD5u;
            cpasses[2].rt_fmts[0] = 0xD5u;
            cpasses[2].clear_on_load = true;
            cpasses[2].rt_clear_mask = 1u;
            cpasses[2].clear_color[3] = 1.0f;
            cpasses[2].rt_clear_colors[0][3] = 1.0f;
            cpasses[2].clear_rect_count = 1u;
            cpasses[2].clear_rects[0].x0 = 0u;
            cpasses[2].clear_rects[0].y0 = 0u;
            cpasses[2].clear_rects[0].x1 = 128u;
            cpasses[2].clear_rects[0].y1 = 64u;
            cpasses[2].clear_rects[0].aspect_mask = 1u;
            cpasses[2].clear_rects[0].rt_index = 0u;
            cpasses[2].clear_rects[0].color[2] = 1.0f;
            cpasses[2].clear_rects[0].color[3] = 1.0f;
            // Pass 3: kCropOut2Va 128x64 draw sampling SAME kCropRtVa via SAME 128x64 TIC
            cpasses[3].pass_index = 3u;
            cpasses[3].rt_va = kCropOut2Va;
            cpasses[3].rt_vas[0] = kCropOut2Va;
            cpasses[3].rt_count = 1u;
            cpasses[3].width = 128u;
            cpasses[3].height = 64u;
            cpasses[3].rt0_fmt = 0xD5u;
            cpasses[3].rt_fmts[0] = 0xD5u;
            cpasses[3].clear_on_load = true;
            cpasses[3].rt_clear_mask = 1u;
            cpasses[3].clear_color[0] = 1.0f; cpasses[3].clear_color[3] = 1.0f;
            cpasses[3].rt_clear_colors[0][0] = 1.0f; cpasses[3].rt_clear_colors[0][3] = 1.0f;
            cpasses[3].first_draw = 1u;
            cpasses[3].draw_count = 1u;

            gpu::DrawRenderState cstate{};
            cstate.vp_w = 128.0f;
            cstate.vp_h = 64.0f;
            cstate.vp_max_z = 1.0f;
            cstate.has_viewport = true;
            cstate.sc_w = 128u;
            cstate.sc_h = 64u;
            cstate.has_scissor = true;
            cstate.color_mask_packed = 0xFFFFFFFFu;
            alignas(64) uint8_t ccb_mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            auto* ccb = reinterpret_cast<gpu::DrawCbufBlock*>(ccb_mem);
            ccb->guest_mask[1] = 1u;
            ccb->present_mask[1] = 1u;
            ccb->stage_off[0] = 0u;
            ccb->stage_off[1] = 0u;
            ccb->stage_off[2] = 1u;
            ccb->count = 1u;
            ccb->Entry(1u, 0u) = {kCropCbVa, 0ull, 256u, 1u, 0u, 0u, 0u};

            std::vector<gpu::DrawPacket> cdraws(2);
            std::vector<gpu::DrawResources> cres(2);
            for (uint32_t di = 0u; di < 2u; ++di) {
                std::memset(static_cast<void*>(&cres[di]), 0, sizeof(gpu::DrawResources));
                cdraws[di].pass_index = (di == 0u) ? 1u : 3u;
                cdraws[di].pipeline_id = crop_pid;
                cdraws[di].vertex_count = 3u;
                cdraws[di].instance_count = 1u;
                cdraws[di].topology = 4u;
                cdraws[di].vs_gpu_va = kCropVsVa;
                cdraws[di].fs_gpu_va = kCropFsVa;
                cres[di].state = &cstate;
                cres[di].cbufs = ccb;
                cres[di].tic_pool_va = kCropTicVa;
                cres[di].tsc_pool_va = kCropTscVa;
            }
            std::vector<gpu::GpuCopyPacket> ccopies(2);
            ccopies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            ccopies[0].before_pass_index = 4u;
            ccopies[0].dst_linear = 1u;
            ccopies[0].src_rt_fmt = 0xD5u;
            ccopies[0].src_va = kCropOut1Va;
            ccopies[0].dst_va = kCropRb1Va;
            ccopies[0].src_w = 128u; ccopies[0].src_h = 64u;
            ccopies[0].dst_w = 128u; ccopies[0].dst_h = 64u;
            ccopies[0].sx1 = 128; ccopies[0].sy1 = 64;
            ccopies[0].dx1 = 128; ccopies[0].dy1 = 64;
            ccopies[0].dst_pitch = 128u * 4u;
            ccopies[0].bpp = 4u;
            ccopies[1] = ccopies[0];
            ccopies[1].src_va = kCropOut2Va;
            ccopies[1].dst_va = kCropRb2Va;

            rec.ResolveDrawTextures(fastmem, cpasses, cdraws, cres, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &ccopies);
            const auto cft = rec.RenderFrameParallel(cpasses, cdraws, 4u, nullptr, false, &cres, nullptr, &ccopies);
            rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, false);
            uint32_t px1 = 0u, px2 = 0u;
            std::memcpy(&px1, fastmem + kCropRb1Va + (32u * 128u + 64u) * 4u, 4u);
            std::memcpy(&px2, fastmem + kCropRb2Va + (32u * 128u + 64u) * 4u, 4u);
            uint8_t r1, g1, b1, r2, g2, b2;
            unpack_rgb(px1, r1, g1, b1);
            unpack_rgb(px2, r2, g2, b2);
            if (!cft.ok || r1 > 4u || g1 < 250u || b1 > 4u || r2 > 4u || g2 > 4u || b2 < 250u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: RtSubCropSlot mismatch ok=%d p1=(%u,%u,%u want 0,255,0) p2=(%u,%u,%u want 0,0,255)\n",
                             cft.ok ? 1 : 0, r1, g1, b1, r2, g2, b2);
                ++errs;
            } else {
                std::printf("vk-self-test: RtSubCropSlot GOB-padded 128x96->128x64 crop + mid-frame re-copy PASS\n");
            }
        }
    }

    // Sub-test 6: Read-only v4 SSBO fastmem seeding preserves uncaptured RO SSBO pages across
    // multi-frame live replay without overwriting captured mf.pages or GPU-written aliases.
    {
        constexpr uint64_t kRoBaseVa = 0x100000ull;
        constexpr uint64_t kGwBaseVa = 0x102000ull;
        std::vector<uint8_t> ro_fm(0x110000u, 0u);
        gpu::GmmuTable sgmmu;
        sgmmu.AddMap({kRoBaseVa, kRoBaseVa, 0x10000ull, 0ull, false}, false);
        sgmmu.BumpTlbEpoch();

        gpu::MframeData::SsboPatch ro_p{};
        ro_p.gpu_va = kRoBaseVa;
        ro_p.flags = 0u;
        ro_p.data.resize(0x200u);
        for (size_t k = 0; k < ro_p.data.size(); ++k) ro_p.data[k] = static_cast<uint8_t>((k * 7u + 0x5Au) & 0xFFu);

        gpu::MframeData::SsboPatch gw_p{};
        gw_p.gpu_va = kGwBaseVa;
        gw_p.flags = gpu::kStorageWritten;
        gw_p.data.assign(0x100u, 0xCCu);

        std::vector<gpu::MframeData::SsboPatch> patches{ro_p, gw_p};
        SeedReadOnlySsboPagesIntoFastmem(ro_fm.data(), ro_fm.size(), sgmmu, patches);
        // Simulate captured mf.pages overriding a word in fastmem after seeding
        const uint32_t captured_override = 0xDEADBEEFu;
        std::memcpy(ro_fm.data() + kRoBaseVa + 0x1000u, &captured_override, 4u);

        bool seed_ok = (std::memcmp(ro_fm.data() + kRoBaseVa, ro_p.data.data(), ro_p.data.size()) == 0);
        bool gw_untouched = true;
        for (size_t k = 0; k < 0x100u; ++k) {
            if (ro_fm[kGwBaseVa + k] != 0u) { gw_untouched = false; break; }
        }
        uint32_t ov_read = 0u;
        std::memcpy(&ov_read, ro_fm.data() + kRoBaseVa + 0x1000u, 4u);
        if (!seed_ok || !gw_untouched || ov_read != captured_override) {
            std::fprintf(stderr, "vk-self-test FAIL: SeedReadOnlySsboPagesIntoFastmem seed_ok=%d gw_ok=%d ov=0x%x\n",
                         seed_ok ? 1 : 0, gw_untouched ? 1 : 0, ov_read);
            ++errs;
        } else {
            std::printf("vk-self-test: SeedReadOnlySsboPagesIntoFastmem RO seed + GW isolation PASS\n");
        }
    }

    // Sub-test 7: Pillar 1 (bindless cbuf table span resolver) + Pillar 2 (set 2 GPU bindless
    // TIC/TSC descriptor buffer heap init, upload, sync, and reset under Khronos validation).
    {
        constexpr uint64_t kTblGva = 0x200000ull;
        constexpr uint64_t kMatBase = 0x220000ull;
        constexpr uint64_t kTicPoolGva = 0x240000ull;
        constexpr uint64_t kTscPoolGva = 0x260000ull;
        constexpr uint64_t kTexDataGva = 0x280000ull;
        std::vector<uint8_t> bl_fm(0x300000u, 0u);
        gpu::GmmuTable bl_gmmu;
        bl_gmmu.AddMap({kTblGva, kTblGva, 0x100000ull, 0ull, false}, false);
        bl_gmmu.BumpTlbEpoch();

        // Populate bindless cbuf descriptor table with 4 valid descriptors in [kMatBase..kMatBase+0x2000)
        // plus one out-of-bucket outlier far away (64 MiB+ away) to test dominant-bucket clustering.
        auto make_cbuf_desc = [](uint64_t va, uint64_t sz_bytes) -> uint64_t {
            return ((va >> 4) & 0xFFFFFFFFFull) | (((sz_bytes >> 4) & 0x3FFFFull) << 45);
        };
        const uint64_t descs[5] = {
            make_cbuf_desc(kMatBase + 0x0000ull, 0x100u),
            make_cbuf_desc(kMatBase + 0x0400ull, 0x200u),
            make_cbuf_desc(kMatBase + 0x1000ull, 0x400u),
            make_cbuf_desc(kMatBase + 0x1c00ull, 0x400u),
            make_cbuf_desc(0x900000000ull, 0x100u), // outlier > 64 MiB away
        };
        std::memcpy(bl_fm.data() + kTblGva + 8u, &descs[0], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 16u, &descs[1], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 24u, &descs[2], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 32u, &descs[3], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 40u, &descs[4], 8u);

        auto bl_tva = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, nullptr);
        };
        auto bl_tspan = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
            return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, out_c);
        };
        uint64_t resolved_base = 0ull;
        uint32_t resolved_sz = 0u, resolved_tbl_sz = 0u;
        // Pass packed {u32 byte_size=0x100000, u32 count=0x20000} root table hint.
        const uint64_t packed_hint = (0x20000ull << 32) | 0x100000ull;
        const bool tbl_ok = rec.TestResolveBindlessCbufTableSpan(
            kTblGva, packed_hint, bl_fm.data(), bl_tspan, bl_tva, &bl_gmmu,
            &resolved_base, &resolved_sz, &resolved_tbl_sz);

        // Populate TIC slot 37 (4x4 RGBA8 block-linear 2D texture) & TSC slot 11 (linear sampler).
        std::memset(bl_fm.data() + kTexDataGva, 0x7Fu, 512u);
        uint32_t tic37[8]{};
        tic37[0] = 0x08u | (2u << 7) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28); // RGBA8 UNORM, RGBA swiz
        tic37[1] = static_cast<uint32_t>(kTexDataGva);
        tic37[2] = static_cast<uint32_t>((kTexDataGva >> 32) & 0xFFFFu) | (3u << 21); // hdr_ver=3 (block-linear)
        tic37[3] = 0u; // bh_gobs=1, max_mip=0
        tic37[4] = (4u - 1u) | (1u << 23); // width=4, tex_type=1 (2D)
        tic37[5] = (4u - 1u); // height=4, depth=1
        std::memcpy(bl_fm.data() + kTicPoolGva + 37u * 32u, tic37, 32u);
        uint32_t tsc11[8]{};
        tsc11[0] = 0x2u | (0x2u << 3) | (0x2u << 6); // clamp-to-edge
        tsc11[1] = (2u << 0) | (2u << 4) | (2u << 6); // linear mag/min/mip
        std::memcpy(bl_fm.data() + kTscPoolGva + 11u * 32u, tsc11, 32u);

        struct BlUploadCtx {
            gpu::VkContext* vk = nullptr;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;
            bool open = false;
        } bl_up{&vk};
        {
            VkCommandPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pci.queueFamilyIndex = vk.graphics_queue_family;
            pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            vk.CreateCommandPool(vk.device, &pci, nullptr, &bl_up.pool);
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = bl_up.pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1u;
            vk.AllocateCommandBuffers(vk.device, &cbai, &bl_up.cb);
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vk.CreateFence(vk.device, &fci, nullptr, &bl_up.fence);
        }
        auto bl_ensure_cb = [](void* u) -> VkCommandBuffer {
            auto* c = static_cast<BlUploadCtx*>(u);
            if (!c->open) {
                c->vk->BeginOneShot(c->pool, c->cb);
                c->open = true;
            }
            return c->cb;
        };
        auto bl_flush_cb = [](void* u) {
            auto* c = static_cast<BlUploadCtx*>(u);
            if (!c->open) return;
            c->vk->EndCommandBuffer(c->cb);
            c->vk->ResetFence(c->fence);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1u;
            si.pCommandBuffers = &c->cb;
            c->vk->QueueSubmit(c->vk->graphics_queue, 1u, &si, c->fence);
            c->vk->WaitFence(c->fence);
            c->open = false;
        };
        gpu::BindlessDemand demand;
        auto sync = [&](uint64_t frame, const gpu::BindlessDemand* wanted) {
            rec.TestSyncBindlessTicTscHeap(kTicPoolGva, kTscPoolGva, bl_fm.data(), bl_tspan, bl_tva,
                                          &bl_gmmu, bl_ensure_cb, bl_flush_cb, &bl_up, frame, wanted);
            bl_flush_cb(&bl_up);
            return rec.TestBindlessTicActive(37);
        };
        demand.Begin();
        const bool absent = !sync(1, &demand);
        const uint32_t handle = 37u | (11u << 20);
        demand.Include(reinterpret_cast<const uint8_t*>(&handle), sizeof(handle));
        const bool appeared = sync(2, &demand);
        demand.Begin();
        const bool retired = !sync(3, &demand);
        const bool restored = sync(4, nullptr);
        const bool heap_ok = absent && appeared && retired && restored && rec.TestBindlessHeapReady() &&
                             rec.TestEmptySetDsl() != VK_NULL_HANDLE &&
                             rec.TestBindlessHeapDsl() != VK_NULL_HANDLE;
        vk.DestroyFence(vk.device, bl_up.fence, nullptr);
        vk.DestroyCommandPool(vk.device, bl_up.pool, nullptr);

        if (!tbl_ok || resolved_base != kMatBase || resolved_sz != 0x2000u ||
            resolved_tbl_sz < 0x10000u || !heap_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: Pillar1/2 bindless tbl_ok=%d base=0x%llx sz=0x%x tbl_sz=0x%x heap_ok=%d\n",
                         tbl_ok ? 1 : 0, (unsigned long long)resolved_base, resolved_sz, resolved_tbl_sz, heap_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: Pillar 1 bindless cbuf table + Pillar 2 set2 TIC/TSC heap PASS\n");
        }
    }

    // Sub-test 8: VolSlot TIC mip-range view clamping (5-mip cubemap TIC on 8-mip allocation)
    // under Khronos validation so explicit-LOD sampling clamps to populated guest mips.
    {
        VkImageView full_v = VK_NULL_HANDLE, sub_v = VK_NULL_HANDLE;
        const bool mip_ok = rec.TestVolCubeMipSubrangeView(0x8151530000ull, 8u, 0u, 5u, &full_v, &sub_v);
        if (!mip_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: VolSlot TIC mip-range clamping full=0x%llx sub=0x%llx\n",
                         (unsigned long long)full_v, (unsigned long long)sub_v);
            ++errs;
        } else {
            std::printf("vk-self-test: VolSlot TIC mip-range cubemap view clamping PASS\n");
        }
    }

    // Sub-test 9: Live cbuf range guard (1.8 GiB out-of-range
    // rejection) + PipelineCache SPIR-V hash & 1x/2x/4x MSAA key isolation.
    {
        const bool cbuf_null_ok = (rec.TryMapCbufHostPtr(0ull, 0u, 8u) == nullptr);
        const bool cbuf_oob_ok = (rec.TryMapCbufHostPtr(0xFFFFFFFF00000000ull, 0u, 8u) == nullptr) &&
                                 (rec.TryMapCbufHostPtr(0x100000000ull, 1876u << 20, 8u) == nullptr);
        const bool ssbo_oob_ok = !rec.IsValidSsboHostRange(0xFFFFFFFF00000000ull, 64ull);
        shader::PipelineCache key_cache{};
        shader::Switch2GraphicsSpirvPair p_a{};
        p_a.vs_spirv = {0x07230203u, 0x00010500u, 0u, 10u, 0u, 0xAAAAAAAAu};
        p_a.fs_spirv = {0x07230203u, 0x00010500u, 0u, 10u, 0u, 0x11111111u};
        shader::Switch2GraphicsSpirvPair p_b = p_a;
        p_b.fs_spirv.back() = 0x22222222u;
        const uint64_t k_a1 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 1u);
        const uint64_t k_b1 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_b, 1u);
        const uint64_t k_a2 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 2u);
        const uint64_t k_a4 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 4u);
        const bool key_ok = (k_a1 != k_b1) && (k_a1 != k_a2) && (k_a2 != k_a4) && (k_a1 != k_a4);
        if (!cbuf_null_ok || !cbuf_oob_ok || !ssbo_oob_ok || !key_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: oracle15 guards null=%d oob=%d ssbo=%d key=%d\n",
                         cbuf_null_ok ? 1 : 0, cbuf_oob_ok ? 1 : 0, ssbo_oob_ok ? 1 : 0, key_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: cbuf range guards + SPIR-V/MSAA key isolation PASS\n");
        }
    }

    // Frame M1: Giant-pass (>5,000 draws) PS5 RADV command-stream splitting
    // M1a: Single pass with 5,120 draws WITH occlusion queries both in an earlier pass (frame-wide
    //      has_occ_spans=true) AND spanning split boundaries inside the giant pass itself.
    // M1b: Single 4x MSAA pass with 5,120 draws WITH an inline resolve attachment
    //      (VK_RESOLVE_MODE_AVERAGE_BIT + VK_ATTACHMENT_STORE_OP_DONT_CARE) verifying that
    //      intermediate splits suppress resolve + preserve MSAA samples and resolve runs once at the end.
    {
        auto compile_m1_pipe = [&](uint64_t vs_va, uint64_t fs_va, uint8_t msaa_n) -> uint32_t {
            shader::Switch2GraphicsSpirvPair mpair{};
            mpair.ok = true;
            mpair.frag_color_mask = 0xFu;
            mpair.vs_cbuf_mask = 1u;
            mpair.vs_cbuf_sizes[0] = 256u;
            mpair.vs_spirv.assign(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
            mpair.fs_spirv.assign(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 1u;
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            mpair.bindings.push_back(ubo);
            shader::PipelineCache::PendingAcoJob mjob{};
            shader::CompiledPipeline mmeta{};
            const VkFormat mfmt = VK_FORMAT_R8G8B8A8_UNORM;
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(mpair), nullptr, nullptr,
                    4u, 0u, mfmt, 1u, 0u, 0xFFFFFFFFu, &mfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &mmeta, &mjob, 0ull, 0ull, 0u, 0u, msaa_n)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(mmeta), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            mjob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(mjob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        constexpr uint32_t kM1W = 64u;
        constexpr uint32_t kM1H = 64u;
        constexpr uint32_t kM1Draws = 5120u;
        constexpr uint64_t kM1Vs1x = 0x48000ull;
        constexpr uint64_t kM1Fs1x = 0x48100ull;
        constexpr uint64_t kM1Vs4x = 0x48200ull;
        constexpr uint64_t kM1Fs4x = 0x48300ull;
        constexpr uint64_t kM1UboBlueVa   = 0x4E00000ull;
        constexpr uint64_t kM1UboTinyVa   = 0x4E00100ull;
        constexpr uint64_t kM1UboYellowVa = 0x4E00200ull;
        constexpr uint64_t kM1UboGreenVa  = 0x4E00300ull;
        constexpr uint64_t kM1aOccRtVa    = 0x4E10000ull;
        constexpr uint64_t kM1aMainRtVa   = 0x4E20000ull;
        constexpr uint64_t kM1aRbVa       = 0x4E30000ull;
        constexpr uint64_t kM1aOcc0Va     = 0x4E40000ull;
        constexpr uint64_t kM1aOcc1Va     = 0x4E40100ull;
        constexpr uint64_t kM1bMsaaRtVa   = 0x4E50000ull;

        const float ubo_blue[8]   = {-0.50f,  0.00f, 0.80f, 0.80f, 0.0f, 0.0f, 1.0f, 1.0f};
        const float ubo_tiny[8]   = {-0.92f, -0.92f, 0.04f, 0.04f, 0.2f, 0.2f, 0.2f, 1.0f};
        const float ubo_yellow[8] = { 0.00f,  0.65f, 0.40f, 0.40f, 1.0f, 1.0f, 0.0f, 1.0f};
        const float ubo_green[8]  = { 0.50f,  0.00f, 0.80f, 0.80f, 0.0f, 1.0f, 0.0f, 1.0f};
        std::memcpy(fastmem + kM1UboBlueVa,   ubo_blue,   sizeof(ubo_blue));
        std::memcpy(fastmem + kM1UboTinyVa,   ubo_tiny,   sizeof(ubo_tiny));
        std::memcpy(fastmem + kM1UboYellowVa, ubo_yellow, sizeof(ubo_yellow));
        std::memcpy(fastmem + kM1UboGreenVa,  ubo_green,  sizeof(ubo_green));

        struct alignas(64) SingleUboBlock {
            uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                std::memset(mem, 0, sizeof(mem));
                auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                b->guest_mask[0] = 1u;
                b->present_mask[0] = 1u;
                b->owner_draw = owner_draw;
                b->stage_off[0] = 0u;
                b->stage_off[1] = 1u;
                b->stage_off[2] = 1u;
                b->count = 1u;
                b->Entry(0u, 0u) = {gva, 0ull, 256u, 0u, 0u, 0u, 0u};
                return b;
            }
        };

        gpu::DrawRenderState m1_state{};
        m1_state.vp_w = static_cast<float>(kM1W);
        m1_state.vp_h = static_cast<float>(kM1H);
        m1_state.vp_max_z = 1.0f;
        m1_state.has_viewport = true;
        m1_state.sc_w = kM1W;
        m1_state.sc_h = kM1H;
        m1_state.has_scissor = true;
        m1_state.color_mask_packed = 0xFFFFFFFFu;

        // ---- Frame M1a: 5,120 draws in a single pass + occlusion queries (other pass & cross-split) ----
        const uint32_t m1a_pid = compile_m1_pipe(kM1Vs1x, kM1Fs1x, 1u);
        if (m1a_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame M1a 1x pipeline creation failed\n");
            ++errs;
        } else {
            std::memset(fastmem + kM1aRbVa, 0xCC, kM1W * kM1H * 4u);
            std::memset(fastmem + kM1aOcc0Va, 0xAA, 32u);
            std::memset(fastmem + kM1aOcc1Va, 0xAA, 32u);
            rec.BeginFrameSlot(1u);

            std::vector<gpu::PassBatch> m1a_passes(2);
            // Pass 0: small pass with 1 draw under occlusion query 0
            m1a_passes[0].pass_index = 0u;
            m1a_passes[0].rt_va = kM1aOccRtVa;
            m1a_passes[0].rt_vas[0] = kM1aOccRtVa;
            m1a_passes[0].rt_count = 1u;
            m1a_passes[0].width = kM1W;
            m1a_passes[0].height = kM1H;
            m1a_passes[0].rt0_fmt = 0xD5u;
            m1a_passes[0].rt_fmts[0] = 0xD5u;
            m1a_passes[0].clear_on_load = true;
            m1a_passes[0].rt_clear_mask = 1u;
            m1a_passes[0].clear_color[3] = 1.0f;
            m1a_passes[0].rt_clear_colors[0][3] = 1.0f;
            m1a_passes[0].first_draw = 0u;
            m1a_passes[0].draw_count = 1u;

            // Pass 1: giant single pass with 5,120 draws (spanning 5 split render segments)
            m1a_passes[1].pass_index = 1u;
            m1a_passes[1].rt_va = kM1aMainRtVa;
            m1a_passes[1].rt_vas[0] = kM1aMainRtVa;
            m1a_passes[1].rt_count = 1u;
            m1a_passes[1].width = kM1W;
            m1a_passes[1].height = kM1H;
            m1a_passes[1].rt0_fmt = 0xD5u;
            m1a_passes[1].rt_fmts[0] = 0xD5u;
            m1a_passes[1].clear_on_load = true;
            m1a_passes[1].rt_clear_mask = 1u;
            m1a_passes[1].clear_color[0] = 0.1f; m1a_passes[1].clear_color[1] = 0.1f;
            m1a_passes[1].clear_color[2] = 0.1f; m1a_passes[1].clear_color[3] = 1.0f;
            std::memcpy(m1a_passes[1].rt_clear_colors[0], m1a_passes[1].clear_color, 16u);
            m1a_passes[1].first_draw = 1u;
            m1a_passes[1].draw_count = kM1Draws;

            SingleUboBlock blk_p0, blk_blue, blk_tiny, blk_yellow, blk_green;
            auto* cb_p0     = blk_p0.Init(kM1UboBlueVa, 0u);
            auto* cb_blue   = blk_blue.Init(kM1UboBlueVa, 1u);
            auto* cb_tiny   = blk_tiny.Init(kM1UboTinyVa, 2u);
            auto* cb_yellow = blk_yellow.Init(kM1UboYellowVa, 1u + 1500u);
            auto* cb_green  = blk_green.Init(kM1UboGreenVa, 1u + kM1Draws - 1u);

            const uint32_t total_m1a_draws = 1u + kM1Draws;
            std::vector<gpu::DrawPacket> m1a_draws(total_m1a_draws);
            std::vector<gpu::DrawResources> m1a_res(total_m1a_draws);
            for (uint32_t di = 0u; di < total_m1a_draws; ++di) {
                std::memset(static_cast<void*>(&m1a_res[di]), 0, sizeof(gpu::DrawResources));
                m1a_draws[di].pass_index = (di == 0u) ? 0u : 1u;
                m1a_draws[di].pipeline_id = m1a_pid;
                m1a_draws[di].vertex_count = 3u;
                m1a_draws[di].instance_count = 1u;
                m1a_draws[di].topology = 4u;
                m1a_draws[di].vs_gpu_va = kM1Vs1x;
                m1a_draws[di].fs_gpu_va = kM1Fs1x;
                m1a_res[di].state = &m1_state;
                if (di == 0u) m1a_res[di].cbufs = cb_p0;
                else if (di == 1u) m1a_res[di].cbufs = cb_blue;
                else if (di == 1u + 1500u) m1a_res[di].cbufs = cb_yellow;
                else if (di == total_m1a_draws - 1u) m1a_res[di].cbufs = cb_green;
                else m1a_res[di].cbufs = cb_tiny;
            }

            std::vector<gpu::OccSpan> m1a_spans = {
                {0u, 1u},              // Pass 0 query
                {1u + 1000u, 2000u},   // Giant Pass 1 query spanning across split render segments!
            };
            std::vector<gpu::OcclusionQueryOp> m1a_queries = {
                {0u, 1u, kM1aOcc0Va, true},
                {1u, 1u, kM1aOcc1Va, true},
            };
            const gpu::OccQueryFrame m1a_occ{&m1a_spans, &m1a_queries};

            std::vector<gpu::GpuCopyPacket> m1a_copies(1);
            m1a_copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            m1a_copies[0].before_pass_index = 2u;
            m1a_copies[0].dst_linear = 1u;
            m1a_copies[0].src_rt_fmt = 0xD5u;
            m1a_copies[0].src_va = kM1aMainRtVa;
            m1a_copies[0].dst_va = kM1aRbVa;
            m1a_copies[0].src_w = kM1W; m1a_copies[0].src_h = kM1H;
            m1a_copies[0].dst_w = kM1W; m1a_copies[0].dst_h = kM1H;
            m1a_copies[0].sx1 = static_cast<int32_t>(kM1W); m1a_copies[0].sy1 = static_cast<int32_t>(kM1H);
            m1a_copies[0].dx1 = static_cast<int32_t>(kM1W); m1a_copies[0].dy1 = static_cast<int32_t>(kM1H);
            m1a_copies[0].dst_pitch = kM1W * 4u;
            m1a_copies[0].bpp = 4u;

            rec.ResolveDrawTextures(fastmem, m1a_passes, m1a_draws, m1a_res, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &m1a_copies);
            const auto ft_m1a = rec.RenderFrameParallel(m1a_passes, m1a_draws, 4u, nullptr, false,
                                                        &m1a_res, nullptr, &m1a_copies, nullptr, &m1a_occ);
            const uint32_t m1a_splits = rec.LastFrameRenderSplits();
            rec.CompleteSlotFence(1u);
            rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 777777ull, false);
            uint64_t q0[2]{}, q1[2]{};
            std::memcpy(q0, fastmem + kM1aOcc0Va, sizeof(q0));
            std::memcpy(q1, fastmem + kM1aOcc1Va, sizeof(q1));
            uint32_t px_l = 0u, px_r = 0u, px_bg = 0u;
            std::memcpy(&px_l,  fastmem + kM1aRbVa + (35u * kM1W + 16u) * 4u, 4u);
            std::memcpy(&px_r,  fastmem + kM1aRbVa + (35u * kM1W + 48u) * 4u, 4u);
            std::memcpy(&px_bg, fastmem + kM1aRbVa + (4u  * kM1W + 32u) * 4u, 4u);
            uint8_t rl, gl, bl, rr, gr, br, rbg, gbg, bbg;
            unpack_rgb(px_l, rl, gl, bl);
            unpack_rgb(px_r, rr, gr, br);
            unpack_rgb(px_bg, rbg, gbg, bbg);
            if (!ft_m1a.ok || m1a_splits < 4u || q0[0] == 0ull || q1[0] == 0ull ||
                q0[1] != 777777ull || q1[1] != 777777ull ||
                rl > 4u || gl > 4u || bl < 250u ||
                rr > 4u || gr < 250u || br > 4u ||
                rbg < 20u || rbg > 32u || gbg < 20u || gbg > 32u || bbg < 20u || bbg > 32u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: Frame M1a giant-pass+occ ok=%d splits=%u q0=%llu q1=%llu "
                             "L=(%u,%u,%u) R=(%u,%u,%u) BG=(%u,%u,%u)\n",
                             ft_m1a.ok ? 1 : 0, m1a_splits,
                             static_cast<unsigned long long>(q0[0]), static_cast<unsigned long long>(q1[0]),
                             rl, gl, bl, rr, gr, br, rbg, gbg, bbg);
                ++errs;
            } else {
                std::printf("vk-self-test: Frame M1a giant-pass (5120 draws, %u splits) + cross-split occ (q0=%llu q1=%llu) PASS\n",
                            m1a_splits, static_cast<unsigned long long>(q0[0]), static_cast<unsigned long long>(q1[0]));
            }
        }

        // ---- Frame M1b: 5,120 draws in a single 4x MSAA pass with inline VK_RESOLVE_MODE_AVERAGE_BIT ----
        const uint32_t m1b_pid = compile_m1_pipe(kM1Vs4x, kM1Fs4x, 4u);
        if (m1b_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame M1b 4x MSAA pipeline creation failed\n");
            ++errs;
        } else {
            VkImage res_img = VK_NULL_HANDLE;
            VkDeviceMemory res_mem = VK_NULL_HANDLE;
            VkImageView res_view = VK_NULL_HANDLE;
            VkCommandPool m1_pool = VK_NULL_HANDLE;
            VkCommandBuffer m1_cb = VK_NULL_HANDLE;
            gpu::DeviceBumpBuffer m1_rb;
            bool m1b_setup_ok = false;

            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_R8G8B8A8_UNORM;
            ici.extent = {kM1W, kM1H, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = 1u;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vk.CreateImage(vk.device, &ici, nullptr, &res_img) == VK_SUCCESS) {
                VkMemoryRequirements mr{};
                vk.GetImageMemoryRequirements(vk.device, res_img, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (vk.AllocateMemory(vk.device, &mai, nullptr, &res_mem) == VK_SUCCESS &&
                    vk.BindImageMemory(vk.device, res_img, res_mem, 0) == VK_SUCCESS) {
                    VkImageViewCreateInfo ivci{};
                    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    ivci.image = res_img;
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
                    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, vk.graphics_queue_family};
                    if (vk.CreateImageView(vk.device, &ivci, nullptr, &res_view) == VK_SUCCESS &&
                        vk.CreateCommandPool(vk.device, &pci, nullptr, &m1_pool) == VK_SUCCESS &&
                        m1_rb.Init(&vk, kM1W * kM1H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                                        m1_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                        if (vk.AllocateCommandBuffers(vk.device, &cai, &m1_cb) == VK_SUCCESS) {
                            m1b_setup_ok = true;
                        }
                    }
                }
            }
            if (!m1b_setup_ok) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame M1b resolve image setup failed\n");
                ++errs;
            } else {
                // Transition 1x resolve target UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL before rendering
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk.BeginCommandBuffer(m1_cb, &cbi);
                VkImageMemoryBarrier to_col{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                            0u, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                            res_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
                vk.CmdPipelineBarrier(m1_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      0u, 0u, nullptr, 0u, nullptr, 1u, &to_col);
                vk.EndCommandBuffer(m1_cb);
                VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &m1_cb, 0u, nullptr};
                vk.QueueSubmit(vk.graphics_queue, 1u, &si0, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);
                vk.ResetCommandPool(vk.device, m1_pool, 0u);

                rec.BeginFrameSlot(0u);
                std::vector<gpu::PassBatch> m1b_passes(1);
                m1b_passes[0].pass_index = 0u;
                m1b_passes[0].rt_va = kM1bMsaaRtVa;
                m1b_passes[0].rt_vas[0] = kM1bMsaaRtVa;
                m1b_passes[0].rt_count = 1u;
                m1b_passes[0].width = kM1W;
                m1b_passes[0].height = kM1H;
                m1b_passes[0].rt0_fmt = 0xD5u;
                m1b_passes[0].rt_fmts[0] = 0xD5u;
                m1b_passes[0].msaa_samples = 4u;
                m1b_passes[0].clear_on_load = true;
                m1b_passes[0].rt_clear_mask = 1u;
                m1b_passes[0].clear_color[0] = 0.1f; m1b_passes[0].clear_color[1] = 0.1f;
                m1b_passes[0].clear_color[2] = 0.1f; m1b_passes[0].clear_color[3] = 1.0f;
                std::memcpy(m1b_passes[0].rt_clear_colors[0], m1b_passes[0].clear_color, 16u);
                m1b_passes[0].first_draw = 0u;
                m1b_passes[0].draw_count = kM1Draws;

                SingleUboBlock blk_b, blk_t, blk_g;
                auto* cb_b = blk_b.Init(kM1UboBlueVa, 0u);
                auto* cb_t = blk_t.Init(kM1UboTinyVa, 1u);
                auto* cb_g = blk_g.Init(kM1UboGreenVa, kM1Draws - 1u);

                std::vector<gpu::DrawPacket> m1b_draws(kM1Draws);
                std::vector<gpu::DrawResources> m1b_res(kM1Draws);
                for (uint32_t di = 0u; di < kM1Draws; ++di) {
                    std::memset(static_cast<void*>(&m1b_res[di]), 0, sizeof(gpu::DrawResources));
                    m1b_draws[di].pass_index = 0u;
                    m1b_draws[di].pipeline_id = m1b_pid;
                    m1b_draws[di].vertex_count = 3u;
                    m1b_draws[di].instance_count = 1u;
                    m1b_draws[di].topology = 4u;
                    m1b_draws[di].vs_gpu_va = kM1Vs4x;
                    m1b_draws[di].fs_gpu_va = kM1Fs4x;
                    m1b_res[di].state = &m1_state;
                    if (di == 0u) m1b_res[di].cbufs = cb_b;
                    else if (di == kM1Draws - 1u) m1b_res[di].cbufs = cb_g;
                    else m1b_res[di].cbufs = cb_t;
                }

                rec.ResolveDrawTextures(fastmem, m1b_passes, m1b_draws, m1b_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, nullptr);
                // Attach 1x inline MSAA resolve with STORE_OP_DONT_CARE on the 4x MSAA target so any
                // broken intermediate storeOp or premature resolve loses segment 0's blue triangle!
                rec.test_inline_resolve_ = {0u, res_view, VK_RESOLVE_MODE_AVERAGE_BIT,
                                            VK_ATTACHMENT_STORE_OP_DONT_CARE};
                const auto ft_m1b = rec.RenderFrameParallel(m1b_passes, m1b_draws, 4u, nullptr, false,
                                                            &m1b_res, nullptr, nullptr, nullptr, nullptr);
                rec.test_inline_resolve_ = {};
                const uint32_t m1b_splits = rec.LastFrameRenderSplits();
                rec.CompleteSlotFence(0u);

                // Read back the 1x resolved image
                vk.BeginCommandBuffer(m1_cb, &cbi);
                VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                            res_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
                vk.CmdPipelineBarrier(m1_cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      0u, 0u, nullptr, 0u, nullptr, 1u, &to_src);
                VkBufferImageCopy bic{};
                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                bic.imageExtent = {kM1W, kM1H, 1u};
                vk.CmdCopyImageToBuffer(m1_cb, res_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        m1_rb.Handle(), 1u, &bic);
                vk.EndCommandBuffer(m1_cb);
                vk.QueueSubmit(vk.graphics_queue, 1u, &si0, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);

                const auto* rpx = reinterpret_cast<const uint32_t*>(m1_rb.MappedBase());
                uint8_t rl, gl, bl, rr, gr, br, rbg, gbg, bbg;
                unpack_rgb(rpx[35u * kM1W + 16u], rl, gl, bl);
                unpack_rgb(rpx[35u * kM1W + 48u], rr, gr, br);
                unpack_rgb(rpx[4u  * kM1W + 32u], rbg, gbg, bbg);
                if (!ft_m1b.ok || m1b_splits < 4u ||
                    rl > 4u || gl > 4u || bl < 250u ||
                    rr > 4u || gr < 250u || br > 4u ||
                    rbg < 20u || rbg > 32u || gbg < 20u || gbg > 32u || bbg < 20u || bbg > 32u) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame M1b 4xMSAA+inline-resolve ok=%d splits=%u "
                                 "L=(%u,%u,%u) R=(%u,%u,%u) BG=(%u,%u,%u)\n",
                                 ft_m1b.ok ? 1 : 0, m1b_splits,
                                 rl, gl, bl, rr, gr, br, rbg, gbg, bbg);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame M1b giant-pass 4x MSAA (5120 draws, %u splits) + deferred inline resolve PASS\n",
                                m1b_splits);
                }
            }
            vk.DeviceWaitIdle(vk.device);
            m1_rb.Shutdown();
            if (m1_pool) vk.DestroyCommandPool(vk.device, m1_pool, nullptr);
            if (res_view) vk.DestroyImageView(vk.device, res_view, nullptr);
            if (res_img) vk.DestroyImage(vk.device, res_img, nullptr);
            if (res_mem) vk.FreeMemory(vk.device, res_mem, nullptr);
        }
    }

}

} // namespace mariachii::replay_detail

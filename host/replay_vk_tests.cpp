// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

namespace mariachii::replay_detail {

static bool TestAliasSnapshot(gpu::ParallelRecorder& rec) {
    constexpr uint64_t page = cpu::kDirtyPageSize;
    constexpr uint64_t src = (8ull << 20) - page, dst = (256ull << 20) - page;
    std::vector<uint8_t> pages(4 * cpu::kDirtyPageEntries);
    uint8_t* ring[4]{};
    for (uint32_t i = 0; i < 4; ++i) ring[i] = pages.data() + i * cpu::kDirtyPageEntries;
    rec.SetDirtyPageRing(ring);
    rec.SetCurrentDirtyTableIndex(0, false);
    rec.AddHwAliasRange(dst, src, 3 * page);
    rec.BeginDirtyPageSnapshot();
    ring[3][src / page + 1] = cpu::kDirtyPageCpuBit;
    ring[0][dst / page + 2] = cpu::kDirtyPageGpuReadbackBit;
    bool ok = rec.IsCpuDirtyPageRange(dst, 2 * page) &&
              !rec.IsDirtyPageRangeCurFrame(dst, 2 * page) &&
              !rec.IsCpuDirtyPageRange(src + 2 * page, page) &&
              rec.IsDirtyPageRangeCurFrame(src + 2 * page, page) &&
              !rec.IsDirtyPageRange(src + 3 * page, page);
    rec.RemoveHwAliasRange(dst, 3 * page);
    ok &= rec.IsCpuDirtyPageRange(dst + page, page);
    rec.SetCurrentDirtyTableIndex(0, false);
    rec.BeginDirtyPageSnapshot();
    ok &= !rec.IsCpuDirtyPageRange(dst + page, page) &&
          !rec.IsDirtyPageRangeCurFrame(src + 2 * page, page);
    uint8_t* empty[4]{};
    rec.SetDirtyPageRing(empty);
    rec.SetCurrentDirtyTableIndex(0);
    return ok;
}

static bool TestShaderRemap(gpu::ParallelRecorder& rec, uint8_t* memory) {
    // Three GPU pages across a dirty-table boundary, with an EXIT on the last page.
    constexpr uint64_t code = 0x4c03ff0, middle = code + 16, end = middle + 4096;
    constexpr uint32_t exit_op[] = {0x0000794du, 0u, 0x03800000u, 0x000fea00u};
    std::memcpy(memory + end, exit_op, sizeof(exit_op));
    struct Mapping {
        uint8_t* base;
        uint64_t middle_cpu;
        size_t reads = 0;
    } mapping{memory, middle};
    auto translate = [](uint64_t va, void* ctx) -> uint64_t {
        auto& m = *static_cast<Mapping*>(ctx);
        return va >= middle && va < end ? m.middle_cpu + (va - middle) : va;
    };
    rec.SetSafeReadGuestCpu([](uint64_t va, void* dst, size_t bytes, void* ctx) {
        auto& m = *static_cast<Mapping*>(ctx);
        ++m.reads;
        std::memcpy(dst, m.base + va, bytes);
        return true;
    }, &mapping);
    std::vector<uint8_t> dirty(cpu::kDirtyPageEntries);
    rec.SetDirtyPageTable(dirty.data());
    auto stamp = [&] {
        rec.RecordShaderCodeStamp(code, code, memory, translate, &mapping, true, false);
    };
    auto verify = [&](uint64_t epoch, bool force = false) {
        mapping.reads = 0;
        rec.SetGpuTlbEpoch(epoch);
        rec.VerifyCachedShaders(memory, translate, &mapping, force);
        return rec.OverlapsExactShaderSpan(end, end + 16);
    };
    stamp();
    bool ok = verify(1);
    ok &= verify(2) && !mapping.reads;  // unrelated mapping, no code reads
    ok &= verify(3, true) && mapping.reads == 3;
    rec.SetDirtyPageTable(nullptr);
    ok &= verify(4) && mapping.reads == 3;
    rec.SetDirtyPageTable(dirty.data());
    dirty[end >> cpu::kDirtyPageShift] = cpu::kDirtyPageCpuBit;
    memory[end + 8] ^= 1;
    ok &= !verify(5) && mapping.reads == 3;
    memory[end + 8] ^= 1;
    dirty[end >> cpu::kDirtyPageShift] = 0;
    stamp();
    mapping.middle_cpu += 0x10000;
    memory[mapping.middle_cpu] = 1;
    ok &= !verify(6);
    stamp();  // Discontiguous backing must keep taking the full verification path.
    ok &= verify(7) && mapping.reads == 3;
    dirty[(middle + 0x8000) >> cpu::kDirtyPageShift] = cpu::kDirtyPageCpuBit;
    ok &= verify(7) && mapping.reads == 0; // Unrelated data between code pages.
    dirty[(middle + 0x8000) >> cpu::kDirtyPageShift] = 0;
    dirty[mapping.middle_cpu >> cpu::kDirtyPageShift] = cpu::kDirtyPageCpuBit;
    ok &= verify(7) && mapping.reads == 3;
    dirty[mapping.middle_cpu >> cpu::kDirtyPageShift] = 0;
    memory[mapping.middle_cpu] = 0;
    ok &= !verify(8);
    mapping.middle_cpu = middle;
    stamp();
    dirty[code >> cpu::kDirtyPageShift] = cpu::kDirtyPageGpuReadbackBit;
    ok &= verify(9) && mapping.reads == 3;
    dirty[code >> cpu::kDirtyPageShift] = 0;
    mapping.middle_cpu += 0x10000;  // Same bytes, different dirty-page coverage.
    ok &= !verify(10, true);
    rec.SetSafeReadGuestCpu(nullptr, nullptr);
    rec.SetDirtyPageTable(nullptr);
    rec.SetGpuTlbEpoch(0);
    std::memset(memory + end, 0, sizeof(exit_op));
    return ok;
}

static bool TestShaderVerificationBatch(gpu::ParallelRecorder& rec, uint8_t* memory) {
    constexpr uint64_t base = 0x4000000, unit = 65536, count = 32;
    constexpr uint32_t exit_op[] = {0x0000794du, 0u, 0x03800000u, 0x000fea00u};
    struct Source {
        uint8_t* base;
        uint64_t remap = 0, unreadable = 0;
        std::atomic<uint32_t> reads{0};
        std::atomic<uint64_t> bytes{0};
    } src{memory};
    auto translate = [](uint64_t va, void* user) -> uint64_t {
        const auto& s = *static_cast<Source*>(user);
        return va == s.remap ? va + count * unit : va;
    };
    auto read = [](uint64_t va, void* dst, size_t n, void* user) {
        auto& s = *static_cast<Source*>(user);
        s.reads.fetch_add(1, std::memory_order_relaxed);
        s.bytes.fetch_add(n, std::memory_order_relaxed);
        if (va <= s.unreadable && s.unreadable - va < n) return false;
        std::memcpy(dst, s.base + va, n);
        return true;
    };
    rec.SetSafeReadGuestCpu(read, &src);
    auto code = [](uint64_t i) { return base + i * unit + 16; };
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t va = code(i);
        std::memset(memory + va, 0, unit);
        std::memcpy(memory + va + unit - sizeof(exit_op), exit_op, sizeof(exit_op));
        rec.RecordShaderCodeStamp(va, va, memory, translate, &src, true, false);
    }
    // Time identical work on both paths, but gate on bytes and call counts.
    bool ok = true;
    uint64_t timings[2][7]{};
    for (int trial = 0; trial < 7; ++trial) {
        for (int order = 0; order < 2; ++order) {
            const bool batch = (trial + order) & 1;
            rec.SetSafeReadGuestCpu(read, &src, batch);
            src.reads = 0;
            src.bytes = 0;
            const auto begin = platform::NowNs();
            rec.VerifyCachedShaders(memory, translate, &src, true);
            timings[batch][trial] = platform::NowNs() - begin;
            ok &= src.reads == (batch ? 2 : 17) * count && src.bytes == count * unit;
        }
    }
    for (auto& times : timings) std::sort(std::begin(times), std::end(times));
    std::printf("vk-self-test: verify 2 MiB median (us) serial=%.1f batch=%.1f\n",
                timings[0][3] / 1000.0, timings[1][3] / 1000.0);
    // A mapping event after the first check reaches the non-forced compute recheck.
    rec.SetSafeReadGuestCpu(read, &src, /*worker_safe=*/true);
    rec.SetGpuTlbEpoch(11);
    src.reads = 0;
    src.bytes = 0;
    rec.VerifyCachedShaders(memory, translate, &src, false);
    ok &= src.reads == 2 * count && src.bytes == count * unit;
    // A dirty interior byte, an interior remap and a failed read are independent.
    memory[code(2) + 12345] ^= 1;
    src.remap = base + 11 * unit + 3 * 4096;
    src.unreadable = code(29) + unit - 1;
    rec.SetGpuTlbEpoch(12);
    rec.VerifyCachedShaders(memory, translate, &src, true);
    for (uint64_t i = 0; i < count; ++i) {
        const bool keep = i != 2 && i != 11 && i != 29;
        ok &= rec.OverlapsExactShaderSpan(code(i), code(i) + 16) == keep;
    }
    rec.InvalidateShaderByVa(UINT64_MAX);
    rec.SetSafeReadGuestCpu(nullptr, nullptr);
    rec.SetGpuTlbEpoch(0);
    std::memset(memory + code(0), 0, count * unit);
    return ok;
}

int RunVkMultiFrameSelfTest(bool force_sw, uint32_t serial_ns_limit) {
    const uint64_t t0 = platform::NowNs();
    if (force_sw) {
        setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    }

    gpu::VkContext vk;
    if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
        if (!force_sw) {
            setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
            if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
                std::fprintf(stderr, "vk-self-test FAIL: VkContext::Init failed on both HW and llvmpipe\n");
                return 1;
            }
        } else {
            std::fprintf(stderr, "vk-self-test FAIL: VkContext::Init failed\n");
            return 1;
        }
    }
    std::printf("vk-self-test: Vulkan device = %s (occ_precise=%d)\n",
                vk.props.deviceName, vk.has_occlusion_query_precise ? 1 : 0);

    // Sparse guest fastmem backing (map 64 MiB at guest VA 0x1000000..0x5000000)
    constexpr uint64_t kGuestLo = 0x1000000ull;
    constexpr size_t kGuestSize = 64u << 20;
    void* raw_mem = mmap(nullptr, kGuestSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_mem == MAP_FAILED) {
        std::fprintf(stderr, "vk-self-test FAIL: mmap failed\n");
        vk.Shutdown();
        return 1;
    }
    auto* fastmem = static_cast<uint8_t*>(raw_mem) - kGuestLo;
    auto translate_va = [](uint64_t gva, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return gva;
        return 0ull;
    };
    auto translate_span = [](uint64_t gva, uint64_t* out_c, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    };
    auto translate_span_ts = [](uint64_t gva, uint64_t* out_c, uint32_t, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    };

    auto rec_owner = std::make_unique<gpu::ParallelRecorder>();
    auto& rec = *rec_owner;
    // No guest prewarm here. Only the recorder's built-in pipelines are created during Init.
    static PFN_vkCreateComputePipelines create;
    static VkPipelineCache shared;
    static uint32_t created;
    create = vk.CreateComputePipelines;
    shared = VK_NULL_HANDLE;
    created = 0;
    vk.CreateComputePipelines = [](VkDevice device, VkPipelineCache cache, uint32_t count,
                                   const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks* alloc,
                                   VkPipeline* pipelines) {
        if (!created) shared = cache;
        if (cache != shared) shared = VK_NULL_HANDLE;
        created += count;
        return create(device, cache, count, info, alloc, pipelines);
    };
    const bool ready = rec.Init(&vk);
    vk.CreateComputePipelines = create;
    if (!ready || created < 2 || !shared) {
        std::fprintf(stderr, "vk-self-test FAIL: recorder init=%d, built-in pipelines=%u, shared cache=%d\n",
                     ready, created, shared != VK_NULL_HANDLE);
        if (ready) rec.Shutdown();
        munmap(raw_mem, kGuestSize);
        vk.Shutdown();
        return 1;
    }
    constexpr uint32_t W = gpu::ParallelRecorder::kRtWidth;
    constexpr uint32_t H = gpu::ParallelRecorder::kRtHeight;
    constexpr uint64_t kRtVa = 0x2000000ull;
    constexpr uint64_t kOccVisVa = 0x2800000ull;
    constexpr uint64_t kOccCulledVa = 0x2800010ull;

    rec.SetPresentSurface(kRtVa, W, H, false);
    rec.SetForceReadback(true);

    auto fe_owner = std::make_unique<gpu::Stage1FrontEnd>();
    auto& fe = *fe_owner;
    fe.Init(&rec.UboRing(), rec.DescriptorStride());
    fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
        return nullptr;
    }, fastmem);

    auto hdr = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto hdr_ni = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (3u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto f32u = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
    auto unpack_rgb = [&](uint32_t px, uint8_t& r, uint8_t& g, uint8_t& b) {
        const bool bgra = (rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_UNORM ||
                           rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_SRGB);
        const uint8_t c0 = static_cast<uint8_t>(px & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((px >> 8) & 0xFFu);
        const uint8_t c2 = static_cast<uint8_t>((px >> 16) & 0xFFu);
        r = bgra ? c2 : c0;
        g = c1;
        b = bgra ? c0 : c2;
    };

    int errs = 0;
    if (!TestAliasSnapshot(rec)) {
        std::fprintf(stderr, "vk-self-test FAIL: dirty alias snapshot coverage\n");
        ++errs;
    }
    if (!TestShaderRemap(rec, fastmem)) {
        std::fprintf(stderr, "vk-self-test FAIL: shader page remap and dirty tracking\n");
        ++errs;
    }
    if (!TestShaderVerificationBatch(rec, fastmem)) {
        std::fprintf(stderr, "vk-self-test FAIL: batched shader verification\n");
        ++errs;
    }
    // Exercise the transition high-water mark plus deferred 64 KiB worker requests
    // in each frame slot. The following BeginFrame resets the bump pointer.
    for (uint32_t slot = 0; slot < gpu::ParallelRecorder::kUboSlots; ++slot) {
        fe.BeginFrame(slot);
        auto& ring = rec.UboRing();
        const size_t half = rec.UboSliceSize();
        const size_t prefix = slot * half + 50310144u;
        if (ring.UsedBytesSlot(slot) > prefix ||
            !ring.AllocateSlot(slot, prefix - ring.UsedBytesSlot(slot), 1, nullptr, nullptr)) {
            ++errs;
            continue;
        }
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t offset = 0;
            if (!ring.AllocateAtomicSlot(slot, 65536, 256, nullptr, nullptr, &offset) ||
                offset != prefix + i * 65536u || ring.UsedBytesSlot(slot) > (slot + 1) * half) {
                std::fprintf(stderr, "vk-self-test FAIL: deferred UBO capacity in slot %u\n", slot);
                ++errs;
                break;
            }
        }
    }
    // ---- Frame 0 (Slot 0): Full blue clear + partial-scissor green ClearRectOp ----
    {
        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const uint32_t pb0[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(0.0f), f32u(0.25f), f32u(0.75f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu, // full RT clear to blue
            hdr(0x0380u, 3u), 1u, (1280u << 16) | 640u, (720u << 16) | 360u,
            hdr(0x0360u, 4u), f32u(0.0f), f32u(1.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0x100u,
            hdr(0x0674u, 1u), 0x3Cu, // partial-scissor green box
        };
        fe.ProcessPushbuffer(pb0, sizeof(pb0) / sizeof(pb0[0]), 0x1010000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 0 render/readback failed\n");
            ++errs;
        } else {
            uint8_t r0, g0, b0, rc, gc, bc;
            unpack_rgb(px[64u * W + 64u], r0, g0, b0);
            unpack_rgb(px[540u * W + 960u], rc, gc, bc);
            if (r0 > 4u || g0 < 56u || g0 > 72u || b0 < 184u || b0 > 200u ||
                rc > 4u || gc < 248u || bc > 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 0 pixel mismatch outer=(%u,%u,%u) center=(%u,%u,%u)\n",
                             r0, g0, b0, rc, gc, bc);
                ++errs;
            }
        }
    }

    // ---- Frame 1 (Slot 1): Real VK_QUERY_TYPE_OCCLUSION visible (>1000 px) vs culled (0 px) -> fastmem ----
    {
        rec.BeginFrameSlot(1u);
        fe.BeginFrame(1u);
        std::memset(fastmem + kOccVisVa, 0xAA, 32);
        const uint32_t pb1[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(0.1f), f32u(0.1f), f32u(0.1f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu,
            // Query 0: large centered red triangle (visible >> 1000 px)
            hdr(0x054Cu, 1u), 1u,
            hdr(0x0545u, 1u), 1u,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(0.0f), f32u(0.8f), f32u(0.8f),
                                 f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x035Eu, 1u), 3u, hdr(0x0586u, 1u), 4u, hdr(0x0585u, 1u), 0u,
            hdr(0x0545u, 1u), 0u,
            hdr(0x06C0u, 4u), 0u, static_cast<uint32_t>(kOccVisVa), 0u, (21u << 23) | 2u,
            // Query 1: offscreen triangle (0 visible px)
            hdr(0x054Cu, 1u), 1u,
            hdr(0x0545u, 1u), 1u,
            hdr_ni(0x08E4u, 8u), f32u(5.0f), f32u(5.0f), f32u(0.05f), f32u(0.05f),
                                 f32u(0.0f), f32u(0.0f), f32u(1.0f), f32u(1.0f),
            hdr(0x035Eu, 1u), 3u, hdr(0x0586u, 1u), 4u, hdr(0x0585u, 1u), 0u,
            hdr(0x0545u, 1u), 0u,
            hdr(0x06C0u, 4u), 0u, static_cast<uint32_t>(kOccCulledVa), 0u, (21u << 23) | 2u,
        };
        fe.ProcessPushbuffer(pb1, sizeof(pb1) / sizeof(pb1[0]), 0x1020000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const gpu::OccQueryFrame occ_frame{&fe.OccSpans(), &fe.OccQueries()};
        // Exercise the real worker-to-primary retry on visible and occluded draws.
        static PFN_vkBeginCommandBuffer original_begin;
        static PFN_vkEndCommandBuffer original_end;
        static std::atomic<VkCommandBuffer> selected{};
        const char* fault = std::getenv("MARIACHII_TEST_SECONDARY_OOM");
        if (fault) {
            original_begin = vk.BeginCommandBuffer;
            original_end = vk.EndCommandBuffer;
            vk.BeginCommandBuffer = [](VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) -> VkResult {
                VkCommandBuffer empty = VK_NULL_HANDLE;
                if ((bi->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) &&
                    selected.compare_exchange_strong(empty, cb) &&
                    std::strcmp(std::getenv("MARIACHII_TEST_SECONDARY_OOM"), "begin") == 0)
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                return original_begin(cb, bi);
            };
            vk.EndCommandBuffer = [](VkCommandBuffer cb) -> VkResult {
                const auto result = original_end(cb);
                return cb == selected.load() && result == VK_SUCCESS ? VK_ERROR_OUT_OF_DEVICE_MEMORY : result;
            };
        }
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies(),
                                                &fe.InlineCopyData(), &occ_frame);
        if (fault) {
            vk.BeginCommandBuffer = original_begin;
            vk.EndCommandBuffer = original_end;
            if (!selected.load()) ++errs;
        }
        rec.CompleteSlotFence(1u);
        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                               false, 0.0, 123456789ull, true);
        uint64_t q_vis[2]{}, q_cul[2]{};
        std::memcpy(q_vis, fastmem + kOccVisVa, sizeof(q_vis));
        std::memcpy(q_cul, fastmem + kOccCulledVa, sizeof(q_cul));
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px || q_vis[0] <= 1000ull || q_vis[1] != 123456789ull ||
            q_cul[0] != 0ull || q_cul[1] != 123456789ull) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 1 occ readback wrong vis=(%llu,ts=%llu) cul=(%llu,ts=%llu)\n",
                         static_cast<unsigned long long>(q_vis[0]), static_cast<unsigned long long>(q_vis[1]),
                         static_cast<unsigned long long>(q_cul[0]), static_cast<unsigned long long>(q_cul[1]));
            ++errs;
        } else {
            uint8_t rc, gc, bc;
            unpack_rgb(px[540u * W + 960u], rc, gc, bc);
            if (rc < 240u || gc > 10u || bc > 10u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 1 red triangle center=(%u,%u,%u)\n", rc, gc, bc);
                ++errs;
            }
            std::printf("vk-self-test: Frame 1 ParallelRecorder occ vis=%llu px, culled=%llu px\n",
                        static_cast<unsigned long long>(q_vis[0]), static_cast<unsigned long long>(q_cul[0]));
        }
    }

    // ---- Frame 2 (Slot 0 reuse): Multi-frame slot cycling + clean orange clear ----
    {
        rec.BeginFrameSlot(0u, 2u);
        fe.BeginFrame(2u);
        const uint32_t pb2[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(1.0f), f32u(0.5f), f32u(0.0f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu,
        };
        fe.ProcessPushbuffer(pb2, sizeof(pb2) / sizeof(pb2[0]), 0x1030000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 2 render/readback failed\n");
            ++errs;
        } else {
            uint8_t r, g, b;
            unpack_rgb(px[200u * W + 300u], r, g, b);
            if (r < 248u || g < 120u || g > 136u || b > 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 2 orange pixel=(%u,%u,%u)\n", r, g, b);
                ++errs;
            }
        }
    }

    // ---- Hardware Depth-Test Occlusion Check (z=0.8 occluded by depth=0.5 -> 0 px; z=0.2 passes -> >1000 px) ----
    if (vk.CmdBeginQuery != nullptr && vk.CmdEndQuery != nullptr && vk.CreateQueryPool != nullptr) {
        constexpr uint32_t DW = 256u, DH = 256u;
        VkImage d_img = VK_NULL_HANDLE;
        VkDeviceMemory d_mem = VK_NULL_HANDLE;
        VkImageView d_view = VK_NULL_HANDLE;
        VkQueryPool d_qp = VK_NULL_HANDLE;
        VkDescriptorSetLayout d_dsl = VK_NULL_HANDLE;
        VkPipelineLayout d_pl = VK_NULL_HANDLE;
        VkPipeline d_pipe = VK_NULL_HANDLE;
        VkCommandPool d_cp = VK_NULL_HANDLE;
        VkCommandBuffer d_cb = VK_NULL_HANDLE;
        VkBuffer ubo_buf = VK_NULL_HANDLE;
        VkDeviceMemory ubo_mem = VK_NULL_HANDLE;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_D32_SFLOAT;
        ici.extent = {DW, DH, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        bool ok_d = (vk.CreateImage(vk.device, &ici, nullptr, &d_img) == VK_SUCCESS);
        VkMemoryRequirements mr{};
        if (ok_d) {
            vk.GetImageMemoryRequirements(vk.device, d_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                     vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            ok_d = (vk.AllocateMemory(vk.device, &mai, nullptr, &d_mem) == VK_SUCCESS &&
                    vk.BindImageMemory(vk.device, d_img, d_mem, 0) == VK_SUCCESS);
        }
        if (ok_d) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = d_img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_D32_SFLOAT;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
            ok_d = (vk.CreateImageView(vk.device, &ivci, nullptr, &d_view) == VK_SUCCESS);
        }
        if (ok_d) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_OCCLUSION, 2u, 0u};
            ok_d = (vk.CreateQueryPool(vk.device, &qpci, nullptr, &d_qp) == VK_SUCCESS);
        }
        if (ok_d) {
            VkDescriptorSetLayoutBinding b0{0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 1u, &b0};
            ok_d = (vk.CreateDescriptorSetLayout(vk.device, &dci, nullptr, &d_dsl) == VK_SUCCESS);
        }
        if (ok_d) {
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 1u, &d_dsl, 0u, nullptr};
            ok_d = (vk.CreatePipelineLayout(vk.device, &plci, nullptr, &d_pl) == VK_SUCCESS);
        }
        if (ok_d) {
            VkShaderModuleCreateInfo vsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, sizeof(gpu::kTestVertSpv), gpu::kTestVertSpv};
            VkShaderModule vsm = VK_NULL_HANDLE;
            ok_d = vk.CreateShaderModule(vk.device, &vsci, nullptr, &vsm) == VK_SUCCESS;
            if (ok_d) {
                // This query pass has only a depth attachment.
                VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                      nullptr, 0u, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main", nullptr};
                VkPipelineVertexInputStateCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
                VkPipelineInputAssemblyStateCreateInfo ia{};
                ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
                ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkPipelineViewportStateCreateInfo vp{};
                vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
                vp.viewportCount = 1u; vp.scissorCount = 1u;
                VkPipelineRasterizationStateCreateInfo rs{};
                rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
                rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{};
                ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
                ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                VkPipelineDepthStencilStateCreateInfo ds{};
                ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
                ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
                VkPipelineColorBlendStateCreateInfo cb{};
                cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo dyn{};
                dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
                dyn.dynamicStateCount = 2u; dyn.pDynamicStates = dyns;
                VkPipelineRenderingCreateInfo rci{};
                rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
                rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci,
                                                  VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 1u, &stage,
                                                  &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, &dyn, d_pl, VK_NULL_HANDLE, 0u, VK_NULL_HANDLE, -1};
                ok_d = (vk.CreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1u, &gpci, nullptr, &d_pipe) == VK_SUCCESS);
            }
            if (vsm) vk.DestroyShaderModule(vk.device, vsm, nullptr);
        }
        if (ok_d) {
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0u, vk.graphics_queue_family};
            ok_d = (vk.CreateCommandPool(vk.device, &cpci, nullptr, &d_cp) == VK_SUCCESS);
            if (ok_d) {
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, d_cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                ok_d = (vk.AllocateCommandBuffers(vk.device, &cbai, &d_cb) == VK_SUCCESS);
            }
        }
        if (ok_d) {
            // Seed UBO in rec.UboRing() and bind descriptor buffer via rec's descriptor layout stride
            float ubo_data[32]{0.0f, 0.0f, 0.8f, 0.8f, 1.0f, 1.0f, 1.0f, 1.0f};
            uint64_t ubo_va = 0ull;
            rec.UboRing().PushCopy(ubo_data, sizeof(ubo_data), 256u, &ubo_va);
            rec.UboRing().FlushWritten();
            size_t dsz = 0u, b0_off = 0u;
            vk.GetDescriptorSetLayoutSizeEXT(vk.device, d_dsl, &dsz);
            vk.GetDescriptorSetLayoutBindingOffsetEXT(vk.device, d_dsl, 0u, &b0_off);
            const size_t dbuf_sz = (dsz > 256u ? dsz : 256u);
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, dbuf_sz,
                                   VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                   VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
            ok_d = (vk.CreateBuffer(vk.device, &bci, nullptr, &ubo_buf) == VK_SUCCESS);
            if (ok_d) {
                VkMemoryRequirements bmr{};
                vk.GetBufferMemoryRequirements(vk.device, ubo_buf, &bmr);
                VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0u};
                VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, bmr.size,
                                          vk.FindMemoryType(bmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                void* mapped = nullptr;
                ok_d = (vk.AllocateMemory(vk.device, &bmai, nullptr, &ubo_mem) == VK_SUCCESS &&
                        vk.BindBufferMemory(vk.device, ubo_buf, ubo_mem, 0) == VK_SUCCESS &&
                        vk.MapMemory(vk.device, ubo_mem, 0, dbuf_sz, 0, &mapped) == VK_SUCCESS);
                if (ok_d) {
                    VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, ubo_va, sizeof(ubo_data), VK_FORMAT_UNDEFINED};
                    VkDescriptorGetInfoEXT dgi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, {}};
                    dgi.data.pUniformBuffer = &dai;
                    vk.GetDescriptorEXT(vk.device, &dgi, vk.desc_buf_props.uniformBufferDescriptorSize,
                                        static_cast<uint8_t*>(mapped) + b0_off);
                    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, ubo_buf};
                    const VkDeviceAddress db_va = vk.GetBufferDeviceAddress(vk.device, &bdai);

                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vk.BeginCommandBuffer(d_cb, &bi);
                    vk.CmdResetQueryPool(d_cb, d_qp, 0u, 2u);
                    VkImageMemoryBarrier to_da{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, d_img,
                                               {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u}};
                    vk.CmdPipelineBarrier(d_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                                          0u, 0u, nullptr, 0u, nullptr, 1u, &to_da);
                    VkRenderingAttachmentInfo datt{};
                    datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    datt.imageView = d_view;
                    datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    datt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    datt.clearValue.depthStencil = {0.5f, 0u};
                    VkRenderingInfo ri{};
                    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                    ri.renderArea = {{0, 0}, {DW, DH}};
                    ri.layerCount = 1u;
                    ri.pDepthAttachment = &datt;
                    vk.CmdBeginRendering(d_cb, &ri);
                    vk.CmdBindPipeline(d_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipe);
                    VkDescriptorBufferBindingInfoEXT dbbi{VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, db_va,
                                                          VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
                    vk.CmdBindDescriptorBuffersEXT(d_cb, 1u, &dbbi);
                    const uint32_t bidx = 0u;
                    const VkDeviceSize boff = 0u;
                    vk.CmdSetDescriptorBufferOffsetsEXT(d_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pl, 0u, 1u, &bidx, &boff);
                    VkRect2D sc{{0, 0}, {DW, DH}};
                    vk.CmdSetScissor(d_cb, 0u, 1u, &sc);
                    const VkQueryControlFlags qf = vk.has_occlusion_query_precise
                                                       ? static_cast<VkQueryControlFlags>(VK_QUERY_CONTROL_PRECISE_BIT) : 0u;
                    // Query 0: depth=0.8 >= 0.5 -> depth-occluded (0 px!)
                    VkViewport vp_occ{0.0f, 0.0f, static_cast<float>(DW), static_cast<float>(DH), 0.8f, 0.8f};
                    vk.CmdSetViewport(d_cb, 0u, 1u, &vp_occ);
                    vk.CmdBeginQuery(d_cb, d_qp, 0u, qf);
                    vk.CmdDraw(d_cb, 3u, 1u, 0u, 0u);
                    vk.CmdEndQuery(d_cb, d_qp, 0u);
                    // Query 1: depth=0.2 < 0.5 -> visible (>1000 px!)
                    VkViewport vp_vis{0.0f, 0.0f, static_cast<float>(DW), static_cast<float>(DH), 0.2f, 0.2f};
                    vk.CmdSetViewport(d_cb, 0u, 1u, &vp_vis);
                    vk.CmdBeginQuery(d_cb, d_qp, 1u, qf);
                    vk.CmdDraw(d_cb, 3u, 1u, 0u, 0u);
                    vk.CmdEndQuery(d_cb, d_qp, 1u);
                    vk.CmdEndRendering(d_cb);
                    vk.EndCommandBuffer(d_cb);

                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &d_cb, 0u, nullptr};
                    vk.QueueSubmit(vk.graphics_queue, 1u, &si, VK_NULL_HANDLE);
                    vk.DeviceWaitIdle(vk.device);
                    uint64_t dres[2]{999ull, 0ull};
                    vk.GetQueryPoolResults(vk.device, d_qp, 0u, 2u, sizeof(dres), dres, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    std::printf("vk-self-test: Depth-test occ occluded=%llu px, visible=%llu px\n",
                                static_cast<unsigned long long>(dres[0]), static_cast<unsigned long long>(dres[1]));
                    if (dres[0] != 0ull || dres[1] <= 1000ull) {
                        std::fprintf(stderr, "vk-self-test FAIL: depth-test occ unexpected occluded=%llu visible=%llu\n",
                                     static_cast<unsigned long long>(dres[0]), static_cast<unsigned long long>(dres[1]));
                        ++errs;
                    }
                    vk.UnmapMemory(vk.device, ubo_mem);
                }
            }
        }
        if (!ok_d) {
            std::fprintf(stderr, "vk-self-test FAIL: depth-test occlusion setup failed\n");
            ++errs;
        }
        vk.DeviceWaitIdle(vk.device);
        if (ubo_buf) vk.DestroyBuffer(vk.device, ubo_buf, nullptr);
        if (ubo_mem) vk.FreeMemory(vk.device, ubo_mem, nullptr);
        if (d_cp) vk.DestroyCommandPool(vk.device, d_cp, nullptr);
        if (d_pipe) vk.DestroyPipeline(vk.device, d_pipe, nullptr);
        if (d_pl) vk.DestroyPipelineLayout(vk.device, d_pl, nullptr);
        if (d_dsl) vk.DestroyDescriptorSetLayout(vk.device, d_dsl, nullptr);
        if (d_qp) vk.DestroyQueryPool(vk.device, d_qp, nullptr);
        if (d_view) vk.DestroyImageView(vk.device, d_view, nullptr);
        if (d_img) vk.DestroyImage(vk.device, d_img, nullptr);
        if (d_mem) vk.FreeMemory(vk.device, d_mem, nullptr);
    }

    // ---- GPU 128-bit Block-Hash SSBO Readback Self-Test (multi-block skip + 1-bit flip + CPU patch invalidation) ----
    {
        constexpr uint64_t kSrcVa = 0x3000000ull;
        constexpr uint64_t kDstVa = 0x3010000ull;
        constexpr uint32_t kBufBytes = 16384u; // 4 blocks of 4 KiB (1024 words each)
        constexpr uint32_t kBufWords = kBufBytes / 4u;
        for (uint32_t w = 0u; w < kBufWords; ++w) {
            const uint32_t val = 0x10000000u ^ (w * 0x01010101u);
            std::memcpy(fastmem + kSrcVa + w * 4u, &val, 4u);
            std::memcpy(fastmem + kDstVa + w * 4u, &val, 4u);
        }
        rec.SetForceSsboBlockHash(true);
        const uint64_t src_hva = rec.TestEnsureGwSsbo(fastmem, kSrcVa, kBufBytes,
                                                      translate_va, nullptr, translate_span);
        const uint64_t dst_hva = rec.TestEnsureGwSsbo(fastmem, kDstVa, kBufBytes,
                                                      translate_va, nullptr, translate_span);
        if (src_hva == 0ull || dst_hva == 0ull) {
            std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash ResolvePersistentSsbo failed\n");
            ++errs;
        } else {
            auto run_ssbo_frame = [&](uint32_t slot, const std::vector<gpu::GpuCopyPacket>& copies,
                                      const std::vector<uint8_t>* inline_data) {
                rec.BeginFrameSlot(slot);
                fe.BeginFrame(slot);
                const uint32_t pb[] = {
                    hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                    hdr(0x0487u, 1u), 1u,
                    hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                    hdr(0x043Eu, 1u), 0u,
                    hdr(0x0674u, 1u), 0x3Cu,
                };
                fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                fe.EndFrame();
                rec.UboRing().FlushWritten();
                rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                        translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                        nullptr, &copies);
                rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                        &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                        inline_data, nullptr);
                rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, true);
            };
            gpu::GpuCopyPacket cp_full{};
            cp_full.kind = gpu::GpuCopyKind::DmaBufferCopy;
            cp_full.before_pass_index = 0u;
            cp_full.src_va = kSrcVa;
            cp_full.dst_va = kDstVa;
            cp_full.copy_bytes = kBufBytes;

            // Frame A: cold prime (hashes both newly-created 4-block SSBOs: kSrcVa + kDstVa = 8 blocks, skips 0/8)
            run_ssbo_frame(0u, {cp_full}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 8u || rec.LastRbHashSkippedBlocks() != 0u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame A checked=%llu skipped=%llu (want 8/0)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame B: unchanged content -> must skip 4/4 blocks
            run_ssbo_frame(1u, {cp_full}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame B checked=%llu skipped=%llu (want 4/4)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame C: 1-bit flip in block 2 (word 2048+77) via GPU InlineBufferWrite into kSrcVa -> DmaBufferCopy kDstVa
            // Both kSrcVa (InlineBufferWrite) and kDstVa (DmaBufferCopy) are scheduled -> 8 blocks checked, 6/8 skipped (3/4 each).
            constexpr uint32_t kFlipWord = 2048u + 77u;
            uint32_t flipped_val = 0u;
            std::memcpy(&flipped_val, fastmem + kDstVa + kFlipWord * 4u, 4u);
            flipped_val ^= (1u << 19);
            std::vector<uint8_t> flip_bytes(4u);
            std::memcpy(flip_bytes.data(), &flipped_val, 4u);
            gpu::GpuCopyPacket cp_flip{};
            cp_flip.kind = gpu::GpuCopyKind::InlineBufferWrite;
            cp_flip.before_pass_index = 0u;
            cp_flip.src_va = 0u;
            cp_flip.dst_va = kSrcVa + kFlipWord * 4u;
            cp_flip.copy_bytes = 4u;
            run_ssbo_frame(0u, {cp_flip, cp_full}, &flip_bytes);
            uint32_t got_word = 0u;
            std::memcpy(&got_word, fastmem + kDstVa + kFlipWord * 4u, 4u);
            if (rec.LastRbHashCheckedBlocks() != 8u || rec.LastRbHashSkippedBlocks() != 6u || got_word != flipped_val) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame C checked=%llu skipped=%llu word=0x%08x (want 8/6/0x%08x)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()),
                             got_word, flipped_val);
                ++errs;
            }

            // Frame D: guest CPU modifies block 0 (word 10) -> PreSync CmdUpdateBuffer invalidates block 0 hash,
            // while a 4-byte tail DmaBufferCopy schedules kDstVa for readback -> must check block 0 and skip 3/4.
            const uint32_t cpu_val = 0x55AA1234u;
            std::memcpy(fastmem + kDstVa + 10u * 4u, &cpu_val, 4u);
            gpu::GpuCopyPacket cp_tail{};
            cp_tail.kind = gpu::GpuCopyKind::DmaBufferCopy;
            cp_tail.before_pass_index = 0u;
            cp_tail.src_va = kSrcVa + (kBufWords - 1u) * 4u;
            cp_tail.dst_va = kDstVa + (kBufWords - 1u) * 4u;
            cp_tail.copy_bytes = 4u;
            run_ssbo_frame(1u, {cp_tail}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 3u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame D checked=%llu skipped=%llu (want 4/3)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame E: steady again after CPU patch -> must skip 4/4 blocks
            run_ssbo_frame(0u, {cp_tail}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame E checked=%llu skipped=%llu (want 4/4)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            } else {
                std::printf("vk-self-test: SsboBlockHash 4-block skip/1-bit-flip/CPU-patch-invalidation PASS\n");
            }

            // Frame F: 256 KiB DmaBufferCopy from GPU-zeroed UAV into a brand-new staging dst
            // pre-populated with stale non-zero floats (e.g. 0x3ebacd58 / 0x80000000) must read
            // back all 256 KiB of zeros into guest RAM (regression for >128 KiB GPU->CPU readback).
            constexpr uint64_t kZeroSrcVa = 0x3200000ull;
            constexpr uint64_t kStaleDstVa = 0x3280000ull;
            constexpr uint32_t kRb256Bytes = 256u * 1024u;
            std::memset(fastmem + kZeroSrcVa, 0, kRb256Bytes);
            for (uint32_t off = 0u; off < kRb256Bytes; off += 16u) {
                const uint32_t stale[4] = {0x3ebacd58u, 0xbe602c9eu, 0x80000000u, 0x42b99a42u};
                std::memcpy(fastmem + kStaleDstVa + off, stale, sizeof(stale));
            }
            if (rec.TestEnsureGwSsbo(fastmem, kZeroSrcVa, kRb256Bytes, translate_va, nullptr, translate_span) == 0ull) {
                std::fprintf(stderr, "vk-self-test FAIL: TestEnsureGwSsbo(256 KiB zero src) failed\n");
                ++errs;
            } else {
                gpu::GpuCopyPacket cp_256{};
                cp_256.kind = gpu::GpuCopyKind::DmaBufferCopy;
                cp_256.before_pass_index = 0u;
                cp_256.src_va = kZeroSrcVa;
                cp_256.dst_va = kStaleDstVa;
                cp_256.copy_bytes = kRb256Bytes;
                run_ssbo_frame(1u, {cp_256}, nullptr);
                uint32_t nonzero_cnt = 0u;
                uint32_t first_bad = 0u;
                for (uint32_t off = 0u; off < kRb256Bytes; off += 4u) {
                    uint32_t w = 0u;
                    std::memcpy(&w, fastmem + kStaleDstVa + off, 4u);
                    if (w != 0u) {
                        if (nonzero_cnt == 0u) first_bad = w;
                        ++nonzero_cnt;
                    }
                }
                if (nonzero_cnt != 0u) {
                    std::fprintf(stderr, "vk-self-test FAIL: 256 KiB zero DmaBufferCopy readback left %u nonzero words (first=0x%08x)\n",
                                 nonzero_cnt, first_bad);
                    ++errs;
                } else {
                    std::printf("vk-self-test: 256 KiB DmaBufferCopy zero-over-stale GPU->CPU readback PASS\n");
                }
            }

            // Frame F2: UE5 FRHIGPUBufferReadback 4-slot ring regression under passive_overlap=true +
            // priority_only=true drain (sync_mode=1 live PS5 path). Verifies DmaBufferCopy staging
            // destinations are never demoted to GpuOnly by nocs_passive_skip or skipped by
            // priority_only=true drain before NVN fence signaling.
            {
                constexpr uint64_t kRingSrcVa = 0x3300000ull;
                constexpr uint64_t kRingDstBase = 0x3320000ull;
                constexpr uint32_t kRingSlotStride = 0x40000ull; // 256 KiB apart
                constexpr uint32_t kRingSizes[4] = {16384u, 16384u, 16384u, 131072u}; // <=64 KiB + >64 KiB
                std::memset(fastmem + kRingSrcVa, 0, 131072u);
                if (rec.TestEnsureGwSsbo(fastmem, kRingSrcVa, 131072u, translate_va, nullptr, translate_span) == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: TestEnsureGwSsbo(ring src) failed\n");
                    ++errs;
                } else {
                    rec.TestSetPassiveOverlap(true);
                    bool f2_ok = true;
                    for (uint32_t f = 0u; f < 12u && f2_ok; ++f) {
                        const uint32_t slot = f & 1u;
                        const uint32_t ridx = f & 3u;
                        const uint64_t dst_va = kRingDstBase + static_cast<uint64_t>(ridx) * kRingSlotStride;
                        const uint32_t rsz = kRingSizes[ridx];
                        const uint32_t sentinel = 0xB98E0481u | (ridx << 4u);
                        const uint32_t want_w0 = 0x00000001u + f;
                        const uint32_t want_wlast = 0x00000100u + f;
                        // Fill staging dst in guest RAM with negative garbage before GPU copy.
                        for (uint32_t off = 0u; off < rsz; off += 4u) {
                            std::memcpy(fastmem + dst_va + off, &sentinel, 4u);
                        }
                        std::vector<uint8_t> inl(8u);
                        std::memcpy(inl.data(), &want_w0, 4u);
                        std::memcpy(inl.data() + 4u, &want_wlast, 4u);
                        gpu::GpuCopyPacket cp_w0{};
                        cp_w0.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_w0.before_pass_index = 0u;
                        cp_w0.src_va = 0u;
                        cp_w0.dst_va = kRingSrcVa;
                        cp_w0.copy_bytes = 4u;
                        gpu::GpuCopyPacket cp_wl{};
                        cp_wl.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_wl.before_pass_index = 0u;
                        cp_wl.src_va = 4u;
                        cp_wl.dst_va = kRingSrcVa + rsz - 4u;
                        cp_wl.copy_bytes = 4u;
                        gpu::GpuCopyPacket cp_rb{};
                        cp_rb.kind = gpu::GpuCopyKind::DmaBufferCopy;
                        cp_rb.before_pass_index = 0u;
                        cp_rb.src_va = kRingSrcVa;
                        cp_rb.dst_va = dst_va;
                        cp_rb.copy_bytes = rsz;
                        const std::vector<gpu::GpuCopyPacket> copies = {cp_w0, cp_wl, cp_rb};

                        rec.BeginFrameSlot(slot);
                        fe.BeginFrame(slot);
                        const uint32_t pb[] = {
                            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                            hdr(0x0487u, 1u), 1u,
                            hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                            hdr(0x043Eu, 1u), 0u,
                            hdr(0x0674u, 1u), 0x3Cu,
                        };
                        fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                        fe.EndFrame();
                        rec.UboRing().FlushWritten();
                        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                                nullptr, &copies);
                        rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                                &inl, nullptr);
                        rec.CompleteSlotFence(slot);
                        if (!rec.HasPendingDmaSsboReadbacks(slot)) {
                            std::fprintf(stderr, "vk-self-test FAIL: Frame F2 f=%u HasPendingDmaSsboReadbacks was false before priority drain\n", f);
                            ++errs;
                            f2_ok = false;
                            break;
                        }
                        // Exact on_guest_snap_done drain: priority_only=true!
                        rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull,
                                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                               /*priority_only=*/true);
                        uint32_t got_w0 = 0u, got_wl = 0u;
                        std::memcpy(&got_w0, fastmem + dst_va, 4u);
                        std::memcpy(&got_wl, fastmem + dst_va + rsz - 4u, 4u);
                        if (rec.HasPendingDmaSsboReadbacks(slot) || got_w0 != want_w0 || got_wl != want_wlast) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame F2 passive_overlap priority_only f=%u ridx=%u sz=%u pending_dma=%d w0=0x%08x(want 0x%08x) wl=0x%08x(want 0x%08x)\n",
                                         f, ridx, rsz, rec.HasPendingDmaSsboReadbacks(slot) ? 1 : 0,
                                         got_w0, want_w0, got_wl, want_wlast);
                            ++errs;
                            f2_ok = false;
                        }
                        // Complete full drain to match on_deferred_drain cleanup before slot reuse.
                        rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull,
                                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                               /*priority_only=*/false);
                    }
                    rec.TestSetPassiveOverlap(false);
                    if (f2_ok) {
                        std::printf("vk-self-test: Frame F2 passive_overlap priority_only 4-slot DmaBufferCopy ring PASS (12 frames)\n");
                    }
                }
            }

            // Frame G/H: >512 KiB (2 MiB) GW SSBO sparse per-4KiB-page sync + readback on a mixed CPU+GPU page.
            // GPU writes 0x11223344 at +0x1408c0; CPU writes 0xAABBCCDD at +0x140a20 (same 4 KiB page 0x140!).
            // Both must stay coherent without either side clobbering the other.
            {
                constexpr uint64_t kLargeGwVa = 0x3400000ull;
                constexpr uint32_t kLargeGwSz = 2u * 1024u * 1024u;
                constexpr uint32_t kGpuOff = 0x1408c0u;
                constexpr uint32_t kCpuOff = 0x140a20u;
                std::memset(fastmem + kLargeGwVa, 0, kLargeGwSz);
                const uint64_t large_hva = rec.TestEnsureGwSsbo(
                    fastmem, kLargeGwVa, kLargeGwSz, translate_va, nullptr, translate_span, true);
                const uint64_t sub_gpu_hva = rec.TestEnsureGwSsbo(
                    fastmem, kLargeGwVa + kGpuOff, 256u, translate_va, nullptr, translate_span, true);
                const uint64_t sub_cpu_hva = rec.TestEnsureRoSsbo(
                    fastmem, kLargeGwVa + kCpuOff, 256u, translate_va, nullptr, translate_span, true);
                if (large_hva == 0ull || sub_gpu_hva != large_hva + kGpuOff || sub_cpu_hva != large_hva + kCpuOff) {
                    std::fprintf(stderr, "vk-self-test FAIL: large GW SSBO sub-alias mismatch\n");
                    ++errs;
                } else {
                    std::vector<uint8_t> gpu_val_bytes(4u);
                    const uint32_t kGpuMagic = 0x11223344u;
                    std::memcpy(gpu_val_bytes.data(), &kGpuMagic, 4u);
                    gpu::GpuCopyPacket cp_gpu{};
                    cp_gpu.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_gpu.before_pass_index = 0u;
                    cp_gpu.src_va = 0u;
                    cp_gpu.dst_va = kLargeGwVa + kGpuOff;
                    cp_gpu.copy_bytes = 4u;
                    run_ssbo_frame(0u, {cp_gpu}, &gpu_val_bytes);
                    // Now CPU writes a sibling word inside the exact same 4 KiB page (0x140a20).
                    const uint32_t kCpuMagic = 0xAABBCCDDu;
                    std::memcpy(fastmem + kLargeGwVa + kCpuOff, &kCpuMagic, 4u);
                    run_ssbo_frame(1u, {}, nullptr);
                    uint32_t ram_gpu = 0u;
                    std::memcpy(&ram_gpu, fastmem + kLargeGwVa + kGpuOff, 4u);
                    const uint32_t pool_gpu = rec.TestReadSsboPoolU32(large_hva + kGpuOff);
                    const uint32_t pool_cpu = rec.TestReadSsboPoolU32(large_hva + kCpuOff);
                    if (ram_gpu != kGpuMagic || pool_gpu != kGpuMagic || pool_cpu != kCpuMagic) {
                        std::fprintf(stderr, "vk-self-test FAIL: large GW SSBO mixed 4KiB page ram_gpu=0x%08x pool_gpu=0x%08x pool_cpu=0x%08x\n",
                                     ram_gpu, pool_gpu, pool_cpu);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: >512 KiB GW SSBO sparse mixed-page CPU/GPU sync+readback PASS\n");
                    }
                }
            }

            // An isolated append crosses a bloom page, then relocates up to a neighbour
            // and finally absorbs it. Both old bytes and newly visible bytes must survive.
            {
                constexpr uint64_t base = 0x3710000ull - 32;
                constexpr uint32_t magic = 0x81c32041u;
                std::memset(fastmem + base, 0, 576);
                for (uint32_t off : {0u, 32u, 508u, 512u})
                    std::memcpy(fastmem + base + off, &magic, 4u);
                auto grow = [&](uint32_t size) {
                    return rec.TestEnsureGwSsbo(fastmem, base, size, translate_va, nullptr, translate_span, true);
                };
                auto alias = [&](uint32_t off) {
                    return rec.TestEnsureRoSsbo(fastmem, base + off, 4, translate_va, nullptr, translate_span, true);
                };
                const uint64_t first = grow(32);
                const uint64_t initial_alias = alias(4);
                const auto before = rec.LastStorageTiming();
                const uint64_t extended = grow(96);
                const uint64_t tail = alias(32);
                const uint64_t neighbour = rec.TestEnsureGwSsbo(
                    fastmem, base + 512, 64, translate_va, nullptr, translate_span, true);
                const uint64_t moved = grow(512);
                const uint64_t last = alias(508);
                const uint64_t beside = alias(516);
                const auto after = rec.LastStorageTiming();
                const uint64_t joined = grow(516);
                if (!first || initial_alias != first + 4 || extended != first || tail != extended + 32 ||
                    !neighbour || !moved || moved == extended || last != moved + 508 || beside != neighbour + 4 ||
                    after.rebuilds != before.rebuilds || !joined || alias(572) != joined + 572 ||
                    rec.TestCountGwSsbosCovering(base + 512) != 1 ||
                    rec.TestReadSsboPoolU32(joined) != magic || rec.TestReadSsboPoolU32(joined + 32) != magic ||
                    rec.TestReadSsboPoolU32(joined + 508) != magic || rec.TestReadSsboPoolU32(joined + 512) != magic) {
                    std::fprintf(stderr, "vk-self-test FAIL: incremental GW growth and aliasing\n");
                    ++errs;
                } else {
                    std::printf("vk-self-test: incremental GW growth and aliasing PASS\n");
                }
            }

            // Frame I: RO -> GW promotion must absorb overlapping GW sub-entries (no split-brain duplicates)
            // while preserving live GPU data and sparse CPU/GPU shadow tracking.
            {
                constexpr uint64_t kSplitBase = 0x3800000ull;
                constexpr uint32_t kSplitBigSz = 2u * 1024u * 1024u;
                constexpr uint32_t kSubOff = 0x80000u;
                std::memset(fastmem + kSplitBase, 0, kSplitBigSz);
                const uint64_t sub_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSplitBase + kSubOff, 4096u, translate_va, nullptr, translate_span, true);
                const uint64_t ro_hva = rec.TestEnsureRoSsbo(
                    fastmem, kSplitBase, kSplitBigSz, translate_va, nullptr, translate_span, true);
                std::vector<uint8_t> sub_bytes(4u);
                const uint32_t kSubMagic = 0xDEADBEEFu;
                std::memcpy(sub_bytes.data(), &kSubMagic, 4u);
                gpu::GpuCopyPacket cp_sub{};
                cp_sub.kind = gpu::GpuCopyKind::InlineBufferWrite;
                cp_sub.before_pass_index = 0u;
                cp_sub.src_va = 0u;
                cp_sub.dst_va = kSplitBase + kSubOff;
                cp_sub.copy_bytes = 4u;
                run_ssbo_frame(0u, {cp_sub}, &sub_bytes);
                // CPU writes next word (+4) BEFORE promotion -> promotion's SyncGpuWrittenEntry must sync +4
                // into the absorbed page without clobbering +0 (0xDEADBEEF).
                const uint32_t kCpuNext = 0x55667788u;
                std::memcpy(fastmem + kSplitBase + kSubOff + 4u, &kCpuNext, 4u);
                // Promote the covering 2 MiB RO entry to GW: must absorb kSplitBase + kSubOff cleanly.
                const uint64_t promo_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSplitBase, kSplitBigSz, translate_va, nullptr, translate_span, true);
                const uint32_t cover_cnt = rec.TestCountGwSsbosCovering(kSplitBase + kSubOff);
                const uint32_t preserved_gpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff);
                run_ssbo_frame(1u, {}, nullptr);
                // Next frame: CPU writes +8 -> PreSyncActiveGpuWrittenSsbos must sync +8 cleanly too.
                const uint32_t kCpuNext2 = 0x99AABBCCu;
                std::memcpy(fastmem + kSplitBase + kSubOff + 8u, &kCpuNext2, 4u);
                run_ssbo_frame(0u, {}, nullptr);
                const uint32_t after_gpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff);
                const uint32_t after_cpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff + 4u);
                const uint32_t after_cpu2 = rec.TestReadSsboPoolU32(promo_hva + kSubOff + 8u);
                if (sub_hva == 0ull || ro_hva == 0ull || promo_hva == 0ull || cover_cnt != 1u ||
                    preserved_gpu != kSubMagic || after_gpu != kSubMagic || after_cpu != kCpuNext ||
                    after_cpu2 != kCpuNext2) {
                    std::fprintf(stderr, "vk-self-test FAIL: RO->GW split-brain unify cover=%u pres=0x%08x after_gpu=0x%08x after_cpu=0x%08x after_cpu2=0x%08x\n",
                                 cover_cnt, preserved_gpu, after_gpu, after_cpu, after_cpu2);
                    ++errs;
                } else {
                    std::printf("vk-self-test: RO->GW promotion split-brain unification PASS\n");
                }
            }

            // Frame J: >512 KiB (2.75 MiB) GPU-written scene buffer created over non-zero recycled guest RAM
            // while kDirtyPageCpuBit is still set (stale dp_prev_ / frozen offscreen flush):
            // 1. PreSyncActiveGpuWrittenSsbos must NOT clobber GPU-written unshadowed pages with stale RAM.
            // 2. Sub-range RO alias (EnsureLargeShadowRangeSafe + SyncLargeShadowSubRange) must NOT clobber GPU data.
            // 3. Subsequent genuine CPU write on that same 4 KiB page MUST still propagate to GPU cleanly.
            // 4. Dormant >16 frames with an untouched dirty-page bit must NOT evict the live GPU buffer.
            {
                constexpr uint64_t kSceneVa = 0x3C00000ull;
                constexpr uint32_t kSceneSz = 2752512u; // 0x2a0000 (4096 * 672 B)
                constexpr uint32_t kPage100Off = 100u * 4096u;
                std::vector<uint8_t> dp_storage(4u * cpu::kDirtyPageEntries, 0u);
                uint8_t* dp_tables[4]{
                    dp_storage.data() + 0u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 1u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 2u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 3u * cpu::kDirtyPageEntries,
                };
                // Fill guest RAM with non-zero stale recycled pattern (simulating freed buffer before GPUScene alloc).
                for (uint32_t off = 0u; off < kSceneSz; off += 16u) {
                    const uint32_t pat[4]{0x1f151c99u, off >> 4, 0xffffffffu, 0x00011c99u};
                    std::memcpy(fastmem + kSceneVa + off, pat, 16u);
                }
                rec.SetDirtyPageRing(dp_tables);
                rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                // Mark dirty bit across entire buffer (pre-existing CPU writes in table 0).
                cpu::MarkGuestDirtyPages(dp_tables[0], kSceneVa, kSceneSz);

                const uint64_t scene_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSceneVa, kSceneSz, translate_va, nullptr, translate_span, true);
                if (scene_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: LargeShadow scene alloc failed\n");
                    ++errs;
                } else {
                    // Frame J0: GPU writes valid primitive word at unshadowed page 100 (+0x64000).
                    constexpr uint32_t kGpuPrim = 0xCAFE0001u;
                    std::vector<uint8_t> prim_bytes(4u);
                    std::memcpy(prim_bytes.data(), &kGpuPrim, 4u);
                    gpu::GpuCopyPacket cp_prim{};
                    cp_prim.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_prim.before_pass_index = 0u;
                    cp_prim.src_va = 0u;
                    cp_prim.dst_va = kSceneVa + kPage100Off;
                    cp_prim.copy_bytes = 4u;
                    run_ssbo_frame(0u, {cp_prim}, &prim_bytes);

                    // Frame J1: Same frozen dirty table 0 (simulating offscreen flush) + Frame J2 rotated table 1
                    // (dp_prev_ = table 0 still dirty!). PreSync MUST keep kGpuPrim intact!
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    run_ssbo_frame(1u, {}, nullptr);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t after_presync = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);

                    // Bind RO sub-range covering page 100 -> EnsureLargeShadowRangeSafe + SyncLargeShadowSubRange
                    // MUST NOT overwrite kGpuPrim with stale 0x1f151c99 from guest RAM!
                    const uint64_t ro_sub_hva = rec.TestEnsureRoSsbo(
                        fastmem, kSceneVa + kPage100Off, 4096u, translate_va, nullptr, translate_span, true);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t after_ro_sub = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);

                    // Now CPU genuinely modifies +0x64004 on page 100 -> MUST propagate while keeping +0x64000!
                    constexpr uint32_t kNewCpu = 0xBEEF0002u;
                    std::memcpy(fastmem + kSceneVa + kPage100Off + 4u, &kNewCpu, 4u);
                    cpu::MarkGuestDirtyPages(dp_tables[3], kSceneVa + kPage100Off, 16u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t after_cpu_gpu = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);
                    const uint32_t after_cpu_new = rec.TestReadSsboPoolU32(scene_hva + kPage100Off + 4u);

                    if (ro_sub_hva != scene_hva + kPage100Off || after_presync != kGpuPrim ||
                        after_ro_sub != kGpuPrim || after_cpu_gpu != kGpuPrim || after_cpu_new != kNewCpu) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: LargeShadow stale-RAM guard presync=0x%08x ro_sub=0x%08x "
                                     "after_gpu=0x%08x after_cpu=0x%08x (want 0x%08x / 0x%08x)\n",
                                     after_presync, after_ro_sub, after_cpu_gpu, after_cpu_new, kGpuPrim, kNewCpu);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: >512 KiB LargeShadow stale-RAM & sub-range guard PASS\n");
                    }
                }
                // A texture that returns after a long unused spell asks whether its memory changed since
                // its last check. Writes made two frames ago still sit in a ring table that joins the
                // 64 KiB unit history only after the current frame is submitted, so that table must be read.
                {
                    constexpr uint64_t kReturnVa = 0x5A40000ull;
                    constexpr uint64_t kQuietVa = 0x5A80000ull;
                    std::memset(dp_storage.data(), 0, dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    run_ssbo_frame(1u, {}, nullptr);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    run_ssbo_frame(0u, {}, nullptr);
                    // Current table 1, previous 0, guest's live table 2, two frames back 3.
                    cpu::MarkGuestDirtyPages(dp_tables[3], kReturnVa, 16u);
                    const bool seen_two_back = rec.TestWasCpuRangeDirtySince(kReturnVa, 16384u, UINT32_MAX);
                    const bool seen_quiet = rec.TestWasCpuRangeDirtySince(kQuietVa, 16384u, UINT32_MAX);
                    if (!seen_two_back || seen_quiet) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: dirty history two frames back seen=%d quiet=%d "
                                     "(want 1 / 0)\n",
                                     seen_two_back ? 1 : 0, seen_quiet ? 1 : 0);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: dirty history covers the table from two frames back PASS\n");
                    }
                }
                uint8_t* null_dp[4]{nullptr, nullptr, nullptr, nullptr};
                rec.SetDirtyPageRing(null_dp);
            }

            // Frame K: Multi-buffered GPU->CPU readback ring & exact-base >512 KiB LargeShadow regressions:
            // K1: Async concurrent_guest drain while cur_dirty_ring_idx_ == slot_didx must NOT mistake
            //     the slot's own pre-dispatch CPU clear in dp_tables[slot_didx] for a post-slot write.
            // K2: A 3-frame ring buffer (period=3) drained during Frame F+1 must NOT lose readbacks
            //     when an unrelated neighbor shares its 16 KiB dirty page in dp_tables[cur_didx].
            // K3: A one-shot transient buffer (prev_rb==0) overwritten by Guest CPU in dp_tables[(cur+1)&3]
            //     with the exact pre-GPU ABA value (1.0f -> GPU 0.0f -> CPU 1.0f) MUST keep CPU's 1.0f.
            // K4: Exact-base (off==0) hit on a >512 KiB UsesLargeShadow() GW entry with want_sz<=512 KiB
            //     must shadow pages beyond Page 0 so GPU writes at +0x1000 drain into guest RAM.
            {
                std::vector<uint8_t> k_dp_storage(4u * cpu::kDirtyPageEntries, 0u);
                uint8_t* k_dp[4]{
                    k_dp_storage.data() + 0u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 1u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 2u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 3u * cpu::kDirtyPageEntries,
                };
                rec.SetDirtyPageRing(k_dp);

                // A real split in the middle of a writer, with an unchanged first and last page.
                struct MiddlePage {
                    uint64_t guest, cpu;
                    static uint64_t Translate(uint64_t va, void* user) {
                        const auto& m = *static_cast<const MiddlePage*>(user);
                        if (va - m.guest < 4096u) return m.cpu + (va - m.guest);
                        return va >= kGuestLo && va < kGuestLo + kGuestSize ? va : 0ull;
                    }
                    static uint64_t Span(uint64_t va, uint64_t* n, void* user) {
                        const uint64_t cpu = Translate(va, user);
                        if (n) *n = cpu ? 4096u - (va & 4095u) : 0u;
                        return cpu;
                    }
                    static uint64_t Worker(uint64_t va, uint64_t* n, uint32_t, void* user) {
                        return Span(va, n, user);
                    }
                };
                auto submit_ssbo_only = [&](uint32_t slot, const std::vector<gpu::GpuCopyPacket>& copies,
                                            const std::vector<uint8_t>* inline_data, MiddlePage* map = nullptr) {
                    rec.BeginFrameSlot(slot);
                    fe.BeginFrame(slot);
                    const uint32_t pb[] = {
                        hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                        hdr(0x0487u, 1u), 1u,
                        hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                        hdr(0x043Eu, 1u), 0u,
                        hdr(0x0674u, 1u), 0x3Cu,
                    };
                    fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                    fe.EndFrame();
                    rec.UboRing().FlushWritten();
                    rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                            map ? MiddlePage::Translate : +translate_va, map, &fe.MutableComputes(),
                                            map ? MiddlePage::Span : +translate_span,
                                            map ? MiddlePage::Worker : +translate_span_ts, nullptr, &copies);
                    rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                            &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                            inline_data, nullptr);
                };

                // K1 + K2: 3-slot ring slot (0x4F000 B at 4 KiB-aligned, non-16 KiB-aligned VA).
                constexpr uint64_t kRingSlotVa = 0x4003000ull; // shares 16 KiB page 0x4000000 with neighbor 0x4002000
                constexpr uint64_t kNeighborVa = 0x4002000ull;
                constexpr uint32_t kRingSlotSz = 0x4F000u;     // 323,584 B (<= 512 KiB)
                std::memset(fastmem + kRingSlotVa, 0xFF, kRingSlotSz);
                std::memset(fastmem + kRingSlotVa, 0x00, 16u); // CPU pre-cleared 16B header
                rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                cpu::MarkGuestDirtyPages(k_dp[0], kRingSlotVa, 8192u);
                const uint64_t ring_hva = rec.TestEnsureGwSsbo(
                    fastmem, kRingSlotVa, kRingSlotSz, translate_va, nullptr, translate_span, true);
                if (ring_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K ring slot alloc failed\n");
                    ++errs;
                } else {
                    // K1: GPU writes header=0x10B at +0x0 and record=0xCAFE0001 at +0x1000.
                    // Drain slot 0 with concurrent_guest=true BEFORE rotating cur_dirty_ring_idx_ (still 0 == slot_didx!).
                    const uint32_t k1_vals[2]{0x0000010Bu, 0xCAFE0001u};
                    std::vector<uint8_t> k1_bytes(8u);
                    std::memcpy(k1_bytes.data(), k1_vals, 8u);
                    gpu::GpuCopyPacket cp_k1a{}, cp_k1b{};
                    cp_k1a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k1a.src_va = 0u;
                    cp_k1a.dst_va = kRingSlotVa;
                    cp_k1a.copy_bytes = 4u;
                    cp_k1b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k1b.src_va = 4u;
                    cp_k1b.dst_va = kRingSlotVa + 0x1000u;
                    cp_k1b.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k1a, cp_k1b}, &k1_bytes);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k1_hdr = 0u, got_k1_rec = 0u;
                    std::memcpy(&got_k1_hdr, fastmem + kRingSlotVa, 4u);
                    std::memcpy(&got_k1_rec, fastmem + kRingSlotVa + 0x1000u, 4u);
                    if (got_k1_hdr != k1_vals[0] || got_k1_rec != k1_vals[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K1 same-slot dirty-ring async drain dropped "
                                     "hdr=0x%08x rec=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_k1_hdr, got_k1_rec, k1_vals[0], k1_vals[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K1 same-slot dirty-ring async drain PASS\n");
                    }

                    // K2: Advance 2 idle frames (period = 3), then CPU clears header back to 0 in table 3,
                    // GPU writes 0x10C on frame +3 (slot 1), then next frame seals table 0 with a neighbor
                    // dirtying the shared 16 KiB page (0x4002000) before slot 1 drains!
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);

                    std::memset(fastmem + kRingSlotVa, 0x00, 16u);
                    cpu::MarkGuestDirtyPages(k_dp[3], kRingSlotVa, 4096u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    const uint32_t k2_val = 0x0000010Cu;
                    std::vector<uint8_t> k2_bytes(4u);
                    std::memcpy(k2_bytes.data(), &k2_val, 4u);
                    gpu::GpuCopyPacket cp_k2{};
                    cp_k2.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k2.src_va = 0u;
                    cp_k2.dst_va = kRingSlotVa;
                    cp_k2.copy_bytes = 4u;
                    submit_ssbo_only(1u, {cp_k2}, &k2_bytes);
                    // Simulate next frame sealing (cur_didx = 0 != slot_didx = 3) with a neighbor in the
                    // same 16 KiB page marking k_dp[0] CPU-dirty before slot 1 drains.
                    const uint32_t neigh = 0x12345678u;
                    std::memcpy(fastmem + kNeighborVa, &neigh, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[0], kNeighborVa, 4u);
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    rec.CompleteSlotFence(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k2_hdr = 0u;
                    std::memcpy(&got_k2_hdr, fastmem + kRingSlotVa, 4u);
                    if (got_k2_hdr != k2_val) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K2 3-slot ring shared-16KiB-page drain dropped "
                                     "hdr=0x%08x (want 0x%08x)\n",
                                     got_k2_hdr, k2_val);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K2 3-slot ring shared-16KiB-page drain PASS\n");
                    }
                }

                // K3: One-shot transient buffer (prev_rb==0) ABA overwrite in post-slot table (cur_didx+1)&3
                // MUST preserve Guest CPU's 1.0f rather than clobbering it with GPU's stale 0.0f.
                constexpr uint64_t kTransVa = 0x4100000ull;
                constexpr uint32_t kTransSz = 4096u;
                const uint32_t kOneF = 0x3F800000u;
                std::memset(fastmem + kTransVa, 0, kTransSz);
                std::memcpy(fastmem + kTransVa, &kOneF, 4u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                const uint64_t trans_hva = rec.TestEnsureGwSsbo(
                    fastmem, kTransVa, kTransSz, translate_va, nullptr, translate_span, true);
                if (trans_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K3 transient alloc failed\n");
                    ++errs;
                } else {
                    const uint32_t kZero = 0u;
                    std::vector<uint8_t> z_bytes(4u);
                    std::memcpy(z_bytes.data(), &kZero, 4u);
                    gpu::GpuCopyPacket cp_k3{};
                    cp_k3.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k3.src_va = 0u;
                    cp_k3.dst_va = kTransVa;
                    cp_k3.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k3}, &z_bytes);
                    // Guest CPU concurrently writes ABA value 1.0f into post-slot live table k_dp[2] before drain.
                    std::memcpy(fastmem + kTransVa, &kOneF, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[2], kTransVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k3 = 0u;
                    std::memcpy(&got_k3, fastmem + kTransVa, 4u);
                    if (got_k3 != kOneF) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K3 transient post-slot ABA overwrite clobbered "
                                     "val=0x%08x (want 0x%08x)\n",
                                     got_k3, kOneF);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K3 post-slot transient ABA guard PASS\n");
                    }
                }

                // K4: Exact-base (off==0) hit on a >512 KiB UsesLargeShadow() GW SSBO with want_sz<=512 KiB
                // must ensure sparse shadow pages beyond Page 0 so writes at +0x1000 drain into guest RAM.
                constexpr uint64_t kMergedVa = 0x4200000ull;
                constexpr uint32_t kMergedSz = 0x9F000u; // 651,264 B (> 512 KiB -> UsesLargeShadow() == true)
                constexpr uint32_t kSubSlotSz = 0x4F000u;
                std::memset(fastmem + kMergedVa, 0xFF, kMergedSz);
                std::memset(fastmem + kMergedVa, 0x00, 16u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/false);
                // First create the merged >512 KiB entry (initially shadows only Page 0), then hit exact base
                // with a <=512 KiB write slice (matching a 3-slot ring's Slot 0 inside a merged 651 KiB entry).
                const uint64_t merged_hva = rec.TestEnsureGwSsbo(
                    fastmem, kMergedVa, kMergedSz, translate_va, nullptr, translate_span, true);
                const uint64_t exact_base_hva = rec.TestEnsureGwSsbo(
                    fastmem, kMergedVa, kSubSlotSz, translate_va, nullptr, translate_span, true);
                if (merged_hva == 0ull || exact_base_hva != merged_hva) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K4 merged exact-base alloc mismatch\n");
                    ++errs;
                } else {
                    const uint32_t k4_vals[2]{0x0000010Bu, 0xBEEF010Bu};
                    std::vector<uint8_t> k4_bytes(8u);
                    std::memcpy(k4_bytes.data(), k4_vals, 8u);
                    gpu::GpuCopyPacket cp_k4a{}, cp_k4b{};
                    cp_k4a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k4a.src_va = 0u;
                    cp_k4a.dst_va = kMergedVa;
                    cp_k4a.copy_bytes = 4u;
                    cp_k4b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k4b.src_va = 4u;
                    cp_k4b.dst_va = kMergedVa + 0x1000u; // Page 1 (beyond 4 KiB Page 0!)
                    cp_k4b.copy_bytes = 4u;
                    submit_ssbo_only(1u, {cp_k4a, cp_k4b}, &k4_bytes);
                    rec.CompleteSlotFence(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k4_p0 = 0u, got_k4_p1 = 0u;
                    std::memcpy(&got_k4_p0, fastmem + kMergedVa, 4u);
                    std::memcpy(&got_k4_p1, fastmem + kMergedVa + 0x1000u, 4u);
                    if (got_k4_p0 != k4_vals[0] || got_k4_p1 != k4_vals[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K4 exact-base LargeShadow beyond-Page-0 drain "
                                     "p0=0x%08x p1=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_k4_p0, got_k4_p1, k4_vals[0], k4_vals[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K4 exact-base LargeShadow beyond-Page-0 drain PASS\n");
                    }
                }

                // K5: One-shot 0->non-zero GPU writeback on a shared 16 KiB page (neighbor dirtied
                // post_dp1 under concurrent_guest=true, same_slot_dp=true) must still land via CAS 0->val
                // without clobbering the neighbor's CPU write.
                constexpr uint64_t kK5Va = 0x4300000ull;
                constexpr uint64_t kK5NeighVa = 0x4302000ull; // same 16 KiB dirty page as kK5Va
                constexpr uint32_t kK5Sz = 4096u;
                const uint32_t kK5GpuVal = 0x00120003u;
                const uint32_t kK5NeighVal = 0xCAFEBABEu;
                std::memset(fastmem + kK5Va, 0, 16384u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                const uint64_t k5_hva = rec.TestEnsureGwSsbo(
                    fastmem, kK5Va, kK5Sz, translate_va, nullptr, translate_span, true);
                if (k5_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K5 alloc failed\n");
                    ++errs;
                } else {
                    std::vector<uint8_t> k5_bytes(4u);
                    std::memcpy(k5_bytes.data(), &kK5GpuVal, 4u);
                    gpu::GpuCopyPacket cp_k5{};
                    cp_k5.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k5.src_va = 0u;
                    cp_k5.dst_va = kK5Va;
                    cp_k5.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k5}, &k5_bytes);
                    // Neighbor on the same 16 KiB dirty page writes into post-slot live table k_dp[2].
                    std::memcpy(fastmem + kK5NeighVa, &kK5NeighVal, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[2], kK5NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k5 = 0u, got_k5_neigh = 0u;
                    std::memcpy(&got_k5, fastmem + kK5Va, 4u);
                    std::memcpy(&got_k5_neigh, fastmem + kK5NeighVa, 4u);
                    if (got_k5 != kK5GpuVal || got_k5_neigh != kK5NeighVal) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K5 one-shot 0->nz shared-16KiB-page drain "
                                     "val=0x%08x (want 0x%08x) neigh=0x%08x (want 0x%08x)\n",
                                     got_k5, kK5GpuVal, got_k5_neigh, kK5NeighVal);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K5 one-shot 0->nz shared-16KiB-page drain PASS\n");
                    }
                }

                // Frame L: UsesLargeShadow() (>512 KiB) PreSync & sub-entry absorption regressions:
                // L1: CPU writes to uninstantiated pages (+0xc000, +0x12000) of a 516 KiB GW SSBO after
                //     stale last_presync_frame (!use_dp, dirty bit aged out past dp_win) MUST propagate
                //     into ssbo_pool_ (even when a sub-range write materializes +0xc000 on the same frame).
                // L2: Creating a >512 KiB GW SSBO that absorbs an un-presynced inner GW entry MUST
                //     preserve CPU writes on the inner slice AND reset gw_drain_count to 0.
                // L3: A stale dp_prev_ 16 KiB neighbor dirty bit (!cpu_touched_cur) MUST NOT overwrite
                //     GPU-written words back to pre-GPU guest RAM via kSsboWordGpuWrote ABA.
                {
                    constexpr uint64_t kL1Va = 0x4900000ull;
                    // > kLargeShadowFullRangeMaxBytes (2 MiB) so pages 12 & 18 start uninstantiated
                    constexpr uint32_t kL1Sz = gpu::ParallelRecorder::kLargeShadowFullRangeMaxBytes + 16384u;
                    constexpr uint32_t kL1Off12 = 0xC000u;
                    constexpr uint32_t kL1Off18 = 0x12000u;
                    const uint32_t kBvhHdr[2]{0x00120003u, 0x00000004u};
                    std::memset(fastmem + kL1Va, 0, kL1Sz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l1_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL1Va, kL1Sz, translate_va, nullptr, translate_span, true);
                    // L1a: Write BVH header to uninstantiated page 12 with no current dirty-page bit while
                    //      entry is still active (use_dp=true): sub-range binding materializes page 12 via
                    //      EnsureLargeShadowPageSafe -> cur_h != init_page_hashes[12] -> needs_init_sync!
                    // L1b: Write BVH header to uninstantiated page 18, let entry go dormant past 16+3 frames
                    //      so last_presync_frame ages past dp_win (!use_dp), then wake at base (without
                    //      materializing page 18): !use_dp init_page_hashes scan must sync page 18!
                    std::memcpy(fastmem + kL1Va + kL1Off12, kBvhHdr, sizeof(kBvhHdr));
                    std::memcpy(fastmem + kL1Va + kL1Off18, kBvhHdr, sizeof(kBvhHdr));
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL1Va + kL1Off12, 4096u, translate_va, nullptr, translate_span, false);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t got_l1_12a = rec.TestReadSsboPoolU32(l1_hva + kL1Off12);
                    const uint32_t got_l1_12b = rec.TestReadSsboPoolU32(l1_hva + kL1Off12 + 4u);
                    // Advance 20 idle frames without touching kL1Va so last_used_frame+16 < cf and
                    // last_presync_frame stops advancing past dp_win (!use_dp on wake).
                    for (uint32_t idle = 0u; idle < 20u; ++idle) {
                        rec.SetCurrentDirtyTableIndex((2u + idle) & 3u, /*scrub_retired=*/true);
                        run_ssbo_frame((1u + idle) & 1u, {}, nullptr);
                    }
                    // Wake at base (page 0 only) — page 18 is still uninstantiated!
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL1Va, 256u, translate_va, nullptr, translate_span, false);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l1_18a = rec.TestReadSsboPoolU32(l1_hva + kL1Off18);
                    const uint32_t got_l1_18b = rec.TestReadSsboPoolU32(l1_hva + kL1Off18 + 4u);
                    if (got_l1_12a != kBvhHdr[0] || got_l1_12b != kBvhHdr[1] ||
                        got_l1_18a != kBvhHdr[0] || got_l1_18b != kBvhHdr[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L1 LargeShadow !use_dp uninstantiated CPU write "
                                     "p12=[0x%08x,0x%08x] p18=[0x%08x,0x%08x] (want [0x%08x,0x%08x])\n",
                                     got_l1_12a, got_l1_12b, got_l1_18a, got_l1_18b, kBvhHdr[0], kBvhHdr[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L1 LargeShadow !use_dp & init_page_hashes sync PASS\n");
                    }

                    // L2: New >512 KiB GW entry absorbing an inner un-presynced GW entry resets gw_drain_count
                    //     and preserves fresh CPU writes inside the absorbed slice.
                    constexpr uint64_t kL2BaseVa = 0x4500000ull;
                    constexpr uint64_t kL2InnerOff = 0xC000u;
                    constexpr uint32_t kL2InnerSz = 16384u;
                    constexpr uint32_t kL2OuterSz = 528384u;
                    const uint32_t kL2CpuVal = 0x13572468u;
                    std::memset(fastmem + kL2BaseVa, 0, kL2OuterSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL2BaseVa + kL2InnerOff, kL2InnerSz, translate_va, nullptr, translate_span, true);
                    rec.TestSetSsboDrainCount(kL2BaseVa + kL2InnerOff, 7u);
                    // Advance one frame so inner entry's last_presync_frame != cur_frame, then CPU writes inner.
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    std::memcpy(fastmem + kL2BaseVa + kL2InnerOff, &kL2CpuVal, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[3], kL2BaseVa + kL2InnerOff, 16u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    const uint64_t l2_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL2BaseVa, kL2OuterSz, translate_va, nullptr, translate_span, true);
                    const uint16_t l2_drain_cnt = rec.TestGetSsboDrainCount(kL2BaseVa);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l2 = rec.TestReadSsboPoolU32(l2_hva + kL2InnerOff);
                    if (got_l2 != kL2CpuVal || l2_drain_cnt != 0u) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L2 absorb LargeShadow val=0x%08x (want 0x%08x) "
                                     "gw_drain_count=%u (want 0)\n",
                                     got_l2, kL2CpuVal, static_cast<unsigned>(l2_drain_cnt));
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L2 LargeShadow absorb sync & gw_drain_count reset PASS\n");
                    }

                    // L2b: Dormant GW SSBO read as DmaBufferCopy source (host coherent after >16 frames):
                    //      PreSync must wake the dormant source GW entry so fresh CPU writes propagate
                    //      into ssbo_pool_ before vkCmdCopyBuffer copies src -> dst!
                    {
                        constexpr uint64_t kDmaSrcVa = 0x4C00000ull;
                        constexpr uint64_t kDmaDstVa = 0x4C01000ull;
                        constexpr uint32_t kDmaSz = 4096u;
                        const uint32_t kStaleVal = 0x00000001u;
                        const uint32_t kFreshVal = 0x000003B3u;
                        std::memset(fastmem + kDmaSrcVa, 0, kDmaSz * 2u);
                        std::memcpy(fastmem + kDmaSrcVa, &kStaleVal, 4u);
                        std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                        rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                        const uint64_t src_hva = rec.TestEnsureGwSsbo(
                            fastmem, kDmaSrcVa, kDmaSz, translate_va, nullptr, translate_span, true);
                        const uint64_t dst_hva = rec.TestEnsureGwSsbo(
                            fastmem, kDmaDstVa, kDmaSz, translate_va, nullptr, translate_span, true);
                        for (uint32_t idle = 0u; idle < 20u; ++idle) {
                            rec.SetCurrentDirtyTableIndex((1u + idle) & 3u, /*scrub_retired=*/true);
                            run_ssbo_frame(idle & 1u, {}, nullptr);
                        }
                        std::memcpy(fastmem + kDmaSrcVa, &kFreshVal, 4u);
                        cpu::MarkGuestDirtyPages(k_dp[2], kDmaSrcVa, 16u);
                        rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                        gpu::GpuCopyPacket cp_dma{};
                        cp_dma.kind = gpu::GpuCopyKind::DmaBufferCopy;
                        cp_dma.src_va = kDmaSrcVa;
                        cp_dma.dst_va = kDmaDstVa;
                        cp_dma.copy_bytes = kDmaSz;
                        cp_dma.before_pass_index = 0u;
                        cp_dma.before_compute_index = 0u;
                        run_ssbo_frame(0u, {cp_dma}, nullptr);
                        const uint32_t got_src = rec.TestReadSsboPoolU32(src_hva);
                        const uint32_t got_dst = rec.TestReadSsboPoolU32(dst_hva);
                        if (got_src != kFreshVal || got_dst != kFreshVal) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame L2b dormant DmaBufferCopy src=0x%08x dst=0x%08x (want 0x%08x)\n",
                                         got_src, got_dst, kFreshVal);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: Frame L2b dormant GW DmaBufferCopy source PreSync PASS\n");
                        }
                    }

                    // L3: Stale dp_prev_ 16 KiB neighbor dirty bit (!cpu_touched_cur) must NOT revert
                    //     GPU-written words back to pre-GPU guest RAM via kSsboWordGpuWrote ABA.
                    constexpr uint64_t kL3Va = 0x4600000ull;
                    constexpr uint64_t kL3NeighVa = 0x4602000ull; // same 16 KiB dirty page
                    constexpr uint32_t kL3Sz = 4096u;
                    const uint32_t kL3PreGpu = 0x7929A298u;
                    const uint32_t kL3GpuBuilt = 0x96000091u;
                    std::memset(fastmem + kL3Va, 0, 16384u);
                    std::memcpy(fastmem + kL3Va, &kL3PreGpu, 4u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l3_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL3Va, kL3Sz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> l3_bytes(4u);
                    std::memcpy(l3_bytes.data(), &kL3GpuBuilt, 4u);
                    gpu::GpuCopyPacket cp_l3{};
                    cp_l3.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l3.src_va = 0u;
                    cp_l3.dst_va = kL3Va;
                    cp_l3.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_l3}, &l3_bytes);
                    // Neighbor dirties table 1 (post-slot live table) so concurrent drain skips writing
                    // fastmem and leaves shad_w=kL3PreGpu, gpu_w=kL3GpuBuilt, kSsboWordGpuWrote=1.
                    cpu::MarkGuestDirtyPages(k_dp[1], kL3NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    // Now advance to table 2 (table 1 is dp_prev_, table 2 is clean -> cpu_touched=1, cpu_touched_cur=0).
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l3 = rec.TestReadSsboPoolU32(l3_hva);
                    if (got_l3 != kL3GpuBuilt) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L3 stale dp_prev neighbor clobbered GPU word "
                                     "got=0x%08x (want 0x%08x)\n",
                                     got_l3, kL3GpuBuilt);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L3 stale dp_prev kSsboWordGpuWrote guard PASS\n");
                    }

                    // L4: Active-frame (cpu_touched_cur=1) neighbor write on a shared 16 KiB dirty page
                    //     must NOT prevent nz->nz GPU drain OR revert nz->nz / nz->0 GPU-written words
                    //     back to pre-GPU non-zero heap bytes via kSsboWordGpuWrote ABA.
                    constexpr uint64_t kL4Va = 0x4700000ull;
                    constexpr uint64_t kL4NeighVa = 0x4702000ull; // same 16 KiB dirty page
                    constexpr uint32_t kL4Sz = 4096u;
                    const uint32_t kL4PreNz0 = 0x7929A298u;
                    const uint32_t kL4PreNz1 = 0xFE46A491u;
                    const uint32_t kL4GpuNz0 = 0x96000091u;
                    const uint32_t kL4GpuZero1 = 0x00000000u;
                    std::memset(fastmem + kL4Va, 0, 16384u);
                    std::memcpy(fastmem + kL4Va, &kL4PreNz0, 4u);
                    std::memcpy(fastmem + kL4Va + 4u, &kL4PreNz1, 4u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l4_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL4Va, kL4Sz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> l4_bytes(8u);
                    std::memcpy(l4_bytes.data(), &kL4GpuNz0, 4u);
                    std::memcpy(l4_bytes.data() + 4u, &kL4GpuZero1, 4u);
                    gpu::GpuCopyPacket cp_l4{};
                    cp_l4.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l4.src_va = 0u;
                    cp_l4.dst_va = kL4Va;
                    cp_l4.copy_bytes = 8u;
                    submit_ssbo_only(0u, {cp_l4}, &l4_bytes);
                    // Neighbor dirties post-slot table 1 during drain.
                    cpu::MarkGuestDirtyPages(k_dp[1], kL4NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t fm_l4_0 = 0u;
                    std::memcpy(&fm_l4_0, fastmem + kL4Va, 4u);
                    // Now advance to table 2 AND neighbor writes AGAIN in table 2 (cpu_touched_cur=1).
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    cpu::MarkGuestDirtyPages(k_dp[2], kL4NeighVa, 4u);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l4_0 = rec.TestReadSsboPoolU32(l4_hva);
                    const uint32_t got_l4_1 = rec.TestReadSsboPoolU32(l4_hva + 4u);
                    if (fm_l4_0 != kL4GpuNz0 || got_l4_0 != kL4GpuNz0 || got_l4_1 != kL4GpuZero1) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L4 active-frame shared-16KiB-page guard "
                                     "fm0=0x%08x pool0=0x%08x pool1=0x%08x (want 0x%08x / 0x%08x / 0x%08x)\n",
                                     fm_l4_0, got_l4_0, got_l4_1, kL4GpuNz0, kL4GpuNz0, kL4GpuZero1);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L4 shared-16KiB-page nz->nz drain & nz->0 PreSync guard PASS\n");
                    }

                    // L5: Creating a unified >512 KiB GW SSBO spanning unmapped GMMU holes must NOT
                    //     stop copy_guest_pages at the first hole; mapped sub-regions past holes
                    //     (+0x7000, +0xc000, +0x12000) must all populate ssbo_pool_ and init_page_hashes.
                    constexpr uint64_t kL5Va = 0x4800000ull;
                    constexpr uint32_t kL5Sz = 528384u; // 0x81000 (> 512 KiB -> UsesLargeShadow)
                    const uint32_t kL5Hdr = 0x00120003u;
                    std::memset(fastmem + kL5Va, 0, kL5Sz);
                    std::memcpy(fastmem + kL5Va + 0x00000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x07000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x0c000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x12000u, &kL5Hdr, 4u);
                    auto l5_is_hole = [](uint64_t gva) -> bool {
                        if (gva < kL5Va || gva >= kL5Va + kL5Sz) return false;
                        const uint64_t off = gva - kL5Va;
                        return (off >= 0x03000u && off < 0x07000u) ||
                               (off >= 0x0a000u && off < 0x0c000u) ||
                               (off >= 0x0f000u && off < 0x12000u);
                    };
                    auto l5_translate_va = [](uint64_t gva, void*) -> uint64_t {
                        if (gva >= kL5Va && gva < kL5Va + kL5Sz) {
                            const uint64_t off = gva - kL5Va;
                            if ((off >= 0x03000u && off < 0x07000u) ||
                                (off >= 0x0a000u && off < 0x0c000u) ||
                                (off >= 0x0f000u && off < 0x12000u)) {
                                return 0ull;
                            }
                        }
                        return gva;
                    };
                    auto l5_translate_span = [](uint64_t gva, uint64_t* out_c, void*) -> uint64_t {
                        if (gva >= kL5Va && gva < kL5Va + kL5Sz) {
                            const uint64_t off = gva - kL5Va;
                            if ((off >= 0x03000u && off < 0x07000u) ||
                                (off >= 0x0a000u && off < 0x0c000u) ||
                                (off >= 0x0f000u && off < 0x12000u)) {
                                *out_c = 0ull;
                                return 0ull;
                            }
                            uint64_t next_hole = kL5Sz;
                            if (off < 0x03000u) next_hole = 0x03000u;
                            else if (off < 0x0a000u) next_hole = 0x0a000u;
                            else if (off < 0x0f000u) next_hole = 0x0f000u;
                            *out_c = next_hole - off;
                            return gva;
                        }
                        *out_c = 0x1000000ull;
                        return gva;
                    };
                    (void)l5_is_hole;
                    const uint64_t l5_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL5Va, kL5Sz, l5_translate_va, nullptr, l5_translate_span, true);
                    const uint32_t g5_0 = rec.TestReadSsboPoolU32(l5_hva + 0x00000u);
                    const uint32_t g5_h = rec.TestReadSsboPoolU32(l5_hva + 0x04000u);
                    const uint32_t g5_7 = rec.TestReadSsboPoolU32(l5_hva + 0x07000u);
                    const uint32_t g5_c = rec.TestReadSsboPoolU32(l5_hva + 0x0c000u);
                    const uint32_t g5_12 = rec.TestReadSsboPoolU32(l5_hva + 0x12000u);
                    if (l5_hva == 0ull || g5_0 != kL5Hdr || g5_h != 0u ||
                        g5_7 != kL5Hdr || g5_c != kL5Hdr || g5_12 != kL5Hdr) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L5 GMMU-hole copy_guest_pages "
                                     "0=0x%08x hole=0x%08x 7k=0x%08x ck=0x%08x 12k=0x%08x (want 0x%08x / 0)\n",
                                     g5_0, g5_h, g5_7, g5_c, g5_12, kL5Hdr);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L5 GMMU-hole copy_guest_pages PASS\n");
                    }
                }

                // L6: Warm-cache cross-frame one-shot 0->non-zero CPU-visible readback (e.g. BVH
                // compactedSize) sharing a 16 KiB dirty page with a CPU-mutated neighbor MUST still
                // drain via atomic CAS 0->val even after Frame F+1 rotates cur_dirty_ring_idx_
                // (same_slot_dp == false) before prev_slot drains, without clobbering the neighbor.
                {
                    constexpr uint64_t kL6Va = 0x4501000ull;      // shares 16 KiB page 0x4500000
                    constexpr uint64_t kL6NeighVa = 0x4502000ull; // neighbor in same 16 KiB page
                    constexpr uint32_t kL6Sz = 4096u;
                    constexpr uint32_t kL6Compacted = 0x00005C00u;
                    constexpr uint32_t kL6NeighVal = 0xDEADBEEFu;
                    std::memset(fastmem + 0x4500000ull, 0, 16384u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    const uint64_t l6_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL6Va, kL6Sz, translate_va, nullptr, translate_span, true);
                    if (l6_hva == 0ull) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L6 alloc failed\n");
                        ++errs;
                    } else {
                        std::vector<uint8_t> l6_bytes(4u);
                        std::memcpy(l6_bytes.data(), &kL6Compacted, 4u);
                        gpu::GpuCopyPacket cp_l6{};
                        cp_l6.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_l6.src_va = 0u;
                        cp_l6.dst_va = kL6Va;
                        cp_l6.copy_bytes = 4u;
                        submit_ssbo_only(0u, {cp_l6}, &l6_bytes);
                        // Frame F+1 rotates dirty ring (cur_didx = 2 != slot_didx = 1 -> same_slot_dp == false)
                        // and Guest CPU writes a neighbor on the same 16 KiB page before slot 0 drains!
                        std::memcpy(fastmem + kL6NeighVa, &kL6NeighVal, 4u);
                        cpu::MarkGuestDirtyPages(k_dp[2], kL6NeighVa, 4u);
                        rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/false);
                        rec.CompleteSlotFence(0u);
                        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                               false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                               /*concurrent_guest=*/true);
                        uint32_t got_l6 = 0u, got_l6_neigh = 0u;
                        std::memcpy(&got_l6, fastmem + kL6Va, 4u);
                        std::memcpy(&got_l6_neigh, fastmem + kL6NeighVa, 4u);
                        if (got_l6 != kL6Compacted || got_l6_neigh != kL6NeighVal) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame L6 warm-cache cross-frame 0->nz drain "
                                         "got=0x%08x neigh=0x%08x (want 0x%08x / 0x%08x)\n",
                                         got_l6, got_l6_neigh, kL6Compacted, kL6NeighVal);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: Frame L6 warm-cache cross-frame 0->nz drain PASS\n");
                        }
                    }
                }

                // L7a-L7d: Shared-pool suballocation reuse & exact shader-span readback protection:
                // L7a: Deferred GPU-only SSBO written with 0xFFFFFFFF -> CPU reuses suballocation with
                //      shader-like payload (non-zero words + scattered 0x00000000 words + zero padding) ->
                //      PreSync runs within 16 frames -> later dormant/deferred flush MUST preserve all 0 words.
                // L7b: Dormant (>60 frames) deferred GPU-only SSBO -> CPU reuses Page 0 (non-zero + 0 holes)
                //      and memset(0) Page 1 WITHOUT PreSync and after dirty-ring rotation -> dormant flush
                //      MUST NOT clobber any 0 word on Page 0 or Page 1.
                // L7c: Exact shader code span recorded via RecordShaderCodeStamp MUST NOT be overwritten
                //      by overlapping non-DMA GPU SSBO readback, while a live SSBO 4 KiB away still drains.
                // L7d: Live hybrid deferred SSBO (CPU header [0..3], GPU payload [16..1023]) MUST still
                //      drain all GPU payload words cleanly when flushed (zero false positives).
                {
                    // L7a: Path A (Deferred PreSync + Dormant Flush Reuse)
                    constexpr uint64_t kL7aVa = 0x4D00000ull;
                    constexpr uint32_t kL7aSz = 8192u;
                    std::memset(fastmem + kL7aVa, 0, kL7aSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7a_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7aVa, kL7aSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> ff_8k(kL7aSz, 0xFFu);
                    gpu::GpuCopyPacket cp_l7a{};
                    cp_l7a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7a.src_va = 0u;
                    cp_l7a.dst_va = kL7aVa;
                    cp_l7a.copy_bytes = kL7aSz;
                    submit_ssbo_only(0u, {cp_l7a}, &ff_8k);
                    rec.CompleteSlotFence(0u);
                    rec.TestSetSsboDeferred(kL7aVa, 1u, /*age_frames=*/4u, /*drop_pending_rb=*/true);

                    // CPU frees & suballocates shader-like payload (non-zero words + scattered 0 words + zero pad).
                    std::vector<uint32_t> expected_l7a(kL7aSz / 4u, 0u);
                    for (uint32_t w = 16u; w < 1900u; ++w) {
                        expected_l7a[w] = ((w % 37u) == 0u) ? 0u : (0x0000791Au ^ (w * 0x10001u));
                    }
                    std::memcpy(fastmem + kL7aVa, expected_l7a.data(), kL7aSz);
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7aVa, kL7aSz);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    run_ssbo_frame(1u, {}, nullptr); // PreSync runs while deferred (age=4 <= 16)
                    rec.TestSetSsboDeferred(kL7aVa, 1u, /*age_frames=*/65u, /*drop_pending_rb=*/true);
                    rec.TestEnqueueDeferredReadbacks(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7a_bad = 0u;
                    for (uint32_t w = 0u; w < kL7aSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7aVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7a[w]) ++l7a_bad;
                    }
                    if (l7a_hva == 0ull || l7a_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7a deferred PreSync reuse bad_words=%u\n", l7a_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7a deferred PreSync suballocation reuse guard PASS\n");
                    }

                    // L7b: Path B (Dormant >60f Flush Reuse Without PreSync, Page 0 shader + Page 1 memset(0))
                    constexpr uint64_t kL7bVa = 0x4D10000ull;
                    constexpr uint32_t kL7bSz = 8192u;
                    std::memset(fastmem + kL7bVa, 0, kL7bSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7b_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7bVa, kL7bSz, translate_va, nullptr, translate_span, true);
                    gpu::GpuCopyPacket cp_l7b{};
                    cp_l7b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7b.src_va = 0u;
                    cp_l7b.dst_va = kL7bVa;
                    cp_l7b.copy_bytes = kL7bSz;
                    submit_ssbo_only(1u, {cp_l7b}, &ff_8k);
                    rec.CompleteSlotFence(1u);
                    rec.TestSetSsboDeferred(kL7bVa, 1u, /*age_frames=*/65u, /*drop_pending_rb=*/true);

                    std::vector<uint32_t> expected_l7b(kL7bSz / 4u, 0u);
                    for (uint32_t w = 32u; w < 1000u; ++w) {
                        expected_l7b[w] = ((w % 29u) == 0u) ? 0u : (0x000FC800u ^ (w * 0x9E37u));
                    }
                    std::memcpy(fastmem + kL7bVa, expected_l7b.data(), kL7bSz);
                    // Dirty ring stays clean (simulating >4 frames elapsed since CPU reuse before dormant flush).
                    rec.TestEnqueueDeferredReadbacks(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7b_bad = 0u;
                    for (uint32_t w = 0u; w < kL7bSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7bVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7b[w]) ++l7b_bad;
                    }
                    if (l7b_hva == 0ull || l7b_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7b dormant flush reuse bad_words=%u\n", l7b_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7b dormant flush suballocation reuse guard PASS\n");
                    }

                    // L7c: Exact Shader Span Protection (live shader untouched, 4 KiB neighbor still drains)
                    constexpr uint64_t kL7cShaderVa = 0x4D20000ull;
                    constexpr uint64_t kL7cNeighVa = 0x4D21000ull; // 4 KiB away (inside 64 KiB coarse span)
                    constexpr uint32_t kL7cSz = 4096u;
                    std::memset(fastmem + kL7cShaderVa, 0, 8192u);
                    // Minimal SM86-like compute body with zero words + NVN2 footer sentinel at +0x100.
                    uint32_t sh_words[64]{};
                    for (uint32_t i = 0u; i < 60u; ++i) {
                        sh_words[i] = ((i & 3u) == 2u) ? 0u : (0x00007918u + i * 0x100u);
                    }
                    sh_words[60] = 0x12345678u;
                    sh_words[61] = 0x00000100u;
                    std::memcpy(fastmem + kL7cShaderVa, sh_words, sizeof(sh_words));
                    rec.RecordShaderCodeStamp(kL7cShaderVa, kL7cShaderVa, fastmem, translate_va, nullptr, true, false);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7c_sh_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7cShaderVa, kL7cSz, translate_va, nullptr, translate_span, true);
                    const uint64_t l7c_nb_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7cNeighVa, kL7cSz, translate_va, nullptr, translate_span, true);
                    const uint32_t kL7cNeighVal = 0x12345678u;
                    std::vector<uint8_t> l7c_bytes(260u, 0xFFu);
                    std::memcpy(l7c_bytes.data() + 256u, &kL7cNeighVal, 4u);
                    gpu::GpuCopyPacket cp_l7c_sh{}, cp_l7c_nb{};
                    cp_l7c_sh.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7c_sh.src_va = 0u;
                    cp_l7c_sh.dst_va = kL7cShaderVa;
                    cp_l7c_sh.copy_bytes = 256u;
                    cp_l7c_nb.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7c_nb.src_va = 256u;
                    cp_l7c_nb.dst_va = kL7cNeighVa;
                    cp_l7c_nb.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_l7c_sh, cp_l7c_nb}, &l7c_bytes);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7c_sh_bad = 0u;
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7cShaderVa + static_cast<size_t>(i) * 4u, 4u);
                        if (got != sh_words[i]) ++l7c_sh_bad;
                    }
                    uint32_t got_l7c_nb = 0u;
                    std::memcpy(&got_l7c_nb, fastmem + kL7cNeighVa, 4u);
                    if (l7c_sh_hva == 0ull || l7c_nb_hva == 0ull || l7c_sh_bad != 0u || got_l7c_nb != kL7cNeighVal) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L7c exact shader span guard sh_bad=%u nb=0x%08x (want 0x%08x)\n",
                                     l7c_sh_bad, got_l7c_nb, kL7cNeighVal);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7c exact shader span & 4KiB neighbor drain PASS\n");
                    }

                    // L7d: Negative test — Live hybrid deferred buffer (CPU header [0..3], GPU payload [16..1023])
                    constexpr uint64_t kL7dVa = 0x4D30000ull;
                    constexpr uint32_t kL7dSz = 4096u;
                    constexpr uint32_t kL7dCpuHdr = 0x11223344u;
                    constexpr uint32_t kL7dGpuPay = 0xAABBCCDDu;
                    std::memset(fastmem + kL7dVa, 0, kL7dSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7d_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7dVa, kL7dSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> pay_bytes((1024u - 16u) * 4u);
                    for (uint32_t w = 0u; w < 1024u - 16u; ++w) {
                        std::memcpy(pay_bytes.data() + static_cast<size_t>(w) * 4u, &kL7dGpuPay, 4u);
                    }
                    gpu::GpuCopyPacket cp_l7d{};
                    cp_l7d.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7d.src_va = 0u;
                    cp_l7d.dst_va = kL7dVa + 64u; // words [16..1023]
                    cp_l7d.copy_bytes = static_cast<uint32_t>(pay_bytes.size());
                    submit_ssbo_only(1u, {cp_l7d}, &pay_bytes);
                    rec.CompleteSlotFence(1u);
                    rec.TestSetSsboDeferred(kL7dVa, 1u, /*age_frames=*/4u, /*drop_pending_rb=*/true);
                    // CPU updates header words [0..3] while deferred -> PreSync -> deferred flush.
                    uint32_t hdr4[4]{kL7dCpuHdr, kL7dCpuHdr, kL7dCpuHdr, kL7dCpuHdr};
                    std::memcpy(fastmem + kL7dVa, hdr4, sizeof(hdr4));
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7dVa, 16u);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    run_ssbo_frame(0u, {}, nullptr);
                    rec.TestEnqueueDeferredReadbacks(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_l7d_hdr = 0u, got_l7d_p0 = 0u, got_l7d_p1 = 0u;
                    std::memcpy(&got_l7d_hdr, fastmem + kL7dVa, 4u);
                    std::memcpy(&got_l7d_p0, fastmem + kL7dVa + 64u, 4u);
                    std::memcpy(&got_l7d_p1, fastmem + kL7dVa + 4092u, 4u);
                    if (l7d_hva == 0ull || got_l7d_hdr != kL7dCpuHdr ||
                        got_l7d_p0 != kL7dGpuPay || got_l7d_p1 != kL7dGpuPay) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L7d live hybrid deferred buffer "
                                     "hdr=0x%08x p0=0x%08x p1=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_l7d_hdr, got_l7d_p0, got_l7d_p1, kL7dCpuHdr, kL7dGpuPay);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7d live hybrid deferred buffer preservation PASS\n");
                    }

                    // L7e: Concurrent-guest immediate suballocation reuse on a freshly GPU-written SSBO
                    //      (non-deferred, gw_drain_count==0): CPU overwrites the 4 KiB page with a shader-like
                    //      payload (non-zero words + scattered 0x00000000 holes) in post-slot dirty table
                    //      BEFORE slot drains -> per-4KiB-page collision guard MUST preserve all 0 holes.
                    constexpr uint64_t kL7eVa = 0x4D40000ull;
                    constexpr uint32_t kL7eSz = 4096u;
                    std::memset(fastmem + kL7eVa, 0, kL7eSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7e_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7eVa, kL7eSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> ff_4k(kL7eSz, 0xFFu);
                    gpu::GpuCopyPacket cp_l7e{};
                    cp_l7e.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7e.src_va = 0u;
                    cp_l7e.dst_va = kL7eVa;
                    cp_l7e.copy_bytes = kL7eSz;
                    submit_ssbo_only(0u, {cp_l7e}, &ff_4k);
                    std::vector<uint32_t> expected_l7e(kL7eSz / 4u, 0u);
                    for (uint32_t w = 8u; w < 900u; ++w) {
                        expected_l7e[w] = ((w % 23u) == 0u) ? 0u : (0x0000791Au ^ (w * 0x1337u));
                    }
                    std::memcpy(fastmem + kL7eVa, expected_l7e.data(), kL7eSz);
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7eVa, kL7eSz);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7e_bad = 0u;
                    for (uint32_t w = 0u; w < kL7eSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7eVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7e[w]) ++l7e_bad;
                    }
                    if (l7e_hva == 0ull || l7e_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7e concurrent-guest reuse bad_words=%u\n", l7e_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7e concurrent-guest suballocation reuse guard PASS\n");
                    }

                    // Same count of changed CPU words, three different owners.
                    // Prefix and bookends leave the GPU range intact. Replacement
                    // writes into that range and zeroes all the unused space.
                    uint32_t ownership_runs = 0, ownership_errors = 0;
                    enum class Layout { Prefix, Bookends, Replacement, Remapped };
                    constexpr uint64_t moved_va = 0x4DF0000ull;
                    auto moved = [](uint64_t gva, void* arg) -> uint64_t {
                        const uint64_t old = *static_cast<const uint64_t*>(arg);
                        return gva - old < 4096u ? moved_va + (gva - old) : gva;
                    };
                    for (const uint32_t count : {63u, 64u, 96u}) {
                        for (const bool dormant : {false, true}) {
                            for (const auto layout : {Layout::Prefix, Layout::Bookends, Layout::Replacement, Layout::Remapped}) {
                                rec.SetGpuTlbEpoch(7u + ownership_runs * 2u);
                                uint64_t va = 0x4D50000ull + ownership_runs++ * 0x4000ull;
                                const bool remap = layout == Layout::Remapped;
                                if (remap) std::memset(fastmem + moved_va, 0, 4096u);
                                const bool replace = layout == Layout::Replacement;
                                const bool split = layout == Layout::Bookends;
                                const uint32_t first = replace ? 0u : 128u, end = split ? 896u : 1024u;
                                std::memset(fastmem + va, 0, 4096u);
                                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                                rec.SetCurrentDirtyTableIndex(0u, false);
                                const auto addr = rec.TestEnsureGwSsbo(
                                    fastmem, va, 4096u, translate_va, nullptr, translate_span, true);
                                std::vector<uint8_t> data((end - first) * 4u, 0x5Au);
                                gpu::GpuCopyPacket copy{};
                                copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                                copy.dst_va = va + first * 4u;
                                copy.copy_bytes = static_cast<uint32_t>(data.size());
                                submit_ssbo_only(1u, {copy}, &data);
                                rec.CompleteSlotFence(1u);
                                rec.TestSetSsboDeferred(va, 1u, 4u, true);

                                const uint32_t tail = split ? count / 2u : 0u;
                                std::memset(fastmem + va, 0xB6, (count - tail) * 4u);
                                if (tail) std::memset(fastmem + va + 4096u - tail * 4u, 0xB6, tail * 4u);
                                cpu::MarkGuestDirtyPages(k_dp[1], va, 4096u);
                                rec.SetCurrentDirtyTableIndex(1u, false);
                                run_ssbo_frame(0u, {}, nullptr);
                                if (dormant) rec.TestSetSsboDeferred(va, 1u, 65u, true);
                                rec.TestEnqueueDeferredReadbacks(1u);
                                // An unrelated generation bump is not a replacement. A moved
                                // mapping must leave both the old and new backing untouched.
                                if (remap || layout == Layout::Bookends)
                                    rec.SetGpuTlbEpoch(6u + ownership_runs * 2u);
                                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, remap ? +moved : +translate_va,
                                                                       &va, remap ? nullptr : +translate_span_ts,
                                                                       false, 0.0, 0ull, true, true);
                                uint32_t bad = 0u;
                                for (uint32_t w = 0u; w < 1024u; ++w) {
                                    uint32_t got = 0u;
                                    std::memcpy(&got, fastmem + va + w * 4u, sizeof(got));
                                    const uint32_t expected = w < count - tail || w >= 1024u - tail ? 0xB6B6B6B6u :
                                        (!remap && !replace && w >= first && w < end ? 0x5A5A5A5Au : 0u);
                                    if (got != expected) ++bad;
                                    if (remap) {
                                        std::memcpy(&got, fastmem + moved_va + w * 4u, sizeof(got));
                                        if (got != 0u) ++bad;
                                    }
                                }
                                if (!addr || bad) {
                                    std::fprintf(stderr, "vk-self-test FAIL: deferred ownership words=%u dormant=%d "
                                                 "layout=%u bad=%u\n", count, dormant, static_cast<unsigned>(layout), bad);
                                    ++ownership_errors;
                                }
                            }
                        }
                    }
                    // A change elsewhere in the address space must leave a split writer drainable.
                    // Replacing just its middle page must never copy old results into the new page.
                    unsigned middle_run = 0;
                    for (const bool worker : {false, true}) {
                        for (const bool split : {false, true}) {
                            for (const bool change : {false, true}) {
                                // Reach two 32 KiB chunks on the threaded drain.
                                const uint32_t bytes = worker ? 9u * 4096u : 3u * 4096u;
                                const uint64_t base = 0x4C40000ull + 65536u * middle_run++;
                                const uint64_t mid = base + (bytes / 8192u) * 4096u;
                                MiddlePage map{mid, split ? 0x4DE0000ull : mid};
                                const uint64_t original = map.cpu;
                                rec.SetGpuTlbEpoch(64u + 2u * middle_run);
                                std::memset(fastmem + base, 0, bytes);
                                std::memset(fastmem + original, 0, 4096u);
                                std::memset(fastmem + moved_va, 0, 4096u);
                                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                                rec.SetCurrentDirtyTableIndex(0u, false);
                                const auto addr = rec.TestEnsureGwSsbo(fastmem, base, bytes,
                                    MiddlePage::Translate, &map, MiddlePage::Span, true);
                                gpu::GpuCopyPacket copy{};
                                copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                                copy.dst_va = map.guest;
                                copy.copy_bytes = 4096u;
                                std::vector<uint8_t> data(4096u, 0x5Au);
                                submit_ssbo_only(1u, {copy}, &data, &map);
                                rec.CompleteSlotFence(1u);
                                rec.TestSetSsboDeferred(base, 1u, 4u, true);
                                rec.TestEnqueueDeferredReadbacks(1u);
                                if (change) map.cpu = moved_va;
                                rec.SetGpuTlbEpoch(65u + 2u * middle_run);
                                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, MiddlePage::Translate, &map,
                                    worker ? MiddlePage::Worker : nullptr, false, 0.0, 0ull, true, true);
                                uint32_t bad = 0u;
                                for (uint32_t b = 0; b < 4096u; ++b) {
                                    if (fastmem[original + b] != (change ? 0u : 0x5Au) ||
                                        fastmem[moved_va + b] != 0u) ++bad;
                                }
                                if (!addr || bad) {
                                    std::fprintf(stderr, "vk-self-test FAIL: middle page worker=%d split=%d "
                                                 "change=%d bad=%u\n", worker, split, change, bad);
                                    ++ownership_errors;
                                }
                            }
                        }
                    }
                    ownership_runs += middle_run;
                    // A 4 KiB shadow block can straddle two physical dirty pages, and
                    // two blocks can share a single one. Never infer one from the other.
                    auto check_dirty_pages = [&](uint64_t base, uint32_t half_bytes,
                                                 bool straddle, bool suffix, bool concurrent,
                                                 MiddlePage* split = nullptr) {
                        const uint32_t bytes = 2u * half_bytes + (split ? 4096u : 0u);
                        const uint64_t header = base + (suffix ? half_bytes : 0u);
                        const uint64_t payload = base + (suffix ? 0u : half_bytes);
                        rec.SetGpuTlbEpoch(96u + ownership_runs++);
                        std::memset(fastmem + base, 0, bytes);
                        if (split) std::memset(fastmem + split->cpu, 0, 4096u);
                        std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                        rec.SetCurrentDirtyTableIndex(0u, false);
                        const auto addr = rec.TestEnsureGwSsbo(
                            fastmem, base, bytes, split ? MiddlePage::Translate : +translate_va, split,
                            split ? MiddlePage::Span : +translate_span, true);
                        std::vector<uint8_t> data(half_bytes, 0x5Au);
                        gpu::GpuCopyPacket copy{};
                        copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        copy.dst_va = payload;
                        copy.copy_bytes = half_bytes;
                        submit_ssbo_only(1u, {copy}, &data, split);
                        rec.CompleteSlotFence(1u);
                        rec.TestSetSsboDeferred(base, 1u, 4u, true);
                        std::memset(fastmem + header, 0xB6, 256u);
                        cpu::MarkGuestDirtyPages(k_dp[1], header, 256u);
                        if (straddle) {
                            std::memset(fastmem + payload, 0, half_bytes);
                            cpu::MarkGuestDirtyPages(k_dp[1], payload, half_bytes);
                        }
                        rec.SetCurrentDirtyTableIndex(1u, false);
                        if (split) {
                            submit_ssbo_only(0u, {}, nullptr, split);
                            rec.CompleteSlotFence(0u);
                        } else {
                            run_ssbo_frame(0u, {}, nullptr);
                        }
                        rec.TestSetSsboDeferred(base, 1u, 65u, true);
                        rec.TestEnqueueDeferredReadbacks(1u);
                        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, split ? MiddlePage::Translate : +translate_va,
                                                               split, split ? MiddlePage::Worker : +translate_span_ts,
                                                               false, 0.0, 0ull, true, concurrent);
                        uint32_t bad = 0u;
                        for (uint32_t i = 0; i < half_bytes; ++i) {
                            if (fastmem[header + i] != (i < 256u ? 0xB6u : 0u) ||
                                fastmem[payload + i] != (straddle ? 0u : 0x5Au)) ++bad;
                        }
                        if (!addr || bad) {
                            std::fprintf(stderr, "vk-self-test FAIL: dirty page half=%u concurrent=%d split=%d "
                                             "straddle=%d suffix=%d bad=%u\n",
                                         half_bytes, concurrent, split != nullptr, straddle, suffix, bad);
                            ++ownership_errors;
                        }
                    };
                    for (const bool straddle : {false, true}) {
                        for (const bool suffix : {false, true}) {
                            const uint64_t off = 0x10000u * straddle + 0x8000u * suffix;
                            check_dirty_pages(0x4DB0000ull + off + (straddle ? 12288u : 0u),
                                              4096u, straddle, suffix, true);
                            // Moving only the trailing page must not change ownership
                            // of the first two pages or merge distinct dirty pages.
                            const uint64_t base = 0x4C10000ull + off + (straddle ? 12288u : 0u);
                            MiddlePage split{base + 8192u, 0x4C30000ull + off / 8u};
                            check_dirty_pages(base, 4096u, straddle, suffix, true, &split);
                            for (const bool concurrent : {false, true}) {
                                const uint64_t region = concurrent ? 0x4CE0000ull : 0x4CC0000ull;
                                check_dirty_pages(region + off + (straddle ? 14336u : 12288u),
                                                  2048u, straddle, suffix, concurrent);
                            }
                        }
                    }
                    rec.SetGpuTlbEpoch(0u);
                    if (ownership_errors) ++errs;
                    else std::printf("vk-self-test: deferred ownership (%u cases) PASS\n", ownership_runs);
                }

                uint8_t* null_dp[4]{nullptr, nullptr, nullptr, nullptr};
                rec.SetDirtyPageRing(null_dp);
            }
        }
        rec.SetForceSsboBlockHash(false);
    }


    VkSelfTestCtx ctx{vk, rec, fe, fastmem, errs, serial_ns_limit, force_sw, t0};
    RunVkSelfTestPart2(ctx);
    RunVkSelfTestPart3(ctx);

    rec.Shutdown();
    vk.Shutdown();
    munmap(raw_mem, kGuestSize);

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    if (errs == 0) {
        std::printf("vk-self-test PASS: 3-frame slot cycling, partial-scissor clear, readback & depth-tested occlusion OK in %.1f ms\n", ms);
        return 0;
    }
    std::fprintf(stderr, "vk-self-test FAIL (%d errors) in %.1f ms\n", errs, ms);
    return 1;
}


} // namespace mariachii::replay_detail

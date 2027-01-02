// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "gpu/capture_reads.h"
#include "gpu/gmmu_table.h"
#include "gpu/mframe.h"
#include "replay_diagnostics.h"
#include "cpu_dirty_tex_test.h"
#include "cubemap_copy_test.h"
#include "replay_history_test.h"
#include "replay_targets.h"
#include <sys/wait.h>
#include <unistd.h>
#include "gpu/parallel_recorder.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/test_shaders.h"
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"
#include "shader/compiler_interface.h"
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <png.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mariachii;


namespace mariachii::replay_detail {

struct PixelDiffStats {
    double mae = 0.0;
    uint32_t max_ch = 0u;
    double diff_gt20_pct = 0.0;
    double white_gt245_pct = 0.0;
    double white_delta_pct = 0.0;
};


struct SeqFlickerStats {
    double luma_range = 0.0;
    double even_odd = 0.0;
    double tmae = 0.0;
    uint32_t alt_px = 0u;
};


struct ReplayCliOpts {
    const char* mframe_path = nullptr;
    uint64_t gpu_dm_mib = 0;
    const char* out_png = "/tmp/mariachii_replay.png";
    bool pass_dump = false;
    bool sw_llvmpipe = false;
    bool subgroup_hmma = false;
    bool expect_nonblack = false;
    bool expect_stable = false;
    bool compare_targets = false;
    bool mesh_reserve = false;
    gpu::ParallelRecorder::DepthWindow depth_window{};
    bool expect_complete = false;
    bool expect_reference = false;
    bool coverage = false;
    bool compare_passes = false;
    bool restored = false;
    bool profile = false;
    const char* ref_out = nullptr;
    const char* diff_out = nullptr;
    const char* manifest = nullptr;
    const char* dump_pass_dir = nullptr;
    int repeat = 1;
    int repeat_live = 0;
    double repeat_live_max_mae = 2.5;
    bool repeat_live_mae_set = false;
    bool torture_aliasing = false;
    bool from_stage1 = false;
    bool no_history = false;
    bool inspect_history = false;
    bool verify_resources = false;
    bool force_seq = false;
    int32_t pass_draws_idx = -1;
    int32_t inspect_pass_idx = -1;
    int32_t inspect_cs_idx = -1;
    uint64_t inspect_fs_va = 0;
    bool inspect_frame = false;
    std::vector<uint64_t> reject_vas;
    uint32_t serial_ns_limit = 0;
};

struct VkSelfTestCtx {
    gpu::VkContext& vk;
    gpu::ParallelRecorder& rec;
    gpu::Stage1FrontEnd& fe;
    uint8_t* fastmem;
    int& errs;
    uint32_t serial_ns_limit;
    bool force_sw;
    uint64_t t0;

    static constexpr uint64_t kGuestLo = 0x1000000ull;
    static constexpr size_t kGuestSize = 64u << 20;
    static constexpr uint32_t W = gpu::ParallelRecorder::kRtWidth;
    static constexpr uint32_t H = gpu::ParallelRecorder::kRtHeight;
    static constexpr uint64_t kRtVa = 0x2000000ull;
    static constexpr uint64_t kOccVisVa = 0x2800000ull;
    static constexpr uint64_t kOccCulledVa = 0x2800010ull;

    static uint64_t TranslateVa(uint64_t gva, void*) {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return gva;
        return 0ull;
    }
    static uint64_t TranslateSpan(uint64_t gva, uint64_t* out_c, void*) {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    }
    static uint64_t TranslateSpanTs(uint64_t gva, uint64_t* out_c, uint32_t, void*) {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    }
};

#define MARIACHII_UNPACK_VK_SELF_TEST_CTX(ctx) \
    [[maybe_unused]] gpu::VkContext& vk = (ctx).vk; \
    [[maybe_unused]] gpu::ParallelRecorder& rec = (ctx).rec; \
    [[maybe_unused]] gpu::Stage1FrontEnd& fe = (ctx).fe; \
    [[maybe_unused]] uint8_t* fastmem = (ctx).fastmem; \
    [[maybe_unused]] int& errs = (ctx).errs; \
    [[maybe_unused]] const uint32_t serial_ns_limit = (ctx).serial_ns_limit; \
    [[maybe_unused]] const bool force_sw = (ctx).force_sw; \
    [[maybe_unused]] const uint64_t t0 = (ctx).t0; \
    [[maybe_unused]] constexpr uint64_t kGuestLo = VkSelfTestCtx::kGuestLo; \
    [[maybe_unused]] constexpr size_t kGuestSize = VkSelfTestCtx::kGuestSize; \
    [[maybe_unused]] constexpr uint32_t W = VkSelfTestCtx::W; \
    [[maybe_unused]] constexpr uint32_t H = VkSelfTestCtx::H; \
    [[maybe_unused]] constexpr uint64_t kRtVa = VkSelfTestCtx::kRtVa; \
    [[maybe_unused]] constexpr uint64_t kOccVisVa = VkSelfTestCtx::kOccVisVa; \
    [[maybe_unused]] constexpr uint64_t kOccCulledVa = VkSelfTestCtx::kOccCulledVa; \
    [[maybe_unused]] auto translate_va = &VkSelfTestCtx::TranslateVa; \
    [[maybe_unused]] auto translate_span = &VkSelfTestCtx::TranslateSpan; \
    [[maybe_unused]] auto translate_span_ts = &VkSelfTestCtx::TranslateSpanTs; \
    [[maybe_unused]] auto hdr = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t { \
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu); \
    }; \
    [[maybe_unused]] auto hdr_ni = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t { \
        return (3u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu); \
    }; \
    [[maybe_unused]] auto f32u = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }; \
    [[maybe_unused]] auto unpack_rgb = [&](uint32_t px, uint8_t& r, uint8_t& g, uint8_t& b) { \
        const bool bgra = (rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_UNORM || \
                           rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_SRGB); \
        const uint8_t c0 = static_cast<uint8_t>(px & 0xFFu); \
        const uint8_t c1 = static_cast<uint8_t>((px >> 8) & 0xFFu); \
        const uint8_t c2 = static_cast<uint8_t>((px >> 16) & 0xFFu); \
        r = bgra ? c2 : c0; \
        g = c1; \
        b = bgra ? c0 : c2; \
    }

bool WritePng(const char* path, const uint32_t* px, uint32_t w, uint32_t h, VkFormat fmt);
PixelDiffStats ComputePixelDiffStats(const uint32_t* a, VkFormat afmt, const uint32_t* b, VkFormat bfmt, size_t n);
SeqFlickerStats ComputeSeqFlickerStats(const std::vector<std::vector<uint32_t>>& frames, VkFormat fmt);
std::string SeqFramePngPath(const char* base_png, size_t frame_idx);
bool ReplayFromStage1(const gpu::MframeStage1Data& s1, gpu::GmmuTable& gmmu, uint8_t* fastmem,
                      size_t arena_size, gpu::ParallelRecorder& rec, uint32_t ubo_slot,
                      gpu::MframeData& mf, gpu::Stage1FrontEnd* fe, bool restore_snap,
                      bool profile = false);
void SeedReadOnlySsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
                                      const gpu::GmmuTable& gmmu,
                                      const std::vector<gpu::MframeData::SsboPatch>& patches);
void SeedCpuPatchSsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
                                      const gpu::GmmuTable& gmmu,
                                      const std::vector<gpu::MframeData::SsboPatch>& patches);
bool ApplySequenceInputs(gpu::ParallelRecorder& rec, const gpu::MframeData& frame,
                         size_t ordinal, const uint8_t* fastmem,
                         gpu::ParallelRecorder::TranslateSpanWorkerFn translate, void* user);
int RunMseqReplay(const char* mseq_path, const char* out_png, bool pass_dump, bool expect_nonblack,
                  bool expect_reference, bool from_stage1, bool subgroup_hmma,
                  bool profile, const std::vector<uint64_t>& reject_vas, bool verify_resources,
                  size_t live_passes, double live_mae_limit);
int TestFenceResults();
int RunStage1SelfTest();
bool TestEarlyPipelineBuilds(gpu::ParallelRecorder& rec, bool cache_control);
int RunVkMultiFrameSelfTest(bool force_sw, uint32_t serial_ns_limit);
void RunVkSelfTestPart2(VkSelfTestCtx& ctx);
void RunVkSelfTestPart3(VkSelfTestCtx& ctx);
int RunSingleFrameReplay(const ReplayCliOpts& opts);

} // namespace mariachii::replay_detail

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder_upload.h"

namespace mariachii::gpu {

// The resolver owns the TIC words, destination and direct-mapped cache.
// Only a promotion candidate borrows them, synchronously, for one binding.
struct ParallelRecorder::ResolveSurface {
    struct TicFrameSlot {
        uint64_t pool_va;
        uint32_t tic_idx;
        uint32_t epoch;
        const CachedTexture* tex;
    };

    const std::vector<PassBatch>& passes;
    std::vector<ComputeDispatchPacket>* computes;
    uint64_t cur_rt_frame;
    bool& cb_open;
    TicFrameSlot (&s_tic_cache)[4096];
    uint32_t& s_frame_cache_epoch;

    uint64_t tic_pool_key;
    DrawBoundSlot& out_slot;
    uint32_t tic_key;
    uint32_t tslot;
    const uint32_t (&tic)[8];
    uint32_t tic_fmt;
    uint64_t tex_gva;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t tex_type;
    bool srgb;
    uint32_t swizzle_bits;
};

// One ResolveDrawTextures call on the renderer thread. Workers only see the
// existing job payloads. The guest callbacks and cache views never escape.
struct ParallelRecorder::ResolveFrameState {
    struct Guest {
        const uint8_t* fastmem_base;
        TranslateVaFn translate_va;
        void* user;
        TranslateSpanFn translate_span;

        uint64_t TranslateValid(uint64_t gva) const {
            if (gva < 0x100000ull) return 0ull;
            const uint64_t cva = translate_va(gva, user);
            return (cva >= 0x100000ull && cva < 0x4000000000ull) ? cva : 0ull;
        }
    } guest;
    struct Packets {
        std::vector<PassBatch>& passes;
        const std::vector<DrawPacket>& draws;
        std::vector<DrawResources>& draw_res;
        std::vector<ComputeDispatchPacket>* computes;
    } packets;

    struct TscFrameSlot {
        uint64_t pool_va;
        uint32_t tsc_idx;
        uint32_t epoch;
        uint64_t sampler;
    };
    struct SsboFrameSlot {
        uint64_t gva;
        uint64_t hva;
        uint32_t want_sz;
        uint32_t hsz;
        uint32_t epoch;
        uint32_t pool_epoch;
        uint32_t gw_add_epoch;
        uint8_t is_written;
        uint8_t probed;
        uint8_t clamped_ro;
    };
    struct Bindings {
        ResolveSurface::TicFrameSlot (&tic)[4096];
        TscFrameSlot (&tsc)[1024];
        SsboFrameSlot (&ssbo)[1024];
        uint32_t& epoch;
    } bindings;

    bool& cb_open;
    TranslateSpanWorkerFn translate_span_ts;
    const std::vector<GpuCopyPacket>* gpu_copies;
    const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals;
    void (*publish_geometry)(void*);
    ConstantPlan* constants;
    const std::vector<OcclusionQueryOp>* occ_queries;
    size_t n;
    uint64_t cur_rt_frame;
    uint32_t cur_frame32;
    bool constants_ready;
    bool has_computes;
    bool overlap_const_with_compute;
    bool prof_tex;

    // Snapshot decisions shared by the worker join and the serial fallback.
    bool parallel_def_cb = false;
    bool used_parallel_tex = false;
    bool early_bindings = true;
    uint32_t pre_draw_gw_add_epoch = 0;
    uint64_t gw_gen_pre_par = 0;

    size_t moved = 0;
    bool need_serial_vb_ib_alias = false;

    struct Measurements {
        uint64_t t_reloc_xfb{};
        uint64_t t_reloc_ssbo{};
        uint64_t t_reloc{};
        uint64_t t_indirect{};
        uint64_t t_fill{};
        uint64_t t_prep_real_end{};
        uint64_t t_tex0{};
        uint64_t t_rt_reap{};
        uint64_t t_rt_alloc{};
        uint64_t t_rt_dep{};
        uint64_t t_evicted{};
        uint64_t const_join_ns{};
        uint64_t t_tex_rt{};
        uint64_t t_tex_cb_col{};
        uint64_t t_tex_cbuf{};
        uint64_t compute_verify_ns{};
        uint64_t t_tex_comp{};
        uint64_t t_after_cjoin{};
        uint64_t upload_compile_ns{};
        uint64_t t_after_mcd{};
        uint64_t t_after_psync_only{};
        uint64_t t_tex_psync{};
        uint64_t pub_geom_ns{};
        uint64_t wr_chk_ns{};
        uint64_t t_tex_par{};
        size_t prof_ro_cnt{};
        size_t prof_vtx_n{};
        uint64_t prof_vtx_bytes{};
        uint32_t prof_lrg_cnt{};
        uint32_t prof_ro_lt4k{};
        uint32_t serial_draws{};
        uint32_t view_draws{};
        uint32_t view_requests{};
        uint32_t view_fallbacks{};
        uint64_t t_tex_ser{};
    } stats{};

    static void NormalizeRtDim(uint32_t& w, uint32_t& h) {
        if (w == 0u) w = kRtWidth;
        if (h == 0u) h = kRtHeight;
        if (w > kMaxRtDimW) w = kMaxRtDimW;
        if (h > kMaxRtDimH) h = kMaxRtDimH;
    }
};

} // namespace mariachii::gpu

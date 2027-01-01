// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/spirv_cache.h"

#include "platform/ps5/log.h"
#include "shader/descriptor_plan.h"
#include "shader/native/encoding.h"
#include "shader/pending_records.h"
#include "shader/spirv_prewarm.h"

#ifndef MARIACHII_HOST_BUILD
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
extern "C" int scePthreadSetprio(pthread_t, int);
extern "C" int scePthreadSetaffinity(pthread_t, uint64_t);
#endif

#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <new>
#include <pthread.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mariachii::shader::native_cache {
namespace {

constexpr uint32_t kCacheKeySchemaVersion = 3u;
constexpr uint32_t kZstdMagic = 0xFD2FB528u;
constexpr uint64_t kMaxCacheRecordBytes = 64ull * 1024ull * 1024ull;
constexpr off_t kSpirvDiskCapBytes = 2048ll * 1024ll * 1024ll;
constexpr uint32_t kConstantFootprintFull = 65536u;

// Bitflags stored inside serialized disk cache records (v6 format).
constexpr uint8_t kGfxSplitDescriptorSets = 4u;
constexpr uint8_t kBoundedGraphicsFootprint = 8u;
constexpr uint8_t kHasDescriptorArrayStride = 16u;
constexpr uint8_t kHasTextureTypes = 32u;
constexpr uint8_t kHasImageReadWrite = 64u;
constexpr uint8_t kHasTessStages = 128u;
constexpr uint8_t kMeshSplitDescriptorSets = 128u;

class PrioMutex {
public:
    PrioMutex() {
        pthread_mutexattr_t attr;
        if (pthread_mutexattr_init(&attr) == 0) {
#if defined(PTHREAD_PRIO_INHERIT)
            (void)pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
#endif
            if (pthread_mutex_init(&mtx_, &attr) != 0) {
                pthread_mutex_init(&mtx_, nullptr);
            }
            pthread_mutexattr_destroy(&attr);
        } else {
            pthread_mutex_init(&mtx_, nullptr);
        }
    }
    ~PrioMutex() { pthread_mutex_destroy(&mtx_); }
    PrioMutex(const PrioMutex&) = delete;
    PrioMutex& operator=(const PrioMutex&) = delete;

    void Lock() { pthread_mutex_lock(&mtx_); }
    void Unlock() { pthread_mutex_unlock(&mtx_); }

private:
    pthread_mutex_t mtx_{};
};

class MutexGuard {
public:
    explicit MutexGuard(PrioMutex& m) : m_(m) { m_.Lock(); }
    ~MutexGuard() { m_.Unlock(); }
    MutexGuard(const MutexGuard&) = delete;
    MutexGuard& operator=(const MutexGuard&) = delete;

private:
    PrioMutex& m_;
};

PrioMutex g_profile_mtx;
HostShaderProfileState g_host_profile{};
HostFloatControls g_host_fc{};

struct TelemetryCounters {
    std::atomic<uint64_t> gfx_sass_compiles{0};
    std::atomic<uint64_t> gfx_sass_ns{0};
    std::atomic<uint64_t> vs_stage_hits{0};
    std::atomic<uint64_t> fs_stage_hits{0};
    std::atomic<uint64_t> cs_sass_compiles{0};
    std::atomic<uint64_t> cs_sass_ns{0};
    std::atomic<uint64_t> mesh_sass_compiles{0};
    std::atomic<uint64_t> mesh_sass_ns{0};
    std::atomic<uint64_t> disk_hits{0};
    std::atomic<uint64_t> disk_misses{0};
};
TelemetryCounters g_telemetry{};

uint64_t ChecksumPayload(const uint8_t* data, size_t len) noexcept {
    Hash128 h{};
    h.MixBytes(data, len);
    return h.k0 ^ h.k1;
}

uint32_t PackFloatControlsBits(const HostFloatControls& fc) noexcept {
    return (fc.separate_denorm ? (1u << 0) : 0u) |
           (fc.separate_rounding ? (1u << 1) : 0u) |
           (fc.fp16_shared_with_fp64 ? (1u << 2) : 0u) |
           (fc.fp16_independent_of_fp32 ? (1u << 3) : 0u) |
           (fc.fp16_denorm_preserve ? (1u << 4) : 0u) |
           (fc.fp32_denorm_preserve ? (1u << 5) : 0u) |
           (fc.fp64_denorm_preserve ? (1u << 6) : 0u) |
           (fc.fp16_denorm_flush ? (1u << 7) : 0u) |
           (fc.fp32_denorm_flush ? (1u << 8) : 0u) |
           (fc.fp16_rounding_rte ? (1u << 9) : 0u) |
           (fc.fp64_rounding_rte ? (1u << 10) : 0u) |
           (fc.fp16_signed_zero_nan_preserve ? (1u << 11) : 0u) |
           (fc.fp32_signed_zero_nan_preserve ? (1u << 12) : 0u) |
           (fc.fp64_signed_zero_nan_preserve ? (1u << 13) : 0u);
}

void MixHostState(Hash128& kh) {
    const HostShaderProfileState prof = GetHostShaderProfile();
    const HostFloatControls fc = GetHostFloatControls();
    kh.MixPod(prof.max_subgroup_size);
    kh.MixPod(static_cast<uint8_t>(prof.is_radv ? 1u : 0u));
    kh.MixPod(prof.sg32_stages);
    const uint8_t prof_flags =
        (prof.coop_hmma_16x8x16 ? 1u : 0u) |
        (prof.coop_hmma_16x16x16 ? 2u : 0u) |
        (prof.maximal_reconvergence ? 4u : 0u);
    kh.MixPod(prof_flags);
    kh.MixPod(prof.max_compute_shared_memory_size);
    kh.MixPod(PackFloatControlsBits(fc));
}

void MixAbi(Hash128& kh, const ShaderAbi& abi) noexcept {
    kh.MixPod(abi.revision);
    kh.MixPod(abi.render_area_offset);
    kh.MixPod(abi.tic_slots);
    kh.MixPod(abi.tsc_slots);
    kh.MixPod(abi.heap_set);
    kh.MixPod(abi.cbuf_banks);
    const uint8_t flags = (abi.dynamic_vertex_input ? 1u : 0u) |
                          (abi.dynamic_blend ? 2u : 0u);
    kh.MixPod(flags);
}

void MixCommonEnv(Hash128& kh, const ShaderEnvContext* env_ctx) {
    const ShaderEnvContext def{};
    const ShaderEnvContext& e = env_ctx ? *env_ctx : def;
    MixAbi(kh, e.abi);
    const uint32_t bool_flags =
        (e.depth_zero_to_one ? (1u << 0) : 0u) |
        (e.y_negate ? (1u << 1) : 0u) |
        (e.viewport_scale_offset_enabled ? (1u << 2) : 0u) |
        (e.has_vtx_attribs ? (1u << 3) : 0u) |
        (e.has_hle_draw_params ? (1u << 4) : 0u) |
        (e.is_proprietary_driver ? (1u << 5) : 0u) |
        (e.has_tex_cb_slot ? (1u << 6) : 0u) |
        (e.f2i_nan_indefinite ? (1u << 7) : 0u) |
        (e.is_maxwell_sass ? (1u << 8) : 0u) |
        (e.split_descriptor_sets ? (1u << 9) : 0u) |
        (e.has_xfb ? (1u << 10) : 0u) |
        (e.xfb_raster_discard ? (1u << 11) : 0u);
    kh.MixPod(bool_flags);
    if (e.has_tex_cb_slot) kh.MixPod(e.tex_cb_slot);
    kh.MixPod(uint32_t{0x52453131u}); // ExitArms + PerVertexKHR + Gfx BDA span + SURED R64ui
}

bool SpirvUsesDescriptorSet2(const std::vector<uint32_t>& spv) {
    if (spv.size() < 6u || spv[0] != 0x07230203u) return false;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size() || op == 54u /*OpFunction*/) break;
        if (op == 71u /*OpDecorate*/ && wc >= 4u &&
            spv[i + 2u] == 34u /*DescriptorSet*/ && spv[i + 3u] == 2u) {
            return true;
        }
        i += wc;
    }
    return false;
}

bool SpirvUses2dArrayImage(const std::vector<uint32_t>& spv) {
    if (spv.size() < 6u || spv[0] != 0x07230203u) return false;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size() || op == 54u) break;
        if (op == 25u /*OpTypeImage*/ && wc >= 9u &&
            spv[i + 3u] == 1u /*Dim2D*/ && spv[i + 5u] == 1u /*Arrayed*/) {
            return true;
        }
        i += wc;
    }
    return false;
}

uint32_t EvalReadCbufValue(const ShaderEnvContext* env_ctx, uint32_t st_idx,
                           uint32_t cbuf_index, uint32_t cbuf_offset) {
    if (env_ctx && st_idx < 5u && cbuf_index < 18u) {
        const uint8_t* p = env_ctx->cbuf_ptrs[st_idx][cbuf_index];
        const uint32_t sz = env_ctx->cbuf_sizes[st_idx][cbuf_index];
        if (p != nullptr && cbuf_offset <= sz && 4u <= sz - cbuf_offset) {
            uint32_t v = 0;
            std::memcpy(&v, p + cbuf_offset, 4u);
            return v;
        }
    }
    return 0u;
}

uint64_t MakeSsboProbeKey(uint32_t cbuf_index, uint32_t cbuf_offset, uint32_t indirect) {
    if (indirect != 0xFFFFFFFFu) {
        return (1ull << 63) | (static_cast<uint64_t>(indirect & 0x3FFFFFu) << 40) |
               (static_cast<uint64_t>(cbuf_index & 0xFFu) << 32) | cbuf_offset;
    }
    return (static_cast<uint64_t>(cbuf_index & 0xFFu) << 32) | cbuf_offset;
}

bool HasKeepSsboKey(const ShaderEnvContext* env_ctx, uint64_t key) {
    if (!env_ctx || !env_ctx->keep_ssbo_keys || env_ctx->keep_ssbo_count == 0u) return false;
    for (uint32_t i = 0; i < env_ctx->keep_ssbo_count; ++i) {
        if (env_ctx->keep_ssbo_keys[i] == key) return true;
    }
    return false;
}

bool EvalIsCbufSsbo(const ShaderEnvContext* env_ctx, uint32_t st_idx, bool is_compute,
                    uint32_t cbuf_index, uint32_t cbuf_offset) {
    if (is_compute && HasKeepSsboKey(env_ctx, MakeSsboProbeKey(cbuf_index, cbuf_offset, 0xFFFFFFFFu))) {
        return true;
    }
    if (!env_ctx || !env_ctx->translate_va || st_idx >= 5u || cbuf_index >= 18u) return true;
    if (env_ctx->cbuf_ptrs[st_idx][cbuf_index] == nullptr ||
        cbuf_offset + 8u > env_ctx->cbuf_sizes[st_idx][cbuf_index]) {
        return !is_compute;
    }
    const uint64_t addr = uint64_t{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset)} |
                          (uint64_t{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset + 4u)} << 32);
    if (addr == 0ull) return !is_compute;
    if (addr < 0x100000ull || (addr >> 40) != 0ull) return false;
    const uint64_t cpu = env_ctx->translate_va(addr, env_ctx->translate_user);
    return cpu >= 0x100000ull && cpu < 0x4000000000ull;
}

bool EvalIsCbufIndirectSsbo(const ShaderEnvContext* env_ctx, uint32_t st_idx, bool is_compute,
                            uint32_t cbuf_index, uint32_t cbuf_offset, uint32_t indirect) {
    if (is_compute && HasKeepSsboKey(env_ctx, MakeSsboProbeKey(cbuf_index, cbuf_offset, indirect))) {
        return true;
    }
    if (!env_ctx || !env_ctx->translate_va || !env_ctx->fastmem_base || st_idx >= 5u || cbuf_index >= 18u) {
        return true;
    }
    if (env_ctx->cbuf_ptrs[st_idx][cbuf_index] == nullptr ||
        cbuf_offset + 8u > env_ctx->cbuf_sizes[st_idx][cbuf_index]) {
        return !is_compute;
    }
    const uint64_t holder = uint64_t{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset)} |
                            (uint64_t{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset + 4u)} << 32);
    if (holder == 0ull) return !is_compute;
    if (holder < 0x100000ull || (holder >> 40) != 0ull) return false;
    const uint64_t h_cpu = env_ctx->translate_va(holder + indirect, env_ctx->translate_user);
    if (h_cpu < 0x100000ull || h_cpu + 8u > 0x4000000000ull) return false;
    uint64_t addr = 0;
    std::memcpy(&addr, env_ctx->fastmem_base + h_cpu, 8u);
    if (addr == 0ull) return !is_compute;
    if (addr < 0x100000ull || (addr >> 40) != 0ull) return false;
    const uint64_t a_cpu = env_ctx->translate_va(addr, env_ctx->translate_user);
    return a_cpu >= 0x100000ull && a_cpu < 0x4000000000ull;
}

bool ReadTicEntry(const ShaderEnvContext* env_ctx, uint32_t raw_handle,
                  uint32_t* out0, uint32_t* out4, uint32_t* out5,
                  uint32_t* out2 = nullptr, uint32_t* out7 = nullptr) {
    if (!env_ctx) return false;
    const uint32_t tic_idx = raw_handle & 0xFFFFFu;
    if (tic_idx == 0u) return false;
    const uint8_t* entry = nullptr;
    if (env_ctx->tic_pool_gpu_va != 0ull && env_ctx->translate_va != nullptr &&
        env_ctx->fastmem_base != nullptr) {
        const uint64_t entry_gva = env_ctx->tic_pool_gpu_va + static_cast<uint64_t>(tic_idx) * 32ull;
        if (entry_gva < env_ctx->tic_pool_gpu_va) return false;
        const uint64_t entry_cpu = env_ctx->translate_va(entry_gva, env_ctx->translate_user);
        if (entry_cpu < 0x100000ull || entry_cpu + 32ull > 0x4000000000ull) return false;
        entry = env_ctx->fastmem_base + entry_cpu;
    } else if (env_ctx->tic_pool_ptr != nullptr && tic_idx < 65536u) {
        entry = env_ctx->tic_pool_ptr + static_cast<size_t>(tic_idx) * 32u;
    } else {
        return false;
    }
    if (out0) std::memcpy(out0, entry, 4u);
    if (out2) std::memcpy(out2, entry + 8u, 4u);
    if (out4) std::memcpy(out4, entry + 16u, 4u);
    if (out5) std::memcpy(out5, entry + 20u, 4u);
    if (out7) std::memcpy(out7, entry + 28u, 4u);
    return true;
}

uint32_t EvalReadTextureType(const ShaderEnvContext* env_ctx, uint32_t raw_handle) {
    uint32_t tic2 = 0;
    uint32_t tic4 = 0;
    uint32_t tic5 = 0;
    uint32_t tic7 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, nullptr, &tic4, &tic5, &tic2, &tic7)) {
        const bool normalized = (tic5 >> 31) != 0u;
        const uint32_t kind = (tic4 >> 23) & 0xFu;
        // Returns canonical type tag (0=1D, 1=Array1D, 2=2D, 3=Array2D, 4=3D, 5=Cube, 6=ArrayCube, 7=Buffer, 8=2DRect)
        // plus unnormalized (tic2[23:21]) and MSAA (tic7[11:8]) sensitivity flags.
        uint32_t base = 2u;
        switch (kind) {
        case 0u: base = 0u; break;
        case 1u:
        case 7u: base = normalized ? 2u : 8u; break;
        case 2u: base = 4u; break;
        case 3u: base = 5u; break;
        case 4u: base = 1u; break;
        case 5u: base = 3u; break;
        case 6u: base = 7u; break;
        case 8u: base = 6u; break;
        default: break;
        }
        const uint32_t unnorm_bits = (((tic2 >> 21) & 7u) != 0u) ? (1u << 8) : 0u;
        const uint32_t msaa_bit = (((tic7 >> 8) & 0xFu) != 0u) ? (1u << 9) : 0u;
        return (1u << 10) | base | unnorm_bits | msaa_bit;
    }
    return 2u;
}

uint32_t EvalReadTextureFormatTag(const ShaderEnvContext* env_ctx, uint32_t raw_handle) {
    uint32_t tic0 = 0;
    uint32_t tic4 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, &tic0, &tic4, nullptr)) {
        // Bit 20 marks a valid TIC entry; bits 0..18 carry format/component types; bit 19 is sRGB.
        return (1u << 20) | (tic0 & 0x7FFFFu) | (((tic4 >> 22) & 1u) << 19);
    }
    return 0u;
}

bool EvalIsTexturePixelFormatInteger(const ShaderEnvContext* env_ctx, uint32_t raw_handle) {
    uint32_t tic0 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, &tic0, nullptr, nullptr)) {
        uint32_t comp = (tic0 >> 7) & 7u;
        for (uint32_t ch = 0u; ch < 4u; ++ch) {
            const uint32_t src = (tic0 >> (19u + ch * 3u)) & 7u;
            if (src >= 2u && src <= 5u) {
                comp = (tic0 >> (7u + (src - 2u) * 3u)) & 7u;
                break;
            }
        }
        return comp == 3u || comp == 4u;
    }
    return false;
}

// Mirrors shader/native/images.cpp & maxwell.cpp BufferScalar() component lookup:
// returns 3 (S32), 4 (U32), or 0 (F32).
uint32_t EvalReadBufferScalarComp(const ShaderEnvContext* env_ctx, uint32_t st_idx,
                                  uint32_t bank, uint32_t offset) {
    if (!env_ctx || st_idx >= 5u || bank >= 18u || !env_ctx->cbuf_ptrs[st_idx][bank] ||
        offset + 4u > env_ctx->cbuf_sizes[st_idx][bank]) {
        return 0u;
    }
    uint32_t handle = 0u;
    std::memcpy(&handle, env_ctx->cbuf_ptrs[st_idx][bank] + offset, 4u);
    uint32_t format = 0u;
    if (!ReadTicEntry(env_ctx, handle, &format, nullptr, nullptr)) return 0u;
    const uint32_t comp = (format >> 7) & 7u;
    return (comp == 3u || comp == 4u) ? comp : 0u;
}

void PopulateSsboProbeMetadata(const std::vector<CachedEnvProbe>& probes, Switch2SpirvOutput& out) {
    out.unbound_ssbo_slots.clear();
    out.mapped_ssbo_slots.clear();
    out.mapped_ssbo_keys.clear();
    for (const auto& p : probes) {
        if (p.kind != 1u && p.kind != 2u) continue;
        const uint32_t ind = (p.kind == 2u) ? p.arg2 : 0xFFFFFFFFu;
        if (p.result == 0u) {
            out.unbound_ssbo_slots.push_back({p.cbuf_idx, p.arg1, ind});
        } else {
            out.mapped_ssbo_slots.push_back({p.cbuf_idx, p.arg1, ind});
            out.mapped_ssbo_keys.push_back(MakeSsboProbeKey(p.cbuf_idx, p.arg1, ind));
        }
    }
    if (out.mapped_ssbo_slots.empty() && out.unbound_ssbo_slots.empty()) {
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.indirect_offset == 0xFFFFFFFFu && b.cbuf_index != kFixedGpuVaCbufIndex) {
                out.mapped_ssbo_slots.push_back({static_cast<uint16_t>(b.cbuf_index), b.cbuf_offset, b.indirect_offset});
                out.mapped_ssbo_keys.push_back((static_cast<uint64_t>(b.cbuf_index) << 32) | b.cbuf_offset);
            }
        }
    }
}

void ApplyProbeCbufFootprints(const std::vector<CachedEnvProbe>& probes, Switch2GraphicsSpirvPair& pair) {
    for (const auto& pr : probes) {
        if ((pr.kind == 0u || pr.kind == 6u || pr.kind == 7u || pr.kind == 8u || pr.kind == 9u) &&
            pr.cbuf_idx < 18u) {
            const uint32_t need = pr.arg1 + 4u;
            const uint32_t bit = 1u << pr.cbuf_idx;
            if (pr.st_idx == 0u) {
                pair.vs_cbuf_mask |= bit;
                if (need > pair.vs_cbuf_sizes[pr.cbuf_idx]) pair.vs_cbuf_sizes[pr.cbuf_idx] = need;
            } else if (pr.st_idx == 1u) {
                pair.fs_cbuf_mask |= bit;
                if (need > pair.fs_cbuf_sizes[pr.cbuf_idx]) pair.fs_cbuf_sizes[pr.cbuf_idx] = need;
            } else if (pr.st_idx == 2u) {
                pair.gs_cbuf_mask |= bit;
                if (need > pair.gs_cbuf_sizes[pr.cbuf_idx]) pair.gs_cbuf_sizes[pr.cbuf_idx] = need;
            } else if (pr.st_idx == 3u) {
                pair.tcs_cbuf_mask |= bit;
                if (need > pair.tcs_cbuf_sizes[pr.cbuf_idx]) pair.tcs_cbuf_sizes[pr.cbuf_idx] = need;
            } else if (pr.st_idx == 4u) {
                pair.tes_cbuf_mask |= bit;
                if (need > pair.tes_cbuf_sizes[pr.cbuf_idx]) pair.tes_cbuf_sizes[pr.cbuf_idx] = need;
            }
        }
    }
}

ProgramView MapProgramView(const uint8_t* memory, uint64_t cpu, uint64_t gpu, ProgramStage stage,
                           const ShaderEnvContext* env) {
    if (!memory || cpu < 0x100000ull || cpu >= 0x4000000000ull) return {};
    const bool is_maxwell = env && env->is_maxwell_sass;
    const size_t bytes = std::min<size_t>(1u << 20, 0x4000000000ull - cpu);
    return {memory + cpu, bytes, gpu, is_maxwell ? ProgramIsa::Maxwell : ProgramIsa::Sm86, stage};
}

size_t MeasureSm86Bytes(const ProgramView& view,
                        bool (*readable)(size_t offset, size_t size, void* user),
                        void* user) {
    const size_t header = view.HeaderSize();
    if (header && readable && !readable(0u, header, user)) return 0u;
    const native::Fetch fetch(view, readable, user);
    const uint32_t max_bytes =
        static_cast<uint32_t>(std::min<size_t>(view.size - header, size_t{1u << 20}) & ~size_t{15});
    uint32_t limit = 0u;
    bool indexed = false;
    for (uint32_t pc = 0u; pc < max_bytes; pc += 16u) {
        native::Instruction ins{};
        if (!fetch.Get(header + pc, ins)) return 0u;
        const uint32_t op = ins.Opcode();
        const bool is_bra_u = (op == 0x547u);
        const bool is_bra = (op == 0x947u || is_bra_u);
        const bool branch_always = is_bra_u
                                       ? (ins.Guard() == 7u && ins.U<24, 4>() == 7u)
                                       : ins.BranchAlways();
        if ((op == 0x94du || op == 0x950u) && !indexed && branch_always && pc >= limit) {
            return header + pc + 16u;
        }
        if (op == 0x944u || op == 0x945u) {
            const uint32_t dst = pc + 16u + (ins.words[1] & ~3u);
            if ((dst & 15u) != 0u || dst >= max_bytes || dst <= pc) return 0u;
            limit = std::max(limit, dst);
            continue;
        }
        if (op == 0x949u || op == 0x958u) {
            indexed = true;
            continue;
        }
        if (is_bra) {
            if (op == 0x947u && ins.U<64, 18>() != (ins.Bit<63>() ? 0x3FFFFu : 0u)) return 0u;
            const uint32_t next = pc + 16u + (ins.words[1] & ~3u);
            if (next == pc && op == 0x947u && branch_always && pc > limit) {
                return header + pc + 16u;
            }
            if ((next & 15u) != 0u || next >= max_bytes || next == pc) return 0u;
            if (next > pc) {
                limit = std::max(limit, next);
                continue;
            }
            if (branch_always && pc >= limit) {
                return header + pc + 16u;
            }
        }
    }
    return 0u;
}

size_t MeasureMaxwellBytes(const ProgramView& view,
                           bool (*readable)(size_t offset, size_t size, void* user),
                           void* user) {
    const size_t header = view.HeaderSize();
    if (header && readable && !readable(0u, header, user)) return 0u;
    const uint32_t code_limit =
        static_cast<uint32_t>(std::min<size_t>(view.size - header, size_t{1u << 20}));
    if (code_limit < 16u) return 0u;

    auto align_pc = [](uint32_t p) -> uint32_t { return (p & 31u) == 0u ? p + 8u : p; };
    auto step_pc = [](uint32_t p) -> uint32_t { return ((p + 8u) & 31u) == 0u ? p + 16u : p + 8u; };
    auto read_u64 = [&](uint32_t off, uint64_t* out_v) -> bool {
        const size_t abs_off = header + off;
        if (!view.Contains(abs_off, sizeof(uint64_t))) return false;
        if (readable && !readable(abs_off, sizeof(uint64_t), user)) return false;
        std::memcpy(out_v, view.bytes + abs_off, sizeof(uint64_t));
        return true;
    };

    std::vector<uint32_t> work;
    work.reserve(64);
    work.push_back(8u);
    std::vector<uint8_t> visited((code_limit / 8u) + 1u, 0u);
    uint32_t max_pc = 8u;

    while (!work.empty()) {
        uint32_t cur_pc = align_pc(work.back());
        work.pop_back();
        if (cur_pc + 8u > code_limit) return 0u;
        const uint32_t slot = cur_pc >> 3;
        if (visited[slot]) continue;
        visited[slot] = 1u;
        max_pc = std::max(max_pc, cur_pc);

        uint64_t raw = 0;
        if (!read_u64(cur_pc, &raw)) return 0u;
        const uint32_t op12 = static_cast<uint32_t>(raw >> 52);
        const uint32_t guard = static_cast<uint32_t>((raw >> 16) & 0xFu);
        const uint32_t flow_test = static_cast<uint32_t>(raw & 0x1Fu);
        const bool always = (guard == 7u && flow_test == 15u);
        const bool never = (guard == 15u || flow_test == 0u);
        const uint32_t next_pc = step_pc(cur_pc);

        auto rel_target = [&]() -> uint32_t {
            const uint32_t u = static_cast<uint32_t>((raw >> 20) & 0xFFFFFFu);
            const int32_t rel = static_cast<int32_t>(u << 8) >> 8;
            return align_pc(static_cast<uint32_t>(static_cast<int32_t>(cur_pc + 8u) + rel));
        };
        auto abs_target = [&]() -> uint32_t {
            return align_pc(static_cast<uint32_t>((raw >> 20) & 0xFFFFFFFFu));
        };

        switch (op12) {
        case 0xE29u: // SSY
        case 0xE2Au: // PBK
        case 0xE2Bu: // PCNT
        case 0xE23u: // PEXIT
        case 0xE28u: // PLONGJMP
        case 0xE27u: // PRET
            work.push_back(rel_target());
            work.push_back(next_pc);
            break;
        case 0xE24u: // BRA
        case 0xE21u: // JMP
            if (((raw >> 5) & 1u) != 0u) return 0u;
            if (never) {
                work.push_back(next_pc);
            } else {
                work.push_back(op12 == 0xE21u ? abs_target() : rel_target());
                if (!always) work.push_back(next_pc);
            }
            break;
        case 0xE26u: // CAL
        case 0xE22u: // JCAL
            work.push_back(op12 == 0xE22u ? abs_target() : rel_target());
            work.push_back(next_pc);
            break;
        case 0xE30u: // EXIT
        case 0xE31u: // LONGJMP
        case 0xE32u: // RET
        case 0xE34u: // BRK
        case 0xE35u: // CONT
            // KIL (0xE33), SAM (0xE37), and RAM (0xE38) always fall through in MaxwellTranslator.
            if (!always) work.push_back(next_pc);
            break;
        case 0xE25u: // BRX
        case 0xE20u: // JMX
            return 0u;
        default:
            work.push_back(next_pc);
            break;
        }
    }
    const uint32_t end_pc = step_pc(max_pc);
    return header + std::min(end_pc, code_limit);
}

void WriteRaw(std::vector<uint8_t>& buf, const void* p, size_t n) {
    if (n == 0u) return;
    const size_t pos = buf.size();
    buf.resize(pos + n);
    std::memcpy(buf.data() + pos, p, n);
}

template <typename T>
void WritePod(std::vector<uint8_t>& buf, const T& v) {
    WriteRaw(buf, &v, sizeof(T));
}

template <typename T>
void WriteVec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
    const uint32_t cnt = static_cast<uint32_t>(v.size());
    WritePod(buf, cnt);
    if (cnt > 0u) WriteRaw(buf, v.data(), static_cast<size_t>(cnt) * sizeof(T));
}

struct Reader {
    const uint8_t* p = nullptr;
    size_t rem = 0u;

    bool ReadRaw(void* dst, size_t n) {
        if (n > rem) return false;
        if (n > 0u) std::memcpy(dst, p, n);
        p += n;
        rem -= n;
        return true;
    }
    template <typename T>
    bool ReadPod(T& v) {
        return ReadRaw(&v, sizeof(T));
    }
    template <typename T>
    bool ReadVec(std::vector<T>& v, uint32_t max_cnt = 16u << 20) {
        uint32_t cnt = 0u;
        if (!ReadPod(cnt) || cnt > max_cnt) return false;
        if (static_cast<size_t>(cnt) * sizeof(T) > rem) return false;
        v.resize(cnt);
        return cnt == 0u || ReadRaw(v.data(), static_cast<size_t>(cnt) * sizeof(T));
    }
};

void MkdirParents(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1u) {
            (void)::mkdir(cur.c_str(), 0777);
        }
    }
    (void)::mkdir(path.c_str(), 0777);
}

void MixEnvForGraphics(Hash128& kh, const ShaderEnvContext& env,
                       bool has_tess, bool has_gs, bool has_fs) {
    const uint8_t stage_bits = (has_gs ? 1u : 0u) | (has_fs ? 2u : 0u) | (has_tess ? 4u : 0u);
    kh.MixPod(stage_bits);
    if (env.topology == 0u) {
        uint32_t ps_bits = 0u;
        std::memcpy(&ps_bits, &env.point_size, sizeof(ps_bits));
        kh.MixPod(ps_bits);
    }
    kh.MixPod(env.topology);
    if (env.has_hle_draw_params) {
        kh.MixPod(env.hle_cb_bank);
        kh.MixPod(env.hle_bv_off);
        kh.MixPod(env.hle_bi_off);
    }
    if (env.has_vtx_attribs) {
        if (env.is_maxwell_sass) {
            kh.MixBytes(env.vtx_attrib_regs, sizeof(env.vtx_attrib_regs));
        } else {
            uint8_t vtypes[32]{};
            for (uint32_t a = 0; a < 32u; ++a) {
                vtypes[a] = static_cast<uint8_t>(((env.vtx_attrib_regs[a] >> 27) & 7u) |
                                                 ((env.vtx_attrib_regs[a] & 0x40u) >> 3));
            }
            kh.MixBytes(vtypes, sizeof(vtypes));
        }
    }
    if (env.has_xfb) {
        kh.MixPod(uint32_t{0x58464232u});
        kh.MixPod(env.xfb_layout_hash);
        kh.MixBytes(env.xfb_stream, sizeof(env.xfb_stream));
        kh.MixBytes(env.xfb_varying_count, sizeof(env.xfb_varying_count));
        kh.MixBytes(env.xfb_stride, sizeof(env.xfb_stride));
        kh.MixBytes(env.xfb_layout, sizeof(env.xfb_layout));
    }
    if (has_tess) {
        kh.MixPod(uint32_t{0x54435332u}); // TCS v2: per-vertex AST indexed by InvocationId
        kh.MixPod(env.tess_params);
        kh.MixPod(env.patch_vertices);
    }
    if (has_tess || has_gs) {
        kh.MixPod(env.shared_mem_size);
    }
}

} // namespace

void Hash128::MixBytes(const void* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        k0 = (k0 ^ w) * 0x100000001B3ull;
        k1 = (k1 ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
        k1 ^= k1 >> 31;
        i += 8u;
    }
    while (i < len) {
        k0 = (k0 ^ p[i]) * 0x100000001B3ull;
        k1 = (k1 ^ (static_cast<uint64_t>(p[i]) + 0x9E3779B9ull)) * 0x94D049BB133111EBull;
        ++i;
    }
}

void SetHostShaderProfile(uint32_t max_subgroup_size, bool is_radv, uint32_t sg32_stages,
                          bool coop_hmma_16x8x16, bool coop_hmma_16x16x16,
                          bool maximal_reconvergence, uint32_t max_compute_shared_memory_size) {
    MutexGuard lk(g_profile_mtx);
    if (max_subgroup_size >= 4u && max_subgroup_size <= 128u) {
        g_host_profile.max_subgroup_size = max_subgroup_size;
    }
    g_host_profile.is_radv = is_radv;
    g_host_profile.sg32_stages = sg32_stages;
    g_host_profile.coop_hmma_16x8x16 = coop_hmma_16x8x16;
    g_host_profile.coop_hmma_16x16x16 = coop_hmma_16x16x16;
    g_host_profile.maximal_reconvergence = maximal_reconvergence;
    if (max_compute_shared_memory_size >= 16384u) {
        g_host_profile.max_compute_shared_memory_size = max_compute_shared_memory_size;
    }
}

HostShaderProfileState GetHostShaderProfile() {
    MutexGuard lk(g_profile_mtx);
    return g_host_profile;
}

void SetHostFloatControls(const HostFloatControls& fc) {
    MutexGuard lk(g_profile_mtx);
    g_host_fc = fc;
}

HostFloatControls GetHostFloatControls() {
    MutexGuard lk(g_profile_mtx);
    return g_host_fc;
}

SpirvCompileStats GetSpirvCompileStats() {
    SpirvCompileStats s{};
    s.gfx_sass_compiles = g_telemetry.gfx_sass_compiles.load(std::memory_order_relaxed);
    s.gfx_sass_ns = g_telemetry.gfx_sass_ns.load(std::memory_order_relaxed);
    s.vs_stage_hits = g_telemetry.vs_stage_hits.load(std::memory_order_relaxed);
    s.fs_stage_hits = g_telemetry.fs_stage_hits.load(std::memory_order_relaxed);
    s.cs_sass_compiles = g_telemetry.cs_sass_compiles.load(std::memory_order_relaxed);
    s.cs_sass_ns = g_telemetry.cs_sass_ns.load(std::memory_order_relaxed);
    s.mesh_sass_compiles = g_telemetry.mesh_sass_compiles.load(std::memory_order_relaxed);
    s.mesh_sass_ns = g_telemetry.mesh_sass_ns.load(std::memory_order_relaxed);
    s.disk_hits = g_telemetry.disk_hits.load(std::memory_order_relaxed);
    s.disk_misses = g_telemetry.disk_misses.load(std::memory_order_relaxed);
    return s;
}

void RecordGfxSassCompile(uint64_t elapsed_ns) {
    g_telemetry.gfx_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
    g_telemetry.gfx_sass_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
}

void RecordCsSassCompile(uint64_t elapsed_ns) {
    g_telemetry.cs_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
    g_telemetry.cs_sass_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
}

void RecordMeshSassCompile(uint64_t elapsed_ns) {
    g_telemetry.mesh_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
    g_telemetry.mesh_sass_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
}

void RecordVsStageHit() {
    g_telemetry.vs_stage_hits.fetch_add(1u, std::memory_order_relaxed);
}

void RecordFsStageHit() {
    g_telemetry.fs_stage_hits.fetch_add(1u, std::memory_order_relaxed);
}

void RewriteSpirvDescriptorSet(std::vector<uint32_t>& spv, uint32_t new_set) {
    if (spv.size() < 6u || spv[0] != 0x07230203u) return;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t w = spv[i];
        const uint32_t wc = w >> 16;
        const uint32_t op = w & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == 54u /*OpFunction*/) break;
        if (op == 71u /*OpDecorate*/ && wc >= 4u &&
            spv[i + 2u] == 34u /*DescriptorSet*/ && spv[i + 3u] == 0u) {
            spv[i + 3u] = new_set;
        }
        i += wc;
    }
}

void ResolveMeshConstantRanges(const Switch2MeshSpirvBundle& bundle, uint32_t (&masks)[5],
                               uint32_t (&sizes)[5][18]) {
    std::fill_n(masks, 5, 0u);
    for (auto& row : sizes) std::fill_n(row, 18, 0u);
    for (const auto& b : bundle.bindings) {
        const uint32_t st = StageMaskToCbufStage(b.stage_mask);
        if (st >= 3u) continue;
        auto mark = [&](uint32_t bank, uint32_t offset, uint32_t bytes) {
            if (bank >= 18u) return;
            masks[st] |= 1u << bank;
            const uint32_t end = (bytes && offset < kConstantFootprintFull &&
                                  bytes <= kConstantFootprintFull - offset)
                                     ? (offset + bytes)
                                     : kConstantFootprintFull;
            sizes[st][bank] = std::max(sizes[st][bank], end);
        };
        if (b.type == 0u) {
            if (b.cbuf_index < 18u) mark(b.cbuf_index, 0u, bundle.cbuf_sizes[st][b.cbuf_index]);
        } else if (b.handle_program < bundle.handle_programs.size()) {
            descriptor::Scan(bundle.handle_programs[b.handle_program], &masks[st], sizes[st], nullptr);
        } else {
            mark(b.cbuf_index, b.cbuf_offset, DescriptorBindingCbufSpanBytes(b));
            if (b.has_secondary) mark(b.sec_cbuf_index, b.sec_cbuf_offset, 4u);
        }
    }
}

uint32_t EvalHandleProgram(const std::vector<uint32_t>& code,
                           uint32_t (*read_cbuf)(uint32_t cbuf_idx, uint32_t off, void* user),
                           uint32_t (*read_ssbo)(uint32_t ssbo_idx, uint32_t off, void* user),
                           void* user, uint32_t /*element*/) {
    if (code.empty() || !read_cbuf) return 0u;
    if (descriptor::IsPlan(code)) {
        return descriptor::EvaluatePlan(
            code,
            [&](uint32_t bank, uint32_t off) { return read_cbuf(bank, off, user); },
            [&](uint64_t addr) -> uint32_t {
                return read_ssbo ? read_ssbo(static_cast<uint32_t>(addr >> 32),
                                             static_cast<uint32_t>(addr), user)
                                 : 0u;
            });
    }
    return 0u;
}

void ScanHandleProgramCbufs(const std::vector<uint32_t>& code,
                              uint32_t* io_cbuf_mask,
                              uint32_t io_cbuf_sizes[18],
                              bool* out_uses_ssbo) {
    if (code.empty() || io_cbuf_mask == nullptr) return;
    if (descriptor::IsPlan(code)) {
        if (descriptor::ScanPlan(code, io_cbuf_mask, io_cbuf_sizes, out_uses_ssbo)) {
            return;
        }
    }
    *io_cbuf_mask |= (1u << 18) - 1u;
    if (io_cbuf_sizes) std::fill_n(io_cbuf_sizes, 18, kConstantFootprintFull);
    if (out_uses_ssbo) *out_uses_ssbo = true;
}

size_t MeasureProgramBytes(const ProgramView& program,
                           bool (*readable)(size_t offset, size_t size, void* user),
                           void* user) {
    if (!program.Valid()) return 0u;
    if (program.isa == ProgramIsa::Sm86) {
        return MeasureSm86Bytes(program, readable, user);
    }
    if (program.isa == ProgramIsa::Maxwell) {
        return MeasureMaxwellBytes(program, readable, user);
    }
    return 0u;
}

size_t MeasureShaderProgramBytesPaged(const uint8_t* fastmem_base, uint64_t gpu_va,
                                      uint64_t first_cpu_va,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      bool is_compute, bool is_maxwell) {
    if (!fastmem_base || gpu_va == 0ull || first_cpu_va < 0x100000ull || first_cpu_va >= 0x4000000000ull) {
        return 0u;
    }
    const size_t header = is_compute ? 0u : (is_maxwell ? 80u : 128u);
    constexpr size_t kMaxMeasureBytes = 1u << 20;
    uint64_t cached_gva_pg = gpu_va & ~0xFFFull;
    uint64_t cached_cva_pg = first_cpu_va & ~0xFFFull;
    auto read_bytes = [&](size_t off, void* dst, size_t n) -> bool {
        if (off + n > kMaxMeasureBytes) return false;
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < n) {
            const uint64_t gva = gpu_va + off + done;
            const uint64_t gpg = gva & ~0xFFFull;
            uint64_t cpg = 0ull;
            if (gpg == cached_gva_pg) {
                cpg = cached_cva_pg;
            } else {
                if (!translate_va) return false;
                const uint64_t cva = translate_va(gva, user);
                if (cva < 0x100000ull || cva >= 0x4000000000ull) return false;
                cached_gva_pg = gpg;
                cached_cva_pg = cva & ~0xFFFull;
                cpg = cached_cva_pg;
            }
            const size_t pg_off = static_cast<size_t>(gva & 0xFFFull);
            const size_t chunk = std::min(n - done, size_t{0x1000u} - pg_off);
            std::memcpy(out + done, fastmem_base + cpg + pg_off, chunk);
            done += chunk;
        }
        return true;
    };
    if (header > 0u) {
        uint8_t hdr_probe = 0u;
        if (!read_bytes(header - 1u, &hdr_probe, 1u)) return 0u;
    }
    const uint32_t max_code = static_cast<uint32_t>((kMaxMeasureBytes - header) & ~size_t{15});
    if (!is_maxwell) {
        uint32_t limit = 0u;
        bool indexed = false;
        for (uint32_t pc = 0u; pc < max_code; pc += 16u) {
            native::Instruction ins{};
            if (!read_bytes(header + pc, ins.words, sizeof(ins.words))) return 0u;
            const uint32_t op = ins.Opcode();
            const bool is_bra_u = (op == 0x547u);
            const bool is_bra = (op == 0x947u || is_bra_u);
            const bool branch_always = is_bra_u
                                           ? (ins.Guard() == 7u && ins.U<24, 4>() == 7u)
                                           : ins.BranchAlways();
            if ((op == 0x94du || op == 0x950u) && !indexed && branch_always && pc >= limit) {
                return header + pc + 16u;
            }
            if (op == 0x944u || op == 0x945u) {
                const uint32_t dst = pc + 16u + (ins.words[1] & ~3u);
                if ((dst & 15u) != 0u || dst >= max_code || dst <= pc) return 0u;
                limit = std::max(limit, dst);
                continue;
            }
            if (op == 0x949u || op == 0x958u) {
                indexed = true;
                continue;
            }
            if (is_bra) {
                if (op == 0x947u && ins.U<64, 18>() != (ins.Bit<63>() ? 0x3FFFFu : 0u)) return 0u;
                const uint32_t next = pc + 16u + (ins.words[1] & ~3u);
                if (next == pc && op == 0x947u && branch_always && pc > limit) {
                    return header + pc + 16u;
                }
                if ((next & 15u) != 0u || next >= max_code || next == pc) return 0u;
                if (next > pc) {
                    limit = std::max(limit, next);
                    continue;
                }
                if (branch_always && pc >= limit) {
                    return header + pc + 16u;
                }
            }
        }
        return 0u;
    }
    if (max_code < 16u) return 0u;
    auto align_pc = [](uint32_t p) -> uint32_t { return (p & 31u) == 0u ? p + 8u : p; };
    auto step_pc = [](uint32_t p) -> uint32_t { return ((p + 8u) & 31u) == 0u ? p + 16u : p + 8u; };
    std::vector<uint32_t> work;
    work.reserve(64);
    work.push_back(8u);
    std::vector<uint8_t> visited((max_code / 8u) + 1u, 0u);
    uint32_t max_pc = 8u;
    while (!work.empty()) {
        const uint32_t cur_pc = align_pc(work.back());
        work.pop_back();
        if (cur_pc + 8u > max_code) return 0u;
        const uint32_t slot = cur_pc >> 3;
        if (visited[slot]) continue;
        visited[slot] = 1u;
        max_pc = std::max(max_pc, cur_pc);
        uint64_t raw = 0ull;
        if (!read_bytes(header + cur_pc, &raw, sizeof(raw))) return 0u;
        const uint32_t op12 = static_cast<uint32_t>(raw >> 52);
        const uint32_t guard = static_cast<uint32_t>((raw >> 16) & 0xFu);
        const uint32_t flow_test = static_cast<uint32_t>(raw & 0x1Fu);
        const bool always = (guard == 7u && flow_test == 15u);
        const bool never = (guard == 15u || flow_test == 0u);
        const uint32_t next_pc = step_pc(cur_pc);
        auto rel_target = [&]() -> uint32_t {
            const uint32_t u = static_cast<uint32_t>((raw >> 20) & 0xFFFFFFu);
            const int32_t rel = static_cast<int32_t>(u << 8) >> 8;
            return align_pc(static_cast<uint32_t>(static_cast<int32_t>(cur_pc + 8u) + rel));
        };
        auto abs_target = [&]() -> uint32_t {
            return align_pc(static_cast<uint32_t>((raw >> 20) & 0xFFFFFFFFu));
        };
        switch (op12) {
        case 0xE29u: case 0xE2Au: case 0xE2Bu: case 0xE23u: case 0xE28u: case 0xE27u:
            work.push_back(rel_target());
            work.push_back(next_pc);
            break;
        case 0xE24u: case 0xE21u:
            if (((raw >> 5) & 1u) != 0u) return 0u;
            if (never) {
                work.push_back(next_pc);
            } else {
                work.push_back(op12 == 0xE21u ? abs_target() : rel_target());
                if (!always) work.push_back(next_pc);
            }
            break;
        case 0xE26u: case 0xE22u:
            work.push_back(op12 == 0xE22u ? abs_target() : rel_target());
            work.push_back(next_pc);
            break;
        case 0xE30u: case 0xE31u: case 0xE32u: case 0xE34u: case 0xE35u:
            // KIL (0xE33), SAM (0xE37), and RAM (0xE38) always fall through in MaxwellTranslator.
            if (!always) work.push_back(next_pc);
            break;
        case 0xE25u: case 0xE20u:
            return 0u;
        default:
            work.push_back(next_pc);
            break;
        }
    }
    return header + std::min(step_pc(max_pc), max_code);
}

ProgramView LinearizeProgramView(const uint8_t* memory, uint64_t cpu, uint64_t gpu,
                                 ProgramStage stage, const ShaderEnvContext* env,
                                 std::vector<uint8_t>& scratch, size_t* out_measured) {
    if (out_measured) *out_measured = 0u;
    if (!memory || cpu < 0x100000ull || cpu >= 0x4000000000ull) return {};
    const bool is_maxwell = env && env->is_maxwell_sass;
    const ProgramIsa isa = is_maxwell ? ProgramIsa::Maxwell : ProgramIsa::Sm86;
    if (env && env->translate_va && gpu >= 0x100000ull) {
        const size_t measured = MeasureShaderProgramBytesPaged(
            memory, gpu, cpu, env->translate_va, env->translate_user,
            stage == ProgramStage::Compute, is_maxwell);
        if (measured > 0u) {
            bool contiguous = true;
            const uint64_t first_gpg = gpu & ~0xFFFull;
            const uint64_t first_cpg = cpu & ~0xFFFull;
            const uint64_t last_gpg = (gpu + measured - 1u) & ~0xFFFull;
            for (uint64_t gpg = first_gpg + 0x1000ull; gpg <= last_gpg; gpg += 0x1000ull) {
                const uint64_t cva = env->translate_va(gpg, env->translate_user);
                const uint64_t expected_cpg = first_cpg + (gpg - first_gpg);
                if (cva < 0x100000ull || cva >= 0x4000000000ull ||
                    (cva & ~0xFFFull) != expected_cpg) {
                    contiguous = false;
                    break;
                }
            }
            if (out_measured) *out_measured = measured;
            if (contiguous) {
                return {memory + cpu, measured, gpu, isa, stage};
            }
            scratch.resize(measured);
            size_t done = 0u;
            while (done < measured) {
                const uint64_t gva = gpu + done;
                const uint64_t gpg = gva & ~0xFFFull;
                const size_t pg_off = static_cast<size_t>(gva & 0xFFFull);
                const size_t chunk = std::min(measured - done, size_t{0x1000u} - pg_off);
                uint64_t cpg = first_cpg;
                if (gpg != first_gpg) {
                    const uint64_t cva = env->translate_va(gpg, env->translate_user);
                    if (cva < 0x100000ull || cva >= 0x4000000000ull) {
                        std::memset(scratch.data() + done, 0, chunk);
                        done += chunk;
                        continue;
                    }
                    cpg = cva & ~0xFFFull;
                }
                std::memcpy(scratch.data() + done, memory + cpg + pg_off, chunk);
                done += chunk;
            }
            return {scratch.data(), measured, gpu, isa, stage};
        }
        // Fallback for indexed-branch (BRX) shaders that return measured == 0:
        // if mapped pages within the first 64 KiB are discontiguous, linearize mapped pages into scratch.
        constexpr size_t kFallbackMax = 64u * 1024u;
        const uint64_t first_gpg = gpu & ~0xFFFull;
        const uint64_t first_cpg = cpu & ~0xFFFull;
        bool discontig = false;
        size_t mapped_end = size_t{0x1000u} - static_cast<size_t>(gpu & 0xFFFull);
        while (mapped_end < kFallbackMax) {
            const uint64_t gpg = (gpu + mapped_end) & ~0xFFFull;
            const uint64_t cva = env->translate_va(gpg, env->translate_user);
            if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
            if ((cva & ~0xFFFull) != first_cpg + (gpg - first_gpg)) discontig = true;
            mapped_end = std::min(kFallbackMax, mapped_end + 0x1000u);
        }
        if (discontig && mapped_end >= 16u) {
            const size_t aligned = mapped_end & ~size_t{15};
            scratch.resize(aligned);
            size_t done = 0u;
            while (done < aligned) {
                const uint64_t gva = gpu + done;
                const uint64_t gpg = gva & ~0xFFFull;
                const size_t pg_off = static_cast<size_t>(gva & 0xFFFull);
                const size_t chunk = std::min(aligned - done, size_t{0x1000u} - pg_off);
                const uint64_t cpg = (gpg == first_gpg)
                                         ? first_cpg
                                         : (env->translate_va(gpg, env->translate_user) & ~0xFFFull);
                std::memcpy(scratch.data() + done, memory + cpg + pg_off, chunk);
                done += chunk;
            }
            return {scratch.data(), aligned, gpu, isa, stage};
        }
    }
    return MapProgramView(memory, cpu, gpu, stage, env);
}

void CollectEnvProbesForBindings(const std::vector<DescriptorBindingSpec>& bindings,
                                 const ShaderEnvContext* env_ctx,
                                 std::vector<CachedEnvProbe>* out_probes) {
    if (!out_probes) return;
    auto push_unique = [&](const CachedEnvProbe& probe) {
        const bool dup = std::any_of(out_probes->begin(), out_probes->end(),
                                     [&](const CachedEnvProbe& existing) { return existing == probe; });
        if (!dup) out_probes->push_back(probe);
    };
    for (const auto& b : bindings) {
        if (b.handle_program != 0xFFFFFFFFu || b.cbuf_index >= 18u) continue;
        const uint8_t st_idx = static_cast<uint8_t>(StageMaskToCbufStage(b.stage_mask));
        if (b.type == 4u) {
            const uint32_t comp = EvalReadBufferScalarComp(env_ctx, st_idx, b.cbuf_index, b.cbuf_offset);
            push_unique({9u, st_idx, static_cast<uint16_t>(b.cbuf_index), b.cbuf_offset, 0u, comp});
        } else if (b.type == 2u) {
            const uint32_t handle = EvalReadCbufValue(env_ctx, st_idx, b.cbuf_index, b.cbuf_offset);
            const uint32_t tex_type = EvalReadTextureType(env_ctx, handle);
            push_unique({6u, st_idx, static_cast<uint16_t>(b.cbuf_index), b.cbuf_offset, 0u, tex_type});
        } else if (b.type == 3u) {
            const uint32_t handle = EvalReadCbufValue(env_ctx, st_idx, b.cbuf_index, b.cbuf_offset);
            const uint32_t fmt_tag = EvalReadTextureFormatTag(env_ctx, handle);
            push_unique({7u, st_idx, static_cast<uint16_t>(b.cbuf_index), b.cbuf_offset, 0u, fmt_tag});
        }
    }
}

bool VerifyCachedProbes(const std::vector<CachedEnvProbe>& probes,
                        const ShaderEnvContext* env_ctx,
                        bool is_compute) {
    for (const auto& p : probes) {
        uint32_t cur = 0u;
        switch (p.kind) {
        case 0u: cur = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1); break;
        case 1u: cur = EvalIsCbufSsbo(env_ctx, p.st_idx, is_compute, p.cbuf_idx, p.arg1) ? 1u : 0u; break;
        case 2u: cur = EvalIsCbufIndirectSsbo(env_ctx, p.st_idx, is_compute, p.cbuf_idx, p.arg1, p.arg2) ? 1u : 0u; break;
        case 3u: cur = EvalReadTextureType(env_ctx, p.arg1); break;
        case 4u: cur = EvalReadTextureFormatTag(env_ctx, p.arg1); break;
        case 5u: cur = EvalIsTexturePixelFormatInteger(env_ctx, p.arg1) ? 1u : 0u; break;
        case 6u: {
            const uint32_t h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = EvalReadTextureType(env_ctx, h);
            break;
        }
        case 7u: {
            const uint32_t h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = EvalReadTextureFormatTag(env_ctx, h);
            break;
        }
        case 8u: {
            const uint32_t h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = EvalIsTexturePixelFormatInteger(env_ctx, h) ? 1u : 0u;
            break;
        }
        case 9u:
            cur = EvalReadBufferScalarComp(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            break;
        default:
            return false;
        }
        if (cur != p.result) return false;
    }
    return true;
}

SpirvKey128 BuildComputeCacheKey(const ProgramView& program, const ShaderAbi& abi,
                                   const ShaderEnvContext* env_ctx,
                                   const uint8_t* code_bytes, size_t code_size) {
    Hash128 kh{};
    kh.MixPod(kNativeBackendDomainTag);
    kh.MixPod(kCacheKeySchemaVersion);
    kh.MixPod(uint32_t{2u}); // compute kind
    kh.MixPod(static_cast<uint8_t>(program.isa));
    kh.MixPod(static_cast<uint8_t>(program.stage));
    MixAbi(kh, abi);
    MixHostState(kh);
    MixCommonEnv(kh, env_ctx);

    const uint32_t lm = env_ctx ? env_ctx->local_mem_size : 0u;
    const uint32_t sm = env_ctx ? env_ctx->shared_mem_size : 0xC000u;
    const uint32_t wg0 = (env_ctx && env_ctx->workgroup_size[0] > 0u) ? env_ctx->workgroup_size[0] : 64u;
    const uint32_t wg1 = (env_ctx && env_ctx->workgroup_size[1] > 0u) ? env_ctx->workgroup_size[1] : 1u;
    const uint32_t wg2 = (env_ctx && env_ctx->workgroup_size[2] > 0u) ? env_ctx->workgroup_size[2] : 1u;
    kh.MixPod(lm);
    kh.MixPod(sm);
    kh.MixPod(wg0);
    kh.MixPod(wg1);
    kh.MixPod(wg2);
    kh.MixPod(static_cast<uint64_t>(code_size));
    kh.MixBytes(code_bytes, code_size);
    return {kh.k0, kh.k1};
}

SpirvKey128 BuildGraphicsCacheKey(const ProgramView& vs, const ProgramView& tcs,
                                    const ProgramView& tes, const ProgramView& gs,
                                    const ProgramView& fs, const ShaderEnvContext& env_ctx,
                                    const uint8_t* vs_bytes, size_t vs_size,
                                    const uint8_t* tcs_bytes, size_t tcs_size,
                                    const uint8_t* tes_bytes, size_t tes_size,
                                    const uint8_t* gs_bytes, size_t gs_size,
                                    const uint8_t* fs_bytes, size_t fs_size) {
    Hash128 kh{};
    kh.MixPod(kNativeBackendDomainTag);
    kh.MixPod(kCacheKeySchemaVersion);
    kh.MixPod(uint32_t{1u}); // graphics pair kind
    kh.MixPod(static_cast<uint8_t>(vs.isa));
    MixHostState(kh);
    MixCommonEnv(kh, &env_ctx);

    const bool has_tess = tcs_bytes != nullptr && tcs_size > 0u &&
                          tes_bytes != nullptr && tes_size > 0u;
    const bool has_gs = gs_bytes != nullptr && gs_size > 0u;
    const bool has_fs = fs_bytes != nullptr && fs_size > 0u;
    MixEnvForGraphics(kh, env_ctx, has_tess, has_gs, has_fs);

    auto mix_stage = [&](const uint8_t* ptr, size_t sz) {
        kh.MixPod(static_cast<uint64_t>(sz));
        kh.MixBytes(ptr, sz);
    };
    mix_stage(vs_bytes, vs_size);
    if (has_tess) {
        mix_stage(tcs_bytes, tcs_size);
        mix_stage(tes_bytes, tes_size);
    }
    if (has_gs) mix_stage(gs_bytes, gs_size);
    if (has_fs) mix_stage(fs_bytes, fs_size);
    (void)tcs;
    (void)tes;
    (void)gs;
    (void)fs;
    return {kh.k0, kh.k1};
}

SpirvKey128 BuildMeshCacheKey(const ProgramView& task, const ProgramView& mesh,
                                const ProgramView& fs, const ShaderEnvContext& env_ctx,
                                const uint8_t* task_bytes, size_t task_size,
                                const uint8_t* mesh_bytes, size_t mesh_size,
                                const uint8_t* fs_bytes, size_t fs_size) {
    Hash128 kh{};
    kh.MixPod(kNativeBackendDomainTag);
    kh.MixPod(kCacheKeySchemaVersion);
    kh.MixPod(uint32_t{3u}); // mesh bundle kind
    kh.MixPod(static_cast<uint8_t>(mesh.isa));
    MixHostState(kh);
    MixCommonEnv(kh, &env_ctx);

    const bool has_task = task_bytes != nullptr && task_size > 0u;
    kh.MixPod(static_cast<uint8_t>(has_task ? 1u : 0u));
    kh.MixPod(env_ctx.mesh_regs[0]);
    kh.MixPod(env_ctx.mesh_regs[1]);
    kh.MixPod(has_task ? env_ctx.mesh_regs[2] : 0u);
    kh.MixPod(env_ctx.shared_mem_size);
    if (env_ctx.mesh_prim_hdr_ptr != nullptr) {
        kh.MixPod(uint8_t{1u});
        kh.MixBytes(env_ctx.mesh_prim_hdr_ptr, 80u);
    } else {
        kh.MixPod(uint8_t{0u});
    }
    uint32_t ps_bits = 0u;
    std::memcpy(&ps_bits, &env_ctx.point_size, sizeof(ps_bits));
    kh.MixPod(ps_bits);

    auto mix_stage = [&](const uint8_t* ptr, size_t sz) {
        kh.MixPod(static_cast<uint64_t>(sz));
        kh.MixBytes(ptr, sz);
    };
    if (has_task) mix_stage(task_bytes, task_size);
    mix_stage(mesh_bytes, mesh_size);
    mix_stage(fs_bytes, fs_size);
    (void)task;
    (void)fs;
    return {kh.k0, kh.k1};
}

SpirvKey128 BuildStageKey(const ProgramView& stage, const ShaderAbi& abi,
                          const ShaderEnvContext* env_ctx,
                          const uint8_t* bytes, size_t size, uint32_t domain_salt) {
    Hash128 kh{};
    kh.MixPod(kNativeBackendDomainTag);
    kh.MixPod(kCacheKeySchemaVersion);
    kh.MixPod(domain_salt);
    kh.MixPod(static_cast<uint8_t>(stage.isa));
    kh.MixPod(static_cast<uint8_t>(stage.stage));
    MixAbi(kh, abi);
    MixHostState(kh);
    MixCommonEnv(kh, env_ctx);
    if (env_ctx) {
        if (stage.stage == ProgramStage::Vertex || stage.stage == ProgramStage::VertexA) {
            MixEnvForGraphics(kh, *env_ctx, false, false, false);
        } else if (stage.stage == ProgramStage::Task || stage.stage == ProgramStage::Mesh) {
            kh.MixPod(env_ctx->mesh_regs[0]);
            kh.MixPod(env_ctx->mesh_regs[1]);
            kh.MixPod(env_ctx->mesh_regs[2]);
            kh.MixPod(env_ctx->shared_mem_size);
            if (stage.stage == ProgramStage::Mesh && env_ctx->mesh_prim_hdr_ptr) {
                kh.MixBytes(env_ctx->mesh_prim_hdr_ptr, 80u);
            }
            uint32_t ps_bits = 0u;
            std::memcpy(&ps_bits, &env_ctx->point_size, sizeof(ps_bits));
            kh.MixPod(ps_bits);
        }
    }
    kh.MixPod(static_cast<uint64_t>(size));
    kh.MixBytes(bytes, size);
    return {kh.k0, kh.k1};
}

// -----------------------------------------------------------------------------
// StageRamCache
// -----------------------------------------------------------------------------
struct StageRamCache::Impl {
    PrioMutex mtx;

    std::unordered_map<SpirvKey128, std::vector<VsEntry>, SpirvKey128Hash> vs_map;
    std::unordered_map<SpirvKey128, FsBucket, SpirvKey128Hash> fs_map;
    std::unordered_map<SpirvKey128, std::vector<MeshTaskEntry>, SpirvKey128Hash> mesh_task_map;
    std::unordered_map<SpirvKey128, std::vector<MeshStageEntry>, SpirvKey128Hash> mesh_stage_map;
    std::unordered_map<SpirvKey128, MeshFsBucket, SpirvKey128Hash> mesh_fs_map;

    struct GfxPairEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2GraphicsSpirvPair pair;
        bool prepared = false;
    };
    struct MeshBundleEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2MeshSpirvBundle bundle;
    };
    std::unordered_map<SpirvKey128, std::vector<GfxPairEntry>, SpirvKey128Hash> gfx_pair_map;
    std::unordered_map<SpirvKey128, std::vector<MeshBundleEntry>, SpirvKey128Hash> mesh_bundle_map;

    size_t vs_count = 0, vs_bytes = 0;
    size_t fs_count = 0, fs_bytes = 0;
    size_t mesh_task_count = 0, mesh_task_bytes = 0;
    size_t mesh_stage_count = 0, mesh_stage_bytes = 0;
    size_t mesh_fs_count = 0, mesh_fs_bytes = 0;
    size_t gfx_pair_count = 0, gfx_pair_bytes = 0;
    size_t mesh_bundle_count = 0, mesh_bundle_bytes = 0;
};

StageRamCache::StageRamCache() : impl_(new Impl()) {}
StageRamCache::~StageRamCache() { delete impl_; }

StageRamCache& StageRamCache::Instance() {
    static StageRamCache inst;
    return inst;
}

bool StageRamCache::LookupVs(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                             Switch2SpirvOutput* out, ExportMap* out_stores,
                             uint32_t* out_table_offset,
                             std::vector<CachedEnvProbe>* out_probes) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->vs_map.find(key);
    if (it == impl_->vs_map.end()) return false;
    for (const auto& e : it->second) {
        if (VerifyCachedProbes(e.probes, env_ctx, false)) {
            if (out) *out = e.out;
            if (out_stores) *out_stores = e.stores;
            if (out_table_offset) *out_table_offset = e.table_offset;
            if (out_probes) *out_probes = e.probes;
            RecordVsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreVs(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                            const Switch2SpirvOutput& out, const ExportMap& stores,
                            uint32_t table_offset) {
    const size_t bytes = out.spirv.size() * sizeof(uint32_t);
    if (bytes > (1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->vs_count >= 2048u || impl_->vs_bytes + bytes > (64u * 1024u * 1024u)) {
        impl_->vs_map.clear();
        impl_->vs_count = 0u;
        impl_->vs_bytes = 0u;
    }
    auto& vec = impl_->vs_map[key];
    if (vec.size() < 4u) {
        vec.push_back({probes, out, stores, table_offset});
        ++impl_->vs_count;
        impl_->vs_bytes += bytes;
    }
}

bool StageRamCache::LookupFs(const SpirvKey128& key, const ExportMap& producer_stores,
                             uint32_t table_offset, const ShaderEnvContext* env_ctx,
                             Switch2SpirvOutput* out, uint32_t* out_fmask,
                             std::vector<CachedEnvProbe>* out_probes) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->fs_map.find(key);
    if (it == impl_->fs_map.end()) return false;
    const auto& b = it->second;
    ExportMap want{};
    for (size_t i = 0; i < 4u; ++i) {
        want[i] = b.reads_indexed ? producer_stores[i] : (producer_stores[i] & b.reads[i]);
    }
    for (const auto& v : b.variants) {
        if (v.producer_mask == want && v.table_offset == table_offset &&
            VerifyCachedProbes(v.probes, env_ctx, false)) {
            if (out) *out = v.out;
            if (out_fmask) *out_fmask = v.frag_color_mask;
            if (out_probes) *out_probes = v.probes;
            RecordFsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreFs(const SpirvKey128& key, const ExportMap& fs_reads, bool reads_indexed,
                            const ExportMap& producer_stores, uint32_t table_offset,
                            const std::vector<CachedEnvProbe>& probes,
                            const Switch2SpirvOutput& out, uint32_t fmask) {
    const size_t bytes = out.spirv.size() * sizeof(uint32_t);
    if (bytes > (1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->fs_count >= 2048u || impl_->fs_bytes + bytes > (64u * 1024u * 1024u)) {
        impl_->fs_map.clear();
        impl_->fs_count = 0u;
        impl_->fs_bytes = 0u;
    }
    auto& b = impl_->fs_map[key];
    if (b.variants.empty()) {
        b.reads = fs_reads;
        b.reads_indexed = reads_indexed;
    }
    ExportMap eff{};
    for (size_t i = 0; i < 4u; ++i) {
        eff[i] = b.reads_indexed ? producer_stores[i] : (producer_stores[i] & b.reads[i]);
    }
    if (b.variants.size() < 8u) {
        b.variants.push_back({eff, table_offset, probes, out, fmask});
        ++impl_->fs_count;
        impl_->fs_bytes += bytes;
    }
}

bool StageRamCache::LookupGfxPair(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                  Switch2GraphicsSpirvPair* out, bool* first_use) {
    if (first_use) *first_use = false;
    MutexGuard lk(impl_->mtx);
    auto it = impl_->gfx_pair_map.find(key);
    if (it == impl_->gfx_pair_map.end()) return false;
    for (auto& e : it->second) {
        if (VerifyCachedProbes(e.probes, env_ctx, false)) {
            *out = e.pair;
            if (first_use) {
                *first_use = e.prepared;
                e.prepared = false;
                RecordVsStageHit();
            }
            return true;
        }
    }
    return false;
}

bool StageRamCache::StoreGfxPair(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                                 const Switch2GraphicsSpirvPair& pair, bool prepared) {
    const size_t bytes = (pair.vs_spirv.size() + pair.tcs_spirv.size() + pair.tes_spirv.size() +
                          pair.gs_spirv.size() + pair.fs_spirv.size()) * sizeof(uint32_t);
    if (bytes > (2u * 1024u * 1024u)) return false;
    MutexGuard lk(impl_->mtx);
    if (impl_->gfx_pair_count >= 1024u || impl_->gfx_pair_bytes + bytes > (64u * 1024u * 1024u)) {
        if (prepared) return false;
        impl_->gfx_pair_map.clear();
        impl_->gfx_pair_count = 0u;
        impl_->gfx_pair_bytes = 0u;
    }
    auto& vec = impl_->gfx_pair_map[key];
    if (vec.size() < 4u) {
        vec.push_back({probes, pair, prepared});
        ++impl_->gfx_pair_count;
        impl_->gfx_pair_bytes += bytes;
        return true;
    }
    return false;
}

bool StageRamCache::LookupMeshBundle(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                     Switch2MeshSpirvBundle* out) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->mesh_bundle_map.find(key);
    if (it == impl_->mesh_bundle_map.end()) return false;
    for (const auto& e : it->second) {
        if (VerifyCachedProbes(e.probes, env_ctx, false)) {
            *out = e.bundle;
            RecordVsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreMeshBundle(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                                    const Switch2MeshSpirvBundle& bundle) {
    const size_t bytes = (bundle.task_cs_spirv.size() + bundle.dist_cs_spirv.size() +
                          bundle.mesh_cs_spirv.size() + bundle.emul_vs_spirv.size() +
                          bundle.fs_spirv.size()) * sizeof(uint32_t);
    if (bytes > (4u * 1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->mesh_bundle_count >= 512u || impl_->mesh_bundle_bytes + bytes > (48u * 1024u * 1024u)) {
        impl_->mesh_bundle_map.clear();
        impl_->mesh_bundle_count = 0u;
        impl_->mesh_bundle_bytes = 0u;
    }
    auto& vec = impl_->mesh_bundle_map[key];
    if (vec.size() < 4u) {
        vec.push_back({probes, bundle});
        ++impl_->mesh_bundle_count;
        impl_->mesh_bundle_bytes += bytes;
    }
}

bool StageRamCache::LookupMeshTask(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                   MeshTaskEntry* out) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->mesh_task_map.find(key);
    if (it == impl_->mesh_task_map.end()) return false;
    for (const auto& e : it->second) {
        if (VerifyCachedProbes(e.probes, env_ctx, false)) {
            if (out) *out = e;
            RecordVsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreMeshTask(const SpirvKey128& key, const MeshTaskEntry& entry) {
    const size_t bytes = entry.spirv.size() * sizeof(uint32_t);
    if (bytes > (1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->mesh_task_count >= 512u || impl_->mesh_task_bytes + bytes > (32u * 1024u * 1024u)) {
        impl_->mesh_task_map.clear();
        impl_->mesh_task_count = 0u;
        impl_->mesh_task_bytes = 0u;
    }
    auto& vec = impl_->mesh_task_map[key];
    if (vec.size() < 4u) {
        vec.push_back(entry);
        ++impl_->mesh_task_count;
        impl_->mesh_task_bytes += bytes;
    }
}

bool StageRamCache::LookupMeshStage(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                    MeshStageEntry* out) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->mesh_stage_map.find(key);
    if (it == impl_->mesh_stage_map.end()) return false;
    for (const auto& e : it->second) {
        if (VerifyCachedProbes(e.probes, env_ctx, false)) {
            if (out) *out = e;
            RecordVsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreMeshStage(const SpirvKey128& key, const MeshStageEntry& entry) {
    const size_t bytes = (entry.spirv.size() + entry.emul_vs_spirv.size()) * sizeof(uint32_t);
    if (bytes > (2u * 1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->mesh_stage_count >= 512u || impl_->mesh_stage_bytes + bytes > (32u * 1024u * 1024u)) {
        impl_->mesh_stage_map.clear();
        impl_->mesh_stage_count = 0u;
        impl_->mesh_stage_bytes = 0u;
    }
    auto& vec = impl_->mesh_stage_map[key];
    if (vec.size() < 4u) {
        vec.push_back(entry);
        ++impl_->mesh_stage_count;
        impl_->mesh_stage_bytes += bytes;
    }
}

bool StageRamCache::LookupMeshFs(const SpirvKey128& key, const ExportMap& mesh_stores,
                                 const ExportMap& flat_mask, uint32_t table_offset,
                                 uint32_t prim_id_loc, const ShaderEnvContext* env_ctx,
                                 MeshFsVariant* out) {
    MutexGuard lk(impl_->mtx);
    auto it = impl_->mesh_fs_map.find(key);
    if (it == impl_->mesh_fs_map.end()) return false;
    const auto& b = it->second;
    ExportMap want{};
    for (size_t i = 0; i < 4u; ++i) {
        want[i] = b.reads_indexed ? mesh_stores[i] : (mesh_stores[i] & b.reads[i]);
    }
    for (const auto& v : b.variants) {
        if (v.eff_mask == want && v.flat_mask == flat_mask && v.table_offset == table_offset &&
            v.prim_id_loc == prim_id_loc && VerifyCachedProbes(v.probes, env_ctx, false)) {
            if (out) *out = v;
            RecordFsStageHit();
            return true;
        }
    }
    return false;
}

void StageRamCache::StoreMeshFs(const SpirvKey128& key, const ExportMap& fs_reads, bool reads_indexed,
                                bool reads_prim_id, const ExportMap& mesh_stores,
                                const MeshFsVariant& variant) {
    const size_t bytes = variant.spirv.size() * sizeof(uint32_t);
    if (bytes > (1024u * 1024u)) return;
    MutexGuard lk(impl_->mtx);
    if (impl_->mesh_fs_count >= 1024u || impl_->mesh_fs_bytes + bytes > (32u * 1024u * 1024u)) {
        impl_->mesh_fs_map.clear();
        impl_->mesh_fs_count = 0u;
        impl_->mesh_fs_bytes = 0u;
    }
    auto& b = impl_->mesh_fs_map[key];
    if (b.variants.empty()) {
        b.reads = fs_reads;
        b.reads_indexed = reads_indexed;
        b.reads_prim_id = reads_prim_id;
    }
    if (b.variants.size() < 8u) {
        MeshFsVariant v = variant;
        for (size_t i = 0; i < 4u; ++i) {
            v.eff_mask[i] = b.reads_indexed ? mesh_stores[i] : (mesh_stores[i] & b.reads[i]);
        }
        b.variants.push_back(std::move(v));
        ++impl_->mesh_fs_count;
        impl_->mesh_fs_bytes += bytes;
    }
}

void StageRamCache::Clear() {
    MutexGuard lk(impl_->mtx);
    impl_->vs_map.clear();
    impl_->fs_map.clear();
    impl_->mesh_task_map.clear();
    impl_->mesh_stage_map.clear();
    impl_->mesh_fs_map.clear();
    impl_->gfx_pair_map.clear();
    impl_->mesh_bundle_map.clear();
    impl_->vs_count = impl_->vs_bytes = 0u;
    impl_->fs_count = impl_->fs_bytes = 0u;
    impl_->mesh_task_count = impl_->mesh_task_bytes = 0u;
    impl_->mesh_stage_count = impl_->mesh_stage_bytes = 0u;
    impl_->mesh_fs_count = impl_->mesh_fs_bytes = 0u;
    impl_->gfx_pair_count = impl_->gfx_pair_bytes = 0u;
    impl_->mesh_bundle_count = impl_->mesh_bundle_bytes = 0u;
}

// -----------------------------------------------------------------------------
// SpirvDiskCache
// -----------------------------------------------------------------------------
using DiskIndexLoc = SpirvPrewarm::Location;

struct SpirvDiskCache::Impl {
    PrioMutex mtx;
    std::string cache_dir;
    bool loaded = false;
    int rw_fd = -1;
    int idx_fd = -1;
    PendingRecords<1u << 20, 96> pending;
    std::unique_ptr<SpirvPrewarm> warm;
    pthread_t warm_thread{};
    bool warm_running = false;
    char warm_path[512]{};
    std::vector<DiskIdxRec> pending_index;
    uint32_t overflow = 0u;
    uint64_t write_end = 0ull;
    uint64_t idx_end = 0ull;
    uint64_t hits = 0ull;
    uint64_t misses = 0ull;

    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> gfx_idx;
    struct CompRamEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
    };
    std::unordered_map<SpirvKey128, std::vector<CompRamEntry>, SpirvKey128Hash> comp_ram;
    size_t comp_ram_count = 0u;
    size_t comp_ram_bytes = 0u;
    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> comp_idx;
    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> mesh_idx;

    Impl() {
#ifndef MARIACHII_HOST_BUILD
        cache_dir = "/data/mariachii/spirv_cache";
#endif
    }

    ~Impl() { CloseLocked(); }

    void CloseLocked() {
        FinishWarmupLocked();
        if (rw_fd >= 0) {
            ::close(rw_fd);
            rw_fd = -1;
        }
        if (idx_fd >= 0) {
            ::close(idx_fd);
            idx_fd = -1;
        }
        pending.Clear();
        std::vector<DiskIdxRec>().swap(pending_index);
        gfx_idx.clear();
        comp_ram.clear();
        comp_idx.clear();
        mesh_idx.clear();
        comp_ram_count = 0u;
        comp_ram_bytes = 0u;
        overflow = 0u;
        write_end = 0ull;
        idx_end = 0ull;
        loaded = false;
    }

    void FinishWarmupLocked() {
        if (!warm) return;
        warm->Stop();
        if (warm_running) {
            pthread_join(warm_thread, nullptr);
            warm_running = false;
        }
        platform::Log("spirv_cache: used %zu preloaded records, observed %zu cache locations",
                      warm->Used(), warm->Observed());
        warm->Save(warm_path);
        warm.reset();
    }

    void RecordStatLocked(bool hit) {
        if (hit) {
            ++hits;
            g_telemetry.disk_hits.fetch_add(1u, std::memory_order_relaxed);
        } else {
            ++misses;
            g_telemetry.disk_misses.fetch_add(1u, std::memory_order_relaxed);
        }
        const uint64_t tot = hits + misses;
        if ((tot & 255u) == 0u) {
            platform::Log("spirv_cache: stats hits=%llu misses=%llu (%.1f%% hit)",
                          static_cast<unsigned long long>(hits),
                          static_cast<unsigned long long>(misses),
                          100.0 * static_cast<double>(hits) / static_cast<double>(tot));
        }
    }

    static bool ReadPayload(const DiskIndexLoc& loc, std::vector<uint8_t>& buf, int fd,
                            Impl* foreground, size_t limit) {
        if (loc.payload_bytes == 0u || loc.payload_bytes > limit) return false;
        buf.resize(loc.payload_bytes);
        size_t got = 0u;
        if (foreground && loc.payload_off >= foreground->write_end) {
            const uint64_t delta = loc.payload_off - foreground->write_end;
            if (!foreground->pending.Read(delta, buf.data(), loc.payload_bytes)) return false;
            got = loc.payload_bytes;
        }
        while (got < loc.payload_bytes) {
            if (fd < 0) return false;
            const ssize_t n = ::pread(fd, buf.data() + got, loc.payload_bytes - got,
                                      static_cast<off_t>(loc.payload_off + got));
            if (n <= 0) return false;
            got += static_cast<size_t>(n);
        }
        if (ChecksumPayload(buf.data(), buf.size()) != loc.checksum) return false;
        if (buf.size() >= 4u) {
            uint32_t magic = 0u;
            std::memcpy(&magic, buf.data(), 4u);
            if (magic == kZstdMagic) {
                const unsigned long long raw_sz = ZSTD_getFrameContentSize(buf.data(), buf.size());
                if (raw_sz == ZSTD_CONTENTSIZE_ERROR || raw_sz == ZSTD_CONTENTSIZE_UNKNOWN ||
                    raw_sz > limit) {
                    return false;
                }
                std::vector<uint8_t> raw(static_cast<size_t>(raw_sz));
                const size_t dsz = ZSTD_decompress(raw.data(), raw.size(), buf.data(), buf.size());
                if (ZSTD_isError(dsz) || dsz != raw.size()) return false;
                buf.swap(raw);
            }
        }
        return true;
    }

    bool ReadPayloadLocked(const DiskIndexLoc& loc, std::vector<uint8_t>& buf) {
        if (warm) {
            warm->Remember(loc);
            if (warm->Take(loc, buf)) return true;
        }
        return ReadPayload(loc, buf, rw_fd, this, kMaxCacheRecordBytes);
    }

    void EnsureLoadedLocked() {
        if (loaded) return;
        loaded = true;
        if (cache_dir.empty()) return;
        MkdirParents(cache_dir);
        const std::string bin_path = cache_dir + "/sw2_spirv_v6.bin";
        const std::string idx_path = cache_dir + "/sw2_spirv_v6.idx";
        const uint64_t t0 = platform::NowNs();
        rw_fd = ::open(bin_path.c_str(), O_RDWR | O_CREAT, 0666);
        idx_fd = ::open(idx_path.c_str(), O_RDWR | O_CREAT, 0666);
        size_t total_bytes = 0u;
        size_t gfx_cnt = 0u;
        size_t comp_cnt = 0u;
        if (rw_fd >= 0) {
            struct stat st {};
            if (::fstat(rw_fd, &st) == 0 && st.st_size > kSpirvDiskCapBytes) {
                platform::Log("spirv_cache: file %.1f MiB > 2048 MiB cap; resetting clean",
                              static_cast<double>(st.st_size) / (1024.0 * 1024.0));
                (void)::ftruncate(rw_fd, 0);
                if (idx_fd >= 0) (void)::ftruncate(idx_fd, 0);
                st.st_size = 0;
            }
            if (::fstat(rw_fd, &st) == 0 && st.st_size > 0 && st.st_size <= kSpirvDiskCapBytes) {
                total_bytes = static_cast<size_t>(st.st_size);
                bool used_idx = false;
                uint64_t scanned_end = 0ull;
                if (idx_fd >= 0) {
                    struct stat ist {};
                    if (::fstat(idx_fd, &ist) == 0 && ist.st_size >= static_cast<off_t>(sizeof(DiskIdxRec))) {
                        const size_t nrec = static_cast<size_t>(ist.st_size) / sizeof(DiskIdxRec);
                        std::vector<DiskIdxRec> recs(nrec);
                        size_t got = 0u;
                        const size_t want = nrec * sizeof(DiskIdxRec);
                        while (got < want) {
                            const ssize_t n = ::pread(idx_fd, reinterpret_cast<uint8_t*>(recs.data()) + got,
                                                      want - got, static_cast<off_t>(got));
                            if (n <= 0) break;
                            got += static_cast<size_t>(n);
                        }
                        if (got == want) {
                            for (const auto& r : recs) {
                                if (r.kind < 1u || r.kind > 3u || !r.payload_bytes ||
                                    r.payload_off != scanned_end + sizeof(DiskRecHdr) ||
                                    r.payload_off > total_bytes ||
                                    r.payload_bytes > total_bytes - r.payload_off) {
                                    break;
                                }
                                const SpirvKey128 key{r.k0, r.k1};
                                const DiskIndexLoc loc{r.payload_off, r.payload_bytes, r.checksum};
                                if (r.kind == 1u) { gfx_idx[key].push_back(loc); ++gfx_cnt; }
                                else if (r.kind == 2u) { comp_idx[key].push_back(loc); ++comp_cnt; }
                                else if (r.kind == 3u) { mesh_idx[key].push_back(loc); ++gfx_cnt; }
                                scanned_end = r.payload_off + r.payload_bytes;
                                idx_end += sizeof(DiskIdxRec);
                            }
                            used_idx = true;
                        }
                    }
                }
                uint64_t off = used_idx ? scanned_end : 0ull;
                while (off + sizeof(DiskRecHdr) <= total_bytes) {
                    DiskRecHdr hdr{};
                    if (::pread(rw_fd, &hdr, sizeof(hdr), static_cast<off_t>(off)) !=
                        static_cast<ssize_t>(sizeof(hdr))) {
                        break;
                    }
                    if (hdr.magic != kSpirvDiskMagic || hdr.version != kSpirvDiskVersion ||
                        hdr.kind < 1u || hdr.kind > 3u || hdr.payload_bytes == 0u ||
                        hdr.payload_bytes > kMaxCacheRecordBytes ||
                        off + sizeof(DiskRecHdr) + hdr.payload_bytes > total_bytes) {
                        break;
                    }
                    const SpirvKey128 key{hdr.k0, hdr.k1};
                    const DiskIndexLoc loc{off + sizeof(DiskRecHdr), hdr.payload_bytes, hdr.checksum};
                    if (hdr.kind == 1u) { gfx_idx[key].push_back(loc); ++gfx_cnt; }
                    else if (hdr.kind == 2u) { comp_idx[key].push_back(loc); ++comp_cnt; }
                    else if (hdr.kind == 3u) { mesh_idx[key].push_back(loc); ++gfx_cnt; }
                    if (idx_fd >= 0) {
                        DiskIdxRec ir{hdr.kind, hdr.payload_bytes, loc.payload_off, hdr.checksum, hdr.k0, hdr.k1};
                        if (::pwrite(idx_fd, &ir, sizeof(ir), static_cast<off_t>(idx_end)) ==
                            static_cast<ssize_t>(sizeof(ir))) {
                            idx_end += sizeof(ir);
                        }
                    }
                    off += sizeof(DiskRecHdr) + hdr.payload_bytes;
                }
                write_end = off;
            }
        }
        const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
        platform::Log("spirv_cache: indexed %zu graphics + %zu compute shaders in %.1f ms (%.1f MiB on disk)",
                      gfx_cnt, comp_cnt, ms, static_cast<double>(total_bytes) / (1024.0 * 1024.0));
    }

    bool FlushLocked(const char* reason) {
        if (pending.empty() || rw_fd < 0) return false;
        auto append = [](int fd, const void* ptr, size_t bytes, uint64_t offset) {
            const uint8_t* data = static_cast<const uint8_t*>(ptr);
            for (size_t sent = 0u; sent < bytes;) {
                const ssize_t n = ::pwrite(fd, data + sent, bytes - sent, static_cast<off_t>(offset + sent));
                if (n <= 0) return false;
                sent += static_cast<size_t>(n);
            }
            return true;
        };
        if (!pending.WriteTo([&](const uint8_t* src, size_t n, size_t off) {
                return append(rw_fd, src, n, write_end + off);
            })) {
            platform::Log("spirv_cache: %s append failed", reason);
            return false;
        }
        write_end += pending.size();
        const size_t idx_bytes = pending_index.size() * sizeof(DiskIdxRec);
        if (idx_fd >= 0 && append(idx_fd, pending_index.data(), idx_bytes, idx_end)) {
            idx_end += idx_bytes;
        } else if (idx_fd >= 0) {
            (void)::close(idx_fd);
            idx_fd = -1;
        }
        platform::Log("spirv_cache: saved %zu records (%zu KiB) at %s, deferred by cap=%u",
                      pending_index.size(), pending.size() / 1024u, reason, overflow);
        pending.Clear();
        std::vector<DiskIdxRec>().swap(pending_index);
        overflow = 0u;
        return true;
    }

    static bool CompressRecord(const std::vector<uint8_t>& payload,
                               std::vector<uint8_t>& out_buf, uint64_t& out_csum) {
        if (payload.empty()) return false;
        const size_t bound = ZSTD_compressBound(payload.size());
        if (bound > 0u && bound <= kMaxCacheRecordBytes) {
            out_buf.resize(bound);
            const size_t csz = ZSTD_compress(out_buf.data(), out_buf.size(),
                                             payload.data(), payload.size(), 1);
            if (!ZSTD_isError(csz) && csz > 0u && csz < payload.size()) {
                out_buf.resize(csz);
                out_csum = ChecksumPayload(out_buf.data(), out_buf.size());
                return true;
            }
        }
        out_buf = payload;
        out_csum = ChecksumPayload(out_buf.data(), out_buf.size());
        return true;
    }

    void StageCompressedLocked(uint32_t kind, const SpirvKey128& key,
                               const std::vector<uint8_t>& store_buf, uint64_t csum) {
        if (rw_fd < 0 || store_buf.empty()) return;
        const size_t store_sz = store_buf.size();
        DiskRecHdr hdr{};
        hdr.magic = kSpirvDiskMagic;
        hdr.version = kSpirvDiskVersion;
        hdr.kind = kind;
        hdr.payload_bytes = static_cast<uint32_t>(store_sz);
        hdr.checksum = csum;
        hdr.k0 = key.k0;
        hdr.k1 = key.k1;
        const uint64_t payload_off = write_end + pending.size() + sizeof(hdr);
        if (pending_index.size() >= 32768u ||
            payload_off + store_sz > static_cast<uint64_t>(kSpirvDiskCapBytes) ||
            !pending.Append(&hdr, sizeof(hdr), store_buf.data(), store_sz)) {
            ++overflow;
            return;
        }
        const DiskIndexLoc loc{payload_off, hdr.payload_bytes, hdr.checksum};
        if (warm) warm->Remember(loc);
        pending_index.push_back({kind, hdr.payload_bytes, payload_off, hdr.checksum, key.k0, key.k1});
        if (kind == 1u) gfx_idx[key].push_back(loc);
        else if (kind == 2u) comp_idx[key].push_back(loc);
        else if (kind == 3u) mesh_idx[key].push_back(loc);
    }

    static std::vector<uint8_t> SerializeGfxPayload(const std::vector<CachedEnvProbe>& probes,
                                                    const Switch2GraphicsSpirvPair& pair) {
        std::vector<uint8_t> pay;
        pay.reserve(4096u);
        WriteVec(pay, probes);
        WriteVec(pay, pair.vs_spirv);
        WriteVec(pay, pair.gs_spirv);
        WriteVec(pay, pair.fs_spirv);
        WriteVec(pay, pair.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(pair.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : pair.handle_programs) WriteVec(pay, hp);
        WritePod(pay, pair.vs_cbuf_mask);
        WritePod(pay, pair.gs_cbuf_mask);
        WritePod(pay, pair.fs_cbuf_mask);
        WriteRaw(pay, pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
        WriteRaw(pay, pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
        WriteRaw(pay, pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
        WritePod(pay, pair.frag_color_mask);
        const bool has_tess = !pair.tcs_spirv.empty() || !pair.tes_spirv.empty();
        const uint8_t flags = (pair.uses_render_area ? 1u : 0u) |
                              (pair.uses_rescaling ? 2u : 0u) |
                              (pair.split_descriptor_sets ? kGfxSplitDescriptorSets : 0u) |
                              kBoundedGraphicsFootprint | kHasDescriptorArrayStride |
                              kHasTextureTypes | kHasImageReadWrite |
                              (has_tess ? kHasTessStages : 0u);
        WritePod(pay, flags);
        WritePod(pay, pair.ptr_list_fill);
        if (has_tess) {
            WriteVec(pay, pair.tcs_spirv);
            WriteVec(pay, pair.tes_spirv);
            WritePod(pay, pair.tcs_invocations);
            WritePod(pay, pair.tcs_cbuf_mask);
            WritePod(pay, pair.tes_cbuf_mask);
            WriteRaw(pay, pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes));
            WriteRaw(pay, pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
        }
        return pay;
    }

    static bool DecodeGfxRest(Reader& rd, const ShaderEnvContext* env_ctx,
                              Switch2GraphicsSpirvPair& pair) {
        uint32_t hp_cnt = 0u;
        bool ok = rd.ReadVec(pair.vs_spirv) &&
                  rd.ReadVec(pair.gs_spirv) &&
                  rd.ReadVec(pair.fs_spirv) &&
                  rd.ReadVec(pair.bindings, 1024u) &&
                  rd.ReadPod(hp_cnt) && hp_cnt <= 256u;
        if (ok) {
            pair.handle_programs.resize(hp_cnt);
            for (uint32_t i = 0u; i < hp_cnt && ok; ++i) {
                ok = rd.ReadVec(pair.handle_programs[i], 4096u);
            }
        }
        uint8_t flags = 0u;
        ok = ok && rd.ReadPod(pair.vs_cbuf_mask) && rd.ReadPod(pair.gs_cbuf_mask) &&
             rd.ReadPod(pair.fs_cbuf_mask) &&
             rd.ReadRaw(pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes)) &&
             rd.ReadRaw(pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes)) &&
             rd.ReadRaw(pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes)) &&
             rd.ReadPod(pair.frag_color_mask) && rd.ReadPod(flags) &&
             rd.ReadPod(pair.ptr_list_fill);
        if (ok && (flags & kHasTessStages) != 0u) {
            ok = rd.ReadVec(pair.tcs_spirv) &&
                 rd.ReadVec(pair.tes_spirv) &&
                 rd.ReadPod(pair.tcs_invocations) &&
                 rd.ReadPod(pair.tcs_cbuf_mask) &&
                 rd.ReadPod(pair.tes_cbuf_mask) &&
                 rd.ReadRaw(pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes)) &&
                 rd.ReadRaw(pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
        }
        if (!ok) return false;
        if (!(flags & kBoundedGraphicsFootprint)) return false;
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : pair.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) &&
            (SpirvUses2dArrayImage(pair.vs_spirv) || SpirvUses2dArrayImage(pair.gs_spirv) ||
             SpirvUses2dArrayImage(pair.fs_spirv))) {
            return false;
        }
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : pair.bindings) {
                if (b.type == 3u) return false;
            }
        }
        pair.uses_render_area = (flags & 1u) != 0u;
        pair.uses_rescaling = (flags & 2u) != 0u;
        pair.split_descriptor_sets = (flags & kGfxSplitDescriptorSets) != 0u;
        pair.uses_bindless_tic_heap =
            SpirvUsesDescriptorSet2(pair.vs_spirv) || SpirvUsesDescriptorSet2(pair.tcs_spirv) ||
            SpirvUsesDescriptorSet2(pair.tes_spirv) || SpirvUsesDescriptorSet2(pair.gs_spirv) ||
            SpirvUsesDescriptorSet2(pair.fs_spirv);
        pair.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
        pair.xfb_layout_hash = (env_ctx && env_ctx->has_xfb) ? env_ctx->xfb_layout_hash : 0ull;
        pair.xfb_raster_discard = (env_ctx && env_ctx->has_xfb && env_ctx->xfb_raster_discard);
        pair.ok = !pair.vs_spirv.empty();
        return pair.ok;
    }

    static std::vector<uint8_t> SerializeCompPayload(const std::vector<CachedEnvProbe>& probes,
                                                     const Switch2SpirvOutput& out) {
        std::vector<uint8_t> pay;
        pay.reserve(4096u);
        WriteVec(pay, probes);
        WriteVec(pay, out.spirv);
        WriteVec(pay, out.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(out.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : out.handle_programs) WriteVec(pay, hp);
        WritePod(pay, out.cbuf_mask);
        WriteRaw(pay, out.cbuf_used_sizes, sizeof(out.cbuf_used_sizes));
        WritePod(pay, out.ssbo_count);
        WritePod(pay, out.texture_count);
        WritePod(pay, out.image_count);
        WritePod(pay, out.native_insns);
        WritePod(pay, out.lowered_insns);
        const uint8_t flags = (out.uses_render_area ? 1u : 0u) |
                              (out.uses_rescaling ? 2u : 0u) |
                              (out.uses_hmma ? (4u | kBoundedGraphicsFootprint) : 0u) |
                              kHasDescriptorArrayStride | kHasTextureTypes |
                              kHasImageReadWrite |
                              (out.batch_transfer.valid ? kHasTessStages : 0u);
        WritePod(pay, flags);
        WritePod(pay, out.ptr_list_fill);
        if (out.batch_transfer.valid) {
            WritePod(pay, out.batch_transfer);
        }
        return pay;
    }

    static bool DecodeCompRest(Reader& rd, Switch2SpirvOutput& out) {
        uint32_t hp_cnt = 0u;
        bool ok = rd.ReadVec(out.spirv) &&
                  rd.ReadVec(out.bindings, 1024u) &&
                  rd.ReadPod(hp_cnt) && hp_cnt <= 256u;
        if (ok) {
            out.handle_programs.resize(hp_cnt);
            for (uint32_t i = 0u; i < hp_cnt && ok; ++i) {
                ok = rd.ReadVec(out.handle_programs[i], 4096u);
            }
        }
        uint8_t flags = 0u;
        ok = ok && rd.ReadPod(out.cbuf_mask) &&
             rd.ReadRaw(out.cbuf_used_sizes, sizeof(out.cbuf_used_sizes)) &&
             rd.ReadPod(out.ssbo_count) && rd.ReadPod(out.texture_count) &&
             rd.ReadPod(out.image_count) && rd.ReadPod(out.native_insns) &&
             rd.ReadPod(out.lowered_insns) && rd.ReadPod(flags) &&
             rd.ReadPod(out.ptr_list_fill);
        if (ok && (flags & kHasTessStages) != 0u) {
            ok = rd.ReadPod(out.batch_transfer);
        }
        if (!ok) return false;
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : out.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) && SpirvUses2dArrayImage(out.spirv)) return false;
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : out.bindings) {
                if (b.type == 3u) return false;
            }
        }
        out.uses_render_area = (flags & 1u) != 0u;
        out.uses_rescaling = (flags & 2u) != 0u;
        out.uses_hmma = (flags & 4u) != 0u;
        if (out.uses_hmma && !(flags & kBoundedGraphicsFootprint)) return false;
        out.uses_bindless_tic_heap = SpirvUsesDescriptorSet2(out.spirv);
        out.ok = !out.spirv.empty();
        return out.ok;
    }

    static std::vector<uint8_t> SerializeMeshPayload(const std::vector<CachedEnvProbe>& probes,
                                                     const Switch2MeshSpirvBundle& bundle) {
        std::vector<uint8_t> pay;
        pay.reserve(8192u);
        WriteVec(pay, probes);
        const uint8_t flags = (bundle.has_task ? 1u : 0u) |
                              (bundle.uses_render_area ? 2u : 0u) |
                              (bundle.uses_rescaling ? 4u : 0u) |
                              kBoundedGraphicsFootprint | kHasDescriptorArrayStride |
                              kHasTextureTypes | kHasImageReadWrite |
                              (bundle.split_descriptor_sets ? kMeshSplitDescriptorSets : 0u);
        WritePod(pay, flags);
        WriteVec(pay, bundle.task_cs_spirv);
        WriteVec(pay, bundle.dist_cs_spirv);
        WriteVec(pay, bundle.mesh_cs_spirv);
        WriteVec(pay, bundle.emul_vs_spirv);
        WriteVec(pay, bundle.fs_spirv);
        WriteVec(pay, bundle.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(bundle.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : bundle.handle_programs) WriteVec(pay, hp);
        WritePod(pay, bundle.output_binding);
        WritePod(pay, bundle.block_words);
        WritePod(pay, bundle.max_primitives);
        WritePod(pay, bundle.primitive_vertices);
        WritePod(pay, bundle.topology);
        WritePod(pay, bundle.payload_stride);
        WritePod(pay, bundle.frag_color_mask);
        WriteRaw(pay, bundle.cbuf_sizes, sizeof(bundle.cbuf_sizes));
        return pay;
    }

    static bool DecodeMeshRest(Reader& rd, const ShaderEnvContext* env_ctx,
                               Switch2MeshSpirvBundle& out) {
        uint8_t flags = 0u;
        if (!rd.ReadPod(flags) || !(flags & kBoundedGraphicsFootprint)) return false;
        out.has_task = (flags & 1u) != 0u;
        out.uses_render_area = (flags & 2u) != 0u;
        out.uses_rescaling = (flags & 4u) != 0u;
        out.split_descriptor_sets = (flags & kMeshSplitDescriptorSets) != 0u;
        if (!rd.ReadVec(out.task_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.dist_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.mesh_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.emul_vs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.fs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.bindings, 2048u)) return false;
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : out.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) &&
            (SpirvUses2dArrayImage(out.task_cs_spirv) ||
             SpirvUses2dArrayImage(out.mesh_cs_spirv) ||
             SpirvUses2dArrayImage(out.fs_spirv))) {
            return false;
        }
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : out.bindings) {
                if (b.type == 3u) return false;
            }
        }
        uint32_t hp_cnt = 0u;
        if (!rd.ReadPod(hp_cnt) || hp_cnt > 2048u) return false;
        out.handle_programs.resize(hp_cnt);
        for (uint32_t i = 0u; i < hp_cnt; ++i) {
            if (!rd.ReadVec(out.handle_programs[i], 4096u)) return false;
        }
        if (!rd.ReadPod(out.output_binding) || !rd.ReadPod(out.block_words) ||
            !rd.ReadPod(out.max_primitives) || !rd.ReadPod(out.primitive_vertices) ||
            !rd.ReadPod(out.topology) || !rd.ReadPod(out.payload_stride) ||
            !rd.ReadPod(out.frag_color_mask) ||
            !rd.ReadRaw(out.cbuf_sizes, sizeof(out.cbuf_sizes))) {
            return false;
        }
        out.uses_bindless_tic_heap =
            SpirvUsesDescriptorSet2(out.task_cs_spirv) ||
            SpirvUsesDescriptorSet2(out.mesh_cs_spirv) ||
            SpirvUsesDescriptorSet2(out.fs_spirv);
        out.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
        out.ok = !out.mesh_cs_spirv.empty() && !out.emul_vs_spirv.empty() && !out.fs_spirv.empty() &&
                 (!out.has_task || (!out.task_cs_spirv.empty() && !out.dist_cs_spirv.empty()));
        return out.ok;
    }
};

SpirvDiskCache::SpirvDiskCache() : impl_(new Impl()) {}
SpirvDiskCache::~SpirvDiskCache() { delete impl_; }

SpirvDiskCache& SpirvDiskCache::Instance() {
    static SpirvDiskCache inst;
    return inst;
}

void SpirvDiskCache::SetCacheDirectory(std::string_view dir) {
    MutexGuard lk(impl_->mtx);
    impl_->CloseLocked();
    impl_->cache_dir.assign(dir);
}

void SpirvDiskCache::ResetForTests() {
    MutexGuard lk(impl_->mtx);
    impl_->CloseLocked();
    impl_->hits = 0ull;
    impl_->misses = 0ull;
}

void SpirvDiskCache::Preload() {
    MutexGuard lk(impl_->mtx);
    impl_->EnsureLoadedLocked();
}

void SpirvDiskCache::StartWarmup(uint64_t program_id) {
    MutexGuard lk(impl_->mtx);
    if (!program_id || impl_->warm) return;
#ifndef MARIACHII_HOST_BUILD
    if (!HOT_PARAM(spirv_prewarm)) return;
#endif
    impl_->EnsureLoadedLocked();
    if (impl_->rw_fd < 0 || impl_->cache_dir.empty()) return;
    impl_->warm.reset(new (std::nothrow) SpirvPrewarm());
    std::snprintf(impl_->warm_path, sizeof(impl_->warm_path),
                  "%s/reads_%016llx_v6.idx", impl_->cache_dir.c_str(),
                  static_cast<unsigned long long>(program_id));
    if (!impl_->warm || !impl_->warm->Load(impl_->warm_path)) return;
    const auto bind = [&](const auto& index) {
        for (const auto& bucket : index) {
            for (const auto& loc : bucket.second) {
                impl_->warm->Validate(loc, impl_->write_end);
            }
        }
    };
    bind(impl_->gfx_idx);
    bind(impl_->comp_idx);
    bind(impl_->mesh_idx);
    impl_->warm_running = pthread_create(&impl_->warm_thread, nullptr, [](void* opaque) -> void* {
        auto& self = *static_cast<Impl*>(opaque);
#ifndef MARIACHII_HOST_BUILD
        (void)scePthreadSetaffinity(pthread_self(), sched::kBgAcoCpuMasks[1]);
        (void)scePthreadSetprio(pthread_self(), sched::kPrioBgAco + 8);
#endif
        const uint64_t start = platform::NowNs();
        auto can_warm = [&]() {
#ifndef MARIACHII_HOST_BUILD
            uint64_t avail = 0;
            return HOT_PARAM(spirv_prewarm) &&
                   platform::NowNs() - start < 90'000'000'000ull &&
                   (!platform::GetCachedDmStats(&avail) || avail >= (2048ull << 20));
#else
            return platform::NowNs() - start < 90'000'000'000ull;
#endif
        };
        self.warm->Follow(
            [&](const DiskIndexLoc& loc, std::vector<uint8_t>& buf, size_t limit) {
                if (!can_warm()) {
                    self.warm->Stop();
                    return false;
                }
                return Impl::ReadPayload(loc, buf, self.rw_fd, nullptr, limit);
            },
            [&]() {
                if (!can_warm()) return false;
                usleep(25'000);
                return true;
            });
        platform::Log("spirv_cache: preloaded %zu validated records over %.1f ms",
                      self.warm->Prepared(),
                      static_cast<double>(platform::NowNs() - start) / 1e6);
        return nullptr;
    }, impl_) == 0;
}

void SpirvDiskCache::Flush() {
    MutexGuard lk(impl_->mtx);
    impl_->FinishWarmupLocked();
    (void)impl_->FlushLocked("shutdown");
}

bool SpirvDiskCache::FlushIfPending(size_t min_records) {
    MutexGuard lk(impl_->mtx);
    if (impl_->warm_running || impl_->pending.empty() ||
        impl_->pending_index.size() < min_records) {
        return false;
    }
    return impl_->FlushLocked("load-screen");
}

bool SpirvDiskCache::LookupGfx(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                               Switch2GraphicsSpirvPair* out, bool count_miss) {
    MutexGuard lk(impl_->mtx);
    impl_->EnsureLoadedLocked();
    auto it = impl_->gfx_idx.find(key);
    if (it == impl_->gfx_idx.end() || impl_->rw_fd < 0) {
        if (count_miss) impl_->RecordStatLocked(false);
        return false;
    }
    std::vector<uint8_t> buf;
    for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
        if (!impl_->ReadPayloadLocked(*where, buf)) continue;
        Reader rd{buf.data(), buf.size()};
        std::vector<CachedEnvProbe> probes;
        if (!rd.ReadVec(probes, 1024u)) continue;
        if (!VerifyCachedProbes(probes, env_ctx, false)) continue;
        Switch2GraphicsSpirvPair pair{};
        if (Impl::DecodeGfxRest(rd, env_ctx, pair)) {
            ApplyProbeCbufFootprints(probes, pair);
            *out = std::move(pair);
            impl_->RecordStatLocked(true);
            return true;
        }
    }
    if (count_miss) impl_->RecordStatLocked(false);
    return false;
}

void SpirvDiskCache::StoreGfx(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                              const Switch2GraphicsSpirvPair& pair) {
    {
        MutexGuard lk(impl_->mtx);
        impl_->EnsureLoadedLocked();
        if (impl_->rw_fd < 0) return;
    }
    std::vector<uint8_t> compressed;
    uint64_t csum = 0ull;
    if (!Impl::CompressRecord(Impl::SerializeGfxPayload(probes, pair), compressed, csum)) return;
    MutexGuard lk(impl_->mtx);
    impl_->StageCompressedLocked(1u, key, compressed, csum);
}

bool SpirvDiskCache::LookupComp(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                Switch2SpirvOutput* out, bool count_miss, bool* out_from_ram) {
    MutexGuard lk(impl_->mtx);
    impl_->EnsureLoadedLocked();
    if (auto rit = impl_->comp_ram.find(key); rit != impl_->comp_ram.end()) {
        for (const auto& entry : rit->second) {
            if (VerifyCachedProbes(entry.probes, env_ctx, true)) {
                *out = entry.out;
                if (out_from_ram) *out_from_ram = true;
                impl_->RecordStatLocked(true);
                return true;
            }
        }
    }
    auto it = impl_->comp_idx.find(key);
    if (it == impl_->comp_idx.end() || impl_->rw_fd < 0) {
        if (count_miss) impl_->RecordStatLocked(false);
        return false;
    }
    std::vector<uint8_t> buf;
    for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
        if (!impl_->ReadPayloadLocked(*where, buf)) continue;
        Reader rd{buf.data(), buf.size()};
        std::vector<CachedEnvProbe> probes;
        if (!rd.ReadVec(probes, 1024u)) continue;
        if (!VerifyCachedProbes(probes, env_ctx, true)) continue;
        Switch2SpirvOutput res{};
        if (Impl::DecodeCompRest(rd, res)) {
            PopulateSsboProbeMetadata(probes, res);
            const size_t spv_bytes = res.spirv.size() * sizeof(uint32_t);
            if (impl_->comp_ram_count < 256u && spv_bytes <= 256u * 1024u &&
                impl_->comp_ram_bytes + spv_bytes <= 4u * 1024u * 1024u) {
                impl_->comp_ram[key].push_back({std::move(probes), res});
                ++impl_->comp_ram_count;
                impl_->comp_ram_bytes += spv_bytes;
            }
            *out = std::move(res);
            if (out_from_ram) *out_from_ram = false;
            impl_->RecordStatLocked(true);
            return true;
        }
    }
    if (count_miss) impl_->RecordStatLocked(false);
    return false;
}

void SpirvDiskCache::StoreComp(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                               const Switch2SpirvOutput& out) {
    bool disk_active = false;
    {
        MutexGuard lk(impl_->mtx);
        impl_->EnsureLoadedLocked();
        disk_active = (impl_->rw_fd >= 0);
    }
    std::vector<uint8_t> compressed;
    uint64_t csum = 0ull;
    const bool have_c = disk_active &&
                        Impl::CompressRecord(Impl::SerializeCompPayload(probes, out), compressed, csum);
    MutexGuard lk(impl_->mtx);
    if (have_c) impl_->StageCompressedLocked(2u, key, compressed, csum);
    const size_t spv_bytes = out.spirv.size() * sizeof(uint32_t);
    if (impl_->comp_ram_count < 256u && spv_bytes <= 256u * 1024u &&
        impl_->comp_ram_bytes + spv_bytes <= 4u * 1024u * 1024u) {
        impl_->comp_ram[key].push_back({std::move(probes), out});
        ++impl_->comp_ram_count;
        impl_->comp_ram_bytes += spv_bytes;
    }
}

bool SpirvDiskCache::LookupMesh(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                                Switch2MeshSpirvBundle* out, bool count_miss) {
    MutexGuard lk(impl_->mtx);
    impl_->EnsureLoadedLocked();
    auto it = impl_->mesh_idx.find(key);
    if (it == impl_->mesh_idx.end() || impl_->rw_fd < 0) {
        if (count_miss) impl_->RecordStatLocked(false);
        return false;
    }
    std::vector<uint8_t> buf;
    for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
        if (!impl_->ReadPayloadLocked(*where, buf)) continue;
        Reader rd{buf.data(), buf.size()};
        std::vector<CachedEnvProbe> probes;
        if (!rd.ReadVec(probes, 1024u)) continue;
        if (!VerifyCachedProbes(probes, env_ctx, false)) continue;
        Switch2MeshSpirvBundle res{};
        if (Impl::DecodeMeshRest(rd, env_ctx, res)) {
            *out = std::move(res);
            impl_->RecordStatLocked(true);
            return true;
        }
    }
    if (count_miss) impl_->RecordStatLocked(false);
    return false;
}

void SpirvDiskCache::StoreMesh(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                               const Switch2MeshSpirvBundle& bundle) {
    {
        MutexGuard lk(impl_->mtx);
        impl_->EnsureLoadedLocked();
        if (impl_->rw_fd < 0) return;
    }
    std::vector<uint8_t> compressed;
    uint64_t csum = 0ull;
    if (!Impl::CompressRecord(Impl::SerializeMeshPayload(probes, bundle), compressed, csum)) return;
    MutexGuard lk(impl_->mtx);
    impl_->StageCompressedLocked(3u, key, compressed, csum);
}

// -----------------------------------------------------------------------------
// High-Level Cached Compilation Wrappers
// -----------------------------------------------------------------------------
Switch2SpirvOutput CachedCompileCompute(const CompileInput& input, CompileComputeFn compile_fn) {
    if (!compile_fn) {
        Switch2SpirvOutput bad{};
        std::snprintf(bad.error, sizeof(bad.error), "null compute compiler");
        return bad;
    }
    size_t measured = MeasureProgramBytes(input.program);
    if (measured == 0u && input.program.Valid() && input.program.size <= (1u << 20)) {
        measured = input.program.size;
    }
    const bool cacheable = input.program.Valid() && input.abi.Compatible() && measured > 0u;
    SpirvKey128 dkey{};
    if (cacheable) {
        dkey = BuildComputeCacheKey(input.program, input.abi, input.env,
                                      input.program.bytes, measured);
        Switch2SpirvOutput cached{};
        if (SpirvDiskCache::Instance().LookupComp(dkey, input.env, &cached)) {
            return cached;
        }
    }
    const uint64_t t0 = platform::NowNs();
    Switch2SpirvOutput out = compile_fn(input);
    if (out.ok) {
        RecordCsSassCompile(platform::NowNs() - t0);
        if (cacheable) {
            std::vector<CachedEnvProbe> probes;
            CollectEnvProbesForBindings(out.bindings, input.env, &probes);
            PopulateSsboProbeMetadata(probes, out);
            SpirvDiskCache::Instance().StoreComp(dkey, std::move(probes), out);
        }
    }
    return out;
}

Switch2GraphicsSpirvPair CachedCompileGraphicsPair(
    const uint8_t* memory, uint64_t vs_cpu, uint64_t vs_gpu, uint64_t fs_cpu, uint64_t fs_gpu,
    const ShaderEnvContext* env, uint64_t gs_cpu, uint64_t gs_gpu, uint64_t tcs_cpu,
    uint64_t tcs_gpu, uint64_t tes_cpu, uint64_t tes_gpu, CompileGraphicsFn compile_fn) {
    Switch2GraphicsSpirvPair pair{};
    if (!compile_fn) {
        std::snprintf(pair.error, sizeof(pair.error), "null graphics compiler");
        return pair;
    }
    const ShaderEnvContext safe_env = env ? *env : ShaderEnvContext{};
    std::vector<uint8_t> vs_buf, tcs_buf, tes_buf, gs_buf, fs_buf;
    size_t vs_meas = 0u, tcs_meas = 0u, tes_meas = 0u, gs_meas = 0u, fs_meas = 0u;
    const ProgramView vs = LinearizeProgramView(memory, vs_cpu, vs_gpu, ProgramStage::Vertex, &safe_env, vs_buf, &vs_meas);
    const ProgramView tcs = (tcs_gpu != 0ull || tcs_cpu != 0ull)
                                ? LinearizeProgramView(memory, tcs_cpu, tcs_gpu, ProgramStage::TessControl, &safe_env, tcs_buf, &tcs_meas)
                                : ProgramView{};
    const ProgramView tes = (tes_gpu != 0ull || tes_cpu != 0ull)
                                ? LinearizeProgramView(memory, tes_cpu, tes_gpu, ProgramStage::TessEvaluation, &safe_env, tes_buf, &tes_meas)
                                : ProgramView{};
    const ProgramView gs = (gs_gpu != 0ull || gs_cpu != 0ull)
                               ? LinearizeProgramView(memory, gs_cpu, gs_gpu, ProgramStage::Geometry, &safe_env, gs_buf, &gs_meas)
                               : ProgramView{};
    const ProgramView fs = (fs_gpu != 0ull || fs_cpu != 0ull)
                               ? LinearizeProgramView(memory, fs_cpu, fs_gpu, ProgramStage::Fragment, &safe_env, fs_buf, &fs_meas)
                               : ProgramView{};

    if (!vs.Valid() || ((tcs_cpu || tcs_gpu) && !tcs.Valid()) ||
        ((tes_cpu || tes_gpu) && !tes.Valid()) || (tcs.Valid() != tes.Valid()) ||
        ((gs_cpu || gs_gpu) && !gs.Valid()) || ((fs_cpu || fs_gpu) && !fs.Valid())) {
        std::snprintf(pair.error, sizeof(pair.error), "invalid graphics program mapping");
        return pair;
    }

    const size_t vs_sz = vs_meas ? vs_meas : MeasureProgramBytes(vs);
    const size_t tcs_sz = tcs.Valid() ? (tcs_meas ? tcs_meas : MeasureProgramBytes(tcs)) : 0u;
    const size_t tes_sz = tes.Valid() ? (tes_meas ? tes_meas : MeasureProgramBytes(tes)) : 0u;
    const size_t gs_sz = gs.Valid() ? (gs_meas ? gs_meas : MeasureProgramBytes(gs)) : 0u;
    const size_t fs_sz = fs.Valid() ? (fs_meas ? fs_meas : MeasureProgramBytes(fs)) : 0u;
    const bool cacheable =
        vs_sz > 0u && (!tcs.Valid() || (tcs_sz > 0u && tes_sz > 0u)) &&
        (!gs.Valid() || gs_sz > 0u) && (!fs.Valid() || fs_sz > 0u);

    SpirvKey128 dkey{};
    if (cacheable) {
        dkey = BuildGraphicsCacheKey(vs, tcs, tes, gs, fs, safe_env,
                                       vs.bytes, vs_sz, tcs.bytes, tcs_sz,
                                       tes.bytes, tes_sz, gs.bytes, gs_sz, fs.bytes, fs_sz);
        bool first_use = false;
        if (StageRamCache::Instance().LookupGfxPair(dkey, &safe_env, &pair, &first_use)) {
#ifndef MARIACHII_PUBLIC_BUILD
            // Only persist a launch candidate once a real draw requests its exact key.
            if (first_use) {
                SpirvDiskCache::Instance().StoreGfx(dkey, {}, pair);
                platform::Log("launch_shaders: first use of prepared pair");
            }
#endif
            return pair;
        }
        if (SpirvDiskCache::Instance().LookupGfx(dkey, &safe_env, &pair)) {
            std::vector<CachedEnvProbe> probes;
            CollectEnvProbesForBindings(pair.bindings, &safe_env, &probes);
            StageRamCache::Instance().StoreGfxPair(dkey, probes, pair);
            return pair;
        }
    }

    const uint64_t t0 = platform::NowNs();
    pair = compile_fn(vs, tcs, tes, gs, fs, safe_env);
    if (pair.ok) {
        RecordGfxSassCompile(platform::NowNs() - t0);
        if (cacheable) {
            std::vector<CachedEnvProbe> probes;
            CollectEnvProbesForBindings(pair.bindings, &safe_env, &probes);
            StageRamCache::Instance().StoreGfxPair(dkey, probes, pair);
            SpirvDiskCache::Instance().StoreGfx(dkey, std::move(probes), pair);
        }
    }
    return pair;
}

Switch2MeshSpirvBundle CachedCompileMeshBundle(
    const uint8_t* memory, uint64_t task_cpu, uint64_t task_gpu, uint64_t mesh_cpu,
    uint64_t mesh_gpu, uint64_t fs_cpu, uint64_t fs_gpu, const ShaderEnvContext* env,
    CompileMeshFn compile_fn) {
    Switch2MeshSpirvBundle bundle{};
    if (!compile_fn) {
        std::snprintf(bundle.error, sizeof(bundle.error), "null mesh compiler");
        return bundle;
    }
    if (!memory || mesh_cpu < 0x100000ull || mesh_cpu >= 0x4000000000ull ||
        fs_cpu < 0x100000ull || fs_cpu >= 0x4000000000ull) {
        std::snprintf(bundle.error, sizeof(bundle.error), "invalid mesh/fs cpu_va");
        return bundle;
    }
    const bool has_task = (task_gpu != 0ull && task_cpu >= 0x100000ull && task_cpu < 0x4000000000ull);
    const ShaderEnvContext safe_env = env ? *env : ShaderEnvContext{};
    std::vector<uint8_t> task_buf, mesh_buf, fs_buf;
    size_t task_meas = 0u, mesh_meas = 0u, fs_meas = 0u;
    const ProgramView task = has_task
                                 ? LinearizeProgramView(memory, task_cpu, task_gpu, ProgramStage::Task, &safe_env, task_buf, &task_meas)
                                 : ProgramView{};
    const ProgramView mesh = LinearizeProgramView(memory, mesh_cpu, mesh_gpu, ProgramStage::Mesh, &safe_env, mesh_buf, &mesh_meas);
    const ProgramView fs = LinearizeProgramView(memory, fs_cpu, fs_gpu, ProgramStage::Fragment, &safe_env, fs_buf, &fs_meas);
    if ((has_task && !task.Valid()) || !mesh.Valid() || !fs.Valid()) {
        std::snprintf(bundle.error, sizeof(bundle.error), "invalid mesh bundle mapping");
        return bundle;
    }

    const size_t task_sz = has_task ? (task_meas ? task_meas : MeasureProgramBytes(task)) : 0u;
    const size_t mesh_sz = mesh_meas ? mesh_meas : MeasureProgramBytes(mesh);
    const size_t fs_sz = fs_meas ? fs_meas : MeasureProgramBytes(fs);
    const bool cacheable = (!has_task || task_sz > 0u) && mesh_sz > 0u && fs_sz > 0u;

    SpirvKey128 dkey{};
    if (cacheable) {
        dkey = BuildMeshCacheKey(task, mesh, fs, safe_env,
                                 task.bytes, task_sz, mesh.bytes, mesh_sz, fs.bytes, fs_sz);
        if (StageRamCache::Instance().LookupMeshBundle(dkey, &safe_env, &bundle)) {
            return bundle;
        }
        if (SpirvDiskCache::Instance().LookupMesh(dkey, &safe_env, &bundle)) {
            std::vector<CachedEnvProbe> probes;
            CollectEnvProbesForBindings(bundle.bindings, &safe_env, &probes);
            StageRamCache::Instance().StoreMeshBundle(dkey, probes, bundle);
            return bundle;
        }
    }

    const uint64_t t0 = platform::NowNs();
    bundle = compile_fn(task, mesh, fs, safe_env);
    if (bundle.ok) {
        RecordMeshSassCompile(platform::NowNs() - t0);
        if (cacheable) {
            std::vector<CachedEnvProbe> probes;
            CollectEnvProbesForBindings(bundle.bindings, &safe_env, &probes);
            StageRamCache::Instance().StoreMeshBundle(dkey, probes, bundle);
            SpirvDiskCache::Instance().StoreMesh(dkey, std::move(probes), bundle);
        }
    }
    return bundle;
}

void PreloadSpirvDiskCache() { SpirvDiskCache::Instance().Preload(); }
void PrewarmSpirvDiskCache(uint64_t program_id) { SpirvDiskCache::Instance().StartWarmup(program_id); }
void FlushSpirvDiskCache() { SpirvDiskCache::Instance().Flush(); }
bool FlushSpirvDiskCacheIfPending(size_t min_records) {
    return SpirvDiskCache::Instance().FlushIfPending(min_records);
}
void ClearStageRamCache() { StageRamCache::Instance().Clear(); }

void NativeWorkerIrScratch::Reset() {
    temp_words.clear();
    temp_bytes.clear();
}

} // namespace mariachii::shader::native_cache

namespace mariachii::shader {

struct WorkerIrScratch : native_cache::NativeWorkerIrScratch {};

void Switch2MeshSpirvBundle::ResolveConstantRanges(uint32_t (&masks)[5],
                                                   uint32_t (&sizes)[5][18]) const {
    native_cache::ResolveMeshConstantRanges(*this, masks, sizes);
}

void SetHostShaderProfile(uint32_t max_subgroup_size, bool is_radv, uint32_t sg32_stages,
                          bool coop_hmma_16x8x16, bool coop_hmma_16x16x16,
                          bool maximal_reconvergence, uint32_t max_compute_shared_memory_size) {
    native_cache::SetHostShaderProfile(max_subgroup_size, is_radv, sg32_stages,
                                       coop_hmma_16x8x16, coop_hmma_16x16x16,
                                       maximal_reconvergence, max_compute_shared_memory_size);
}

void SetHostFloatControls(const HostFloatControls& fc) {
    native_cache::SetHostFloatControls(fc);
}

SpirvCompileStats GetSpirvCompileStats() {
    return native_cache::GetSpirvCompileStats();
}

void RewriteSpirvDescriptorSet(std::vector<uint32_t>& spv, uint32_t new_set) {
    native_cache::RewriteSpirvDescriptorSet(spv, new_set);
}

void PreloadSpirvDiskCache() {
    native_cache::PreloadSpirvDiskCache();
}

void PrewarmSpirvDiskCache(uint64_t program_id) {
    native_cache::PrewarmSpirvDiskCache(program_id);
}

void FlushSpirvDiskCache() {
    native_cache::FlushSpirvDiskCache();
}

bool FlushSpirvDiskCacheIfPending(size_t min_records) {
    return native_cache::FlushSpirvDiskCacheIfPending(min_records);
}

void ClearStageRamCache() {
    native_cache::ClearStageRamCache();
}

void WorkerIrScratchDeleter::operator()(WorkerIrScratch* p) const {
    delete p;
}

WorkerIrScratchPtr CreateWorkerIrScratch() {
    return WorkerIrScratchPtr(new (std::nothrow) WorkerIrScratch());
}

void ReleaseWorkerIrScratchMemory(WorkerIrScratch* scratch) {
    if (scratch != nullptr) {
        std::vector<uint32_t>().swap(scratch->temp_words);
        std::vector<uint8_t>().swap(scratch->temp_bytes);
    }
}

uint32_t EvalSwitch2HandleProgram(const std::vector<uint32_t>& code,
                                  uint32_t (*read_cbuf)(uint32_t cbuf_idx, uint32_t off, void* user),
                                  uint32_t (*read_ssbo)(uint32_t ssbo_idx, uint32_t off, void* user),
                                  void* user, uint32_t element) {
    return native_cache::EvalHandleProgram(code, read_cbuf, read_ssbo, user, element);
}

void ScanSwitch2HandleProgramCbufs(const std::vector<uint32_t>& code,
                                   uint32_t* io_cbuf_mask,
                                   uint32_t io_cbuf_sizes[18],
                                   bool* out_uses_ssbo) {
    native_cache::ScanHandleProgramCbufs(code, io_cbuf_mask, io_cbuf_sizes, out_uses_ssbo);
}

#if defined(MARIACHII_HOST_BUILD)
size_t MeasureProgram(const ProgramView& program, ProgramReadable readable, void* user) {
    return native_cache::MeasureProgramBytes(program, readable, user);
}
#endif

} // namespace mariachii::shader

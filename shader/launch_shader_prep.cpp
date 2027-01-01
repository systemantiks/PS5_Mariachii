// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/launch_shader_prep.h"

#ifndef MARIACHII_PUBLIC_BUILD
#include "platform/ps5/log.h"
#include "shader/native/graphics.h"
#include "shader/spirv_cache.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace mariachii::shader {
namespace {
using namespace native_cache;
constexpr size_t kMaxScan = 128u << 20;
constexpr size_t kWindow = 256u << 10;
constexpr size_t kMaxStage = 32u << 10;
constexpr size_t kMaxPairs = 128;
constexpr size_t kMaxOutput = 8u << 20;

uint32_t Word(const uint8_t* bytes) {
    uint32_t word;
    std::memcpy(&word, bytes, sizeof(word));
    return word;
}

// NVIDIA SPH type in [4:0], version in [9:5], shader type in [13:10].
// Restrict discovery to raster programs with position and color outputs.
bool Header(const uint8_t* bytes, bool fragment) {
    const auto word = Word(bytes);
    if (!(word & 0x3e0u)) return false;
    if (fragment) return (word & 0x3c1fu) == ((5u << 10) | 2u) && Word(bytes + 72);
    return (word & 0x3c1fu) == ((1u << 10) | 1u) && (bytes[53] & 0xf0u) == 0xf0u;
}

ProgramView Measure(std::span<const uint8_t> data, ProgramStage stage, ProgramIsa isa) {
    ProgramView view{data.data(), std::min(data.size(), kMaxStage), 0, isa, stage};
    if (!view.Valid()) return {};
    view.size = MeasureProgramBytes(view);
    if (!view.Valid() || view.size % view.InstructionSize()) return {};
    return view;
}

struct Preparation {
    const ShaderEnvContext& env;
    LaunchShaderMode mode;
    LaunchShaderProgress progress{};
    std::unordered_set<SpirvKey128, SpirvKey128Hash> seen;
    size_t output_bytes = 0;

    void Prepare(const ProgramView& vs, const ProgramView& fs) {
        // Proximity is only a hint. A draw must independently match both complete
        // programs, the host profile, shader ABI and graphics state to get a hit.
        const auto key = BuildGraphicsCacheKey(vs, {}, {}, {}, fs, env, vs.bytes, vs.size,
                                               nullptr, 0, nullptr, 0, nullptr, 0, fs.bytes, fs.size);
        if (!seen.insert(key).second) return;
        Switch2GraphicsSpirvPair pair;
        auto& ram = StageRamCache::Instance();
        const bool hit = ram.LookupGfxPair(key, &env, &pair) ||
                         SpirvDiskCache::Instance().LookupGfx(key, &env, &pair, false);
        if (hit && mode == LaunchShaderMode::UseCache) {
            ++progress.cached;
            return;
        }
        const auto start = platform::NowNs();
        pair = native::LinkGraphics({vs, {}, {}, {}, fs}, env);
        progress.compile_ns += platform::NowNs() - start;
        const size_t bytes = (pair.vs_spirv.size() + pair.fs_spirv.size()) * sizeof(uint32_t);
        // Direct uniforms are bound at draw time. Images, pointers and indexed
        // handles may specialize the shader from guest data unavailable here.
        const bool uniforms_only = std::all_of(pair.bindings.begin(), pair.bindings.end(),
            [](const auto& b) { return b.type == 0 && b.handle_program == UINT32_MAX; });
        if (!pair.ok || pair.vs_spirv.empty() || pair.fs_spirv.empty() ||
            !uniforms_only || !pair.handle_programs.empty() || pair.uses_bindless_tic_heap ||
            pair.ptr_list_fill.valid || bytes > kMaxOutput - output_bytes ||
            (!hit && !ram.StoreGfxPair(key, {}, pair, true))) {
            ++progress.skipped;
            return;
        }
        // The one-off test times the compiler even for hits. Never evict,
        // overwrite or duplicate the known-good pair in either cache.
        if (hit) ++progress.recompiled;
        output_bytes += bytes;
        ++progress.compiled;
    }
};
} // namespace

LaunchShaderProgress PrepareLaunchShaders(std::span<const LaunchShaderSource> sources,
    const ShaderEnvContext& env, const std::function<bool(const LaunchShaderProgress&)>& cancel,
    uint64_t budget_ns, LaunchShaderMode mode) {
    Preparation prep{env, mode, {}, {}, 0};
    auto& p = prep.progress;
    const uint64_t start = platform::NowNs();
    const auto stop = [&] {
        if (cancel && cancel(p)) p.cancelled = true;
        if (platform::NowNs() - start >= budget_ns || prep.seen.size() >= kMaxPairs ||
            prep.output_bytes >= kMaxOutput) p.limited = true;
        return p.cancelled || p.limited;
    };
    for (const auto& src : sources) p.total += std::min(src.size, kMaxScan - p.total);
    const auto isa = env.is_maxwell_sass ? ProgramIsa::Maxwell : ProgramIsa::Sm86;
    for (const auto& src : sources) {
        const size_t size = std::min(src.size, kMaxScan - p.bytes);
        if (!size && src.size) { p.limited = true; break; }
        std::vector<uint8_t> vertex;
        size_t next = 0;
        for (size_t off = 0; off < size;) {
            if (stop()) return p;
            const size_t step = std::min(kWindow, size - off);
            const size_t wanted = std::min(step + kMaxStage, size - off);
            const auto view = src.read(off, wanted);
            if (view.size() != wanted) {
                ++p.read_errors;
                p.unread_bytes += size - off;
                p.bytes += size - off;
                break;
            }
            // A lookahead allows a header or its code to straddle a read boundary.
            for (size_t i = next > off ? next - off : 0; i < step && i + 80 <= wanted; i += 4) {
                const auto* h = view.data() + i;
                const bool fragment = !vertex.empty() && Header(h, true);
                if (!fragment && !Header(h, false)) continue;
                if (stop()) return p;
                const auto stage = Measure(view.subspan(i), fragment ? ProgramStage::Fragment : ProgramStage::Vertex, isa);
                if (!stage.Valid()) continue;
                next = off + i + stage.size;
                if (fragment) {
                    prep.Prepare({vertex.data(), vertex.size(), 0, isa, ProgramStage::Vertex}, stage);
                    vertex.clear();
                } else {
                    vertex.assign(stage.bytes, stage.bytes + stage.size);
                }
                i += stage.size - 4;
            }
            p.bytes += step;
            off += step;
        }
        if (size < src.size) { p.limited = true; break; }
    }
    return p;
}

} // namespace mariachii::shader
#endif

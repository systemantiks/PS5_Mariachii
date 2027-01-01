// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/launch_shader_prep.h"
#include "shader/spirv_cache.h"
#include <spirv-tools/libspirv.hpp>

#include <cstdio>
#include <cstring>

using namespace mariachii::shader;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #condition); return false; } } while (0)

static void Program(uint8_t* data, bool fragment, bool maxwell) {
    const uint32_t header = (3u << 5) | (fragment ? (5u << 10) | 2u : (1u << 10) | 1u);
    std::memcpy(data, &header, 4);
    if (fragment) data[72] = 0x0f;
    else data[53] = 0xf0;
    if (maxwell) {
        const uint64_t body[] = {0x001f8000fc0007e0ull, 0xe30000000007000full};
        std::memcpy(data + 80, body, sizeof(body));
    } else {
        const uint32_t body[] = {0x0000794du, 0u, 0x03800000u, 0x000fea00u};
        std::memcpy(data + 128, body, sizeof(body));
    }
}

static bool Test(bool maxwell) {
    native_cache::StageRamCache::Instance().Clear();
    std::vector<uint8_t> memory(3u << 20);
    constexpr size_t start = 1u << 20;
    constexpr size_t vs = start + (256u << 10) - 4, fs = vs + 260;
    Program(memory.data() + vs, false, maxwell);
    Program(memory.data() + fs, true, maxwell);
    ShaderEnvContext env{};
    env.is_maxwell_sass = maxwell;
    env.has_vtx_attribs = true;
    env.has_tex_cb_slot = maxwell;
    env.abi.dynamic_vertex_input = true;
    env.abi.dynamic_blend = true;
    env.split_descriptor_sets = !maxwell;
    size_t reads = 0;
    LaunchShaderSource sources[] = {{512u << 10, [&](size_t pos, size_t n) {
        ++reads;
        return std::span<const uint8_t>(memory).subspan(start + pos, n);
    }}};
    CHECK(PrepareLaunchShaders(sources, env, {}, 0).limited && !reads);
    const auto aborted = PrepareLaunchShaders(sources, env, [&](auto&) { return reads > 0; });
    CHECK(aborted.cancelled && aborted.compiled == 0 && reads == 1);
    sources[0].size = fs + (maxwell ? 95 : 143) - start;
    CHECK(!PrepareLaunchShaders(sources, env, {}).compiled);
    sources[0].size = 512u << 10;
    const auto cold = PrepareLaunchShaders(sources, env, {});
    CHECK(cold.bytes == cold.total && cold.compiled == 1 && !cold.skipped && !cold.cached);
    CHECK(cold.compile_ns && !cold.recompiled);
    const auto warm = PrepareLaunchShaders(sources, env, {});
    CHECK(warm.cached == 1 && !warm.compiled && !warm.compile_ns);
    const auto manual = [&](auto cancel) {
        return PrepareLaunchShaders(sources, env, cancel, 10'000'000'000ull, LaunchShaderMode::Recompile);
    };
    CHECK(manual([](const auto&) { return true; }).cancelled);
    // More runs than the per-key variant cap exercise duplicate insertion.
    for (int attempt = 0; attempt < 6; ++attempt) {
        const auto rerun = manual(nullptr);
        CHECK(rerun.compiled == 1 && rerun.recompiled == 1 && rerun.compile_ns);
        CHECK(!rerun.cached && !rerun.cancelled && !rerun.skipped);
    }
    CHECK(PrepareLaunchShaders(sources, env, {}).cached == 1);
    const auto before = GetSpirvCompileStats();
    const auto pair = CompileSwitch2GraphicsPairToSpirv(memory.data(), vs, vs, fs, fs, &env);
    const auto after = GetSpirvCompileStats();
    CHECK(pair.ok && after.vs_stage_hits == before.vs_stage_hits + 1);
    CHECK(after.gfx_sass_compiles == before.gfx_sass_compiles);
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    CHECK(tools.Validate(pair.vs_spirv) && tools.Validate(pair.fs_spirv));
    env.y_negate = true;
    CHECK(CompileSwitch2GraphicsPairToSpirv(memory.data(), vs, vs, fs, fs, &env).ok);
    CHECK(GetSpirvCompileStats().gfx_sass_compiles == after.gfx_sass_compiles + 1);
    // Stop after a completed item. Retain it, and never borrow a vertex
    // from a different file to complete an isolated fragment.
    native_cache::StageRamCache::Instance().Clear();
    const LaunchShaderSource twice[] = {sources[0], sources[0]};
    const auto partial = PrepareLaunchShaders(twice, env, [](const auto& p) { return p.compiled == 1; });
    CHECK(partial.cancelled && partial.compiled == 1 && partial.bytes < partial.total);
    const auto dedup = PrepareLaunchShaders(twice, env, {});
    CHECK(dedup.cached == 1 && !dedup.compiled);
    native_cache::StageRamCache::Instance().Clear();
    const LaunchShaderSource split[] = {{fs - start, sources[0].read},
        {256, [&](size_t pos, size_t n) { return std::span<const uint8_t>(memory).subspan(fs + pos, n); }}};
    CHECK(!PrepareLaunchShaders(split, env, {}).compiled);
    const auto fresh = manual(nullptr);
    CHECK(fresh.compiled == 1 && !fresh.recompiled && !fresh.cached);
    CHECK(PrepareLaunchShaders(sources, env, {}).cached == 1);
    if (maxwell) {
        // A direct uniform load does not need a live texture or storage descriptor.
        const uint64_t body[] = {0x001f8000fc0007e0ull, 0xef9000000007ff00ull, 0xe30000000007000full};
        std::memcpy(memory.data() + fs + 80, body, sizeof(body));
        CHECK(PrepareLaunchShaders(sources, env, {}).compiled == 1);
        const auto uniform = CompileSwitch2GraphicsPairToSpirv(memory.data(), vs, vs, fs, fs, &env);
        CHECK(uniform.ok && uniform.fs_cbuf_mask && tools.Validate(uniform.fs_spirv));
    }
    memory[vs] = 0;
    const auto bad = PrepareLaunchShaders(sources, env, {});
    CHECK(!bad.compiled && !bad.cached);
    sources[0].read = [](size_t, size_t) { return std::span<const uint8_t>{}; };
    const auto failed = manual(nullptr);
    CHECK(failed.read_errors == 1 && failed.unread_bytes == failed.bytes && !failed.compile_ns);
    return true;
}

int main() {
    return Test(false) && Test(true) ? 0 : 1;
}

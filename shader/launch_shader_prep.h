// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#ifndef MARIACHII_PUBLIC_BUILD
#include "shader/compiler_interface.h"

#include <functional>
#include <span>

namespace mariachii::shader {

struct LaunchShaderSource {
    size_t size;
    // Return a borrowed view valid until the next read. A short read skips the source.
    std::function<std::span<const uint8_t>(size_t offset, size_t length)> read;
};

struct LaunchShaderProgress {
    size_t bytes = 0, total = 0, compiled = 0, cached = 0, skipped = 0, read_errors = 0;
    size_t unread_bytes = 0;
    size_t recompiled = 0; // Subset of compiled that already had a matching pair.
    uint64_t compile_ns = 0;
    bool cancelled = false, limited = false;
};

enum class LaunchShaderMode { UseCache, Recompile };

// The caller owns the sources and polls the loading screen between bounded units of work.
LaunchShaderProgress PrepareLaunchShaders(std::span<const LaunchShaderSource> sources,
    const ShaderEnvContext& env, const std::function<bool(const LaunchShaderProgress&)>& cancel,
    uint64_t budget_ns = 10'000'000'000ull, LaunchShaderMode mode = LaunchShaderMode::UseCache);

} // namespace mariachii::shader
#endif

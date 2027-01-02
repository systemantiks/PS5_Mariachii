// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/pipeline_cache.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace mariachii::gpu {

// A late image upload can consume the last contiguous extents between
// telemetry samples. Use the live allocation ledger at dispatch, retaining
// one foreground compiler for forward progress under pressure.
constexpr uint32_t ForegroundCompilerLimit(uint32_t workers, uint64_t free_bytes, uint64_t largest) {
    if (free_bytes < (256ull << 20) || largest < (16ull << 20)) return 1u;
    if (free_bytes < (384ull << 20) || largest < (32ull << 20)) return std::min(workers, 2u);
    return workers;
}

// Shader compiler scratch and a cold upload can each fit while the two
// together exhaust direct memory. Only move a required join for a burst
// or when even a small upload could remove the last usable extents.
constexpr bool SeparateCompilerPeak(size_t required, uint64_t free_bytes, uint64_t largest) {
    return required && (free_bytes < (512ull << 20) || largest < (16ull << 20) ||
                        (required >= 16u && free_bytes < (4096ull << 20)));
}

// Jobs and reflection results each own many arrays. Order compact indices,
// breaking ties by discovery order, then move each record at most twice.
template<class T, class Before>
void OrderCompileBatch(std::vector<T>& items, Before before) {
    if (items.size() < 2 || std::is_sorted(items.begin(), items.end(), before)) return;
    std::vector<size_t> order(items.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return before(items[i], items[j]) || (!before(items[j], items[i]) && i < j);
    });
    for (size_t start = 0; start < order.size(); ++start) {
        if (order[start] == start) continue;
        T first = std::move(items[start]);
        size_t i = start;
        while (order[i] != start) {
            const size_t next = order[i];
            items[i] = std::move(items[next]);
            order[i] = i;
            i = next;
        }
        items[i] = std::move(first);
        order[i] = i;
    }
}

inline size_t AcoWorkWords(const shader::PipelineCache::PendingAcoJob& j) {
    using Kind = shader::PipelineCache::PendingAcoKind;
    if (j.kind == Kind::Compute) return j.cs_out.spirv.size() * (j.cs_out.uses_hmma ? 2u : 1u);
    if (j.kind == Kind::Mesh) {
        const auto& m = j.mesh_bundle;
        return m.mesh_cs_spirv.size() + m.task_cs_spirv.size() + m.dist_cs_spirv.size() +
               m.emul_vs_spirv.size() + m.fs_spirv.size();
    }
    const auto& g = j.gfx_pair;
    return g.vs_spirv.size() + g.tcs_spirv.size() + g.tes_spirv.size() + g.gs_spirv.size() + g.fs_spirv.size();
}

// One stage compiles on one worker however many are free, so the largest
// stage bounds how long a required join holds the frame.
inline size_t AcoLargestStageWords(const shader::PipelineCache::PendingAcoJob& j) {
    using Kind = shader::PipelineCache::PendingAcoKind;
    if (j.kind == Kind::Compute) return j.cs_out.spirv.size();
    if (j.kind == Kind::Mesh) {
        const auto& m = j.mesh_bundle;
        return std::max({m.mesh_cs_spirv.size(), m.task_cs_spirv.size(), m.dist_cs_spirv.size(),
                         m.emul_vs_spirv.size(), m.fs_spirv.size()});
    }
    const auto& g = j.gfx_pair;
    return std::max({g.vs_spirv.size(), g.tcs_spirv.size(), g.tes_spirv.size(), g.gs_spirv.size(),
                     g.fs_spirv.size()});
}

// An unoptimised first build is compiled again in the background and stays
// out of the persistent cache until then. Below the floor the optimised
// build is already cheap, so compile it once.
constexpr bool Tier0Worthwhile(size_t largest_stage_words, uint32_t min_kib) {
    return largest_stage_words * sizeof(uint32_t) >= (static_cast<size_t>(min_kib) << 10);
}

// Leave room in the 64-job upgrade queue for the other compiler pool and
// completions waiting to be published. Match EnqueueTier1Upgrade's DM floor.
constexpr uint32_t FastComputeBudget(uint64_t free_bytes, uint64_t largest, uint32_t upgrades) {
    if (free_bytes < (512ull << 20) || largest < (32ull << 20) || upgrades >= 32u) return 0u;
    return std::min(8u, 32u - upgrades);
}

struct FirstBuildPolicy {
    uint32_t mode, min_kib, compute_budget;

    bool AllowFast(const shader::PipelineCache::PendingAcoJob& job) {
        if (job.is_tier1_upgrade || job.oom_retries) return false;
        if (mode == 1u) return Tier0Worthwhile(AcoLargestStageWords(job), min_kib);
        if (mode != 2u || !compute_budget || job.kind != shader::PipelineCache::PendingAcoKind::Compute ||
            !Tier0Worthwhile(job.cs_out.spirv.size(), min_kib ? min_kib : 128u)) return false;
        --compute_budget;
        return true;
    }
};

inline void SortAcoJobs(std::vector<shader::PipelineCache::PendingAcoJob>& jobs) {
    OrderCompileBatch(jobs, [](const auto& a, const auto& b) { return AcoWorkWords(a) > AcoWorkWords(b); });
}

} // namespace mariachii::gpu

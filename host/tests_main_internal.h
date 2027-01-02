// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "cpu/a64_jit.h"
#include "cpu/cpu_state.h"
#include "cpu/jit_memory.h"
#include "gpu/arena_allocator.h"
#include "gpu/compile_order.h"
#include "gpu/attachment.hpp"
#include "gpu/debug_server.h"
#include "framegen_vk_test.h"
#include "gpu/framegen/adaptive_scheduler.h"
#include "gpu/framegen/dxbc_to_spirv.h"
#include "gpu/framegen/lsfg4_loader.h"
#include "gpu/gmmu_table.h"
#include "gpu/pipeline_index.h"
#include "gpu/geometry_plan.h"
#include "gpu/image_history.h"
#include "gpu/indirect_governor_spv.h"
#include "gpu/ssbo_block_hash_spv.h"
#include "gpu/guest_span_read.h"
#include "gpu/mframe.h"
#include "gpu/capture_reads.h"
#include "gpu/binding_source.h"
#include "gpu/storage_span.h"
#include "gpu/mesh_budget.h"
#include "gpu/word_diff.h"
#include "gpu/mme64.h"
#include "gpu/mme64_jit.h"
#include "gpu/image_registry.h"
#include "gpu/pending_views.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "video/nx2_vdec.h"
#include "gpu/sync_classifier.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/test_shaders.h"
#include "gpu/texture_cache.h"
#include "loader/control_titles.h"
#include "loader/npdm.h"
#include "loader/nup_archive.h"
#include "loader/zstd_seek.h"
#include "loader/display_images.h"
#include "loader/virtual_romfs.h"
#include "platform/memory_account.h"
#include "platform/shader_reserve.h"
#include "shader/geometry_link.h"
#include "shader/compiler_registry.h"
#include "host/native_test_program.h"
#include "shader/descriptor_plan.h"
#include "shader/heap_access.h"
#include "gpu/bindless_demand.h"
#include "shader/pending_records.h"
#include "shader/spirv_prewarm.h"
#include "shader/spirv_builder.h"
#include "shader/spirv_cache.h"
#include "shader/native/graphics.h"
#include "shader/native/module.h"
#include "ui/config.h"
#include "video/nx2_vdec.h"
#include "platform/ps5/log.h"

#include <fcntl.h>
#include <spirv-tools/libspirv.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <zstd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace mariachii;


extern int g_failures;
extern uint32_t RunA64JitTests();

#define CHECK(cond, msg, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out = nullptr);

void TestTranslationPlan();
void TestGeometryPlan();
void TestGmmuTable();
void TestMme64JitParity();
void TestMframeRoundTrip();
void TestGeometryPackPreservesPatchVariables();
void TestTegraSwizzle();
void TestSpirvBuilderValidation();
void TestMframeShaderSweep(const char* mframe_path);
void TestNupArchiveAndRomFs();
void TestPhase2ShaderRecompilerPorts();
void TestPhase2NupVdecAndNativeOrder();
void TestImageRegistryAndGob();
void TestFreeListAllocatorTopDown();
void TestConfigQuitHotkey();
void TestUnifiedMemoryAndGovernor();
void TestShaderPrewarm();
void TestPendingRecords();
void TestMeshBudget();
void TestStorageSpan();
void TestBatch07Invariants();
void TestPackRtBlendAndTexelBufferTic();
void TestTextureBufferTrackCachedAndIsInteger();
void TestDynamicBindlessCbufArray();
void TestBindlessDemand();
void TestBindlessCbufTableAndGpuBindlessHeap();
void TestBareComputeSsbosAndDescriptorArrays();
void TestPhase3MemoryInvariants();
void TestFrameStatsCollector();
void TestColdCacheInvariants();
void TestSparseReadsAndCompilePolicy();
void TestWave4And5PerformanceInvariants();
void TestAdaptiveFrameGen();
void TestTruthfulSyncClassifier();
void TestNativeSpirvControlFlowAndPhi();
void TestMegaBuild5PkgB();
void TestOracle15GpuAndShaderRegressions();
void TestCompilerContract();
void TestSpirvCacheDeterminismAndEnvProbes();

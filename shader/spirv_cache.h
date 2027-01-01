// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace mariachii::shader::native_cache {

inline constexpr uint32_t kSpirvDiskMagic = 0x53505632u; // "SPV2"
inline constexpr uint32_t kSpirvDiskVersion = 6u;
inline constexpr uint32_t kNativeBackendDomainTag = 0x56544159u; // "NATV" rev12 (SM86 .STRONG.CTA non-atomic default LDG/STG)

struct SpirvKey128 {
    uint64_t k0 = 0;
    uint64_t k1 = 0;
    bool operator==(const SpirvKey128&) const = default;
};

struct SpirvKey128Hash {
    size_t operator()(const SpirvKey128& k) const noexcept {
        return static_cast<size_t>(k.k0 ^ (k.k1 * 0x9E3779B97F4A7C15ull));
    }
};

struct Hash128 {
    uint64_t k0 = 0xCBF29CE484222325ull;
    uint64_t k1 = 0x9E3779B97F4A7C15ull;

    void MixBytes(const void* data, size_t len) noexcept;
    template <typename T>
    void MixPod(const T& v) noexcept {
        MixBytes(&v, sizeof(T));
    }
};

// Environment probe recorded alongside cached SPIR-V so stale hits never return
// variants specialized for different cbuf scalars or TIC formats.
// Kind values:
//   0 = cbuf[st_idx][cbuf_idx][arg1] raw u32
//   1 = direct cbuf SSBO presence
//   2 = indirect cbuf SSBO presence
//   3 = TIC TextureType(arg1)
//   4 = TIC TexturePixelFormat(arg1)
//   5 = TIC IsTexturePixelFormatInteger(arg1)
//   6 = cbuf[st_idx][cbuf_idx][arg1] -> TextureType
//   7 = cbuf[st_idx][cbuf_idx][arg1] -> TexturePixelFormat
//   8 = cbuf[st_idx][cbuf_idx][arg1] -> IsTexturePixelFormatInteger
//   9 = cbuf[st_idx][cbuf_idx][arg1] -> BufferScalar component kind (0=F32, 3=S32, 4=U32)
struct CachedEnvProbe {
    uint8_t kind = 0;
    uint8_t st_idx = 0;
    uint16_t cbuf_idx = 0;
    uint32_t arg1 = 0;
    uint32_t arg2 = 0;
    uint32_t result = 0;
    bool operator==(const CachedEnvProbe&) const = default;
};
static_assert(sizeof(CachedEnvProbe) == 16);

struct DiskRecHdr {
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t kind = 0; // 1 = graphics pair, 2 = compute, 3 = mesh bundle
    uint32_t payload_bytes = 0;
    uint64_t checksum = 0;
    uint64_t k0 = 0;
    uint64_t k1 = 0;
};
static_assert(sizeof(DiskRecHdr) == 40);

struct DiskIdxRec {
    uint32_t kind = 0;
    uint32_t payload_bytes = 0;
    uint64_t payload_off = 0;
    uint64_t checksum = 0;
    uint64_t k0 = 0;
    uint64_t k1 = 0;
};
static_assert(sizeof(DiskIdxRec) == 40);

struct HostShaderProfileState {
    uint32_t max_subgroup_size = 64u;
    bool is_radv = true;
    uint32_t sg32_stages = 0xFFFFFFFFu;
    bool coop_hmma_16x8x16 = false;
    bool coop_hmma_16x16x16 = false;
    bool maximal_reconvergence = false;
    uint32_t max_compute_shared_memory_size = 65536u;
};

using ExportMap = std::array<uint32_t, 4>;

void SetHostShaderProfile(uint32_t max_subgroup_size, bool is_radv, uint32_t sg32_stages = 0xFFFFFFFFu,
                          bool coop_hmma_16x8x16 = false, bool coop_hmma_16x16x16 = false,
                          bool maximal_reconvergence = false,
                          uint32_t max_compute_shared_memory_size = 65536u);
HostShaderProfileState GetHostShaderProfile();
void SetHostFloatControls(const HostFloatControls& fc);
HostFloatControls GetHostFloatControls();

SpirvCompileStats GetSpirvCompileStats();
void RecordGfxSassCompile(uint64_t elapsed_ns);
void RecordCsSassCompile(uint64_t elapsed_ns);
void RecordMeshSassCompile(uint64_t elapsed_ns);
void RecordVsStageHit();
void RecordFsStageHit();

void RewriteSpirvDescriptorSet(std::vector<uint32_t>& spv, uint32_t new_set);
void ResolveMeshConstantRanges(const Switch2MeshSpirvBundle& bundle, uint32_t (&masks)[5],
                               uint32_t (&sizes)[5][18]);

uint32_t EvalHandleProgram(const std::vector<uint32_t>& code,
                           uint32_t (*read_cbuf)(uint32_t cbuf_idx, uint32_t off, void* user),
                           uint32_t (*read_ssbo)(uint32_t ssbo_idx, uint32_t off, void* user),
                           void* user, uint32_t element = 0);
void ScanHandleProgramCbufs(const std::vector<uint32_t>& code,
                              uint32_t* io_cbuf_mask,
                              uint32_t io_cbuf_sizes[18],
                              bool* out_uses_ssbo = nullptr);

size_t MeasureProgramBytes(const ProgramView& program,
                           bool (*readable)(size_t offset, size_t size, void* user) = nullptr,
                           void* user = nullptr);
size_t MeasureShaderProgramBytesPaged(const uint8_t* fastmem_base, uint64_t gpu_va,
                                      uint64_t first_cpu_va,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      bool is_compute, bool is_maxwell);
ProgramView LinearizeProgramView(const uint8_t* memory, uint64_t cpu, uint64_t gpu,
                                 ProgramStage stage, const ShaderEnvContext* env,
                                 std::vector<uint8_t>& scratch, size_t* out_measured = nullptr);

void CollectEnvProbesForBindings(const std::vector<DescriptorBindingSpec>& bindings,
                                 const ShaderEnvContext* env_ctx,
                                 std::vector<CachedEnvProbe>* out_probes);
bool VerifyCachedProbes(const std::vector<CachedEnvProbe>& probes,
                        const ShaderEnvContext* env_ctx,
                        bool is_compute);

SpirvKey128 BuildComputeCacheKey(const ProgramView& program, const ShaderAbi& abi,
                                   const ShaderEnvContext* env_ctx,
                                   const uint8_t* code_bytes, size_t code_size);

SpirvKey128 BuildGraphicsCacheKey(const ProgramView& vs, const ProgramView& tcs,
                                    const ProgramView& tes, const ProgramView& gs,
                                    const ProgramView& fs, const ShaderEnvContext& env_ctx,
                                    const uint8_t* vs_bytes, size_t vs_size,
                                    const uint8_t* tcs_bytes, size_t tcs_size,
                                    const uint8_t* tes_bytes, size_t tes_size,
                                    const uint8_t* gs_bytes, size_t gs_size,
                                    const uint8_t* fs_bytes, size_t fs_size);

SpirvKey128 BuildMeshCacheKey(const ProgramView& task, const ProgramView& mesh,
                                const ProgramView& fs, const ShaderEnvContext& env_ctx,
                                const uint8_t* task_bytes, size_t task_size,
                                const uint8_t* mesh_bytes, size_t mesh_size,
                                const uint8_t* fs_bytes, size_t fs_size);

SpirvKey128 BuildStageKey(const ProgramView& stage, const ShaderAbi& abi,
                          const ShaderEnvContext* env_ctx,
                          const uint8_t* bytes, size_t size, uint32_t domain_salt = 0u);

// Per-stage and bundle in-RAM SPIR-V cache (cleared on scene transitions).
class StageRamCache {
public:
    static StageRamCache& Instance();

    struct VsEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
        ExportMap stores{};
        uint32_t table_offset = 0;
    };

    struct FsVariant {
        ExportMap producer_mask{};
        uint32_t table_offset = 0;
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
        uint32_t frag_color_mask = 0xFFFFFFFFu;
    };

    struct FsBucket {
        ExportMap reads{};
        bool reads_indexed = false;
        std::vector<FsVariant> variants;
    };

    struct MeshTaskEntry {
        std::vector<CachedEnvProbe> probes;
        std::vector<uint32_t> spirv;
        std::vector<DescriptorBindingSpec> bindings;
        std::vector<std::vector<uint32_t>> handle_programs;
        uint32_t cbuf_sizes[18]{};
        uint32_t payload_stride = 2;
        uint32_t table_offset = 0;
        bool uses_render_area = false;
        bool uses_rescaling = false;
        bool uses_bindless_tic_heap = false;
    };

    struct MeshStageEntry {
        std::vector<CachedEnvProbe> probes;
        std::vector<uint32_t> spirv;
        std::vector<uint32_t> emul_vs_spirv;
        std::vector<DescriptorBindingSpec> bindings;
        std::vector<std::vector<uint32_t>> handle_programs;
        uint32_t cbuf_sizes[18]{};
        uint32_t output_binding = 0;
        uint32_t block_words = 0;
        uint32_t max_primitives = 0;
        uint32_t primitive_vertices = 3;
        uint32_t topology = 4;
        uint32_t table_offset = 0;
        uint32_t prim_id_loc = UINT32_MAX;
        ExportMap stores{};
        ExportMap flat_mask{};
        bool writes_prim_id = false;
        bool uses_render_area = false;
        bool uses_rescaling = false;
        bool uses_bindless_tic_heap = false;
    };

    struct MeshFsVariant {
        ExportMap eff_mask{};
        ExportMap flat_mask{};
        uint32_t table_offset = 0;
        uint32_t prim_id_loc = UINT32_MAX;
        std::vector<CachedEnvProbe> probes;
        std::vector<uint32_t> spirv;
        std::vector<DescriptorBindingSpec> bindings;
        std::vector<std::vector<uint32_t>> handle_programs;
        uint32_t cbuf_sizes[18]{};
        uint32_t frag_color_mask = 0xFFFFFFFFu;
        bool uses_render_area = false;
        bool uses_rescaling = false;
        bool uses_bindless_tic_heap = false;
    };

    struct MeshFsBucket {
        ExportMap reads{};
        bool reads_indexed = false;
        bool reads_prim_id = false;
        std::vector<MeshFsVariant> variants;
    };

    bool LookupVs(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                  Switch2SpirvOutput* out, ExportMap* out_stores,
                  uint32_t* out_table_offset = nullptr,
                  std::vector<CachedEnvProbe>* out_probes = nullptr);
    void StoreVs(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                 const Switch2SpirvOutput& out, const ExportMap& stores,
                 uint32_t table_offset = 0u);

    bool LookupFs(const SpirvKey128& key, const ExportMap& producer_stores,
                  uint32_t table_offset, const ShaderEnvContext* env_ctx,
                  Switch2SpirvOutput* out, uint32_t* out_fmask = nullptr,
                  std::vector<CachedEnvProbe>* out_probes = nullptr);
    void StoreFs(const SpirvKey128& key, const ExportMap& fs_reads, bool reads_indexed,
                 const ExportMap& producer_stores, uint32_t table_offset,
                 const std::vector<CachedEnvProbe>& probes,
                 const Switch2SpirvOutput& out, uint32_t fmask);

    bool LookupGfxPair(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                       Switch2GraphicsSpirvPair* out, bool* first_use = nullptr);
    bool StoreGfxPair(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                      const Switch2GraphicsSpirvPair& pair, bool prepared = false);

    bool LookupMeshBundle(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                          Switch2MeshSpirvBundle* out);
    void StoreMeshBundle(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                         const Switch2MeshSpirvBundle& bundle);

    bool LookupMeshTask(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                        MeshTaskEntry* out);
    void StoreMeshTask(const SpirvKey128& key, const MeshTaskEntry& entry);

    bool LookupMeshStage(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                         MeshStageEntry* out);
    void StoreMeshStage(const SpirvKey128& key, const MeshStageEntry& entry);

    bool LookupMeshFs(const SpirvKey128& key, const ExportMap& mesh_stores,
                      const ExportMap& flat_mask, uint32_t table_offset,
                      uint32_t prim_id_loc, const ShaderEnvContext* env_ctx,
                      MeshFsVariant* out);
    void StoreMeshFs(const SpirvKey128& key, const ExportMap& fs_reads, bool reads_indexed,
                     bool reads_prim_id, const ExportMap& mesh_stores,
                     const MeshFsVariant& variant);

    void Clear();

private:
    StageRamCache();
    ~StageRamCache();
    StageRamCache(const StageRamCache&) = delete;
    StageRamCache& operator=(const StageRamCache&) = delete;

    struct Impl;
    Impl* impl_ = nullptr;
};

// Persistent Zstd-compressed disk SPIR-V cache (`sw2_spirv_v6.{bin,idx}` + `reads_<pid>_v6.idx`).
class SpirvDiskCache {
public:
    static SpirvDiskCache& Instance();

    // Sets the directory holding sw2_spirv_v6.{bin,idx} and reads_<pid>_v6.idx.
    // Empty disables disk I/O (default on MARIACHII_HOST_BUILD unless configured).
    void SetCacheDirectory(std::string_view dir);
    void ResetForTests();

    void Preload();
    void StartWarmup(uint64_t program_id);
    void Flush();
    bool FlushIfPending(size_t min_records = 32u);

    bool LookupGfx(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                   Switch2GraphicsSpirvPair* out, bool count_miss = true);
    void StoreGfx(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                  const Switch2GraphicsSpirvPair& pair);

    bool LookupComp(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                    Switch2SpirvOutput* out, bool count_miss = true,
                    bool* out_from_ram = nullptr);
    void StoreComp(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                   const Switch2SpirvOutput& out);

    bool LookupMesh(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                    Switch2MeshSpirvBundle* out, bool count_miss = true);
    void StoreMesh(const SpirvKey128& key, std::vector<CachedEnvProbe> probes,
                   const Switch2MeshSpirvBundle& bundle);

private:
    SpirvDiskCache();
    ~SpirvDiskCache();
    SpirvDiskCache(const SpirvDiskCache&) = delete;
    SpirvDiskCache& operator=(const SpirvDiskCache&) = delete;

    struct Impl;
    Impl* impl_ = nullptr;
};

using CompileComputeFn = Switch2SpirvOutput (*)(const CompileInput&);
using CompileGraphicsFn = Switch2GraphicsSpirvPair (*)(const ProgramView& vs,
                                                        const ProgramView& tcs,
                                                        const ProgramView& tes,
                                                        const ProgramView& gs,
                                                        const ProgramView& fs,
                                                        const ShaderEnvContext& env);
using CompileMeshFn = Switch2MeshSpirvBundle (*)(const ProgramView& task,
                                                 const ProgramView& mesh,
                                                 const ProgramView& fs,
                                                 const ShaderEnvContext& env);

Switch2SpirvOutput CachedCompileCompute(const CompileInput& input, CompileComputeFn compile_fn);

Switch2GraphicsSpirvPair CachedCompileGraphicsPair(
    const uint8_t* memory, uint64_t vs_cpu, uint64_t vs_gpu, uint64_t fs_cpu, uint64_t fs_gpu,
    const ShaderEnvContext* env, uint64_t gs_cpu, uint64_t gs_gpu, uint64_t tcs_cpu,
    uint64_t tcs_gpu, uint64_t tes_cpu, uint64_t tes_gpu, CompileGraphicsFn compile_fn);

Switch2MeshSpirvBundle CachedCompileMeshBundle(
    const uint8_t* memory, uint64_t task_cpu, uint64_t task_gpu, uint64_t mesh_cpu,
    uint64_t mesh_gpu, uint64_t fs_cpu, uint64_t fs_gpu, const ShaderEnvContext* env,
    CompileMeshFn compile_fn);

void PreloadSpirvDiskCache();
void PrewarmSpirvDiskCache(uint64_t program_id);
void FlushSpirvDiskCache();
bool FlushSpirvDiskCacheIfPending(size_t min_records = 32u);
void ClearStageRamCache();

struct NativeWorkerIrScratch {
    std::vector<uint32_t> temp_words;
    std::vector<uint8_t> temp_bytes;
    void Reset();
};

} // namespace mariachii::shader::native_cache

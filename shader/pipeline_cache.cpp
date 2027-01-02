// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/pipeline_cache_internal.h"

namespace mariachii::shader {

namespace pipeline_cache_detail {

// SPIR-V is inspected once, after stage-local bindings and descriptor sets
// have been assigned. Every stage accessing the heap must be accounted
// for, and the plan is published only after the entire link is proven.
void PlanTicAccess(CompiledPipeline& cp, const Switch2GraphicsSpirvPair& pair) {
    cp.tic_access = {};
    if (!cp.uses_bindless_tic_heap) return;
    TicAccessPlan combined{};
    auto include = [&](const std::vector<uint32_t>& words, unsigned stage, unsigned set) {
        if (!SpirvUsesDescriptorSet2(words)) return true;
        const auto plan = AnalyzeTicAccess(words, cp.bindings, stage, set);
        return combined.Append(plan);
    };
    if (include(pair.vs_spirv, 1, 0) && include(pair.tcs_spirv, 16, 0) &&
        include(pair.tes_spirv, 32, 0) && include(pair.gs_spirv, 8, 0) &&
        include(pair.fs_spirv, 2, pair.split_descriptor_sets ? 1 : 0))
        cp.tic_access = std::move(combined);
}

void PlanTicAccess(CompiledPipeline& cp, const Switch2MeshSpirvBundle& bundle) {
    if (!cp.uses_bindless_tic_heap || SpirvUsesDescriptorSet2(bundle.task_cs_spirv) ||
        SpirvUsesDescriptorSet2(bundle.dist_cs_spirv) || SpirvUsesDescriptorSet2(bundle.mesh_cs_spirv) ||
        SpirvUsesDescriptorSet2(bundle.emul_vs_spirv)) return;
    cp.tic_access = AnalyzeTicAccess(bundle.fs_spirv, cp.bindings, 2, bundle.split_descriptor_sets ? 1 : 0);
}

void PopulateBindingResolveMeta(CompiledPipeline& cp) {
    if (cp.is_compute) {
        MarkBareComputeSsboBindings(cp.bindings);
    }
    for (size_t bi = 0; bi < cp.bindings.size(); ++bi) {
        auto& b = cp.bindings[bi];
        b.has_adj_cbuf_binding = false;
        if (b.type == 1u && !IsFixedGpuVaBinding(b) && b.indirect_offset == 0xFFFFFFFFu) {
            for (size_t oj = 0; oj < cp.bindings.size(); ++oj) {
                if (oj == bi) continue;
                const auto& ob = cp.bindings[oj];
                if (ob.cbuf_index == b.cbuf_index && ob.indirect_offset == 0xFFFFFFFFu &&
                    (ob.cbuf_offset == b.cbuf_offset + 4u || ob.cbuf_offset == b.cbuf_offset + 8u)) {
                    b.has_adj_cbuf_binding = true;
                    break;
                }
            }
        }
    }
    cp.ubo_binding_indices.clear();
    cp.ssbo_binding_indices.clear();
    cp.tex_binding_indices.clear();
    cp.extra_array_slot_count = 0u;
    cp.binding_array_base.clear();
    const size_t nb_base = cp.bindings.size() < 128u ? cp.bindings.size() : 128u;
    uint32_t extra_slots = 0u;
    for (size_t bi = 0; bi < nb_base; ++bi) {
        const auto& b = cp.bindings[bi];
        if ((b.type == 2u || b.type == 3u) && b.count > 1u) {
            const uint32_t eff = (b.count <= 256u) ? b.count : 256u;
            if (extra_slots + (eff - 1u) <= 4096u) {
                if (cp.binding_array_base.empty()) cp.binding_array_base.assign(nb_base, 0u);
                cp.binding_array_base[bi] = static_cast<uint16_t>(nb_base + extra_slots);
                extra_slots += (eff - 1u);
            }
        }
    }
    cp.extra_array_slot_count = static_cast<uint16_t>(extra_slots);
    for (size_t bi = 0; bi < cp.bindings.size() && bi < 256u; ++bi) {
        if (cp.bindings[bi].type == 0u) {
            cp.ubo_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    std::memset(cp.binding_cbuf_mask, 0, sizeof(cp.binding_cbuf_mask));
    std::memset(cp.ssbo_cbuf_mask, 0, sizeof(cp.ssbo_cbuf_mask));
    std::memset(cp.tex_cbuf_mask, 0, sizeof(cp.tex_cbuf_mask));
    cp.has_ssbo_handle_program = false;
    cp.has_bda_span_table = false;
    cp.has_wr_ssbo = false;
    cp.bindless_table_count = 0u;
    cp.bindless_table_ssbo_bi[0] = 0xFFu;
    cp.bindless_table_ssbo_bi[1] = 0xFFu;
    for (uint8_t bi_u8 : cp.resolve_binding_indices) {
        const auto& b = cp.bindings[bi_u8];
        const uint32_t st = StageMaskToCbufStage(b.stage_mask);
        if (b.type == 1u) {
            cp.ssbo_binding_indices.push_back(bi_u8);
            if (b.is_written || IsBdaSpanTableWriteBinding(b)) cp.has_wr_ssbo = true;
            if (IsBdaBufferTableBinding(b) || IsBdaSpanTableBinding(b)) cp.has_ssbo_handle_program = true;
            if (IsBdaSpanTableBinding(b)) cp.has_bda_span_table = true;
            if (IsBindlessCbufTableBinding(b)) {
                bool dup = false;
                for (uint8_t k = 0u; k < cp.bindless_table_count; ++k) {
                    const auto& prev = cp.bindings[cp.bindless_table_ssbo_bi[k]];
                    if (prev.stage_mask == b.stage_mask && prev.cbuf_index == b.cbuf_index &&
                        prev.cbuf_offset == b.cbuf_offset) {
                        dup = true;
                        break;
                    }
                }
                if (!dup && cp.bindless_table_count < 2u) {
                    cp.bindless_table_ssbo_bi[cp.bindless_table_count++] = bi_u8;
                }
            }
            if (IsHandleProgramSsboBinding(b) && b.handle_program < cp.handle_programs.size()) {
                bool uses_guest = false;
                uint32_t hmask = 0u;
                descriptor::Scan(cp.handle_programs[b.handle_program], &hmask, nullptr, &uses_guest);
                cp.ssbo_cbuf_mask[st] |= hmask;
                cp.binding_cbuf_mask[st] |= hmask;
                if (uses_guest) cp.has_ssbo_handle_program = true;
            }
            if (b.cbuf_index < 18u) {
                const uint32_t bit = 1u << b.cbuf_index;
                cp.ssbo_cbuf_mask[st] |= bit;
                cp.binding_cbuf_mask[st] |= bit;
            }
        } else if (b.type == 3u && b.handle_program < cp.handle_programs.size() &&
                   descriptor::IsPlan(cp.handle_programs[b.handle_program])) {
            bool reads_memory = false;
            descriptor::ScanPlan(cp.handle_programs[b.handle_program],&cp.binding_cbuf_mask[st],
                                 nullptr,&reads_memory);
            cp.has_ssbo_handle_program |= reads_memory;
        } else if (b.type == 2u || b.type == 4u || b.type == 5u) {
            cp.tex_binding_indices.push_back(bi_u8);
            if (b.cbuf_index >= 18u) continue;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp.handle_programs.size()) {
                bool uses_ssbo = false;
                uint32_t hmask = 0u;
                descriptor::Scan(cp.handle_programs[b.handle_program],
                                              &hmask, nullptr, &uses_ssbo);
                cp.tex_cbuf_mask[st] |= hmask;
                cp.binding_cbuf_mask[st] |= hmask;
                if (uses_ssbo) cp.has_ssbo_handle_program = true;
            } else {
                const uint32_t bit = 1u << b.cbuf_index;
                cp.tex_cbuf_mask[st] |= bit;
                cp.binding_cbuf_mask[st] |= bit;
                if (b.has_secondary && b.sec_cbuf_index < 18u) {
                    const uint32_t sbit = 1u << b.sec_cbuf_index;
                    cp.tex_cbuf_mask[st] |= sbit;
                    cp.binding_cbuf_mask[st] |= sbit;
                }
            }
        }
    }
}


} // namespace pipeline_cache_detail

namespace {
#ifndef MARIACHII_HOST_BUILD
constexpr const char* kPsoCachePath = "/data/mariachii/spirv_cache/radv_pso_v4.bin";
constexpr const char* kPsoCacheTmpPath = "/data/mariachii/spirv_cache/radv_pso_v4.tmp";
#endif
} // namespace

using namespace pipeline_cache_detail;

bool PipelineCache::Init(gpu::VkContext* ctx, VkPipelineLayout pipe_layout, VkFormat color_format,
                         uint64_t program_id) {
    ctx_ = ctx;
    pipe_layout_ = pipe_layout;
    color_format_ = color_format;
    entries_.clear();
    has_ptr_list_fill_ = false;
    has_batch_transfer_ = false;
    has_any_gfx_ssbo_write_.store(false, std::memory_order_relaxed);
    has_any_bindless_tic_heap_.store(false, std::memory_order_relaxed);
    last_saved_cache_bytes_ = 0;
    vk_pipe_cache_ = VK_NULL_HANDLE;
#ifndef MARIACHII_HOST_BUILD
    if (program_id != 0ull) {
        char pbuf[128], tbuf[128];
        std::snprintf(pbuf, sizeof(pbuf), "/data/mariachii/spirv_cache/radv_pso_%016llx_v4.bin",
                      static_cast<unsigned long long>(program_id));
        std::snprintf(tbuf, sizeof(tbuf), "/data/mariachii/spirv_cache/radv_pso_%016llx_v4.tmp",
                      static_cast<unsigned long long>(program_id));
        pso_cache_path_ = pbuf;
        pso_cache_tmp_path_ = tbuf;
    } else {
        pso_cache_path_ = kPsoCachePath;
        pso_cache_tmp_path_ = kPsoCacheTmpPath;
    }
    platform::shader_dm_reserve.Shutdown(ReleaseReserve);
    const int64_t dm_size = sceKernelGetDirectMemorySize();
    const size_t count = platform::shader_dm_reserve.Init([dm_size](int64_t& base) {
        return dm_size > 0 && sceKernelAllocateDirectMemory(0, dm_size, platform::ShaderReserve::kArena,
            platform::ShaderReserve::kAlignment, PS5_KERNEL_DIRECT_TYPE_CPU, &base) == 0;
    });
    platform::Log("pipe_cache: reserved %zu x 8 MiB for shader arena allocation failures", count);
#endif
    if (ctx_ != nullptr && ctx_->device != VK_NULL_HANDLE && ctx_->CreatePipelineCache != nullptr) {
        uint8_t* blob_ptr = nullptr;
        size_t blob_sz = 0;
#ifndef MARIACHII_HOST_BUILD
        size_t blob_map_sz = 0;
        bool blob_is_flex = false;
        const uint64_t t0 = platform::NowNs();
        const int fd = ::open(pso_cache_path_.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st {};
            if (::fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size <= (512ll * 1024 * 1024)) {
                const size_t file_sz = static_cast<size_t>(st.st_size);
                blob_map_sz = (file_sz + 0xFFFFull) & ~0xFFFFull;
                size_t flex_avail = 0;
                (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
                if (flex_avail >= blob_map_sz + (32ull * 1024 * 1024)) {
                    void* faddr = ::mmap(nullptr, blob_map_sz, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (faddr != MAP_FAILED && faddr != nullptr) {
                        blob_ptr = static_cast<uint8_t*>(faddr);
                        blob_is_flex = true;
                    }
                }
                if (!blob_ptr) {
                    blob_ptr = static_cast<uint8_t*>(std::malloc(file_sz));
                }
                if (blob_ptr) {
                    size_t got = 0;
                    while (got < file_sz) {
                        const ssize_t n = ::read(fd, blob_ptr + got, file_sz - got);
                        if (n <= 0) break;
                        got += static_cast<size_t>(n);
                    }
                    if (got == file_sz) {
                        blob_sz = file_sz;
                    }
                }
            }
            ::close(fd);
        }
#endif
        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = blob_sz;
        pcci.pInitialData = (blob_sz > 0) ? blob_ptr : nullptr;
        if (ctx_->CreatePipelineCache(ctx_->device, &pcci, nullptr, &vk_pipe_cache_) != VK_SUCCESS) {
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            (void)ctx_->CreatePipelineCache(ctx_->device, &pcci, nullptr, &vk_pipe_cache_);
        }
#ifndef MARIACHII_HOST_BUILD
        if (blob_ptr) {
            if (blob_is_flex) ::munmap(blob_ptr, blob_map_sz);
            else std::free(blob_ptr);
            blob_ptr = nullptr;
        }
        if (vk_pipe_cache_ != VK_NULL_HANDLE) {
            if (ctx_->GetPipelineCacheData != nullptr) {
                size_t cur_sz = 0;
                if (ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &cur_sz, nullptr) == VK_SUCCESS) {
                    last_saved_cache_bytes_ = cur_sz;
                }
            }
            const double load_ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
            platform::Log("pipe_cache: VkPipelineCache ready (loaded %.2f MiB from %s in %.1f ms)",
                          static_cast<double>(blob_sz) / (1024.0 * 1024.0),
                          pso_cache_path_.c_str(), load_ms);
        }
#endif
    }
    const bool ok = ctx_ != nullptr && pipe_layout_ != VK_NULL_HANDLE;
    if (ok) PrewarmSpirvDiskCache(program_id);
    return ok;
}

// Issued once, after all compiler and recording threads have stopped. Even
// a background rename stalls unrelated /data reads on the console.
void PipelineCache::SaveDiskCache() {
#ifndef MARIACHII_HOST_BUILD
    if (!ctx_ || !ctx_->device || !vk_pipe_cache_ || !ctx_->GetPipelineCacheData) return;
    size_t sz = 0;
    if (ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &sz, nullptr) != VK_SUCCESS ||
        !sz || sz == last_saved_cache_bytes_) return;
    size_t flex_avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
    const size_t buf_cap = (sz + (2ull * 1024 * 1024) + 0xFFFFull) & ~0xFFFFull;
    uint8_t* blob = nullptr;
    bool blob_is_flex = false;
    if (flex_avail >= buf_cap + (32ull * 1024 * 1024)) {
        void* faddr = ::mmap(nullptr, buf_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (faddr != MAP_FAILED && faddr != nullptr) {
            blob = static_cast<uint8_t*>(faddr);
            blob_is_flex = true;
        }
    }
    if (!blob) {
        blob = static_cast<uint8_t*>(std::malloc(buf_cap));
    }
    auto free_blob = [&]() {
        if (!blob) return;
        if (blob_is_flex) ::munmap(blob, buf_cap);
        else std::free(blob);
        blob = nullptr;
    };
    if (!blob) {
        platform::Log("pipe_cache: skip VkPipelineCache save (alloc %.2f MiB failed, flex_free=%.1f MiB)",
                      static_cast<double>(buf_cap) / (1024.0 * 1024.0),
                      static_cast<double>(flex_avail) / (1024.0 * 1024.0));
        return;
    }
    size_t out_sz = buf_cap;
    const VkResult gr = ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &out_sz, blob);
    if (gr != VK_SUCCESS || !out_sz || out_sz > buf_cap) {
        free_blob();
        return;
    }
    sz = out_sz;
    ::mkdir("/data/mariachii", 0777);
    ::mkdir("/data/mariachii/spirv_cache", 0777);
    const uint64_t t0 = platform::NowNs();
    const int fd = ::open(pso_cache_tmp_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd >= 0) {
        size_t sent = 0;
        while (sent < sz) {
            const ssize_t n = ::write(fd, blob + sent, sz - sent);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
        const bool closed = ::close(fd) == 0;
        if (closed && sent == sz && ::rename(pso_cache_tmp_path_.c_str(), pso_cache_path_.c_str()) == 0) {
            last_saved_cache_bytes_ = sz;
            platform::Log("pipe_cache: saved VkPipelineCache %.2f MiB to %s at shutdown in %.1f ms",
                          static_cast<double>(sz) / (1024.0 * 1024.0), pso_cache_path_.c_str(),
                          static_cast<double>(platform::NowNs() - t0) / 1e6);
        } else {
            (void)::unlink(pso_cache_tmp_path_.c_str());
            platform::Log("pipe_cache: shutdown save failed, retained previous cache");
        }
    }
    free_blob();
#endif
}

void PipelineCache::DestroyCompiledPipeline(CompiledPipeline& e) const {
    if (!ctx_ || !ctx_->device) return;
    if (e.pipeline) { ctx_->DestroyPipeline(ctx_->device, e.pipeline, nullptr); e.pipeline = VK_NULL_HANDLE; }
    if (e.owns_mesh_cs_pipes) {
        if (e.mesh_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.mesh_cs_pipeline, nullptr); }
        if (e.task_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.task_cs_pipeline, nullptr); }
        if (e.dist_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.dist_cs_pipeline, nullptr); }
    }
    e.mesh_cs_pipeline = VK_NULL_HANDLE;
    e.task_cs_pipeline = VK_NULL_HANDLE;
    e.dist_cs_pipeline = VK_NULL_HANDLE;
    if (e.owns_layouts) {
        if (e.dist_layout) { ctx_->DestroyPipelineLayout(ctx_->device, e.dist_layout, nullptr); }
        if (e.dist_desc_layout) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.dist_desc_layout, nullptr); }
        if (e.layout) { ctx_->DestroyPipelineLayout(ctx_->device, e.layout, nullptr); }
        if (e.desc_layout) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.desc_layout, nullptr); }
        if (e.desc_layout_fs) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.desc_layout_fs, nullptr); }
    }
    e.dist_layout = VK_NULL_HANDLE;
    e.dist_desc_layout = VK_NULL_HANDLE;
    e.task_layout = VK_NULL_HANDLE;
    e.task_desc_layout = VK_NULL_HANDLE;
    e.mesh_layout = VK_NULL_HANDLE;
    e.mesh_desc_layout = VK_NULL_HANDLE;
    e.layout = VK_NULL_HANDLE;
    e.desc_layout = VK_NULL_HANDLE;
    e.desc_layout_fs = VK_NULL_HANDLE;
}

void PipelineCache::AdvanceRetireEpoch(uint64_t completed_epoch) {
    if (completed_epoch != UINT64_MAX && completed_epoch > retire_epoch_) {
        retire_epoch_ = completed_epoch;
    }
    if (retired_pipelines_.empty() || !ctx_ || !ctx_->device) return;
    size_t kept = 0u;
    for (size_t i = 0; i < retired_pipelines_.size(); ++i) {
        auto& r = retired_pipelines_[i];
        if (completed_epoch == UINT64_MAX || r.retire_after_epoch <= completed_epoch) {
            if (r.pipeline != VK_NULL_HANDLE) ctx_->DestroyPipeline(ctx_->device, r.pipeline, nullptr);
            if (r.layout != VK_NULL_HANDLE) ctx_->DestroyPipelineLayout(ctx_->device, r.layout, nullptr);
            if (r.desc_layout != VK_NULL_HANDLE) ctx_->DestroyDescriptorSetLayout(ctx_->device, r.desc_layout, nullptr);
        } else {
            if (kept != i) retired_pipelines_[kept] = r;
            ++kept;
        }
    }
    retired_pipelines_.resize(kept);
}

VkResult PipelineCache::CreateGraphicsPipelineTiered(const VkGraphicsPipelineCreateInfo& base_ci, bool allow_tier0,
                                                     bool* out_used_tier0, VkPipeline* out_pipe) const {
    if (out_used_tier0) *out_used_tier0 = false;
    *out_pipe = VK_NULL_HANDLE;
    if (!allow_tier0) {
        return ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &base_ci, nullptr, out_pipe);
    }
    if (ctx_->has_pipeline_creation_cache_control && vk_pipe_cache_ != VK_NULL_HANDLE) {
        VkGraphicsPipelineCreateInfo probe_ci = base_ci;
        probe_ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        VkPipeline warm_pipe = VK_NULL_HANDLE;
        const VkResult pr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &probe_ci, nullptr, &warm_pipe);
        if (pr == VK_SUCCESS && warm_pipe != VK_NULL_HANDLE) {
            *out_pipe = warm_pipe;
            GlobalPsoTelemetry().warm_probe_hits.fetch_add(1u, std::memory_order_relaxed);
            return VK_SUCCESS;
        }
    }
    VkGraphicsPipelineCreateInfo t0_ci = base_ci;
    t0_ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &t0_ci, nullptr, out_pipe);
    if (vr == VK_SUCCESS && *out_pipe != VK_NULL_HANDLE) {
        if (out_used_tier0) *out_used_tier0 = true;
        GlobalPsoTelemetry().tier0_aco_n.fetch_add(1u, std::memory_order_relaxed);
    }
    return vr;
}

VkResult PipelineCache::CreateComputePipelineTiered(const VkComputePipelineCreateInfo& base_ci, bool allow_tier0,
                                                    bool* out_used_tier0, VkPipeline* out_pipe) const {
    if (out_used_tier0) *out_used_tier0 = false;
    *out_pipe = VK_NULL_HANDLE;
    if (!allow_tier0) {
        return ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &base_ci, nullptr, out_pipe);
    }
    if (ctx_->has_pipeline_creation_cache_control && vk_pipe_cache_ != VK_NULL_HANDLE) {
        VkComputePipelineCreateInfo probe_ci = base_ci;
        probe_ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        VkPipeline warm_pipe = VK_NULL_HANDLE;
        const VkResult pr = ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &probe_ci, nullptr, &warm_pipe);
        if (pr == VK_SUCCESS && warm_pipe != VK_NULL_HANDLE) {
            *out_pipe = warm_pipe;
            GlobalPsoTelemetry().warm_probe_hits.fetch_add(1u, std::memory_order_relaxed);
            return VK_SUCCESS;
        }
        if (pr != VK_PIPELINE_COMPILE_REQUIRED) return pr;
    }
    VkComputePipelineCreateInfo t0_ci = base_ci;
    t0_ci.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
    const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1, &t0_ci, nullptr, out_pipe);
    if (vr == VK_SUCCESS && *out_pipe != VK_NULL_HANDLE) {
        if (out_used_tier0) *out_used_tier0 = true;
        GlobalPsoTelemetry().tier0_aco_n.fetch_add(1u, std::memory_order_relaxed);
    } else if (!TransientAllocationFailure(vr) && vr != VK_ERROR_DEVICE_LOST) {
        // A pipeline rejected with optimisation disabled may still compile normally.
        return ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &base_ci, nullptr, out_pipe);
    }
    return vr;
}

void PipelineCache::Shutdown() {
    {
        const auto spv = GetSpirvCompileStats();
        const auto pso = GetGlobalPsoCompileStats();
        platform::Log("cold_compile: entries=%zu | sass gfx=%llu(%.1fms) cs=%llu(%.1fms) mesh=%llu(%.1fms) stage_hits(vs=%llu fs=%llu) disk(h=%llu m=%llu) | "
                      "aco mono=%llu(%.1fms) gpl(vs=%llu/%.1fms fs=%llu/%.1fms foi=%llu link=%llu/%.1fms) cs=%llu(%.1fms) mesh=%llu(%.1fms) async(def=%llu done=%llu) tiered(t0=%llu t1=%llu warm=%llu)",
                      entries_.size(),
                      static_cast<unsigned long long>(spv.gfx_sass_compiles), static_cast<double>(spv.gfx_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.cs_sass_compiles), static_cast<double>(spv.cs_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.mesh_sass_compiles), static_cast<double>(spv.mesh_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.vs_stage_hits), static_cast<unsigned long long>(spv.fs_stage_hits),
                      static_cast<unsigned long long>(spv.disk_hits), static_cast<unsigned long long>(spv.disk_misses),
                      static_cast<unsigned long long>(pso.gfx_monolithic_n), static_cast<double>(pso.gfx_monolithic_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_vs_lib_n), static_cast<double>(pso.gpl_vs_lib_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_fs_lib_n), static_cast<double>(pso.gpl_fs_lib_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_foi_lib_n),
                      static_cast<unsigned long long>(pso.gpl_link_n), static_cast<double>(pso.gpl_link_ns) / 1e6,
                      static_cast<unsigned long long>(pso.cs_aco_n), static_cast<double>(pso.cs_aco_ns) / 1e6,
                      static_cast<unsigned long long>(pso.mesh_aco_n), static_cast<double>(pso.mesh_aco_ns) / 1e6,
                      static_cast<unsigned long long>(pso.async_deferred_draws),
                      static_cast<unsigned long long>(pso.async_completed_n),
                      static_cast<unsigned long long>(pso.tier0_aco_n),
                      static_cast<unsigned long long>(pso.tier1_upgrade_n),
                      static_cast<unsigned long long>(pso.warm_probe_hits));
    }
    FlushSpirvDiskCache();
    SaveDiskCache();
    if (ctx_ && ctx_->device) {
        AdvanceRetireEpoch(UINT64_MAX);
        for (auto& e : entries_) {
            DestroyCompiledPipeline(e);
        }
        DestroyGplCaches();
        if (vk_pipe_cache_ != VK_NULL_HANDLE && ctx_->DestroyPipelineCache != nullptr) {
            ctx_->DestroyPipelineCache(ctx_->device, vk_pipe_cache_, nullptr);
            vk_pipe_cache_ = VK_NULL_HANDLE;
        }
    }
    entries_.clear();
    pending_aco_.clear();
    has_any_gfx_ssbo_write_.store(false, std::memory_order_relaxed);
    has_any_bindless_tic_heap_.store(false, std::memory_order_relaxed);
#ifndef MARIACHII_HOST_BUILD
    platform::shader_dm_reserve.Shutdown(ReleaseReserve);
#endif
}

uint64_t PipelineCache::HashSass(const Sm86Insn* insns, size_t count) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < count; ++i) {
        h = (h ^ insns[i].lo) * 1099511628211ull;
        h = (h ^ insns[i].hi) * 1099511628211ull;
    }
    return h;
}

const CompiledPipeline* PipelineCache::GetOrCompile(const Sm86Insn* vs_sass, size_t vs_count,
                                                    const Sm86Insn* fs_sass, size_t fs_count) {
    const uint64_t key = HashSass(vs_sass, vs_count) ^ (HashSass(fs_sass, fs_count) * 0x9e3779b97f4a7c15ull);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }

    const auto vs_res = Nx2SassCompiler::Compile(ShaderStage::Vertex, vs_sass, vs_count);
    const auto fs_res = Nx2SassCompiler::Compile(ShaderStage::Fragment, fs_sass, fs_count);
    if (!vs_res.ok || !fs_res.ok) {
        platform::Log("pipe_cache: SASS->SPIR-V compile failed");
        return nullptr;
    }

    const uint64_t t0 = platform::NowNs();
    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = vs_res.spirv.size() * sizeof(uint32_t);
    vsci.pCode = vs_res.spirv.data();
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) {
        return nullptr;
    }

    VkShaderModuleCreateInfo fsci{};
    fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsci.codeSize = fs_res.spirv.size() * sizeof(uint32_t);
    fsci.pCode = fs_res.spirv.data();
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return nullptr;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_format_;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipe_layout_;

    ShaderArenaGuard arena;
    if (!arena) {
        ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return nullptr;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    bool used_tier0 = false;
    const VkResult vr = CreateGraphicsPipelineTiered(gpci, /*allow_tier0=*/false, &used_tier0, &pipe);
    (void)used_tier0;
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    GlobalPsoTelemetry().gfx_monolithic_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        platform::Log("pipe_cache: vkCreateGraphicsPipelines (RADV ACO) failed: %d", vr);
        return nullptr;
    }

    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pipe_layout_;
    cp.sass_compile_us = vs_res.compile_us + fs_res.compile_us;
    cp.radv_aco_us = aco_us;
    cp.vs_spirv_bytes = vs_res.spirv.size() * 4;
    cp.fs_spirv_bytes = fs_res.spirv.size() * 4;
    cp.pipeline_id = pid;
    entries_.push_back(std::move(cp));
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::GetOrCompileCompute(const Sm86Insn* cs_sass, size_t cs_count,
                                                           VkPipelineLayout compute_layout) {
    const uint64_t key = HashSass(cs_sass, cs_count) ^ 0xC0FFEE4242424242ull;
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }

    const auto cs_res = Nx2SassCompiler::Compile(ShaderStage::Compute, cs_sass, cs_count);
    if (!cs_res.ok) {
        platform::Log("pipe_cache: compute SASS->SPIR-V compile failed");
        return nullptr;
    }

    const uint64_t t0 = platform::NowNs();
    VkShaderModuleCreateInfo csci{};
    csci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    csci.codeSize = cs_res.spirv.size() * sizeof(uint32_t);
    csci.pCode = cs_res.spirv.data();
    VkShaderModule cs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &csci, nullptr, &cs_mod) != VK_SUCCESS) {
        return nullptr;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cs_mod;
    cpci.stage.pName = "main";
    cpci.layout = compute_layout;

    ShaderArenaGuard arena;
    if (!arena) {
        ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
        return nullptr;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    bool used_tier0 = false;
    const VkResult vr = CreateComputePipelineTiered(cpci, /*allow_tier0=*/false, &used_tier0, &pipe);
    (void)used_tier0;
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    GlobalPsoTelemetry().cs_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        platform::Log("pipe_cache: vkCreateComputePipelines (RADV ACO) failed: %d", vr);
        return nullptr;
    }

    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = compute_layout;
    cp.sass_compile_us = cs_res.compile_us;
    cp.radv_aco_us = aco_us;
    cp.is_compute = true;
    cp.vs_spirv_bytes = cs_res.spirv.size() * 4;
    cp.pipeline_id = pid;
    entries_.push_back(std::move(cp));
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::PublishCompiledPipeline(CompiledPipeline&& cp, uint64_t vs_gpu_va,
                                                               uint64_t gs_gpu_va, uint64_t fs_gpu_va,
                                                               bool async_tag, bool* out_is_new,
                                                               uint64_t tcs_gpu_va, uint64_t tes_gpu_va) {
    if (out_is_new) *out_is_new = false;
    for (const auto& e : entries_) {
        if (e.key == cp.key && e.is_compute == cp.is_compute) {
            DestroyCompiledPipeline(cp);
            return &e;
        }
    }
    if (out_is_new) *out_is_new = true;
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    cp.pipeline_id = pid;
    cp.vs_gpu_va = vs_gpu_va;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.gs_gpu_va = gs_gpu_va;
    cp.fs_gpu_va = fs_gpu_va;
    if (cp.ptr_list_fill.valid) {
        has_ptr_list_fill_ = true;
        platform::Log("pipe_cache: IR pointer-list scatter-fill id=%u vs=0x%llx cb%u[0x%x] stride=%u words=%u [%u %u %u %u %u]",
                      pid, static_cast<unsigned long long>(vs_gpu_va),
                      cp.ptr_list_fill.cbuf_index, cp.ptr_list_fill.cbuf_offset,
                      cp.ptr_list_fill.stride, cp.ptr_list_fill.word_count,
                      cp.ptr_list_fill.words[0], cp.ptr_list_fill.words[1], cp.ptr_list_fill.words[2],
                      cp.ptr_list_fill.words[3], cp.ptr_list_fill.words[4]);
    }
    const bool has_vk_pipe = (cp.pipeline != VK_NULL_HANDLE);
    const double aco_us = cp.radv_aco_us;
    const bool is_mesh = cp.is_mesh_emul;
    const size_t vs_b = cp.vs_spirv_bytes;
    const size_t fs_b = cp.fs_spirv_bytes;
    const size_t bind_n = cp.bindings.size();
    const size_t dsize = cp.desc_set_size;
    const uint32_t blk_w = cp.mesh_block_words;
    const uint32_t max_p = cp.mesh_max_primitives;
    const uint32_t p_v = cp.mesh_prim_verts;
    if (!cp.is_compute && cp.has_wr_ssbo) {
        has_any_gfx_ssbo_write_.store(true, std::memory_order_release);
    }
    if (cp.uses_bindless_tic_heap) {
        has_any_bindless_tic_heap_.store(true, std::memory_order_release);
    }
    entries_.push_back(std::move(cp));
    if (has_vk_pipe) {
        if (is_mesh) {
            platform::Log("pipe_cache: RADV ACO MESH-EMUL%s PASS id=%u task=0x%llx mesh=0x%llx fs=0x%llx | blk=%uW prims=%u*%u bindings=%zu dsize=%zuB aco=%.2f ms",
                          async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(gs_gpu_va),
                          static_cast<unsigned long long>(vs_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va),
                          blk_w, max_p, p_v, bind_n, dsize, aco_us / 1000.0);
        } else if (pid <= 16u || gs_gpu_va != 0 || aco_us >= 5000.0) {
            if (gs_gpu_va != 0) {
                platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx gs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                              async_tag ? "(ASYNC)" : "", pid,
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(gs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              vs_b, fs_b, bind_n, dsize, aco_us / 1000.0);
            } else {
                platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                              async_tag ? "(ASYNC)" : "", pid,
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              vs_b, fs_b, bind_n, dsize, aco_us / 1000.0);
            }
        }
    }
    return &entries_.back();
}

uint64_t PipelineCache::ComputeSwitch2Key(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                          const Switch2GraphicsSpirvPair& pair,
                                          const uint32_t* vtx_attrib_regs,
                                          const uint32_t* vb_stride,
                                          uint32_t topology,
                                          uint32_t draw_flags,
                                          VkFormat color_fmt,
                                          uint32_t color_att_count,
                                          uint16_t vb_instanced_mask,
                                          uint32_t color_mask_packed,
                                          const VkFormat* color_fmts_in,
                                          const uint32_t* rt_blend,
                                          uint32_t stencil_state,
                                          VkFormat depth_fmt,
                                          uint64_t gs_gpu_va,
                                          uint64_t tcs_gpu_va,
                                          uint64_t tes_gpu_va,
                                          uint32_t tess_params,
                                          uint32_t patch_vertices,
                                          uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool has_tess = !pair.tcs_spirv.empty() && !pair.tes_spirv.empty() &&
                          (ctx_ != nullptr && ctx_->has_tessellation_shader);
    const bool has_gs = !pair.gs_spirv.empty();
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool dyn_topo = (dyn13 && !has_gs && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((rt_blend != nullptr || eds3_blend) ? (draw_flags & 0x80000400u)
                                                                                 : (draw_flags & 0xFFFFF408u))
                                          : (draw_flags & 0xFFFFFFFEu);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u) | 0x08000000u;
    const uint32_t key_stencil = dyn13 ? (stencil_state & stencil_static_mask) : stencil_state;
    const uint32_t key_cmask = eds3_cmask ? 0u : color_mask_packed;
    auto topo_class_key = [](uint32_t t) -> uint32_t {
        if (t == 0u) return 0xFu;
        if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
        return 0u; // PATCH_LIST (14) without tessellation clamps to TRIANGLE_LIST (0)
    };
    const uint32_t eff_topo = has_tess ? 14u : ((topology == 14u) ? 4u : topology);
    const uint32_t key_topo = dyn_topo ? topo_class_key(eff_topo) : eff_topo;
    uint32_t used_streams = 0u;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf < 16u) used_streams |= (1u << buf);
        }
    }
    const uint16_t eff_inst_mask = dyn_vi ? 0u : static_cast<uint16_t>(vb_instanced_mask & used_streams);
    uint64_t key = (vs_gpu_va * 0x9e3779b97f4a7c15ull) ^ (fs_gpu_va * 0xbf58476d1ce4e5b9ull) ^
                   (static_cast<uint64_t>(key_topo) << 48) ^
                   (static_cast<uint64_t>(att_cnt) << 52) ^
                   (static_cast<uint64_t>(eff_color_fmt) << 56) ^
                   (static_cast<uint64_t>(eff_inst_mask) * 0x94d049bb133111ebull) ^
                   (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
                   (static_cast<uint64_t>(key_draw_flags) * 0x517cc1b727220a95ull) ^
                   (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull) ^ 0x52563200ull;
    if (pair.f2i_nan_indefinite) key ^= 0x5c8eb2a66c68abe3ull;
    if (pair.xfb_layout_hash != 0ull) {
        key ^= pair.xfb_layout_hash * 0x94d049bb133111ebull ^ (pair.xfb_raster_discard ? 0x58464252ull : 0x58464231ull);
    }
    if (has_tess) {
        const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
        const uint32_t eff_pv = std::clamp(patch_vertices, 1u, max_patch);
        key ^= (tcs_gpu_va * 0x94d049bb133111ebull) ^
               (tes_gpu_va * 0x2545f4914f6cdd1dull) ^
               (static_cast<uint64_t>(tess_params) << 20) ^
               (static_cast<uint64_t>(eff_pv) << 40) ^ 0x54455353ull;
    }
    if (gs_gpu_va != 0) {
        key ^= gs_gpu_va * 0x517cc1b727220a95ull;
    }
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        key ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    if (eff_samples > 1u) {
        key ^= static_cast<uint64_t>(eff_samples) * 0x4D5341419E3779B9ull;
    }
    // Always mix compiled SPIR-V content into the pipeline key so distinct shader variants at
    // the same guest GPU VA (e.g. direct vs HLE indirect BaseVertex/BaseInstance draw params,
    // tex_cb_slot, viewport transform, or reused code addresses) never collide on a stale PSO.
    auto mix_spv = [&](const std::vector<uint32_t>& spv, uint64_t salt) {
        if (spv.empty()) return;
        key ^= salt ^ (static_cast<uint64_t>(spv.size()) * 0x9e3779b97f4a7c15ull);
        for (const uint32_t w : spv) key = (key * 1315423911ull) ^ w;
    };
    mix_spv(pair.vs_spirv, 0x5653535056ull);
    mix_spv(pair.fs_spirv, 0x4653535056ull);
    mix_spv(pair.gs_spirv, 0x4753535056ull);
    mix_spv(pair.tcs_spirv, 0x5443535056ull);
    mix_spv(pair.tes_spirv, 0x5445535056ull);
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        key = (key * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (rt_blend != nullptr && !eds3_blend) {
            key = (key * 1315423911ull) ^ static_cast<uint64_t>(rt_blend[ai]);
        }
    }
    if (dyn_vi) {
        key ^= gpu::tegra::PackVtxAttribTypeKey(vtx_attrib_regs) * 0x9e3779b97f4a7c15ull;
    } else if (vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        for (uint32_t s = 0; s < 16u; ++s) {
            if ((used_streams & (1u << s)) != 0u) {
                key ^= static_cast<uint64_t>(vb_stride[s]) * (0x100000001b3ull + s);
            }
        }
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg != 0 && ((reg >> 6) & 1u) == 0 && (reg & 0x1Fu) < 16u) {
                key ^= (static_cast<uint64_t>(reg) + a) * 0x9e3779b97f4a7c15ull;
            }
        }
    }
    return key;
}

bool PipelineCache::BuildSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                         const Switch2GraphicsSpirvPair& pair,
                                         const uint32_t* vtx_attrib_regs,
                                         const uint32_t* vb_stride,
                                         uint32_t topology,
                                         uint32_t draw_flags,
                                         VkFormat color_fmt,
                                         uint32_t color_att_count,
                                         uint16_t vb_instanced_mask,
                                         uint32_t color_mask_packed,
                                         const VkFormat* color_fmts_in,
                                         const uint32_t* rt_blend,
                                         uint32_t stencil_state,
                                         VkFormat depth_fmt,
                                         uint64_t gs_gpu_va,
                                         CompiledPipeline* out_cp,
                                         bool* out_transient_oom,
                                         uint64_t tcs_gpu_va,
                                         uint64_t tes_gpu_va,
                                         uint32_t tess_params,
                                         uint32_t patch_vertices,
                                         bool allow_tier0,
                                         uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp) return false;
    auto valid_spv = [](const std::vector<uint32_t>& s) {
        return s.size() >= 5u && s[0] == 0x07230203u;
    };
    if (!ctx_ || !ctx_->device || !pair.ok || !valid_spv(pair.vs_spirv) ||
        (!pair.fs_spirv.empty() && !valid_spv(pair.fs_spirv)) ||
        (!pair.gs_spirv.empty() && !valid_spv(pair.gs_spirv)) ||
        (!pair.tcs_spirv.empty() && !valid_spv(pair.tcs_spirv)) ||
        (!pair.tes_spirv.empty() && !valid_spv(pair.tes_spirv))) {
        return false;
    }
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool has_tcs = !pair.tcs_spirv.empty();
    const bool has_tes = !pair.tes_spirv.empty();
    if (has_tcs != has_tes || (has_tcs && !ctx_->has_tessellation_shader)) {
        platform::Log("pipe_cache: WARN rejected incomplete/unsupported tess pipeline (tcs=%d tes=%d feat=%d)",
                      has_tcs ? 1 : 0, has_tes ? 1 : 0, ctx_->has_tessellation_shader ? 1 : 0);
        return false;
    }
    const bool has_tess = has_tcs && has_tes && ctx_->has_tessellation_shader;
    const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
    if (has_tess && (pair.tcs_invocations == 0u || pair.tcs_invocations > max_patch)) {
        platform::Log("pipe_cache: WARN rejected tess pipeline tcs_invocations=%u max=%u (tcs=0x%llx tes=0x%llx)",
                      pair.tcs_invocations, max_patch,
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va));
        return false;
    }
    const bool has_gs = !pair.gs_spirv.empty();
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool dyn_topo = (dyn13 && !has_gs && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state);
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices, eff_samples);
    const bool has_fs = !pair.fs_spirv.empty();
    auto spv_has_exec_model = [](const std::vector<uint32_t>& spv, uint32_t want_model) -> bool {
        if (spv.size() < 8u || spv[0] != 0x07230203u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 15u && wc >= 3u) return spv[i + 1u] == want_model; // OpEntryPoint
            if (op != 17u && op != 10u && op != 11u && op != 14u) break;
            i += wc;
        }
        return false;
    };
    if (!spv_has_exec_model(pair.vs_spirv, 0u) ||
        (has_tess && (!spv_has_exec_model(pair.tcs_spirv, 1u) || !spv_has_exec_model(pair.tes_spirv, 2u))) ||
        (has_gs && !spv_has_exec_model(pair.gs_spirv, 3u)) ||
        (has_fs && !spv_has_exec_model(pair.fs_spirv, 4u))) {
        platform::Log("pipe_cache: WARN rejected invalid SPIR-V entry model (vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx)",
                      static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va),
                      static_cast<unsigned long long>(gs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }

    const uint64_t t0 = platform::NowNs();
    const bool use_gpl = pair.split_descriptor_sets && !has_gs && !has_tess && !pair.xfb_raster_discard &&
                         pair.xfb_layout_hash == 0ull && ctx_->has_gpl_fast_link && dyn13 &&
                         dyn_vi && dyn_topo &&
                         (att_cnt == 0u || (ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask)) &&
                         ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage;
    if (use_gpl) {
        if (BuildSwitch2GplPipeline(key, vs_gpu_va, fs_gpu_va, pair, topology,
                                    att_cnt, att_fmts, eff_depth_fmt, out_cp, out_transient_oom, allow_tier0,
                                    ((stencil_state >> 27) & 1u) != 0u, eff_samples)) {
            return true;
        }
        if (out_transient_oom && *out_transient_oom) return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(pair.bindings.size());
    for (const auto& b : pair.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = ((b.stage_mask & 1u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT) : 0u) |
                        ((b.stage_mask & 2u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT) : 0u) |
                        ((b.stage_mask & 8u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_GEOMETRY_BIT) : 0u) |
                        ((b.stage_mask & 16u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) : 0u) |
                        ((b.stage_mask & 32u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) : 0u);
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        vk_bindings.push_back(vb);
    }

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = static_cast<uint32_t>(vk_bindings.size());
    dslci.pBindings = vk_bindings.empty() ? nullptr : vk_bindings.data();
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
    pcr.offset = 0;
    pcr.size = 48u;
    VkDescriptorSetLayout mono_sets[3]{dsl, empty_set_dsl_, bindless_heap_dsl_};
    const bool pair_uses_heap = pair.uses_bindless_tic_heap ||
                                SpirvUsesDescriptorSet2(pair.vs_spirv) ||
                                SpirvUsesDescriptorSet2(pair.tcs_spirv) ||
                                SpirvUsesDescriptorSet2(pair.tes_spirv) ||
                                SpirvUsesDescriptorSet2(pair.gs_spirv) ||
                                SpirvUsesDescriptorSet2(pair.fs_spirv);
    const bool mono_heap = pair_uses_heap && bindless_heap_dsl_ != VK_NULL_HANDLE &&
                           empty_set_dsl_ != VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = mono_heap ? 3u : 1u;
    plci.pSetLayouts = mono_sets;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) != VK_SUCCESS) {
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = pair.vs_spirv.size() * sizeof(uint32_t);
    vsci.pCode = pair.vs_spirv.data();
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) {
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkShaderModule tcs_mod = VK_NULL_HANDLE;
    VkShaderModule tes_mod = VK_NULL_HANDLE;
    if (has_tess) {
        VkShaderModuleCreateInfo tcsci{};
        tcsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        tcsci.codeSize = pair.tcs_spirv.size() * sizeof(uint32_t);
        tcsci.pCode = pair.tcs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &tcsci, nullptr, &tcs_mod) != VK_SUCCESS) {
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
        VkShaderModuleCreateInfo tesci{};
        tesci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        tesci.codeSize = pair.tes_spirv.size() * sizeof(uint32_t);
        tesci.pCode = pair.tes_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &tesci, nullptr, &tes_mod) != VK_SUCCESS) {
            ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkShaderModule gs_mod = VK_NULL_HANDLE;
    if (has_gs) {
        VkShaderModuleCreateInfo gsci{};
        gsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        gsci.codeSize = pair.gs_spirv.size() * sizeof(uint32_t);
        gsci.pCode = pair.gs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &gsci, nullptr, &gs_mod) != VK_SUCCESS) {
            if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
            if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (has_fs) {
        VkShaderModuleCreateInfo fsci{};
        fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        fsci.codeSize = pair.fs_spirv.size() * sizeof(uint32_t);
        fsci.pCode = pair.fs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
            if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
            if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
            if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
    fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    fs_sg32.requiredSubgroupSize = 32u;
    auto spv_uses_subgroup = [](const std::vector<uint32_t>& spv) -> bool {
        if (spv.size() < 6u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = spv[i + 1u];
                if (cap >= 61u && cap <= 69u) return true;
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
        return false;
    };

    VkPipelineShaderStageCreateInfo stages[5]{};
    uint32_t stage_cnt = 0;
    stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_cnt].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[stage_cnt].module = vs_mod;
    stages[stage_cnt].pName = "main";
    ++stage_cnt;
    if (has_tess) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        stages[stage_cnt].module = tcs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        stages[stage_cnt].module = tes_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }
    if (has_gs) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        stages[stage_cnt].module = gs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }
    if (has_fs) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
            spv_uses_subgroup(pair.fs_spirv)) {
            stages[stage_cnt].pNext = &fs_sg32;
        }
        stages[stage_cnt].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[stage_cnt].module = fs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }

    std::vector<VkVertexInputBindingDescription> v_bindings;
    std::vector<VkVertexInputAttributeDescription> v_attribs;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        uint32_t used_s = 0;
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf >= 16u) continue;
            const uint32_t offset = (reg >> 7) & 0x3FFFu;
            const uint32_t size = (reg >> 21) & 0x3Fu;
            const uint32_t type = (reg >> 27) & 7u;
            const VkFormat fmt = gpu::tegra::DecodeMaxwellVertexFormat(size, type);
            if (fmt == VK_FORMAT_UNDEFINED) continue;
            VkVertexInputAttributeDescription ad{};
            ad.location = a;
            ad.binding = buf;
            ad.format = fmt;
            ad.offset = offset;
            v_attribs.push_back(ad);
            used_s |= (1u << buf);
        }
        for (uint32_t s = 0; s < 16u; ++s) {
            if ((used_s & (1u << s)) != 0) {
                VkVertexInputBindingDescription bd{};
                bd.binding = s;
                bd.stride = vb_stride[s];
                bd.inputRate = ((vb_instanced_mask & (1u << s)) != 0)
                                   ? VK_VERTEX_INPUT_RATE_INSTANCE
                                   : VK_VERTEX_INPUT_RATE_VERTEX;
                v_bindings.push_back(bd);
            }
        }
    }

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(v_bindings.size());
    vi.pVertexBindingDescriptions = v_bindings.empty() ? nullptr : v_bindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(v_attribs.size());
    vi.pVertexAttributeDescriptions = v_attribs.empty() ? nullptr : v_attribs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    if (has_tess) {
        ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        ia.primitiveRestartEnable = VK_FALSE;
    } else {
        const VkPrimitiveTopology req_topo = (topology == 14u)
                                                 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
                                                 : gpu::tegra::DecodeMaxwellTopology(topology);
        const bool is_line_topo =
            (topology == 1u || topology == 3u || topology == 10u || topology == 11u);
        ia.topology = (!dyn_topo || topology == 0u || is_line_topo)
                          ? (dyn_topo && is_line_topo ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : req_topo)
                          : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        ia.primitiveRestartEnable = (!dyn_topo && (ia.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                                                   ia.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP))
                                        ? VK_TRUE
                                        : VK_FALSE;
    }
    VkPipelineTessellationStateCreateInfo tess_ci{};
    tess_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
    tess_ci.patchControlPoints = std::clamp(patch_vertices, 1u, max_patch);
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend && att_cnt > 0u);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask && att_cnt > 0u);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const bool eds3_pmode = (ctx_ != nullptr && ctx_->has_eds3_polygon_mode);
    const bool eds3_logic = (ctx_ != nullptr && ctx_->has_eds3_logic_op_enable);
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv_ci{};
    pv_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT;
    pv_ci.provokingVertexMode = (((stencil_state >> 27) & 1u) != 0u)
                                    ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                    : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    if (ctx_ != nullptr && ctx_->has_provoking_vertex_last && ((stencil_state >> 27) & 1u) != 0u) {
        rs.pNext = &pv_ci;
    }
    rs.rasterizerDiscardEnable = (pair.xfb_raster_discard && !has_fs) ? VK_TRUE : VK_FALSE;
    rs.depthClampEnable = eds3_dclamp ? VK_FALSE : (((stencil_state >> 25) & 1u) ? VK_TRUE : VK_FALSE);
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = dyn13 ? static_cast<VkCullModeFlags>(VK_CULL_MODE_NONE)
                        : static_cast<VkCullModeFlags>((draw_flags >> 7) & 3u);
    rs.frontFace = dyn13 ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                         : (((draw_flags >> 9) & 1u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
    rs.depthBiasEnable = dyn13 ? VK_FALSE : (((draw_flags >> 11) & 1u) ? VK_TRUE : VK_FALSE);
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = static_cast<VkSampleCountFlagBits>(eff_samples);
    ms.alphaToCoverageEnable = eds3_a2c
                                   ? VK_FALSE
                                   : ((((stencil_state >> 26) & 1u) && has_fs && (pair.frag_color_mask & 0x8u) != 0u)
                                          ? VK_TRUE : VK_FALSE);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (dyn13) {
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = VK_FALSE;
    } else {
        ds.depthTestEnable = ((draw_flags & 2u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = ((draw_flags & 4u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = static_cast<VkCompareOp>((draw_flags >> 4) & 7u);
        gpu::tegra::UnpackStencilState(stencil_state, ds);
    }
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = ((draw_flags & 8u) != 0) ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 12) & 0xFu);
    cba.dstColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 16) & 0xFu);
    cba.colorBlendOp = static_cast<VkBlendOp>((draw_flags >> 20) & 0x7u);
    cba.srcAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 23) & 0xFu);
    cba.dstAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 27) & 0xFu);
    cba.alphaBlendOp = cba.colorBlendOp;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendAttachmentState cbas[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        if (eds3_blend) {
            cbas[ai].blendEnable = VK_FALSE;
            cbas[ai].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].colorBlendOp = VK_BLEND_OP_ADD;
            cbas[ai].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (rt_blend != nullptr) {
            gpu::tegra::UnpackRtBlend(rt_blend[ai], cbas[ai]);
        } else {
            cbas[ai] = cba;
        }
        if (gpu::tegra::IsIntegerVkFormat(att_fmts[ai])) {
            cbas[ai].blendEnable = VK_FALSE;
        }
        if (eds3_cmask) {
            cbas[ai].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        } else {
            const uint32_t guest_mask = (color_mask_packed >> (ai * 4u)) & 0xFu;
            const uint32_t shader_mask = (pair.frag_color_mask >> (ai * 4u)) & 0xFu;
            cbas[ai].colorWriteMask = static_cast<VkColorComponentFlags>(guest_mask & shader_mask);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;

    VkDynamicState dyn_states[32]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                  VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                  VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                                  VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                  VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    uint32_t dyn_cnt = 7u;
    if (dyn13) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_CULL_MODE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_FRONT_FACE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_OP;
    }
    if (dyn_topo) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    }
    if (dyn_vi) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    }
    if (eds3_blend) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    }
    if (eds3_cmask) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    }
    if (eds3_dclamp) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    }
    if (eds3_a2c) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    }
    if (eds3_pmode) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    }
    if (eds3_logic) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
    }
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = att_cnt;
    rend_ci.pColorAttachmentFormats = att_cnt > 0u ? att_fmts : nullptr;
    rend_ci.depthAttachmentFormat = eff_depth_fmt;
    rend_ci.stencilAttachmentFormat =
        (eff_depth_fmt == VK_FORMAT_D16_UNORM || eff_depth_fmt == VK_FORMAT_D32_SFLOAT)
            ? VK_FORMAT_UNDEFINED : eff_depth_fmt;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = stage_cnt;
    gpci.pStages = stages;
    gpci.pVertexInputState = dyn_vi ? nullptr : &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pTessellationState = has_tess ? &tess_ci : nullptr;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pl;

    ShaderArenaGuard arena;
    if (!arena) {
        if (out_transient_oom) *out_transient_oom = true;
        if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
        if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
        if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    bool used_tier0 = false;
    const VkResult vr = CreateGraphicsPipelineTiered(gpci, allow_tier0, &used_tier0, &pipe);
    arena.Finish();
    if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
    if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
    if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    GlobalPsoTelemetry().gfx_monolithic_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        platform::Log("pipe_cache: Switch2 RADV ACO failed: %d (vs=0x%llx gs=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(gs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = true;
    cp.is_tier0 = used_tier0;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.has_tess = has_tess;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.radv_aco_us = aco_us;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
    cp.pipeline_id = 0;
    cp.bindings = pair.bindings;
    cp.handle_programs = pair.handle_programs;
    cp.cbuf_need_mask[0] = pair.vs_cbuf_mask;
    cp.cbuf_need_mask[1] = pair.fs_cbuf_mask;
    cp.cbuf_need_mask[2] = pair.gs_cbuf_mask;
    cp.cbuf_need_mask[3] = pair.tcs_cbuf_mask;
    cp.cbuf_need_mask[4] = pair.tes_cbuf_mask;
    std::memcpy(cp.cbuf_need_sizes[0], pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[1], pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[2], pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[3], pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[4], pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
    cp.uses_render_area = pair.uses_render_area;
    cp.uses_rescaling = pair.uses_rescaling;
    cp.uses_bindless_tic_heap = mono_heap;
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = has_gs;
    cp.uses_vertex_id = false;
    {
        // Scan VS SPIR-V header decorations for BuiltIn VertexId(5), VertexIndex(42), or BaseVertex(4424).
        // When absent, per-draw vertex-buffer dead-prefix slicing via vertexOffset is 100% bit-exact.
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u /*OpFunction*/) break;
            if (op == 71u /*OpDecorate*/ && wc >= 4u && spv[i + 2u] == 11u /*BuiltIn*/) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) {
                    cp.uses_vertex_id = true;
                    break;
                }
            } else if (op == 72u /*OpMemberDecorate*/ && wc >= 5u && spv[i + 3u] == 11u /*BuiltIn*/) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) {
                    cp.uses_vertex_id = true;
                    break;
                }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) {
            cp.has_ssbo_write = true;
            break;
        }
    }
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(pair.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, pair.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PlanTicAccess(cp, pair);
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                                           const Switch2GraphicsSpirvPair& pair,
                                                           const uint32_t* vtx_attrib_regs,
                                                           const uint32_t* vb_stride,
                                                           uint32_t topology,
                                                           uint32_t draw_flags,
                                                           VkFormat color_fmt,
                                                           uint32_t color_att_count,
                                                           uint16_t vb_instanced_mask,
                                                           uint32_t color_mask_packed,
                                                           const VkFormat* color_fmts_in,
                                                           const uint32_t* rt_blend,
                                                           uint32_t stencil_state,
                                                           VkFormat depth_fmt,
                                                           uint64_t gs_gpu_va, bool* out_transient_oom,
                                                           uint64_t tcs_gpu_va, uint64_t tes_gpu_va,
                                                           uint32_t tess_params, uint32_t patch_vertices) {
    if (out_transient_oom) *out_transient_oom = false;
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2Pipeline(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride, topology,
                              draw_flags, color_fmt, color_att_count, vb_instanced_mask,
                              color_mask_packed, color_fmts_in, rt_blend, stencil_state,
                              depth_fmt, gs_gpu_va, &cp, out_transient_oom,
                              tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices)) {
        return nullptr;
    }
    return PublishCompiledPipeline(std::move(cp), vs_gpu_va, gs_gpu_va, fs_gpu_va, false, nullptr,
                                   tcs_gpu_va, tes_gpu_va);
}


const CompiledPipeline* PipelineCache::FindById(uint32_t pipeline_id) const {
    if (pipeline_id == 0 || pipeline_id > entries_.size()) return nullptr;
    return &entries_[pipeline_id - 1];
}

uint32_t PipelineCache::InvalidateShaderByVa(uint64_t gpu_va, uint32_t* out_gfx_evicted) {
    if (out_gfx_evicted) *out_gfx_evicted = 0u;
    if (gpu_va == 0ull) return 0u;
    const bool all = (gpu_va == UINT64_MAX);
    uint32_t evicted = 0u;
    uint32_t gfx_evicted = 0u;
    for (auto& e : entries_) {
        const bool match = all || (e.vs_gpu_va == gpu_va) || (e.tcs_gpu_va == gpu_va) ||
                           (e.tes_gpu_va == gpu_va) || (e.gs_gpu_va == gpu_va) ||
                           (e.fs_gpu_va == gpu_va) || (e.cs_gpu_va == gpu_va);
        if (!match) continue;
        if (e.key == 0ull && e.pipeline == VK_NULL_HANDLE &&
            e.mesh_cs_pipeline == VK_NULL_HANDLE && e.task_cs_pipeline == VK_NULL_HANDLE &&
            e.dist_cs_pipeline == VK_NULL_HANDLE) {
            continue;
        }
        const bool was_gfx = !e.is_compute;
        DestroyCompiledPipeline(e);
        e.key = 0ull;
        e.vs_gpu_va = 0ull;
        e.tcs_gpu_va = 0ull;
        e.tes_gpu_va = 0ull;
        e.gs_gpu_va = 0ull;
        e.fs_gpu_va = 0ull;
        e.cs_gpu_va = 0ull;
        e.has_tess = false;
        e.aco_deferred_hmma = false;
        e.aco_failed = false;
        e.has_wr_ssbo = false;
        ++evicted;
        if (was_gfx) ++gfx_evicted;
    }
    bool any_gfx_wr = false;
    bool any_bl_heap = false;
    for (const auto& e : entries_) {
        if (e.key == 0ull) continue;
        if (!e.is_compute && e.has_wr_ssbo) any_gfx_wr = true;
        if (e.uses_bindless_tic_heap) any_bl_heap = true;
        if (any_gfx_wr && any_bl_heap) break;
    }
    has_any_gfx_ssbo_write_.store(any_gfx_wr, std::memory_order_release);
    has_any_bindless_tic_heap_.store(any_bl_heap, std::memory_order_release);
    if (!pending_aco_.empty()) {
        pending_aco_.erase(
            std::remove_if(pending_aco_.begin(), pending_aco_.end(), [&](const PendingAcoJob& j) {
                return all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                       (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                       (j.fs_gpu_va == gpu_va);
            }),
            pending_aco_.end());
    }
    if (out_gfx_evicted) *out_gfx_evicted = gfx_evicted;
    return evicted;
}


} // namespace mariachii::shader

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/pipeline_cache_internal.h"

namespace mariachii::shader {

using namespace pipeline_cache_detail;

bool PipelineCache::BuildSwitch2ComputePipeline(uint64_t cs_gpu_va,
                                                const Switch2SpirvOutput& cs_out,
                                                const uint32_t workgroup[3],
                                                CompiledPipeline* out_cp,
                                                bool* out_transient_oom,
                                                bool allow_tier0) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp || !ctx_ || !ctx_->device || !cs_out.ok ||
        cs_out.spirv.size() < 5u || cs_out.spirv[0] != 0x07230203u) {
        return false;
    }
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    const uint64_t t0 = platform::NowNs();

    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(cs_out.bindings.size());
    for (const auto& b : cs_out.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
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
    VkPushConstantRange cpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48u};
    VkDescriptorSetLayout cs_sets[3]{dsl, empty_set_dsl_, bindless_heap_dsl_};
    const bool cs_uses_heap = cs_out.uses_bindless_tic_heap || SpirvUsesDescriptorSet2(cs_out.spirv);
    const bool cs_heap = cs_uses_heap && bindless_heap_dsl_ != VK_NULL_HANDLE &&
                         empty_set_dsl_ != VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = cs_heap ? 3u : 1u;
    plci.pSetLayouts = cs_sets;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &cpcr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) != VK_SUCCESS) {
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkShaderModule cs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = cs_out.spirv.size() * sizeof(uint32_t);
    smci.pCode = cs_out.spirv.data();
    if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &cs_mod) != VK_SUCCESS) {
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo cs_sg32{};
    cs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    cs_sg32.requiredSubgroupSize = 32u;
    bool cs_uses_sg = false;
    bool cs_uses_coop = false;
    if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
        cs_out.spirv.size() >= 6u) {
        size_t i = 5u;
        while (i < cs_out.spirv.size()) {
            const uint32_t wc = cs_out.spirv[i] >> 16;
            const uint32_t op = cs_out.spirv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > cs_out.spirv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = cs_out.spirv[i + 1u];
                if (cap >= 61u && cap <= 69u) cs_uses_sg = true;
                else if (cap == 6022u) { cs_uses_sg = true; cs_uses_coop = true; }
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    // VUID-02784: REQUIRE_FULL_SUBGROUPS_BIT with requiredSubgroupSize=32 requires local_size_x % 32 == 0.
    const bool full_sg_ok = ctx_->has_compute_full_subgroups &&
                            workgroup[0] >= 32u && (workgroup[0] % 32u) == 0u;
    cpci.stage.flags = ((cs_uses_coop && ctx_->has_compute_full_subgroups) || (cs_uses_sg && full_sg_ok))
                           ? static_cast<VkPipelineShaderStageCreateFlags>(
                                 VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
                           : 0u;
    cpci.stage.pNext = cs_uses_sg ? &cs_sg32 : nullptr;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cs_mod;
    cpci.stage.pName = "main";
    cpci.layout = pl;

    ShaderArenaGuard arena;
    if (!arena) {
        if (out_transient_oom) *out_transient_oom = true;
        ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    bool used_tier0 = false;
    const VkResult vr = CreateComputePipelineTiered(cpci, allow_tier0, &used_tier0, &pipe);
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    GlobalPsoTelemetry().cs_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        platform::Log("pipe_cache: Switch2 Compute RADV ACO failed: %d (cs=0x%llx)",
                      vr, static_cast<unsigned long long>(cs_gpu_va));
        return false;
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = true;
    cp.is_tier0 = used_tier0;
    cp.radv_aco_us = aco_us;
    cp.is_compute = true;
    cp.uses_hmma = cs_out.uses_hmma;
    cp.batch_transfer = cs_out.batch_transfer;
    cp.vs_spirv_bytes = cs_out.spirv.size() * 4;
    cp.bindings = cs_out.bindings;
    cp.has_ssbo_write = false;
    for (const auto& b : cs_out.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) {
            cp.has_ssbo_write = true;
            break;
        }
    }
    cp.handle_programs = cs_out.handle_programs;
    cp.uses_render_area = cs_out.uses_render_area;
    cp.uses_rescaling = cs_out.uses_rescaling;
    cp.uses_bindless_tic_heap = cs_heap;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(cs_out.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(cs_out.bindings.size());
    for (size_t bi = 0; bi < cs_out.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, cs_out.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (cs_out.bindings[bi].type != 0u && bi < 128u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2Compute(uint64_t cs_gpu_va,
                                                                  const Switch2SpirvOutput& cs_out,
                                                                  const uint32_t workgroup[3]) {
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    for (const auto& e : entries_) {
        if (e.key == key && e.is_compute) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2ComputePipeline(cs_gpu_va, cs_out, workgroup, &cp, nullptr)) {
        return nullptr;
    }
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    cp.pipeline_id = pid;
    cp.cs_gpu_va = cs_gpu_va;
    if (cp.batch_transfer.valid) {
        has_batch_transfer_ = true;
    }
    if (cp.uses_bindless_tic_heap) {
        has_any_bindless_tic_heap_.store(true, std::memory_order_release);
    }
    const double aco_us = cp.radv_aco_us;
    entries_.push_back(std::move(cp));
    platform::Log("pipe_cache: RADV ACO COMPUTE PASS id=%u cs=0x%llx wg=(%u,%u,%u) | cs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                  pid, static_cast<unsigned long long>(cs_gpu_va),
                  workgroup[0], workgroup[1], workgroup[2],
                  cs_out.spirv.size() * 4, cs_out.bindings.size(),
                  entries_.back().desc_set_size, aco_us / 1000.0);
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::ReflectAndEnqueueSwitch2Compute(uint64_t cs_gpu_va,
                                                                       Switch2SpirvOutput&& cs_out,
                                                                       const uint32_t workgroup[3]) {
    if (!ctx_ || !ctx_->device || !cs_out.ok || cs_out.spirv.empty()) {
        return nullptr;
    }
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    for (auto& e : entries_) {
        if (e.key == key && e.is_compute) {
            if (e.aco_deferred_hmma && !e.aco_failed && e.pipeline == VK_NULL_HANDLE) {
                e.aco_deferred_hmma = false;
                PendingAcoJob job{};
                job.kind = PendingAcoKind::Compute;
                job.pipeline_id = e.pipeline_id;
                job.vs_gpu_va = cs_gpu_va;
                job.cs_out = std::move(cs_out);
                job.workgroup[0] = workgroup[0];
                job.workgroup[1] = workgroup[1];
                job.workgroup[2] = workgroup[2];
                pending_aco_.push_back(std::move(job));
            }
            return &e;
        }
    }
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline_id = pid;
    cp.cs_gpu_va = cs_gpu_va;
    cp.is_compute = true;
    cp.uses_hmma = cs_out.uses_hmma;
    cp.batch_transfer = cs_out.batch_transfer;
    cp.vs_spirv_bytes = cs_out.spirv.size() * 4;
    cp.bindings = cs_out.bindings;
    cp.has_ssbo_write = false;
    for (const auto& b : cs_out.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) {
            cp.has_ssbo_write = true;
            break;
        }
    }
    cp.handle_programs = cs_out.handle_programs;
    cp.uses_render_area = cs_out.uses_render_area;
    cp.uses_rescaling = cs_out.uses_rescaling;
    cp.uses_bindless_tic_heap = cs_out.uses_bindless_tic_heap || SpirvUsesDescriptorSet2(cs_out.spirv);
    if (cp.uses_bindless_tic_heap) {
        has_any_bindless_tic_heap_.store(true, std::memory_order_release);
    }
    cp.resolve_binding_indices.reserve(cs_out.bindings.size());
    for (size_t bi = 0; bi < cs_out.bindings.size(); ++bi) {
        if (cs_out.bindings[bi].type != 0u && bi < 128u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    if (cp.batch_transfer.valid) {
        has_batch_transfer_ = true;
        const auto& bt = cp.batch_transfer;
        platform::Log("pipe_cache: IR batch copy/fill id=%u cs=0x%llx cb%u(+cb%u@%u) stride=%u dst=0x%x src=0x%x cnt=0x%x op=0x%x vec=%u fill=%u tail=0x%x",
                      pid, static_cast<unsigned long long>(cs_gpu_va),
                      bt.base_cbuf, bt.overflow_cbuf, bt.overflow_wg, bt.stride_bytes,
                      bt.dst_offset, bt.src_offset, bt.count_offset, bt.op_offset,
                      bt.vec_bit, bt.fill_bit, bt.tail_mask);
        entries_.push_back(std::move(cp));
        return &entries_.back();
    }
    entries_.push_back(std::move(cp));

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Compute;
    job.pipeline_id = pid;
    job.vs_gpu_va = cs_gpu_va;
    job.cs_out = std::move(cs_out);
    job.workgroup[0] = workgroup[0];
    job.workgroup[1] = workgroup[1];
    job.workgroup[2] = workgroup[2];
    pending_aco_.push_back(std::move(job));
    return &entries_.back();
}

uint64_t PipelineCache::ComputeSwitch2MeshKey(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                              uint64_t fs_gpu_va,
                                              uint32_t draw_flags,
                                              VkFormat color_fmt,
                                              uint32_t color_att_count,
                                              uint32_t color_mask_packed,
                                              const VkFormat* color_fmts_in,
                                              const uint32_t* rt_blend,
                                              uint32_t stencil_state,
                                              VkFormat depth_fmt, bool f2i_nan_indefinite,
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
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((rt_blend != nullptr || eds3_blend) ? (draw_flags & 0x00000400u)
                                                                                 : (draw_flags & 0x7FFFF408u))
                                          : (draw_flags & 0x7FFFFFFEu);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u) | 0x08000000u;
    const uint32_t key_stencil = dyn13 ? (stencil_state & stencil_static_mask) : stencil_state;
    const uint32_t key_cmask = eds3_cmask ? 0u : color_mask_packed;
    uint64_t key = (f2i_nan_indefinite ? 0x5c8eb2a66c68abe3ull : 0ull) ^
                   (task_gpu_va * 0x94d049bb133111ebull) ^ (mesh_gpu_va * 0x9e3779b97f4a7c15ull) ^
                   (fs_gpu_va * 0xbf58476d1ce4e5b9ull) ^
                   (static_cast<uint64_t>(att_cnt) << 52) ^
                   (static_cast<uint64_t>(eff_color_fmt) << 56) ^
                   (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
                   (static_cast<uint64_t>(key_draw_flags) * 0x517cc1b727220a95ull) ^
                   (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull) ^ 0x4D455348ull;
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        key ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    if (eff_samples > 1u) {
        key ^= static_cast<uint64_t>(eff_samples) * 0x4D5341419E3779B9ull;
    }
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        key = (key * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (rt_blend != nullptr && !eds3_blend) {
            key = (key * 1315423911ull) ^ static_cast<uint64_t>(rt_blend[ai]);
        }
    }
    return key;
}


bool PipelineCache::BuildSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                             uint64_t fs_gpu_va,
                                             const Switch2MeshSpirvBundle& bundle,
                                             uint32_t draw_flags,
                                             VkFormat color_fmt,
                                             uint32_t color_att_count,
                                             uint32_t color_mask_packed,
                                             const VkFormat* color_fmts_in,
                                             const uint32_t* rt_blend,
                                             uint32_t stencil_state,
                                             VkFormat depth_fmt,
                                             CompiledPipeline* out_cp,
                                             bool* out_transient_oom,
                                             bool allow_tier0,
                                             uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp) return false;
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite, eff_samples);
    auto valid_spv = [](const std::vector<uint32_t>& s) {
        return s.size() >= 5u && s[0] == 0x07230203u;
    };
    if (!ctx_ || !ctx_->device || !bundle.ok || !valid_spv(bundle.mesh_cs_spirv) ||
        (bundle.has_task && !valid_spv(bundle.task_cs_spirv)) ||
        (!bundle.fs_spirv.empty() && !valid_spv(bundle.fs_spirv))) {
        return false;
    }

    const uint64_t t0 = platform::NowNs();
    const uint32_t aux_cnt = bundle.has_task ? 4u : 1u;

    auto make_vk_binding = [](const DescriptorBindingSpec& b, VkShaderStageFlags sf) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = sf;
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        return vb;
    };

    const bool use_split_gpl =
        bundle.split_descriptor_sets && ctx_->has_gpl_fast_link && dyn13 &&
        ctx_->has_vertex_input_dynamic_state && ctx_->has_eds3_blend &&
        ctx_->has_eds3_color_write_mask && ctx_->has_eds3_depth_clamp_enable &&
        ctx_->has_eds3_alpha_to_coverage;

    if (use_split_gpl) {
        std::vector<VkDescriptorSetLayoutBinding> task_vk_b;
        std::vector<VkDescriptorSetLayoutBinding> mesh_vk_b;
        std::vector<VkDescriptorSetLayoutBinding> fs_vk_b;
        task_vk_b.reserve(bundle.bindings.size() + 1u);
        mesh_vk_b.reserve(bundle.bindings.size() + aux_cnt);
        fs_vk_b.reserve(bundle.bindings.size());
        for (const auto& b : bundle.bindings) {
            if ((b.stage_mask & 2u) != 0u) {
                fs_vk_b.push_back(make_vk_binding(b, VK_SHADER_STAGE_FRAGMENT_BIT));
            } else if (bundle.has_task && (b.stage_mask & 1u) != 0u) {
                task_vk_b.push_back(make_vk_binding(b, VK_SHADER_STAGE_COMPUTE_BIT));
            } else {
                mesh_vk_b.push_back(make_vk_binding(b, VK_SHADER_STAGE_COMPUTE_BIT));
            }
        }
        const uint32_t task_payload_binding = static_cast<uint32_t>(task_vk_b.size());
        if (bundle.has_task) {
            VkDescriptorSetLayoutBinding pb{};
            pb.binding = task_payload_binding;
            pb.descriptorCount = 1u;
            pb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            pb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            task_vk_b.push_back(pb);
        }
        for (uint32_t a = 0; a < aux_cnt; ++a) {
            VkDescriptorSetLayoutBinding ab{};
            ab.binding = bundle.output_binding + a;
            ab.descriptorCount = 1u;
            ab.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ab.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            mesh_vk_b.push_back(ab);
        }
        std::vector<VkDescriptorSetLayoutBinding> emul_vs_vk_b;
        emul_vs_vk_b.reserve(bundle.has_task ? 2u : 1u);
        {
            VkDescriptorSetLayoutBinding ob{};
            ob.binding = 0u;
            ob.descriptorCount = 1u;
            ob.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ob.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            emul_vs_vk_b.push_back(ob);
            if (bundle.has_task) {
                ob.binding = 1u;
                emul_vs_vk_b.push_back(ob);
            }
        }

        const VkDescriptorSetLayout mesh_dsl = GetOrCreateCachedDsl(mesh_vk_b, 5u);
        const VkDescriptorSetLayout emul_vs_dsl = GetOrCreateCachedDsl(emul_vs_vk_b, 1u);
        const VkDescriptorSetLayout fs_dsl = GetOrCreateCachedDsl(fs_vk_b, 2u);
        if (mesh_dsl == VK_NULL_HANDLE || emul_vs_dsl == VK_NULL_HANDLE || fs_dsl == VK_NULL_HANDLE) return false;
        const bool mesh_with_heap = (bundle.uses_bindless_tic_heap ||
                                     SpirvUsesDescriptorSet2(bundle.task_cs_spirv) ||
                                     SpirvUsesDescriptorSet2(bundle.mesh_cs_spirv) ||
                                     SpirvUsesDescriptorSet2(bundle.fs_spirv)) &&
                                    bindless_heap_dsl_ != VK_NULL_HANDLE &&
                                    empty_set_dsl_ != VK_NULL_HANDLE;
        const VkPipelineLayout mesh_pl =
            GetOrCreateSingleSetLayout(mesh_dsl, 48u, VK_SHADER_STAGE_COMPUTE_BIT, mesh_with_heap);
        const VkPipelineLayout emul_vs_pl = GetOrCreateIndependentLayout(emul_vs_dsl, VK_NULL_HANDLE, mesh_with_heap);
        const VkPipelineLayout fs_pl = GetOrCreateIndependentLayout(VK_NULL_HANDLE, fs_dsl, mesh_with_heap);
        const VkPipelineLayout comb_pl = GetOrCreateIndependentLayout(emul_vs_dsl, fs_dsl, mesh_with_heap);
        if (mesh_pl == VK_NULL_HANDLE || emul_vs_pl == VK_NULL_HANDLE ||
            fs_pl == VK_NULL_HANDLE || comb_pl == VK_NULL_HANDLE) return false;

        bool any_tier0 = false;
        const uint64_t t_cs0 = platform::NowNs();
        bool m_t0 = false, t_t0 = false, d_t0 = false;
        const VkPipeline mesh_cs_pipe = GetOrCreateCachedMeshCompute(bundle.mesh_cs_spirv, mesh_pl, out_transient_oom, allow_tier0, &m_t0);
        any_tier0 |= m_t0;
        VkDescriptorSetLayout task_dsl = VK_NULL_HANDLE;
        VkPipelineLayout task_pl = VK_NULL_HANDLE;
        VkPipeline task_cs_pipe = VK_NULL_HANDLE;
        VkDescriptorSetLayout dist_dsl = VK_NULL_HANDLE;
        VkPipelineLayout dist_pl = VK_NULL_HANDLE;
        VkPipeline dist_cs_pipe = VK_NULL_HANDLE;
        if (mesh_cs_pipe != VK_NULL_HANDLE && bundle.has_task) {
            task_dsl = GetOrCreateCachedDsl(task_vk_b, 5u);
            if (task_dsl != VK_NULL_HANDLE) {
                task_pl = GetOrCreateSingleSetLayout(task_dsl, 48u, VK_SHADER_STAGE_COMPUTE_BIT, mesh_with_heap);
                if (task_pl != VK_NULL_HANDLE) {
                    task_cs_pipe = GetOrCreateCachedMeshCompute(bundle.task_cs_spirv, task_pl, out_transient_oom, allow_tier0, &t_t0);
                    any_tier0 |= t_t0;
                }
            }
            if (!has_shared_dist_pipe_) {
                std::vector<VkDescriptorSetLayoutBinding> db(4u);
                for (uint32_t i = 0; i < 4u; ++i) {
                    db[i].binding = i;
                    db[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    db[i].descriptorCount = 1u;
                    db[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                }
                dist_dsl = GetOrCreateCachedDsl(db, 4u);
                if (dist_dsl != VK_NULL_HANDLE) {
                    dist_pl = GetOrCreateSingleSetLayout(dist_dsl, 24u, VK_SHADER_STAGE_COMPUTE_BIT);
                    if (dist_pl != VK_NULL_HANDLE) {
                        dist_cs_pipe = GetOrCreateCachedMeshCompute(bundle.dist_cs_spirv, dist_pl, out_transient_oom, false, &d_t0);
                    }
                }
            }
        }
        const uint64_t cs_ns = platform::NowNs() - t_cs0;
        compile_ns_.fetch_add(cs_ns, std::memory_order_relaxed);
        RecordWorkerCompileEffort(t_cs0, cs_ns);
        if (mesh_cs_pipe == VK_NULL_HANDLE ||
            (bundle.has_task && (task_cs_pipe == VK_NULL_HANDLE ||
                                 (!has_shared_dist_pipe_ && dist_cs_pipe == VK_NULL_HANDLE)))) {
            platform::Log("pipe_cache: Switch2 Mesh(GPL) compute ACO failed mesh=0x%llx task=0x%llx",
                          static_cast<unsigned long long>(mesh_gpu_va),
                          static_cast<unsigned long long>(task_gpu_va));
            return false;
        }

        const uint32_t topo_class = (bundle.topology == 0u) ? 2u : ((bundle.topology == 1u) ? 1u : 0u);
        const VkPrimitiveTopology vk_topo =
            (bundle.topology == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                    : ((bundle.topology == 1u) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                               : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        const VkPipeline vi_lib = GetOrCreateGplViLib(topo_class, vk_topo, out_transient_oom);
        if (vi_lib == VK_NULL_HANDLE) return false;
        bool vs_t0 = false, fs_t0 = false;
        const VkPipeline vs_lib = GetOrCreateGplVsLib(bundle.emul_vs_spirv, emul_vs_dsl, emul_vs_pl, out_transient_oom, allow_tier0, &vs_t0, mesh_with_heap, ((stencil_state >> 27) & 1u) != 0u);
        if (vs_lib == VK_NULL_HANDLE) return false;
        any_tier0 |= vs_t0;
        const bool fs_use_sg32 = ctx_->has_subgroup_size_control &&
                                 (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                                 GplSpirvUsesSubgroup(bundle.fs_spirv);
        const VkPipeline fs_lib = GetOrCreateGplFsLib(bundle.fs_spirv, true, fs_use_sg32, fs_dsl, fs_pl, out_transient_oom, allow_tier0, &fs_t0, mesh_with_heap, eff_samples);
        if (fs_lib == VK_NULL_HANDLE) return false;
        any_tier0 |= fs_t0;
        const VkPipeline foi_lib = GetOrCreateGplFoiLib(att_cnt, att_fmts, eff_depth_fmt, out_transient_oom, eff_samples);
        if (foi_lib == VK_NULL_HANDLE) return false;

        const uint64_t t_link0 = platform::NowNs();
        VkPipeline libs[4]{vi_lib, vs_lib, fs_lib, foi_lib};
        VkPipelineLibraryCreateInfoKHR link_ci{};
        link_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
        link_ci.libraryCount = 4u;
        link_ci.pLibraries = libs;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &link_ci;
        gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        gpci.layout = comb_pl;

        VkPipeline gfx_pipe = VK_NULL_HANDLE;
        const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &gfx_pipe);
        const uint64_t link_ns = platform::NowNs() - t_link0;
        compile_ns_.fetch_add(link_ns, std::memory_order_relaxed);
        RecordWorkerCompileEffort(t_link0, link_ns);
        const uint64_t elapsed_ns = platform::NowNs() - t0;
        GlobalPsoTelemetry().mesh_aco_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().mesh_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
        if (vr != VK_SUCCESS || gfx_pipe == VK_NULL_HANDLE) {
            if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
            platform::Log("pipe_cache: Switch2 Mesh GPL fast-link failed: %d (mesh=0x%llx fs=0x%llx)",
                          vr, static_cast<unsigned long long>(mesh_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va));
            return false;
        }
        GlobalPsoTelemetry().gpl_link_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().gpl_link_ns.fetch_add(link_ns, std::memory_order_relaxed);

        CompiledPipeline cp{};
        cp.key = key;
        cp.pipeline = gfx_pipe;
        cp.layout = comb_pl;
        cp.desc_layout = emul_vs_dsl;
        cp.desc_layout_fs = fs_dsl;
        cp.task_layout = task_pl;
        cp.task_desc_layout = task_dsl;
        cp.mesh_layout = mesh_pl;
        cp.mesh_desc_layout = mesh_dsl;
        cp.owns_layouts = false;
        cp.owns_mesh_cs_pipes = false;
        cp.uses_split_sets = true;
        cp.is_tier0 = any_tier0;
        cp.frag_color_mask = bundle.frag_color_mask;
        cp.has_fs = true;
        cp.radv_aco_us = static_cast<double>(elapsed_ns) / 1000.0;
        cp.pipeline_id = 0;
        cp.bindings = bundle.bindings;
        cp.handle_programs = bundle.handle_programs;
        bundle.ResolveConstantRanges(cp.cbuf_need_mask, cp.cbuf_need_sizes);
        cp.uses_render_area = bundle.uses_render_area;
        cp.uses_rescaling = bundle.uses_rescaling;
        cp.uses_bindless_tic_heap = mesh_with_heap;
        for (const auto& b : bundle.bindings) {
            if (b.is_written || IsBdaSpanTableWriteBinding(b)) { cp.has_ssbo_write = true; break; }
        }
        cp.is_mesh_emul = true;
        cp.mesh_has_task = bundle.has_task;
        cp.mesh_cs_pipeline = mesh_cs_pipe;
        cp.task_cs_pipeline = task_cs_pipe;
        cp.dist_cs_pipeline = dist_cs_pipe;
        cp.dist_layout = dist_pl;
        cp.dist_desc_layout = dist_dsl;
        cp.mesh_block_words = bundle.block_words;
        cp.mesh_max_primitives = bundle.max_primitives;
        cp.mesh_prim_verts = bundle.primitive_vertices;
        cp.mesh_payload_stride = bundle.payload_stride;

        const size_t align = (ctx_->desc_buf_props.descriptorBufferOffsetAlignment >= 16u)
                                 ? static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment)
                                 : 64u;
        auto align_up = [align](size_t v) -> size_t { return (v + align - 1u) & ~(align - 1u); };
        size_t vs_sz = 0, fs_sz = 0, task_sz = 0, mesh_sz = 0;
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, emul_vs_dsl, &vs_sz);
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, fs_dsl, &fs_sz);
        if (bundle.has_task) ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, task_dsl, &task_sz);
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, mesh_dsl, &mesh_sz);
        const size_t vs_sz_al = align_up(vs_sz);
        const size_t fs_sz_al = align_up(fs_sz);
        const size_t task_base = vs_sz_al + fs_sz_al;
        const size_t task_sz_al = bundle.has_task ? align_up(task_sz) : 0u;
        const size_t mesh_base = task_base + task_sz_al;
        cp.desc_set_size_vs = vs_sz_al;
        cp.desc_set_size_fs = fs_sz;
        cp.mesh_desc_off_task = task_base;
        cp.mesh_desc_off_mesh = mesh_base;
        cp.desc_set_size = mesh_base + mesh_sz;

        cp.binding_offsets.resize(bundle.bindings.size(), 0);
        cp.resolve_binding_indices.reserve(bundle.bindings.size());
        for (size_t bi = 0; bi < bundle.bindings.size(); ++bi) {
            const auto& b = bundle.bindings[bi];
            size_t boff = 0;
            if ((b.stage_mask & 2u) != 0u) {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, fs_dsl, b.binding, &boff);
                cp.binding_offsets[bi] = vs_sz_al + boff;
            } else if (bundle.has_task && (b.stage_mask & 1u) != 0u) {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, task_dsl, b.binding, &boff);
                cp.binding_offsets[bi] = task_base + boff;
            } else {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_dsl, b.binding, &boff);
                cp.binding_offsets[bi] = mesh_base + boff;
            }
            if (bi < 128u && b.type != 0u) {
                cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
            }
        }
        PlanTicAccess(cp, bundle);
        PopulateBindingResolveMeta(cp);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, emul_vs_dsl, 0u, &cp.mesh_gfx_aux_offsets[0]);
        if (bundle.has_task) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, emul_vs_dsl, 1u, &cp.mesh_gfx_aux_offsets[1]);
            size_t tpo = 0;
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, task_dsl, task_payload_binding, &tpo);
            cp.task_payload_offset = task_base + tpo;
        }
        for (uint32_t a = 0; a < aux_cnt; ++a) {
            size_t mao = 0;
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, mesh_dsl, bundle.output_binding + a, &mao);
            cp.mesh_aux_offsets[a] = mesh_base + mao;
        }
        if (bundle.has_task && dist_dsl != VK_NULL_HANDLE) {
            ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dist_dsl, &cp.dist_desc_set_size);
            for (uint32_t i = 0; i < 4u; ++i) {
                ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dist_dsl, i, &cp.dist_binding_offsets[i]);
            }
        }
        *out_cp = std::move(cp);
        return true;
    }

    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(bundle.bindings.size() + aux_cnt);
    for (const auto& b : bundle.bindings) {
        vk_bindings.push_back(
            make_vk_binding(b, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT));
    }
    for (uint32_t a = 0; a < aux_cnt; ++a) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = bundle.output_binding + a;
        vb.descriptorCount = 1u;
        vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;
        vk_bindings.push_back(vb);
    }

    const VkDescriptorSetLayout dsl = GetOrCreateCachedDsl(vk_bindings, 3u);
    if (dsl == VK_NULL_HANDLE) return false;
    const bool mono_mesh_heap = (bundle.uses_bindless_tic_heap ||
                                 SpirvUsesDescriptorSet2(bundle.task_cs_spirv) ||
                                 SpirvUsesDescriptorSet2(bundle.mesh_cs_spirv) ||
                                 SpirvUsesDescriptorSet2(bundle.fs_spirv)) &&
                                bindless_heap_dsl_ != VK_NULL_HANDLE &&
                                empty_set_dsl_ != VK_NULL_HANDLE;
    const VkPipelineLayout pl =
        GetOrCreateSingleSetLayout(dsl, 48u, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT, mono_mesh_heap);
    if (pl == VK_NULL_HANDLE) return false;

    bool mono_t0 = false, m_t0 = false, t_t0 = false;
    const VkPipeline mesh_cs_pipe = GetOrCreateCachedMeshCompute(bundle.mesh_cs_spirv, pl, out_transient_oom, allow_tier0, &m_t0);
    mono_t0 |= m_t0;
    VkPipeline task_cs_pipe = VK_NULL_HANDLE;
    VkPipeline dist_cs_pipe = VK_NULL_HANDLE;
    VkPipelineLayout dist_pl = VK_NULL_HANDLE;
    VkDescriptorSetLayout dist_dsl = VK_NULL_HANDLE;
    if (mesh_cs_pipe != VK_NULL_HANDLE && bundle.has_task) {
        task_cs_pipe = GetOrCreateCachedMeshCompute(bundle.task_cs_spirv, pl, out_transient_oom, allow_tier0, &t_t0);
        mono_t0 |= t_t0;
        if (!has_shared_dist_pipe_) {
            std::vector<VkDescriptorSetLayoutBinding> db(4u);
            for (uint32_t i = 0; i < 4u; ++i) {
                db[i].binding = i;
                db[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                db[i].descriptorCount = 1u;
                db[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            dist_dsl = GetOrCreateCachedDsl(db, 4u);
            if (dist_dsl != VK_NULL_HANDLE) {
                dist_pl = GetOrCreateSingleSetLayout(dist_dsl, 24u, VK_SHADER_STAGE_COMPUTE_BIT);
                if (dist_pl != VK_NULL_HANDLE) {
                    dist_cs_pipe = GetOrCreateCachedMeshCompute(bundle.dist_cs_spirv, dist_pl, out_transient_oom, false, nullptr);
                }
            }
        }
    }

    auto cleanup_fail = [&]() -> bool {
        // Cached DSLs, PipelineLayouts, and Mesh/Task/Dist compute sub-pipelines are owned by
        // PipelineCache's shared tables and destroyed cleanly in DestroyGplCaches().
        return false;
    };
    if (mesh_cs_pipe == VK_NULL_HANDLE ||
        (bundle.has_task && (task_cs_pipe == VK_NULL_HANDLE ||
                             (!has_shared_dist_pipe_ && dist_cs_pipe == VK_NULL_HANDLE)))) {
        platform::Log("pipe_cache: Switch2 Mesh compute ACO failed mesh=0x%llx task=0x%llx",
                      static_cast<unsigned long long>(mesh_gpu_va), static_cast<unsigned long long>(task_gpu_va));
        return cleanup_fail();
    }

    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  bundle.emul_vs_spirv.size() * sizeof(uint32_t), bundle.emul_vs_spirv.data()};
    VkShaderModuleCreateInfo fsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  bundle.fs_spirv.size() * sizeof(uint32_t), bundle.fs_spirv.data()};
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS ||
        ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        if (vs_mod) ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        if (fs_mod) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        return cleanup_fail();
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
    fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    fs_sg32.requiredSubgroupSize = 32u;
    bool fs_use_sg32 = false;
    if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
        bundle.fs_spirv.size() >= 6u) {
        size_t i = 5u;
        while (i < bundle.fs_spirv.size()) {
            const uint32_t wc = bundle.fs_spirv[i] >> 16;
            const uint32_t op = bundle.fs_spirv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > bundle.fs_spirv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = bundle.fs_spirv[i + 1u];
                if (cap >= 61u && cap <= 69u) { fs_use_sg32 = true; break; }
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].pNext = fs_use_sg32 ? &fs_sg32 : nullptr;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = (bundle.topology == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                          : ((bundle.topology == 1u) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                                     : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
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
                                   : ((((stencil_state >> 26) & 1u) && (bundle.frag_color_mask & 0x8u) != 0u)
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
            const uint32_t gmask = (color_mask_packed >> (ai * 4u)) & 0xFu;
            const uint32_t smask = (bundle.frag_color_mask >> (ai * 4u)) & 0xFu;
            cbas[ai].colorWriteMask = static_cast<VkColorComponentFlags>(gmask & smask);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;
    VkDynamicState dyn_states[32] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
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
    if (eds3_blend) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    }
    if (eds3_cmask) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    if (eds3_dclamp) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    if (eds3_a2c) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    if (eds3_pmode) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    if (eds3_logic) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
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
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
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
        ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return cleanup_fail();
    }
    VkPipeline gfx_pipe = VK_NULL_HANDLE;
    bool gfx_t0 = false;
    const VkResult vr = CreateGraphicsPipelineTiered(gpci, allow_tier0, &gfx_t0, &gfx_pipe);
    mono_t0 |= gfx_t0;
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    GlobalPsoTelemetry().mesh_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().mesh_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;
    if (vr != VK_SUCCESS || gfx_pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        platform::Log("pipe_cache: Switch2 Mesh GFX ACO failed: %d (mesh=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(mesh_gpu_va), static_cast<unsigned long long>(fs_gpu_va));
        return cleanup_fail();
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = gfx_pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = false;
    cp.owns_mesh_cs_pipes = false;
    cp.is_tier0 = mono_t0;
    cp.frag_color_mask = bundle.frag_color_mask;
    cp.has_fs = true;
    cp.radv_aco_us = aco_us;
    cp.pipeline_id = 0;
    cp.bindings = bundle.bindings;
    cp.handle_programs = bundle.handle_programs;
    bundle.ResolveConstantRanges(cp.cbuf_need_mask, cp.cbuf_need_sizes);
    cp.uses_render_area = bundle.uses_render_area;
    cp.uses_rescaling = bundle.uses_rescaling;
    cp.uses_bindless_tic_heap = mono_mesh_heap;
    for (const auto& b : bundle.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) { cp.has_ssbo_write = true; break; }
    }
    cp.is_mesh_emul = true;
    cp.uses_split_sets = bundle.split_descriptor_sets;
    cp.mesh_has_task = bundle.has_task;
    cp.mesh_cs_pipeline = mesh_cs_pipe;
    cp.task_cs_pipeline = task_cs_pipe;
    cp.dist_cs_pipeline = dist_cs_pipe;
    cp.dist_layout = dist_pl;
    cp.dist_desc_layout = dist_dsl;
    cp.mesh_block_words = bundle.block_words;
    cp.mesh_max_primitives = bundle.max_primitives;
    cp.mesh_prim_verts = bundle.primitive_vertices;
    cp.mesh_payload_stride = bundle.payload_stride;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(bundle.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(bundle.bindings.size());
    for (size_t bi = 0; bi < bundle.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, bundle.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (bi < 128u && bundle.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PlanTicAccess(cp, bundle);
    PopulateBindingResolveMeta(cp);
    for (uint32_t a = 0; a < aux_cnt; ++a) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, bundle.output_binding + a,
                                                     &cp.mesh_aux_offsets[a]);
    }
    if (bundle.has_task && dist_dsl != VK_NULL_HANDLE) {
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dist_dsl, &cp.dist_desc_set_size);
        for (uint32_t i = 0; i < 4u; ++i) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dist_dsl, i, &cp.dist_binding_offsets[i]);
        }
    }
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2Mesh(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                                               uint64_t fs_gpu_va,
                                                               const Switch2MeshSpirvBundle& bundle,
                                                               uint32_t draw_flags,
                                                               VkFormat color_fmt,
                                                               uint32_t color_att_count,
                                                               uint32_t color_mask_packed,
                                                               const VkFormat* color_fmts_in,
                                                               const uint32_t* rt_blend,
                                                               uint32_t stencil_state,
                                                               VkFormat depth_fmt, bool* out_transient_oom) {
    if (out_transient_oom) *out_transient_oom = false;
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2MeshPipeline(task_gpu_va, mesh_gpu_va, fs_gpu_va, bundle, draw_flags,
                                  color_fmt, color_att_count, color_mask_packed, color_fmts_in,
                                  rt_blend, stencil_state, depth_fmt, &cp, out_transient_oom)) {
        return nullptr;
    }
    return PublishCompiledPipeline(std::move(cp), mesh_gpu_va, task_gpu_va, fs_gpu_va, false);
}

bool PipelineCache::ReflectSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                           Switch2GraphicsSpirvPair&& pair,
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
                                           bool async_tag,
                                           CompiledPipeline* out_cp,
                                           PendingAcoJob* out_job,
                                           uint64_t tcs_gpu_va,
                                           uint64_t tes_gpu_va,
                                           uint32_t tess_params,
                                           uint32_t patch_vertices,
                                           uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    if (!out_cp || !out_job || !ctx_ || !ctx_->device || !pair.ok || pair.vs_spirv.empty()) {
        return false;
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
    const bool has_fs = !pair.fs_spirv.empty();
    auto spv_has_exec_model = [](const std::vector<uint32_t>& spv, uint32_t want_model) -> bool {
        if (spv.size() < 8u || spv[0] != 0x07230203u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 15u && wc >= 3u) return spv[i + 1u] == want_model;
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
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices, eff_samples);

    CompiledPipeline cp{};
    cp.key = key;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.has_tess = has_tess;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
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
    cp.uses_bindless_tic_heap =
        pair.uses_bindless_tic_heap || SpirvUsesDescriptorSet2(pair.vs_spirv) ||
        SpirvUsesDescriptorSet2(pair.tcs_spirv) || SpirvUsesDescriptorSet2(pair.tes_spirv) ||
        SpirvUsesDescriptorSet2(pair.gs_spirv) || SpirvUsesDescriptorSet2(pair.fs_spirv);
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = has_gs;
    cp.uses_vertex_id = false;
    {
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u) break;
            if (op == 71u && wc >= 4u && spv[i + 2u] == 11u) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            } else if (op == 72u && wc >= 5u && spv[i + 3u] == 11u) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) { cp.has_ssbo_write = true; break; }
    }
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PlanTicAccess(cp, pair);
    PopulateBindingResolveMeta(cp);

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Graphics;
    job.vs_gpu_va = vs_gpu_va;
    job.tcs_gpu_va = tcs_gpu_va;
    job.tes_gpu_va = tes_gpu_va;
    job.gs_gpu_va = gs_gpu_va;
    job.fs_gpu_va = fs_gpu_va;
    job.tess_params = tess_params;
    job.patch_vertices = patch_vertices;
    job.async_tag = async_tag;
    job.gfx_pair = std::move(pair);
    if (vtx_attrib_regs != nullptr) {
        job.has_vtx_attribs = true;
        std::memcpy(job.vtx_attrib_regs, vtx_attrib_regs, sizeof(job.vtx_attrib_regs));
    }
    if (vb_stride != nullptr) {
        job.has_vb_stride = true;
        std::memcpy(job.vb_stride, vb_stride, sizeof(job.vb_stride));
    }
    job.topology = topology;
    job.draw_flags = draw_flags;
    job.color_fmt = color_fmt;
    job.color_att_count = color_att_count;
    job.vb_instanced_mask = vb_instanced_mask;
    job.color_mask_packed = color_mask_packed;
    if (color_fmts_in != nullptr) {
        job.has_color_fmts = true;
        const uint32_t cnt = (color_att_count <= 8u) ? color_att_count : 8u;
        for (uint32_t ai = 0; ai < cnt; ++ai) job.color_fmts[ai] = color_fmts_in[ai];
    }
    if (rt_blend != nullptr) {
        job.has_rt_blend = true;
        std::memcpy(job.rt_blend, rt_blend, sizeof(job.rt_blend));
    }
    job.stencil_state = stencil_state;
    job.depth_fmt = depth_fmt;
    job.msaa_samples = eff_samples;

    *out_cp = std::move(cp);
    *out_job = std::move(job);
    return true;
}

bool PipelineCache::ReflectSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                               uint64_t fs_gpu_va,
                                               Switch2MeshSpirvBundle&& bundle,
                                               uint32_t draw_flags,
                                               VkFormat color_fmt,
                                               uint32_t color_att_count,
                                               uint32_t color_mask_packed,
                                               const VkFormat* color_fmts_in,
                                               const uint32_t* rt_blend,
                                               uint32_t stencil_state,
                                               VkFormat depth_fmt,
                                               bool async_tag,
                                               CompiledPipeline* out_cp,
                                               PendingAcoJob* out_job,
                                               uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    if (!out_cp || !out_job || !ctx_ || !ctx_->device || !bundle.ok) return false;
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite, eff_samples);
    CompiledPipeline cp{};
    cp.key = key;
    cp.frag_color_mask = bundle.frag_color_mask;
    cp.has_fs = true;
    cp.bindings = bundle.bindings;
    cp.handle_programs = bundle.handle_programs;
    bundle.ResolveConstantRanges(cp.cbuf_need_mask, cp.cbuf_need_sizes);
    cp.uses_render_area = bundle.uses_render_area;
    cp.uses_rescaling = bundle.uses_rescaling;
    cp.uses_bindless_tic_heap =
        bundle.uses_bindless_tic_heap || SpirvUsesDescriptorSet2(bundle.task_cs_spirv) ||
        SpirvUsesDescriptorSet2(bundle.mesh_cs_spirv) || SpirvUsesDescriptorSet2(bundle.fs_spirv);
    for (const auto& b : bundle.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) { cp.has_ssbo_write = true; break; }
    }
    cp.is_mesh_emul = true;
    cp.uses_split_sets = bundle.split_descriptor_sets;
    cp.mesh_has_task = bundle.has_task;
    cp.mesh_block_words = bundle.block_words;
    cp.mesh_max_primitives = bundle.max_primitives;
    cp.mesh_prim_verts = bundle.primitive_vertices;
    cp.mesh_payload_stride = bundle.payload_stride;
    cp.resolve_binding_indices.reserve(bundle.bindings.size());
    for (size_t bi = 0; bi < bundle.bindings.size(); ++bi) {
        if (bi < 128u && bundle.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PlanTicAccess(cp, bundle);
    PopulateBindingResolveMeta(cp);

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Mesh;
    job.vs_gpu_va = mesh_gpu_va;
    job.gs_gpu_va = task_gpu_va;
    job.fs_gpu_va = fs_gpu_va;
    job.async_tag = async_tag;
    job.mesh_bundle = std::move(bundle);
    job.draw_flags = draw_flags;
    job.color_fmt = color_fmt;
    job.color_att_count = color_att_count;
    job.color_mask_packed = color_mask_packed;
    if (color_fmts_in != nullptr) {
        job.has_color_fmts = true;
        const uint32_t cnt = (color_att_count <= 8u) ? color_att_count : 8u;
        for (uint32_t ai = 0; ai < cnt; ++ai) job.color_fmts[ai] = color_fmts_in[ai];
    }
    if (rt_blend != nullptr) {
        job.has_rt_blend = true;
        std::memcpy(job.rt_blend, rt_blend, sizeof(job.rt_blend));
    }
    job.stencil_state = stencil_state;
    job.depth_fmt = depth_fmt;
    job.msaa_samples = eff_samples;

    *out_cp = std::move(cp);
    *out_job = std::move(job);
    return true;
}

bool PipelineCache::CompilePendingAco(const PendingAcoJob& job, CompiledPipeline* out_vk,
                                      bool* out_transient_oom) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_vk) return false;
    if (job.kind == PendingAcoKind::Graphics) {
        return BuildSwitch2Pipeline(
            job.vs_gpu_va, job.fs_gpu_va, job.gfx_pair,
            job.has_vtx_attribs ? job.vtx_attrib_regs : nullptr,
            job.has_vb_stride ? job.vb_stride : nullptr,
            job.topology, job.draw_flags, job.color_fmt, job.color_att_count,
            job.vb_instanced_mask, job.color_mask_packed,
            job.has_color_fmts ? job.color_fmts : nullptr,
            job.has_rt_blend ? job.rt_blend : nullptr,
            job.stencil_state, job.depth_fmt, job.gs_gpu_va, out_vk, out_transient_oom,
            job.tcs_gpu_va, job.tes_gpu_va, job.tess_params, job.patch_vertices,
            job.allow_tier0 && !job.is_tier1_upgrade, job.msaa_samples);
    }
    if (job.kind == PendingAcoKind::Mesh) {
        return BuildSwitch2MeshPipeline(
            job.gs_gpu_va, job.vs_gpu_va, job.fs_gpu_va, job.mesh_bundle,
            job.draw_flags, job.color_fmt, job.color_att_count, job.color_mask_packed,
            job.has_color_fmts ? job.color_fmts : nullptr,
            job.has_rt_blend ? job.rt_blend : nullptr,
            job.stencil_state, job.depth_fmt, out_vk, out_transient_oom,
            job.allow_tier0 && !job.is_tier1_upgrade, job.msaa_samples);
    }
    return BuildSwitch2ComputePipeline(job.vs_gpu_va, job.cs_out, job.workgroup, out_vk, out_transient_oom,
                                       job.allow_tier0 && !job.is_tier1_upgrade);
}

bool PipelineCache::CancelPendingAcoForPipeline(uint32_t pipeline_id) {
    if (pipeline_id == 0u || pipeline_id > entries_.size()) return false;
    auto& dst = entries_[pipeline_id - 1u];
    if (!dst.is_compute || dst.pipeline != VK_NULL_HANDLE) return false;
    const size_t before = pending_aco_.size();
    pending_aco_.erase(
        std::remove_if(pending_aco_.begin(), pending_aco_.end(),
                       [pipeline_id](const PendingAcoJob& j) {
                           return j.kind == PendingAcoKind::Compute && j.pipeline_id == pipeline_id;
                       }),
        pending_aco_.end());
    if (pending_aco_.size() == before) return false;
    dst.aco_deferred_hmma = true;
    return true;
}

void PipelineCache::CommitPendingAco(PendingAcoJob&& job, CompiledPipeline&& built,
                                     bool ok, bool transient_oom) {
    if (!ok) {
        DestroyCompiledPipeline(built);
        if (!job.is_tier1_upgrade && job.pipeline_id > 0u && job.pipeline_id <= entries_.size()) {
            if (transient_oom && job.oom_retries < 2u) {
                ++job.oom_retries;
                pending_aco_.push_back(std::move(job));
            } else {
                entries_[job.pipeline_id - 1u].aco_failed = true;
                static uint32_t s_aco_fail_logs = 0u;
                if (s_aco_fail_logs < 32u) {
                    ++s_aco_fail_logs;
                    platform::Log("pipe_cache: ACO failed permanently id=%u kind=%u va=0x%llx oom=%d retries=%u",
                                  job.pipeline_id, static_cast<unsigned>(job.kind),
                                  static_cast<unsigned long long>(job.vs_gpu_va),
                                  transient_oom ? 1 : 0, static_cast<unsigned>(job.oom_retries));
                }
            }
        }
        return;
    }
    if (job.pipeline_id == 0u || job.pipeline_id > entries_.size()) {
        DestroyCompiledPipeline(built);
        return;
    }
    auto& dst = entries_[job.pipeline_id - 1u];
    if (built.uses_bindless_tic_heap) {
        has_any_bindless_tic_heap_.store(true, std::memory_order_release);
    }
    if (job.is_tier1_upgrade) {
        if (dst.pipeline == VK_NULL_HANDLE || dst.key != built.key) {
            DestroyCompiledPipeline(built);
            return;
        }
        // Retire replaced Tier-0 VkPipeline (and owned monolithic layouts) safely after kFramesInFlight + 1 fences.
        RetiredPipeline rp{};
        rp.pipeline = dst.pipeline;
        if (dst.owns_layouts) {
            rp.layout = dst.layout;
            rp.desc_layout = dst.desc_layout;
        }
        rp.retire_after_epoch = retire_epoch_ + 3ull;
        retired_pipelines_.push_back(rp);

        dst.pipeline = built.pipeline;
        dst.is_tier0 = false;
        if (built.owns_layouts) {
            dst.layout = built.layout;
            dst.desc_layout = built.desc_layout;
            dst.desc_set_size = built.desc_set_size;
            dst.binding_offsets = std::move(built.binding_offsets);
        }
        if (dst.is_mesh_emul) {
            // Shared gpl_mesh_cs_cache_ handles remain owned by DestroyGplCaches() — swap directly with zero UAF.
            if (built.mesh_cs_pipeline != VK_NULL_HANDLE) dst.mesh_cs_pipeline = built.mesh_cs_pipeline;
            if (built.task_cs_pipeline != VK_NULL_HANDLE) dst.task_cs_pipeline = built.task_cs_pipeline;
        }
        GlobalPsoTelemetry().tier1_upgrade_n.fetch_add(1u, std::memory_order_relaxed);
        if (job.kind == PendingAcoKind::Compute)
            platform::Log("pipe_cache: compute upgrade id=%u aco=%.2f ms", job.pipeline_id, built.radv_aco_us / 1000.0);
        return;
    }
    if (dst.pipeline != VK_NULL_HANDLE) {
        DestroyCompiledPipeline(built);
        return;
    }
    dst.aco_deferred_hmma = false;
    dst.pipeline = built.pipeline;
    dst.layout = built.layout;
    dst.desc_layout = built.desc_layout;
    dst.desc_layout_fs = built.desc_layout_fs;
    dst.owns_layouts = built.owns_layouts;
    dst.owns_mesh_cs_pipes = built.owns_mesh_cs_pipes;
    dst.uses_split_sets = built.uses_split_sets;
    dst.is_tier0 = built.is_tier0;
    dst.desc_set_size_vs = built.desc_set_size_vs;
    dst.desc_set_size_fs = built.desc_set_size_fs;
    dst.radv_aco_us = built.radv_aco_us;
    dst.desc_set_size = built.desc_set_size;
    dst.binding_offsets = std::move(built.binding_offsets);
    dst.mesh_cs_pipeline = built.mesh_cs_pipeline;
    dst.task_cs_pipeline = built.task_cs_pipeline;
    dst.dist_cs_pipeline = built.dist_cs_pipeline;
    dst.dist_layout = built.dist_layout;
    dst.dist_desc_layout = built.dist_desc_layout;
    dst.task_layout = built.task_layout;
    dst.task_desc_layout = built.task_desc_layout;
    dst.mesh_layout = built.mesh_layout;
    dst.mesh_desc_layout = built.mesh_desc_layout;
    dst.mesh_desc_off_task = built.mesh_desc_off_task;
    dst.mesh_desc_off_mesh = built.mesh_desc_off_mesh;
    std::memcpy(dst.mesh_gfx_aux_offsets, built.mesh_gfx_aux_offsets, sizeof(dst.mesh_gfx_aux_offsets));
    dst.task_payload_offset = built.task_payload_offset;
    std::memcpy(dst.mesh_aux_offsets, built.mesh_aux_offsets, sizeof(dst.mesh_aux_offsets));
    std::memcpy(dst.dist_binding_offsets, built.dist_binding_offsets, sizeof(dst.dist_binding_offsets));
    dst.dist_desc_set_size = built.dist_desc_set_size;

    const uint32_t pid = job.pipeline_id;
    const double aco_us = dst.radv_aco_us;
    if (job.kind == PendingAcoKind::Compute) {
        platform::Log("pipe_cache: RADV ACO COMPUTE PASS id=%u cs=0x%llx wg=(%u,%u,%u) | cs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms tier0=%u",
                      pid, static_cast<unsigned long long>(job.vs_gpu_va),
                      job.workgroup[0], job.workgroup[1], job.workgroup[2],
                      dst.vs_spirv_bytes, dst.bindings.size(), dst.desc_set_size, aco_us / 1000.0, dst.is_tier0 ? 1u : 0u);
    } else if (job.kind == PendingAcoKind::Mesh) {
        platform::Log("pipe_cache: RADV ACO MESH-EMUL%s PASS id=%u task=0x%llx mesh=0x%llx fs=0x%llx | blk=%uW prims=%u*%u bindings=%zu dsize=%zuB aco=%.2f ms",
                      job.async_tag ? "(ASYNC)" : "", pid,
                      static_cast<unsigned long long>(job.gs_gpu_va),
                      static_cast<unsigned long long>(job.vs_gpu_va),
                      static_cast<unsigned long long>(job.fs_gpu_va),
                      dst.mesh_block_words, dst.mesh_max_primitives, dst.mesh_prim_verts,
                      dst.bindings.size(), dst.desc_set_size, aco_us / 1000.0);
    } else if (pid <= 16u || job.gs_gpu_va != 0 || aco_us >= 5000.0) {
        if (job.gs_gpu_va != 0) {
            platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx gs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                          job.async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(job.vs_gpu_va),
                          static_cast<unsigned long long>(job.gs_gpu_va),
                          static_cast<unsigned long long>(job.fs_gpu_va),
                          dst.vs_spirv_bytes, dst.fs_spirv_bytes, dst.bindings.size(), dst.desc_set_size,
                          aco_us / 1000.0);
        } else {
            platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                          job.async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(job.vs_gpu_va),
                          static_cast<unsigned long long>(job.fs_gpu_va),
                          dst.vs_spirv_bytes, dst.fs_spirv_bytes, dst.bindings.size(), dst.desc_set_size,
                          aco_us / 1000.0);
        }
    }
}


} // namespace mariachii::shader

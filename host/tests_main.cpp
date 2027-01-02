// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tests_main_internal.h"

int g_failures = 0;

static void TestHleDrawParamsAndPackHalfRegressions() {
    std::printf("[TEST] HLE BaseVertex/BaseInstance (SM86+Maxwell) & PackHalf Finite Clamp...\n");

    auto verify_builtins_loaded = [](const std::vector<uint32_t>& spv, const char* tag) {
        constexpr uint32_t kBuiltInBaseVertex = 4424u;
        constexpr uint32_t kBuiltInBaseInstance = 4425u;
        uint32_t bv_var = 0u, bi_var = 0u;
        bool bv_loaded = false, bi_loaded = false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u /*OpDecorate*/ && wc == 4u && spv[i + 2u] == 11u /*BuiltIn*/) {
                if (spv[i + 3u] == kBuiltInBaseVertex) bv_var = spv[i + 1u];
                if (spv[i + 3u] == kBuiltInBaseInstance) bi_var = spv[i + 1u];
            } else if (op == 61u /*OpLoad*/ && wc >= 4u) {
                if (bv_var != 0u && spv[i + 3u] == bv_var) bv_loaded = true;
                if (bi_var != 0u && spv[i + 3u] == bi_var) bi_loaded = true;
            }
            i += wc;
        }
        CHECK(bv_var != 0u && bi_var != 0u && bv_loaded && bi_loaded,
              "%s: expected BuiltIn BaseVertex & BaseInstance declared and loaded "
              "(bv_var=%u bv_load=%d bi_var=%u bi_load=%d)",
              tag, bv_var, bv_loaded ? 1 : 0, bi_var, bi_loaded ? 1 : 0);
    };

    // 1. SM86 + Maxwell vertex shaders reading HLE BaseVertex & BaseInstance from hle_cb_bank
    constexpr size_t kArenaSz = 0x01000000ull;
    void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap HLE draw params test arena");
    if (fm_raw != MAP_FAILED) {
        auto* fm = static_cast<uint8_t*>(fm_raw);
        constexpr uint64_t kSm86Vs = 0x00200000ull;
        constexpr uint64_t kMxVs = 0x00300000ull;

        uint8_t sm86_hdr[128]{};
        const uint32_t vs_c0 = 1u | (3u << 5) | (1u << 10);
        std::memcpy(sm86_hdr, &vs_c0, 4);
        sm86_hdr[0x37] = 0xF0u;
        std::memcpy(fm + kSm86Vs, sm86_hdr, sizeof(sm86_hdr));
        const uint32_t sm86_prog[4 * 4] = {
            0xff007b82u, (1u << 22) | (0x10u << 6), (4u << 9), 0u, // LDC R0, c[1][0x10]
            0xff017b82u, (1u << 22) | (0x14u << 6), (4u << 9), 0u, // LDC R1, c[1][0x14]
            0xff007322u, (0x70u << 8), 0xFFu | (1u << 10), 0u,     // AST a[0x70], R0, 2
            0x0000794du, 0u, 0x03800000u, 0u,                      // EXIT
        };
        std::memcpy(fm + kSm86Vs + 128u, sm86_prog, sizeof(sm86_prog));

        shader::ShaderEnvContext env{};
        env.fastmem_base = fm;
        env.has_hle_draw_params = true;
        env.hle_cb_bank = 1u;
        env.hle_bv_off = 0x10u;
        env.hle_bi_off = 0x14u;

        const auto sm86_pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fm, kSm86Vs, kSm86Vs, 0ull, 0ull, &env);
        CHECK(sm86_pair.ok, "SM86 HLE draw params VS failed: %s", sm86_pair.error);
        if (sm86_pair.ok) {
            std::string err;
            CHECK(ValidateSpirv(sm86_pair.vs_spirv, &err), "SM86 HLE VS SPIR-V invalid: %s", err.c_str());
            verify_builtins_loaded(sm86_pair.vs_spirv, "SM86 HLE VS");
        }

        uint8_t mx_hdr[80]{};
        mx_hdr[0x37] = 0xF0u;
        std::memcpy(fm + kMxVs, mx_hdr, sizeof(mx_hdr));
        const uint64_t mx_prog[6] = {
            0ull,
            (0xEF90ull << 48) | (4ull << 48) | (1ull << 36) | (0x10ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            (0xEF90ull << 48) | (4ull << 48) | (1ull << 36) | (0x14ull << 20) | (7ull << 16) | (255ull << 8) | 1ull,
            (0xEFF0ull << 48) | (1ull << 47) | (255ull << 39) | (0x70ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            0ull,
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::memcpy(fm + kMxVs + 80u, mx_prog, sizeof(mx_prog));
        env.is_maxwell_sass = true;
        const auto mx_pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fm, kMxVs, kMxVs, 0ull, 0ull, &env);
        CHECK(mx_pair.ok, "Maxwell HLE draw params VS failed: %s", mx_pair.error);
        if (mx_pair.ok) {
            std::string err;
            CHECK(ValidateSpirv(mx_pair.vs_spirv, &err), "Maxwell HLE VS SPIR-V invalid: %s", err.c_str());
            verify_builtins_loaded(mx_pair.vs_spirv, "Maxwell HLE VS");
        }

        munmap(fm_raw, kArenaSz);
    }

    // 2. PackHalf (round == 0, F2FP 0x23e) clamps finite 70000.0f -> 65504.0f (0x7bff) while keeping +Inf (0x7c00)
    {
        const auto pack_cs = host::StoreFixture({
            0x00017802u, 0x4788b800u, 0x00000f00u, 0x000fe200u, // MOV R1, 70000.0f
            0x00027802u, 0x7f800000u, 0x00000f00u, 0x000fe200u, // MOV R2, +Inf
            0x0204723eu, 0x00000001u, 0x00000000u, 0x00000000u, // F2FP.F16.F32.PACK_AB R4, R2, R1 (round=0)
        });
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 0u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(pack_cs.data()),
            pack_cs.size() * sizeof(uint32_t),
            0x100000ull,
            shader::ProgramIsa::Sm86,
            shader::ProgramStage::Compute,
        };
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "F2FP PackHalf compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "F2FP PackHalf SPIR-V invalid: %s", err.c_str());

            bool has_clamp_max = false, has_inf_thresh = false, has_f16 = false, has_fconvert = false;
            size_t i = 5u;
            while (i < out.spirv.size()) {
                const uint32_t wc = out.spirv[i] >> 16;
                const uint32_t op = out.spirv[i] & 0xFFFFu;
                if (wc == 0u || i + wc > out.spirv.size()) break;
                if (op == 43u /*OpConstant*/ && wc == 4u) {
                    if (out.spirv[i + 3u] == 0x477fe000u) has_clamp_max = true;
                    if (out.spirv[i + 3u] == 0x7f800000u) has_inf_thresh = true;
                } else if (op == 22u /*OpTypeFloat*/ && wc >= 3u && out.spirv[i + 2u] == 16u) {
                    has_f16 = true;
                } else if (op == 115u /*OpFConvert*/) {
                    has_fconvert = true;
                }
                i += wc;
            }
            CHECK(has_clamp_max && has_inf_thresh && has_f16 && has_fconvert,
                  "PackHalf SPIR-V missing finite clamp / f16 convert (max=%d inf=%d f16=%d cvt=%d)",
                  has_clamp_max ? 1 : 0, has_inf_thresh ? 1 : 0,
                  has_f16 ? 1 : 0, has_fconvert ? 1 : 0);

            // Execute on Vulkan GPU via VkContext if available
            gpu::VkContext vk;
            if (vk.Init(false)) {
                constexpr uint32_t kBufBytes = 65536u;
                const VkDescriptorSetLayoutBinding spec[]{
                    {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
                VkDescriptorSetLayoutCreateInfo dsl_ci{};
                dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                dsl_ci.bindingCount = 2;
                dsl_ci.pBindings = spec;
                VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
                VkDescriptorPool ds_pool = VK_NULL_HANDLE;
                VkDescriptorSet ds = VK_NULL_HANDLE;
                VkBuffer buf = VK_NULL_HANDLE;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
                VkShaderModule smod = VK_NULL_HANDLE;
                VkPipeline pipe = VK_NULL_HANDLE;
                VkCommandPool cmd_pool = VK_NULL_HANDLE;
                VkFence fence = VK_NULL_HANDLE;
                void* mapped = nullptr;

                const VkDescriptorPoolSize pool_sizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
                VkDescriptorPoolCreateInfo dp_ci{};
                dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                dp_ci.maxSets = 1;
                dp_ci.poolSizeCount = 2;
                dp_ci.pPoolSizes = pool_sizes;

                VkBufferCreateInfo b_ci{};
                b_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                b_ci.size = 2u * kBufBytes;
                b_ci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

                if (vk.CreateDescriptorSetLayout(vk.device, &dsl_ci, nullptr, &ds_layout) == VK_SUCCESS &&
                    vk.CreateDescriptorPool(vk.device, &dp_ci, nullptr, &ds_pool) == VK_SUCCESS &&
                    vk.CreateBuffer(vk.device, &b_ci, nullptr, &buf) == VK_SUCCESS) {
                    VkDescriptorSetAllocateInfo ds_ai{};
                    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                    ds_ai.descriptorPool = ds_pool;
                    ds_ai.descriptorSetCount = 1;
                    ds_ai.pSetLayouts = &ds_layout;

                    VkMemoryRequirements req{};
                    vk.GetBufferMemoryRequirements(vk.device, buf, &req);
                    const uint32_t mt = vk.FindMemoryType(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                    VkMemoryAllocateInfo ma_ci{};
                    ma_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    ma_ci.allocationSize = req.size;
                    ma_ci.memoryTypeIndex = mt;

                    if (mt != UINT32_MAX &&
                        vk.AllocateDescriptorSets(vk.device, &ds_ai, &ds) == VK_SUCCESS &&
                        vk.AllocateMemory(vk.device, &ma_ci, nullptr, &mem) == VK_SUCCESS &&
                        vk.BindBufferMemory(vk.device, buf, mem, 0) == VK_SUCCESS &&
                        vk.MapMemory(vk.device, mem, 0, b_ci.size, 0, &mapped) == VK_SUCCESS) {
                        auto* words = static_cast<uint32_t*>(mapped);
                        std::memset(words, 0, 2u * kBufBytes);
                        words[12] = 0x10000004u;
                        words[14] = kBufBytes - 4u;

                        const VkDescriptorBufferInfo ubo_info{buf, 0u, kBufBytes};
                        const VkDescriptorBufferInfo ssbo_info{buf, kBufBytes, kBufBytes};
                        VkWriteDescriptorSet writes[2]{};
                        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[0].dstSet = ds;
                        writes[0].dstBinding = 0;
                        writes[0].descriptorCount = 1;
                        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        writes[0].pBufferInfo = &ubo_info;
                        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[1].dstSet = ds;
                        writes[1].dstBinding = 1;
                        writes[1].descriptorCount = 1;
                        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writes[1].pBufferInfo = &ssbo_info;
                        vk.UpdateDescriptorSets(vk.device, 2, writes, 0, nullptr);

                        VkPipelineLayoutCreateInfo pl_ci{};
                        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                        pl_ci.setLayoutCount = 1;
                        pl_ci.pSetLayouts = &ds_layout;

                        VkShaderModuleCreateInfo sm_ci{};
                        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                        sm_ci.pCode = out.spirv.data();
                        sm_ci.codeSize = out.spirv.size() * sizeof(uint32_t);

                        VkCommandPoolCreateInfo cp_ci{};
                        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                        cp_ci.queueFamilyIndex = vk.graphics_queue_family;

                        VkFenceCreateInfo f_ci{};
                        f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

                        if (vk.CreatePipelineLayout(vk.device, &pl_ci, nullptr, &pipe_layout) == VK_SUCCESS &&
                            vk.CreateShaderModule(vk.device, &sm_ci, nullptr, &smod) == VK_SUCCESS &&
                            vk.CreateCommandPool(vk.device, &cp_ci, nullptr, &cmd_pool) == VK_SUCCESS &&
                            vk.CreateFence(vk.device, &f_ci, nullptr, &fence) == VK_SUCCESS) {
                            VkComputePipelineCreateInfo cpi{};
                            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                            cpi.layout = pipe_layout;
                            cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                            cpi.stage.module = smod;
                            cpi.stage.pName = "main";

                            VkCommandBuffer cmd = VK_NULL_HANDLE;
                            VkCommandBufferAllocateInfo cb_ai{};
                            cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                            cb_ai.commandPool = cmd_pool;
                            cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                            cb_ai.commandBufferCount = 1;

                            if (vk.CreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) == VK_SUCCESS &&
                                vk.AllocateCommandBuffers(vk.device, &cb_ai, &cmd) == VK_SUCCESS) {
                                VkCommandBufferBeginInfo bi{};
                                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                                vk.BeginCommandBuffer(cmd, &bi);
                                vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                                vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                                                         0, 1, &ds, 0, nullptr);
                                vk.CmdDispatch(cmd, 1, 1, 1);
                                VkMemoryBarrier mb{};
                                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                                mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                                vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                      VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                                vk.EndCommandBuffer(cmd);

                                VkSubmitInfo si{};
                                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                                si.commandBufferCount = 1;
                                si.pCommandBuffers = &cmd;
                                CHECK(vk.QueueSubmit(vk.graphics_queue, 1, &si, fence) == VK_SUCCESS,
                                      "PackHalf Vulkan submit failed");
                                vk.WaitFence(fence);
                                const uint32_t got = words[kBufBytes / 4u + 1u];
                                CHECK(got == 0x7c007bffu,
                                      "PackHalf finite 70000.0f / +Inf expected 0x7c007bff, got 0x%08x", got);
                            }
                        }
                    }
                }
                if (mapped) vk.UnmapMemory(vk.device, mem);
                if (fence) vk.DestroyFence(vk.device, fence, nullptr);
                if (cmd_pool) vk.DestroyCommandPool(vk.device, cmd_pool, nullptr);
                if (pipe) vk.DestroyPipeline(vk.device, pipe, nullptr);
                if (smod) vk.DestroyShaderModule(vk.device, smod, nullptr);
                if (pipe_layout) vk.DestroyPipelineLayout(vk.device, pipe_layout, nullptr);
                if (ds_pool) vk.DestroyDescriptorPool(vk.device, ds_pool, nullptr);
                if (ds_layout) vk.DestroyDescriptorSetLayout(vk.device, ds_layout, nullptr);
                if (buf) vk.DestroyBuffer(vk.device, buf, nullptr);
                if (mem) vk.FreeMemory(vk.device, mem, nullptr);
                vk.Shutdown();
            }
        }
    }
    std::printf("  PASS\n");
}

void TestNativeHwFtzAndV2F16() {
    std::printf("[TEST] Native PS5-RADV hw_ftz_f32 + non-FTZ FRND/FMNMX + DenormPreserve64 + native v2f16...\n");
    const auto saved_fc = shader::native_cache::GetHostFloatControls();
    shader::HostFloatControls ps5_fc{};
    ps5_fc.fp16_shared_with_fp64 = true;
    ps5_fc.fp16_independent_of_fp32 = true;
    ps5_fc.fp16_denorm_preserve = true;
    ps5_fc.fp32_denorm_preserve = true;
    ps5_fc.fp64_denorm_preserve = true;
    ps5_fc.fp16_denorm_flush = true;
    ps5_fc.fp32_denorm_flush = true;
    ps5_fc.fp16_rounding_rte = true;
    ps5_fc.fp64_rounding_rte = true;
    ps5_fc.fp16_signed_zero_nan_preserve = true;
    ps5_fc.fp32_signed_zero_nan_preserve = true;
    ps5_fc.fp64_signed_zero_nan_preserve = true;
    shader::SetHostFloatControls(ps5_fc);

    struct Instruction { uint32_t words[4]; };
    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    // LDC.64 R10, c[0][0x00] (SSBO base)
    constexpr Instruction kLdcBase{{0x000a7b82u | (255u << 24), 0u, (5u << 9), 0u}};
    // LDG.E.64 R0, [R10 + 0] (loads R0, R1)
    constexpr Instruction kLdg01{{0x0a007981u, 0u, (5u << 9), 0u}};
    // LDG.E.64 R2, [R10 + 8] (loads R2, R3)
    constexpr Instruction kLdg23{{0x0a027981u, (8u << 8), (5u << 9), 0u}};
    // FADD.FTZ R4, R0, R1 (alu=0x021, form=1, bit80=1 -> w2 bit16)
    constexpr Instruction kFaddFtz{{0x00047221u, 1u, (1u << 16), 0u}};
    // Non-FTZ FADD.SAT R4, RZ, R4 (alu=0x021, form=1, ra=255, sat=1(bit77 -> w2 bit13), rnd=0, bit80=0)
    constexpr Instruction kFaddSatZeroNoFtz{{0xff047221u, 4u, (1u << 13), 0u}};
    // Non-FTZ FSET.LT.AND R5, R4, R1, PT (alu=0x00a, form=1, cmp=1(bits76..79 -> w2 bits12..15), pred=7(bits87..90 -> w2 bits23..26))
    constexpr Instruction kFsetNoFtz{{0x0405720au, 1u, (1u << 12) | (7u << 23), 0u}};
    // Non-FTZ FSETP.GT.AND P0, PT, R4, R1, PT (alu=0x00b, form=1, cmp=4, pd0=0(w2 bits17..19), pd1=7(w2 bits20..22), pred=7(w2 bits23..26))
    constexpr Instruction kFsetpNoFtz{{0x0400720bu, 1u, (4u << 12) | (7u << 20) | (7u << 23), 0u}};
    // Non-FTZ F2F.F32.F32 R5, R5 (alu=0x104, form=1, src=2(w2 bits20..21), dst=2(w2 bits11..12), bit80=0)
    constexpr Instruction kF2fNoFtz{{0x00057304u, 5u, (2u << 11) | (2u << 20), 0u}};
    // FMNMX R5, R4, R1, PT (alu=0x009, form=1, bit80=0 non-FTZ, pred=7 in bits87..90 -> w2 bits23..26)
    constexpr Instruction kFmnmxNoFtz{{0x04057209u, 1u, (7u << 23), 0u}};
    // FRND.F32.F32.FLOOR R6, R5 (alu=0x107, form=1, src=2(bits84..85), dst=2(bits75..76), rnd=1(bits78..79), bit80=0)
    constexpr Instruction kFrndFloorNoFtz{{0x00067307u, 5u, (2u << 11) | (1u << 14) | (2u << 20), 0u}};
    // HADD2 R7, R2, R3 (alu=0x030, form=1, native v2f16)
    constexpr Instruction kHadd2{{0x02077230u, 3u, 0u, 0u}};
    // DADD R8, R0, R2 (alu=0x029, form=1, uses F64 alongside F16 -> requires DenormPreserve 64 on RADV!)
    constexpr Instruction kDadd{{0x00087229u, 2u, 0u, 0u}};
    // STG.E.128 [R10 + 16], R4 (writes R4..R7) and STG.E.64 [R10 + 32], R8
    constexpr Instruction kStg4{{0x0a007986u, 4u | (16u << 8), (6u << 9), 0u}};
    constexpr Instruction kStg8{{0x0a007986u, 8u | (32u << 8), (5u << 9), 0u}};

    const Instruction prog[] = {
        kLdcBase, kLdg01, kLdg23, kFaddFtz, kFaddSatZeroNoFtz, kFsetNoFtz, kFsetpNoFtz, kF2fNoFtz,
        kFmnmxNoFtz, kFrndFloorNoFtz, kHadd2, kDadd, kStg4, kStg8, kExit,
    };
    shader::ShaderEnvContext env{};
    env.workgroup_size[0] = 32u;
    const shader::ProgramView view{
        reinterpret_cast<const uint8_t*>(prog), sizeof(prog),
        0x10002000ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
    };
    const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
    CHECK(out.ok, "PS5-RADV hw_ftz_f32 + v2f16 + f64 compile failed: %s", out.error);
    if (out.ok) {
        std::string serr;
        CHECK(ValidateSpirv(out.spirv, &serr), "PS5-RADV hw_ftz_f32 SPIR-V invalid: %s", serr.c_str());
        bool has_ftz32 = false, has_dp16 = false, has_dp64 = false, has_fadd_vec = false;
        uint32_t fconvert_cnt = 0u;
        const auto& w = out.spirv;
        for (size_t i = 5u; i < w.size();) {
            const uint32_t wc = w[i] >> 16;
            const uint32_t op = w[i] & 0xFFFFu;
            if (wc == 0u || i + wc > w.size()) break;
            if (op == 16u /* OpExecutionMode */ && wc >= 4u) {
                if (w[i + 2u] == 4460u /* DenormFlushToZero */ && w[i + 3u] == 32u) has_ftz32 = true;
                if (w[i + 2u] == 4459u /* DenormPreserve */ && w[i + 3u] == 16u) has_dp16 = true;
                if (w[i + 2u] == 4459u /* DenormPreserve */ && w[i + 3u] == 64u) has_dp64 = true;
            } else if (op == 115u /* OpFConvert */) {
                ++fconvert_cnt;
            } else if (op == 129u /* OpFAdd */) {
                has_fadd_vec = true;
            }
            i += wc;
        }
        CHECK(has_ftz32, "Expected DenormFlushToZero 32 on PS5-RADV float controls");
        CHECK(has_dp16 && has_dp64, "Expected DenormPreserve 16 and 64 when F16+F64 share mode (16=%d 64=%d)",
              has_dp16 ? 1 : 0, has_dp64 ? 1 : 0);
        CHECK(has_fadd_vec && fconvert_cnt == 0u,
              "Expected native v2f16 OpFAdd without OpFConvert (fadd=%d fconv=%u)",
              has_fadd_vec ? 1 : 0, fconvert_cnt);
    }
    // Negative check: general non-FTZ FADD (ra != RZ) must STILL suppress DenormFlushToZero 32.
    {
        constexpr Instruction kFaddGenNoFtz{{0x00047221u, 1u, 0u, 0u}};
        const Instruction prog_neg[] = {kLdcBase, kLdg01, kFaddFtz, kFaddGenNoFtz, kStg4, kExit};
        const shader::ProgramView view_neg{
            reinterpret_cast<const uint8_t*>(prog_neg), sizeof(prog_neg),
            0x10002100ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_neg = shader::CompileComputeWith({view_neg, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_neg.ok, "general non-FTZ FADD compile failed: %s", out_neg.error);
        if (out_neg.ok) {
            bool has_ftz32 = false;
            const auto& w = out_neg.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 16u && wc >= 4u && w[i + 2u] == 4460u && w[i + 3u] == 32u) has_ftz32 = true;
                i += wc;
            }
            CHECK(!has_ftz32, "General non-FTZ FADD must suppress DenormFlushToZero 32");
        }
    }
    // Positive selective hw_ftz_f32_ check: FTZ-dominant shader (>=4:1 ratio, <=32 non-FTZ ops)
    // with a non-FTZ FSWZADD (0x822) must enable DenormFlushToZero 32 and lower the non-FTZ op
    // with pure-integer F32<->F64 helpers (zero OpFConvert) while passing spirv-val.
    {
        constexpr Instruction kFswzaddNoFtz{{0x00047822u, 0x00000001u, 0x00000001u, 0u}}; // op=0x822, D=4, A=0, B=0, C=1, !FTZ
        const Instruction prog_sel[] = {
            kLdcBase, kLdg01, kFaddFtz, kFaddFtz, kFaddFtz, kFaddFtz, kFswzaddNoFtz, kStg4, kExit
        };
        const shader::ProgramView view_sel{
            reinterpret_cast<const uint8_t*>(prog_sel), sizeof(prog_sel),
            0x10002140ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_sel = shader::CompileComputeWith({view_sel, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_sel.ok, "selective hw_ftz_f32_ compile failed: %s", out_sel.error);
        if (out_sel.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_sel.spirv, &serr), "selective hw_ftz_f32_ SPIR-V invalid: %s", serr.c_str());
            bool has_ftz32 = false;
            uint32_t fconv_cnt = 0u;
            const auto& w = out_sel.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 16u && wc >= 4u && w[i + 2u] == 4460u && w[i + 3u] == 32u) has_ftz32 = true;
                else if (op == 115u /* OpFConvert */) ++fconv_cnt;
                i += wc;
            }
            CHECK(has_ftz32, "Expected selective DenormFlushToZero 32 on 4:1 FTZ-dominant shader");
            CHECK(fconv_cnt == 0u, "Selective hw_ftz_f32_ must avoid OpFConvert (got %u)", fconv_cnt);
        }
    }
    // Verify K=16 HMMA uses a DontUnroll packed-FP16 Shuffle + FMA loop (zero call-site VGPR hoarding)
    // and passes spirv-val cleanly.
    {
        // HMMA.16816.F16 R4, R0, R2, R255 (op=0x23c, wide=bit75 -> w2 bit11, A=R0..R3, B=R2..R3, C=RZ)
        constexpr Instruction kHmma16{{0x0004723cu, 2u, (1u << 11) | 0xFFu, 0u}};
        const Instruction prog_hmma[] = {kLdcBase, kLdg01, kLdg23, kHmma16, kStg4, kExit};
        const shader::ProgramView view_hmma{
            reinterpret_cast<const uint8_t*>(prog_hmma), sizeof(prog_hmma),
            0x10002200ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_h = shader::CompileComputeWith({view_hmma, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_h.ok, "HMMA K=16 compile failed: %s", out_h.error);
        if (out_h.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_h.spirv, &serr), "HMMA K=16 SPIR-V invalid: %s", serr.c_str());
            bool has_shuffle = false, has_dont_unroll = false, has_f16 = false;
            const auto& w = out_h.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 345u /* OpGroupNonUniformShuffle */) has_shuffle = true;
                if (op == 246u /* OpLoopMerge */ && wc >= 4u && (w[i + 3u] & 2u /* DontUnroll */) != 0u) {
                    has_dont_unroll = true;
                }
                if (op == 22u /* OpTypeFloat */ && wc >= 3u && w[i + 2u] == 16u) has_f16 = true;
                i += wc;
            }
            CHECK(has_shuffle && has_dont_unroll && has_f16,
                  "HMMA helper must use DontUnroll packed-FP16 OpGroupNonUniformShuffle loop");
        }
    }
    // Verify SM86 STG.E.U16 and STG.E.U8 emit native 16/8-bit SSBO OpStore with ZERO OpAtomicCompareExchange.
    {
        // STG.E.U16 [R0], R2 (kind=2 -> w2 bit9=1, w2 bit10=0) and STG.E.U8 [R0+4], R2 (kind=0)
        constexpr Instruction kStgU16{{0x00007386u, 0x00000200u, (2u << 9), 0u}};
        constexpr Instruction kStgU8 {{0x00007386u, 0x00040200u, (0u << 9), 0u}};
        const Instruction prog_narrow[] = {kLdcBase, kLdg01, kStgU16, kStgU8, kExit};
        const shader::ProgramView view_n{
            reinterpret_cast<const uint8_t*>(prog_narrow), sizeof(prog_narrow),
            0x10002300ull, shader::ProgramIsa::Sm86, shader::ProgramStage::Compute,
        };
        const auto out_n = shader::CompileComputeWith({view_n, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out_n.ok, "Native 8/16-bit STG compile failed: %s", out_n.error);
        if (out_n.ok) {
            std::string serr;
            CHECK(ValidateSpirv(out_n.spirv, &serr), "Native 8/16-bit STG SPIR-V invalid: %s", serr.c_str());
            uint32_t cas_cnt = 0u, uconv_cnt = 0u, coherent_cnt = 0u;
            const auto& w = out_n.spirv;
            for (size_t i = 5u; i < w.size();) {
                const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
                if (wc == 0u || i + wc > w.size()) break;
                if (op == 230u /* OpAtomicCompareExchange */) ++cas_cnt;
                if (op == 113u /* OpUConvert */) ++uconv_cnt;
                if (op == 71u /* OpDecorate */ && wc >= 3u && w[i + 2u] == 22u /* Coherent */) ++coherent_cnt;
                if (op == 72u /* OpMemberDecorate */ && wc >= 4u && w[i + 3u] == 22u /* Coherent */) ++coherent_cnt;
                i += wc;
            }
            CHECK(cas_cnt == 0u, "Native 8/16-bit SSBO store must not emit OpAtomicCompareExchange (got %u)", cas_cnt);
            CHECK(uconv_cnt >= 2u, "Native 8/16-bit SSBO store must emit OpUConvert for U16 and U8 (got %u)", uconv_cnt);
            CHECK(coherent_cnt == 0u, "Plain non-atomic 8/16-bit SSBO store must not emit Coherent (got %u)", coherent_cnt);
        }
    }
    shader::SetHostFloatControls(saved_fc);
    std::printf("  PASS\n");
}

void TestMeasureShaderProgramBytesPaged() {
    std::printf("[TEST] Page-aware MeasureShaderProgramBytesPaged (tiny CS + page-crossing GFX + BRX fallback)...\n");
    constexpr uint64_t kCpuBase = 0x200000ull;
    std::vector<uint8_t> mem(0x208000u, 0u);
    auto write_insn = [&](uint64_t cva, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        const uint32_t words[4] = {w0, w1, w2, w3};
        std::memcpy(mem.data() + cva, words, 16u);
    };
    // 1) Tiny 64-byte compute shader (3 NOPs + EXIT) followed by garbage at +64..+2048.
    const uint64_t cs_cva = kCpuBase + 0x1000ull;
    write_insn(cs_cva + 0u,  0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 16u, 0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 32u, 0x00007918u, 0u, 0u, 0u);
    write_insn(cs_cva + 48u, 0x0000794du, 0u, 0x03800000u, 0u); // EXIT
    std::memset(mem.data() + cs_cva + 64u, 0xA5, 2000u);
    const size_t cs_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), 0x80001000ull, cs_cva, nullptr, nullptr, /*is_compute=*/true, /*is_maxwell=*/false);
    CHECK(cs_sz == 64u, "Tiny CS must measure exact 64 bytes (not 2048), got %zu", cs_sz);

    // 2) Graphics SM86 shader (128B header) straddling a 4 KiB GPU VA boundary across non-contiguous CPU pages.
    struct MapPair { uint64_t g0, c0, g1, c1; };
    const MapPair mp{0x90000000ull, kCpuBase + 0x2000ull, 0x90001000ull, kCpuBase + 0x5000ull};
    auto tr = [](uint64_t gva, void* u) -> uint64_t {
        const auto* m = static_cast<const MapPair*>(u);
        if ((gva & ~0xFFFull) == m->g0) return m->c0 + (gva & 0xFFFull);
        if ((gva & ~0xFFFull) == m->g1) return m->c1 + (gva & 0xFFFull);
        return 0ull;
    };
    // Place start at g0 + 0xF70: 128B header ends at g0 + 0xFF0; insn0 at +0xFF0 (page0), insn1 (EXIT) at g1 + 0x000 (page1).
    write_insn(mp.c0 + 0xFF0u, 0x00007918u, 0u, 0u, 0u);
    write_insn(mp.c1 + 0x000u, 0x0000794du, 0u, 0x03800000u, 0u);
    const size_t gfx_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), mp.g0 + 0xF70ull, mp.c0 + 0xF70ull, tr, const_cast<MapPair*>(&mp), false, false);
    CHECK(gfx_sz == 160u, "Page-crossing GFX shader must measure 128+32=160 bytes, got %zu", gfx_sz);

    // 3) Shader with BRX (0x949) must return 0 so caller falls back to conservative 2048B stamp.
    const uint64_t brx_cva = kCpuBase + 0x6000ull;
    write_insn(brx_cva + 0u,  0x00007949u, 0u, 0u, 0u);
    write_insn(brx_cva + 16u, 0x0000794du, 0u, 0x03800000u, 0u);
    const size_t brx_sz = shader::native_cache::MeasureShaderProgramBytesPaged(
        mem.data(), 0xA0006000ull, brx_cva, nullptr, nullptr, true, false);
    CHECK(brx_sz == 0u, "BRX shader must return 0 for fallback stamp, got %zu", brx_sz);
    std::printf("  PASS\n");
}

void TestShaderGvaSpanInvalidation() {
    std::printf("[TEST] Shader GVA Span Invalidation (no false gap invalidation)...\n");
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    const uint64_t gva_a = 0x141a00000ull;
    const uint64_t gva_b = 0x1c3900000ull;
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_a, gva_a + 0x10000ull);
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_a + 0x12000ull, gva_a + 0x20000ull);
    gpu::ParallelRecorder::AddMergedShaderSpan(spans, gva_b, gva_b + 0x8000ull);
    CHECK(spans.size() == 2u, "Expected 2 disjoint shader heap spans, got %zu", spans.size());
    const uint64_t min_g = gva_a;
    const uint64_t max_g = gva_b + 0x8000ull;
    // Unrelated VA inside the 2 GiB gap between heap A and heap B must not overlap.
    const std::pair<uint64_t, uint64_t> gap_range{0x180000000ull, 0x100000ull};
    CHECK(!gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &gap_range, 1u),
          "Unrelated VA inside shader heap gap must not trigger VerifyCachedShaders");
    // Overlapping VA inside heap A or heap B must trigger invalidation.
    const std::pair<uint64_t, uint64_t> hit_a{gva_a + 0x14000ull, 0x1000ull};
    const std::pair<uint64_t, uint64_t> hit_b{gva_b + 0x7000ull, 0x2000ull};
    CHECK(gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &hit_a, 1u),
          "Overlapping range in shader heap A must trigger VerifyCachedShaders");
    CHECK(gpu::ParallelRecorder::HasShaderSpanOverlap(spans, min_g, max_g, &hit_b, 1u),
          "Overlapping range in shader heap B must trigger VerifyCachedShaders");
    std::printf("  PASS\n");
}

void TestLazyGpuOnlyReadbackEligibility() {
    std::printf("[Test] Lazy GpuOnly SSBO readback eligibility guards...\n");
    gpu::ParallelRecorder::LazyGpuOnlyState base{};
    base.read_watcher_active = true;
    base.allow_passive_ovl = true;
    base.capture_active = false;
    base.sync_mode = 1u;
    base.readback_preempt = 1u;
    base.gpu_written = true;
    base.host_va0 = 0x50000000ull;
    base.size = 65536u;
    base.gw_drain_count = 4u;
    base.cur_frame = 100u;

    CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(base),
          "Steady-state large pure GpuOnly SSBO must be eligible for lazy readback skip");
    {
        auto s = base; s.read_watcher_active = false;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Detached/overflowed SsboReadWatcher must never defer GPU->CPU readbacks");
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyPageSkipEligible(s),
              "Detached/overflowed SsboReadWatcher must never skip per-16KiB-page readbacks");
    }
    {
        auto s = base; s.allow_passive_ovl = false;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Non-overlap mode must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.capture_active = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Capture frame must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.sync_mode = 0u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Strict sync_mode=0 must never defer GPU->CPU readbacks");
    }
    {
        auto s = base; s.readback_preempt = 0u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "readback_preempt=0 must disable lazy GPU-only deferral");
    }
    {
        auto s = base; s.size = 16384u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Compact <=16 KiB SSBO must always drain for feedback-oscillation and CPU query safety");
    }
    {
        auto s = base; s.gw_drain_count = 3u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Warmup SSBO (<4 drains) must always drain");
    }
    {
        auto s = base; s.last_eff_vis_cpu_visible = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "CpuVisibleStrict SSBO must never defer");
    }
    {
        auto s = base; s.feedback_osc_locked = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Feedback-oscillation-locked SSBO must never defer");
    }
    {
        auto s = base; s.tex_alias_sync = true;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Texture-aliased SSBO must never defer");
    }
    {
        auto s = base; s.last_cpu_write_frame = 90u; s.cur_frame = 100u;
        CHECK(!gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "Recently CPU-written SSBO must never whole-entry defer");
        CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyPageSkipEligible(s),
              "Hybrid GpuOnly SSBO with recent CPU write on a subset of pages remains eligible for per-16KiB-page skip");
        s.cur_frame = 107u;
        CHECK(gpu::ParallelRecorder::IsLazyGpuOnlyReadbackEligible(s),
              "SSBO with >16 frames since last CPU write becomes eligible");
    }
    // Exercise the PersistentSsboEntry production overload directly so struct field additions
    // can never silently shift positional initializers.
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/true, /*size=*/65536u, /*gw_drain_count=*/4u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state 64 KiB GpuOnly SSBO with read watcher");
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/131072u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state >64 KiB GpuOnly SSBO without read watcher");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/4096u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must keep <=4 KiB compact query SSBO drained without read watcher");
    CHECK(gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/8192u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must accept steady-state >4 KiB pure GpuOnly SSBO without CPU writes");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/65536u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/50u, /*cur_frame=*/100u),
          "PersistentSsboEntry overload must keep CPU-written <=64 KiB SSBO drained without read watcher");
    CHECK(!gpu::ParallelRecorder::TestLazyGpuOnlyEntryEligibility(
              /*read_watcher_active=*/false, /*size=*/131072u, /*gw_drain_count=*/8u,
              /*last_cpu_write_frame=*/0u, /*cur_frame=*/100u, /*tex_alias_sync=*/true),
          "PersistentSsboEntry overload must reject tex_alias_sync SSBO");
    std::printf("  PASS\n");
}

void TestWarmupProbeWritePolicy() {
    std::printf("[Test] Warmup probe write policy guards...\n");
    gpu::ParallelRecorder::WarmupProbeState base{};
    base.allow_passive_ovl = true;
    base.use_read_watch = false;
    base.steady_rendering = true;
    base.has_compute_writer = true;
    base.gw_drain_count = 0u;
    base.size = 4096u;
    base.valid_cpu_va = true;

    CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(base),
          "Steady-state clean streaming compute SSBO under passive overlap without read-watch must skip warmup probe stall");
    {
        auto s = base; s.gw_drain_count = 10u; s.rb_df = 45u;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Steady-state returning clean compute SSBO (rb_df > 30) must skip sporadic warmup probe stall");
    }
    {
        auto s = base; s.steady_rendering = false;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Boot/loading/transition (!steady_rendering) must preserve strict warmup probe sync");
        s.gw_drain_count = 10u; s.rb_df = 45u;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Boot/loading/transition sporadic compact compute SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.use_read_watch = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Active read-watcher runs must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.is_dma_copy_rb = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "DMA copy readback SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.tex_alias_sync = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Texture-aliased SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.feedback_osc_locked = true;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Feedback-oscillation-locked SSBO must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.cpu_read_tier = 1u;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "SSBO with observed CPU read tier must preserve strict warmup probe sync");
    }
    {
        auto s = base; s.steady_rendering = false; s.has_compute_writer = false;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Graphics-only clean SSBO under passive overlap without read-watch keeps nocs_passive_skip");
    }
    {
        auto s = base; s.horizon_gpu_only = true; s.steady_rendering = false;
        CHECK(!gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Horizon GPU-only SSBO never triggers warmup probe write");
    }
    {
        auto s = base; s.allow_passive_ovl = false;
        CHECK(gpu::ParallelRecorder::ShouldWarmupProbeWrite(s),
              "Non-overlap mode must keep strict warmup probe sync");
    }
    std::printf("  PASS\n");
}

void TestWave9Regressions() {
    std::printf("[Test] Wave 9 regressions (G8R24 stencil TIC, legacy fixed-fnc varying, non-WG MEMBAR)...\n");
    // 1. G8R24 (0x0D) / G24R8 (0x0E) depth-stencil TIC detection and swizzled UINT channel extraction.
    CHECK(gpu::tegra::IsDepthStencilTicFormat(0x0Du), "0x0D (G8R24) must be depth/stencil TIC format");
    CHECK(gpu::tegra::IsDepthStencilTicFormat(0x0Eu), "0x0E (G24R8) must be depth/stencil TIC format");
    CHECK(gpu::tegra::TicSampledCompType(0x601a510du) == 4u,
          "G8R24 stencil view (swiz.x=G, G=UINT) must report UINT comp_type=4");
    CHECK(gpu::tegra::NormalizeTicSwizzleForFormat(0xc03u, VK_FORMAT_D24_UNORM_S8_UINT, true, 0x0Du, true) == 0xe02u,
          "G8R24 stencil swizzle (G,0,0,1i) must normalize to (R,0,0,1f)=0xe02");

    // 2. Legacy fixed-function varying decoder (Color[0..3], Fog, FixedFncTexture[0..9]).
    unsigned lv = 99u, lc = 99u;
    CHECK(shader::native::DecodeLegacyVarying(0x280u, lv, lc) && lv == 0u && lc == 0u, "Color0.r decode");
    CHECK(shader::native::DecodeLegacyVarying(0x2e8u, lv, lc) && lv == 4u && lc == 0u, "Fog decode");
    CHECK(shader::native::DecodeLegacyVarying(0x300u, lv, lc) && lv == 5u && lc == 0u, "FixedFncTexture0S decode");
    CHECK(shader::native::DecodeLegacyVarying(0x39cu, lv, lc) && lv == 14u && lc == 3u, "FixedFncTexture9Q decode");
    CHECK(!shader::native::DecodeLegacyVarying(0x080u, lv, lc), "Generic attr must not decode as legacy");

    // 3. SM86 LinkGraphics with VS exporting legacy FixedFncTexture0S (0x300) and FS reading it via IPA
    //    plus executing MEMBAR (0x992) in Fragment stage (must NOT emit WorkgroupMemory 0x100 -> VUID 07321).
    std::vector<uint8_t> vs_bytes(128u + 4u * 16u, 0u);
    {
        const uint32_t sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &sph0, 4);
        const uint32_t code[16] = {
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,            // MOV R0, 1.0f
            0xffff7322u, (0x070u << 8) | 0u, 0x000000ffu, 0u,     // AST a[0x70], R0 (Pos.x)
            0xffff7322u, (0x300u << 8) | 0u, 0x000000ffu, 0u,     // AST a[0x300], R0 (FixedFncTexture0S)
            0x0000794du, 0u, 7u << 23, 0u,                        // EXIT
        };
        std::memcpy(vs_bytes.data() + 128u, code, sizeof(code));
    }
    std::vector<uint8_t> fs_bytes(128u + 3u * 16u, 0u);
    {
        const uint32_t sph0 = 3u | (5u << 10); // Fragment
        std::memcpy(fs_bytes.data(), &sph0, 4);
        fs_bytes[60] = 0x02u; // ImapFixedFncTexture[0].S = Perspective (2)
        const uint32_t omap_target = 0x0000000fu; // RT0 RGBA
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t code[12] = {
            0xff007326u, 0u, (7u << 17) | 0xc0u, 0u,              // IPA R0, a[0x300]
            0x00007992u, 0u, 0u, 0u,                              // MEMBAR (must strip WorkgroupMemory in FS)
            0x0000794du, 0u, 7u << 23, 0u,                        // EXIT
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
    }
    shader::ShaderEnvContext env{};
    shader::native::GraphicsSources srcs{};
    srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x100000ull, shader::ProgramIsa::Sm86,
                   shader::ProgramStage::Vertex};
    srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x200000ull, shader::ProgramIsa::Sm86,
                     shader::ProgramStage::Fragment};
    auto pair = shader::native::LinkGraphics(srcs, env);
    CHECK(pair.ok, "Legacy varying + FS MEMBAR LinkGraphics failed: %s", pair.error);
    std::string verr, ferr;
    CHECK(ValidateSpirv(pair.vs_spirv, &verr), "Legacy varying VS failed spirv-val: %s", verr.c_str());
    CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "Legacy varying + MEMBAR FS failed spirv-val: %s", ferr.c_str());
    std::printf("  PASS\n");
}

void TestWave10Regressions() {
    std::printf("[Test] Wave 10 regressions (SM86 ITS BSSY/BREAK/BSYNC, null-VA Guest HandlePlan)...\n");
    // 1. SM86 ITS BSSY (0x945) without BSYNC at target-16, predicated BSYNC (0x941), and BREAK (0x942).
    {
        std::vector<uint8_t> fs_bytes(128u + 5u * 16u, 0u);
        const uint32_t sph0 = 3u | (5u << 10);
        std::memcpy(fs_bytes.data(), &sph0, 4);
        const uint32_t omap_target = 0x0000000fu;
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t code[20] = {
            // +00: BSSY B0, +0x40 (target = +0x50 == function_limit, no BSYNC at target-16)
            0x00007945u, 0x00000040u, 7u << 23, 0u,
            // +10: BREAK B0 (no forward BSYNC)
            0x00007942u, 0u, 7u << 23, 0u,
            // +20: @P0 BSYNC B0 (predicated BSYNC)
            0x00000941u, 0u, 7u << 23, 0u,
            // +30: MOV R0, 1.0f
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,
            // +40: EXIT
            0x0000794du, 0u, 7u << 23, 0u,
        };
        std::memcpy(fs_bytes.data() + 128u, code, sizeof(code));
        std::vector<uint8_t> vs_bytes(128u + 3u * 16u, 0u);
        const uint32_t vs_sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &vs_sph0, 4);
        const uint32_t vs_code[12] = {
            0x00007802u, 0x3f800000u, 0x00000f00u, 0u,
            0xffff7322u, (0x070u << 8) | 0u, 0x000000ffu, 0u,
            0x0000794du, 0u, 7u << 23, 0u,
        };
        std::memcpy(vs_bytes.data() + 128u, vs_code, sizeof(vs_code));
        shader::ShaderEnvContext env{};
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x110000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x210000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        auto pair = shader::native::LinkGraphics(srcs, env);
        CHECK(pair.ok, "SM86 ITS BSSY/BREAK/BSYNC LinkGraphics failed: %s", pair.error);
        std::string ferr;
        CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "SM86 ITS BSSY FS failed spirv-val: %s", ferr.c_str());

        // Negative: corrupt BSSY with D=16 (>= 16 barrier regs) must cleanly reject.
        uint32_t bad_bssy[4] = {0x00107945u, 0x00000010u, 7u << 23, 0u};
        std::memcpy(fs_bytes.data() + 128u, bad_bssy, sizeof(bad_bssy));
        auto bad = shader::native::LinkGraphics(srcs, env);
        CHECK(!bad.ok, "Corrupt BSSY (D>=16) must reject cleanly");
    }
    // 2. EvaluatePlan null-VA Guest node in untaken Select arm must return fallback instead of aborting.
    {
        using H = shader::descriptor::HandleOp;
        const uint32_t words[] = {
            shader::descriptor::kPlanTag,
            static_cast<uint32_t>(H::Literal), 0u,                  // 1: cond = 0 (false)
            static_cast<uint32_t>(H::Guest), 8u,                    // 2: guest(0+0+8) -> null VA -> 0
            static_cast<uint32_t>(H::Literal), 0x0020000du,         // 3: fallback handle
            static_cast<uint32_t>(H::Select) | (1u << 8) | (2u << 16) | (3u << 24), 32u, // 4: cond ? v2 : v3
        };
        const uint32_t got = shader::descriptor::EvaluatePlan(
            std::span<const uint32_t>(words),
            [](uint32_t, uint32_t) -> uint32_t { return 0u; },
            [](uint64_t) -> uint32_t { return 0xDEADBEEFu; });
        CHECK(got == 0x0020000du, "EvaluatePlan Select with untaken null Guest must yield 0x0020000d (got 0x%x)", got);
    }
    // 3. SM86 top-of-stack local memory (cb0[0x28] = 0x00fffdc0 -> R1 = 0x00fffdb0, lmem=592):
    //    STL/LDL must rebase [0x01000000 - lmem, 0x01000000) into [0, lmem) and bounds-guard every store/load
    //    so unbounded RADV mubuf_scratch (NUM_RECORDS = 0xffffffff) never faults with 0xa0d0c005.
    {
        const uint32_t cs_code[24] = {
            // +00: LDC.U32 R1, c[0][0x28]: op=0xb82, D=1, A=255(RZ), size=4(U32) in [75:73], bank=0, imm=0x28
            0x00017b82u | (255u << 24), (0x28u << 6), (4u << 9), 0u,
            // +10: IADD3 R1, R1, -0x10, RZ  (op=0x810, D=1, A=1, imm32=-0x10, C=255)
            0x00017810u | (1u << 24), 0xfffffff0u, (255u << 0), 0u,
            // +20: MOV R0, 0x12345678
            0x00007802u, 0x12345678u, 0x00000f00u, 0u,
            // +30: STL [R1 + 0], R0  (op=0x387, A=1, B=0, kind=4 (U32) in [75:73])
            0x00007387u | (1u << 24), 0u, (4u << 9), 0u,
            // +40: LDL R2, [R1 + 0]  (op=0x383, D=2, A=1, kind=4 (U32) in [75:73])
            0x00027383u | (1u << 24), 0u, (4u << 9), 0u,
            // +50: EXIT
            0x0000794du, 0u, 7u << 23, 0u,
        };
        shader::ShaderEnvContext env{};
        env.workgroup_size[0] = 256u;
        env.workgroup_size[1] = 1u;
        env.workgroup_size[2] = 1u;
        env.local_mem_size = 592u;
        const shader::ProgramView view{
            reinterpret_cast<const uint8_t*>(cs_code), sizeof(cs_code), 0x310000ull,
            shader::ProgramIsa::Sm86, shader::ProgramStage::Compute};
        auto cs = shader::CompileCompute({view, {}, &env});
        CHECK(cs.ok, "SM86 top-of-stack STL/LDL CompileCompute failed: %s", cs.error);
        std::string err;
        CHECK(ValidateSpirv(cs.spirv, &err), "SM86 top-of-stack STL/LDL failed spirv-val: %s", err.c_str());
        bool has_high_base = false, has_window_top = false, has_lmem_bound = false, has_branch_cond = false;
        for (size_t wi = 5; wi < cs.spirv.size();) {
            const uint32_t hdr = cs.spirv[wi];
            const uint32_t op = hdr & 0xffffu;
            const uint32_t wc = hdr >> 16;
            if (wc == 0 || wi + wc > cs.spirv.size()) break;
            if (op == 43u /* OpConstant */ && wc >= 4) {
                const uint32_t v = cs.spirv[wi + 3];
                if (v == (0x01000000u - 592u)) has_high_base = true;
                if (v == 0x01000000u) has_window_top = true;
                if (v == 592u) has_lmem_bound = true;
            } else if (op == 250u /* OpBranchConditional */) {
                has_branch_cond = true;
            }
            wi += wc;
        }
        CHECK(has_high_base && has_window_top && has_lmem_bound && has_branch_cond,
              "SM86 STL/LDL missing high-window rebase/bounds guard (hi=%d top=%d bound=%d br=%d)",
              int(has_high_base), int(has_window_top), int(has_lmem_bound), int(has_branch_cond));
    }
    std::printf("  PASS\n");
}

static void TestWaveA1NativeFixes() {
    std::printf("[TEST] Wave A1 native SM86 fixes (95d/95c, f9b, flat exits, BRX zero pad, c17 ptr, Choice cbuf)...\n");
    struct Instruction { uint32_t words[4]; };
    auto compile_cs = [](const std::vector<Instruction>& prog, shader::ShaderEnvContext* env = nullptr) {
        shader::ShaderEnvContext local_env{};
        if (!env) {
            local_env.workgroup_size[0] = 32u;
            local_env.workgroup_size[1] = 1u;
            local_env.workgroup_size[2] = 1u;
            env = &local_env;
        }
        shader::ProgramView view{reinterpret_cast<const uint8_t*>(prog.data()),
                                 prog.size() * sizeof(Instruction),
                                 0x10000000ull,
                                 shader::ProgramIsa::Sm86,
                                 shader::ProgramStage::Compute};
        return shader::CompileComputeWith({view, {}, env}, shader::CompilerBackend::Native);
    };
    const Instruction kNop{{0x00007918u, 0u, 0u, 0x000fe200u}};
    const Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0x000fea00u}};

    // 1. NANOSLEEP (0x95d) and BPT.TRAP (0x95c) compile & validate.
    {
        std::vector<Instruction> prog{
            Instruction{{0x0000795du, 0x00000032u, 0x03800000u, 0x000fe400u}},
            Instruction{{0x0000795cu, 0x00000004u, 0x00300000u, 0x001fea00u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "95d/95c compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "95d/95c spirv-val failed: %s", err.c_str());
        }
    }

    // 2. Form-7 uniform-handle SUST.P.3D (0xf9b) compiles & validates.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (10u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (4u << 9), 0u}},
            Instruction{{0x00000f9bu, 0xa0000a04u, 0x08100f00u, 0x0001e200u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "0xf9b SUST.P uniform handle failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "0xf9b spirv-val failed: %s", err.c_str());
        }
    }

    // 3. Deep 150-branch same-target early-exit chain flattens without control flow depth rejection.
    {
        constexpr uint32_t kBranches = 150u;
        std::vector<Instruction> prog;
        prog.reserve(kBranches + 2u);
        for (uint32_t i = 0; i < kBranches; ++i) {
            const uint32_t off = (kBranches - i) * 16u;
            prog.push_back(Instruction{{0x00000947u, off, 0x03800000u, 0x000fea00u}});
        }
        prog.push_back(kNop);
        prog.push_back(kExit);
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "deep same-target early-exit failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "deep same-target early-exit spirv-val failed: %s", err.c_str());
        }
    }

    // 4. BRX (0x949) shader followed by zero-filled page padding stops cleanly in Plan().
    {
        std::vector<Instruction> prog{
            Instruction{{0x00007947u, 32u, 0x03800000u, 0x000fea00u}},
            kNop,
            Instruction{{0x00007949u, 0u, 0x03800000u, 0x000fea00u}}, // limit points here
            Instruction{{0u, 0u, 0u, 0u}},
            Instruction{{0u, 0u, 0u, 0u}},
        };
        const auto out = compile_cs(prog);
        CHECK(std::string(out.error).find("instruction [000") == std::string::npos,
              "BRX zero padding leaked into decode: %s", out.error);
    }

    // 5. 32-bit LDC.U32 from c[17][0x18]/c[17][0x1c] used as LDG.E pointer must NOT be treated as blit.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7b82u | (0u << 16) | (255u << 24), (0x18u << 6) | (17u << 22), (4u << 9), 0u}},
            Instruction{{0x7b82u | (1u << 16) | (255u << 24), (0x1cu << 6) | (17u << 22), (4u << 9), 0u}},
            Instruction{{0x7981u | (2u << 16) | (0u << 24), 0u, (4u << 9), 0u}},
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x7986u | (4u << 24), 2u, (4u << 9), 0u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(!out.uses_render_area, "32-bit c[17][0x18..0x1f] pointer shader misclassified as blit!");
    }

    // 6. ConstantDescriptor with a Choice-tagged handle compiles & validates.
    {
        // Two arms assign different ULDC.64 SSBO bases to UR4, then LDC.U32 reads cx[UR4][0x10].
        std::vector<Instruction> prog{
            Instruction{{0x00000947u, 32u, 0x03800000u, 0x000fea00u}}, // @P0 BRA +32 (arm B)
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x40u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x00007947u, 32u, 0x03800000u, 0x000fea00u}}, // BRA +32 (join)
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x50u << 6) | (0u << 22), (5u << 9), 0u}},
            // Join: LDC.U32 R2, cx[UR4][0x10] (bit 91 = 1 -> bindless cbuf), then store to c[0][0x60].
            Instruction{{0x7b82u | (2u << 16) | (255u << 24), (0x10u << 6) | (4u << 22), (4u << 9) | (1u << 27), 0u}},
            Instruction{{0x7b82u | (6u << 16) | (255u << 24), (0x60u << 6) | (0u << 22), (5u << 9), 0u}},
            Instruction{{0x7986u | (6u << 24), 2u, (4u << 9), 0u}},
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "ConstantDescriptor Choice failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "ConstantDescriptor Choice spirv-val failed: %s", err.c_str());
        }
    }

    // 7. Literal 64-bit GPU VA (FixedVa): UMOV UR6/UR7 + LDG.E.64 + STG.E.64 + ATOMG.E.ADD.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7882u | (6u << 16) | (255u << 24), 0xcb1e7000u, 0u, 0x000fe200u}}, // UMOV UR6, 0xcb1e7000
            Instruction{{0x7882u | (7u << 16) | (255u << 24), 0x00000001u, 0u, 0x000fe200u}}, // UMOV UR7, 0x1
            Instruction{{0x7981u | (2u << 16) | (255u << 24), 6u | (0x28u << 8), (5u << 9) | (1u << 27), 0u}}, // LDG.E.64 R2, [UR6+0x28]
            Instruction{{0x7986u | (255u << 24), 2u | (0x30u << 8), 6u | (5u << 9) | (1u << 27), 0u}}, // STG.E.64 [UR6+0x30], R2
            Instruction{{0x79a8u | (4u << 16) | (255u << 24), 2u | (0x38u << 8), 6u | (7u << 17) | (1u << 27), 0u}}, // ATOMG.E.ADD R4, [UR6+0x38], R2
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "FixedVa compile failed: %s", out.error);
        bool saw_fixed = false;
        for (const auto& b : out.bindings) {
            if (shader::IsFixedGpuVaBinding(b) && shader::FixedGpuVaOf(b) == 0x1cb1e7000ull && b.is_written)
                saw_fixed = true;
        }
        CHECK(saw_fixed, "FixedVa binding missing or wrong VA/written flag!");
        CHECK(out.cbuf_mask == 0u, "FixedVa leaked into cbuf_mask: 0x%x", out.cbuf_mask);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "FixedVa spirv-val failed: %s", err.c_str());
        }
    }

    // 8a. Split 32-bit indirect pointer (LDG.E lo/hi -> R2UR -> IMAD.WIDE -> LDG.E).
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (6u << 16) | (255u << 24), 4u | (0x88u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R6, [UR4+0x88]
            Instruction{{0x7981u | (7u << 16) | (255u << 24), 4u | (0x8cu << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R7, [UR4+0x8c]
            Instruction{{0x73c2u | (10u << 16) | (6u << 24), 0u, (7u << 17), 0u}}, // R2UR UR10, R6
            Instruction{{0x73c2u | (11u << 16) | (7u << 24), 0u, (7u << 17), 0u}}, // R2UR UR11, R7
            Instruction{{0x7802u | (1u << 16) | (255u << 24), 4u, 0xfu << 8, 0u}}, // MOV R1, 4
            Instruction{{0x7e25u | (6u << 16) | (0u << 24), 10u, 1u | (7u << 17), 0u}}, // IMAD.WIDE R6, R0, R1, UR10
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Split-32 indirect ptr compile failed: %s", out.error);
        bool saw_ind = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x88u)
                saw_ind = true;
        }
        CHECK(saw_ind, "Split-32 indirect binding (0, 0x1f0, 0x88) missing!");
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Split-32 indirect spirv-val failed: %s", err.c_str());
        }
    }

    // 8b. Tentative 32-bit indirect rank safety: scalar LDG.E index must NOT hijack a real cbuf pointer.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (5u << 16) | (255u << 24), 4u | (0x10u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R5, [UR4+0x10]
            Instruction{{0x7ab9u | (6u << 16) | (63u << 24), (0x160u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR6, c[0][0x160]
            Instruction{{0x7c10u | (6u << 16) | (5u << 24), 6u, 255u | (7u << 17) | (7u << 20), 0u}}, // IADD3 R6, R5, UR6, RZ
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Tentative-32 rank test compile failed: %s", out.error);
        bool saw_real = false, saw_hijack = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x160u && b.indirect_offset == UINT32_MAX)
                saw_real = true;
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x10u)
                saw_hijack = true;
        }
        CHECK(saw_real && !saw_hijack, "Tentative-32 scalar index hijacked real cbuf base (real=%d hijack=%d)!",
              int(saw_real), int(saw_hijack));
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Tentative-32 rank test spirv-val failed: %s", err.c_str());
        }
    }

    // 9. SM86 partial byte-enable MOV (ins.U<72,4>() byte mask).
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x7981u | (39u << 16) | (255u << 24), 4u | (0x00u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R39, [UR4+0x0]
            Instruction{{0x7981u | (24u << 16) | (255u << 24), 4u | (0x04u << 8), (4u << 9) | (1u << 27), 0u}}, // LDG.E R24, [UR4+0x4]
            Instruction{{0x00277202u, 0x00000018u, 0x00000100u, 0x000fe400u}}, // MOV R39, R24, 0x1
            Instruction{{0x00277202u, 0x00000018u, 0x00000a00u, 0x000fe400u}}, // MOV R39, R24, 0xa
            Instruction{{0x00277202u, 0x00000018u, 0x00000000u, 0x000fe400u}}, // MOV R39, R24, 0x0 (no-op)
            Instruction{{0x7986u | (255u << 24), 39u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R39
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Partial MOV compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Partial MOV spirv-val failed: %s", err.c_str());
            auto has_const = [&](uint32_t val) {
                for (size_t i = 5; i < out.spirv.size();) {
                    const uint32_t wc = out.spirv[i] >> 16;
                    const auto op = static_cast<spv::Op>(out.spirv[i] & 0xFFFFu);
                    if (wc == 0u || i + wc > out.spirv.size()) break;
                    if (op == spv::Op::OpConstant && wc == 4u && out.spirv[i + 3] == val) return true;
                    i += wc;
                }
                return false;
            };
            auto has_op = [&](spv::Op target) {
                for (size_t i = 5; i < out.spirv.size();) {
                    const uint32_t wc = out.spirv[i] >> 16;
                    const auto op = static_cast<spv::Op>(out.spirv[i] & 0xFFFFu);
                    if (wc == 0u || i + wc > out.spirv.size()) break;
                    if (op == target) return true;
                    i += wc;
                }
                return false;
            };
            CHECK(has_op(spv::Op::OpBitwiseAnd) && has_op(spv::Op::OpBitwiseOr),
                  "Partial MOV missing OpBitwiseAnd/OpBitwiseOr!");
            CHECK(has_const(0x000000ffu) && has_const(0xffffff00u),
                  "Partial MOV missing 0x1 byte masks!");
            CHECK(has_const(0xff00ff00u) && has_const(0x00ff00ffu),
                  "Partial MOV missing 0xa byte masks!");
        }
    }

    // 10. Complementary-predicate zeroing preserves tagged Indirect base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x1f0u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x1f0]
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fe200u}}, // PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0
            Instruction{{0xff060981u, 0x00008804u, 0x0c1ea900u, 0x000f2800u}}, // @P0 LDG.E.STRONG.SM R6, [UR4+0x88]
            Instruction{{0xff070981u, 0x00008c04u, 0x0c1ea900u, 0x000f2200u}}, // @P0 LDG.E.STRONG.SM R7, [UR4+0x8c]
            Instruction{{0x060a03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR10, R6
            Instruction{{0x070b03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR11, R7
            Instruction{{0x8882u | (10u << 16) | (255u << 24), 0u, 0u, 0x000fe200u}}, // @!P0 UMOV UR10, 0
            Instruction{{0x8882u | (11u << 16) | (255u << 24), 0u, 0u, 0x000fe200u}}, // @!P0 UMOV UR11, 0
            Instruction{{0x7802u | (1u << 16) | (255u << 24), 4u, 0xfu << 8, 0u}}, // MOV R1, 4
            Instruction{{0x7e25u | (6u << 16) | (0u << 24), 10u, 1u | (7u << 17), 0u}}, // IMAD.WIDE R6, R0, R1, UR10
            Instruction{{0x7981u | (8u << 16) | (6u << 24), 0u, (4u << 9), 0u}}, // LDG.E R8, [R6]
            Instruction{{0x7986u | (255u << 24), 8u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R8
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Predicated zero-preserve indirect compile failed: %s", out.error);
        bool saw_ind = false;
        for (const auto& b : out.bindings) {
            if (b.type == 1u && b.cbuf_index == 0u && b.cbuf_offset == 0x1f0u && b.indirect_offset == 0x88u)
                saw_ind = true;
        }
        CHECK(saw_ind, "Predicated zero-preserve indirect binding (0, 0x1f0, 0x88) missing!");
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Predicated zero-preserve indirect spirv-val failed: %s", err.c_str());
        }
    }

    // 11. Fragment shader reading c[0x18][0x8] pointer and self-overwriting via LDG.E R0, [R0]
    //     must NOT be misclassified as a RenderAreaLayout blit shader.
    {
        std::vector<uint8_t> vs_bytes(128u + 16u, 0u);
        const uint32_t vs_sph0 = 3u | (1u << 10);
        std::memcpy(vs_bytes.data(), &vs_sph0, 4);
        const uint32_t vs_code[4] = {kExit.words[0], kExit.words[1], kExit.words[2], kExit.words[3]};
        std::memcpy(vs_bytes.data() + 128u, vs_code, sizeof(vs_code));

        std::vector<uint8_t> fs_bytes(128u + 4u * 16u, 0u);
        const uint32_t fs_sph0 = 3u | (5u << 10);
        std::memcpy(fs_bytes.data(), &fs_sph0, 4);
        const uint32_t omap_target = 0x0000000fu;
        std::memcpy(fs_bytes.data() + 72u, &omap_target, 4);
        const uint32_t fs_code[16] = {
            0x7a02u | (0u << 16) | (255u << 24), (24u << 22) | (0x8u << 6), 0x00000f00u, 0x000fe200u, // MOV R0, c[0x18][0x8]
            0x7a02u | (1u << 16) | (255u << 24), (24u << 22) | (0xcu << 6), 0x00000f00u, 0x000fe200u, // MOV R1, c[0x18][0xc]
            0x00007381u, 0x00000000u, 0x001e8900u, 0x000ea200u,                                       // LDG.E R0, [R0]
            kExit.words[0], kExit.words[1], kExit.words[2], kExit.words[3],
        };
        std::memcpy(fs_bytes.data() + 128u, fs_code, sizeof(fs_code));

        shader::ShaderEnvContext fenv{};
        fenv.is_proprietary_driver = true;
        shader::native::GraphicsSources srcs{};
        srcs.vertex = {vs_bytes.data(), vs_bytes.size(), 0x100000ull, shader::ProgramIsa::Sm86,
                       shader::ProgramStage::Vertex};
        srcs.fragment = {fs_bytes.data(), fs_bytes.size(), 0x200000ull, shader::ProgramIsa::Sm86,
                         shader::ProgramStage::Fragment};
        const auto pair = shader::native::LinkGraphics(srcs, fenv);
        CHECK(pair.ok, "Self-overwriting c[0x18] FS LinkGraphics failed: %s", pair.error);
        CHECK(!pair.uses_render_area, "Self-overwriting c[0x18] FS misclassified as blit!");
        bool saw_ssbo = false;
        for (const auto& b : pair.bindings) {
            if (b.type == 1u && b.cbuf_index == 17u && b.cbuf_offset == 8u) saw_ssbo = true;
        }
        CHECK(saw_ssbo, "Self-overwriting c[0x18] FS missing SSBO binding (17, 8)!");
        if (pair.ok) {
            std::string ferr;
            CHECK(ValidateSpirv(pair.fs_spirv, &ferr), "Self-overwriting c[0x18] FS spirv-val failed: %s",
                  ferr.c_str());
        }
    }

    // 12. SEL(reg, 0xffffff80, !P0) followed by LOP3 0xc0 preserves tagged pointer base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x180u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x180]
            Instruction{{0x000e7c02u, 0x00000004u, 0x00000f00u, 0x000fe200u}}, // MOV R14, UR4
            Instruction{{0x000f7c02u, 0x00000005u, 0x00000f00u, 0x000fe200u}}, // MOV R15, UR5
            Instruction{{0x00117919u, 0x00000000u, 0x00002100u, 0x000e2200u}}, // S2R R17, SR_TID.X
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0000781cu, 0x00000000u, 0x03f0f008u, 0x000fe200u}}, // PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0
            Instruction{{0x110d7807u, 0xffffff80u, 0x04000000u, 0x000fe200u}}, // SEL R13, R17, 0xffffff80, !P0
            Instruction{{0x0d177212u, 0x0000000eu, 0x078ec0ffu, 0x000fe200u}}, // LOP3.LUT R23, R13, R14, RZ, 0xc0
            Instruction{{0x7981u | (12u << 16) | (23u << 24), 0u, (5u << 9), 0u}}, // LDG.E.64 R12, [R23]
            Instruction{{0x7986u | (255u << 24), 12u, 4u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR4+0x0], R12
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "SEL align-mask LOP3 compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "SEL align-mask LOP3 spirv-val failed: %s", err.c_str());
        }
    }

    // 13. Cross-predicate @P0 R2UR + @!UP0 UMOV merge preserves tagged Choice base.
    {
        std::vector<Instruction> prog{
            Instruction{{0x7ab9u | (4u << 16) | (63u << 24), (0x180u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR4, c[0][0x180]
            Instruction{{0x7ab9u | (6u << 16) | (63u << 24), (0x190u << 6) | (0u << 22), (5u << 9), 0u}}, // ULDC.64 UR6, c[0][0x190]
            Instruction{{0x000e7c02u, 0x00000004u, 0x00000f00u, 0x000fe200u}}, // MOV R14, UR4
            Instruction{{0x000f7c02u, 0x00000005u, 0x00000f00u, 0x000fe200u}}, // MOV R15, UR5
            Instruction{{0x00007919u, 0x00000000u, 0x00002100u, 0x000e2200u}}, // S2R R0, SR_TID.X
            Instruction{{0x0000720cu, 0x000000ffu, 0x03f05070u, 0x000fe200u}}, // ISETP.NE.U32.AND P0, PT, R0, RZ, PT
            Instruction{{0x3f00728cu, 0x00000004u, 0x0bf05070u, 0x000fe200u}}, // UISETP.NE.U32.AND UP0, UPT, URZ, UR4, UPT
            Instruction{{0x0e0c03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR12, R14
            Instruction{{0x0f0d03c2u, 0x00000000u, 0x000e0000u, 0x0040b000u}}, // @P0 R2UR UR13, R15
            Instruction{{0x000c8c82u, 0x00000006u, 0x08000000u, 0x004fc400u}}, // @!UP0 UMOV UR12, UR6
            Instruction{{0x000d8c82u, 0x00000007u, 0x08000000u, 0x001fe400u}}, // @!UP0 UMOV UR13, UR7
            Instruction{{0xff197981u, 0x0000000cu, 0x0c1ea900u, 0x000ea200u}}, // LDG.E R25, [UR12]
            Instruction{{0x7986u | (255u << 24), 25u, 6u | (4u << 9) | (1u << 27), 0u}}, // STG.E [UR6+0x0], R25
            kExit,
        };
        const auto out = compile_cs(prog);
        CHECK(out.ok && !out.spirv.empty(), "Cross-pred R2UR/UMOV merge compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Cross-pred R2UR/UMOV merge spirv-val failed: %s", err.c_str());
        }
    }
    std::printf("  PASS\n");
}


static void TestCancelPrefixHandshake() {
    std::printf("Testing CancelPrefixHandshake...\n");
    // Mirrors RenderThreadEntry + GpuThreadLoop cancel_prefix_ protocol:
    // producer sets cancel_prefix_ during chunk 1 of 50; worker must yield after
    // chunk 1 without exiting its loop, then resume for a subsequent Sealed frame.
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t render_cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    enum class Phase { Idle, Sealed };
    Phase phase = Phase::Idle;
    uint32_t pending_count = 50u;
    bool preparing = false;
    bool cancel = false;
    bool stop = false;
    uint32_t chunks_done = 0u;
    bool sealed_seen = false;
    bool worker_exited_early = false;
    std::atomic<bool> in_chunk1{false};

    std::thread worker([&]() {
        pthread_mutex_lock(&mtx);
        for (;;) {
            while (phase != Phase::Sealed && (cancel || pending_count == 0u) && !stop) {
                pthread_cond_wait(&render_cv, &mtx);
            }
            const uint32_t pfx = pending_count;
            pending_count = 0u;
            if (phase == Phase::Idle && !stop && !cancel && pfx != 0u) {
                preparing = true;
                pthread_mutex_unlock(&mtx);
                const uint32_t cur = ++chunks_done;
                const bool more = (cur < 50u);
                if (cur == 1u) {
                    in_chunk1.store(true, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                pthread_mutex_lock(&mtx);
                preparing = false;
                if (more && !stop && !cancel && phase == Phase::Idle && pending_count == 0u) {
                    pending_count = pfx;
                }
                pthread_cond_broadcast(&done_cv);
                continue;
            }
            if (stop) break;
            if (phase != Phase::Sealed) continue;
            sealed_seen = true;
            phase = Phase::Idle;
            pthread_cond_broadcast(&done_cv);
        }
        if (!sealed_seen) worker_exited_early = true;
        pthread_mutex_unlock(&mtx);
    });

    while (!in_chunk1.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    pthread_mutex_lock(&mtx);
    cancel = true;
    pending_count = 0u;
    while (preparing) {
        pthread_cond_wait(&done_cv, &mtx);
        pending_count = 0u;
    }
    cancel = false;
    const uint32_t after_cancel_chunks = chunks_done;
    phase = Phase::Sealed;
    pthread_cond_signal(&render_cv);
    while (phase == Phase::Sealed) {
        pthread_cond_wait(&done_cv, &mtx);
    }
    stop = true;
    pthread_cond_signal(&render_cv);
    pthread_mutex_unlock(&mtx);
    worker.join();

    CHECK(after_cancel_chunks == 1u, "cancel_prefix_ failed to stop worker after chunk 1 (ran %u)", after_cancel_chunks);
    CHECK(sealed_seen, "worker exited instead of continuing to Sealed frame on cancel_prefix_");
    CHECK(!worker_exited_early, "worker exited prematurely during cancel_prefix_");
    pthread_mutex_destroy(&mtx);
    pthread_cond_destroy(&render_cv);
    pthread_cond_destroy(&done_cv);
}


static void TestRetiringSkipsParseBusyWait() {
    std::printf("Testing RetiringSkipsParseBusyWait...\n");
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t render_cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv = PTHREAD_COND_INITIALIZER;
    enum class Phase { Idle, Recording, Retiring };
    Phase phase = Phase::Recording;
    bool parse_busy = true;
    bool stop = false;
    bool stage1_read_during_parse = false;
    bool parser_exited_clean = false;
    uint32_t handed_off_prefix = 0u;
    uint64_t overlap_gen = 0u;
    uint64_t parallel_parse_ns = 0u;
    std::atomic<bool> in_parse{false};
    std::atomic<bool> release_parse{false};
    std::atomic<bool> render_idle_before_parse_done{false};
    const uint64_t parse_begin = 1000ull;

    std::thread gpu_thr([&]() {
        pthread_mutex_lock(&mtx);
        while (phase != Phase::Idle) {
            if (phase == Phase::Recording && parse_busy) {
                const uint64_t my_gen = overlap_gen;
                pthread_mutex_unlock(&mtx);
                in_parse.store(true, std::memory_order_release);
                while (!release_parse.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                pthread_mutex_lock(&mtx);
                if (my_gen == overlap_gen) parallel_parse_ns += 500ull;
                parse_busy = false;
                if (phase == Phase::Retiring) pthread_cond_signal(&render_cv);
                if (phase == Phase::Idle && !stop) {
                    handed_off_prefix = 256u;
                    pthread_cond_signal(&render_cv);
                }
                pthread_cond_broadcast(&done_cv);
            } else {
                pthread_cond_wait(&render_cv, &mtx);
            }
        }
        parser_exited_clean = !parse_busy;
        pthread_mutex_unlock(&mtx);
    });

    while (!in_parse.load(std::memory_order_acquire)) std::this_thread::yield();
    // Renderer finishes Frame N while ParseSubmission is still active (need_quiesce == false).
    pthread_mutex_lock(&mtx);
    const bool still_parsing = parse_busy;
    const uint64_t t_pres_done = 2500ull;
    const uint64_t ov = still_parsing ? (t_pres_done - parse_begin) : 0ull;
    ++overlap_gen;
    phase = Phase::Idle;
    // Must NOT read stage1 when parse_busy is true.
    if (!parse_busy) stage1_read_during_parse = true;
    render_idle_before_parse_done.store(still_parsing && phase == Phase::Idle, std::memory_order_release);
    pthread_mutex_unlock(&mtx);

    release_parse.store(true, std::memory_order_release);
    gpu_thr.join();

    CHECK(render_idle_before_parse_done.load(), "renderer blocked on parse_busy_ instead of retiring to Idle");
    CHECK(ov == 1500ull, "unexpected partial overlap_ns=%llu", static_cast<unsigned long long>(ov));
    CHECK(parallel_parse_ns == 0ull, "stale parse accumulated into next overlap_gen");
    CHECK(!stage1_read_during_parse, "renderer touched stage1 while parse_busy_ was true");
    CHECK(parser_exited_clean, "parser did not exit cleanly");
    CHECK(handed_off_prefix == 256u, "parser did not hand off CurrentDrawPrefix on completion");
    pthread_mutex_destroy(&mtx);
    pthread_cond_destroy(&render_cv);
    pthread_cond_destroy(&done_cv);
}


namespace mariachii::gpu {
struct IndexedVbTest {
    static uint64_t Call(const DrawPacket& d, const DrawResources& dr,
                         const DrawRenderState& st, uint32_t stride, uint64_t bias_b,
                         bool* out_exact, const std::vector<uint8_t>& vtx) {
        return ParallelRecorder::ComputeIndexedVbBytesFromRing(
            d, dr, st, stride, bias_b, vtx.data(), vtx.size(), out_exact);
    }
};
} // namespace mariachii::gpu

static void TestComputeIndexedVbBytesFastPath() {
    std::printf("Testing ComputeIndexedVbBytesFastPath (sizeof(DrawResources)=%zu)...\n", sizeof(gpu::DrawResources));
    static_assert(sizeof(gpu::DrawResources) == 512u, "DrawResources must remain 512 bytes");
    using Helper = mariachii::gpu::IndexedVbTest;
    std::vector<uint8_t> vtx(4096u, 0u);
    // Test u16 indices with max=120, base_vertex=10 -> mv=131
    uint16_t idx16[4] = {10u, 120u, 0xFFFFu, 50u};
    std::memcpy(vtx.data(), idx16, sizeof(idx16));
    gpu::DrawPacket d{};
    d.vertex_count = 4u;
    gpu::DrawResources dr{};
    dr.indirect_gpu_va = 0u;
    dr.indexed = true;
    dr.ib_in_ssbo = false;
    dr.ib_format = 1u;
    dr.host_ib_off = 0u;
    dr.base_vertex = 10;
    dr.indexed_mv = 0u;
    gpu::DrawRenderState st{};
    bool ex_scan = false, ex_fast = false;
    const uint64_t bytes_scan = Helper::Call(d, dr, st, 32u, 320u, &ex_scan, vtx);
    dr.indexed_mv = 131u;
    const uint64_t bytes_fast = Helper::Call(d, dr, st, 32u, 320u, &ex_fast, vtx);
    CHECK(ex_scan && ex_fast && bytes_scan == bytes_fast && bytes_fast == (131u - 10u) * 32u,
          "u16 indexed_mv fast path mismatch: scan=%llu fast=%llu",
          static_cast<unsigned long long>(bytes_scan), static_cast<unsigned long long>(bytes_fast));

    // Test u32 indices with max=250, base_vertex=5 -> mv=256
    uint32_t idx32[3] = {12u, 250u, 0xFFFFFFFFu};
    std::memcpy(vtx.data() + 256u, idx32, sizeof(idx32));
    d.vertex_count = 3u;
    dr.ib_format = 2u;
    dr.host_ib_off = 256u;
    dr.base_vertex = 5;
    dr.indexed_mv = 0u;
    const uint64_t u32_scan = Helper::Call(d, dr, st, 48u, 96u, &ex_scan, vtx);
    dr.indexed_mv = 256u;
    const uint64_t u32_fast = Helper::Call(d, dr, st, 48u, 96u, &ex_fast, vtx);
    CHECK(ex_scan && ex_fast && u32_scan == u32_fast && u32_fast == (256u - 2u) * 48u,
          "u32 indexed_mv fast path mismatch: scan=%llu fast=%llu",
          static_cast<unsigned long long>(u32_scan), static_cast<unsigned long long>(u32_fast));

    // Guard: ib_in_ssbo == true must ignore indexed_mv and return stride with out_exact == false.
    dr.ib_in_ssbo = true;
    dr.indexed_mv = 256u;
    bool ex_ssbo = true;
    const uint64_t ssbo_b = Helper::Call(d, dr, st, 48u, 96u, &ex_ssbo, vtx);
    CHECK(!ex_ssbo && ssbo_b == 48u, "ib_in_ssbo failed to ignore indexed_mv (exact=%d bytes=%llu)",
          ex_ssbo ? 1 : 0, static_cast<unsigned long long>(ssbo_b));
}

namespace mariachii::gpu {
struct DeferredGwGrowthTest {
    static bool Run() {
        std::vector<uint8_t> pool(4096u, 0xCCu);
        // Simulate entry 7 originally at off=0 (size=12 bytes, non-64B aligned, written by prev_slot).
        for (uint32_t i = 0; i < 12u; ++i) pool[i] = static_cast<uint8_t>(0x10u + i);
        // Simulate absorbed inner entry at off=256 (size=8 bytes, rel_off=4).
        for (uint32_t i = 0; i < 8u; ++i) pool[256u + i] = static_cast<uint8_t>(0xA0u + i);

        // 1) In-place grow with staged_tail (12->20), then chained in-place append (20->28).
        std::vector<ParallelRecorder::DeferredGwGrowth> g;
        g.push_back({7u, 0u, 0u, 12u, 3u, false, false, {0x20u, 0x21u, 0x22u, 0x23u, 0x24u, 0x25u, 0x26u, 0x27u}});
        const std::vector<uint8_t> tail2 = {0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u};
        g[0].staged_tail.insert(g[0].staged_tail.end(), tail2.begin(), tail2.end());
        // Also simulate an absorbed sub-copy pointing to off=0+4 before relocation.
        g.push_back({7u, 256u, 4u, 8u, 2u, true, true, {}});

        // 2) Chained relocation from prev_off=0 -> next_off=512 (28->36):
        // Copy intermediate [12, 28) from staged_tail, write new tail [28, 36), then chain metadata.
        std::memcpy(pool.data() + 512u + 12u, g[0].staged_tail.data(), g[0].staged_tail.size());
        for (uint32_t i = 0; i < 8u; ++i) pool[512u + 28u + i] = static_cast<uint8_t>(0x40u + i);
        ParallelRecorder::ChainDeferredGwRelocation(g, 7u, 0u, 512u);
        if (g[0].old_off != 0u || g[0].new_off != 512u || !g[0].copy_old_prefix || !g[0].staged_tail.empty()) {
            return false;
        }
        if (g[1].new_off != 516u) return false;

        // 3) Commit after prev_slot GPU fence: primary [0,12) copies first, absorbed [4,12) overlays cleanly.
        size_t flushed_bytes = 0;
        const bool ok = ParallelRecorder::ApplyDeferredGwGrowthCopies(
            pool.data(), pool.size(), g,
            [](size_t, size_t len, void* u) { *static_cast<size_t*>(u) += len; },
            &flushed_bytes);
        if (!ok || flushed_bytes != 20u) return false;
        for (uint32_t i = 0; i < 4u; ++i) if (pool[512u + i] != static_cast<uint8_t>(0x10u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 4u + i] != static_cast<uint8_t>(0xA0u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 12u + i] != static_cast<uint8_t>(0x20u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 20u + i] != static_cast<uint8_t>(0x30u + i)) return false;
        for (uint32_t i = 0; i < 8u; ++i) if (pool[512u + 28u + i] != static_cast<uint8_t>(0x40u + i)) return false;

        // Two overlapping children grow before either copy can run. One
        // includes a staged tail, the other already owns a nested overlay.
        // Retarget the parent twice and reuse the first child's index.
        g.clear();
        g.push_back({3u, 256u, 256u, 8u, 2u, false, false, {1u, 2u, 3u, 4u}});
        g.push_back({4u, 0u, 1536u, 12u, 3u, true, false, {}});
        g.push_back({4u, 512u + 28u, 1540u, 4u, 1u, true, true, {}});
        g.push_back({5u, 512u, 768u, 36u, 9u, true, false, {}});
        ParallelRecorder::AdoptDeferredGwCopies(g, 3u, 5u);
        g.push_back({5u, 256u, 776u, 12u, 3u, true, true, {}});
        ParallelRecorder::AdoptDeferredGwCopies(g, 4u, 5u);
        g.push_back({5u, 1536u, 784u, 12u, 3u, true, true, {}});
        g.push_back({3u, 0u, 2048u, 4u, 1u, true, false, {}});
        ParallelRecorder::ChainDeferredGwRelocation(g, 3u, 2048u, 2304u);
        ParallelRecorder::ChainDeferredGwRelocation(g, 5u, 768u, 1024u);
        ParallelRecorder::ChainDeferredGwRelocation(g, 5u, 1024u, 1280u);
        for (size_t i = 0; i < 3; ++i) {
            if (g[i].entry_idx != 5u || !g[i].intermediate || !g[i].is_absorbed_copy) return false;
        }
        if (g[0].new_off != 256u || g[1].new_off != 1536u || g[2].new_off != 1540u) return false;
        if (!ParallelRecorder::ApplyDeferredGwGrowthCopies(pool.data(), pool.size(), g)) return false;
        if (pool[2048] != 0xcc || pool[2304] != 0x10 || pool[768] != 0xcc || pool[1024] != 0xcc) return false;
        if (std::memcmp(pool.data() + 1280u, pool.data() + 512u, 8u)) return false;
        if (std::memcmp(pool.data() + 1288u, pool.data() + 256u, 8u)) return false;
        if (std::memcmp(pool.data() + 1296u, pool.data(), 4u)) return false;
        if (std::memcmp(pool.data() + 1300u, pool.data() + 540u, 4u)) return false;
        if (std::memcmp(pool.data() + 1304u, pool.data() + 8u, 4u)) return false;
        if (std::memcmp(pool.data() + 1308u, pool.data() + 540u, 8u)) return false;
        return pool[264u] == 1u && pool[267u] == 4u;
    }
};
} // namespace mariachii::gpu

static void TestDeferredGwGrowthChainingAndAbsorb() {
    std::printf("Testing DeferredGwGrowthChainingAndAbsorb...\n");
    CHECK(mariachii::gpu::DeferredGwGrowthTest::Run(),
          "DeferredGwGrowth chaining + absorbed overlay mismatch");
}


static void TestOverlayPriorityBdaBaseMatchesFullMerge() {
    using mariachii::gpu::BdaSpanEntry;
    using mariachii::gpu::resolve_internal::MergePriorityBdaSpans;
    using mariachii::gpu::resolve_internal::OverlayPriorityBdaBase;

    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ull;
    };

    auto verify_case = [&](const char* label,
                           std::vector<BdaSpanEntry> gw,
                           std::vector<BdaSpanEntry> ex,
                           size_t max_spans) {
        std::vector<BdaSpanEntry> all;
        all.reserve(gw.size() + ex.size());
        all.insert(all.end(), gw.begin(), gw.end());
        all.insert(all.end(), ex.begin(), ex.end());

        std::vector<BdaSpanEntry> ref_out;
        MergePriorityBdaSpans(all, max_spans, ref_out);

        std::vector<BdaSpanEntry> gw_merged, ex_merged, fast_out;
        MergePriorityBdaSpans(gw, SIZE_MAX, gw_merged);
        MergePriorityBdaSpans(ex, SIZE_MAX, ex_merged);
        OverlayPriorityBdaBase(gw_merged, ex_merged, max_spans, fast_out);

        bool match = (ref_out.size() == fast_out.size());
        if (match) {
            for (size_t i = 0u; i < ref_out.size(); ++i) {
                if (ref_out[i].gva != fast_out[i].gva || ref_out[i].gend != fast_out[i].gend ||
                    ref_out[i].bda != fast_out[i].bda || ref_out[i].prio != fast_out[i].prio) {
                    match = false;
                    break;
                }
            }
        }
        CHECK(match, "OverlayPriorityBdaBase mismatch on %s (ref=%zu fast=%zu)",
              label, ref_out.size(), fast_out.size());
    };

    // Deterministic corner cases: nested, touching, coalescing, double-overlap, max_spans trim.
    verify_case("nested_and_touching",
                {{0x2000, 0x3000, 0xA2000, 2}, {0x3000, 0x4000, 0xB3000, 2}, {0x6000, 0x7000, 0xC6000, 2}},
                {{0x1000, 0x5000, 0x11000, 1}, {0x2200, 0x2800, 0x22200, 0}, {0x6500, 0x8000, 0x36500, 0}},
                64u);
    verify_case("multiple_extra_inside_one_base",
                {{0x10000, 0x20000, 0x500000, 2}},
                {{0x08000, 0x12000, 0x108000, 1}, {0x13000, 0x14000, 0x113000, 0},
                 {0x15000, 0x18000, 0x115000, 1}, {0x19000, 0x25000, 0x119000, 0}},
                64u);
    verify_case("trim_priority_preservation",
                {{0x1000, 0x2000, 0xA1000, 2}, {0x4000, 0x5000, 0xA4000, 2}},
                {{0x0000, 0x1000, 0xB0000, 1}, {0x2000, 0x3000, 0xB2000, 0},
                 {0x3000, 0x4000, 0xB3000, 1}, {0x5000, 0x6000, 0xB5000, 0}},
                3u);

    // 500 randomized dense overlapping trials across multiple max_spans caps.
    for (uint32_t trial = 0u; trial < 500u; ++trial) {
        const uint32_t n_gw = static_cast<uint32_t>(next_u64() % 24u);
        const uint32_t n_ex = static_cast<uint32_t>(next_u64() % 48u);
        std::vector<BdaSpanEntry> gw, ex;
        gw.reserve(n_gw);
        ex.reserve(n_ex);
        for (uint32_t i = 0u; i < n_gw; ++i) {
            const uint64_t gva = 0x100000ull + ((next_u64() % 64u) << 8);
            const uint64_t len = (1ull + (next_u64() % 12u)) << 8;
            const uint64_t bda = (next_u64() & 1u) ? (0x80000000ull + gva)
                                                   : (0x90000000ull + ((next_u64() % 16u) << 16));
            gw.push_back({gva, gva + len, bda, 2u});
        }
        for (uint32_t i = 0u; i < n_ex; ++i) {
            const uint64_t gva = 0x100000ull + ((next_u64() % 64u) << 8);
            const uint64_t len = (1ull + (next_u64() % 16u)) << 8;
            const uint8_t prio = static_cast<uint8_t>(next_u64() & 1u);
            const uint64_t bda = (next_u64() & 1u) ? (0x40000000ull + gva)
                                                   : (0x50000000ull + ((next_u64() % 16u) << 16));
            ex.push_back({gva, gva + len, bda, prio});
        }
        const size_t cap = (trial % 5u == 0u) ? static_cast<size_t>(1u + (next_u64() % 12u)) : 4096u;
        verify_case("random_trial", std::move(gw), std::move(ex), cap);
    }
    std::printf("[PASS] TestOverlayPriorityBdaBaseMatchesFullMerge (503 cases)\n");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--sparse-compile-test") == 0) {
        TestSparseReadsAndCompilePolicy();
        return g_failures ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--framegen-vk-self-test") == 0)
        return replay::RunFrameGenVkSelfTest(false);
    TestCompilerContract();
    TestSpirvCacheDeterminismAndEnvProbes();
    TestHleDrawParamsAndPackHalfRegressions();
    TestMegaBuild5PkgB();
    TestOracle15GpuAndShaderRegressions();
    TestNativeSpirvControlFlowAndPhi();
    TestNativeHwFtzAndV2F16();
    TestWaveA1NativeFixes();
    TestMeasureShaderProgramBytesPaged();
    TestShaderGvaSpanInvalidation();
    TestLazyGpuOnlyReadbackEligibility();
    TestWarmupProbeWritePolicy();
    {
        uint64_t bloom[gpu::ParallelRecorder::kRecGwBloomWords]{};
        uint64_t addrs[4096];
        uint64_t x = 0x123456789ABCDEF0ull;
        for (size_t i = 0; i < 4096; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            const uint64_t gva = (i < 16u) ? (0x100000ull + static_cast<uint64_t>(i) * 0x10000ull)
                                           : (0x10000000ull + (x & 0x7FFFF0000ull));
            addrs[i] = gva;
            gpu::ParallelRecorder::GwBloomInsert(bloom, gva);
        }
        size_t misses = 0;
        for (size_t i = 0; i < 4096; ++i) {
            if (!gpu::ParallelRecorder::GwBloomMayContain(bloom, addrs[i])) ++misses;
        }
        CHECK(misses == 0, "GwBloomMayContain had %zu false negatives across 4096 64KiB pages", misses);
        size_t fp = 0;
        for (size_t i = 0; i < 4096; ++i) {
            const uint64_t probe = 0xF00000000ull + static_cast<uint64_t>(i) * 0x10000ull;
            if (gpu::ParallelRecorder::GwBloomMayContain(bloom, probe)) ++fp;
        }
        CHECK(gpu::ParallelRecorder::kRecGwBloomWords == 1024u && fp < 4096u,
              "GwBloom 64k-bit filter unexpected saturation (words=%zu fp=%zu)",
              gpu::ParallelRecorder::kRecGwBloomWords, fp);
        std::printf("PASS: GwBloomFilter (64k-bit, 0 FN, %zu/4096 FP)\n", fp);
    }
    TestWave9Regressions();
    TestWave10Regressions();
    TestTruthfulSyncClassifier();
    TestAdaptiveFrameGen();
    TestFrameStatsCollector();
    TestColdCacheInvariants();
    TestWave4And5PerformanceInvariants();
    TestPendingRecords();
    TestShaderPrewarm();
    TestStorageSpan();
    TestMeshBudget();
    TestBatch07Invariants();
    TestPackRtBlendAndTexelBufferTic();
    TestTextureBufferTrackCachedAndIsInteger();
    TestDynamicBindlessCbufArray();
    TestBindlessDemand();
    TestBindlessCbufTableAndGpuBindlessHeap();
    TestBareComputeSsbosAndDescriptorArrays();
    TestPhase3MemoryInvariants();
    TestGmmuTable();
    TestGeometryPlan();
    TestMme64JitParity();
    for (uint32_t n = 0; n < 66; ++n) {
        uint32_t source[68]{}, previous[68]{};
        for (uint32_t bit = 0; bit < 8; ++bit) {
            std::vector<uint32_t> expected, actual;
            for (uint32_t i = bit; i < n; i += 8) {
                source[i + 1] = 1;
                expected.push_back(i);
            }
            gpu::ForEachChangedWord(source + 1, previous + 1, n, [&](uint32_t i) {
                actual.push_back(i);
                previous[i + 1] = source[i + 1];
            });
            CHECK(expected == actual, "word diff n=%u bit=%u", n, bit);
        }
    }
    // Verify SsboReadWatcher tracks compact linear-RT watched ranges (ssbo_idx == UINT32_MAX)
    // across age 0 (same-frame), age 1 (prev-frame), and age >= 2 (async ring) cleanly.
    {
        gpu::SsboReadWatcher watcher;
        const uint64_t lin_gva = 0x137f177f80ull;
        const uint64_t lin_cpu = 0x20100000ull;
        gpu::SsboReadWatcher::WatchedRange wr{lin_cpu, lin_cpu + 128ull, lin_gva, UINT32_MAX, 100u, 0u, 0u};
        watcher.Publish(&wr, 1u, false, 100u);
        bool sf_recent = true;
        CHECK(watcher.GetTierAndRecent(lin_gva, 100u, 60u, &sf_recent) == 0u && !sf_recent,
              "unobserved linear RT must not trigger same-frame stall");
        // Age 2 read -> async ring only (no same-frame stall)
        watcher.Publish(&wr, 1u, false, 102u);
        watcher.OnGuestRead(lin_cpu + 16ull);
        CHECK(watcher.GetTierAndRecent(lin_gva, 102u, 60u, &sf_recent) == gpu::SsboReadWatcher::kTierAsyncRing &&
                  !sf_recent,
              "age>=2 linear RT read must classify as kTierAsyncRing");
        // Age 1 read -> prev-frame tier (no same-frame stall)
        wr.write_frame = 102u;
        watcher.Publish(&wr, 1u, false, 103u);
        watcher.OnGuestRead(lin_cpu + 64ull);
        CHECK((watcher.GetTierAndRecent(lin_gva, 103u, 60u, &sf_recent) & gpu::SsboReadWatcher::kTierPrevFrame) != 0u &&
                  !sf_recent,
              "age==1 linear RT read must classify as kTierPrevFrame");
        // Age 0 read -> same-frame strict stall
        wr.write_frame = 104u;
        watcher.Publish(&wr, 1u, false, 104u);
        watcher.OnGuestRead(lin_cpu + 8ull);
        CHECK((watcher.GetTierAndRecent(lin_gva, 104u, 60u, &sf_recent) & gpu::SsboReadWatcher::kTierSameFrame) != 0u &&
                  sf_recent,
              "age==0 linear RT read must classify as kTierSameFrame");
    }
    // Verify persistent shader compile-failure telemetry (dedup, >16 retention, reset).
    {
        gpu::DebugControlState dbg{};
        const uint32_t wg[3]{64u, 1u, 1u};
        for (uint32_t i = 0; i < 20u; ++i) {
            dbg.RecordCompileFail(0u, 0x100000ull + i * 0x100ull, 0ull, wg, "unsupported_hmma_f32");
        }
        // Duplicate hits increment hit count without inflating unique count.
        dbg.RecordCompileFail(0u, 0x100000ull, 0ull, wg, "unsupported_hmma_f32");
        dbg.RecordCompileFail(1u, 0x200000ull, 0x200400ull, nullptr, "gfx_pair_fail");
        dbg.RecordCompileFail(2u, 0x300000ull, 0x300400ull, nullptr, "mesh_fail");
        CHECK(dbg.compile_fail_cs_unique == 20u, "expected 20 unique cs fails, got %u", dbg.compile_fail_cs_unique);
        CHECK(dbg.compile_fail_cs_hits == 21u, "expected 21 cs fail hits, got %u", dbg.compile_fail_cs_hits);
        CHECK(dbg.compile_fail_gfx_unique == 2u, "expected 2 unique gfx/mesh fails, got %u", dbg.compile_fail_gfx_unique);
        CHECK(dbg.compile_fail_count == 22u, "expected 22 stored fail entries, got %u", dbg.compile_fail_count);
        const std::string txt = dbg.FormatCompileFails();
        CHECK(txt.find("cs_unique=20 cs_hits=21") != std::string::npos, "missing cs counts in FormatCompileFails");
        CHECK(txt.find("unsupported_hmma_f32") != std::string::npos, "missing reason in FormatCompileFails");
        CHECK(txt.find("MESH va=0x300000") != std::string::npos, "missing MESH row in FormatCompileFails");
        dbg.ResetCompileFails();
        CHECK(dbg.compile_fail_count == 0u && dbg.compile_fail_cs_unique == 0u && dbg.compile_fail_gfx_unique == 0u,
              "ResetCompileFails must clear all counters");
    }
    // Verify 2D GOB-column subrect swizzle/unswizzle (dd=1, dz=0, dbd=1) matches SwizzleSubrect bit-for-bit.
    {
        for (bool maxwell : {false, true}) {
            for (uint32_t bpp : {1u, 2u, 4u, 8u, 16u}) {
                const uint32_t dw = 192u, dh = 96u, bh = 4u;
                const uint32_t dx = 13u, dy = 11u, cw = 87u, ch = 53u;
                const size_t dst_sz = gpu::BlockLinearSize(dw, dh, bpp, bh);
                const uint32_t spitch = cw * bpp + 17u;
                const size_t src_sz = static_cast<size_t>(ch) * spitch;
                std::vector<uint8_t> base(dst_sz), ref_dst(dst_sz), col_dst(dst_sz), src(src_sz);
                for (size_t i = 0; i < dst_sz; ++i) base[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
                for (size_t i = 0; i < src_sz; ++i) src[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
                ref_dst = base;
                col_dst = base;
                gpu::SwizzleSubrect(ref_dst.data(), dst_sz, src.data(), src_sz,
                                    bpp, dw, dh, dx, dy, cw, ch, bh, spitch, maxwell);
                struct VecIo {
                    std::vector<uint8_t>* buf;
                    static void Read(size_t off, uint8_t* out, size_t n, void* u) {
                        auto* v = static_cast<VecIo*>(u)->buf;
                        std::memcpy(out, v->data() + off, n);
                    }
                    static void Write(size_t off, const uint8_t* in, size_t n, void* u) {
                        auto* v = static_cast<VecIo*>(u)->buf;
                        std::memcpy(v->data() + off, in, n);
                    }
                } io{&col_dst};
                size_t min_off = 0, max_end = 0;
                gpu::SwizzleSubrect3DCols(dw, dh, 1u, bpp, dx, dy, 0u, cw, ch, bh, 1u,
                                          src.data(), src_sz, spitch,
                                          VecIo::Read, VecIo::Write, &io, maxwell, &min_off, &max_end);
                CHECK(ref_dst == col_dst, "2D SwizzleSubrect3DCols mismatch (bpp=%u maxwell=%d)", bpp, int(maxwell));
                CHECK(max_end > min_off && max_end <= dst_sz, "2D SwizzleSubrect3DCols bounds invalid");
                std::vector<uint8_t> ref_un(src_sz, 0xA5u), col_un(src_sz, 0xA5u);
                gpu::UnswizzleSubrect(ref_un.data(), src_sz, ref_dst.data(), dst_sz,
                                      bpp, dw, dh, dx, dy, cw, ch, bh, spitch, maxwell);
                gpu::UnswizzleSubrect3DCols(col_un.data(), src_sz, spitch,
                                            dw, dh, 1u, bpp, dx, dy, 0u, cw, ch, bh, 1u,
                                            VecIo::Read, &io, maxwell);
                CHECK(ref_un == col_un, "2D UnswizzleSubrect3DCols mismatch (bpp=%u maxwell=%d)", bpp, int(maxwell));
            }
        }
    }
    TestTegraSwizzle();
    TestImageRegistryAndGob();
    TestFreeListAllocatorTopDown();
    TestUnifiedMemoryAndGovernor();
    TestMframeRoundTrip();
    TestGeometryPackPreservesPatchVariables();
    TestSpirvBuilderValidation();
    TestNupArchiveAndRomFs();
    TestPhase2ShaderRecompilerPorts();
    TestPhase2NupVdecAndNativeOrder();
    TestConfigQuitHotkey();
    // Regression: Maxwell SM53 LDG encoding 7 (U128) is 4 x 32-bit words, never 8 (stack smash).
    {
        // Control word skipped every 3 instructions (indices 0, 4, 8...).
        const uint64_t prog[8] = {
            0ull, // sched
            // LDC.64 R0, c[0][0x0] (bank=0, off=0, mode=0, size=5, guard=7, A=255, D=0)
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // LDG.U.128 R4, [R0] (size=7, guard=7, A=0, D=4)
            (0xEED7ull << 48) | (7ull << 16) | (0ull << 8) | 4ull,
            // (@P0) LDG.U.128 R8, [R0+0x10] (size=7, guard=0, disp=0x10, A=0, D=8)
            (0xEED7ull << 48) | (0x10ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            0ull, // sched
            // STG.E.128 [R0+0x20], R4 (size=6, guard=7, disp=0x20, A=0, D=4)
            (0xEEDEull << 48) | (0x20ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // (@P0) STG.E.128 [R0+0x30], R8 (size=6, guard=0, disp=0x30, A=0, D=8)
            (0xEEDEull << 48) | (0x30ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            // EXIT (guard=7, flow=15)
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100000ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 LDG.U.128 (size=7) compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 LDG.U.128 SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: Maxwell SM53 BRX indexed branch with PBK/BRK arms and 32-byte AlignPc53.
    {
        const auto rel24 = [](int32_t off) -> uint64_t {
            return (uint64_t(uint32_t(off)) & 0xFFFFFFull) << 20;
        };
        const uint64_t prog[15] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 LDG.U.32 R2, [R0]
            (0xEED4ull << 48) | (7ull << 16) | (0ull << 8) | 2ull,
            // 0x18 PBK -> 0x68 (rel = +0x48)
            (0xE2A0ull << 48) | rel24(0x48) | (7ull << 16) | 15ull,
            0ull, // 0x20 sched
            // 0x28 BRX R2, -0x30 (base_pc = 0x00)
            (0xE250ull << 48) | rel24(-0x30) | (7ull << 16) | (2ull << 8) | 15ull,
            // 0x30 MOV_imm R4, 1
            (0x3898ull << 48) | (1ull << 20) | (7ull << 16) | 4ull,
            // 0x38 BRK
            (0xE340ull << 48) | (7ull << 16) | 15ull,
            0ull, // 0x40 sched (arm 1 aligns 0x40 -> 0x48)
            // 0x48 MOV_imm R4, 2
            (0x3898ull << 48) | (2ull << 20) | (7ull << 16) | 4ull,
            // 0x50 BRK
            (0xE340ull << 48) | (7ull << 16) | 15ull,
            // 0x58 MOV_imm R4, 3
            (0x3898ull << 48) | (3ull << 20) | (7ull << 16) | 4ull,
            0ull, // 0x60 sched
            // 0x68 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x70 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100100ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 BRX compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 BRX SPIR-V invalid: %s", err.c_str());
            bool has_switch = false;
            for (size_t i = 5; i < out.spirv.size();) {
                const uint32_t wc = out.spirv[i] >> 16;
                const uint32_t op = out.spirv[i] & 0xFFFFu;
                if (op == 251u) { has_switch = true; break; }
                i += wc ? wc : 1u;
            }
            CHECK(has_switch, "Maxwell SM53 BRX must emit OpSwitch");
        }
    }
    // Regression: Maxwell SM53 VMNMX (min/max/acc with 32-bit word & 16-bit immediate operands).
    {
        const uint64_t prog[8] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 LDG.U.32 R2, [R0]
            (0xEED4ull << 48) | (7ull << 16) | (0ull << 8) | 2ull,
            // 0x18 VMNMX.U32.MAX R3, R2, 0x60, RZ (real encoding shape 0x3b34...)
            0x3b34006060370203ull,
            0ull, // 0x20 sched
            // 0x28 VMNMX.S32.MIN R4, R3, R2, R3 (reg b, signed, max then min)
            (0x3800000000070304ull) | (1ull << 56) | (1ull << 54) | (5ull << 51) | (1ull << 50) | (1ull << 49) | (3ull << 39) | (3ull << 37) | (3ull << 29) | (2ull << 20),
            // 0x30 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x38 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100200ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 VMNMX compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err), "Maxwell SM53 VMNMX SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: Maxwell SM53 predicated LDL/STS.U8, SULD, and SUATOM OpPhi predecessor tracking.
    {
        // P0 = (R0 == 0) via ISETP.EQ.AND P0, PT, R0, 0, PT
        const uint64_t isetp_eq_p0 = (0x3B66ull << 48) | (2ull << 49) | (7ull << 39) | (7ull << 16) | (0ull << 8) | (0ull << 3) | 7ull;
        const uint64_t prog[12] = {
            0ull, // 0x00 sched
            // 0x08 LDC.64 R0, c[0][0x0]
            (0xEF95ull << 48) | (7ull << 16) | (255ull << 8) | 0ull,
            // 0x10 ISETP.EQ.U32.AND P0, PT, R0, 0, PT
            isetp_eq_p0,
            // 0x18 @P0 LDL.U32 R2, [R0]
            (0xEF44ull << 48) | (0ull << 16) | (0ull << 8) | 2ull,
            0ull, // 0x20 sched
            // 0x28 @P0 STS.U8 [R0], R2 (triggers nested atomic compare-exchange loop inside take)
            (0xEF58ull << 48) | (0ull << 16) | (0ull << 8) | 2ull,
            // 0x30 @P0 SULD.D.2D.U32.B R4, [R0], c[2][0] (is_bound=1, is_typed=1, dim=3, sz=4)
            (0xEB18ull << 48) | (3ull << 33) | (4ull << 20) | (0ull << 16) | (0ull << 8) | 4ull,
            // 0x38 @P0 SUATOM.D.2D.IADD.U32 R8, [R0], R2, c[2][0] (is_bound=!bit54, op=0, dim=3, sz=0)
            (0xEA00ull << 48) | (3ull << 33) | (2ull << 20) | (0ull << 16) | (0ull << 8) | 8ull,
            0ull, // 0x40 sched
            // 0x48 STG.E.32 [R0+0x4], R4
            (0xEEDCull << 48) | (4ull << 20) | (7ull << 16) | (0ull << 8) | 4ull,
            // 0x50 STG.E.32 [R0+0x8], R8
            (0xEEDCull << 48) | (8ull << 20) | (7ull << 16) | (0ull << 8) | 8ull,
            // 0x58 EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100300ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 predicated LDL/STS/SULD/SUATOM compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err),
                  "Maxwell SM53 predicated LDL/STS/SULD/SUATOM SPIR-V invalid: %s", err.c_str());
        }
    }
    // Regression: ReadGuestBytesSpan / ZeroGaps across non-contiguous 64 KiB spans & PROT_NONE guard page.
    {
        constexpr size_t kSpan = 65536u;
        constexpr size_t kFakeBaseOff = 0x100000u;
        // Map 4 x 64 KiB: [0]=spanA, [1]=PROT_NONE gap, [2]=spanB, [3]=PROT_NONE guard.
        void* raw = mmap(nullptr, kSpan * 4u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED, "mmap failed for guest_span_read test");
        if (raw != MAP_FAILED) {
            auto* mem = static_cast<uint8_t*>(raw);
            CHECK(mprotect(mem + kSpan * 1u, kSpan, PROT_NONE) == 0, "mprotect gap failed");
            CHECK(mprotect(mem + kSpan * 3u, kSpan, PROT_NONE) == 0, "mprotect guard failed");
            for (size_t i = 0; i < 16u; ++i) {
                mem[kSpan - 16u + i] = static_cast<uint8_t>(0xA0u + i);
                mem[kSpan * 2u + i] = static_cast<uint8_t>(0xB0u + i);
            }
            const uint8_t* fake_fastmem = mem - kFakeBaseOff;
            // Virtual range [0x200000, 0x220000) maps page0->spanA, page1->spanB; page2 unmapped.
            auto tr_noncontig = [&](uint64_t gva, uint64_t* cg) -> uint64_t {
                if (gva >= 0x200000ull && gva < 0x210000ull) {
                    if (cg) *cg = 0x210000ull - gva;
                    return kFakeBaseOff + (gva - 0x200000ull);
                }
                if (gva >= 0x210000ull && gva < 0x220000ull) {
                    if (cg) *cg = 0x220000ull - gva;
                    return kFakeBaseOff + kSpan * 2u + (gva - 0x210000ull);
                }
                if (cg) *cg = 0ull;
                return 0ull;
            };
            uint8_t buf[32]{};
            CHECK(gpu::ReadGuestBytesSpan(fake_fastmem, 0x20FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpan failed across valid non-contiguous 64 KiB spans");
            bool match = true;
            for (size_t i = 0; i < 16u; ++i) {
                if (buf[i] != static_cast<uint8_t>(0xA0u + i) || buf[16u + i] != static_cast<uint8_t>(0xB0u + i)) {
                    match = false;
                }
            }
            CHECK(match, "ReadGuestBytesSpan copied wrong bytes across 64 KiB boundary");
            // Straddling into unmapped tail at 0x220000 must fail cleanly without SIGSEGV.
            std::memset(buf, 0xCC, sizeof(buf));
            CHECK(!gpu::ReadGuestBytesSpan(fake_fastmem, 0x21FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpan must reject unmapped tail across 64 KiB boundary");
            // ReadGuestBytesSpanZeroGaps copies valid prefix and zeroes unmapped tail safely.
            CHECK(gpu::ReadGuestBytesSpanZeroGaps(fake_fastmem, 0x21FFF0ull, buf, 32u, tr_noncontig),
                  "ReadGuestBytesSpanZeroGaps should report mapped prefix");
            bool zero_ok = true;
            for (size_t i = 16u; i < 32u; ++i) {
                if (buf[i] != 0u) zero_ok = false;
            }
            CHECK(zero_ok, "ReadGuestBytesSpanZeroGaps did not zero unmapped tail");
            // Direct PROT_NONE guard boundary with truncated contig must stay within contig.
            auto tr_guard = [&](uint64_t gva, uint64_t* cg) -> uint64_t {
                if (gva >= 0x300000ull && gva < 0x310000ull) {
                    if (cg) *cg = 0x310000ull - gva;
                    return kFakeBaseOff + kSpan * 2u + (gva - 0x300000ull);
                }
                if (cg) *cg = 0ull;
                return 0ull;
            };
            CHECK(!gpu::ReadGuestBytesSpan(fake_fastmem, 0x30FFF8ull, buf, 32u, tr_guard),
                  "ReadGuestBytesSpan must stop at PROT_NONE guard page");
            CHECK(munmap(raw, kSpan * 4u) == 0, "munmap failed");
        }
    }
    // Regression: Maxwell SM53 EXIT with FlowTest::FCSM_TR (28) must evaluate false
    // so an observable store between EXIT.FCSM_TR and EXIT remains reachable & emitted.
    {
        constexpr uint32_t kMarker = 0x12345678u;
        const uint64_t prog[6] = {
            0ull, // 0x00 sched
            // 0x08 @PT EXIT.FCSM_TR (FlowTest=28 in bits 0..4, guard=PT=7 in bits 16..19)
            (0xE300ull << 48) | (7ull << 16) | 28ull,
            // 0x10 @PT MOV32I R0, 0x12345678
            (0x0100ull << 48) | (uint64_t{kMarker} << 20) | (7ull << 16) | 0ull,
            // 0x18 @PT STS.U32 [RZ+0], R0 (observable Workgroup store before unconditional EXIT)
            (0xEF5Cull << 48) | (0ull << 20) | (7ull << 16) | (255ull << 8) | 0ull,
            0ull, // 0x20 sched
            // 0x28 @PT EXIT
            (0xE300ull << 48) | (7ull << 16) | 15ull,
        };
        std::vector<uint8_t> bytes(sizeof(prog));
        std::memcpy(bytes.data(), prog, sizeof(prog));
        shader::ShaderEnvContext env{};
        env.is_maxwell_sass = true;
        env.workgroup_size[0] = 32u;
        env.shared_mem_size = 16u;
        const shader::ProgramView view{bytes.data(), bytes.size(), 0x100400ull,
                                       shader::ProgramIsa::Maxwell, shader::ProgramStage::Compute};
        const auto out = shader::CompileComputeWith({view, {}, &env}, shader::CompilerBackend::Native);
        CHECK(out.ok, "Maxwell SM53 EXIT.FCSM_TR compile failed: %s", out.error);
        if (out.ok) {
            std::string err;
            CHECK(ValidateSpirv(out.spirv, &err),
                  "Maxwell SM53 EXIT.FCSM_TR SPIR-V invalid: %s", err.c_str());
            // Parse SPIR-V instructions to prove EXIT.FCSM_TR never branches on true and the
            // observable marker store executes in a reachable block.
            const auto& spv = out.spirv;
            uint32_t const_true_id = 0u, const_false_id = 0u, marker_id = 0u;
            bool saw_store_marker = false;
            bool saw_true_branch_return = false;
            uint32_t true_target = 0u, cur_label = 0u;
            for (size_t i = 5u; i < spv.size(); ) {
                const uint32_t w0 = spv[i];
                const uint32_t op = w0 & 0xFFFFu;
                const uint32_t wc = w0 >> 16;
                if (wc == 0u || i + wc > spv.size()) break;
                if (op == 41u && wc >= 3u) const_true_id = spv[i + 2u];      // OpConstantTrue
                else if (op == 42u && wc >= 3u) const_false_id = spv[i + 2u]; // OpConstantFalse
                else if (op == 43u && wc >= 4u && spv[i + 3u] == kMarker) marker_id = spv[i + 2u]; // OpConstant
                else if (op == 248u && wc >= 2u) cur_label = spv[i + 1u];     // OpLabel
                else if (op == 250u && wc >= 4u && const_true_id != 0u && spv[i + 1u] == const_true_id) {
                    true_target = spv[i + 2u]; // OpBranchConditional true_id
                } else if (op == 253u && true_target != 0u && cur_label == true_target) {
                    saw_true_branch_return = true; // OpReturn directly inside a true-guarded exit branch
                } else if (op == 62u && wc >= 3u && marker_id != 0u && spv[i + 2u] == marker_id) {
                    saw_store_marker = true; // OpStore ptr, kMarker
                }
                i += wc;
            }
            CHECK(!saw_true_branch_return,
                  "Maxwell SM53 EXIT.FCSM_TR unexpectedly branched to OpReturn on OpConstantTrue");
            CHECK(marker_id != 0u && saw_store_marker,
                  "Maxwell SM53 EXIT.FCSM_TR eliminated or dropped observable marker store (id=%u stored=%d)",
                  marker_id, saw_store_marker ? 1 : 0);
            (void)const_false_id;
        }
    }
    TestCancelPrefixHandshake();
    TestRetiringSkipsParseBusyWait();
    TestComputeIndexedVbBytesFastPath();
    TestDeferredGwGrowthChainingAndAbsorb();
    TestOverlayPriorityBdaBaseMatchesFullMerge();
    g_failures += static_cast<int>(RunA64JitTests());
    TestTranslationPlan();
    if (argc >= 2) {
        TestMframeShaderSweep(argv[1]);
    }
    if (g_failures == 0) {
        std::printf("\nALL HOST TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nHOST TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}

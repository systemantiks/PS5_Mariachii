// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


// Native Linux Single-Frame Vulkan Replay Tool (`mariachii-replay`)
#include "replay_internal.h"

using namespace mariachii::replay_detail;

int main(int argc, char** argv) {
    // Match the console sparse SSBO address space unless explicitly overridden.
    if (!std::getenv("MARIACHII_SSBO_POOL_MIB")) {
        setenv("MARIACHII_SSBO_POOL_MIB", "1024", 0);
    }
    const char* mframe_path = nullptr;
    uint64_t gpu_dm_mib = 0;
    const char* out_png = "/tmp/mariachii_replay.png";
    bool pass_dump = false;
    bool sw_llvmpipe = false;
    bool subgroup_hmma = false;

    bool expect_nonblack = false;
    bool expect_stable = false;
    bool compare_targets = false;
    bool mesh_reserve = false;
    gpu::ParallelRecorder::DepthWindow depth_window;
    bool expect_complete = false;
    bool expect_reference = false, coverage = false, compare_passes = false, restored = false, profile = false;
    const char* ref_out = nullptr;
    const char* diff_out = nullptr;
    const char* manifest = nullptr;
    const char* dump_pass_dir = nullptr;
    int repeat = 1;
    int repeat_live = 0;
    double repeat_live_max_mae = 2.5;
    bool repeat_live_mae_set = false;
    bool torture_aliasing = false;
    bool from_stage1 = false;
    bool no_history = false;
    bool inspect_history = false;
    bool verify_resources = false;
    bool force_seq = false;
    int32_t pass_draws_idx = -1;
    int32_t inspect_pass_idx = -1;
    int32_t inspect_cs_idx = -1;
    uint64_t inspect_fs_va = 0;
    bool inspect_frame = false;
    std::vector<uint64_t> reject_vas;
    uint32_t serial_ns_limit = 0;
    bool vk_self_test = false, history_self_test = false, cpu_dirty_tex_self_test = false, cubemap_copy_self_test = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) {
            return RunStage1SelfTest();
        } else if (std::strcmp(argv[i], "--vk-self-test") == 0) {
            vk_self_test = true;
        } else if (std::strcmp(argv[i], "--serial-resolve-limit-ns") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, serial_ns_limit);
            if (result.ec != std::errc{} || result.ptr != end || !serial_ns_limit) return 2;
        } else if (std::strcmp(argv[i], "--history-self-test") == 0) {
            history_self_test = true;
        } else if (std::strcmp(argv[i], "--cpu-dirty-tex-self-test") == 0) {
            cpu_dirty_tex_self_test = true;
        } else if (std::strcmp(argv[i], "--cubemap-copy-self-test") == 0) {
            cubemap_copy_self_test = true;
        } else if (std::strcmp(argv[i], "--fence-self-test") == 0) {
            return TestFenceResults();
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_png = argv[++i];
        } else if (std::strcmp(argv[i], "--pass-dump") == 0) {
            pass_dump = true;
        } else if (std::strcmp(argv[i], "--pass-draws") == 0 && i + 1 < argc) {
            pass_draws_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect") == 0) {
            inspect_frame = true;
        } else if (std::strcmp(argv[i], "--inspect-pass") == 0 && i + 1 < argc) {
            inspect_pass_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect-cs") == 0 && i + 1 < argc) {
            inspect_cs_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect-fs") == 0 && i + 1 < argc) {
            inspect_fs_va = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strcmp(argv[i], "--reject") == 0 && i + 1 < argc) {
            reject_vas.push_back(std::strtoull(argv[++i], nullptr, 16));
        } else if (std::strcmp(argv[i], "--profile") == 0) {
            profile = true;
        } else if (std::strcmp(argv[i], "--subgroup-hmma") == 0) {
            subgroup_hmma = true;
        } else if (std::strcmp(argv[i], "--sw") == 0) {
            sw_llvmpipe = true;
        } else if (std::strcmp(argv[i], "--expect-nonblack") == 0) {
            expect_nonblack = true;
        } else if (std::strcmp(argv[i], "--expect-stable") == 0) {
            expect_stable = true;
        } else if (std::strcmp(argv[i], "--compare-targets") == 0) {
            compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--gpu-dm-mib") == 0 && i + 1 < argc) {
            char* end = nullptr;
            gpu_dm_mib = std::strtoull(argv[++i], &end, 10);
            if (!end || *end || gpu_dm_mib < 256 || gpu_dm_mib > 16384) {
                std::fprintf(stderr, "replay: --gpu-dm-mib expects 256..16384 MiB\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--mesh-reserve") == 0) {
            mesh_reserve = compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--depth-window") == 0 || std::strcmp(argv[i], "--color-window") == 0) {
            if (depth_window.count) return 1;
            depth_window.color = std::strcmp(argv[i], "--color-window") == 0;
            for (auto* field : {&depth_window.pass, &depth_window.first, &depth_window.step, &depth_window.count}) {
                if (++i >= argc) return 1;
                const char* end = argv[i] + std::strlen(argv[i]);
                const auto parsed = std::from_chars(argv[i], end, *field);
                if (parsed.ec != std::errc{} || parsed.ptr != end) return 1;
            }
            if (!depth_window.first || !depth_window.step || !depth_window.count || depth_window.count > 32) return 1;
            compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--expect-complete") == 0) {
            expect_complete = true;
        } else if (std::strcmp(argv[i], "--coverage") == 0) {
            coverage = true;
        } else if (std::strcmp(argv[i], "--restored") == 0) {
            restored = true;
        } else if (std::strcmp(argv[i], "--expect-reference") == 0) {
            expect_reference = true;
        } else if (std::strcmp(argv[i], "--pass-compare") == 0) {
            compare_passes = true;
        } else if (std::strcmp(argv[i], "--reference-out") == 0 && i + 1 < argc) {
            ref_out = argv[++i];
        } else if (std::strcmp(argv[i], "--diff-out") == 0 && i + 1 < argc) {
            diff_out = argv[++i];
        } else if (std::strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) {
            manifest = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-pass-dir") == 0 && i + 1 < argc) {
            dump_pass_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long n = std::strtol(argv[++i], &end, 10);
            if (*end || n < 1 || n > 1000) return 2;
            repeat = static_cast<int>(n);
        } else if (std::strcmp(argv[i], "--repeat-live") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long n = std::strtol(argv[++i], &end, 10);
            if (*end || n < 2 || n > 100) return 2;
            repeat_live = static_cast<int>(n);
        } else if (std::strcmp(argv[i], "--repeat-live-max-mae") == 0 && i + 1 < argc) {
            char* end = nullptr;
            repeat_live_max_mae = std::strtod(argv[++i], &end);
            if (*end || repeat_live_max_mae < 0.0) return 2;
            repeat_live_mae_set = true;
        } else if (std::strcmp(argv[i], "--torture-aliasing") == 0) {
            torture_aliasing = true;
        } else if (std::strcmp(argv[i], "--from-stage1") == 0) {
            from_stage1 = true;
        } else if (std::strcmp(argv[i], "--no-history") == 0) {
            no_history = true;
        } else if (std::strcmp(argv[i], "--inspect-history") == 0) {
            inspect_history = true;
        } else if (std::strcmp(argv[i], "--verify-state-resources") == 0) {
            verify_resources = true;
        } else if (std::strcmp(argv[i], "--seq") == 0) {
            force_seq = true;
        } else if (std::strcmp(argv[i], "--hot") == 0 && i + 1 < argc) {
            // Same keys and limits as the live hot_set command.
            const char* kv = argv[++i];
            const char* eq = std::strchr(kv, '=');
            std::string err = "expected key=value";
            auto& cfg = hot::GlobalHotConfig();
            if (!eq || !cfg.StageTransaction({{std::string(kv, eq), std::string(eq + 1)}}, &err)) {
                std::fprintf(stderr, "replay: invalid --hot %s (%s)\n", kv, err.c_str());
                return 2;
            }
            (void)cfg.CommitAtFrameBoundary(0ull);
        } else if (argv[i][0] != '-' && !mframe_path) {
            mframe_path = argv[i];
        } else {
            std::fprintf(stderr, "replay: invalid argument %s\n", argv[i]);
            return 2;
        }
    }
    if (serial_ns_limit && (!vk_self_test || cpu_dirty_tex_self_test || history_self_test)) return 2;
    if (cpu_dirty_tex_self_test) return replay::RunCpuDirtyTexSelfTest(sw_llvmpipe);
    if (cubemap_copy_self_test) return replay::RunCubemapCopySelfTest(sw_llvmpipe);
    if (history_self_test) return replay::RunHistorySelfTest(sw_llvmpipe, ApplySequenceInputs);
    if (vk_self_test) {
        return RunVkMultiFrameSelfTest(sw_llvmpipe, serial_ns_limit);
    }
    restored |= expect_stable || expect_reference;
    if (repeat_live >= 2) {
        repeat = std::max(repeat, repeat_live);
        restored = false;
    }
    if (!mframe_path || (expect_stable && repeat < 2) ||
        (coverage && (expect_stable || expect_reference || expect_nonblack || compare_passes || diff_out))) {
        std::fprintf(stderr, "Usage: %s <capture.mframe|capture.mseq> [--out out.png] [--repeat N] [--repeat-live N] [--torture-aliasing] [--from-stage1] [--seq] [--hot key=value] [--expect-stable] [--compare-targets] [--depth-window pass first step count] [--mesh-reserve] [--gpu-dm-mib MiB] [--expect-complete] [--expect-nonblack] [--coverage] [--manifest file] [--restored] [--expect-reference] [--reference-out file] [--diff-out file] [--pass-compare] [--pass-dump] [--profile] [--subgroup-hmma] [--sw] | --self-test | --vk-self-test [--sw] [--serial-resolve-limit-ns N]\n", argv[0]);
        return 2;
    }
    if (sw_llvmpipe) {
        setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    }
    if (force_seq || gpu::IsMseqFile(mframe_path)) {
        if (torture_aliasing || (repeat > 1 && repeat != repeat_live)) {
            std::fprintf(stderr, "replay: sequence supports --repeat-live, not --repeat or --torture-aliasing\n");
            return 2;
        }
        const double limit = expect_stable ? 0.05 : (repeat_live_mae_set ? repeat_live_max_mae : -1.0);
        return RunMseqReplay(mframe_path, out_png, pass_dump, expect_nonblack,
                             expect_reference, from_stage1, subgroup_hmma, profile, reject_vas, verify_resources,
                             static_cast<size_t>(std::max(1, repeat_live)), limit);
    }


    ReplayCliOpts opts{};
    opts.mframe_path = mframe_path;
    opts.gpu_dm_mib = gpu_dm_mib;
    opts.out_png = out_png;
    opts.pass_dump = pass_dump;
    opts.sw_llvmpipe = sw_llvmpipe;
    opts.subgroup_hmma = subgroup_hmma;
    opts.expect_nonblack = expect_nonblack;
    opts.expect_stable = expect_stable;
    opts.compare_targets = compare_targets;
    opts.mesh_reserve = mesh_reserve;
    opts.depth_window = depth_window;
    opts.expect_complete = expect_complete;
    opts.expect_reference = expect_reference;
    opts.coverage = coverage;
    opts.compare_passes = compare_passes;
    opts.restored = restored;
    opts.profile = profile;
    opts.ref_out = ref_out;
    opts.diff_out = diff_out;
    opts.manifest = manifest;
    opts.dump_pass_dir = dump_pass_dir;
    opts.repeat = repeat;
    opts.repeat_live = repeat_live;
    opts.repeat_live_max_mae = repeat_live_max_mae;
    opts.repeat_live_mae_set = repeat_live_mae_set;
    opts.torture_aliasing = torture_aliasing;
    opts.from_stage1 = from_stage1;
    opts.no_history = no_history;
    opts.inspect_history = inspect_history;
    opts.verify_resources = verify_resources;
    opts.force_seq = force_seq;
    opts.pass_draws_idx = pass_draws_idx;
    opts.inspect_pass_idx = inspect_pass_idx;
    opts.inspect_cs_idx = inspect_cs_idx;
    opts.inspect_fs_va = inspect_fs_va;
    opts.inspect_frame = inspect_frame;
    opts.reject_vas = std::move(reject_vas);
    opts.serial_ns_limit = serial_ns_limit;
    return RunSingleFrameReplay(opts);
}

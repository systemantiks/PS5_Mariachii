// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/deadline_sched.h"
#include "kernel/cpu_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "gpu/parallel_recorder.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/geometry_plan.h"
#include "platform/sigaltstack_guard.h"
#include "gpu/compile_order.h"
#include "platform/memory_account.h"
#include "shader/spirv_cache.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/heap.h>
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif

namespace mariachii::gpu {

void* ParallelRecorder::AsyncCompileWorkerEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* ctx = static_cast<AsyncWorkerCtx*>(arg);
    ctx->owner->AsyncCompileWorkerLoop(ctx->id);
    return nullptr;
}

void ParallelRecorder::AsyncCompileWorkerLoop(uint32_t worker_id) {
#ifndef MARIACHII_HOST_BUILD
    // Keep all Stage A workers strictly off CPU 5 (display) and off even guest CPUs {0,2,4,6,8,10}.
    // Priority dynamically promotes to kPrioUrgentPromoted (385) on sync/blocking compiles,
    // and stays at kPrioStageABg (610) for background compiles so guest cores (600) are never starved.
    const uint64_t aff = sched::kStageACpuMasks[worker_id % kMaxAsyncCompileThreads];
    int cur_prio = sched::g_deadline_budget.EffectiveStageAPrio(false);
    (void)scePthreadSetaffinity(pthread_self(), aff);
    (void)scePthreadSetprio(pthread_self(), cur_prio);
#else
    (void)worker_id;
#endif
    uint32_t compiled_since_trim = 0;
    bool was_throttled = false;
    auto worker_ir_scratch = shader::CreateWorkerIrScratch();
    for (;;) {
        AsyncCompileJob job{};
        bool from_sync = false;
        pthread_mutex_lock(&async_mtx_);
        for (;;) {
            if (async_stop_) break;
            const bool has_sync = !async_jobs_.empty();
            const bool has_bg = !async_bg_jobs_.empty();
            bool can_take = has_sync || has_bg;
#ifndef MARIACHII_HOST_BUILD
            if (can_take && worker_id > 0u) {
                uint64_t free_dm = 0, largest = 0;
                uint32_t max_active = 1u;
                if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) && largest >= (16ull << 20)) {
                    if (free_dm >= (512ull << 20)) max_active = has_sync ? kMaxAsyncCompileThreads : 4u;
                    else if (free_dm >= (384ull << 20)) max_active = has_sync ? kMaxAsyncCompileThreads : 3u;
                    else if (free_dm >= (256ull << 20)) max_active = has_sync ? 3u : 2u;
                    else if (free_dm >= (160ull << 20)) max_active = 2u;
                }
                if (async_active_compilers_ >= max_active) can_take = false;
            }
#endif
            if (can_take) {
                if (!has_sync && !async_waiting_all_ &&
                    sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled)) {
                    was_throttled = true;
                    pthread_mutex_unlock(&async_mtx_);
                    const timespec pause_ts{0, 1'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&async_mtx_);
                    continue;
                }
                was_throttled = false;
                from_sync = has_sync;
                break;
            }
            if (compiled_since_trim >= 4u) {
                compiled_since_trim = 0;
                pthread_mutex_unlock(&async_mtx_);
                shader::ReleaseWorkerIrScratchMemory(worker_ir_scratch.get());
#ifndef MARIACHII_HOST_BUILD
                (void)scePthreadSetprio(pthread_self(), 715);
                ps5_heap_trim();
                (void)scePthreadSetprio(pthread_self(), cur_prio);
#endif
                pthread_mutex_lock(&async_mtx_);
                continue;
            }
            pthread_cond_wait(&async_cv_, &async_mtx_);
        }
        if (async_stop_) {
            pthread_mutex_unlock(&async_mtx_);
            break;
        }
        if (from_sync) {
            job = std::move(async_jobs_.front());
            async_jobs_.pop_front();
        } else {
            job = std::move(async_bg_jobs_.front());
            async_bg_jobs_.pop_front();
        }
        ++async_active_compilers_;
        [[maybe_unused]] const bool urgent = from_sync || async_waiting_all_;
        pthread_mutex_unlock(&async_mtx_);
#ifndef MARIACHII_HOST_BUILD
        {
            const int want_prio = sched::g_deadline_budget.EffectiveStageAPrio(urgent);
            if (want_prio != cur_prio) {
                cur_prio = want_prio;
                (void)scePthreadSetprio(pthread_self(), cur_prio);
            }
        }
#endif
        ++compiled_since_trim;

        CompileQueuedPipeline(job, worker_ir_scratch.get());
    }
}

void ParallelRecorder::CompileQueuedPipeline(const AsyncCompileJob& job, shader::WorkerIrScratch* ir_scratch) {
            shader::ShaderEnvContext env_ctx{};
            env_ctx.fastmem_base = job.fastmem_base;
            env_ctx.translate_va = job.translate_va_ts;
            env_ctx.translate_user = job.user;
            env_ctx.tic_pool_ptr = job.tic_pool_ptr;
            env_ctx.tic_pool_gpu_va = job.tic_pool_gpu_va;
            env_ctx.depth_zero_to_one = ((job.draw_flags >> 10) & 1u) != 0;
            env_ctx.f2i_nan_indefinite = job.f2i_nan_indefinite;
            env_ctx.is_maxwell_sass = job.is_maxwell_sass;
            env_ctx.ir_scratch = ir_scratch;
            env_ctx.split_descriptor_sets = ((job.is_mesh || (job.gs_gpu_va == 0 && job.tcs_gpu_va == 0 && !job.has_xfb)) &&
                                             !job.is_maxwell_sass && ctx_ != nullptr &&
                                             ctx_->has_gpl_fast_link && ctx_->has_vk13_dyn_state &&
                                             ctx_->has_vertex_input_dynamic_state &&
                                             ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask &&
                                             ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage);
            env_ctx.y_negate = ((job.draw_flags >> 31) & 1u) != 0;
            env_ctx.viewport_scale_offset_enabled = job.vp_transform_enabled;
            env_ctx.abi.dynamic_vertex_input = ctx_ && ctx_->has_vertex_input_dynamic_state;
            env_ctx.abi.dynamic_blend = ctx_ && ctx_->has_eds3_color_blend_enable && ctx_->has_eds3_color_blend_equation;
            env_ctx.topology = job.topology;
            env_ctx.point_size = job.point_size;
            env_ctx.tess_params = job.tess_params;
            env_ctx.patch_vertices = job.patch_vertices;
            if (job.has_hle_draw_params) {
                env_ctx.has_hle_draw_params = true;
                env_ctx.hle_cb_bank = job.hle_cb_bank;
                env_ctx.hle_bv_off = job.hle_bv_off;
                env_ctx.hle_bi_off = job.hle_bi_off;
            }
            if (job.has_vtx_attribs) {
                env_ctx.has_vtx_attribs = true;
                std::memcpy(env_ctx.vtx_attrib_regs, job.vtx_attrib_regs, sizeof(env_ctx.vtx_attrib_regs));
            }
            if (job.has_xfb) {
                env_ctx.has_xfb = true;
                env_ctx.xfb_raster_discard = job.xfb_raster_discard;
                env_ctx.xfb_layout_hash = job.xfb_layout_hash;
                std::memcpy(env_ctx.xfb_stream, job.xfb_stream, sizeof(env_ctx.xfb_stream));
                std::memcpy(env_ctx.xfb_varying_count, job.xfb_varying_count, sizeof(env_ctx.xfb_varying_count));
                std::memcpy(env_ctx.xfb_stride, job.xfb_stride, sizeof(env_ctx.xfb_stride));
                std::memcpy(env_ctx.xfb_layout, job.xfb_layout, sizeof(env_ctx.xfb_layout));
            }
            const uint32_t st_lim = (job.tcs_gpu_va != 0ull) ? 5u : 3u;
            for (uint32_t st = 0; st < st_lim; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    if (job.cbuf_off[st][cb] != UINT32_MAX && job.cbuf_sz[st][cb] > 0u && job.cbuf_blob) {
                        env_ctx.cbuf_ptrs[st][cb] = job.cbuf_blob.get() + job.cbuf_off[st][cb];
                        env_ctx.cbuf_sizes[st][cb] = job.cbuf_sz[st][cb];
                    }
                }
            }
            if (job.is_maxwell_sass) {
                env_ctx.tex_cb_slot = (job.tex_cb_slot != 0u && job.tex_cb_slot < 18u) ? job.tex_cb_slot : 2u;
                env_ctx.has_tex_cb_slot = true;
            } else if (open_source_driver_) {
                env_ctx.is_proprietary_driver = false;
                if (env_ctx.cbuf_ptrs[0][17] != nullptr && job.tex_cb_slot != 2u) {
                    env_ctx.tex_cb_slot = job.tex_cb_slot;
                    env_ctx.has_tex_cb_slot = true;
                }
            }

            AsyncCompileResult res{};
            res.sw2_idx = job.sw2_idx;
            res.fs_gpu_va = job.fs_gpu_va;
            // Shader memory is acquired at pipeline creation. Sleeping once per
            // queued job here can hold the sealed frame for several seconds.
            if (job.is_mesh) {
                env_ctx.mesh_regs[0] = job.mesh_regs[0];
                env_ctx.mesh_regs[1] = job.mesh_regs[1];
                env_ctx.mesh_regs[2] = job.mesh_regs[2];
                if (job.has_mesh_prim_hdr) {
                    env_ctx.mesh_prim_hdr_ptr = job.mesh_prim_hdr;
                }
                res.log_vs_va = job.mesh_gpu_va;
                res.log_gs_va = job.task_gpu_va;
                res.hint_vs_key = job.mesh_gpu_va | 1ull;
                res.hint_gs_key = job.task_gpu_va;
                auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
                    job.fastmem_base, job.task_cpu_va, job.task_gpu_va, job.mesh_cpu_va, job.mesh_gpu_va,
                    job.fs_cpu_va, job.fs_gpu_va, &env_ctx);
                if (bundle.ok) {
                    res.ok = pipe_cache_.ReflectSwitch2MeshPipeline(
                        job.task_gpu_va, job.mesh_gpu_va, job.fs_gpu_va, std::move(bundle), job.draw_flags,
                        job.target_fmt, job.att_cnt, job.cmask_packed, job.att_fmts,
                        job.has_rt_blend ? job.rt_blend : nullptr, job.stencil_st, job.eff_depth_fmt,
                        /*async_tag=*/true, &res.cp, &res.pending_aco, job.msaa_samples);
                    res.pending_aco.is_swapchain = job.is_swapchain;
                    res.has_pending_aco = res.ok;
                    if (!res.ok) {
                        if (dbg_state_) dbg_state_->RecordCompileFail(2u, job.mesh_gpu_va, job.fs_gpu_va, nullptr, "mesh_async_reflect_fail");
                        platform::Log("pipe_cache: Switch2 MESH(ASYNC) Reflect fail task=0x%llx mesh=0x%llx fs=0x%llx att=%u fmt=%u",
                                      static_cast<unsigned long long>(job.task_gpu_va),
                                      static_cast<unsigned long long>(job.mesh_gpu_va),
                                      static_cast<unsigned long long>(job.fs_gpu_va),
                                      job.att_cnt, static_cast<unsigned>(job.target_fmt));
                    }
                } else {
                    if (std::strstr(bundle.error, "bad_alloc") != nullptr) res.retry_transient = true;
                    if (dbg_state_) dbg_state_->RecordCompileFail(2u, job.mesh_gpu_va, job.fs_gpu_va, nullptr, bundle.error);
                    platform::Log("pipe_cache: Switch2 MESH(ASYNC) SPIR-V fail task=0x%llx mesh=0x%llx fs=0x%llx | %s",
                                  static_cast<unsigned long long>(job.task_gpu_va),
                                  static_cast<unsigned long long>(job.mesh_gpu_va),
                                  static_cast<unsigned long long>(job.fs_gpu_va), bundle.error);
                }
            } else {
                res.log_vs_va = job.vs_gpu_va;
                res.tcs_gpu_va = job.tcs_gpu_va;
                res.tes_gpu_va = job.tes_gpu_va;
                res.log_gs_va = job.gs_gpu_va;
                res.hint_vs_key = job.vs_gpu_va;
                res.hint_gs_key = job.gs_gpu_va;
                auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                    job.fastmem_base, job.vs_cpu_va, job.vs_gpu_va, job.fs_cpu_va, job.fs_gpu_va,
                    &env_ctx, job.gs_cpu_va, job.gs_gpu_va,
                    job.tcs_cpu_va, job.tcs_gpu_va, job.tes_cpu_va, job.tes_gpu_va);
                if (pair.ok) {
                    res.ok = pipe_cache_.ReflectSwitch2Pipeline(
                        job.vs_gpu_va, job.fs_gpu_va, std::move(pair),
                        job.has_vtx_attribs ? job.vtx_attrib_regs : nullptr,
                        job.has_vb_stride ? job.vb_stride : nullptr,
                        job.topology, job.draw_flags, job.target_fmt, job.att_cnt, job.inst_mask,
                        job.cmask_packed, job.att_fmts, job.has_rt_blend ? job.rt_blend : nullptr,
                        job.stencil_st, job.eff_depth_fmt, job.gs_gpu_va, /*async_tag=*/true,
                        &res.cp, &res.pending_aco,
                        job.tcs_gpu_va, job.tes_gpu_va, job.tess_params, job.patch_vertices, job.msaa_samples);
                    res.pending_aco.is_swapchain = job.is_swapchain;
                    res.has_pending_aco = res.ok;
                    if (!res.ok) {
                        if (dbg_state_) dbg_state_->RecordCompileFail(1u, job.vs_gpu_va, job.fs_gpu_va, nullptr, "gfx_async_reflect_fail");
                        platform::Log("pipe_cache: Switch2(ASYNC) Reflect fail vs=0x%llx gs=0x%llx fs=0x%llx att=%u fmt=%u",
                                      static_cast<unsigned long long>(job.vs_gpu_va),
                                      static_cast<unsigned long long>(job.gs_gpu_va),
                                      static_cast<unsigned long long>(job.fs_gpu_va),
                                      job.att_cnt, static_cast<unsigned>(job.target_fmt));
                    }
                } else {
                    if (std::strstr(pair.error, "bad_alloc") != nullptr) res.retry_transient = true;
                    if (dbg_state_) dbg_state_->RecordCompileFail(1u, job.vs_gpu_va, job.fs_gpu_va, nullptr, pair.error);
                    platform::Log("pipe_cache: Switch2(ASYNC) SPIR-V pair fail vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx | %s",
                                  static_cast<unsigned long long>(job.vs_gpu_va),
                                  static_cast<unsigned long long>(job.tcs_gpu_va),
                                  static_cast<unsigned long long>(job.tes_gpu_va),
                                  static_cast<unsigned long long>(job.gs_gpu_va),
                                  static_cast<unsigned long long>(job.fs_gpu_va), pair.error);
                }
            }

            pthread_mutex_lock(&async_mtx_);
            if (async_active_compilers_ > 0u) --async_active_compilers_;
            if (async_stop_) {
                pthread_mutex_unlock(&async_mtx_);
                if (res.ok) pipe_cache_.DestroyCompiledPipeline(res.cp);
                return;
            }
            async_completed_.push_back(std::move(res));
            async_has_completed_.store(true, std::memory_order_release);
            if (job.sync_required) {
                if (async_sync_outstanding_ > 0u) --async_sync_outstanding_;
            } else {
                if (async_bg_outstanding_ > 0u) --async_bg_outstanding_;
            }
            async_outstanding_atomic_.store(async_sync_outstanding_ + async_bg_outstanding_, std::memory_order_relaxed);
            if (async_sync_outstanding_ == 0u || (async_sync_outstanding_ + async_bg_outstanding_) == 0u) {
                pthread_cond_broadcast(&async_idle_);
            }
            if (!async_jobs_.empty() || !async_bg_jobs_.empty()) {
                pthread_cond_broadcast(&async_cv_);
            }
            pthread_mutex_unlock(&async_mtx_);
}

size_t ParallelRecorder::DrainCompletedAsyncPipelines(std::vector<AsyncPublishedPipe>* out_published,
                                                      AsyncDrainMode mode) {
    if (!async_workers_running_) return 0;
    if (mode == AsyncDrainMode::PollOnly && !async_has_completed_.load(std::memory_order_acquire)) {
        return 0;
    }
    std::vector<AsyncCompileResult> ready;
    pthread_mutex_lock(&async_mtx_);
    auto need_wait = [&]() -> bool {
        if (async_stop_) return false;
        if (mode == AsyncDrainMode::WaitSync) return async_sync_outstanding_ > 0u;
        if (mode == AsyncDrainMode::WaitAll) return (async_sync_outstanding_ + async_bg_outstanding_) > 0u;
        return false;
    };
    const bool promote_blocking = (mode != AsyncDrainMode::PollOnly) && need_wait();
    // A blocking drain also needs the background queue. The caller may not be
    // able to assist under memory pressure, so at least worker 0 must make progress.
    const bool promote_all = promote_blocking && mode == AsyncDrainMode::WaitAll;
    if (promote_all) {
        ++async_waiting_all_;
        pthread_cond_broadcast(&async_cv_);
    }
    sched::ScopedBlockingCompile blocking_guard(promote_blocking ? &sched::g_deadline_budget : nullptr);
    while (need_wait()) {
        bool assist_sync = !async_jobs_.empty();
        bool assist_bg = !assist_sync && (mode == AsyncDrainMode::WaitAll) && !async_bg_jobs_.empty();
        bool assist = assist_sync || assist_bg;
#ifndef MARIACHII_HOST_BUILD
        uint64_t free_dm = 0, largest = 0;
        if (assist) {
            assist = platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) &&
                     free_dm >= (256ull << 20);
        }
#endif
        if (!assist) {
            pthread_cond_wait(&async_idle_, &async_mtx_);
            continue;
        }
        AsyncCompileJob job = assist_sync ? std::move(async_jobs_.back()) : std::move(async_bg_jobs_.back());
        if (assist_sync) async_jobs_.pop_back();
        else async_bg_jobs_.pop_back();
        ++async_active_compilers_;
        pthread_mutex_unlock(&async_mtx_);
        CompileQueuedPipeline(job, sync_ir_scratch_.get());
        pthread_mutex_lock(&async_mtx_);
    }
    if (promote_all) --async_waiting_all_;
    if (!async_completed_.empty()) {
        ready.swap(async_completed_);
    }
    async_has_completed_.store(false, std::memory_order_release);
    pthread_mutex_unlock(&async_mtx_);
    // Keep pipeline IDs independent of worker completion order.
    OrderCompileBatch(ready, [](const auto& a, const auto& b) {
        return a.sw2_idx < b.sw2_idx;
    });
    size_t published_cnt = 0;
    for (auto& r : ready) {
        if (!r.ok) {
            // Transient failures retry at the sealed-frame join; other failures back off
            // exponentially instead of permanently poisoning the key at pipeline=0.
            if (r.retry_transient) sw2_pipes_.Retry(r.sw2_idx, wsi_frames_presented_);
            else sw2_pipes_.FailPermanent(r.sw2_idx);
            continue;
        }
        bool is_new = false;
        const auto* cp = pipe_cache_.PublishCompiledPipeline(
            std::move(r.cp), r.log_vs_va, r.log_gs_va, r.fs_gpu_va, /*async_tag=*/true, &is_new,
            r.tcs_gpu_va, r.tes_gpu_va);
        if (cp != nullptr) {
            if (is_new && r.has_pending_aco) {
                r.pending_aco.pipeline_id = cp->pipeline_id;
                pipe_cache_.EnqueuePendingAco(std::move(r.pending_aco));
            }
            sw2_pipes_.Publish(r.sw2_idx, cp->pipeline_id);
            if (out_published != nullptr) {
                out_published->push_back({cp->pipeline_id, r.hint_vs_key, r.hint_gs_key, r.fs_gpu_va});
            }
            ++published_cnt;
        } else {
            sw2_pipes_.Retry(r.sw2_idx, wsi_frames_presented_);
        }
    }
    return published_cnt;
}

void ParallelRecorder::EnsureBgAcoWorkersStarted() {
    if (bg_aco_workers_running_) return;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_workers_running_) {
        bg_aco_stop_ = false;
        pthread_attr_t attr{};
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
        for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) {
            bg_aco_thread_running_[i] = false;
            bg_aco_ctx_[i] = {this, i};
            if (pthread_create(&bg_aco_threads_[i], &attr, BgAcoWorkerEntry, &bg_aco_ctx_[i]) == 0) {
                bg_aco_thread_running_[i] = true;
                bg_aco_workers_running_ = true;
            }
        }
        pthread_attr_destroy(&attr);
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
}

void ParallelRecorder::StopBgAcoWorkers() {
    pthread_mutex_lock(&bg_aco_mtx_);
    bg_aco_stop_ = true;
    bg_aco_jobs_.clear();
    bg_aco_tier1_jobs_.clear();
    pthread_cond_broadcast(&bg_aco_cv_);
    pthread_mutex_unlock(&bg_aco_mtx_);
    for (uint32_t i = 0; i < kMaxBgAcoThreads; ++i) {
        if (bg_aco_thread_running_[i]) {
            pthread_join(bg_aco_threads_[i], nullptr);
            bg_aco_thread_running_[i] = false;
        }
    }
    bg_aco_workers_running_ = false;
    early_aco_required_ = false;
    bg_aco_outstanding_ = 0u;
    bg_aco_outstanding_atomic_.store(0u, std::memory_order_relaxed);
    bg_aco_active_ = 0u;
    bg_aco_tier1_outstanding_ = 0u;
    bg_aco_tier1_active_ = 0u;
    for (auto& item : bg_aco_completed_) {
        if (item.ok) pipe_cache_.DestroyCompiledPipeline(item.built);
    }
    bg_aco_completed_.clear();
}

void ParallelRecorder::EnqueueTier1Upgrade(shader::PipelineCache::PendingAcoJob&& job) {
    if (!bg_aco_workers_running_ || !bg_aco_enabled_ || bg_aco_stop_.load(std::memory_order_relaxed)) {
        job.ReleaseCompiledInputs();
        return;
    }
#ifndef MARIACHII_HOST_BUILD
    uint64_t free_dm = 0, largest = 0;
    if (!platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) ||
        free_dm < (512ull << 20) || largest < (32ull << 20)) {
        job.ReleaseCompiledInputs();
        return;
    }
#endif
    job.allow_tier0 = false;
    job.is_tier1_upgrade = true;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_stop_ && bg_aco_tier1_outstanding_ < 64u) {
        bg_aco_tier1_jobs_.push_back(std::move(job));
        ++bg_aco_tier1_outstanding_;
        pthread_cond_broadcast(&bg_aco_cv_);
    } else {
        job.ReleaseCompiledInputs();
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
}

void ParallelRecorder::SetBgAsyncAcoEnabled(bool enabled) {
    bg_aco_enabled_ = enabled;
    if (enabled && initialized_) {
        EnsureBgAcoWorkersStarted();
    }
}

size_t ParallelRecorder::BgAcoPendingCount() const {
    pthread_mutex_lock(&bg_aco_mtx_);
    const size_t n = bg_aco_outstanding_ + bg_aco_completed_.size();
    pthread_mutex_unlock(&bg_aco_mtx_);
    return n;
}

void* ParallelRecorder::BgAcoWorkerEntry(void* arg) {
    platform::ScopedSigAltStack sig_alt_stack;
    auto* ctx = static_cast<AsyncWorkerCtx*>(arg);
    ctx->owner->BgAcoWorkerLoop(ctx->id);
    return nullptr;
}

void ParallelRecorder::BgAcoWorkerLoop(uint32_t worker_id) {
#ifndef MARIACHII_HOST_BUILD
    // Keep background ACO workers strictly off CPU 5 (display) and off even guest CPUs {0,2,4,6,8,10}.
    // Priority stays at kPrioBgAco (620) in steady state and promotes to kPrioUrgentPromoted (385)
    // whenever a frame is blocked waiting on shader compilation.
    const uint64_t aff = sched::kBgAcoCpuMasks[worker_id % kMaxBgAcoThreads];
    int cur_prio = sched::g_deadline_budget.EffectiveBgAcoPrio();
    (void)scePthreadSetaffinity(pthread_self(), aff);
    (void)scePthreadSetprio(pthread_self(), cur_prio);
#else
    (void)worker_id;
#endif
    uint32_t compiled_since_trim = 0u;
    bool was_throttled = false;
    for (;;) {
        shader::PipelineCache::PendingAcoJob job{};
        bool from_tier1 = false;
        pthread_mutex_lock(&bg_aco_mtx_);
        for (;;) {
            if (bg_aco_stop_) break;
            const bool has_main = !bg_aco_jobs_.empty();
            const bool has_t1 = !has_main && !bg_aco_tier1_jobs_.empty() && !early_aco_required_;
            bool can_take = has_main || has_t1;
#ifndef MARIACHII_HOST_BUILD
            if (can_take && worker_id > 0u) {
                uint64_t free_dm = 0, largest = 0;
                uint32_t max_active = 1u;
                if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest)) {
                    if (has_t1) {
                        max_active = (free_dm >= (512ull << 20) && largest >= (32ull << 20)) ? 2u : 1u;
                    } else if (free_dm >= (512ull << 20) && largest >= (32ull << 20)) {
                        max_active = kMaxBgAcoThreads;
                    } else if (free_dm >= (320ull << 20) && largest >= (16ull << 20)) {
                        max_active = 2u;
                    }
                }
                if ((bg_aco_active_ + bg_aco_tier1_active_) >= max_active) can_take = false;
            }
#endif
            if (can_take) {
                const bool blocking_now =
                    sched::g_deadline_budget.blocking_compile_active.load(std::memory_order_acquire) != 0u;
                if (has_t1 && (blocking_now ||
                               sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled))) {
                    was_throttled = true;
                    pthread_mutex_unlock(&bg_aco_mtx_);
                    const timespec pause_ts{0, 2'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&bg_aco_mtx_);
                    continue;
                }
                if (!has_t1 && !blocking_now && !early_aco_required_ &&
                    sched::g_deadline_budget.ShouldThrottleBackground(platform::NowNs(), was_throttled)) {
                    was_throttled = true;
                    pthread_mutex_unlock(&bg_aco_mtx_);
                    const timespec pause_ts{0, 1'000'000L};
                    nanosleep(&pause_ts, nullptr);
                    pthread_mutex_lock(&bg_aco_mtx_);
                    continue;
                }
                was_throttled = false;
                from_tier1 = has_t1;
                break;
            }
            if (compiled_since_trim >= 4u) {
                compiled_since_trim = 0u;
                pthread_mutex_unlock(&bg_aco_mtx_);
#ifndef MARIACHII_HOST_BUILD
                (void)scePthreadSetprio(pthread_self(), 715);
                ps5_heap_trim();
                (void)scePthreadSetprio(pthread_self(), cur_prio);
#endif
                pthread_mutex_lock(&bg_aco_mtx_);
                continue;
            }
            pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
        }
        if (bg_aco_stop_) {
            pthread_mutex_unlock(&bg_aco_mtx_);
            break;
        }
        if (from_tier1) {
            job = std::move(bg_aco_tier1_jobs_.front());
            bg_aco_tier1_jobs_.pop_front();
            ++bg_aco_tier1_active_;
        } else {
            job = std::move(bg_aco_jobs_.front());
            bg_aco_jobs_.pop_front();
            ++bg_aco_active_;
        }
#ifndef MARIACHII_HOST_BUILD
        const bool required = !from_tier1 && early_aco_required_;
#endif
        pthread_mutex_unlock(&bg_aco_mtx_);
#ifndef MARIACHII_HOST_BUILD
        {
            const int want_prio = required ? sched::kPrioUrgentPromoted
                                           : sched::g_deadline_budget.EffectiveBgAcoPrio();
            if (want_prio != cur_prio) {
                cur_prio = want_prio;
                (void)scePthreadSetprio(pthread_self(), cur_prio);
            }
        }
#endif
        ++compiled_since_trim;

        shader::CompiledPipeline built{};
        bool toom = false;
        cpu_trace::Span compile(cpu_trace::Work::Compile, worker_id);
        const bool ok = pipe_cache_.CompilePendingAco(job, &built, &toom);
        if (ok) {
            if (!built.is_tier0 || from_tier1) {
                job.ReleaseCompiledInputs();
            }
            if (!from_tier1) shader::RecordAsyncCompletedPso();
        }

        pthread_mutex_lock(&bg_aco_mtx_);
        if (from_tier1) {
            if (bg_aco_tier1_active_ > 0u) --bg_aco_tier1_active_;
            if (bg_aco_tier1_outstanding_ > 0u) --bg_aco_tier1_outstanding_;
        } else {
            if (bg_aco_active_ > 0u) --bg_aco_active_;
            if (bg_aco_outstanding_ > 0u) --bg_aco_outstanding_;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_relaxed);
        }
        if (bg_aco_stop_) {
            pthread_mutex_unlock(&bg_aco_mtx_);
            if (ok) pipe_cache_.DestroyCompiledPipeline(built);
            return;
        }
        bg_aco_completed_.push_back({std::move(job), std::move(built), ok, toom});
        pthread_cond_broadcast(&bg_aco_cv_);
        pthread_mutex_unlock(&bg_aco_mtx_);
    }
}

void ParallelRecorder::DrainCompletedBgAco() {
    if (!bg_aco_workers_running_) return;
    std::vector<BgAcoCompleted> ready;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_completed_.empty()) {
        ready.swap(bg_aco_completed_);
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
    for (auto& item : ready) {
        const bool need_t1 = item.ok && item.built.is_tier0 && !item.job.is_tier1_upgrade;
        if (need_t1) {
            shader::PipelineCache::PendingAcoJob upgrade_job = std::move(item.job);
            shader::PipelineCache::PendingAcoJob commit_meta{};
            commit_meta.kind = upgrade_job.kind;
            commit_meta.pipeline_id = upgrade_job.pipeline_id;
            commit_meta.vs_gpu_va = upgrade_job.vs_gpu_va;
            commit_meta.tcs_gpu_va = upgrade_job.tcs_gpu_va;
            commit_meta.tes_gpu_va = upgrade_job.tes_gpu_va;
            commit_meta.gs_gpu_va = upgrade_job.gs_gpu_va;
            commit_meta.fs_gpu_va = upgrade_job.fs_gpu_va;
            commit_meta.async_tag = upgrade_job.async_tag;
            std::memcpy(commit_meta.workgroup, upgrade_job.workgroup, sizeof(commit_meta.workgroup));
            pipe_cache_.CommitPendingAco(std::move(commit_meta), std::move(item.built), true, false);
            EnqueueTier1Upgrade(std::move(upgrade_job));
        } else {
            pipe_cache_.CommitPendingAco(std::move(item.job), std::move(item.built), item.ok, item.transient_oom);
        }
    }
}

uint32_t ParallelRecorder::InvalidateShaderByVa(uint64_t gpu_va, uint32_t* out_gfx_evicted) {
    if (out_gfx_evicted) *out_gfx_evicted = 0u;
    if (!initialized_ || gpu_va == 0ull) return 0u;
    // Drain all in-flight GPU work before destroying Vulkan pipeline objects.
    CompleteSlotFence(0u);
    CompleteSlotFence(1u);
    WaitAllInFlight();
    // Drain Stage A async compilers so no in-flight compile publishes a stale PSO afterwards.
    if (async_workers_running_) {
        (void)DrainCompletedAsyncPipelines(nullptr, AsyncDrainMode::WaitAll);
    }
    // Cancel queued matching bg_aco jobs and wait for any active bg_aco worker before destroying PSOs.
    const bool all = (gpu_va == UINT64_MAX);
    if (bg_aco_workers_running_) {
        pthread_mutex_lock(&bg_aco_mtx_);
        if (!bg_aco_jobs_.empty()) {
            size_t dropped = 0u;
            std::deque<shader::PipelineCache::PendingAcoJob> kept;
            while (!bg_aco_jobs_.empty()) {
                auto j = std::move(bg_aco_jobs_.front());
                bg_aco_jobs_.pop_front();
                const bool match = all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                                   (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                                   (j.fs_gpu_va == gpu_va);
                if (match) ++dropped;
                else kept.push_back(std::move(j));
            }
            bg_aco_jobs_.swap(kept);
            if (bg_aco_outstanding_ >= dropped) bg_aco_outstanding_ -= static_cast<uint32_t>(dropped);
            else bg_aco_outstanding_ = 0u;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
        }
        if (!bg_aco_tier1_jobs_.empty()) {
            size_t dropped_t1 = 0u;
            std::deque<shader::PipelineCache::PendingAcoJob> kept_t1;
            while (!bg_aco_tier1_jobs_.empty()) {
                auto j = std::move(bg_aco_tier1_jobs_.front());
                bg_aco_tier1_jobs_.pop_front();
                const bool match = all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                                   (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                                   (j.fs_gpu_va == gpu_va);
                if (match) ++dropped_t1;
                else kept_t1.push_back(std::move(j));
            }
            bg_aco_tier1_jobs_.swap(kept_t1);
            if (bg_aco_tier1_outstanding_ >= dropped_t1) bg_aco_tier1_outstanding_ -= static_cast<uint32_t>(dropped_t1);
            else bg_aco_tier1_outstanding_ = 0u;
        }
        while ((bg_aco_active_ > 0u || bg_aco_tier1_active_ > 0u) && !bg_aco_stop_)
            pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
        pthread_mutex_unlock(&bg_aco_mtx_);
        DrainCompletedBgAco();
    }
    pipe_cache_.AdvanceRetireEpoch(UINT64_MAX);
    // Selectively remove only matching L1 entries BEFORE pipe_cache_.InvalidateShaderByVa clears
    // CompiledPipeline stage VAs (covers vs/tcs/tes/gs/fs and mesh/task stored in vs/gs fields).
    uint32_t removed_sw2_gfx = 0u;
    if (all) {
        sw2_pipes_.Reset();
        sw2_compute_pipes_.clear();
        sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        shader_code_stamps_.clear();
        shader_cpu_spans_.clear();
        shader_gva_spans_.clear();
        shader_exact_gva_spans_.clear();
        shader_gva_min_ = UINT64_MAX;
        shader_gva_max_ = 0ull;
        shader_range_dirty_ = false;
    } else {
        removed_sw2_gfx = sw2_pipes_.RemoveIf([&](const PipelineIndex::Key& key, uint32_t pid) -> bool {
            if (key.vs == gpu_va || key.fs == gpu_va) return true;
            if (pid == 0u) return true;
            const auto* cp = pipe_cache_.FindById(pid);
            if (!cp) return true;
            return cp->vs_gpu_va == gpu_va || cp->tcs_gpu_va == gpu_va ||
                   cp->tes_gpu_va == gpu_va || cp->gs_gpu_va == gpu_va ||
                   cp->fs_gpu_va == gpu_va;
        });
        size_t cs_write = 0u;
        bool cs_removed = false;
        for (size_t i = 0u; i < sw2_compute_pipes_.size(); ++i) {
            if (sw2_compute_pipes_[i].cs_va == gpu_va) {
                cs_removed = true;
            } else {
                if (cs_write != i) sw2_compute_pipes_[cs_write] = std::move(sw2_compute_pipes_[i]);
                ++cs_write;
            }
        }
        if (cs_removed) {
            sw2_compute_pipes_.resize(cs_write);
            size_t cap = kSw2ComputePipeHashBuckets;
            while (sw2_compute_pipes_.size() * 2u >= cap) cap *= 2u;
            sw2_compute_pipe_hash_.assign(cap, -1);
            const size_t mask = cap - 1u;
            for (int32_t ei = 0; ei < static_cast<int32_t>(sw2_compute_pipes_.size()); ++ei) {
                const auto& se = sw2_compute_pipes_[static_cast<size_t>(ei)];
                size_t slot = static_cast<size_t>(HashComputePipeKey(se.cs_va, se.wg_key, se.shared_mem)) & mask;
                while (sw2_compute_pipe_hash_[slot] >= 0) {
                    slot = (slot + 1u) & mask;
                }
                sw2_compute_pipe_hash_[slot] = ei;
            }
        }
        if (shader_code_stamps_.erase(gpu_va) > 0u) {
            shader_exact_gva_spans_.clear();
            for (const auto& kv : shader_code_stamps_) {
                AddExactShaderSpan(shader_exact_gva_spans_, kv.second.gpu_va, kv.second.gpu_va + kv.second.bytes);
            }
        }
    }
    uint32_t pipe_gfx_evicted = 0u;
    const uint32_t evicted = pipe_cache_.InvalidateShaderByVa(gpu_va, &pipe_gfx_evicted);
    if (out_gfx_evicted) {
        *out_gfx_evicted = all ? std::max(pipe_gfx_evicted, 1u) : std::max(pipe_gfx_evicted, removed_sw2_gfx);
    }
    return evicted;
}

namespace {
// Only fully retranslated, contiguous stamps can use the guest's 64 KiB
// backing units. Recording and fragmented mappings always walk 4 KiB pages.
template<bool VerifiedContiguous = false>
static uint64_t HashShaderCodeAtVa(const uint8_t* fastmem_base, uint64_t gpu_va, uint64_t first_cpu_va,
                                   ParallelRecorder::TranslateVaFn translate_va, void* user,
                                   uint32_t max_bytes, uint32_t* out_bytes,
                                   bool* out_cpu_contiguous = nullptr,
                                   std::vector<std::pair<uint64_t, uint64_t>>* out_cpu_chunks = nullptr,
                                   SafeReadGuestCpuFn safe_read = nullptr,
                                   void* safe_read_user = nullptr) {
    if (out_bytes) *out_bytes = 0u;
    if (out_cpu_contiguous) *out_cpu_contiguous = true;
    if (!fastmem_base || first_cpu_va < 0x100000ull || first_cpu_va >= 0x4000000000ull || max_bytes == 0u) {
        return 0ull;
    }
    uint64_t h = 0xCBF29CE484222325ull;
    uint32_t done = 0u;
    constexpr uint32_t step = VerifiedContiguous ? 65536u : 4096u;
    uint8_t page_buf[step];
    while (done < max_bytes) {
        const uint64_t gva = gpu_va + done;
        const uint64_t cva = VerifiedContiguous ? first_cpu_va + done :
                             done == 0u ? first_cpu_va : (translate_va ? translate_va(gva, user) : 0ull);
        if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
        if (out_cpu_contiguous && cva != first_cpu_va + done) *out_cpu_contiguous = false;
        const uint32_t pg_rem = step - static_cast<uint32_t>(cva & (step - 1u));
        const uint32_t chunk = std::min(max_bytes - done, pg_rem);
        if (out_cpu_chunks) {
            out_cpu_chunks->emplace_back(cva & ~0xFFFull, (cva + chunk + 0xFFFull) & ~0xFFFull);
        }
        const uint8_t* p = fastmem_base + cva;
        if (safe_read != nullptr) {
            if (!SafeReadGuestCpuBytes(fastmem_base, cva, page_buf, chunk, safe_read, safe_read_user)) break;
            p = page_buf;
        }
        uint32_t i = 0u;
        while (i + 8u <= chunk) {
            uint64_t w = 0ull;
            std::memcpy(&w, p + i, 8u);
            h ^= w;
            h *= 0x100000001B3ull;
            i += 8u;
        }
        while (i < chunk) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x100000001B3ull;
            ++i;
        }
        done += chunk;
        if (!VerifiedContiguous && !translate_va) break;
    }
    h ^= static_cast<uint64_t>(done) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    if (out_bytes) *out_bytes = done;
    return h;
}
} // namespace

void ParallelRecorder::RecordShaderCodeStamp(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* fastmem_base,
                                             TranslateVaFn translate_va, void* user,
                                             bool is_compute, bool is_maxwell) {
    if (gpu_va == 0ull || !fastmem_base || cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull) return;
    const size_t measured = shader::native_cache::MeasureShaderProgramBytesPaged(
        fastmem_base, gpu_va, cpu_va, translate_va, user, is_compute, is_maxwell);
    const uint32_t hash_len = (measured > 0u) ? static_cast<uint32_t>(measured) : 2048u;
    uint32_t hashed = 0u;
    bool cpu_contiguous = true;
    std::vector<std::pair<uint64_t, uint64_t>> cpu_chunks;
    const uint64_t h = HashShaderCodeAtVa(fastmem_base, gpu_va, cpu_va, translate_va, user,
                                          hash_len, &hashed, &cpu_contiguous, &cpu_chunks,
                                          safe_read_guest_cpu_, safe_read_guest_cpu_user_);
    if (hashed == 0u) return;
    shader_code_stamps_[gpu_va] = ShaderCodeStamp{gpu_va, cpu_va, h, hashed, cpu_contiguous};
    if (gpu_va < shader_gva_min_) shader_gva_min_ = gpu_va;
    if (gpu_va + hashed > shader_gva_max_) shader_gva_max_ = gpu_va + hashed;
    AddMergedShaderSpan(shader_gva_spans_, gpu_va & ~0xFFFull, (gpu_va + hashed + 0xFFFull) & ~0xFFFull);
    AddExactShaderSpan(shader_exact_gva_spans_, gpu_va, gpu_va + hashed);
    for (const auto& cc : cpu_chunks) {
        // A write in a gap between mapped code pages must not force a walk
        // of every stamp at both verification points in the same frame.
        AddExactShaderSpan(shader_cpu_spans_, cc.first, cc.second);
    }
}

uint32_t ParallelRecorder::VerifyCachedShaders(const uint8_t* fastmem_base, TranslateVaFn translate_va,
                                               void* user, bool force_check, uint32_t* out_gfx_evicted) {
    if (out_gfx_evicted) *out_gfx_evicted = 0u;
    if (shader_code_stamps_.empty() || !fastmem_base) {
        shader_range_dirty_ = false;
        shader_cache_inval_requested_ = false;
        last_verified_shader_tlb_epoch_ = cur_tlb_epoch_;
        return 0u;
    }
    const bool tlb_changed = (cur_tlb_epoch_ != last_verified_shader_tlb_epoch_);
    // Streaming resources also advance the global mapping epoch. When that
    // is the only signal, check translations before reading shader bytes.
    const bool mapping_only = tlb_changed && last_verified_shader_tlb_epoch_ != UINT64_MAX &&
                              !shader_range_dirty_ && !force_check && !shader_cache_inval_requested_ &&
                              translate_va && HasDirtyPageTracking();
    const bool range_dirty = shader_range_dirty_ || tlb_changed ||
                             ((force_check || shader_cache_inval_requested_) && !HasDirtyPageTracking());
    shader_range_dirty_ = false;
    shader_cache_inval_requested_ = false;
    last_verified_shader_tlb_epoch_ = cur_tlb_epoch_;
    bool any_span_dirty = false;
    if (!range_dirty && HasDirtyPageTracking()) {
        for (const auto& sp : shader_cpu_spans_) {
            if (sp.second > sp.first && IsCpuDirtyPageRange(sp.first, sp.second - sp.first)) {
                any_span_dirty = true;
                break;
            }
        }
    }
    if (!range_dirty && !any_span_dirty) return 0u;
    std::vector<uint64_t> changed;
    // The renderer alone translates addresses and mutates the cache. Workers
    // read disjoint jobs and join before any stamp can be evicted.
    struct Batch {
        const uint8_t* base;
        SafeReadGuestCpuFn read;
        void* user;
        const ShaderCodeStamp* stamps[256];
        bool mismatch[256];
    } batch;
    batch.base = fastmem_base;
    batch.read = safe_read_guest_cpu_;
    batch.user = safe_read_guest_cpu_user_;
    uint32_t pending = 0;
    auto flush = [&] {
        if (!pending) return;
        auto verify = [](uint32_t begin, uint32_t end, uint32_t, void* data) {
            auto& b = *static_cast<Batch*>(data);
            for (uint32_t i = begin; i < end; ++i) {
                const auto& st = *b.stamps[i];
                uint32_t hashed = 0;
                const auto hash = HashShaderCodeAtVa<true>(b.base, st.gpu_va, st.cpu_va, nullptr, nullptr,
                    st.bytes, &hashed, nullptr, nullptr, b.read, b.user);
                b.mismatch[i] = hashed != st.bytes || hash != st.hash;
            }
        };
        // Do not join in-flight constant snapshots for single-threaded batches.
        if (pending < 16u) verify(0, pending, 0, &batch);
        else RunParallelFor(pending, verify, &batch);
        for (uint32_t i = 0; i < pending; ++i) {
            if (batch.mismatch[i]) changed.push_back(batch.stamps[i]->gpu_va);
        }
        pending = 0;
    };
    for (const auto& kv : shader_code_stamps_) {
        const auto& st = kv.second;
        if (!range_dirty && HasDirtyPageTracking() && st.cpu_contiguous &&
            !IsCpuDirtyPageRange(st.cpu_va, st.bytes)) {
            continue;
        }
        const uint64_t cur_cpu = translate_va ? translate_va(st.gpu_va, user) : st.cpu_va;
        if (cur_cpu != st.cpu_va) {
            changed.push_back(st.gpu_va);
            continue;
        }
        constexpr uint64_t page_size = 4096;
        constexpr uint64_t page_mask = page_size - 1;
        // The page hash mixes 8-byte words. Joining pages preserves their
        // grouping only when the start is word aligned.
        const bool can_batch = shader_reader_worker_safe_ && translate_va && !(st.cpu_va & 7u);
        const bool clean = mapping_only && st.cpu_contiguous && !IsDirtyPageRange(st.cpu_va, st.bytes);
        if ((clean || can_batch) && st.cpu_contiguous && ((st.gpu_va ^ st.cpu_va) & page_mask) == 0) {
            // The first page matched above. Check every subsequent page,
            // including an interior remap between two unchanged endpoints.
            uint64_t off = page_size - (st.gpu_va & page_mask);
            for (; off < st.bytes; off += page_size) {
                if (translate_va(st.gpu_va + off, user) != st.cpu_va + off) break;
            }
            if (off < st.bytes) {
                changed.push_back(st.gpu_va);
            } else if (!clean) {
                batch.stamps[pending++] = &st;
                if (pending == std::size(batch.stamps)) flush();
            }
            continue;
        }
        uint32_t hashed = 0u;
        bool contiguous = true;
        const uint64_t cur_h = HashShaderCodeAtVa(fastmem_base, st.gpu_va, cur_cpu, translate_va, user, st.bytes, &hashed,
                                                  &contiguous, nullptr, safe_read_guest_cpu_, safe_read_guest_cpu_user_);
        // A newly split mapping invalidates the cached dirty range even if
        // the replacement page currently contains identical instructions.
        if (hashed != st.bytes || cur_h != st.hash || (st.cpu_contiguous && !contiguous)) {
            changed.push_back(st.gpu_va);
        }
    }
    flush();
    uint32_t total_evicted = 0u;
    uint32_t total_gfx_evicted = 0u;
    for (uint64_t gva : changed) {
        uint32_t g_ev = 0u;
        total_evicted += InvalidateShaderByVa(gva, &g_ev);
        total_gfx_evicted += g_ev;
    }
    if (out_gfx_evicted) *out_gfx_evicted = total_gfx_evicted;
    return total_evicted;
}

void ParallelRecorder::BeginPendingPipelineBuilds() {
    if (!pipe_cache_.HasPendingAco() || !bg_aco_workers_running_ || !bg_aco_enabled_ ||
        !HOT_PARAM(pso_early_compile) || !HOT_PARAM(pso_zero_omission)) return;
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy)) return;
#endif
    uint64_t free_dm = UINT64_MAX, largest = UINT64_MAX;
#ifndef MARIACHII_HOST_BUILD
    if (!platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest) ||
        free_dm < (384ull << 20) || largest < (16ull << 20)) return;
#endif
    // Only immutable, reflected builds leave the owner. Reserve the tail for
    // the foreground pool so the background queue never grows with scene size.
    constexpr uint32_t limit = kMaxBgAcoThreads * 4u;
    if (bg_aco_outstanding_atomic_.load(std::memory_order_relaxed) >= limit) return;
    auto& jobs = pipe_cache_.EarlyAcoQueue();
    SortAcoJobs(jobs);
    FirstBuildPolicy policy{HOT_PARAM(pso_tier0_fast), HOT_PARAM(pso_tier0_min_kib), 0u};
    size_t sent = 0;
    pthread_mutex_lock(&bg_aco_mtx_);
    if (!bg_aco_stop_) {
        if (ctx_->has_pipeline_creation_cache_control && pipe_cache_.DriverCache())
            policy.compute_budget = FastComputeBudget(free_dm, largest, bg_aco_tier1_outstanding_);
        while (sent < jobs.size() && bg_aco_outstanding_ < limit) {
            jobs[sent].allow_tier0 = policy.AllowFast(jobs[sent]);
            bg_aco_jobs_.push_back(std::move(jobs[sent++]));
            ++bg_aco_outstanding_;
        }
        if (sent) {
            early_aco_required_ = true;
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
            pthread_cond_broadcast(&bg_aco_cv_);
        }
    }
    pthread_mutex_unlock(&bg_aco_mtx_);
    if (sent) jobs.erase(jobs.begin(), jobs.begin() + sent);
}

void ParallelRecorder::FinalizePendingPipelines(uint32_t frame_draws) {
    if (frame_draws >= 120u) {
        if (steady_3d_frames_ < 1000000u) ++steady_3d_frames_;
    } else {
        steady_3d_frames_ = 0u;
    }
    FinishRequiredBuilds();
}

uint64_t ParallelRecorder::SeparateColdBuildsFromUploads() {
#ifndef MARIACHII_HOST_BUILD
    const size_t count = pipe_cache_.PendingAcoCount() +
        (early_aco_required_ ? bg_aco_outstanding_atomic_.load(std::memory_order_acquire) : 0u);
    if (!count || !HOT_PARAM(pso_zero_omission)) return 0;
    uint64_t available = 0, largest = 0;
    if (platform::MemoryAccount::QueryImageHeadroom(available, &largest) &&
        !SeparateCompilerPeak(count, available, largest)) return 0;
    // Constants have joined. No other task owns the foreground worker pool.
    // The usual finalization point still owns late arrivals and retries.
    const uint64_t start_ns = platform::NowNs();
    FinishRequiredBuilds();
    if (count >= 16u) {
        ps5_heap_trim();
        uint64_t after = 0;
        platform::MemoryAccount::QueryImageHeadroom(after);
        platform::Log("gpu_rec: cold compile peak jobs=%zu dm=%llu->%llu MiB time=%.2f ms",
                      count, static_cast<unsigned long long>(available >> 20),
                      static_cast<unsigned long long>(after >> 20),
                      static_cast<double>(platform::NowNs() - start_ns) * 1e-6);
    }
    return platform::NowNs() - start_ns;
#else
    return 0;
#endif
}

void ParallelRecorder::FinishRequiredBuilds() {
    // Commit finished pipelines on the owner before the recording workers wake.
    DrainCompletedBgAco();
    // An in-flight batch retains its join even across a live policy change.
    const bool required = early_aco_required_;
    uint32_t early_active = 0;
    if (required) {
        std::deque<shader::PipelineCache::PendingAcoJob> unstarted;
        pthread_mutex_lock(&bg_aco_mtx_);
        early_aco_required_ = false;
        unstarted.swap(bg_aco_jobs_);
        early_active = bg_aco_active_;
        bg_aco_outstanding_ -= static_cast<uint32_t>(unstarted.size());
        bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
        pthread_mutex_unlock(&bg_aco_mtx_);
        for (auto& j : unstarted) pipe_cache_.EnqueuePendingAco(std::move(j));
    }
    const bool zero_omit = required || (HOT_PARAM(pso_zero_omission) != 0u);
    const uint32_t promote_ms = HOT_PARAM(pso_async_promote_ms);
    auto promote_pending_bg = [&]() {
        if (required) {
            sched::ScopedBlockingCompile blocking_guard(early_active ? &sched::g_deadline_budget : nullptr);
            pthread_mutex_lock(&bg_aco_mtx_);
            while (bg_aco_active_ && !bg_aco_stop_) pthread_cond_wait(&bg_aco_cv_, &bg_aco_mtx_);
            pthread_mutex_unlock(&bg_aco_mtx_);
            // A worker can finish between the first drain and the queue transfer.
            DrainCompletedBgAco();
            return;
        }
        if ((!zero_omit && promote_ms == 0u) || !bg_aco_workers_running_ ||
            bg_aco_outstanding_atomic_.load(std::memory_order_relaxed) == 0u) {
            return;
        }
        sched::ScopedBlockingCompile blocking_guard(&sched::g_deadline_budget);
        const uint64_t deadline_ns = platform::NowNs() + static_cast<uint64_t>(promote_ms) * 1'000'000ull;
        while ((zero_omit || platform::NowNs() < deadline_ns) &&
               bg_aco_outstanding_atomic_.load(std::memory_order_acquire) > 0u) {
            shader::PipelineCache::PendingAcoJob pjob{};
            bool popped = false;
            pthread_mutex_lock(&bg_aco_mtx_);
            if (!bg_aco_jobs_.empty()) {
                pjob = std::move(bg_aco_jobs_.front());
                bg_aco_jobs_.pop_front();
                popped = true;
            }
            pthread_mutex_unlock(&bg_aco_mtx_);
            if (popped) {
                shader::CompiledPipeline built{};
                bool toom = false;
                const bool ok = pipe_cache_.CompilePendingAco(pjob, &built, &toom);
                if (ok) shader::RecordAsyncCompletedPso();
                pipe_cache_.CommitPendingAco(std::move(pjob), std::move(built), ok, toom);
                pthread_mutex_lock(&bg_aco_mtx_);
                if (bg_aco_outstanding_ > 0u) --bg_aco_outstanding_;
                bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_release);
                pthread_mutex_unlock(&bg_aco_mtx_);
            } else {
                DrainCompletedBgAco();
                if (bg_aco_outstanding_atomic_.load(std::memory_order_acquire) == 0u) break;
                const timespec ts{0, 250'000L};
                nanosleep(&ts, nullptr);
            }
        }
        DrainCompletedBgAco();
    };
    if (!pipe_cache_.HasPendingAco()) {
        promote_pending_bg();
        return;
    }
    auto jobs = pipe_cache_.TakePendingAcoJobs();
    if (jobs.empty()) {
        promote_pending_bg();
        return;
    }

    std::vector<shader::PipelineCache::PendingAcoJob> bg_batch;
    const bool allow_bg = bg_aco_enabled_ && bg_aco_workers_running_ && (steady_3d_frames_ >= 6u);
    size_t bg_cur_outstanding = 0u;
    if (allow_bg) {
        pthread_mutex_lock(&bg_aco_mtx_);
        bg_cur_outstanding = bg_aco_outstanding_;
        pthread_mutex_unlock(&bg_aco_mtx_);
    }
    bool classify = !zero_omit && allow_bg;
#ifndef MARIACHII_PUBLIC_BUILD
    classify |= MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy);
#endif
    size_t kept = 0;
    if (classify) for (auto& job : jobs) {
        bool defer_bg = false;
        const bool is_color_or_depth =
            (job.color_att_count > 0u) || (job.depth_fmt != VK_FORMAT_UNDEFINED);
        const auto* cp = pipe_cache_.FindById(job.pipeline_id);
        const bool gpl_ready = (job.kind == shader::PipelineCache::PendingAcoKind::Graphics) &&
                               pipe_cache_.IsGplFastLinkReady(job);
        if (!zero_omit && allow_bg && (bg_cur_outstanding + bg_batch.size()) < 128u && !job.is_swapchain &&
            is_color_or_depth) {
            if (cp != nullptr && !cp->has_ssbo_write) {
                if (job.kind == shader::PipelineCache::PendingAcoKind::Graphics &&
                    job.gs_gpu_va == 0ull && job.tcs_gpu_va == 0ull &&
                    ((job.color_att_count > 0u && !job.gfx_pair.fs_spirv.empty()) ||
                     (job.color_att_count == 0u && job.depth_fmt != VK_FORMAT_UNDEFINED)) &&
                    !job.gfx_pair.uses_render_area && !job.gfx_pair.uses_rescaling &&
                    !job.gfx_pair.xfb_raster_discard && job.gfx_pair.xfb_layout_hash == 0ull &&
                    !job.gfx_pair.ptr_list_fill.valid && !gpl_ready) {
                    defer_bg = true;
                } else if (job.kind == shader::PipelineCache::PendingAcoKind::Mesh &&
                           ((job.color_att_count > 0u && !job.mesh_bundle.fs_spirv.empty()) ||
                            (job.color_att_count == 0u && job.depth_fmt != VK_FORMAT_UNDEFINED)) &&
                           !job.mesh_bundle.uses_render_area && !job.mesh_bundle.uses_rescaling) {
                    defer_bg = true;
                }
            }
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ShaderPolicy)) {
            uint32_t sflags = 0u;
            if (cp != nullptr && cp->has_ssbo_write) sflags |= hot::kHotShaderFlagHasSsboWrite;
            if (gpl_ready) sflags |= hot::kHotShaderFlagGplReady;
            if (job.kind == shader::PipelineCache::PendingAcoKind::Mesh) sflags |= hot::kHotShaderFlagIsMesh;
            bool hot_ok = false;
            uint32_t decision = 0u;
            MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ShaderPolicy, hot::HotShaderOps,
                                       hot::HotReaderId::RenderThread, should_defer_bg_aco,
                                       hot_ok, decision, job.vs_gpu_va, job.fs_gpu_va,
                                       job.color_att_count, sflags);
            if (hot_ok) {
                if (decision == 1u) {
                    defer_bg = false;
                } else if (decision == 2u && !zero_omit && allow_bg && !job.is_swapchain && is_color_or_depth &&
                           cp != nullptr && !cp->has_ssbo_write) {
                    defer_bg = true;
                }
            }
        }
#endif
        if (defer_bg) {
            bg_batch.push_back(std::move(job));
        } else {
            if (&jobs[kept] != &job) jobs[kept] = std::move(job);
            ++kept;
        }
    }
    if (classify) jobs.resize(kept);
    if (!bg_batch.empty()) {
        pthread_mutex_lock(&bg_aco_mtx_);
        if (!bg_aco_stop_) {
            for (auto& bj : bg_batch) {
                bg_aco_jobs_.push_back(std::move(bj));
                ++bg_aco_outstanding_;
            }
            bg_aco_outstanding_atomic_.store(bg_aco_outstanding_, std::memory_order_relaxed);
            pthread_cond_broadcast(&bg_aco_cv_);
        } else {
            for (auto& bj : bg_batch) jobs.push_back(std::move(bj));
        }
        pthread_mutex_unlock(&bg_aco_mtx_);
    }

    const uint32_t nj = static_cast<uint32_t>(jobs.size());
    if (nj == 0u) {
        promote_pending_bg();
        return;
    }

    // Signal active foreground shader compilation so GPU syncpoint waits do not spuriously
    // time out during multi-second cold-cache RADV ACO builds.
    sched::ScopedBlockingCompile fg_compile_guard(&sched::g_deadline_budget);

    // LPT (Longest Processing Time First) scheduling: start the largest SPIR-V shaders (e.g.
    // multi-megabyte HMMA compute shaders or 200 KB material shaders) immediately on Worker 0
    // so parallel CCX-1 workers finish smaller shaders concurrently without a tail stall.
    SortAcoJobs(jobs);
    uint32_t max_w = kMaxWorkers;
    uint64_t free_dm = UINT64_MAX, largest = UINT64_MAX;
#ifndef MARIACHII_HOST_BUILD
    if (platform::MemoryAccount::QueryImageHeadroom(free_dm, &largest)) {
        max_w = ForegroundCompilerLimit(max_w, free_dm, largest);
    } else {
        free_dm = 0u;
        max_w = 1u;
    }
#endif
    const bool can_upgrade = bg_aco_enabled_ && bg_aco_workers_running_;
    FirstBuildPolicy policy{can_upgrade ? HOT_PARAM(pso_tier0_fast) : 0u, HOT_PARAM(pso_tier0_min_kib), 0u};
    if (policy.mode == 2u && zero_omit && ctx_->has_pipeline_creation_cache_control && pipe_cache_.DriverCache()) {
        pthread_mutex_lock(&bg_aco_mtx_);
        policy.compute_budget = FastComputeBudget(free_dm, largest, bg_aco_tier1_outstanding_);
        pthread_mutex_unlock(&bg_aco_mtx_);
    }
    for (auto& j : jobs) j.allow_tier0 = policy.AllowFast(j);
    if (early_active && max_w < kMaxWorkers)
        max_w = max_w > early_active ? max_w - early_active : 1u;

    std::vector<shader::CompiledPipeline> built(nj);
    std::vector<uint8_t> ok_flags(nj, 0u);
    std::vector<uint8_t> oom_flags(nj, 0u);
    const auto compile = [&](uint32_t ji) {
        bool toom = false;
        const bool ok = pipe_cache_.CompilePendingAco(jobs[ji], &built[ji], &toom);
        if (ok && !(built[ji].is_tier0 && can_upgrade)) jobs[ji].ReleaseCompiledInputs();
        ok_flags[ji] = ok ? 1u : 0u;
        oom_flags[ji] = toom ? 1u : 0u;
    };

    // Compute has no GPL dependencies. Let the largest eligible compute job
    // share the stage-library pass, keeping at least one worker for graphics.
    // Publish both passes together, in the original sorted order, even on OOM.
    uint32_t first_link = 0u;
    if (max_w >= 2u) {
        std::vector<shader::PipelineCache::GplStageTask> stage_tasks;
        pipe_cache_.CollectUniqueGplStageTasks(jobs.data(), nj, &stage_tasks);
        if (!stage_tasks.empty() && jobs.front().kind == shader::PipelineCache::PendingAcoKind::Compute &&
            !jobs.front().oom_retries && (jobs.front().allow_tier0 ||
                Tier0Worthwhile(jobs.front().cs_out.spirv.size(), 128u)))
            first_link = 1u;
        const uint32_t ns = static_cast<uint32_t>(stage_tasks.size()) + first_link;
        if (ns >= 2u) {
            struct StageCtx {
                const shader::PipelineCache* cache;
                const shader::PipelineCache::PendingAcoJob* jobs;
                const shader::PipelineCache::GplStageTask* tasks;
                decltype(compile)& build;
                uint32_t first_link, count;
                std::atomic<uint32_t> next_task{0u};
            } sctx{&pipe_cache_, jobs.data(), stage_tasks.data(), compile, first_link, ns, {0u}};
            RunParallelExact(
                ns, max_w,
                [](uint32_t, uint32_t, uint32_t, void* u) {
                    auto* c = static_cast<StageCtx*>(u);
                    for (;;) {
                        const uint32_t ti = c->next_task.fetch_add(1u, std::memory_order_relaxed);
                        if (ti >= c->count) break;
                        if (ti < c->first_link) {
                            c->build(ti);
                            continue;
                        }
                        const auto& t = c->tasks[ti - c->first_link];
                        bool toom = false;
                        (void)c->cache->ExecuteGplStageTask(t, c->jobs[t.job_index], &toom);
                    }
                },
                &sctx);
        }
    }

    struct AcoCtx {
        decltype(compile)& build;
        uint32_t count;
        std::atomic<uint32_t> next_job;
    } actx{compile, nj, {first_link}};
    RunParallelExact(
        nj - first_link, max_w,
        [](uint32_t, uint32_t, uint32_t, void* u) {
            auto* c = static_cast<AcoCtx*>(u);
            for (;;) {
                const uint32_t ji = c->next_job.fetch_add(1u, std::memory_order_relaxed);
                if (ji >= c->count) break;
                c->build(ji);
            }
        },
        &actx);

    for (uint32_t ji = 0u; ji < nj; ++ji) {
        const bool ok = (ok_flags[ji] != 0u);
        const bool need_t1 = ok && built[ji].is_tier0 && bg_aco_workers_running_ && bg_aco_enabled_;
        if (need_t1) {
            shader::PipelineCache::PendingAcoJob upgrade_job = std::move(jobs[ji]);
            shader::PipelineCache::PendingAcoJob commit_meta{};
            commit_meta.kind = upgrade_job.kind;
            commit_meta.pipeline_id = upgrade_job.pipeline_id;
            commit_meta.vs_gpu_va = upgrade_job.vs_gpu_va;
            commit_meta.tcs_gpu_va = upgrade_job.tcs_gpu_va;
            commit_meta.tes_gpu_va = upgrade_job.tes_gpu_va;
            commit_meta.gs_gpu_va = upgrade_job.gs_gpu_va;
            commit_meta.fs_gpu_va = upgrade_job.fs_gpu_va;
            commit_meta.async_tag = upgrade_job.async_tag;
            std::memcpy(commit_meta.workgroup, upgrade_job.workgroup, sizeof(commit_meta.workgroup));
            pipe_cache_.CommitPendingAco(std::move(commit_meta), std::move(built[ji]), true, false);
            EnqueueTier1Upgrade(std::move(upgrade_job));
        } else {
            pipe_cache_.CommitPendingAco(std::move(jobs[ji]), std::move(built[ji]),
                                         ok, oom_flags[ji] != 0u);
        }
    }
    promote_pending_bg();
}

uint32_t ParallelRecorder::ResolveSwitch2Pipeline(const uint8_t* fastmem_base,
                                                  uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                                  uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                  void* user,
                                                  const uint32_t* vtx_attrib_regs,
                                                  const uint32_t* vb_stride,
                                                  uint32_t topology,
                                                  uint32_t draw_flags,
                                                  bool is_swapchain,
                                                  const DrawResources* dr,
                                                  uint32_t color_att_count,
                                                  VkFormat color_fmt_override,
                                                  const VkFormat* color_fmts,
                                                  VkFormat depth_fmt,
                                                  bool allow_async,
                                                  uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user),
                                                  uint8_t msaa_samples,
                                                  bool zeta_has_stencil) {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const bool is_mesh_early = (dr != nullptr && dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0);
    if (!initialized_ || vs_gpu_va == 0 || (is_mesh_early && fs_gpu_va == 0 && att_cnt > 0u)) return 0;
    const DrawRenderState* st_p = dr ? &dr->State() : nullptr;
    const DrawMeshInfo* mi_p = (dr && dr->mesh) ? dr->mesh : nullptr;
    const VkFormat eff_depth_fmt = depth_fmt;
    const VkFormat target_fmt = (color_fmt_override != VK_FORMAT_UNDEFINED)
                                    ? color_fmt_override
                                    : ((is_swapchain || !ctx_->has_swapchain) ? rt_format_ : VK_FORMAT_R16G16B16A16_SFLOAT);
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts != nullptr) ? color_fmts[ai] : target_fmt;
    }
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool is_mesh = (dr != nullptr && dr->is_mesh_draw && mi_p != nullptr && mi_p->mesh_gpu_va != 0);
    const DrawTessInfo* ti_p = (!is_mesh && dr != nullptr && dr->tess != nullptr) ? dr->tess : nullptr;
    const bool has_tess = (ti_p != nullptr && ti_p->tcs_gpu_va != 0ull && ti_p->tes_gpu_va != 0ull &&
                           ctx_ != nullptr && ctx_->has_tessellation_shader);
    const uint64_t tcs_gpu_va = has_tess ? ti_p->tcs_gpu_va : 0ull;
    const uint64_t tes_gpu_va = has_tess ? ti_p->tes_gpu_va : 0ull;
    const uint32_t tess_params = has_tess ? ti_p->tess_params : 0u;
    const uint32_t patch_vertices = has_tess ? ti_p->patch_vertices : 0u;
    const uint64_t gs_gpu_va = (dr != nullptr && !is_mesh) ? dr->gs_gpu_va : 0ull;
    const bool dyn_topo = (dyn13 && !is_mesh && gs_gpu_va == 0 && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state && !is_mesh);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((dr != nullptr || eds3_blend) ? (draw_flags & 0x80000400u)
                                                                           : (draw_flags & 0xFFFFF408u))
                                          : (draw_flags & 0xFFFFFFFEu);
    const bool eff_zeta_has_stencil =
        zeta_has_stencil && eff_depth_fmt != VK_FORMAT_UNDEFINED &&
        eff_depth_fmt != VK_FORMAT_D16_UNORM && eff_depth_fmt != VK_FORMAT_D32_SFLOAT;
    const uint32_t raw_stencil_st = st_p ? st_p->stencil_state : 0u;
    const uint32_t stencil_st = eff_zeta_has_stencil ? raw_stencil_st : (raw_stencil_st & 0xFE000000u);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u) | 0x08000000u;
    const uint32_t key_stencil = dyn13 ? (stencil_st & stencil_static_mask) : stencil_st;
    // Points need their own variant (fixed PointSize); lines match RADV topology class;
    // PATCH_LIST without tessellation clamps to TRIANGLE_LIST.
    auto topo_class_key = [](uint32_t t) -> uint32_t {
        if (t == 0u) return 0xFu;
        if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
        return 0u;
    };
    const uint32_t eff_topo = has_tess ? 14u : ((topology == 14u) ? 4u : topology);
    const uint32_t key_topo = dyn_topo ? topo_class_key(eff_topo) : eff_topo;
    uint32_t used_streams = 0u;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr && !is_mesh) {
        for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf < kMaxVbStreams) used_streams |= (1u << buf);
        }
    }
    const uint16_t inst_mask = (st_p && !dyn_vi)
                                   ? static_cast<uint16_t>(st_p->vb_instanced_mask & (is_mesh ? 0xFFFFu : used_streams))
                                   : 0u;
    const uint32_t cmask_packed = st_p ? st_p->color_mask_packed : 0xFFFFFFFFu;
    const uint32_t key_cmask = eds3_cmask ? 0u : cmask_packed;
    uint64_t vh = (dr && dr->f2i_nan_indefinite ? (1ull << 61) : 0ull) |
                  key_topo | (static_cast<uint64_t>(key_draw_flags) << 8) |
                  (static_cast<uint64_t>(att_cnt) << 56) |
                  (is_swapchain ? (1ull << 62) : 0ull);
    if (st_p != nullptr && st_p->vp_transform_enabled == 0u) {
        vh ^= 0x56505452414E53ull;
    }
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        vh ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    if (eff_samples > 1u) {
        vh ^= static_cast<uint64_t>(eff_samples) * 0x4D5341419E3779B9ull;
    }
    vh ^= (static_cast<uint64_t>(inst_mask) * 0x94d049bb133111ebull) ^
          (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
          (static_cast<uint64_t>(target_fmt) * 0x9e3779b97f4a7c15ull) ^
          (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull);
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        vh = (vh * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (st_p != nullptr && !eds3_blend) {
            vh = (vh * 1315423911ull) ^ static_cast<uint64_t>(st_p->rt_blend[ai]);
        }
    }
    if (topology == 0u && st_p != nullptr) {
        uint32_t ps_bits;
        std::memcpy(&ps_bits, &st_p->point_size, sizeof(ps_bits));
        vh ^= static_cast<uint64_t>(ps_bits) * 0xd6e8feb86659fd93ull;
    }
    if (is_mesh) {
        vh ^= (mi_p->task_gpu_va * 0x94d049bb133111ebull) ^ (mi_p->mesh_gpu_va * 0x517cc1b727220a95ull) ^
              (static_cast<uint64_t>(mi_p->mesh_regs[0]) << 17) ^ (static_cast<uint64_t>(mi_p->mesh_regs[1]) << 33) ^
              (static_cast<uint64_t>(mi_p->mesh_regs[2]) << 49) ^ 0x4D455348ull;
    } else {
        if (has_tess) {
            const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
            const uint32_t eff_pv = std::clamp(patch_vertices, 1u, max_patch);
            vh ^= (tcs_gpu_va * 0x94d049bb133111ebull) ^
                  (tes_gpu_va * 0x2545f4914f6cdd1dull) ^
                  (static_cast<uint64_t>(tess_params) << 20) ^
                  (static_cast<uint64_t>(eff_pv) << 40) ^ 0x54455353ull;
        }
        if (gs_gpu_va != 0) {
            vh ^= gs_gpu_va * 0x517cc1b727220a95ull;
        }
    }
    const bool has_xfb = (!is_mesh && dr != nullptr && dr->xfb != nullptr && ctx_ != nullptr && ctx_->has_transform_feedback);
    if (has_xfb) {
        vh ^= dr->xfb->layout_hash * 0x94d049bb133111ebull ^
              (dr->xfb->raster_discard ? 0x58464252ull : 0x58464231ull);
    }
    const bool has_hle_dp = (dr != nullptr && (dr->hle_bv_off != UINT32_MAX || dr->hle_bi_off != UINT32_MAX));
    if (has_hle_dp) {
        vh ^= (static_cast<uint64_t>(dr->hle_cb_bank) << 48) ^
              (static_cast<uint64_t>(dr->hle_bv_off) * 0x9e3779b97f4a7c15ull) ^
              (static_cast<uint64_t>(dr->hle_bi_off) * 0xbf58476d1ce4e5b9ull) ^ 0x484C454450ull;
    }
    if (dyn_vi) {
        vh ^= tegra::PackVtxAttribTypeKey(vtx_attrib_regs) * 0x9e3779b97f4a7c15ull;
    } else if (vtx_attrib_regs != nullptr && vb_stride != nullptr && !is_mesh) {
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
            if ((used_streams & (1u << s)) != 0u) vh = (vh * 1315423911ull) ^ vb_stride[s];
        }
        for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg != 0 && ((reg >> 6) & 1u) == 0 && (reg & 0x1Fu) < kMaxVbStreams) {
                vh = (vh * 1315423911ull) ^ (reg + a);
            }
        }
    }
    const auto lookup = sw2_pipes_.Begin({vs_gpu_va, fs_gpu_va, vh}, wsi_frames_presented_);
    if (!lookup.compile) return lookup.pipeline;
    const uint64_t vs_cpu_va = translate_va ? translate_va(vs_gpu_va, user) : vs_gpu_va;
    const uint64_t tcs_cpu_va = (tcs_gpu_va != 0 && translate_va) ? translate_va(tcs_gpu_va, user) : tcs_gpu_va;
    const uint64_t tes_cpu_va = (tes_gpu_va != 0 && translate_va) ? translate_va(tes_gpu_va, user) : tes_gpu_va;
    const uint64_t gs_cpu_va = (gs_gpu_va != 0 && translate_va) ? translate_va(gs_gpu_va, user) : gs_gpu_va;
    const uint64_t fs_cpu_va = (fs_gpu_va != 0 && translate_va) ? translate_va(fs_gpu_va, user) : fs_gpu_va;
    const bool is_maxwell_gfx = (!is_mesh && dr && dr->is_maxwell_sass);
    if (is_mesh) {
        const uint64_t task_c = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                    ? translate_va(mi_p->task_gpu_va, user) : 0ull;
        const uint64_t mesh_c = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
        if (task_c != 0ull) RecordShaderCodeStamp(mi_p->task_gpu_va, task_c, fastmem_base, translate_va, user, false, false);
        RecordShaderCodeStamp(mi_p->mesh_gpu_va, mesh_c, fastmem_base, translate_va, user, false, false);
    } else {
        RecordShaderCodeStamp(vs_gpu_va, vs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (tcs_gpu_va != 0ull) RecordShaderCodeStamp(tcs_gpu_va, tcs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (tes_gpu_va != 0ull) RecordShaderCodeStamp(tes_gpu_va, tes_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
        if (gs_gpu_va != 0ull) RecordShaderCodeStamp(gs_gpu_va, gs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
    }
    if (fs_gpu_va != 0ull) RecordShaderCodeStamp(fs_gpu_va, fs_cpu_va, fastmem_base, translate_va, user, false, is_maxwell_gfx);
    const uint64_t tic_cpu = (dr && dr->tic_pool_va != 0 && translate_va) ? translate_va(dr->tic_pool_va, user) : 0ull;
    shader::ShaderEnvContext env_ctx{};
    env_ctx.fastmem_base = fastmem_base;
    env_ctx.translate_va = translate_va;
    env_ctx.translate_user = user;
    env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull) ? (fastmem_base + tic_cpu) : nullptr;
    env_ctx.tic_pool_gpu_va = dr ? dr->tic_pool_va : 0ull;
    env_ctx.depth_zero_to_one = ((draw_flags >> 10) & 1u) != 0;
    env_ctx.f2i_nan_indefinite = dr && dr->f2i_nan_indefinite;
    env_ctx.ir_scratch = sync_ir_scratch_.get();
    env_ctx.split_descriptor_sets = ((is_mesh || (gs_gpu_va == 0 && !has_tess && !has_xfb)) &&
                                     !(dr && dr->is_maxwell_sass) && ctx_ != nullptr &&
                                     ctx_->has_gpl_fast_link && ctx_->has_vk13_dyn_state &&
                                     ctx_->has_vertex_input_dynamic_state &&
                                     ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask &&
                                     ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage);
    env_ctx.y_negate = ((draw_flags >> 31) & 1u) != 0;
    env_ctx.viewport_scale_offset_enabled = (st_p == nullptr || st_p->vp_transform_enabled != 0u);
    env_ctx.abi.dynamic_vertex_input = ctx_ && ctx_->has_vertex_input_dynamic_state;
    env_ctx.abi.dynamic_blend = ctx_ && ctx_->has_eds3_color_blend_enable && ctx_->has_eds3_color_blend_equation;
    env_ctx.topology = topology;
    env_ctx.tess_params = tess_params;
    env_ctx.patch_vertices = patch_vertices;
    if (st_p != nullptr) env_ctx.point_size = st_p->point_size;
    if (has_hle_dp) {
        env_ctx.has_hle_draw_params = true;
        env_ctx.hle_cb_bank = dr->hle_cb_bank;
        env_ctx.hle_bv_off = dr->hle_bv_off;
        env_ctx.hle_bi_off = dr->hle_bi_off;
    }
    if (vtx_attrib_regs != nullptr && !is_mesh) {
        env_ctx.has_vtx_attribs = true;
        std::memcpy(env_ctx.vtx_attrib_regs, vtx_attrib_regs, sizeof(env_ctx.vtx_attrib_regs));
    }
    if (has_xfb) {
        env_ctx.has_xfb = true;
        env_ctx.xfb_raster_discard = (dr->xfb->raster_discard != 0u);
        env_ctx.xfb_layout_hash = dr->xfb->layout_hash;
        std::memcpy(env_ctx.xfb_stream, dr->xfb->stream, sizeof(env_ctx.xfb_stream));
        std::memcpy(env_ctx.xfb_varying_count, dr->xfb->varying_count, sizeof(env_ctx.xfb_varying_count));
        std::memcpy(env_ctx.xfb_stride, dr->xfb->stride, sizeof(env_ctx.xfb_stride));
        std::memcpy(env_ctx.xfb_layout, dr->xfb->layout, sizeof(env_ctx.xfb_layout));
    }
    uint64_t cbuf_guest_va[5][18]{};
    if (has_tess) {
        for (uint32_t ts = 0u; ts < 2u; ++ts) {
            const uint32_t est = 3u + ts;
            uint32_t cm = ti_p->cb_valid_mask[ts] | ti_p->cb_guest_mask[ts];
            while (cm != 0u) {
                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1u;
                if (cb >= 18u) continue;
                const uint32_t bit = 1u << cb;
                const uint32_t sz = ti_p->cb_size[ts][cb];
                const uint8_t* hptr = ((ti_p->cb_valid_mask[ts] & bit) != 0u && sz > 0u)
                                          ? TryMapCbufHostPtr(ti_p->cb_host_va[ts][cb], 0u, sz)
                                          : nullptr;
                if (hptr != nullptr) {
                    env_ctx.cbuf_ptrs[est][cb] = hptr;
                    env_ctx.cbuf_sizes[est][cb] = sz;
                } else if ((ti_p->cb_guest_mask[ts] & bit) != 0u && ti_p->cb_guest_va[ts][cb] >= 0x100000ull && translate_va != nullptr) {
                    const uint64_t ccpu = translate_va(ti_p->cb_guest_va[ts][cb], user);
                    if (ccpu >= 0x100000ull && ccpu < 0x4000000000ull) {
                        env_ctx.cbuf_ptrs[est][cb] = fastmem_base + ccpu;
                        env_ctx.cbuf_sizes[est][cb] = sz > 0u ? sz : 256u;
                        cbuf_guest_va[est][cb] = ti_p->cb_guest_va[ts][cb];
                    }
                }
            }
        }
    }
    if (dr != nullptr && dr->cbufs != nullptr) {
        const DrawCbufBlock* blk = dr->cbufs;
        for (uint32_t st = 0; st < 3u; ++st) {
            uint32_t cm = blk->valid_mask[st] | blk->guest_mask[st];
            while (cm != 0) {
                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1u;
                if (cb >= 18u) continue;
                const uint32_t bit = 1u << cb;
                const auto& ce = blk->Entry(st, cb);
                const uint8_t* hptr = ((blk->valid_mask[st] & bit) != 0 && ce.size > 0)
                                          ? TryMapCbufHostPtr(ce.host_va, 0u, ce.size)
                                          : nullptr;
                if (hptr != nullptr) {
                    env_ctx.cbuf_ptrs[st][cb] = hptr;
                    env_ctx.cbuf_sizes[st][cb] = ce.size;
                } else if ((blk->guest_mask[st] & bit) != 0 && ce.guest_va >= 0x100000ull && translate_va != nullptr) {
                    const uint64_t ccpu = translate_va(ce.guest_va, user);
                    if (ccpu >= 0x100000ull && ccpu < 0x4000000000ull) {
                        env_ctx.cbuf_ptrs[st][cb] = fastmem_base + ccpu;
                        env_ctx.cbuf_sizes[st][cb] = ce.size > 0 ? ce.size : 256u;
                        cbuf_guest_va[st][cb] = ce.guest_va;
                    }
                }
            }
        }
    }
    if (dr != nullptr) {
        env_ctx.is_maxwell_sass = dr->is_maxwell_sass;
        if (dr->is_maxwell_sass) {
            env_ctx.tex_cb_slot = (dr->tex_cb_slot != 0u && dr->tex_cb_slot < 18u) ? dr->tex_cb_slot : 2u;
            env_ctx.has_tex_cb_slot = true;
        } else if (open_source_driver_) {
            env_ctx.is_proprietary_driver = false;
            if (env_ctx.cbuf_ptrs[0][17] != nullptr && dr->tex_cb_slot != 2u) {
                env_ctx.tex_cb_slot = dr->tex_cb_slot;
                env_ctx.has_tex_cb_slot = true;
            }
        }
    }
    if (allow_async && async_workers_running_ && translate_va_ts != nullptr) {
        // A current draw needs reflection before binding its resources. Waiting
        // only for ACO would leave Stage A queued with no pipeline ID for this draw.
        const bool bg_stage_a = !HOT_PARAM(pso_zero_omission) &&
                                bg_aco_enabled_ && (steady_3d_frames_ >= 6u) &&
                                !is_swapchain && (gs_gpu_va == 0ull) && !has_tess && !has_xfb &&
                                ((att_cnt > 0u && fs_gpu_va != 0ull) ||
                                 (att_cnt == 0u && eff_depth_fmt != VK_FORMAT_UNDEFINED));
        pthread_mutex_lock(&async_mtx_);
        const bool can_queue = !async_stop_ &&
                               ((async_sync_outstanding_ + async_bg_outstanding_) < 512u);
        pthread_mutex_unlock(&async_mtx_);
        // On saturation, compile on this thread while the worker drains queued jobs.
        if (can_queue) {
            AsyncCompileJob job{};
            job.sw2_idx = lookup.index;
            job.is_mesh = is_mesh;
            job.is_swapchain = is_swapchain;
            job.sync_required = !bg_stage_a;
            job.fastmem_base = fastmem_base;
            job.translate_va_ts = translate_va_ts;
            job.user = user;
            job.vs_gpu_va = vs_gpu_va;
            job.tcs_gpu_va = tcs_gpu_va;
            job.tes_gpu_va = tes_gpu_va;
            job.gs_gpu_va = gs_gpu_va;
            job.fs_gpu_va = fs_gpu_va;
            job.vs_cpu_va = vs_cpu_va;
            job.tcs_cpu_va = tcs_cpu_va;
            job.tes_cpu_va = tes_cpu_va;
            job.gs_cpu_va = gs_cpu_va;
            job.fs_cpu_va = fs_cpu_va;
            job.tess_params = tess_params;
            job.patch_vertices = patch_vertices;
            job.tic_pool_ptr = env_ctx.tic_pool_ptr;
            job.tic_pool_gpu_va = env_ctx.tic_pool_gpu_va;
            job.topology = topology;
            job.draw_flags = draw_flags;
            job.point_size = env_ctx.point_size;
            job.has_hle_draw_params = env_ctx.has_hle_draw_params;
            job.hle_cb_bank = env_ctx.hle_cb_bank;
            job.hle_bv_off = env_ctx.hle_bv_off;
            job.hle_bi_off = env_ctx.hle_bi_off;
            if (vtx_attrib_regs != nullptr && !is_mesh) {
                job.has_vtx_attribs = true;
                std::memcpy(job.vtx_attrib_regs, vtx_attrib_regs, sizeof(job.vtx_attrib_regs));
            }
            if (vb_stride != nullptr && !is_mesh) {
                job.has_vb_stride = true;
                std::memcpy(job.vb_stride, vb_stride, sizeof(job.vb_stride));
            }
            job.target_fmt = target_fmt;
            job.att_cnt = att_cnt;
            std::memcpy(job.att_fmts, att_fmts, sizeof(job.att_fmts));
            if (dr != nullptr) {
                job.has_rt_blend = true;
                std::memcpy(job.rt_blend, st_p->rt_blend, sizeof(job.rt_blend));
                job.f2i_nan_indefinite = dr->f2i_nan_indefinite;
                job.vp_transform_enabled = env_ctx.viewport_scale_offset_enabled;
                job.tex_cb_slot = dr->tex_cb_slot;
                job.is_maxwell_sass = dr->is_maxwell_sass;
            }
            if (has_xfb) {
                job.has_xfb = true;
                job.xfb_raster_discard = env_ctx.xfb_raster_discard;
                job.xfb_layout_hash = env_ctx.xfb_layout_hash;
                std::memcpy(job.xfb_stream, env_ctx.xfb_stream, sizeof(job.xfb_stream));
                std::memcpy(job.xfb_varying_count, env_ctx.xfb_varying_count, sizeof(job.xfb_varying_count));
                std::memcpy(job.xfb_stride, env_ctx.xfb_stride, sizeof(job.xfb_stride));
                std::memcpy(job.xfb_layout, env_ctx.xfb_layout, sizeof(job.xfb_layout));
            }
            job.inst_mask = inst_mask;
            job.cmask_packed = cmask_packed;
            job.stencil_st = stencil_st;
            job.eff_depth_fmt = eff_depth_fmt;
            job.msaa_samples = eff_samples;
            size_t total_cbuf = 0;
            const uint32_t job_st_lim = has_tess ? 5u : 3u;
            for (uint32_t st = 0; st < 5u; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    job.cbuf_off[st][cb] = UINT32_MAX;
                    job.cbuf_sz[st][cb] = 0u;
                    if (st < job_st_lim && env_ctx.cbuf_ptrs[st][cb] != nullptr && env_ctx.cbuf_sizes[st][cb] > 0u) {
                        const uint32_t csz = (env_ctx.cbuf_sizes[st][cb] <= 65536u)
                                                 ? env_ctx.cbuf_sizes[st][cb] : 65536u;
                        job.cbuf_off[st][cb] = static_cast<uint32_t>(total_cbuf);
                        job.cbuf_sz[st][cb] = csz;
                        total_cbuf += csz;
                    }
                }
            }
            if (total_cbuf > 0u) {
                uint8_t* raw = static_cast<uint8_t*>(std::calloc(1u, total_cbuf));
                if (!raw) {
                    sw2_pipes_.Retry(lookup.index, wsi_frames_presented_);
                    return 0u;
                }
                job.cbuf_blob.reset(raw);
                for (uint32_t st = 0; st < job_st_lim; ++st) {
                    for (uint32_t cb = 0; cb < 18u; ++cb) {
                        if (job.cbuf_off[st][cb] == UINT32_MAX || job.cbuf_sz[st][cb] == 0u) continue;
                        const size_t off = job.cbuf_off[st][cb];
                        const uint32_t csz = job.cbuf_sz[st][cb];
                        if (cbuf_guest_va[st][cb] != 0ull && translate_va != nullptr) {
                            uint32_t done = 0;
                            while (done < csz) {
                                const uint64_t gaddr = cbuf_guest_va[st][cb] + done;
                                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(gaddr & 0xFFFu);
                                const uint32_t take = (csz - done < pg_rem) ? (csz - done) : pg_rem;
                                const uint64_t pcpu = translate_va(gaddr, user);
                                if (pcpu < 0x100000ull || pcpu >= 0x4000000000ull) break;
                                if (!SafeReadGuestCpuBytes(fastmem_base, pcpu, raw + off + done, take,
                                                           safe_read_guest_cpu_, safe_read_guest_cpu_user_)) {
                                    std::memset(raw + off + done, 0, csz - done);
                                    break;
                                }
                                done += take;
                            }
                        } else {
                            std::memcpy(raw + off, env_ctx.cbuf_ptrs[st][cb], csz);
                        }
                    }
                }
            }
            if (is_mesh) {
                job.task_gpu_va = mi_p->task_gpu_va;
                job.mesh_gpu_va = mi_p->mesh_gpu_va;
                job.mesh_has_task = dr->mesh_has_task;
                job.mesh_regs[0] = mi_p->mesh_regs[0];
                job.mesh_regs[1] = mi_p->mesh_regs[1];
                job.mesh_regs[2] = mi_p->mesh_regs[2];
                if (mi_p->mesh_prim_hdr_va != 0 && translate_va) {
                    uint32_t ph_done = 0;
                    while (ph_done < 80u) {
                        const uint64_t ga = mi_p->mesh_prim_hdr_va + ph_done;
                        const uint32_t rem = 0x1000u - static_cast<uint32_t>(ga & 0xFFFu);
                        const uint32_t take = (80u - ph_done < rem) ? (80u - ph_done) : rem;
                        const uint64_t pcpu = translate_va(ga, user);
                        if (pcpu < 0x100000ull || pcpu >= 0x4000000000ull) break;
                        if (!SafeReadGuestCpuBytes(fastmem_base, pcpu, job.mesh_prim_hdr + ph_done, take,
                                                   safe_read_guest_cpu_, safe_read_guest_cpu_user_)) {
                            std::memset(job.mesh_prim_hdr + ph_done, 0, 80u - ph_done);
                            break;
                        }
                        ph_done += take;
                    }
                    if (ph_done > 0u) job.has_mesh_prim_hdr = true;
                }
                job.task_cpu_va = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                      ? translate_va(mi_p->task_gpu_va, user) : 0ull;
                job.mesh_cpu_va = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
            }
            pthread_mutex_lock(&async_mtx_);
            if (job.sync_required) {
                async_jobs_.push_back(std::move(job));
                ++async_sync_outstanding_;
            } else {
                async_bg_jobs_.push_back(std::move(job));
                ++async_bg_outstanding_;
            }
            async_outstanding_atomic_.store(async_sync_outstanding_ + async_bg_outstanding_, std::memory_order_relaxed);
            pthread_cond_broadcast(&async_cv_);
            pthread_mutex_unlock(&async_mtx_);
            return 0u;
        }
    }
    uint32_t pid = 0;
    bool retry = false;
    sched::ScopedBlockingCompile gfx_sass_compile_guard(&sched::g_deadline_budget);
    if (is_mesh) {
        env_ctx.mesh_regs[0] = mi_p->mesh_regs[0];
        env_ctx.mesh_regs[1] = mi_p->mesh_regs[1];
        env_ctx.mesh_regs[2] = mi_p->mesh_regs[2];
        if (mi_p->mesh_prim_hdr_va != 0 && translate_va) {
            const uint64_t ph_cpu = translate_va(mi_p->mesh_prim_hdr_va, user);
            if (ph_cpu >= 0x100000ull && ph_cpu < 0x4000000000ull) {
                env_ctx.mesh_prim_hdr_ptr = fastmem_base + ph_cpu;
            }
        }
        const uint64_t task_cpu = (dr->mesh_has_task && mi_p->task_gpu_va != 0 && translate_va)
                                      ? translate_va(mi_p->task_gpu_va, user) : 0ull;
        const uint64_t mesh_cpu = translate_va ? translate_va(mi_p->mesh_gpu_va, user) : mi_p->mesh_gpu_va;
        auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
            fastmem_base, task_cpu, mi_p->task_gpu_va, mesh_cpu, mi_p->mesh_gpu_va, fs_cpu_va, fs_gpu_va, &env_ctx);
        if (bundle.ok) {
            shader::CompiledPipeline rcp{};
            shader::PipelineCache::PendingAcoJob pjob{};
            if (pipe_cache_.ReflectSwitch2MeshPipeline(
                    mi_p->task_gpu_va, mi_p->mesh_gpu_va, fs_gpu_va, std::move(bundle), draw_flags,
                    target_fmt, att_cnt, cmask_packed, att_fmts,
                    st_p ? st_p->rt_blend : nullptr, stencil_st, eff_depth_fmt,
                    /*async_tag=*/false, &rcp, &pjob, eff_samples)) {
                bool is_new = false;
                const auto* cp = pipe_cache_.PublishCompiledPipeline(
                    std::move(rcp), mi_p->mesh_gpu_va, mi_p->task_gpu_va, fs_gpu_va, false, &is_new);
                if (cp != nullptr) {
                    pid = cp->pipeline_id;
                    if (is_new) {
                        pjob.pipeline_id = pid;
                        pjob.is_swapchain = is_swapchain;
                        pipe_cache_.EnqueuePendingAco(std::move(pjob));
                    }
                } else {
                    platform::Log("pipe_cache: Switch2 MESH Publish fail task=0x%llx mesh=0x%llx fs=0x%llx",
                                  static_cast<unsigned long long>(mi_p->task_gpu_va),
                                  static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                                  static_cast<unsigned long long>(fs_gpu_va));
                }
            } else {
                if (dbg_state_) dbg_state_->RecordCompileFail(2u, mi_p->mesh_gpu_va, fs_gpu_va, nullptr, "mesh_reflect_fail");
                platform::Log("pipe_cache: Switch2 MESH Reflect fail task=0x%llx mesh=0x%llx fs=0x%llx att=%u fmt=%u",
                              static_cast<unsigned long long>(mi_p->task_gpu_va),
                              static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              att_cnt, static_cast<unsigned>(target_fmt));
            }
        } else {
            retry = std::strstr(bundle.error, "bad_alloc") != nullptr;
            if (dbg_state_) dbg_state_->RecordCompileFail(2u, mi_p->mesh_gpu_va, fs_gpu_va, nullptr, bundle.error);
            platform::Log("pipe_cache: Switch2 MESH SPIR-V fail task=0x%llx mesh=0x%llx fs=0x%llx | %s",
                          static_cast<unsigned long long>(mi_p->task_gpu_va),
                          static_cast<unsigned long long>(mi_p->mesh_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va), bundle.error);
        }
    } else {
        auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fastmem_base, vs_cpu_va, vs_gpu_va, fs_cpu_va, fs_gpu_va, &env_ctx, gs_cpu_va, gs_gpu_va,
            tcs_cpu_va, tcs_gpu_va, tes_cpu_va, tes_gpu_va);
        if (pair.ok) {
            shader::CompiledPipeline rcp{};
            shader::PipelineCache::PendingAcoJob pjob{};
            if (pipe_cache_.ReflectSwitch2Pipeline(
                    vs_gpu_va, fs_gpu_va, std::move(pair), vtx_attrib_regs, vb_stride, topology, draw_flags,
                    target_fmt, att_cnt, inst_mask, cmask_packed, att_fmts,
                    st_p ? st_p->rt_blend : nullptr, stencil_st, eff_depth_fmt, gs_gpu_va,
                    /*async_tag=*/false, &rcp, &pjob,
                    tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices, eff_samples)) {
                bool is_new = false;
                const auto* cp = pipe_cache_.PublishCompiledPipeline(
                    std::move(rcp), vs_gpu_va, gs_gpu_va, fs_gpu_va, false, &is_new,
                    tcs_gpu_va, tes_gpu_va);
                if (cp != nullptr) {
                    pid = cp->pipeline_id;
                    if (is_new) {
                        pjob.pipeline_id = pid;
                        pjob.is_swapchain = is_swapchain;
                        pipe_cache_.EnqueuePendingAco(std::move(pjob));
                    }
                } else {
                    platform::Log("pipe_cache: Switch2 Publish fail vs=0x%llx gs=0x%llx fs=0x%llx",
                                  static_cast<unsigned long long>(vs_gpu_va),
                                  static_cast<unsigned long long>(gs_gpu_va),
                                  static_cast<unsigned long long>(fs_gpu_va));
                }
            } else {
                if (dbg_state_) dbg_state_->RecordCompileFail(1u, vs_gpu_va, fs_gpu_va, nullptr, "gfx_reflect_fail");
                platform::Log("pipe_cache: Switch2 Reflect fail vs=0x%llx gs=0x%llx fs=0x%llx att=%u fmt=%u",
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(gs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              att_cnt, static_cast<unsigned>(target_fmt));
            }
        } else {
            retry = std::strstr(pair.error, "bad_alloc") != nullptr;
            if (dbg_state_) dbg_state_->RecordCompileFail(1u, vs_gpu_va, fs_gpu_va, nullptr, pair.error);
            platform::Log("pipe_cache: Switch2 SPIR-V pair fail vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx | %s",
                          static_cast<unsigned long long>(vs_gpu_va),
                          static_cast<unsigned long long>(tcs_gpu_va),
                          static_cast<unsigned long long>(tes_gpu_va),
                          static_cast<unsigned long long>(gs_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va), pair.error);
        }
    }
    if (!pid) {
        // Bound retries per key per frame (immediate next frame for bad_alloc,
        // exponential backoff for other failures) instead of permanently poisoning pipeline=0.
        if (retry) sw2_pipes_.Retry(lookup.index, wsi_frames_presented_ + 1);
        else sw2_pipes_.FailPermanent(lookup.index);
    } else {
        sw2_pipes_.Publish(lookup.index, pid);
    }
    return pid;
}

} // namespace mariachii::gpu

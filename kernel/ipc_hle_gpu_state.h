// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "gpu/stage1_front.h"
#include "kernel/vi_work.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <pthread.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mariachii::gpu {
struct GeometryPlan;
}

namespace mariachii::memory {
struct FaultStats;
}

namespace mariachii::kernel {

struct VertexPreflight;

struct IpcHleGpuState {
    IpcHleGpuState();
    ~IpcHleGpuState();
    IpcHleGpuState(const IpcHleGpuState&) = delete;
    IpcHleGpuState& operator=(const IpcHleGpuState&) = delete;

    struct GpuOnlyRegion {
        uint64_t gpu_va = 0;
        uint64_t end_va = 0;
    };
    static constexpr size_t kMaxGpuOnlyRegions = 256;
    GpuOnlyRegion gpu_only_regions_[kMaxGpuOnlyRegions]{};
    std::atomic<size_t> gpu_only_region_count_{0};
    std::atomic<uint64_t> syncpt_rw_va_{0};
    std::atomic<uint64_t> syncpt_ro_va_{0};
    std::atomic<uint32_t> syncpt_count_{0};
    std::atomic<uint32_t> syncpt_req_ev_{0};
    std::atomic<uint32_t> syncpt_notify_ev_{0};
    static constexpr uint32_t kMaxSyncpoints = 288u;
    uint32_t host1x_submitted_syncpt_[kMaxSyncpoints]{};
    static constexpr uint32_t kGpuSyncptBase = 1u;
    static constexpr uint32_t kGpuSyncptCount = 24u; // syncpts 1..24 (NVDEC=30, VIC=31, VDEC=172..187, VI2=190)
    static constexpr uint32_t kGpuSyncptEnd = kGpuSyncptBase + kGpuSyncptCount;
    static constexpr bool IsGpuSyncpt(uint32_t sp) { return sp >= kGpuSyncptBase && sp < kGpuSyncptEnd; }
    static constexpr uint32_t kVi2ReleaseSyncpt = 190u;      // <192: 32-bit NVN/Host1x release syncpt (mode=0)
    static constexpr uint32_t kOunceVi2ReleaseSyncpt = 192u; // >=192: 64-bit timeline syncpt for OunceVK (mode=1)
    pthread_mutex_t syncpt_mirror_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint32_t syncpt_mirrored_vals_[kMaxSyncpoints]{};
    uint32_t nx2_gpu_events_[32]{};
    uint32_t nx2_syncpt_events_[32]{};
    std::atomic<uint64_t> gpu_syncpt_ev_bits_[16]{};


    struct NvMapEntry {
        uint32_t handle = 0;
        uint32_t size = 0;
        uint64_t guest_va = 0;
        uint64_t gpu_iova = 0;
    };
    static constexpr size_t kMaxNvMaps = 1024;
    NvMapEntry nvmaps_[kMaxNvMaps]{};
    uint32_t next_nvmap_handle_ = 1;
    uint64_t next_gpu_iova_ = 0x100000000ull;
    uint64_t as_va_start_ = 0x04000000ull;
    uint64_t as_va_split_ = 0x100000000ull;
    uint64_t as_va_end_ = 0x10000000000ull;
    bool as_has_big_pages_ = true;
    bool nv_is_ounce_d8_ = false;
    struct NvAsState {
        uint64_t va_start = 0x04000000ull;
        uint64_t va_split = 0x100000000ull;
        uint64_t va_end = 0x10000000000ull;
        uint32_t big_page_size = 0x20000u;
        bool has_big_pages = true;
        bool shim_reserved = false;
    };
    std::unordered_map<uint32_t, NvAsState> nv_as_state_;
    std::unordered_map<uint32_t, uint32_t> nv_ch_syncpt_;
    std::unordered_map<uint64_t, uint32_t> nv_query_events_;
    uint32_t nv_ch_syncpt_rr_ = 0;
    uint32_t syncpoints_[kMaxSyncpoints]{};
    struct GpuMemReg {
        uint32_t handle = 0;
        uint64_t cpu_va = 0;
        uint64_t size = 0;
    };
    struct GpuVaMap {
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t size = 0;
        uint32_t handle = 0;
        uint64_t mem_offset = 0;
        uint32_t alloc_flags = 0;
        uint32_t map_flags = 0;
        uint32_t heap_mask = 0;
        uint8_t nvmap_kind = 0;
        uint8_t is_implicit = 0; // 1 = nx2:gpu cmd=101 identity fallback (never overrides explicit maps)
    };
    static constexpr size_t kMaxGpuRegs = 8192;
    static constexpr size_t kMaxGpuMaps = 32768;
    static constexpr size_t kGpuRegHashSize = 16384;
    static constexpr size_t kGpuMapBuckets = 4096;
    static constexpr size_t kMaxGpuMapNodes = 262144;
    static constexpr size_t kMaxBigGpuMaps = 512;
    struct GpuMapNode {
        uint32_t map_idx = 0;
        int32_t next = -1;
    };
    GpuMemReg gpu_regs_[kMaxGpuRegs]{};
    size_t gpu_reg_count_ = 0;
    int32_t gpu_reg_hash_[kGpuRegHashSize]{};
    GpuVaMap gpu_maps_[kMaxGpuMaps]{};
    std::atomic<uint8_t> gpu_map_overlapped_[kMaxGpuMaps]{};
    std::atomic<size_t> gpu_map_count_{0};
    // Only advances after all buckets and the translation epoch are visible.
    std::atomic<size_t> indexed_map_count_{0};
    std::atomic<int32_t> gpu_map_buckets_[kGpuMapBuckets]{};
    std::vector<GpuMapNode> gpu_map_nodes_;
    uint32_t gpu_map_node_used_ = 0;
    uint32_t gpu_big_maps_[kMaxBigGpuMaps]{};
    std::atomic<size_t> gpu_big_map_count_{0};
    std::atomic<bool> gpu_map_index_overflow_{false};
    size_t gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    // Cache just the clipped translation. A mapping change invalidates all
    // lanes by generation without clearing thousands of entries per lane.
    struct GpuTlbEntry {
        uint64_t gpu_va, cpu_va, size, epoch;

        uint64_t Translate(uint64_t va, uint64_t* contiguous) const {
            const uint64_t offset = va - gpu_va;
            if (contiguous) *contiguous = cpu_va ? size - offset : 0;
            return cpu_va ? cpu_va + offset : 0;
        }
    };
    alignas(64) mutable GpuTlbEntry gpu_tlb_[4096]{};
    alignas(64) mutable GpuTlbEntry ipc_gpu_tlb_[512]{};
    // Completed-slot readback, vertex preflight and deferred binding
    // preflight must never share a writable translation cache.
    static constexpr uint32_t kPrefixLane = 4u;
    static constexpr uint32_t kConstantLane = 5u;
    alignas(64) mutable GpuTlbEntry worker_tlb_[kConstantLane + 1][4096]{};
    static constexpr size_t kSemRegionTableSize = 16384;
    static constexpr size_t kSemDirectTableSize = 2048;
    static constexpr uint64_t kSemRegionTombstone = 2ull;
    std::atomic<uint64_t> sem_region_table_[kSemRegionTableSize]{};
    std::atomic<uint64_t> sem_direct_words_[kSemDirectTableSize]{};
    size_t sem_region_count_ = 0;


    struct PendingGpuSem {
        uint64_t gpu_va = 0;
        uint32_t payload = 0;
        bool long_report = false;
        gpu::ReleasePoint point = gpu::ReleasePoint::Completion;
        uint8_t producer_mask = gpu::kProdNone;
        uint8_t syncpt_id = 1u;
        int32_t channel_id = 0;
        uint32_t after_pass = 0;
        uint32_t after_compute = 0;
        uint64_t inline_ts_ns = 0;
    };
    struct Syncpt1Waiter {
        bool active = false;
        uint32_t sp_id = 1u;
        uint32_t target = 0;
        uint32_t event_handle = 0;
    };
    // Waiter table layout: nx2:syncpt slots first, then classic /dev/nvhost-ctrl event slots (0x00..0x3F).
    static constexpr uint32_t kNx2SyncptSlots = 32u;
    static constexpr uint32_t kNvCtrlEventSlots = 64u;
    static constexpr uint32_t kSyncptWaiterSlots = kNx2SyncptSlots + kNvCtrlEventSlots;
    template <typename T>
    struct RawPodVec {
        T* p = nullptr;
        size_t n = 0;
        size_t cap = 0;
        RawPodVec() = default;
        ~RawPodVec() { std::free(p); }
        RawPodVec(const RawPodVec&) = delete;
        RawPodVec& operator=(const RawPodVec&) = delete;
        RawPodVec(RawPodVec&& o) noexcept : p(o.p), n(o.n), cap(o.cap) {
            o.p = nullptr;
            o.n = 0;
            o.cap = 0;
        }
        RawPodVec& operator=(RawPodVec&& o) noexcept {
            if (this != &o) {
                std::free(p);
                p = o.p;
                n = o.n;
                cap = o.cap;
                o.p = nullptr;
                o.n = 0;
                o.cap = 0;
            }
            return *this;
        }
        T* data() noexcept { return p; }
        const T* data() const noexcept { return p; }
        size_t size() const noexcept { return n; }
        size_t capacity() const noexcept { return cap; }
        bool empty() const noexcept { return n == 0; }
        void clear() noexcept { n = 0; }
        T& operator[](size_t i) noexcept { return p[i]; }
        const T& operator[](size_t i) const noexcept { return p[i]; }
        [[gnu::noinline]] void grow(size_t need) {
            size_t nc = cap ? cap * 2u : 1024u;
            if (nc < need) nc = need;
            auto* np = static_cast<T*>(std::realloc(p, nc * sizeof(T)));
            if (np != nullptr) {
                p = np;
                cap = nc;
            }
        }
        void reserve(size_t need) {
            if (need > cap) grow(need);
        }
        inline void append(const T* src, size_t count) {
            if (count == 0u) return;
            if (__builtin_expect(n + count > cap, 0)) grow(n + count);
            if (__builtin_expect(n + count <= cap, 1)) {
                std::memcpy(p + n, src, count * sizeof(T));
                n += count;
            }
        }
        inline void append_fast(const T* src, size_t count) {
            if (__builtin_expect(n + count <= cap, 1)) {
                T* dst = p + n;
                if (count <= 12u) {
                    for (size_t i = 0; i < count; ++i) dst[i] = src[i];
                } else {
                    std::memcpy(dst, src, count * sizeof(T));
                }
                n += count;
                return;
            }
            append(src, count);
        }
        inline void push_back(const T& v) {
            if (__builtin_expect(n + 1u > cap, 0)) grow(n + 1u);
            if (__builtin_expect(n + 1u <= cap, 1)) {
                p[n++] = v;
            }
        }
        inline void push_back_unchecked(const T& v) noexcept {
            p[n++] = v;
        }
        void resize_shrink(size_t sz) noexcept {
            if (sz < n) n = sz;
        }
    };
    using RawWordVec = RawPodVec<uint32_t>;
    struct GpuWorkItem {
        bool is_present = false;
        bool is_offscreen_flush = false;
        uint64_t present_seq = 0;
        uint64_t present_rt_va = 0;
        uint64_t pace_vsync_tick = 0;
        uint32_t present_shown_size = 0;
        uint32_t present_flags = 0;
        uint32_t dirty_table_idx = 0;
        uint32_t syncpt_id = 1u;
        uint32_t pre_syncpt1 = 0;
        uint32_t post_syncpt1 = 0;
        int32_t channel = 0; // nvdrv fd of the submitting channel
        uint64_t submit_ns = 0;
        uint64_t queued_ns = 0;
        uint64_t guest_cpu_ns = 0;
        RawPodVec<uint32_t> entry_lengths;
        RawPodVec<uint64_t> entry_gvas;
        RawWordVec words;
    };
    struct GpfifoSpanEnt {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t cva = 0;
    };
    GpfifoSpanEnt gpfifo_span_cache_[512]{};
    GpfifoSpanEnt gpfifo_span_mru_{};
    uint64_t gpfifo_span_epoch_ = 0;


    // Follows exclusive Stage 1 ownership. Published once at EndFrame.
    struct ParseTiming {
        struct Channel {
            int32_t id = 0;
            uint32_t count = 0, first_fence = 0, last_fence = 0, parked = 0;
            uint64_t ns = 0;
        } channels[4]{};
        uint32_t count = 0, parked = 0, forced = 0, extra = 0;
        uint64_t first_submit = 0, last_submit = 0, first_queued = 0, last_queued = 0;
        uint64_t begin = 0, end = 0, ns = 0, max_wait = 0;
        uint64_t last_begin = 0, gap_start = 0, gap_end = 0;
        uint64_t peak_submit = 0, peak_queued = 0, peak_begin = 0, peak_end = 0;
        uint32_t peak_channel = 0, peak_words = 0;
    } parse_timing_;


    std::unique_ptr<memory::FaultStats> previous_faults_;
    struct alignas(64) CoreTiming {
        std::atomic<uint64_t> jit_ns{0}, wait_ns{0};
        std::atomic<uint64_t> peak_run{0}, peak_wait_ns{0};
    } guest_timing_[8];
    uint64_t previous_jit_ns_ = 0, previous_wait_ns_ = 0;
    uint64_t previous_core_jit_[6]{}, previous_core_wait_[6]{};
    uint64_t renderer_mask_ = 0;
    // A single sealed frame can be in the renderer while Stage 1 fills the
    // other arena. Only the producer pops submissions. gpu_mtx_ publishes
    // every state transition and protects the one outstanding geometry job.
    enum class FramePhase : uint8_t { Idle, Sealed, Resolving, Geometry, Recording, Retiring };
    struct SealedFrame : gpu::Stage1FrontEnd::FrameArena {
        GpuWorkItem request;
        gpu::Stage1FrameStats stats{};
        size_t shader_count = 0;
        uint32_t gpu_syncpts[kGpuSyncptEnd]{};
        uint8_t sp_prod_mask[kGpuSyncptEnd]{};
        std::vector<PendingGpuSem> sems;
    } recording_frame_;
    FlushedWork flushed_work_;
    FramePhase frame_phase_ = FramePhase::Idle;
    std::unique_ptr<gpu::GeometryPlan> geometry_;
    std::unique_ptr<VertexPreflight> preflight_;
    gpu::Stage1FrontEnd::DrawPrefix pending_prefix_{};
    bool preparing_prefix_ = false;
    bool cancel_prefix_ = false;


    pthread_t render_thread_{};
    pthread_cond_t render_cv_ = PTHREAD_COND_INITIALIZER;
    bool render_started_ = false;
    bool parse_busy_ = false;
    uint32_t next_parse_dirty_idx_ = 0;
    uint64_t parallel_parse_ns_ = 0;
    uint64_t parallel_parse_end_ns_ = 0;
    uint64_t parallel_parse_cur_begin_ns_ = 0;
    uint64_t overlap_gen_ = 0;
    uint64_t overlap_ns_ = 0;
    uint32_t overlap_frames_ = 0;
    uint32_t overlap_windows_ = 0;
    std::vector<PendingGpuSem> pending_sems_;
    std::vector<PendingGpuSem> slot_pending_sems_[2];
    uint64_t slot_ts_start_ns_[2]{};
    uint64_t slot_ts_end_ns_[2]{};
    uint32_t slot_ts_total_work_[2]{};
    uint32_t slot_total_passes_[2]{};
    uint32_t slot_total_computes_[2]{};
    uint64_t last_gpu_ts_end_ns_ = 0ull;
    uint64_t slot_timing_seq_[2]{};
    std::atomic<uint64_t> gpu_wait_armed_ns_{0};
    std::atomic<uint32_t> gpu_wait_mask_{0};
    bool slot_has_dma_rb_[2]{};
    std::atomic<bool> slot_cpu_rb_woken_[2]{};
    uint32_t slot_rb_sp_mask_[2]{};
    uint8_t frame_sp_prod_mask_[kGpuSyncptEnd]{};
    uint8_t cur_parse_syncpt_id_ = 1u;
    uint32_t cur_parse_pre_syncpt_ = 0u;
    uint32_t cur_parse_post_syncpt_ = 0u;
    uint32_t submit_seq_counter_ = 0u;
    std::atomic<bool> sync_wake_pending_{false};
    uint64_t pending_rb_sem_since_ns_ = 0;
    uint64_t last_nonpresent_parse_ns_ = 0;
    uint64_t parked_since_ns_ = 0; // monotonic timestamp when Stage 1 channel first parked on a semaphore
    uint32_t parked_min_gpu_syncpt_[kGpuSyncptEnd]{}; // fence of the first submit left parked per GPU syncpt; 0 when nothing is parked
    uint32_t submitted_gpu_syncpt_[kGpuSyncptEnd]{};
    uint32_t frame_max_gpu_syncpt_[kGpuSyncptEnd]{};
    uint32_t slot_gpu_syncpt_[2][kGpuSyncptEnd]{};
    Syncpt1Waiter syncpt1_waiters_[kSyncptWaiterSlots]{};
    uint32_t active_syncpt1_waiters_ = 0;
    uint64_t nv_ctrl_event_alloc_mask_ = 0; // ALLOC_EVENT / FREE_EVENT slot ownership
    std::atomic<uint32_t> syncpt_mem_armed_mask_{0};
    std::atomic<bool> syncpt1_poll_req_{false};
    pthread_t gpu_thread_{};
    std::atomic<bool> gpu_thread_started_{false};
    bool gpu_start_attempted_ = false; // gpu_mtx_, host lifetime only
    std::atomic<bool> gpu_stop_{false};
    bool gpu_busy_ = false;
    std::atomic<uint32_t> gpu_drain_waiters_{0};
    pthread_mutex_t gpu_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t gpu_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t gpu_done_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_t fence_watch_thread_{};
    bool fence_watch_started_ = false;
    bool fence_watch_stop_ = false;
    pthread_mutex_t fence_watch_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t fence_watch_cv_ = PTHREAD_COND_INITIALIZER;
    uint64_t fence_watch_gen_[2]{};
    bool fence_watch_armed_[2]{};
    std::atomic<bool> slot_ready_pending_{false};
    uint64_t quit_requested_ns_ = 0;
    bool quit_resignaled_ = false;
    std::deque<GpuWorkItem> gpu_queue_;
    std::vector<GpuWorkItem> gpu_free_pool_;
    std::vector<GpuWorkItem> gpu_local_free_pool_; // guarded by gpfifo_submit_mtx_
    uint64_t gpu_present_submitted_ = 0;
    uint64_t gpu_present_snapped_ = 0;
    uint64_t gpu_present_done_ = 0;
    std::atomic<uint64_t> gpu_tlb_epoch_{0};
    pthread_mutex_t remap_inval_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::vector<std::pair<uint64_t, uint64_t>> pending_remap_tex_invals_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_host1x_cpu_invals_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_sparse_map_notifies_;
    std::atomic<uint64_t> unmapped_gpu_bytes_since_3d_{0};

    // Persistent GPU subchannel / DMA / I2M state across GPFIFO entries
    uint32_t subch_class_[8]{};
    uint64_t dma_sem_addr_ = 0;
    uint32_t dma_sem_payload_ = 0;
    uint64_t dma_src_addr_ = 0;
    uint64_t dma_dst_addr_ = 0;
    uint32_t dma_pitch_in_ = 0;
    uint32_t dma_pitch_out_ = 0;
    uint32_t dma_line_len_ = 0;
    uint32_t dma_line_count_ = 0;
    uint64_t dma_copies_executed_ = 0;
    uint64_t i2m_uploads_executed_ = 0;
    uint32_t i2m_line_len_ = 0;
    uint32_t i2m_line_count_ = 0;
    uint64_t i2m_dst_addr_ = 0;
    uint32_t i2m_dst_pitch_ = 0;
    uint32_t i2m_offset_ = 0;
    bool i2m_linear_ = false;
    bool i2m_active_ = false;

};

} // namespace mariachii::kernel

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_nvdrv.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/parallel_recorder.h"
#include "kernel/ipc_hle.h"
#include "kernel/mboot.h"
#include "memory/guest_memory.h"
#include "video/host1x_video.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/ipc_gpu_va.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace mariachii::kernel {
using namespace ipc_internal;

namespace {
// /dev/nvhost-ctrl syncpt event ids: slot | (syncpt & 0xFFF) << 16 | 1 << 28 (current), or slot | syncpt << 4 (legacy).
constexpr uint32_t kNvCtrlEventIdValid = 0x10000000u;
inline uint32_t NvCtrlEventSlot(uint32_t event_id) {
    return (event_id & kNvCtrlEventIdValid) ? (event_id & 0xFFFFu) : (event_id & 0xFu);
}
} // namespace

// One guest event per /dev/nvhost-ctrl event slot, whichever event id spelling QueryEvent used for it.
uint32_t IpcHle::NvCtrlEventHandle(uint32_t fd, uint32_t slot) {
    for (const auto& kv : nv_query_events_) {
        const auto kit = nv_fd_kind_.find(static_cast<uint32_t>(kv.first >> 32));
        if (kit != nv_fd_kind_.end() && kit->second == NvDevKind::Ctrl &&
            NvCtrlEventSlot(static_cast<uint32_t>(kv.first)) == slot) {
            return kv.second;
        }
    }
    const uint32_t h = next_event_handle_++;
    TagEventName(h, "nvdrv:qev");
    RegisterGpuSyncptEvent(h);
    nv_query_events_[(static_cast<uint64_t>(fd) << 32) | (kNvCtrlEventIdValid | slot)] = h;
    return h;
}

// SYNCPT_WAIT_EVENT lets the driver choose the slot: an idle one last bound to this syncpt, else the first unused.
uint32_t IpcHle::PickNvCtrlEventSlotLocked(uint32_t sp) {
    uint32_t unused = kNvCtrlEventSlots;
    uint32_t idle = kNvCtrlEventSlots;
    for (uint32_t i = 0; i < kNvCtrlEventSlots; ++i) {
        const Syncpt1Waiter& w = syncpt1_waiters_[kNx2SyncptSlots + i];
        if (w.active) continue;
        if (w.event_handle != 0u) {
            if (w.sp_id == sp) return i;
            if (idle == kNvCtrlEventSlots) idle = i;
        } else if (unused == kNvCtrlEventSlots && ((nv_ctrl_event_alloc_mask_ >> i) & 1ull) == 0ull) {
            unused = i;
        }
    }
    return unused < kNvCtrlEventSlots ? unused : idle;
}

void IpcHle::DisarmNvCtrlEvent(uint32_t slot) {
    pthread_mutex_lock(&gpu_mtx_);
    Syncpt1Waiter& w = syncpt1_waiters_[kNx2SyncptSlots + slot];
    if (w.active) {
        w.active = false;
        if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
    }
    pthread_mutex_unlock(&gpu_mtx_);
}

uint64_t IpcHle::HandleNvDrvRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                    const uint32_t* args, bool is_domain) {
        // Check CMIF buffer descriptors (A = send/in, B = receive/out) for real Horizon INvDrvServices
        const uint32_t num_x = (tls[0] >> 16) & 0xFu;
        const uint32_t num_a = (tls[0] >> 20) & 0xFu;
        const uint32_t num_b = (tls[0] >> 24) & 0xFu;
        uint32_t desc_w = 2;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[desc_w++];
            if (sh & 1u) desc_w += 2;
            desc_w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        const uint32_t a_start = desc_w + num_x * 2u;
        const uint32_t b_start = a_start + num_a * 3u;
        auto decode_ab = [&](uint32_t w_idx, uint64_t* out_addr, uint64_t* out_sz) {
            const uint32_t w0 = tls[w_idx];
            const uint32_t w1 = tls[w_idx + 1];
            const uint32_t w2 = tls[w_idx + 2];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        };

        if (cmd_id == 0) { // Open(InBuffer path) -> (fd, nv_err)
            uint64_t p_addr = 0, p_sz = 0;
            if (num_a > 0) {
                decode_ab(a_start, &p_addr, &p_sz);
            } else if (num_x > 0) {
                const uint32_t w0 = tls[desc_w];
                const uint32_t w1 = tls[desc_w + 1u];
                p_sz = (w0 >> 16) & 0xFFFFu;
                p_addr = static_cast<uint64_t>(w1) |
                         (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            }
            char dev[64]{};
            if (p_addr != 0 && p_sz > 0) {
                const size_t n = p_sz < 63 ? static_cast<size_t>(p_sz) : 63;
                std::memcpy(dev, fastmem_base_ + p_addr, n);
                dev[n] = '\0';
            }
            const uint32_t fd = next_nvmap_handle_++;
            NvDevKind dkind = NvDevKind::Unknown;
            if (std::strcmp(dev, "/dev/nvmap") == 0) dkind = NvDevKind::NvMap;
            else if (std::strcmp(dev, "/dev/nvhost-as-gpu") == 0) dkind = NvDevKind::AsGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl-gpu") == 0) dkind = NvDevKind::CtrlGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl") == 0) dkind = NvDevKind::Ctrl;
            else if (std::strcmp(dev, "/dev/nvhost-gpu") == 0) dkind = NvDevKind::HostGpu;
            else if (std::strcmp(dev, "/dev/nvhost-tsg-gpu") == 0) dkind = NvDevKind::Tsg;
            else if (std::strcmp(dev, "/dev/nvhost-nvdec") == 0) dkind = NvDevKind::NvDec;
            else if (std::strcmp(dev, "/dev/nvhost-vic") == 0) dkind = NvDevKind::Vic;
            nv_fd_kind_[fd] = dkind;
            if (dkind == NvDevKind::NvDec || dkind == NvDevKind::Vic) {
                uint32_t pref = (dkind == NvDevKind::NvDec) ? 30u : 31u;
                uint32_t used_mask = 0u;
                for (const auto& kv : nv_fd_host1x_sp_) {
                    if (kv.second >= 30u && kv.second < 46u) used_mask |= (1u << (kv.second - 30u));
                }
                uint32_t sp = pref;
                if ((used_mask & (1u << (pref - 30u))) != 0u) {
                    sp = 30u + ((host1x_next_sp_++ - 30u) % 16u);
                    for (uint32_t si = 0; si < 16u; ++si) {
                        if ((used_mask & (1u << si)) == 0u) { sp = 30u + si; break; }
                    }
                }
                nv_fd_host1x_sp_[fd] = sp;
                const auto kind = (dkind == NvDevKind::NvDec)
                    ? video::Host1xChannelKind::NvDec
                    : video::Host1xChannelKind::Vic;
                nv_fd_host1x_ch_[fd] = host1x_video_->OpenChannel(kind, sp);
            }
            platform::Log("nvdrv: Open(\"%s\") -> fd=%u (kind=%u)", dev, fd, static_cast<unsigned>(dkind));
            const uint32_t out[2] = {fd, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3 || cmd_id == 8 || cmd_id == 9 || cmd_id == 13) {
            // Initialize(3), SetAruid(8), DumpGraphicsMemoryInfo(9), SetGraphicsFirmwareMemoryMarginEnabled(13)
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // QueryEvent(fd, event_id) -> (nv_err=0, copy_handle=event)
            const uint32_t qfd = args[0];
            const uint32_t qev_id = args[1];
            const uint64_t qkey = (static_cast<uint64_t>(qfd) << 32) | static_cast<uint64_t>(qev_id);
            const auto qkit = nv_fd_kind_.find(qfd);
            uint32_t qev = 0u;
            if (qkit != nv_fd_kind_.end() && qkit->second == NvDevKind::Ctrl &&
                NvCtrlEventSlot(qev_id) < kNvCtrlEventSlots) {
                qev = NvCtrlEventHandle(qfd, NvCtrlEventSlot(qev_id));
            } else {
                uint32_t& mapped = nv_query_events_[qkey];
                if (mapped == 0u) {
                    mapped = next_event_handle_++; TagEventName(mapped, "nvdrv:qev");
                    RegisterGpuSyncptEvent(mapped);
                }
                qev = mapped;
            }
            static uint32_t s_nv_qev_logs = 0u;
            if (++s_nv_qev_logs <= 32u) {
                platform::Log("nvdrv: QueryEvent(fd=%u event_id=0x%x) -> h=0x%x", qfd, qev_id, qev);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain, 0, qev);
            return kResultSuccess;
        }
        if ((cmd_id == 1 || cmd_id == 11 || cmd_id == 12) &&
            (num_a > 0 || num_b > 0 || num_x > 0 || ((tls[1] >> 10) & 0xFu) >= 2u)) {
            const uint32_t fd = args[0];
            const uint32_t ioctl_id = args[1];
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            const uint32_t x_start = desc_w;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;

            auto decode_x = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[x_start + idx * 2u];
                const uint32_t w1 = tls[x_start + idx * 2u + 1u];
                *out_sz = (w0 >> 16) & 0xFFFFu;
                *out_addr = static_cast<uint64_t>(w1) |
                            (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            };
            auto decode_c = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[c_start + idx * 2u];
                const uint32_t w1 = tls[c_start + idx * 2u + 1u];
                *out_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                *out_sz = (w1 >> 16) & 0xFFFFu;
            };

            // Pick first non-zero in buffer (A[0] or X[0]), inline in buffer (Ioctl2: A[1] or X[1]), and out buffers (B[0..1] or C[0..1])
            uint64_t in_addr = 0, in_sz = 0, inl_in_addr = 0, inl_in_sz = 0;
            uint64_t out_addr = 0, out_sz = 0, inl_out_addr = 0, inl_out_sz = 0;
            if (num_a > 0) decode_ab(a_start, &in_addr, &in_sz);
            if (in_sz == 0 && num_x > 0) decode_x(0, &in_addr, &in_sz);
            if (cmd_id == 11) {
                if (num_a > 1) decode_ab(a_start + 3, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x > 1) decode_x(1, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x == 1 && num_a > 0 && in_sz != 0) decode_x(0, &inl_in_addr, &inl_in_sz);
            }
            if (num_b > 0) decode_ab(b_start, &out_addr, &out_sz);
            if (cmd_id == 12) {
                if (num_b > 1) decode_ab(b_start + 3, &inl_out_addr, &inl_out_sz);
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
                if (inl_out_sz == 0 && num_c > 1) decode_c(1, &inl_out_addr, &inl_out_sz);
                if (inl_out_sz == 0 && num_c == 1 && out_sz != 0 && num_b > 0) decode_c(0, &inl_out_addr, &inl_out_sz);
            } else {
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
            }

            static uint32_t s_nvdrv_ioctl_logs = 0u;
            const bool suppress_noisy_io =
                (((ioctl_id & 0xFFFFu) == 0x481Bu || (ioctl_id & 0xFFFFu) == 0x4817u) && gpfifo_submits_ > 16u);
            if (ipc_calls_ > 150 && !suppress_noisy_io && s_nvdrv_ioctl_logs < 96u) {
                ++s_nvdrv_ioctl_logs;
                platform::Log("nvdrv: Ioctl%s(fd=%u ioctl=0x%08x in=0x%llx(%llu) out=0x%llx(%llu) inl_out=0x%llx(%llu))",
                              cmd_id == 1 ? "" : (cmd_id == 11 ? "2" : "3"), fd, ioctl_id,
                              static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                              static_cast<unsigned long long>(out_addr), static_cast<unsigned long long>(out_sz),
                              static_cast<unsigned long long>(inl_out_addr), static_cast<unsigned long long>(inl_out_sz));
            }

            if (out_addr != 0 && out_sz > 0 && out_addr <= memory::kFastmemSize &&
                out_sz <= memory::kFastmemSize - out_addr) {
                size_t copied = 0;
                if (in_addr != 0 && in_sz > 0 && in_addr <= memory::kFastmemSize &&
                    in_sz <= memory::kFastmemSize - in_addr) {
                    copied = static_cast<size_t>(in_sz < out_sz ? in_sz : out_sz);
                    if (out_addr != in_addr) {
                        std::memmove(fastmem_base_ + out_addr, fastmem_base_ + in_addr, copied);
                    }
                }
                if (static_cast<uint64_t>(copied) < out_sz) {
                    std::memset(fastmem_base_ + out_addr + copied, 0,
                                static_cast<size_t>(out_sz) - copied);
                }
            }
            if (inl_out_addr != 0 && inl_out_sz > 0 && inl_out_addr <= memory::kFastmemSize &&
                inl_out_sz <= memory::kFastmemSize - inl_out_addr) {
                std::memset(fastmem_base_ + inl_out_addr, 0, static_cast<size_t>(inl_out_sz));
            }

            const uint32_t io_code = ioctl_id & 0xFFFFu;
            const auto dkit = nv_fd_kind_.find(fd);
            const NvDevKind dev_kind = (dkit != nv_fd_kind_.end()) ? dkit->second : NvDevKind::Unknown;
            uint32_t nv_err = 0u;
            if (io_code == 0x4701u) { // NVGPU_GPU_IOCTL_ZCULL_GET_CTX_SIZE (Switch 2 T239)
                const uint32_t zcull_sz = 164352u;
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &zcull_sz, 4);
            } else if (io_code == 0x4702u) { // NVGPU_GPU_IOCTL_ZCULL_GET_INFO (Switch 2 T239)
                const uint32_t zinfo[10] = {0x60u, 0x20u, 0x400u, 0x1400u, 0x20u, 0x20u, 0xC0u, 0x60u, 0x40u, 0x10u};
                if (out_addr != 0 && out_sz >= sizeof(zinfo)) std::memcpy(fastmem_base_ + out_addr, zinfo, sizeof(zinfo));
            } else if (io_code == 0x4705u) { // NVGPU_GPU_IOCTL_GET_CHARACTERISTICS (Switch 1 GM20B vs Switch 2 GA10F)
                uint64_t req_bsz = 0;
                if (in_addr != 0 && in_sz >= 8) {
                    std::memcpy(&req_bsz, fastmem_base_ + in_addr, 8);
                }
                const bool is_nx2_gc = (req_bsz >= 0xD0ull) ||
                                       (req_bsz == 0 && ((program_id_ >> 56) & 0xFFu) == 0x04u);
                uint8_t gc[0xD8]{};
                auto w32 = [&](size_t off, uint32_t v) { std::memcpy(gc + off, &v, 4); };
                auto w64 = [&](size_t off, uint64_t v) { std::memcpy(gc + off, &v, 8); };
                if (is_nx2_gc) {
                    // OunceVK / open-source libounce requests the extended 0xD8 struct with unified-VMM
                    // and SM 8.6 overrides; Switch 2 NVN2 requests the 0xD0 struct where offset 0x98 is
                    // gr_compbit_store_base_hw (u64, must stay 0) and gpfifo_class is 0xC56F.
                    const bool is_ounce_d8 = (req_bsz >= 0xD8ull) || (req_bsz == 0 && inl_out_sz >= 0xD8ull);
                    nv_is_ounce_d8_ = is_ounce_d8;
                    w32(0x00, 0x170u);      // arch = Ampere
                    w32(0x04, 0xEu);        // impl = 0x17E
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 6u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, is_ounce_d8 ? 0u : 0x20000u);      // big_page_size
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, is_ounce_d8 ? 0u : 0x30000u);      // available_big_page_sizes
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x808u);      // sm_arch_sm_version (0x808)
                    w32(0x40, is_ounce_d8 ? 0x806u : 0x808u);    // sm_arch_spa_version
                    w32(0x44, is_ounce_d8 ? 0x60u : 0x80u);      // sm_arch_warp_count
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    const uint64_t flags = 0x55ull | 0x100ull | (1ull << 22) | (1ull << 26) |
                                           (1ull << 34) | (1ull << 35) | (0x1Full << 40);
                    w64(0x50, flags);
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xC797u);     // threed_class = AMPERE_B
                    w32(0x60, 0xC7C0u);     // compute_class = AMPERE_COMPUTE_B
                    w32(0x64, is_ounce_d8 ? 0xC76Fu : 0xC56Fu);  // gpfifo_class
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xC7B5u);     // dma_copy_class = AMPERE_DMA_COPY_B
                    for (size_t off = 0x70; off <= 0x80; off += 2) {
                        const int16_t ver = 0x40;
                        std::memcpy(gc + off, &ver, 2);
                    }
                    w32(0x84, 1u);          // max_gpc_count (legacy offset)
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6631306167ull); // chipname = "ga10f"
                    if (is_ounce_d8) {
                        w32(0x98, 1u);      // max_gpc_count (extended 0xD8 layout; required >=1 by OunceVK)
                    }
                    w32(0xB4, 64u);         // max_subcontexts (Ampere VEIDs)
                    w32(0xB8, 0x3u);        // graphics_preemption_modes (WFI | GFXP)
                    w32(0xBC, 0x7u);        // compute_preemption_modes (WFI | CTA | CILP)
                } else {
                    // Switch 1 Tegra X1 GM20B (Maxwell 2nd gen)
                    w32(0x00, 0x120u);      // arch = Maxwell
                    w32(0x04, 0xBu);        // impl = GM20B
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 2u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, 0x20000u);    // big_page_size = 128 KiB
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, 0x30000u);    // available_big_page_sizes (64K | 128K)
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x503u);      // sm_arch_sm_version = SM 5.3
                    w32(0x40, 0x503u);      // sm_arch_spa_version = SM 5.3
                    w32(0x44, 0x80u);       // sm_arch_warp_count
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    w64(0x50, 0x55ull);     // flags
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xB197u);     // threed_class = MAXWELL_B
                    w32(0x60, 0xB1C0u);     // compute_class = MAXWELL_COMPUTE_B
                    w32(0x64, 0xB06Fu);     // gpfifo_class = MAXWELL_CHANNEL_GPFIFO_A
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xB0B5u);     // dma_copy_class = MAXWELL_DMA_COPY_A
                    w32(0x70, 1u);          // max_fbps_count
                    w32(0x74, 0u);          // fbp_en_mask
                    w32(0x78, 2u);          // max_ltc_per_fbp
                    w32(0x7C, 1u);          // max_lts_per_ltc
                    w32(0x80, 0u);          // max_tex_per_tpc
                    w32(0x84, 1u);          // max_gpc_count
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6230326D67ull); // chipname = "gm20b"
                }
                const uint64_t gc_cap = is_nx2_gc ? (nv_is_ounce_d8_ ? sizeof(gc) : 0xD0ull) : 0xA0ull;
                if (out_addr != 0 && out_sz >= 16) {
                    const uint64_t bsz = (req_bsz > 0 && req_bsz < gc_cap) ? req_bsz : gc_cap;
                    uint64_t baddr = 0xdeadbeefull;
                    if (in_addr != 0 && in_sz >= 16) {
                        std::memcpy(&baddr, fastmem_base_ + in_addr + 8, 8);
                        if (baddr == 0) baddr = 0xdeadbeefull;
                    }
                    std::memcpy(fastmem_base_ + out_addr, &bsz, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &baddr, 8);
                    if (out_sz > 16) {
                        const size_t n = static_cast<size_t>((out_sz - 16) < gc_cap ? (out_sz - 16) : gc_cap);
                        std::memcpy(fastmem_base_ + out_addr + 16, gc, n);
                    }
                }
                if (inl_out_addr != 0 && inl_out_sz > 0) {
                    const size_t n = static_cast<size_t>(inl_out_sz < gc_cap ? inl_out_sz : gc_cap);
                    std::memcpy(fastmem_base_ + inl_out_addr, gc, n);
                }
            } else if (io_code == 0x4706u) { // NVGPU_GPU_IOCTL_GET_TPC_MASKS
                const uint32_t mask = (((program_id_ >> 56) & 0xFFu) == 0x04u) ? 0x3Fu : 3u;
                if (out_addr != 0 && out_sz >= 20) std::memcpy(fastmem_base_ + out_addr + 16, &mask, 4);
                if (inl_out_addr != 0 && inl_out_sz >= 4) std::memcpy(fastmem_base_ + inl_out_addr, &mask, 4);
            } else if (io_code == 0x4713u && inl_out_addr != 0 && inl_out_sz >= 2) { // VSMS_MAPPING
                for (size_t i = 0; i + 1 < static_cast<size_t>(inl_out_sz); i += 2) {
                    fastmem_base_[inl_out_addr + i] = 0;
                    fastmem_base_[inl_out_addr + i + 1] = static_cast<uint8_t>(i / 4);
                }
            } else if (ioctl_id == 0x40084714u) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + in_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4715u) { // NVGPU_IOCTL_CHANNEL_GET_USER_DATA
                const auto it = nv_ch_user_data_.find(fd);
                const uint64_t udata = (it != nv_ch_user_data_.end()) ? it->second : 0ull;
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &udata, 8);
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::HostGpu) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 8) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 8) ? out_addr : 0ull);
                if (src_addr != 0) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + src_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4703u && dev_kind == NvDevKind::CtrlGpu) { // NVGPU_GPU_IOCTL_ZBC_SET_TABLE
                // Hardware ZBC slot 0 is reserved (NVGPU_GR_ZBC_STARTSLOT = 1); active entries occupy slots 1..15.
                constexpr size_t kMaxZbcEntries = 15u;
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 44) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 44) ? out_addr : 0ull);
                if (src_addr == 0ull) {
                    nv_err = 0x4u; // NvResult::BadParameter
                } else {
                    uint32_t color_ds[4]{}, color_l2[4]{};
                    uint32_t depth = 0u, fmt = 0u, type = 0u;
                    std::memcpy(color_ds, fastmem_base_ + src_addr + 0, 16);
                    std::memcpy(color_l2, fastmem_base_ + src_addr + 16, 16);
                    std::memcpy(&depth, fastmem_base_ + src_addr + 32, 4);
                    std::memcpy(&fmt, fastmem_base_ + src_addr + 36, 4);
                    std::memcpy(&type, fastmem_base_ + src_addr + 40, 4);
                    size_t cnt_after = 0u;
                    if (type > 3u) {
                        nv_err = 0x4u;
                    } else if (type == 1u) {
                        bool found = false;
                        for (auto& e : nv_zbc_colors_) {
                            if (e.format == fmt &&
                                std::memcmp(e.color_ds, color_ds, 16) == 0 &&
                                std::memcmp(e.color_l2, color_l2, 16) == 0) {
                                ++e.ref_cnt;
                                found = true;
                                break;
                            }
                        }
                        if (!found && nv_zbc_colors_.size() < kMaxZbcEntries) {
                            NvZbcColorEntry ne{};
                            std::memcpy(ne.color_ds, color_ds, 16);
                            std::memcpy(ne.color_l2, color_l2, 16);
                            ne.format = fmt;
                            ne.ref_cnt = 1u;
                            nv_zbc_colors_.push_back(ne);
                        }
                        cnt_after = nv_zbc_colors_.size();
                    } else if (type == 2u || type == 3u) {
                        auto& vec = (type == 2u) ? nv_zbc_depths_ : nv_zbc_stencils_;
                        bool found = false;
                        for (auto& e : vec) {
                            if (e.format == fmt && e.depth == depth) {
                                ++e.ref_cnt;
                                found = true;
                                break;
                            }
                        }
                        if (!found && vec.size() < kMaxZbcEntries) {
                            vec.push_back({depth, fmt, 1u});
                        }
                        cnt_after = vec.size();
                    }
#ifndef MARIACHII_PUBLIC_BUILD
                    static uint32_t s_zbc_set_logs = 0u;
                    if (s_zbc_set_logs < 32u) {
                        ++s_zbc_set_logs;
                        platform::Log("nvdrv: ZBC_SET_TABLE(type=%u fmt=0x%x depth=0x%x c0=0x%x -> err=%u cnt=%zu)",
                                      type, fmt, depth, color_ds[0], nv_err, cnt_after);
                    }
#else
                    (void)cnt_after;
#endif
                }
            } else if (io_code == 0x4704u && dev_kind == NvDevKind::CtrlGpu) { // NVGPU_GPU_IOCTL_ZBC_QUERY_TABLE
                constexpr uint32_t kMaxZbcSlots = 16u;
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 52) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 52) ? out_addr : 0ull);
                if (src_addr == 0ull || out_addr == 0ull || out_sz < 52) {
                    nv_err = 0x4u;
                } else {
                    uint32_t type = 0u, idx = 0u;
                    std::memcpy(&type, fastmem_base_ + src_addr + 44, 4);
                    std::memcpy(&idx, fastmem_base_ + src_addr + 48, 4);
                    uint8_t zero52[52]{};
                    std::memcpy(fastmem_base_ + out_addr, zero52, 52);
                    uint32_t out_depth = 0u, out_ref = 0u, out_fmt = 0u, out_idx_sz = 0u;
                    if (type == 0u) {
                        // NVGPU_GPU_ZBC_TYPE_INVALID queries hardware ZBC table capacity.
                        out_idx_sz = kMaxZbcSlots;
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &out_idx_sz, 4);
                    } else if (type > 3u || idx >= kMaxZbcSlots) {
                        nv_err = 0x4u;
                    } else if (type == 1u) {
                        const uint32_t max_used = nv_zbc_colors_.empty()
                                                      ? 0u
                                                      : static_cast<uint32_t>(nv_zbc_colors_.size() + 1u);
                        out_idx_sz = max_used;
                        if (idx >= 1u && idx < max_used) {
                            const auto& e = nv_zbc_colors_[idx - 1u];
                            out_ref = e.ref_cnt;
                            out_fmt = e.format;
                            std::memcpy(fastmem_base_ + out_addr + 0, e.color_ds, 16);
                            std::memcpy(fastmem_base_ + out_addr + 16, e.color_l2, 16);
                            std::memcpy(fastmem_base_ + out_addr + 36, &e.ref_cnt, 4);
                            std::memcpy(fastmem_base_ + out_addr + 40, &e.format, 4);
                        }
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &max_used, 4);
                    } else {
                        const auto& vec = (type == 2u) ? nv_zbc_depths_ : nv_zbc_stencils_;
                        const uint32_t max_used = vec.empty()
                                                      ? 0u
                                                      : static_cast<uint32_t>(vec.size() + 1u);
                        out_idx_sz = max_used;
                        if (idx >= 1u && idx < max_used) {
                            const auto& e = vec[idx - 1u];
                            out_depth = e.depth;
                            out_ref = e.ref_cnt;
                            out_fmt = e.format;
                            std::memcpy(fastmem_base_ + out_addr + 32, &e.depth, 4);
                            std::memcpy(fastmem_base_ + out_addr + 36, &e.ref_cnt, 4);
                            std::memcpy(fastmem_base_ + out_addr + 40, &e.format, 4);
                        }
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &max_used, 4);
                    }
#ifndef MARIACHII_PUBLIC_BUILD
                    static uint32_t s_zbc_qry_logs = 0u;
                    if (s_zbc_qry_logs < 32u) {
                        ++s_zbc_qry_logs;
                        platform::Log("nvdrv: ZBC_QUERY_TABLE(in: type=%u idx=%u -> err=%u out: depth=0x%x ref=%u fmt=0x%x idx_sz=%u)",
                                      type, idx, nv_err, out_depth, out_ref, out_fmt, out_idx_sz);
                    }
#else
                    (void)out_depth; (void)out_ref; (void)out_fmt; (void)out_idx_sz;
#endif
                }
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::CtrlGpu) { // ZBC_GET_ACTIVE_SLOT_MASK (Switch 2 T239)
                const uint32_t sm[2] = {15u, 7u};
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, sm, 8);
            } else if (io_code == 0x4714u || io_code == 0x471Cu) { // NVGPU_GPU_IOCTL_GET_GPU_TIME
                const uint64_t ns = GuestNowNs();
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &ns, 8);
            } else if (io_code == 0x471Fu) { // Nx2GetEngineInfo
                const uint32_t items[8] = {0, 0, 0, 0, 2, 0, 1, 0}; // GR + ASYNC_COPY
                const uint32_t needed = sizeof(items);
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &needed, 4);
                if (inl_out_addr != 0 && inl_out_sz >= needed) std::memcpy(fastmem_base_ + inl_out_addr, items, needed);
            } else if (io_code == 0x4109u) { // NVGPU_AS_IOCTL_ALLOC_AS_EX
                if (in_addr != 0 && in_sz >= 40) {
                    uint32_t flags = 0, big_ps = 0;
                    uint64_t vs = 0, ve = 0, vsp = 0;
                    std::memcpy(&flags, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&big_ps, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&vs, fastmem_base_ + in_addr + 16, 8);
                    std::memcpy(&ve, fastmem_base_ + in_addr + 24, 8);
                    std::memcpy(&vsp, fastmem_base_ + in_addr + 32, 8);
                    auto& as = nv_as_state_[fd];
                    if (big_ps != 0u) {
                        as.big_page_size = big_ps;
                        as_big_page_size_ = big_ps;
                    }
                    if (vs != 0) {
                        as.va_start = vs;
                        as.va_split = vsp;
                        as.va_end = ve;
                        const bool explicit_big = (big_ps != 0u || vsp != 0ull);
                        as.has_big_pages = explicit_big || (!nv_is_ounce_d8_);
                        as.shim_reserved = (!explicit_big && as.has_big_pages);
                        if (as.va_split == 0 && as.has_big_pages) {
                            if (explicit_big) {
                                as.va_split = as.va_end;
                                as.va_end += 4ull << 30;
                            } else {
                                // Switch 2 NVN2 (flags=5, big_ps=0, vsp=0): keep as.va_end unchanged
                                // so 0x410B syncpoint shim stays at ve - 256 MiB (<= ve), and carve
                                // a 4 GiB big-page region immediately below the shim.
                                const uint64_t shim_top = (ve > 0x10000000ull) ? (ve - 0x10000000ull) : ve;
                                as.va_split = (shim_top > vs + (4ull << 30))
                                                  ? ((shim_top - (4ull << 30)) & ~0xFFFFFull)
                                                  : shim_top;
                            }
                        }
                        as_va_start_ = as.va_start;
                        as_va_split_ = as.va_split;
                        as_va_end_ = as.va_end;
                        as_has_big_pages_ = as.has_big_pages;
                    }
                    platform::Log("nvdrv: AllocAsEx(fd=%u flags=%u big_ps=0x%x va=[0x%llx, 0x%llx) split=0x%llx)",
                                  fd, flags, big_ps, static_cast<unsigned long long>(as.va_start),
                                  static_cast<unsigned long long>(as.va_end),
                                  static_cast<unsigned long long>(as.va_split));
                }
            } else if (io_code == 0x410Bu) { // NVGPU_AS_IOCTL_NX2_GET_SYNCPOINT_SHIM_INFO
                struct ShimInfo { uint64_t addr; uint32_t stride; uint32_t count; };
                const auto as_it = nv_as_state_.find(fd);
                const uint64_t va_end = (as_it != nv_as_state_.end()) ? as_it->second.va_end : as_va_end_;
                const uint64_t shim_reserve = 0x10000000ull; // 256 MiB syncpoint shim window at top of AS
                const uint64_t shim_addr = (va_end > shim_reserve) ? (va_end - shim_reserve) : 0xBFF0000000ull;
                const ShimInfo si{shim_addr, 0x1000u, kMaxSyncpoints};
                if (out_addr != 0 && out_sz >= sizeof(si)) std::memcpy(fastmem_base_ + out_addr, &si, sizeof(si));
            } else if (io_code == 0x4108u) { // NVGPU_AS_IOCTL_GET_VA_REGIONS
                struct VaRegion { uint64_t offset; uint32_t page_size; uint32_t pad; uint64_t pages; };
                const auto as_it = nv_as_state_.find(fd);
                const NvAsState as = (as_it != nv_as_state_.end())
                                         ? as_it->second
                                         : NvAsState{as_va_start_, as_va_split_, as_va_end_, as_big_page_size_, as_has_big_pages_, false};
                if (!as.has_big_pages) {
                    const uint64_t shim_reserve = 0x10000000ull;
                    const uint64_t va_top = (as.va_end > shim_reserve) ? (as.va_end - shim_reserve) : as.va_end;
                    const uint64_t small_pages = (va_top > as.va_start) ? ((va_top - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const VaRegion reg{as.va_start, 0x1000u, 0u, small_pages};
                    const uint32_t bsz = sizeof(reg);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz > 16) {
                            const size_t n = std::min<size_t>(static_cast<size_t>(out_sz - 16), sizeof(reg));
                            std::memcpy(fastmem_base_ + out_addr + 16, &reg, n);
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz > 0) {
                        const size_t n = std::min<size_t>(static_cast<size_t>(inl_out_sz), sizeof(reg));
                        std::memcpy(fastmem_base_ + inl_out_addr, &reg, n);
                    }
                } else {
                    const uint32_t bps = as.big_page_size ? as.big_page_size : 0x20000u;
                    const uint64_t small_pages = (as.va_split > as.va_start) ? ((as.va_split - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const uint64_t big_top = (as.shim_reserved && as.va_end > as.va_split + 0x10000000ull)
                                                 ? (as.va_end - 0x10000000ull)
                                                 : as.va_end;
                    const uint64_t big_pages = (big_top > as.va_split) ? ((big_top - as.va_split) / bps) : 0x80000ull;
                    const VaRegion regs[2] = {
                        {as.va_start, 0x1000u, 0u, small_pages},
                        {as.va_split, bps, 0u, big_pages},
                    };
                    const uint32_t bsz = sizeof(regs);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz > 16) {
                            const size_t n = std::min<size_t>(static_cast<size_t>(out_sz - 16), sizeof(regs));
                            std::memcpy(fastmem_base_ + out_addr + 16, regs, n);
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz > 0) {
                        const size_t n = std::min<size_t>(static_cast<size_t>(inl_out_sz), sizeof(regs));
                        std::memcpy(fastmem_base_ + inl_out_addr, regs, n);
                    }
                }
            } else if (io_code == 0x4102u) { // NVGPU_AS_IOCTL_ALLOC_SPACE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t pages = 0, page_size = 0, flags = 0;
                    uint64_t align_or_ofs = 0;
                    std::memcpy(&pages, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&align_or_ofs, fastmem_base_ + out_addr + 16, 8);
                    if ((flags & 1u) == 0) { // not fixed -> allocate VA
                        const uint64_t align = align_or_ofs >= 0x10000 ? align_or_ofs : 0x10000ull;
                        const uint64_t va = (next_gpu_iova_ + align - 1) & ~(align - 1);
                        const uint64_t bytes = static_cast<uint64_t>(pages) * (page_size ? page_size : 0x1000u);
                        next_gpu_iova_ = va + (bytes ? bytes : 0x10000ull);
                        std::memcpy(fastmem_base_ + out_addr + 16, &va, 8);
                    }
                }
            } else if (io_code == 0x4103u) { // NVGPU_AS_IOCTL_FREE_SPACE
                if (in_addr != 0 && in_sz >= 16) {
                    uint64_t offset = 0;
                    uint32_t pages = 0, page_size = 0;
                    std::memcpy(&offset, fastmem_base_ + in_addr + 0, 8);
                    std::memcpy(&pages, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&page_size, fastmem_base_ + in_addr + 12, 4);
                    const uint64_t sz = static_cast<uint64_t>(pages) * (page_size ? page_size : 0x1000u);
                    if (offset != 0ull && sz > 0ull) {
                        const uint64_t fend = offset + sz;
                        bool has_live = (TranslateGpuVaLockFree(offset) != 0ull);
                        if (!has_live) {
                            for (const auto& kv : nv_as_mappings_) {
                                if (kv.second.gpu_va < fend && kv.second.gpu_va + kv.second.size > offset) {
                                    has_live = true;
                                    break;
                                }
                            }
                        }
                        if (has_live) {
                            pthread_mutex_lock(&gpu_mtx_);
                            while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                                pthread_mutex_unlock(&ipc_mtx_);
                                pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                pthread_mutex_unlock(&gpu_mtx_);
                                pthread_mutex_lock(&ipc_mtx_);
                                pthread_mutex_lock(&gpu_mtx_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                        }
                        std::vector<NvAsMapping> keep;
                        for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                            const uint64_t c0 = it->second.gpu_va;
                            const uint64_t c1 = c0 + it->second.size;
                            if (c0 < fend && c1 > offset) {
                                if (c0 < offset) keep.push_back({c0, offset - c0, it->second.handle});
                                if (c1 > fend) keep.push_back({fend, c1 - fend, it->second.handle});
                                it = nv_as_mappings_.erase(it);
                            } else {
                                ++it;
                            }
                        }
                        for (const auto& k : keep) nv_as_mappings_[k.gpu_va] = k;
                        AddGpuMap({offset, 0ull, sz, 0u, 0ull}, false);
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                }
            } else if (io_code == 0x4105u) { // NVGPU_AS_IOCTL_UNMAP_BUFFER
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t gpu_va = 0;
                    std::memcpy(&gpu_va, fastmem_base_ + in_addr, 8);
                    if (nv_as_mappings_.find(gpu_va) != nv_as_mappings_.end()) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    auto mit = nv_as_mappings_.find(gpu_va);
                    if (mit != nv_as_mappings_.end()) {
                        const uint64_t mlo = mit->second.gpu_va;
                        const uint64_t mhi = mlo + mit->second.size;
                        const uint32_t mhandle = mit->second.handle;
                        nv_as_mappings_.erase(mit);
                        std::vector<std::pair<uint64_t, uint64_t>> unmap_spans;
                        uint64_t cur = mlo;
                        while (cur < mhi) {
                            const GpuVaMap* am = FindGpuMapLockFree(cur);
                            if (am == nullptr) {
                                uint64_t next_g = mhi;
                                const size_t mc_u = gpu_map_count_.load(std::memory_order_acquire);
                                for (size_t j = 0; j < mc_u; ++j) {
                                    const uint64_t gj = gpu_maps_[j].gpu_va;
                                    if (gj > cur && gj < next_g) next_g = gj;
                                }
                                cur = next_g;
                                continue;
                            }
                            const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                            const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                            const uint64_t seg_end = (span_end < mhi) ? span_end : mhi;
                            if (span.cpu_va != 0ull && span.is_implicit == 0u && span.handle == mhandle) {
                                if (!unmap_spans.empty() && unmap_spans.back().first + unmap_spans.back().second == cur) {
                                    unmap_spans.back().second += (seg_end - cur);
                                } else {
                                    unmap_spans.push_back({cur, seg_end - cur});
                                }
                            }
                            cur = seg_end;
                        }
                        for (const auto& sp : unmap_spans) {
                            AddGpuMap({sp.first, 0ull, sp.second, 0u, 0ull}, false);
                        }
                        if (!unmap_spans.empty()) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                }
            } else if (io_code == 0x4106u) { // NVGPU_AS_IOCTL_MAP_BUFFER_EX
                if (out_addr != 0 && out_sz >= 40) {
                    uint32_t flags = 0, kind_in = 0, handle = 0, page_size = 0;
                    uint64_t buf_ofs = 0, map_sz = 0, gpu_va = 0;
                    std::memcpy(&flags, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&kind_in, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&handle, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&buf_ofs, fastmem_base_ + out_addr + 16, 8);
                    std::memcpy(&map_sz, fastmem_base_ + out_addr + 24, 8);
                    std::memcpy(&gpu_va, fastmem_base_ + out_addr + 32, 8);
                    const bool is_modify = (flags & 0x100u) != 0u;
                    if (is_modify) {
                        auto mit = nv_as_mappings_.find(gpu_va);
                        const uint32_t eff_h = (handle != 0u) ? handle
                                             : ((mit != nv_as_mappings_.end()) ? mit->second.handle : 0u);
                        const uint64_t mod_gva = gpu_va + buf_ofs;
                        uint64_t mod_sz = map_sz;
                        if (mod_sz == 0ull && mit != nv_as_mappings_.end() && mit->second.size > buf_ofs) {
                            mod_sz = mit->second.size - buf_ofs;
                        }
                        auto hit = nv_nvmap_handles_.find(eff_h);
                        uint64_t mod_cva = 0ull;
                        if (hit != nv_nvmap_handles_.end() && hit->second.cpu_addr != 0ull) {
                            mod_cva = hit->second.cpu_addr + buf_ofs;
                            if (mod_sz == 0ull && hit->second.size > buf_ofs) mod_sz = hit->second.size - buf_ofs;
                        } else {
                            mod_cva = TranslateGpuVaLockFree(mod_gva);
                        }
                        if (mod_gva != 0ull && mod_cva != 0ull && mod_sz > 0ull) {
                            const uint32_t aflags = (hit != nv_nvmap_handles_.end()) ? hit->second.alloc_flags : 0u;
                            const uint32_t hmask = (hit != nv_nvmap_handles_.end()) ? hit->second.heap_mask : 0u;
                            const uint8_t nkind = (kind_in != 0xFFFFFFFFu && kind_in != 0u)
                                                      ? static_cast<uint8_t>(kind_in & 0xFFu)
                                                      : ((hit != nv_nvmap_handles_.end()) ? hit->second.kind : 0u);
                            AddGpuMap({mod_gva, mod_cva, mod_sz, eff_h, buf_ofs, aflags, flags, hmask, nkind}, false);
                            gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        }
                    } else {
                        auto hit = nv_nvmap_handles_.find(handle);
                        uint64_t cpu_va = 0;
                        uint64_t eff_sz = map_sz;
                        if (hit != nv_nvmap_handles_.end()) {
                            if (eff_sz == 0 && hit->second.size > buf_ofs) {
                                eff_sz = hit->second.size - buf_ofs;
                            }
                            if (hit->second.cpu_addr != 0) {
                                cpu_va = hit->second.cpu_addr + buf_ofs;
                            }
                        }
                        if (eff_sz == 0) eff_sz = 0x10000ull;
                        if ((flags & 1u) == 0u) {
                            const auto as_it = nv_as_state_.find(fd);
                            const uint32_t fd_bps = (as_it != nv_as_state_.end() && as_it->second.big_page_size != 0u)
                                                        ? as_it->second.big_page_size : as_big_page_size_;
                            const uint64_t align = (page_size >= 0x10000u) ? static_cast<uint64_t>(page_size)
                                                                           : static_cast<uint64_t>(fd_bps ? fd_bps : 0x20000u);
                            gpu_va = (next_gpu_iova_ + align - 1ull) & ~(align - 1ull);
                            next_gpu_iova_ = gpu_va + eff_sz;
                            std::memcpy(fastmem_base_ + out_addr + 32, &gpu_va, 8);
                        }
                        if (gpu_va != 0 && cpu_va != 0 && eff_sz > 0) {
                            if ((flags & 1u) != 0u) {
                                bool map_overwrites_live = (TranslateGpuVaLockFree(gpu_va) != 0ull);
                                if (!map_overwrites_live && !nv_as_mappings_.empty()) {
                                    const uint64_t gend = gpu_va + eff_sz;
                                    for (const auto& kv : nv_as_mappings_) {
                                        if (kv.second.gpu_va < gend && kv.second.gpu_va + kv.second.size > gpu_va) {
                                            map_overwrites_live = true;
                                            break;
                                        }
                                    }
                                }
                                if (map_overwrites_live) {
                                    pthread_mutex_lock(&gpu_mtx_);
                                    while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                                        pthread_mutex_unlock(&ipc_mtx_);
                                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                        pthread_mutex_unlock(&gpu_mtx_);
                                        pthread_mutex_lock(&ipc_mtx_);
                                        pthread_mutex_lock(&gpu_mtx_);
                                    }
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                            }
                            const uint32_t aflags = (hit != nv_nvmap_handles_.end()) ? hit->second.alloc_flags : 0u;
                            const uint32_t hmask = (hit != nv_nvmap_handles_.end()) ? hit->second.heap_mask : 0u;
                            const uint8_t nkind = (kind_in != 0xFFFFFFFFu && kind_in != 0u)
                                                      ? static_cast<uint8_t>(kind_in & 0xFFu)
                                                      : ((hit != nv_nvmap_handles_.end()) ? hit->second.kind : 0u);
                            AddGpuMap({gpu_va, cpu_va, eff_sz, handle, buf_ofs, aflags, flags, hmask, nkind}, false);
                            gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                            const uint64_t gend = gpu_va + eff_sz;
                            std::vector<NvAsMapping> split_keep;
                            for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                                const uint64_t c0 = it->second.gpu_va;
                                const uint64_t c1 = c0 + it->second.size;
                                if (c0 < gend && c1 > gpu_va) {
                                    if (c0 < gpu_va) split_keep.push_back({c0, gpu_va - c0, it->second.handle});
                                    if (c1 > gend) split_keep.push_back({gend, c1 - gend, it->second.handle});
                                    it = nv_as_mappings_.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                            for (const auto& sk : split_keep) nv_as_mappings_[sk.gpu_va] = sk;
                            nv_as_mappings_[gpu_va] = {gpu_va, eff_sz, handle};
                        }
                    }
                }
            } else if (io_code == 0x4114u) { // NVGPU_AS_IOCTL_REMAP
                if (in_addr != 0 && in_sz >= 20) {
                    const size_t n = static_cast<size_t>(in_sz / 20u);
                    const auto as_it = nv_as_state_.find(fd);
                    const uint32_t fd_bps = (as_it != nv_as_state_.end() && as_it->second.big_page_size != 0u)
                                                ? as_it->second.big_page_size : as_big_page_size_;
                    const uint64_t bp = fd_bps ? static_cast<uint64_t>(fd_bps) : 0x20000ull;
                    bool remap_needs_snap_wait = false;
                    for (size_t i = 0; i < n && !remap_needs_snap_wait; ++i) {
                        const uint8_t* ent = fastmem_base_ + in_addr + i * 20u;
                        uint32_t handle = 0, as_ofs = 0, pages = 0;
                        std::memcpy(&handle, ent + 4, 4);
                        std::memcpy(&as_ofs, ent + 12, 4);
                        std::memcpy(&pages, ent + 16, 4);
                        const uint64_t gva = static_cast<uint64_t>(as_ofs) * bp;
                        const uint64_t sz = static_cast<uint64_t>(pages) * bp;
                        if (sz == 0) continue;
                        if (handle == 0u || TranslateGpuVaLockFree(gva) != 0ull) {
                            remap_needs_snap_wait = true;
                        } else if (!nv_as_mappings_.empty()) {
                            const uint64_t gend = gva + sz;
                            for (const auto& kv : nv_as_mappings_) {
                                if (kv.second.gpu_va < gend && kv.second.gpu_va + kv.second.size > gva) {
                                    remap_needs_snap_wait = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (remap_needs_snap_wait) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    bool any = false;
                    for (size_t i = 0; i < n; ++i) {
                        const uint8_t* ent = fastmem_base_ + in_addr + i * 20u;
                        uint16_t rflags = 0, rkind = 0;
                        uint32_t handle = 0, h_ofs = 0, as_ofs = 0, pages = 0;
                        std::memcpy(&rflags, ent + 0, 2);
                        std::memcpy(&rkind, ent + 2, 2);
                        std::memcpy(&handle, ent + 4, 4);
                        std::memcpy(&h_ofs, ent + 8, 4);
                        std::memcpy(&as_ofs, ent + 12, 4);
                        std::memcpy(&pages, ent + 16, 4);
                        const uint64_t gpu_va = static_cast<uint64_t>(as_ofs) * bp;
                        const uint64_t sz = static_cast<uint64_t>(pages) * bp;
                        if (sz == 0) continue;
                        const uint64_t gend = gpu_va + sz;
                        if (!nv_as_mappings_.empty()) {
                            std::vector<NvAsMapping> split_keep;
                            for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                                const uint64_t c0 = it->second.gpu_va;
                                const uint64_t c1 = c0 + it->second.size;
                                if (c0 < gend && c1 > gpu_va) {
                                    if (c0 < gpu_va) split_keep.push_back({c0, gpu_va - c0, it->second.handle});
                                    if (c1 > gend) split_keep.push_back({gend, c1 - gend, it->second.handle});
                                    it = nv_as_mappings_.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                            for (const auto& sk : split_keep) nv_as_mappings_[sk.gpu_va] = sk;
                        }
                        if (handle == 0u) {
                            AddGpuMap({gpu_va, 0ull, sz, 0u, 0ull}, false);
                            any = true;
                        } else if (auto hit = nv_nvmap_handles_.find(handle);
                                   hit != nv_nvmap_handles_.end() && hit->second.cpu_addr != 0) {
                            const uint64_t buf_ofs = static_cast<uint64_t>(h_ofs) * bp;
                            const uint8_t nkind = (rkind != 0u) ? static_cast<uint8_t>(rkind & 0xFFu) : hit->second.kind;
                            AddGpuMap({gpu_va, hit->second.cpu_addr + buf_ofs, sz, handle, buf_ofs,
                                       hit->second.alloc_flags, static_cast<uint32_t>(rflags), hit->second.heap_mask, nkind}, false);
                            any = true;
                        }
                    }
                    if (any) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                }
            } else if (io_code == 0x4803u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_TIMEOUT
                // Accepted.
            } else if (io_code == 0x4809u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ALLOC_OBJ_CTX
                // Accepted (preserve guest class_num/flags; Switch 2 uses native Ampere classes).
            } else if (io_code == 0x480Bu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ZCULL_BIND
                // Accepted.
            } else if (io_code == 0x480Cu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_ERROR_NOTIFIER
                // Accepted.
            } else if (io_code == 0x4817u) { // NVGPU_GPU_IOCTL_GET_ERROR_NOTIFICATION
                if (out_addr != 0 && out_sz >= 16) {
                    std::memset(fastmem_base_ + out_addr, 0, 16);
                }
            } else if (io_code == 0x4818u || io_code == 0x481Au) { // ALLOC_GPFIFO_EX / ALLOC_GPFIFO_EX2
                if (out_addr != 0 && out_sz >= 20) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint32_t cur_sub = __atomic_load_n(&submitted_gpu_syncpt_[ch_sp], __ATOMIC_ACQUIRE);
                    const uint32_t fence[2] = {ch_sp, cur_sub};
                    std::memcpy(fastmem_base_ + out_addr + 12, fence, 8);
                }
            } else if (io_code == 0x481Eu) { // NVGPU_CHANNEL_IOCTL_GET_USER_SYNCPOINT
                if (out_addr != 0 && out_sz >= 16) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
                    const uint64_t sp_va = shim_base + static_cast<uint64_t>(ch_sp) * 0x1000ull;
                    const uint32_t sp_max = 0x7FFFFFFFu;
                    std::memcpy(fastmem_base_ + out_addr + 0, &sp_va, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &ch_sp, 4);
                    std::memcpy(fastmem_base_ + out_addr + 12, &sp_max, 4);
                }
            } else if (io_code == 0x481Bu || io_code == 0x4808u) { // NVGPU_CHANNEL_IOCTL_KICKOFF_PB / SUBMIT_GPFIFO
                if (out_addr != 0 && out_sz >= 24) {
                    if (gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    const uint64_t submit_ns = platform::NowNs();
                    uint32_t num_entries = 0, flags = 0, fv_in = 0;
                    std::memcpy(&num_entries, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&fv_in, fastmem_base_ + out_addr + 20, 4);
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    // Exact Tegra NVDRV SubmitGpfifo syncpoint increment:
                    // bit 1 (fence_increment) appends +2; bit 8 (increment_value) adds fv_in (0 when fv_in==0).
                    const uint32_t sp_inc = (((flags & 2u) != 0u) ? 2u : 0u) +
                                            (((flags & 0x100u) != 0u) ? fv_in : 0u);
                    const bool bumped_sp1 = (sp_inc > 0u);
                    const uint32_t post_sp1 = __atomic_add_fetch(&submitted_gpu_syncpt_[ch_sp], sp_inc, __ATOMIC_ACQ_REL);
                    const uint32_t fence[2] = {ch_sp, post_sp1};
                    std::memcpy(fastmem_base_ + out_addr + 16, fence, 8);
                    // Switch 2 hardware preserves SubmitGpfifo args.flags (do NOT zero out_addr+12).
                    ++gpfifo_submits_;
                    uint64_t ent_addr = 0;
                    uint64_t ent_sz = 0;
                    uint64_t kickoff_va = 0;
                    if (inl_in_addr != 0 && inl_in_sz >= 8) {
                        ent_addr = inl_in_addr;
                        ent_sz = inl_in_sz;
                    } else if (io_code == 0x481Bu && num_entries > 0) {
                        std::memcpy(&kickoff_va, fastmem_base_ + out_addr + 0, 8);
                        const uint64_t need_sz = static_cast<uint64_t>(num_entries) * 8ull;
                        if (kickoff_va >= 0x100000ull && num_entries <= 65536u &&
                            kickoff_va <= memory::kFastmemSize && need_sz <= memory::kFastmemSize - kickoff_va) {
                            ent_addr = kickoff_va;
                            ent_sz = need_sz;
                        } else if (in_addr != 0 && in_sz > 24) {
                            ent_addr = in_addr + 24ull;
                            ent_sz = in_sz - 24ull;
                        }
                    } else if (in_addr != 0 && in_sz > 24) {
                        ent_addr = in_addr + 24ull;
                        ent_sz = in_sz - 24ull;
                    }
                    if (gpfifo_submits_ <= 15) {
                        platform::Log("nvdrv: SubmitGpfifo #%llu (fd=%u entries=%u flags=0x%x fv_in=%u inl_in=0x%llx(%llu) ent=0x%llx(%llu) -> syncpt[%u]=%u)",
                                      static_cast<unsigned long long>(gpfifo_submits_), fd, num_entries, flags, fv_in,
                                      static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                      static_cast<unsigned long long>(ent_addr), static_cast<unsigned long long>(ent_sz),
                                      ch_sp, post_sp1);
                    }
                    if (ent_addr == 0 && num_entries > 0) {
                        static uint32_t s_drop_no_ent_logs = 0u;
                        if (s_drop_no_ent_logs++ < 16u) {
                            platform::Log("nvdrv: WARNING SubmitGpfifo dropped %u entries (io=0x%x fd=%u in=0x%llx(%llu) inl=0x%llx(%llu) kickoff_va=0x%llx)",
                                          num_entries, io_code, fd,
                                          static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                                          static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                          static_cast<unsigned long long>(kickoff_va));
                        }
                    }
                    if (ent_addr != 0 && ent_sz >= 8 && num_entries > 0) {
                        const uint32_t max_e = static_cast<uint32_t>(ent_sz / 8);
                        const uint32_t n = num_entries < max_e ? num_entries : max_e;
                        EnsureGpuThreadStarted();
                        // Release global ipc_mtx_ under dedicated gpfifo_submit_mtx_ so Cores 1-5 audio/HID/fs/vi2
                        // never stall during large pushbuffer copies while preserving strict submit/present order!
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_unlock(&ipc_mtx_);
                        constexpr size_t kMaxSubmitChunkWords = 2097152u;
                        constexpr size_t kChunkReserveCap = 2097152u;
                        const uint32_t pre_sp1 = post_sp1 - sp_inc;
                        const uint8_t* const ent_ptr = fastmem_base_ + ent_addr;
                        auto init_chunk = [&](GpuWorkItem& w, uint32_t rem_e) {
                            w.is_present = false;
                            w.is_offscreen_flush = false;
                            w.syncpt_id = ch_sp;
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = post_sp1;
                            w.channel = static_cast<int32_t>(fd);
                            const size_t er = rem_e < 65536u ? rem_e : 65536u;
                            w.entry_lengths.clear();
                            w.entry_gvas.clear();
                            if (w.entry_lengths.capacity() < er) w.entry_lengths.reserve(er);
                            if (w.entry_gvas.capacity() < er) w.entry_gvas.reserve(er);
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t want_w = est_w < kChunkReserveCap ? est_w : kChunkReserveCap;
                            if (w.words.capacity() < want_w) w.words.reserve(want_w);
                        };
                        auto pop_best_from = [&](std::vector<GpuWorkItem>& pool, uint32_t rem_e) -> GpuWorkItem {
                            GpuWorkItem out{};
                            if (pool.empty()) return out;
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t target = (est_w < kChunkReserveCap) ? est_w : kChunkReserveCap;
                            size_t best_fit = SIZE_MAX;
                            size_t best_fit_cap = SIZE_MAX;
                            size_t largest_idx = 0u;
                            size_t largest_cap = 0u;
                            for (size_t pi = 0u; pi < pool.size(); ++pi) {
                                const size_t c = pool[pi].words.capacity();
                                if (c >= target && c < best_fit_cap) {
                                    best_fit = pi;
                                    best_fit_cap = c;
                                }
                                if (c >= largest_cap) {
                                    largest_cap = c;
                                    largest_idx = pi;
                                }
                            }
                            const size_t pick = (best_fit != SIZE_MAX) ? best_fit : largest_idx;
                            out = std::move(pool[pick]);
                            if (pick + 1u < pool.size()) {
                                pool[pick] = std::move(pool.back());
                            }
                            pool.pop_back();
                            out.words.clear();
                            out.entry_lengths.clear();
                            out.entry_gvas.clear();
                            return out;
                        };
                        auto pop_local_or_refill = [&](uint32_t rem_e) -> GpuWorkItem {
                            if (gpu_local_free_pool_.empty()) {
                                pthread_mutex_lock(&gpu_mtx_);
                                if (!gpu_free_pool_.empty()) {
                                    gpu_local_free_pool_.swap(gpu_free_pool_);
                                }
                                pthread_mutex_unlock(&gpu_mtx_);
                            }
                            return pop_best_from(gpu_local_free_pool_, rem_e);
                        };
                        uint64_t pend_cva = 0ull;
                        size_t pend_words = 0u;
                        auto flush_pend = [&](GpuWorkItem& w) {
                            if (pend_words != 0u) {
                                const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + pend_cva);
                                w.words.append_fast(src_w, pend_words);
                                pend_words = 0u;
                                pend_cva = 0ull;
                            }
                        };
                        auto append_ent = [&](GpuWorkItem& w, uint32_t wl, uint64_t eg) {
                            if (__builtin_expect(w.entry_lengths.size() < w.entry_lengths.capacity() &&
                                                 w.entry_gvas.size() < w.entry_gvas.capacity(), 1)) {
                                w.entry_lengths.push_back_unchecked(wl);
                                w.entry_gvas.push_back_unchecked(eg);
                            } else {
                                w.entry_lengths.push_back(wl);
                                w.entry_gvas.push_back(eg);
                            }
                        };
                        auto flush_mid_chunk = [&](GpuWorkItem& w, uint32_t rem_entries_after) {
                            flush_pend(w);
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = pre_sp1;
                            w.submit_ns = submit_ns;
                            w.queued_ns = platform::NowNs();
                            pthread_mutex_lock(&gpu_mtx_);
                            gpu_queue_.push_back(std::move(w));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            w = pop_best_from(gpu_local_free_pool_, rem_entries_after);
                            init_chunk(w, rem_entries_after);
                        };
                        GpuWorkItem item = pop_local_or_refill(n);
                        init_chunk(item, n);
                        const uint64_t cur_span_ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
                        if (gpfifo_span_epoch_ != cur_span_ep) {
                            for (auto& gse : gpfifo_span_cache_) gse = {};
                            gpfifo_span_mru_ = {};
                            gpfifo_span_epoch_ = cur_span_ep;
                        }
                        auto& span_cache = gpfifo_span_cache_;
                        auto& span_mru = gpfifo_span_mru_;
#ifndef MARIACHII_PUBLIC_BUILD
                        const bool mboot_rec_gp = mboot_recorder_->IsRecording();
                        MbootGpfifoEntry mboot_gp_ents[kMbootMaxGpfifoSampleEntries]{};
                        size_t mboot_gp_cnt = 0u;
                        uint32_t mboot_gp_checked = 0u;
                        uint32_t mboot_gp_unmapped = 0u;
#endif
                        for (uint32_t ei = 0; ei < n; ++ei) {
                            const uint64_t live_ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
                            if (__builtin_expect(gpfifo_span_epoch_ != live_ep, 0)) {
                                for (auto& gse : gpfifo_span_cache_) gse = {};
                                gpfifo_span_mru_ = {};
                                gpfifo_span_epoch_ = live_ep;
                            }
                            uint64_t raw = 0;
                            std::memcpy(&raw, ent_ptr + static_cast<size_t>(ei) * 8u, 8);
                            const uint64_t gva = raw & 0xFFFFFFFFFCull;
                            const uint32_t words = static_cast<uint32_t>((raw >> 42) & 0x1FFFFFull);
                            if (words == 0 || words > 0x1FFFFFu) {
                                static uint32_t s_skip_words_logs = 0u;
                                if (s_skip_words_logs++ < 16u) {
                                    platform::Log("nvdrv: WARNING SubmitGpfifo skipped entry %u/%u (fd=%u raw=0x%llx gva=0x%llx words=%u)",
                                                  ei, n, fd, static_cast<unsigned long long>(raw),
                                                  static_cast<unsigned long long>(gva), words);
                                }
                                continue;
                            }
                            if (!item.entry_lengths.empty() && item.words.size() + pend_words + words > kMaxSubmitChunkWords) {
                                flush_mid_chunk(item, n - ei);
                            }
                            const uint64_t total_bytes = static_cast<uint64_t>(words) * 4ull;
                            const uint64_t gva_end = gva + total_bytes;
                            uint64_t hit_cva = 0;
                            if (__builtin_expect(gva >= span_mru.gva && gva_end <= span_mru.end && span_mru.cva >= 0x100000ull, 1)) {
                                hit_cva = span_mru.cva + (gva - span_mru.gva);
                            } else {
                                const size_t sslot = static_cast<size_t>(((gva >> 16) ^ (gva >> 28)) & 511u);
                                const auto& se = span_cache[sslot];
                                if (gva >= se.gva && gva_end <= se.end && se.cva >= 0x100000ull) {
                                    hit_cva = se.cva + (gva - se.gva);
                                    span_mru = se;
                                } else {
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    if (TranslateGpuVaFullSpanIpc(gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[sslot] = ent;
                                        span_mru = ent;
                                        if (gva_end <= send) {
                                            hit_cva = scva + (gva - sb);
                                        }
                                    }
                                }
                            }
                            if (__builtin_expect(hit_cva != 0, 1)) {
                                if (pend_words != 0u && hit_cva == pend_cva + static_cast<uint64_t>(pend_words) * 4ull) {
                                    pend_words += words;
                                } else {
                                    flush_pend(item);
                                    pend_cva = hit_cva;
                                    pend_words = words;
                                }
#ifndef MARIACHII_PUBLIC_BUILD
                                if (mboot_rec_gp) {
                                    ++mboot_gp_checked;
                                    if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                        mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, hit_cva};
                                    }
                                }
#endif
                                append_ent(item, words, gva);
                            } else {
                                flush_pend(item);
                                const size_t base_w = item.words.size();
                                uint64_t copied = 0;
                                bool span_ok = true;
                                while (copied < total_bytes) {
                                    uint64_t contig = 0;
                                    const uint64_t cur_gva = gva + copied;
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    uint64_t cva = 0;
                                    if (TranslateGpuVaFullSpanIpc(cur_gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        cva = scva + (cur_gva - sb);
                                        contig = send - cur_gva;
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[((cur_gva >> 16) ^ (cur_gva >> 28)) & 511u] = ent;
                                        span_mru = ent;
                                    }
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0) {
                                        span_ok = false;
                                        break;
                                    }
                                    const uint64_t rem = total_bytes - copied;
                                    const uint64_t chunk = (rem < contig) ? rem : contig;
                                    const size_t cw = static_cast<size_t>(chunk >> 2);
                                    if (cw > 0u) {
                                        const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + cva);
                                        item.words.append_fast(src_w, cw);
                                        copied += static_cast<uint64_t>(cw) * 4ull;
                                    } else {
                                        uint8_t tail_b[4]{};
                                        uint64_t got = 0;
                                        while (got < 4ull && copied + got < total_bytes) {
                                            uint64_t tc = 0;
                                            const uint64_t tcva = TranslateGpuVaSpanIpc(gva + copied + got, &tc);
                                            if (tcva < 0x100000ull || tcva >= 0x4000000000ull || tc == 0) {
                                                span_ok = false;
                                                break;
                                            }
                                            const uint64_t take = (4ull - got < tc) ? (4ull - got) : tc;
                                            std::memcpy(tail_b + got, fastmem_base_ + tcva, static_cast<size_t>(take));
                                            got += take;
                                        }
                                        if (!span_ok) break;
                                        uint32_t tw = 0;
                                        std::memcpy(&tw, tail_b, 4);
                                        item.words.push_back(tw);
                                        copied += 4ull;
                                    }
                                }
                                if (!span_ok) {
                                    static uint32_t s_bad_span_logs = 0u;
                                    if (s_bad_span_logs++ < 16u) {
                                        platform::Log("nvdrv: WARNING SubmitGpfifo unmapped GPFIFO entry %u/%u (fd=%u gva=0x%llx words=%u copied=%llu/%llu)",
                                                      ei, n, fd, static_cast<unsigned long long>(gva), words,
                                                      static_cast<unsigned long long>(copied),
                                                      static_cast<unsigned long long>(total_bytes));
                                    }
#ifndef MARIACHII_PUBLIC_BUILD
                                    if (mboot_rec_gp) {
                                        ++mboot_gp_checked;
                                        ++mboot_gp_unmapped;
                                        if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                            mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, 0ull};
                                        }
                                    }
#endif
                                    item.words.resize_shrink(base_w);
                                    continue;
                                }
#ifndef MARIACHII_PUBLIC_BUILD
                                if (mboot_rec_gp) {
                                    ++mboot_gp_checked;
                                    if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                        mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, TranslateGpuVaLockFree(gva)};
                                    }
                                }
#endif
                                append_ent(item, words, gva);
                            }
                            if (item.words.size() + pend_words >= kMaxSubmitChunkWords && ei + 1u < n) {
                                flush_mid_chunk(item, n - (ei + 1u));
                            }
                        }
                        flush_pend(item);
                        if (!item.entry_lengths.empty() || bumped_sp1) {
                            item.pre_syncpt1 = pre_sp1;
                            item.post_syncpt1 = post_sp1;
                            pthread_mutex_lock(&gpu_mtx_);
                            item.submit_ns = submit_ns;
                            item.queued_ns = platform::NowNs();
                            gpu_queue_.push_back(std::move(item));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                        } else if (item.words.capacity() > 0u) {
                            if (gpu_local_free_pool_.size() < 24u) {
                                gpu_local_free_pool_.push_back(std::move(item));
                            }
                        }
#ifndef MARIACHII_PUBLIC_BUILD
                        if (mboot_rec_gp && mboot_gp_checked > 0u) {
                            mboot_recorder_->RecordGpfifoValidate(fd, mboot_gp_ents, mboot_gp_cnt,
                                                                 mboot_gp_checked, mboot_gp_unmapped);
                        }
#endif
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    } else if (bumped_sp1) {
                        EnsureGpuThreadStarted();
                        GpuWorkItem item{};
                        item.is_present = false;
                        item.syncpt_id = ch_sp;
                        item.pre_syncpt1 = post_sp1 - sp_inc;
                        item.post_syncpt1 = post_sp1;
                        item.channel = static_cast<int32_t>(fd);
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                        item.submit_ns = submit_ns;
                        item.queued_ns = platform::NowNs();
                        gpu_queue_.push_back(std::move(item));
                        pthread_cond_signal(&gpu_cv_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                    }
                }
            } else if (io_code == 0x0101u) { // NVMAP_IOC_CREATE
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t req_sz = 0;
                    std::memcpy(&req_sz, fastmem_base_ + out_addr, 4);
                    const uint32_t h = next_nvmap_handle_++;
                    NvMapHandleObj ent{};
                    ent.orig_size = req_sz;
                    ent.size = (req_sz + 0xFFFu) & ~0xFFFu;
                    nv_nvmap_handles_[h] = ent;
                    std::memcpy(fastmem_base_ + out_addr + 4, &h, 4);
                }
            } else if (io_code == 0x0104u) { // NVMAP_IOC_ALLOC
                if (in_addr != 0 && in_sz >= 32) {
                    uint32_t h = 0, heap_mask = 0, alloc_flags = 0, align = 0x1000u;
                    uint8_t kind = 0;
                    uint64_t addr = 0;
                    std::memcpy(&h, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&heap_mask, fastmem_base_ + in_addr + 4, 4);
                    std::memcpy(&alloc_flags, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&align, fastmem_base_ + in_addr + 12, 4);
                    std::memcpy(&kind, fastmem_base_ + in_addr + 16, 1);
                    std::memcpy(&addr, fastmem_base_ + in_addr + 24, 8);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        hit->second.heap_mask = heap_mask;
                        hit->second.alloc_flags = alloc_flags;
                        hit->second.align = (align < 0x1000u) ? 0x1000u : align;
                        hit->second.kind = kind;
                        hit->second.cpu_addr = addr;
                        hit->second.allocated = true;
                    }
                }
            } else if (io_code == 0x0105u) { // NVMAP_IOC_FREE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t h = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        std::vector<std::pair<uint64_t, uint64_t>> unmap_spans;
                        for (auto mit = nv_as_mappings_.begin(); mit != nv_as_mappings_.end(); ) {
                            if (mit->second.handle == h) {
                                const uint64_t mlo = mit->second.gpu_va;
                                const uint64_t mhi = mlo + mit->second.size;
                                uint64_t cur = mlo;
                                while (cur < mhi) {
                                    const GpuVaMap* am = FindGpuMapLockFree(cur);
                                    if (am == nullptr) {
                                        uint64_t next_g = mhi;
                                        const size_t mc_u = gpu_map_count_.load(std::memory_order_acquire);
                                        for (size_t j = 0; j < mc_u; ++j) {
                                            const uint64_t gj = gpu_maps_[j].gpu_va;
                                            if (gj > cur && gj < next_g) next_g = gj;
                                        }
                                        cur = next_g;
                                        continue;
                                    }
                                    const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                                    const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                                    const uint64_t seg_end = (span_end < mhi) ? span_end : mhi;
                                    if (span.cpu_va != 0ull && span.is_implicit == 0u && span.handle == h) {
                                        unmap_spans.push_back({cur, seg_end - cur});
                                    }
                                    cur = seg_end;
                                }
                                mit = nv_as_mappings_.erase(mit);
                            } else {
                                ++mit;
                            }
                        }
                        for (const auto& sp : unmap_spans) {
                            AddGpuMap({sp.first, 0ull, sp.second, 0u, 0ull}, false);
                        }
                        if (!unmap_spans.empty()) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        host1x_video_->FreeNvMapHandle(h);
                        std::memcpy(fastmem_base_ + out_addr + 8, &hit->second.cpu_addr, 8);
                        std::memcpy(fastmem_base_ + out_addr + 16, &hit->second.size, 4);
                        nv_nvmap_handles_.erase(hit);
                    }
                }
            } else if (io_code == 0x0109u) { // NVMAP_IOC_PARAM
                if (out_addr != 0 && out_sz >= 12) {
                    uint32_t h = 0, ptype = 0, rval = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&ptype, fastmem_base_ + out_addr + 4, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        switch (ptype) {
                        case 1u: rval = hit->second.orig_size; break;
                        case 2u: rval = hit->second.align; break;
                        case 3u: rval = static_cast<uint32_t>(-22); break;
                        case 4u: rval = hit->second.allocated ? 0x40000000u : 0u; break;
                        case 5u: rval = hit->second.kind; break;
                        default: rval = 0u; break;
                        }
                    } else {
                        nv_err = 0xBu; // BadValue
                    }
                    std::memcpy(fastmem_base_ + out_addr + 8, &rval, 4);
                }
            } else if (io_code == 0x0103u || io_code == 0x010Eu) { // NVMAP_IOC_FROM_ID / GET_ID
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t id_or_h = 0;
                    std::memcpy(&id_or_h, fastmem_base_ + out_addr + (io_code == 0x0103u ? 0 : 4), 4);
                    std::memcpy(fastmem_base_ + out_addr + (io_code == 0x0103u ? 4 : 0), &id_or_h, 4);
                }
            } else if (io_code == 0x001Bu && dev_kind == NvDevKind::Ctrl) { // NvOsGetConfigU32
                nv_err = 0x30006u; // ConfigVarNotFound
            } else if ((io_code == 0x001Cu || io_code == 0x001Fu || io_code == 0x0020u || io_code == 0x0021u) &&
                       dev_kind == NvDevKind::Ctrl) {
                // SYNCPT_CLEAR_EVENT_WAIT / ALLOC_EVENT / FREE_EVENT / FREE_EVENT_BATCH
                uint64_t arg = 0ull;
                const uint64_t arg_sz = (io_code == 0x0021u) ? 8ull : 4ull;
                if (out_addr != 0 && out_sz >= arg_sz) {
                    std::memcpy(&arg, fastmem_base_ + out_addr, static_cast<size_t>(arg_sz));
                } else if (in_addr != 0 && in_sz >= arg_sz && in_addr <= memory::kFastmemSize - arg_sz) {
                    std::memcpy(&arg, fastmem_base_ + in_addr, static_cast<size_t>(arg_sz));
                }
                if (io_code == 0x0021u) {
                    for (uint32_t i = 0; i < kNvCtrlEventSlots; ++i) {
                        if ((arg >> i) & 1ull) DisarmNvCtrlEvent(i);
                    }
                    nv_ctrl_event_alloc_mask_ &= ~arg;
                } else {
                    const uint32_t ev_slot = (io_code == 0x001Cu) ? NvCtrlEventSlot(static_cast<uint32_t>(arg))
                                                                  : static_cast<uint32_t>(arg);
                    if (ev_slot >= kNvCtrlEventSlots) {
                        nv_err = 0x4u; // NvResult::BadParameter
                    } else if (io_code == 0x001Fu) {
                        nv_ctrl_event_alloc_mask_ |= 1ull << ev_slot;
                    } else {
                        DisarmNvCtrlEvent(ev_slot);
                        if (io_code == 0x0020u) {
                            nv_ctrl_event_alloc_mask_ &= ~(1ull << ev_slot);
                        } else if (clear_event_fn_) {
                            clear_event_fn_(signal_event_ctx_, NvCtrlEventHandle(fd, ev_slot));
                        }
                    }
                }
            } else if ((io_code == 0x001Du || io_code == 0x001Eu) && dev_kind == NvDevKind::Ctrl) { // EventWait
                if (out_addr != 0 && out_sz >= 16) {
                    uint32_t sp_id = 0, thresh = 0, timeout_us = 0;
                    std::memcpy(&sp_id, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&thresh, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&timeout_us, fastmem_base_ + out_addr + 8, 4);
                    if (sp_id >= kMaxSyncpoints) {
                        nv_err = 0x4u; // NvResult::BadParameter
                    } else {
                        uint32_t cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                        if (thresh != 0u && static_cast<int32_t>(cur_v - thresh) < 0) {
                            if (timeout_us == 0u) {
                                // Non-blocking poll: trigger non-blocking slot fence poll (never stall on in-flight GPU work).
                                if (IsGpuSyncpt(sp_id) &&
                                    thresh <= __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE)) {
                                    syncpt1_poll_req_.store(true, std::memory_order_release);
                                    pthread_mutex_lock(&gpu_mtx_);
                                    pthread_cond_signal(&gpu_cv_);
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                                nv_err = 0x5u; // NvResult::Timeout
                            } else if (sp_id == kVi2ReleaseSyncpt) {
                                vi2_rel_wait_seen_.store(true, std::memory_order_release);
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint32_t issued = vi2_rel_issued_.load(std::memory_order_acquire);
                                if (thresh <= issued) {
                                    pthread_mutex_lock(&vsync_mtx_);
                                    while (!gpu_stop_ && !vsync_stop_.load(std::memory_order_acquire)) {
                                        cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                        if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                        pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                    }
                                    pthread_mutex_unlock(&vsync_mtx_);
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else if (IsGpuSyncpt(sp_id)) {
                                // Horizon does not block here: the driver arms the event slot, returns Timeout
                                // with the event id, and the guest waits on the QueryEvent handle.
                                uint32_t ev_slot = 0u;
                                std::memcpy(&ev_slot, fastmem_base_ + out_addr + 12, 4);
                                if (io_code == 0x001Du) {
                                    pthread_mutex_lock(&gpu_mtx_);
                                    ev_slot = PickNvCtrlEventSlotLocked(sp_id);
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                                if (ev_slot >= kNvCtrlEventSlots) {
                                    nv_err = 0x4u; // NvResult::BadParameter
                                } else {
                                    const uint32_t ev = NvCtrlEventHandle(fd, ev_slot);
                                    if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, ev);
                                    pthread_mutex_lock(&gpu_mtx_);
                                    cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                    if (static_cast<int32_t>(cur_v - thresh) < 0) {
                                        Syncpt1Waiter& w = syncpt1_waiters_[kNx2SyncptSlots + ev_slot];
                                        if (!w.active) ++active_syncpt1_waiters_;
                                        w = {true, sp_id, thresh, ev};
                                        if (io_code == 0x001Du) nv_ctrl_event_alloc_mask_ |= 1ull << ev_slot;
                                        if (!gpu_wait_mask_.fetch_or(1u << sp_id, std::memory_order_relaxed))
                                            gpu_wait_armed_ns_.store(platform::NowNs(), std::memory_order_relaxed);
                                        sync_trace::Record(
                                            sync_trace::Kind::WaitArmed, gpu_present_submitted_, 0ull,
                                            submit_seq_counter_, 0u, kNx2SyncptSlots + ev_slot,
                                            sync_trace::PackSpScope(static_cast<uint8_t>(sp_id), 1u, 0u, 0u),
                                            thresh, cur_v, ev, 0u);
                                        pthread_cond_signal(&gpu_cv_);
                                        nv_err = 0x5u; // NvResult::Timeout
                                        cur_v = (io_code == 0x001Du)
                                                    ? (ev_slot | ((sp_id & 0xFFFu) << 16) | kNvCtrlEventIdValid)
                                                    : (ev_slot | (sp_id << 4));
                                    }
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                            } else if (sp_id >= 30u && sp_id < 46u) {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const bool infinite = (timeout_us == 0xFFFFFFFFu);
                                const uint64_t deadline_ns = infinite ? 0ull
                                    : (platform::NowNs() + static_cast<uint64_t>(timeout_us) * 1000ull);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                while (!gpu_stop_ &&
                                       static_cast<int32_t>((cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE)) - thresh) < 0) {
                                    if (infinite) {
                                        pthread_cond_wait(&host1x_sp_cv_, &host1x_sp_mtx_);
                                    } else {
                                        const uint64_t now = platform::NowNs();
                                        if (now >= deadline_ns) break;
                                        struct timespec ts {};
                                        clock_gettime(CLOCK_REALTIME, &ts);
                                        const uint64_t rem = std::min<uint64_t>(deadline_ns - now, 250'000'000ull);
                                        ts.tv_sec += static_cast<time_t>(rem / 1'000'000'000ull);
                                        ts.tv_nsec += static_cast<long>(rem % 1'000'000'000ull);
                                        if (ts.tv_nsec >= 1'000'000'000l) { ts.tv_sec += 1; ts.tv_nsec -= 1'000'000'000l; }
                                        pthread_cond_timedwait(&host1x_sp_cv_, &host1x_sp_mtx_, &ts);
                                    }
                                }
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint64_t deadline = platform::NowNs() +
                                                          std::min<uint64_t>(timeout_us, 50000u) * 1000ull;
                                while (!gpu_stop_) {
                                    cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                    if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                    if (platform::NowNs() >= deadline) break;
                                    sched_yield();
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            }
                        }
                        std::memcpy(fastmem_base_ + out_addr + 12, &cur_v, 4);
                    }
                }
            } else if (dev_kind == NvDevKind::NvDec || dev_kind == NvDevKind::Vic) {
                uint32_t ch_syncpt = (dev_kind == NvDevKind::NvDec) ? 30u : 31u;
                auto spit = nv_fd_host1x_sp_.find(fd);
                if (spit != nv_fd_host1x_sp_.end()) ch_syncpt = spit->second;
                if (io_code == 0x4801u) { // SetNVMAPfd
                    // Accepted.
                } else if (io_code == 0x0002u) { // GetSyncpoint
                    if (out_addr != 0 && out_sz >= 8) {
                        std::memcpy(fastmem_base_ + out_addr + 4, &ch_syncpt, 4);
                    }
                } else if (io_code == 0x0003u) { // GetWaitbase
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t wb = 0u;
                        std::memcpy(fastmem_base_ + out_addr + 4, &wb, 4);
                    }
                } else if (io_code == 0x0007u) { // SetSubmitTimeout
                    // Accepted.
                } else if (io_code == 0x0023u) { // GetClkRate
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t clk[2] = {614400000u, 0u};
                        std::memcpy(fastmem_base_ + out_addr, clk, 8);
                    }
                } else if (io_code == 0x0009u) { // MapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            uint64_t cpu_va = 0;
                            uint64_t sz = 0x1000u;
                            auto hit = nv_nvmap_handles_.find(mh);
                            if (hit != nv_nvmap_handles_.end()) {
                                cpu_va = hit->second.cpu_addr;
                                if (hit->second.size > sz) sz = hit->second.size;
                            }
                            const uint32_t pin_addr = host1x_video_->MapBuffer(mh, cpu_va, sz);
                            std::memcpy(fastmem_base_ + eoff + 4u, &pin_addr, 4);
                        }
                    }
                } else if (io_code == 0x000Au) { // UnmapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            host1x_video_->UnmapBuffer(mh);
                        }
                        std::memset(fastmem_base_ + out_addr, 0, static_cast<size_t>(out_sz));
                    }
                } else if (io_code == 0x0001u) { // Submit
                    if (out_addr != 0 && out_sz >= 16) {
                        uint32_t hdr[4]{};
                        std::memcpy(hdr, fastmem_base_ + out_addr, 16);
                        const uint64_t cmd_n = hdr[0];
                        const uint64_t reloc_n = hdr[1];
                        const uint64_t syncpt_n = hdr[2];
                        const uint64_t fence_n = hdr[3];
                        const uint64_t syncpt_off = 16ull + cmd_n * 12ull + reloc_n * 16ull + reloc_n * 4ull;
                        const uint64_t fence_off = syncpt_off + syncpt_n * 20ull;
                        const auto chit = nv_fd_host1x_ch_.find(fd);
                        const bool have_ch = (chit != nv_fd_host1x_ch_.end() && chit->second != 0u);
                        bool pushed_any_cmd = false;
                        if (have_ch && cmd_n > 0ull) {
                            for (uint64_t ci = 0; ci < cmd_n; ++ci) {
                                const uint64_t coff = 16ull + ci * 12ull;
                                if (coff + 12ull > out_sz) break;
                                uint32_t cb_mem_id = 0, cb_off = 0, cb_words = 0;
                                std::memcpy(&cb_mem_id, fastmem_base_ + out_addr + coff + 0ull, 4);
                                std::memcpy(&cb_off,    fastmem_base_ + out_addr + coff + 4ull, 4);
                                std::memcpy(&cb_words,  fastmem_base_ + out_addr + coff + 8ull, 4);
                                if (cb_words == 0u || cb_words > 262144u) continue;
                                auto hit = nv_nvmap_handles_.find(cb_mem_id);
                                if (hit == nv_nvmap_handles_.end() || hit->second.cpu_addr == 0ull) continue;
                                const uint64_t need_bytes = static_cast<uint64_t>(cb_off) +
                                                            static_cast<uint64_t>(cb_words) * 4ull;
                                if (need_bytes > hit->second.size) continue;
                                host1x_video_->Submit(
                                    chit->second,
                                    reinterpret_cast<const uint32_t*>(fastmem_base_ + hit->second.cpu_addr + cb_off),
                                    static_cast<size_t>(cb_words));
                                pushed_any_cmd = true;
                            }
                        }
                        for (uint64_t si = 0; si < syncpt_n; ++si) {
                            const uint64_t soff = syncpt_off + si * 20ull;
                            if (soff + 8ull > out_sz) break;
                            uint32_t sp_id = 0, incrs = 0;
                            std::memcpy(&sp_id, fastmem_base_ + out_addr + soff, 4);
                            std::memcpy(&incrs, fastmem_base_ + out_addr + soff + 4ull, 4);
                            const uint32_t slot_sp = sp_id % kMaxSyncpoints;
                            const uint32_t thresh = __atomic_add_fetch(&host1x_submitted_syncpt_[slot_sp], incrs, __ATOMIC_RELEASE);
                            if (!pushed_any_cmd && incrs > 0u) {
                                const uint32_t new_val = __atomic_add_fetch(&syncpoints_[slot_sp], incrs, __ATOMIC_RELEASE);
                                MirrorSyncptValue(slot_sp, new_val);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                pthread_cond_broadcast(&host1x_sp_cv_);
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                            }
                            if (si < fence_n && fence_off + (si + 1ull) * 4ull <= out_sz) {
                                std::memcpy(fastmem_base_ + out_addr + fence_off + si * 4ull, &thresh, 4);
                            }
                        }
                    }
                }
            }
            if (out_addr != 0 && out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_addr, static_cast<size_t>(out_sz));
            if (inl_out_addr != 0 && inl_out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), inl_out_addr, static_cast<size_t>(inl_out_sz));
            const uint32_t out[2] = {nv_err, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // Close(fd)
            auto h1x_it = nv_fd_host1x_ch_.find(args[0]);
            if (h1x_it != nv_fd_host1x_ch_.end()) {
                host1x_video_->CloseChannel(h1x_it->second);
                nv_fd_host1x_ch_.erase(h1x_it);
            }
            nv_fd_host1x_sp_.erase(args[0]);
            nv_fd_kind_.erase(args[0]);
            nv_as_state_.erase(args[0]);
            nv_ch_user_data_.erase(args[0]);
            nv_ch_syncpt_.erase(args[0]);
            for (auto qit = nv_query_events_.begin(); qit != nv_query_events_.end(); ) {
                if ((qit->first >> 32) == args[0]) qit = nv_query_events_.erase(qit);
                else ++qit;
            }
            static uint32_t s_nv_close_logs = 0u;
            if (++s_nv_close_logs <= 32u) {
                platform::Log("nvdrv: Close(fd=%u)", args[0]);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            const uint64_t pb_va = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
            const uint32_t words = args[2];
            if (stage1_ && pb_va != 0 && words > 0 && words <= 1024 * 1024) {
                if (!frame_open_) {
                    stage1_->BeginFrame();
                    frame_open_ = true;
                }
                stage1_->ProcessPushbuffer(reinterpret_cast<const uint32_t*>(fastmem_base_ + pb_va), words);
                ++gpfifo_submits_;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 10) { // NvMapCreate(size: u32) -> handle
            const uint32_t sz = args[0];
            for (auto& m : nvmaps_) {
                if (m.handle == 0) {
                    m.handle = next_nvmap_handle_++;
                    m.size = sz;
                    m.guest_va = 0;
                    m.gpu_iova = 0;
                    const uint32_t out[2] = {m.handle, 0};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // NvMapAlloc(handle: u32, guest_va: u64) -> gpu_iova: u64
            const uint32_t h = args[0];
            const uint64_t gva = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
            for (auto& m : nvmaps_) {
                if (m.handle == h) {
                    m.guest_va = gva;
                    m.gpu_iova = next_gpu_iova_;
                    next_gpu_iova_ += (static_cast<uint64_t>(m.size) + 0xFFFFull) & ~0xFFFFull;
                    const uint32_t out[2] = {static_cast<uint32_t>(m.gpu_iova & 0xFFFFFFFFu),
                                             static_cast<uint32_t>(m.gpu_iova >> 32)};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 20) { // NvHostCtrl SyncptWait(id: u32, thresh: u32) -> val
            const uint32_t id = args[0] % kMaxSyncpoints;
            const uint32_t thresh = args[1];
            if (IsGpuSyncpt(id) && thresh <= __atomic_load_n(&submitted_gpu_syncpt_[id], __ATOMIC_ACQUIRE)) {
                uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                if (cur < thresh) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    const uint64_t t_spg0 = platform::NowNs();
                    pthread_mutex_lock(&gpu_mtx_);
                    ++active_syncpt1_waiters_;
                    pthread_cond_signal(&gpu_cv_);
                    while (!gpu_stop_ && (cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE)) < thresh) {
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                    }
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                    pthread_mutex_unlock(&gpu_mtx_);
                    acc_guest_sp_wait_ns_.fetch_add(platform::NowNs() - t_spg0, std::memory_order_relaxed);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            if (IsGpuSyncpt(id)) {
                // Never advance GPU syncpoints past submitted_gpu_syncpt_[id].
                const uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            const uint32_t prev = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
            const uint32_t val = (prev < thresh) ? thresh : prev;
            if (prev < thresh) __atomic_store_n(&syncpoints_[id], thresh, __ATOMIC_RELEASE);
            const uint32_t out[2] = {val, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
            return kResultSuccess;
        }
        if (cmd_id == 2) {
            bool ok = false;
            if (stage1_ && recorder_ && frame_open_) {
                stage1_->EndFrame();
                frame_open_ = false;
                if (!stage1_->Passes().empty() && !stage1_->Draws().empty()) {
                    OnGuestPresent();
                    const auto t = recorder_->RenderFrameParallel(
                        stage1_->Passes(), stage1_->Draws(), 4, video_out_, /*present_wsi=*/true);
                    ok = t.ok;
                    last_gpu_rec_ms_ = t.cpu_record_ms;
                    last_gpu_busy_ms_ = t.gpu_busy_ms;
                }
            }
            WriteCmifResponse(tls, ok ? kResultSuccess : kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        return kResultSuccess;
}


} // namespace mariachii::kernel

// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <sys/mman.h>


namespace mariachii::gpu {

void Stage1FrontEnd::ProcessPushbuffer(const uint32_t* words, size_t count, uint64_t base_gpu_va, uint32_t next_hdr) {
    if (__builtin_expect(raw_capture_active_, 0)) {
        RecordRawPushbuf(channels_[cur_channel_].id, words, count, base_gpu_va, next_hdr);
    }
    if (__builtin_expect(prof_frame_, 0)) ++prof_pb_calls_;
    ++stats_.submits;
    stats_.pushbuffer_words += static_cast<uint32_t>(count);
    if (__builtin_expect(parked_channels_ == 0u, 1)) {
        const size_t done = ParseWords(words, count, base_gpu_va, next_hdr);
        if (__builtin_expect(done < count, 0)) {
            ParkWords(channels_[cur_channel_], words + done, count - done,
                      base_gpu_va != 0 ? base_gpu_va + done * 4ull : 0ull);
        }
        if (__builtin_expect(parked_channels_ != 0u, 0)) ResumeParkedChannels();
    } else {
        ChannelState& ch = channels_[cur_channel_];
        if (ch.suspended || ch.parked_next < ch.parked_runs.size()) {
            ParkWords(ch, words, count, base_gpu_va); // behind what this channel already has waiting
        } else {
            const size_t done = ParseWords(words, count, base_gpu_va, next_hdr);
            if (done < count) ParkWords(ch, words + done, count - done, base_gpu_va != 0 ? base_gpu_va + done * 4ull : 0ull);
        }
        if (parked_channels_ != 0 &&
            (resume_pending_ || parked_match_gen_ != parked_poll_gen_ || (stats_.submits & 255u) == 0u)) {
            ResumeParkedChannels();
        }
    }
    FlushActiveRt();
}

void Stage1FrontEnd::ProcessSubmissionEntries(const uint32_t* words, size_t total_words,
                                              const uint32_t* lengths, const uint64_t* gvas,
                                              size_t gvas_size, size_t n_ent, Progress* progress) {
    if (!words || !lengths || n_ent == 0u) return;
    Progress* const prev_progress = active_progress_;
    active_progress_ = progress;
    size_t words_since_progress = 0u;
    size_t off = 0u;
    for (size_t ei = 0u; ei < n_ent; ++ei) {
        size_t len = lengths[ei];
        if (len == 0u || off + len > total_words) {
            off += len;
            continue;
        }
        const uint64_t egva = (gvas != nullptr && ei < gvas_size) ? gvas[ei] : 0ull;
        uint32_t merged_cnt = 1u;
        const bool cur_ch_parked = (parked_channels_ != 0u) &&
            (channels_[cur_channel_].suspended || channels_[cur_channel_].parked_next < channels_[cur_channel_].parked_runs.size());
        if (__builtin_expect(!raw_capture_active_ && !cur_ch_parked, 1)) {
            while (ei + 1u < n_ent && len < 4096u && (progress == nullptr || (ei & 31u) != 31u)) {
                const uint32_t nlen = lengths[ei + 1u];
                if (nlen == 0u || off + len + nlen > total_words) break;
                const uint64_t ngva = (gvas != nullptr && (ei + 1u) < gvas_size) ? gvas[ei + 1u] : 0ull;
                const bool contig_gva = (egva == 0ull && ngva == 0ull) ||
                                        (egva != 0ull && ngva == egva + len * 4ull);
                if (!contig_gva) break;
                ++ei;
                len += nlen;
                ++merged_cnt;
            }
        }
        const uint32_t next_hdr = (ei + 1u < n_ent && lengths[ei + 1u] > 0u && off + len < total_words)
                                      ? words[off + len]
                                      : 0u;
        if (__builtin_expect(raw_capture_active_, 0)) {
            RecordRawPushbuf(channels_[cur_channel_].id, words + off, len, egva, next_hdr);
        }
        if (__builtin_expect(prof_frame_, 0)) ++prof_pb_calls_;
        stats_.submits += merged_cnt;
        stats_.pushbuffer_words += len;
        const bool ch_is_active =
            (parked_channels_ == 0u) ||
            (!channels_[cur_channel_].suspended &&
             channels_[cur_channel_].parked_next >= channels_[cur_channel_].parked_runs.size());
        if (ch_is_active && egva != 0ull && (rem_words_ != 0u || parked_split_count_ != 0u)) {
            bool park_call = false;
            if (rem_words_ != 0u && rem_method_ < kM3dMacroBase &&
                split_method_end_ != 0ull && egva != split_method_end_ && len != rem_words_ &&
                gvas != nullptr) {
                for (size_t fi = ei + 1u; fi < n_ent && fi < gvas_size; ++fi) {
                    if (gvas[fi] == split_method_end_) {
                        park_call = true;
                        break;
                    }
                }
            }
            if (park_call || parked_split_count_ != 0u) {
                ResolveSplitMethod(egva, park_call);
            }
        }
        if (__builtin_expect(parked_channels_ == 0u, 1)) {
            const size_t done = ParseWords(words + off, len, egva, next_hdr);
            if (rem_words_ != 0u && egva != 0ull && done == len) {
                split_method_end_ = egva + static_cast<uint64_t>(len) * 4ull;
            }
            if (__builtin_expect(done < len, 0)) {
                ParkWords(channels_[cur_channel_], words + off + done, len - done,
                          egva != 0 ? egva + done * 4ull : 0ull);
            }
            if (__builtin_expect(parked_channels_ != 0u, 0)) ResumeParkedChannels();
        } else {
            ChannelState& ch = channels_[cur_channel_];
            if (ch.suspended || ch.parked_next < ch.parked_runs.size()) {
                ParkWords(ch, words + off, len, egva);
            } else {
                const size_t done = ParseWords(words + off, len, egva, next_hdr);
                if (rem_words_ != 0u && egva != 0ull && done == len) {
                    split_method_end_ = egva + static_cast<uint64_t>(len) * 4ull;
                }
                if (done < len) {
                    ParkWords(ch, words + off + done, len - done, egva != 0 ? egva + done * 4ull : 0ull);
                }
            }
            if (parked_channels_ != 0 &&
                (resume_pending_ || parked_match_gen_ != parked_poll_gen_ || (ei & 255u) == 255u)) {
                ResumeParkedChannels();
            }
        }
        off += len;
        words_since_progress += len;
        if (((ei & 31u) == 31u || words_since_progress >= 1024u) && progress) {
            words_since_progress = 0u;
            if (__builtin_expect(progress->pending.load(std::memory_order_relaxed), 0) &&
                progress->pending.exchange(false, std::memory_order_acquire)) {
                const uint64_t start = platform::NowNs();
                progress->service(progress->owner);
                progress->service_ns += platform::NowNs() - start;
            }
        }
    }
    if (parked_channels_ != 0u) {
        ResumeParkedChannels();
    }
    active_progress_ = prev_progress;
    FlushActiveRt();
}

void Stage1FrontEnd::UploadInlineWords(const uint32_t* words, size_t n) {
    if (!n) return;
    stats_.cb_inline_words += static_cast<uint32_t>(n);
    const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
    const uint32_t cb_sz = regs_[kM3dCbSize];
    uint32_t& cb_pos = regs_[kM3dCbPos];
    if (cb_va != 0 && gpu_va_fn_ != nullptr) {
        size_t rem_bytes = n * 4u;
        if (cb_sz > 0 && cb_pos < cb_sz) {
            const size_t avail = cb_sz - cb_pos;
            if (rem_bytes > avail) rem_bytes = avail;
        } else if (cb_sz > 0) {
            rem_bytes = 0;
        }
        const uint32_t eff_sz = cb_sz ? cb_sz : 65536u;
        if (__builtin_expect(rem_bytes > 0u && !current_cb_page_may_ssbo_ &&
                             last_inline_cb_va_ == cb_va && last_inline_cb_epoch_ == cb_inline_epoch_ &&
                             last_inline_cb_size_ >= eff_sz, 1)) {
            const uint64_t gva = cb_va + cb_pos;
            const uint64_t page = gva & ~0xFFFull;
            const uint32_t pg_off = static_cast<uint32_t>(gva & 0xFFFu);
            if (__builtin_expect(page == current_cb_page_va_ && current_cb_page_ptr_ != nullptr &&
                                 pg_off + rem_bytes <= 0x1000u &&
                                 last_dirty_cb_page_va_ == page && last_dirty_cb_epoch_ == cb_inline_epoch_, 1)) {
                std::memcpy(current_cb_page_ptr_ + pg_off, words, rem_bytes);
                cb_pos += static_cast<uint32_t>(n * 4u);
                return;
            }
        }
        const uint64_t gva0 = cb_va + cb_pos;
        const size_t pg_off0 = static_cast<size_t>(gva0 & 0xFFFu);
        if (__builtin_expect(rem_bytes > 0u && pg_off0 + rem_bytes <= 0x1000u, 1)) {
            const uint64_t page = gva0 & ~0xFFFull;
            if (ResolveCbPage(page) != nullptr) {
                bool is_gpu_ssbo = false;
                if (__builtin_expect(current_cb_page_may_ssbo_, 0) &&
                    MayTouchGpuWrittenSsbo(gva0, rem_bytes)) {
                    RecordInlineSsboWrite(gva0, words, rem_bytes);
                    is_gpu_ssbo = IsInsideGpuWrittenSsbo(gva0, rem_bytes);
                }
                uint8_t* dst_p = current_cb_page_ptr_ + pg_off0;
                bool diff;
                if (rem_bytes == 12u) {
                    uint64_t a0, b0;
                    uint32_t a1, b1;
                    std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, words, 8);
                    std::memcpy(&a1, dst_p + 8, 4); std::memcpy(&b1, words + 2, 4);
                    diff = (a0 != b0) || (a1 != b1);
                } else if (rem_bytes == 16u) {
                    uint64_t a0, b0, a1, b1;
                    std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, words, 8);
                    std::memcpy(&a1, dst_p + 8, 8); std::memcpy(&b1, words + 2, 8);
                    diff = (a0 != b0) || (a1 != b1);
                } else if (rem_bytes == 8u) {
                    uint64_t a0, b0;
                    std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, words, 8);
                    diff = (a0 != b0);
                } else if (rem_bytes == 4u) {
                    uint32_t a0, b0;
                    std::memcpy(&a0, dst_p, 4); std::memcpy(&b0, words, 4);
                    diff = (a0 != b0);
                } else {
                    diff = (std::memcmp(dst_p, words, rem_bytes) != 0);
                }
                if (diff) {
                    PrepareInlineCbufFast(cb_va, cb_sz);
                    std::memcpy(dst_p, words, rem_bytes);
                    if (!is_gpu_ssbo &&
                        (last_dirty_cb_page_va_ != page || last_dirty_cb_epoch_ != cb_inline_epoch_)) {
                        const uint8_t* dp_now = ActiveDirtyPages();
                        if (last_dirty_cb_page_va_ != page || dp_now != last_dirty_dp_) {
                            MarkDirtyHostPtr(current_cb_page_ptr_, 4u);
                            last_dirty_dp_ = dp_now;
                        }
                        last_dirty_cb_page_va_ = page;
                        last_dirty_cb_epoch_ = cb_inline_epoch_;
                    }
                }
            }
        } else {
        size_t done = 0;
        bool changed = false;
        const auto* src_bytes = reinterpret_cast<const uint8_t*>(words);
        while (done < rem_bytes) {
            const uint64_t gva = cb_va + cb_pos + done;
            const size_t page_rem = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
            const size_t chunk = (rem_bytes - done) < page_rem ? (rem_bytes - done) : page_rem;
            const uint64_t page = gva & ~0xFFFull;
            if (ResolveCbPage(page) != nullptr) {
                bool is_gpu_ssbo = false;
                if (__builtin_expect(current_cb_page_may_ssbo_, 0) &&
                    MayTouchGpuWrittenSsbo(gva, chunk)) {
                    RecordInlineSsboWrite(gva, src_bytes + done, chunk);
                    is_gpu_ssbo = IsInsideGpuWrittenSsbo(gva, chunk);
                }
                uint8_t* dst_p = current_cb_page_ptr_ + (gva & 0xFFFu);
                bool diff = changed;
                if (!diff) {
                    if (chunk == 12u) {
                        uint64_t a0, b0;
                        uint32_t a1, b1;
                        std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, src_bytes + done, 8);
                        std::memcpy(&a1, dst_p + 8, 4); std::memcpy(&b1, src_bytes + done + 8, 4);
                        diff = (a0 != b0) || (a1 != b1);
                    } else if (chunk == 16u) {
                        uint64_t a0, b0, a1, b1;
                        std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, src_bytes + done, 8);
                        std::memcpy(&a1, dst_p + 8, 8); std::memcpy(&b1, src_bytes + done + 8, 8);
                        diff = (a0 != b0) || (a1 != b1);
                    } else if (chunk == 8u) {
                        uint64_t a0, b0;
                        std::memcpy(&a0, dst_p, 8); std::memcpy(&b0, src_bytes + done, 8);
                        diff = (a0 != b0);
                    } else if (chunk == 4u) {
                        uint32_t a0, b0;
                        std::memcpy(&a0, dst_p, 4); std::memcpy(&b0, src_bytes + done, 4);
                        diff = (a0 != b0);
                    } else {
                        diff = (std::memcmp(dst_p, src_bytes + done, chunk) != 0);
                    }
                }
                if (diff) {
                    if (!changed) PrepareInlineCbufFast(cb_va, cb_sz);
                    std::memcpy(dst_p, src_bytes + done, chunk);
                    if (!is_gpu_ssbo &&
                        (last_dirty_cb_page_va_ != page || last_dirty_cb_epoch_ != cb_inline_epoch_)) {
                        const uint8_t* dp_now = ActiveDirtyPages();
                        if (last_dirty_cb_page_va_ != page || dp_now != last_dirty_dp_) {
                            MarkDirtyHostPtr(current_cb_page_ptr_, 4u);
                            last_dirty_dp_ = dp_now;
                        }
                        last_dirty_cb_page_va_ = page;
                        last_dirty_cb_epoch_ = cb_inline_epoch_;
                    }
                    changed = true;
                }
            }
            done += chunk;
        }
        }
        cb_pos += static_cast<uint32_t>(n * 4u);
    }
}

[[gnu::noinline]] void Stage1FrontEnd::ParseWordsCompMacro(
    uint32_t method, const uint32_t* params, size_t mc, uint64_t pgva, bool p_ind) {
    if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
    const bool own_code = channels_[cur_channel_].compute_uploaded;
    const bool own_pos = channels_[cur_channel_].compute_positions_bound;
    const bool pure_3d = (!own_code && !own_pos);
    const bool bank_ready = pure_3d
                                ? !compute_on3d_dirty_
                                : (!compute_mme_dirty_ &&
                                   compute_mme_loaded_code_own_ == own_code &&
                                   compute_mme_loaded_pos_own_ == own_pos &&
                                   (own_code || !compute_on3d_dirty_) &&
                                   (own_pos || !compute_on3d_dirty_));
    if (__builtin_expect(!p_ind && subch1_comp_ && bank_ready && !prof_frame_, 1)) {
        const uint32_t slot = (method - kM3dMacroBase) >> 1;
        Mme64Interpreter& bank = pure_3d ? compute_on3d_mme64_ : compute_mme64_;
        Mme64Jit& bank_jit = pure_3d ? compute_on3d_mme64_jit_ : compute_mme64_jit_;
        const auto fs = bank_jit.GetFastSlot(slot);
        if (__builtin_expect(fs.fn != nullptr, 1)) {
            ++stats_.macro_calls;
            if (__builtin_expect(fs.cf_mask & Mme64Jit::kCfDmaFifo, 0)) {
                bank.ClearDmaFifo();
                compute_jit_ctx_.dma_fifo = nullptr;
                compute_jit_ctx_.dma_fifo_pos = 0;
                compute_jit_ctx_.dma_fifo_len = 0;
            }
            fs.fn(&compute_jit_ctx_, params, mc);
            return;
        }
    }
    const uint64_t p1 = (mc >= 2u && pgva != 0ull) ? (pgva + 4ull) : 0ull;
    ExecuteMacroCall(method, params, mc, 1u, pgva, p_ind, p1, p_ind && mc >= 2u);
}

[[gnu::noinline]] void Stage1FrontEnd::ParseWordsSlowMode4(uint32_t method, uint32_t subchannel, uint32_t inline_arg) {
    if (__builtin_expect(method <= 0x01Eu && method != 0x000u, 0)) {
        if (method == 0x002u) return;
        switch (method) {
        case 0x004u: pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(inline_arg) << 32); return;
        case 0x005u: pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFF00000000ull) | inline_arg; return;
        case 0x006u: pull_sem_payload_ = inline_arg; return;
        case 0x009u: case 0x00Bu: case 0x00Du: MarkComputeBarrier(5u); return;
        case 0x01Eu: MarkComputeBarrier(5u); wfi_pending_ = true; return;
        case 0x017u: amp_sem_addr_ = (amp_sem_addr_ & ~0xFFFFFFFFull) | (inline_arg & ~3u); return;
        case 0x018u: amp_sem_addr_ = (amp_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(inline_arg & 0x1FFFFFFu) << 32); return;
        case 0x019u: amp_sem_payload_ = (amp_sem_payload_ & ~0xFFFFFFFFull) | inline_arg; return;
        case 0x01Au: amp_sem_payload_ = (amp_sem_payload_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(inline_arg) << 32); return;
        default: break;
        }
    }
    if (subchannel == 0u && subch0_m3d_ && method > 0x01Eu && method < kNumRegs) {
        Ensure3dOwner();
        if (!shadow_ram_special_ && TryFastM3dAction(method, inline_arg)) return;
        WriteMethod(method, inline_arg, 0u);
    } else if (subchannel == 1u && subch1_comp_ && method < 0x800u && !compute_method_needs_action_[method]) {
        compute_regs_[method] = inline_arg;
    } else if (subchannel == 1u && subch1_comp_ && TryFastComputeAction(method, inline_arg)) {
    } else {
        WriteMethod(method, inline_arg, subchannel);
        if (method == 0x0u && subchannel <= 1u) RefreshSubchFlags();
    }
}

[[gnu::noinline]] size_t Stage1FrontEnd::ParseWordsSlowMode1(
    uint32_t method, uint32_t subchannel, const uint32_t* words, size_t n, uint32_t arg_count,
    uint64_t base_gpu_va, bool from_rem, bool entry_may_overlap_gw_ssbo,
    size_t count, size_t i, uint32_t next_hdr, bool* handled_split) {
    *handled_split = false;
    size_t done = n;
    if (subchannel == 0u && subch0_m3d_ && n > 0u &&
        method >= kM3dCbDataFirst && method + n - 1u <= kM3dCbDataLast) {
        if (pending_macro_method_ != 0u) FlushPendingMacro();
        Ensure3dOwner();
        UploadInlineWords(words + i, n);
    } else if (subchannel == 0u && subch0_m3d_ && method + n <= kNumRegs) {
        if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
        if (method + static_cast<uint32_t>(n) > 0x01Fu) Ensure3dOwner();
        if (__builtin_expect(!shadow_ram_special_, 1)) {
            for (size_t k = 0u; k < n; ++k) {
                const uint32_t m = method + static_cast<uint32_t>(k);
                if (m >= kM3dCbDataFirst && method + n - 1u <= kM3dCbDataLast) {
                    UploadInlineWords(words + i + k, n - k);
                    break;
                }
                if (m > 0x01Eu && !method_needs_action_[m]) {
                    const uint32_t v = words[i + k];
                    const uint32_t old_v = regs_[m];
                    regs_[m] = v;
                    if (__builtin_expect((m - kM3dCbSize) <= 3u, 0)) jit_ctx_.cb_fast_rem = 0u;
                    jit_ctx_.state_dirty_mask |= (old_v != v) ? reg_dirty_bits_[m] : 0u;
                } else if (!TryFastM3dAction(m, words[i + k])) {
                    WriteMethod(m, words[i + k], 0u);
                    if (m == 0x0u) RefreshSubchFlags();
                }
                if (__builtin_expect(suspend_now_, 0)) {
                    done = k + 1u;
                    break;
                }
            }
        } else {
            for (size_t k = 0u; k < n; ++k) {
                const uint32_t m = method + static_cast<uint32_t>(k);
                WriteMethod(m, words[i + k], 0u);
                if (m == 0x0u) RefreshSubchFlags();
                if (__builtin_expect(suspend_now_, 0)) {
                    done = k + 1u;
                    break;
                }
            }
        }
    } else if (subchannel == 1u && subch1_comp_ && method + n <= 0x800u) {
        if (pending_macro_method_ != 0u) FlushPendingMacro();
        if (method >= 0xC8u && method + n <= 0x108u && n > 0u) {
            const bool has_launch = (method + n == 0x108u);
            const size_t copy_n = has_launch ? (n - 1u) : n;
            if (copy_n > 0u) std::memcpy(&compute_regs_[method], words + i, copy_n * sizeof(uint32_t));
            if (has_launch && !TryFastComputeAction(0x107u, words[i + n - 1u])) {
                WriteMethod(0x107u, words[i + n - 1u], 1u);
            }
        } else {
            for (size_t k = 0u; k < n; ++k) {
                const uint32_t m = method + static_cast<uint32_t>(k);
                if (subch1_comp_ && !compute_method_needs_action_[m]) {
                    compute_regs_[m] = words[i + k];
                } else if (subch1_comp_ && TryFastComputeAction(m, words[i + k])) {
                } else {
                    WriteMethod(m, words[i + k], 1u);
                    if (m == 0x0u) RefreshSubchFlags();
                }
                if (__builtin_expect(suspend_now_, 0)) {
                    done = k + 1u;
                    break;
                }
            }
        }
    } else if (n == 2u && arg_count == 2u && subchannel == 0u &&
               method >= kM3dMacroBase && (method & 1u) == 0u &&
               ((i + 2u < count) || next_hdr != 0u) &&
               (((i + 2u < count ? words[i + 2u] : next_hdr) & 0xEFFFu) != method + 1u)) {
        if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
        const uint64_t pgva = base_gpu_va ? base_gpu_va + static_cast<uint64_t>(i) * 4ull : 0ull;
        const bool p_ind = from_rem || (__builtin_expect(entry_may_overlap_gw_ssbo, 0) && pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull));
        *handled_split = true;
        if (!p_ind && TryExec3dMacroFast(method, words + i, 2u)) {
            return i + 2u;
        }
        const uint64_t p1 = pgva ? (pgva + 4ull) : 0ull;
        ExecuteMacroCall(method, words + i, 2u, 0u, pgva, p_ind, p1, p_ind);
        return i + 2u;
    } else {
        for (size_t k = 0u; k < n; ++k) {
            const uint32_t m = method + static_cast<uint32_t>(k);
            if ((subchannel == 0u || subchannel == 1u) && m >= kM3dMacroBase) {
                const uint64_t pgva = (base_gpu_va != 0u) ? (base_gpu_va + static_cast<uint64_t>(i + k) * 4ull) : 0ull;
                const bool p_ind = from_rem || (__builtin_expect(entry_may_overlap_gw_ssbo, 0) && pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull));
                QueueMacroWord(m, words[i + k], subchannel, pgva, p_ind);
            } else {
                if (pending_macro_method_ != 0u) FlushPendingMacro();
                WriteMethod(m, words[i + k], subchannel);
                if (m == 0x0u && subchannel <= 1u) RefreshSubchFlags();
            }
            if (__builtin_expect(suspend_now_, 0)) {
                done = k + 1u;
                break;
            }
        }
    }
    return done;
}

[[gnu::noinline]] size_t Stage1FrontEnd::ParseWordsMode5(
    uint32_t method, uint32_t subchannel, uint32_t arg_count, const uint32_t* words,
    size_t i, size_t count, uint64_t base_gpu_va, bool from_rem,
    bool entry_may_overlap_gw_ssbo, uint32_t next_hdr) {
    const size_t n = arg_count < (count - i) ? arg_count : (count - i);
    size_t done = n;
    if (n > 0u) {
        if ((subchannel == 0u || subchannel == 1u) && method >= kM3dMacroBase) {
            const uint64_t pgva = (base_gpu_va != 0u) ? (base_gpu_va + static_cast<uint64_t>(i) * 4ull) : 0ull;
            const bool p_ind = from_rem || (__builtin_expect(entry_may_overlap_gw_ssbo, 0) && pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull));
            if ((method & 1u) == 0u) {
                if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
                const bool has_peek = (i + n < count) || (next_hdr != 0u);
                const uint32_t peek_hdr = (i + n < count) ? words[i + n] : next_hdr;
                const bool can_exec_now = (n == arg_count) && has_peek &&
                    ((peek_hdr & 0xEFFFu) != ((subchannel << 13) | (method + 1u)));
                if (__builtin_expect(can_exec_now, 1)) {
                    if (subchannel == 0u && !p_ind && TryExec3dMacroFast(method, words + i, n)) {
                        return i + n;
                    }
                    const uint64_t p1 = (n >= 2u && pgva != 0ull) ? (pgva + 4ull) : 0ull;
                    const uint64_t p4 = (p_ind && n >= 5u && pgva != 0ull) ? (pgva + 16ull) : 0ull;
                    const uint64_t p5 = (p_ind && n >= 6u && pgva != 0ull) ? (pgva + 20ull) : 0ull;
                    ExecuteMacroCall(method, words + i, n, subchannel, pgva, p_ind, p1, p_ind && n >= 2u, p4, p4 != 0ull, p5, p5 != 0ull);
                    return i + n;
                }
            }
            QueueMacroWord(method, words[i], subchannel, pgva, p_ind);
            if (n > 1u) {
                const uint64_t p1_gva = (pgva != 0ull) ? (pgva + 4ull) : 0ull;
                QueueMacroWords(method + 1u, words + i + 1u, n - 1u, subchannel, p1_gva, p_ind);
            }
        } else {
            if (pending_macro_method_ != 0u) FlushPendingMacro();
            if (subchannel == 0u && subch0_m3d_ && method > 0x01Eu) Ensure3dOwner();
            if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ &&
                method > 0x01Eu && method < kNumRegs && !method_needs_action_[method]) {
                const uint32_t v0 = words[i];
                const uint32_t old_v = regs_[method];
                regs_[method] = v0;
                jit_ctx_.state_dirty_mask |= (old_v != v0) ? reg_dirty_bits_[method] : 0u;
            } else if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ &&
                       method < kNumRegs && TryFastM3dAction(method, words[i])) {
            } else if (subchannel == 1u && subch1_comp_ && method < 0x800u && !compute_method_needs_action_[method]) {
                compute_regs_[method] = words[i];
            } else if (subchannel == 1u && subch1_comp_ && TryFastComputeAction(method, words[i])) {
            } else {
                WriteMethod(method, words[i], subchannel);
                if (method == 0x0u && subchannel <= 1u) RefreshSubchFlags();
            }
            if (__builtin_expect(suspend_now_, 0)) {
                done = 1u;
            } else if (n > 1u) {
                const uint32_t m1 = method + 1u;
                if (subchannel == 0u && subch0_m3d_ && m1 > 0x01Eu) Ensure3dOwner();
                if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ &&
                    m1 >= kM3dCbDataFirst && m1 <= kM3dCbDataLast) {
                    const size_t nw = n - 1u;
                    UploadInlineWords(words + i + 1u, nw);
                    if (__builtin_expect((regs_[kM3dPipelineBase + 0x10 + 6] |
                                          regs_[kM3dPipelineBase + 0x10 + 5] |
                                          regs_[kM3dPipelineBase + 0x10 + 1]) == 0u, 0)) {
                        const size_t take = nw < 64u ? nw : 64u;
                        std::memcpy(inline_ubo_words_, words + i + 1u, take * 4u);
                        inline_ubo_count_ = static_cast<uint32_t>(take);
                    }
                } else if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ &&
                           m1 < kNumRegs && !method_needs_action_[m1]) {
                    const uint32_t nv = words[i + n - 1u];
                    const uint32_t old_v = regs_[m1];
                    regs_[m1] = nv;
                    jit_ctx_.state_dirty_mask |= (old_v != nv) ? reg_dirty_bits_[m1] : 0u;
                } else if (subchannel == 1u && subch1_comp_ && m1 < 0x800u && !compute_method_needs_action_[m1]) {
                    compute_regs_[m1] = words[i + n - 1u];
                } else if (subchannel == 1u && subch1_comp_) {
                    for (size_t k = 1u; k < n; ++k) {
                        if (!TryFastComputeAction(m1, words[i + k])) WriteMethod(m1, words[i + k], subchannel);
                        if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
                    }
                } else if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ && m1 < kNumRegs) {
                    for (size_t k = 1u; k < n; ++k) {
                        if (!TryFastM3dAction(m1, words[i + k])) WriteMethod(m1, words[i + k], subchannel);
                        if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
                    }
                } else {
                    for (size_t k = 1u; k < n; ++k) {
                        WriteMethod(m1, words[i + k], subchannel);
                        if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
                    }
                }
            }
        }
    }
    i += done;
    if (done < arg_count) {
        rem_words_ = arg_count - static_cast<uint32_t>(done);
        rem_mode_ = (done == 0u) ? 5u : 3u;
        rem_method_ = (done == 0u) ? method : (method + 1u);
        rem_subch_ = subchannel;
    }
    return i;
}

[[gnu::noinline]] size_t Stage1FrontEnd::ParseWordsMode3(
    uint32_t method, uint32_t subchannel, uint32_t arg_count, const uint32_t* words,
    size_t i, size_t count, uint64_t base_gpu_va, bool from_rem,
    bool entry_may_overlap_gw_ssbo, uint32_t next_hdr) {
    const size_t n = arg_count < (count - i) ? arg_count : (count - i);
    size_t done = n;
    if ((subchannel == 0u || subchannel == 1u) && method >= kM3dMacroBase) {
        const uint64_t pgva = (base_gpu_va != 0u) ? (base_gpu_va + static_cast<uint64_t>(i) * 4ull) : 0ull;
        const bool p_ind = from_rem || (__builtin_expect(entry_may_overlap_gw_ssbo, 0) && pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull));
        if ((method & 1u) == 0u) {
            if (pending_macro_method_ != 0u) FlushPendingMacro();
            const bool has_peek = (i + n < count) || (next_hdr != 0u);
            const uint32_t peek_hdr = (i + n < count) ? words[i + n] : next_hdr;
            const bool can_exec_now = (n == arg_count) && has_peek &&
                ((peek_hdr & 0xEFFFu) != ((subchannel << 13) | (method + 1u)));
            if (can_exec_now) {
                if (subchannel == 0u && !p_ind && TryExec3dMacroFast(method, words + i, n)) {
                    return i + n;
                }
                const uint64_t p1 = (n >= 2u && pgva != 0ull) ? (pgva + 4ull) : 0ull;
                const uint64_t p4 = (p_ind && n >= 5u && pgva != 0ull) ? (pgva + 16ull) : 0ull;
                const uint64_t p5 = (p_ind && n >= 6u && pgva != 0ull) ? (pgva + 20ull) : 0ull;
                ExecuteMacroCall(method, words + i, n, subchannel, pgva, p_ind, p1, p_ind && n >= 2u, p4, p4 != 0ull, p5, p5 != 0ull);
                return i + n;
            }
        }
        QueueMacroWords(method, words + i, n, subchannel, pgva, p_ind);
    } else if (method == 0x6Du && subchannel < 8u &&
               (subch_class_[subchannel] & 0xFFu) != 0xB5u && (subchannel != 4u || subch_class_[4] != 0u)) {
        if (pending_macro_method_ != 0u) FlushPendingMacro();
        auto& u = upload_[subchannel];
        if (u.active && n > 0u) {
            u.cached_dst = nullptr;
            u.cached_contig = 0u;
            const uint32_t lines = u.line_count > 0u ? u.line_count : 1u;
            const uint32_t pitch = u.dst_pitch > 0u ? u.dst_pitch : u.line_len;
            const auto* src_bytes = reinterpret_cast<const uint8_t*>(words + i);
            size_t src_off = 0u;
            const size_t src_total = n * 4u;
            const uint64_t first_gva = u.dst_addr + static_cast<uint64_t>(u.cur_line) * pitch + u.line_off;
            uint64_t last_end = first_gva;
            while (src_off < src_total && u.cur_line < lines) {
                const size_t rem_line = u.line_len - u.line_off;
                const size_t take = (src_total - src_off < rem_line) ? (src_total - src_off) : rem_line;
                const uint64_t gva = u.dst_addr + static_cast<uint64_t>(u.cur_line) * pitch + u.line_off;
                bool skip_guest_wr = false;
                if (__builtin_expect(u.may_hit_ssbo || u.record_inline_copy, 0)) {
                    if (!u.may_hit_ssbo && u.inline_copy_end != 0u &&
                        u.inline_copy_idx + 1u == static_cast<uint32_t>(gpu_copies_.size()) &&
                        u.inline_copy_off + take <= u.inline_copy_end &&
                        u.inline_copy_comp_cnt == static_cast<uint32_t>(computes_.size()) &&
                        u.inline_copy_pass_cnt == static_cast<uint32_t>(passes_.size()) &&
                        u.inline_copy_draw_cnt == static_cast<uint32_t>(draws_.size()) &&
                        gpu_copies_.back().dst_va + gpu_copies_.back().copy_bytes == gva) {
                        std::memcpy(inline_copy_data_.data() + u.inline_copy_off, src_bytes + src_off, take);
                        u.inline_copy_off += static_cast<uint32_t>(take);
                        gpu_copies_.back().copy_bytes += static_cast<uint32_t>(take);
                    } else {
                        u.inline_copy_end = 0u;
                        const bool defer_guest = u.may_hit_ssbo && (!passes_.empty() || !computes_.empty()) && IsInsideGpuWrittenSsbo(gva, take);
                        const bool rec = RecordInlineSsboWrite(gva, src_bytes + src_off, take, defer_guest, /*force_pass_boundary=*/u.may_hit_ssbo);
                        skip_guest_wr = rec && defer_guest;
                        if (skip_guest_wr && !gpu_copies_.empty()) {
                            NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), gva, take);
                        }
                    }
                }
                if (!skip_guest_wr) {
                    WriteGuestBytes(gva, src_bytes + src_off, take);
                }
                if (gva + take > last_end) last_end = gva + take;
                src_off += take;
                u.line_off += static_cast<uint32_t>(take);
                if (u.line_off >= u.line_len) {
                    u.line_off = 0u;
                    ++u.cur_line;
                }
            }
            if (last_end > first_gva) InvalidateGuestCbuf(first_gva, last_end - first_gva);
        }
    } else if (method >= kM3dCbDataFirst && method <= kM3dCbDataLast) {
        if (pending_macro_method_ != 0u) FlushPendingMacro();
        if (subchannel == 0u && subch0_m3d_) Ensure3dOwner();
        UploadInlineWords(words + i, n);
        if (__builtin_expect((regs_[kM3dPipelineBase + 0x10 + 6] |
                              regs_[kM3dPipelineBase + 0x10 + 5] |
                              regs_[kM3dPipelineBase + 0x10 + 1]) == 0u, 0)) {
            const size_t take = n < 64u ? n : 64u;
            std::memcpy(inline_ubo_words_, words + i, take * 4u);
            inline_ubo_count_ = static_cast<uint32_t>(take);
        }
    } else {
        if (pending_macro_method_ != 0u) FlushPendingMacro();
        if (subchannel == 0u && subch0_m3d_ && method > 0x01Eu) Ensure3dOwner();
        if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ && method > 0x01Eu && method < kNumRegs && !method_needs_action_[method]) {
            if (n > 0u) {
                const uint32_t nv = words[i + n - 1u];
                const uint32_t old_v = regs_[method];
                regs_[method] = nv;
                jit_ctx_.state_dirty_mask |= (old_v != nv) ? reg_dirty_bits_[method] : 0u;
            }
        } else if (subchannel == 0u && subch0_m3d_ && !shadow_ram_special_ && method < kNumRegs) {
            for (size_t k = 0u; k < n; ++k) {
                if (!TryFastM3dAction(method, words[i + k])) {
                    WriteMethod(method, words[i + k], subchannel);
                    if (method == 0x0u) RefreshSubchFlags();
                }
                if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
            }
        } else if (subchannel == 1u && subch1_comp_ && method < 0x800u && !compute_method_needs_action_[method]) {
            if (n > 0u) compute_regs_[method] = words[i + n - 1u];
        } else if (subchannel == 1u && subch1_comp_) {
            for (size_t k = 0u; k < n; ++k) {
                if (!TryFastComputeAction(method, words[i + k])) {
                    WriteMethod(method, words[i + k], subchannel);
                    if (method == 0x0u) RefreshSubchFlags();
                }
                if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
            }
        } else {
            for (size_t k = 0u; k < n; ++k) {
                WriteMethod(method, words[i + k], subchannel);
                if (method == 0x0u && subchannel <= 1u) RefreshSubchFlags();
                if (__builtin_expect(suspend_now_, 0)) { done = k + 1u; break; }
            }
        }
    }
    i += done;
    if (done < arg_count) {
        rem_words_ = arg_count - static_cast<uint32_t>(done);
        rem_mode_ = 3u;
        rem_method_ = ((subchannel == 0u || subchannel == 1u) && method >= kM3dMacroBase)
                          ? (method | 1u)
                          : method;
        rem_subch_ = subchannel;
    }
    return i;
}

size_t Stage1FrontEnd::ParseWords(const uint32_t* words, size_t count, uint64_t base_gpu_va, uint32_t next_hdr) {
    ++parse_depth_;
    bool entry_may_overlap_gw_ssbo = false;
    if (base_gpu_va != 0ull && count > 0u && !gpu_written_ranges_.empty()) {
        const uint64_t byte_len = static_cast<uint64_t>(count) * 4ull;
        const uint64_t pg0 = base_gpu_va & ~0xFFFFull;
        const uint64_t pg1 = (base_gpu_va + byte_len - 1ull) & ~0xFFFFull;
        if (__builtin_expect(pg1 == pg0, 1)) {
            if (__builtin_expect(pg0 != last_gw_clean_pg0_, 0)) {
                const uint32_t gci = static_cast<uint32_t>(((pg0 >> 16) ^ (pg0 >> 24)) & 255u);
                if (gw_clean_page_cache_[gci] != pg0) {
                    if (MayTouchGpuWrittenSsbo(pg0, 0x10000ull)) {
                        entry_may_overlap_gw_ssbo = MayTouchGpuWrittenSsbo(base_gpu_va, byte_len);
                    } else {
                        gw_clean_page_cache_[gci] = pg0;
                        last_gw_clean_pg0_ = pg0;
                    }
                } else {
                    last_gw_clean_pg0_ = pg0;
                }
            }
        } else if (pg1 == pg0 + 0x10000ull) {
            const uint32_t gci0 = static_cast<uint32_t>(((pg0 >> 16) ^ (pg0 >> 24)) & 255u);
            const uint32_t gci1 = static_cast<uint32_t>(((pg1 >> 16) ^ (pg1 >> 24)) & 255u);
            bool chk = false;
            if (gw_clean_page_cache_[gci0] != pg0) {
                if (MayTouchGpuWrittenSsbo(pg0, 0x10000ull)) chk = true;
                else gw_clean_page_cache_[gci0] = pg0;
            }
            if (gw_clean_page_cache_[gci1] != pg1) {
                if (MayTouchGpuWrittenSsbo(pg1, 0x10000ull)) chk = true;
                else gw_clean_page_cache_[gci1] = pg1;
            }
            if (chk) entry_may_overlap_gw_ssbo = MayTouchGpuWrittenSsbo(base_gpu_va, byte_len);
        } else {
            entry_may_overlap_gw_ssbo = MayTouchGpuWrittenSsbo(base_gpu_va, byte_len);
        }
    }

    size_t i = 0u;
    if (__builtin_expect(rem_words_ != 0u, 0)) {
        if (__builtin_expect(suspend_now_ | resume_pending_, 0)) {
            if (suspend_now_) {
                --parse_depth_;
                return i;
            }
            ResumeParkedChannels();
            RefreshSubchFlags();
        }
        if (rem_words_ != 0u) {
            const uint32_t mode = rem_mode_;
            const uint32_t subchannel = rem_subch_;
            const uint32_t method = rem_method_;
            const uint32_t arg_count = rem_words_;
            rem_words_ = 0u;
            if (mode == 1u) {
                const size_t n = arg_count < (count - i) ? arg_count : (count - i);
                bool handled_split = false;
                const size_t res = ParseWordsSlowMode1(method, subchannel, words, n, arg_count,
                                                       base_gpu_va, true, entry_may_overlap_gw_ssbo,
                                                       count, i, next_hdr, &handled_split);
                if (handled_split) {
                    i = res;
                } else {
                    i += res;
                    if (res < arg_count) {
                        rem_words_ = arg_count - static_cast<uint32_t>(res);
                        rem_mode_ = 1u;
                        rem_method_ = method + static_cast<uint32_t>(res);
                        rem_subch_ = subchannel;
                    }
                }
            } else if (mode == 3u) {
                i = ParseWordsMode3(method, subchannel, arg_count, words, i, count, base_gpu_va, true,
                                    entry_may_overlap_gw_ssbo, next_hdr);
            } else if (mode == 5u) {
                i = ParseWordsMode5(method, subchannel, arg_count, words, i, count, base_gpu_va, true,
                                    entry_may_overlap_gw_ssbo, next_hdr);
            }
        }
    }
    const bool track_prog = (count > 2048u && parse_depth_ == 1u && active_progress_ != nullptr);
    auto check_sched = [&]() -> int {
        if (suspend_now_) {
            --parse_depth_;
            return 1;
        }
        ResumeParkedChannels();
        RefreshSubchFlags();
        if (__builtin_expect(rem_words_ != 0u, 0)) {
            const size_t rest = ParseWords(words + i, count - i, base_gpu_va ? base_gpu_va + i * 4ull : 0ull, next_hdr);
            --parse_depth_;
            i += rest;
            return 2;
        }
        return 0;
    };
    if (__builtin_expect(suspend_now_ | resume_pending_, 0)) {
        if (check_sched() != 0) return i;
    }
    while (i < count) {
        const size_t chunk_end = __builtin_expect(track_prog, 0)
                                     ? ((i + 2048u < count) ? (i + 2048u) : count)
                                     : count;
        if (__builtin_expect(track_prog && i >= 2048u, 0) &&
            pending_macro_method_ == 0u &&
            active_progress_->pending.load(std::memory_order_relaxed) &&
            active_progress_->pending.exchange(false, std::memory_order_acquire)) {
            const uint64_t p_start = platform::NowNs();
            active_progress_->service(active_progress_->owner);
            active_progress_->service_ns += platform::NowNs() - p_start;
        }
        while (i < chunk_end) {
            const uint32_t hdr = words[i++];
            if (__builtin_expect(hdr == 0u, 0)) continue;
            const uint32_t mode = hdr >> 29;
            const uint32_t subchannel = (hdr >> 13) & 7u;
            const uint32_t method = hdr & 0xFFFu;
            const uint32_t arg_count = (hdr >> 16) & 0x1FFFu;

            if (mode == 1u) {
                const size_t n = arg_count < count - i ? arg_count : count - i;
                // Classify once before flushing a pending macro. The flush can
                // change ownership or suspend the channel at this header.
                if (__builtin_expect(subchannel == 0u && fast_3d_pure_ && n &&
                                     method - 0x1fu < kM3dMacroBase - 0x1fu, 1)) {
                    const bool pure = n == 1u ? !method_needs_action_[method] :
                        n <= pure_reg_span_[method] &&
                        (!shadow_active_ || ((shadow_saved_blk_mask_ >> (method >> 6)) &
                            (((method + n - 1u) >> 6) == (method >> 6) ? 1ull : 3ull)) == 0ull);
                    const bool inline_cb = method >= kM3dCbPos && method + n <= kM3dCbDataLast + 1u &&
                                           (method != kM3dCbPos || n >= 2u);
                    if (__builtin_expect(pure || inline_cb, 1)) {
                        if (__builtin_expect(pending_macro_method_ != 0u, 0)) {
                            FlushPendingMacro();
                            if (__builtin_expect(suspend_now_ | resume_pending_, 0) && check_sched() != 0) return i;
                        }
                        uint32_t* dst = &regs_[method];
                        const uint32_t* src = words + i;
                        if (__builtin_expect(method <= kM3dCbPos && method + n > kM3dCbSize, 0))
                            jit_ctx_.cb_fast_rem = 0u;
                        if (!pure) {
                            const bool set_pos = method == kM3dCbPos;
                            if (set_pos) regs_[kM3dCbPos] = src[0];
                            UploadInlineWords(src + set_pos, n - set_pos);
                        } else if (n == 1u) {
                            const uint32_t v = *src;
                            if (v != *dst) {
                                *dst = v;
                                jit_ctx_.state_dirty_mask |= reg_dirty_bits_[method];
                            }
                        } else if (n <= 4u) {
                            // Pair loads need no alignment and never read the
                            // following header or cross a pushbuffer boundary.
                            uint64_t a, b;
                            std::memcpy(&a, dst, sizeof(a));
                            std::memcpy(&b, src, sizeof(b));
                            const uint64_t diff = a ^ b;
                            std::memcpy(dst, &b, sizeof(b));
                            const uint32_t d2 = n >= 3u ? dst[2] ^ src[2] : 0u;
                            const uint32_t d3 = n == 4u ? dst[3] ^ src[3] : 0u;
                            if (n >= 3u) dst[2] = src[2];
                            if (n == 4u) dst[3] = src[3];
                            if ((diff | d2 | d3) != 0u) {
                                uint32_t mask = reg_dirty_bits_[method];
                                if (n > same_dirty_span_[method]) {
                                    mask = (static_cast<uint32_t>(diff) ? mask : 0u) |
                                           (diff >> 32 ? reg_dirty_bits_[method + 1u] : 0u) |
                                           (d2 ? reg_dirty_bits_[method + 2u] : 0u) |
                                           (d3 ? reg_dirty_bits_[method + 3u] : 0u);
                                }
                                jit_ctx_.state_dirty_mask |= mask;
                            }
                        } else {
                            const bool uniform = n <= same_dirty_span_[method];
                            if (uniform && !reg_dirty_bits_[method]) {
                                std::memcpy(dst, src, n * sizeof(uint32_t));
                            } else if (method >= kM3dVertexStreamBase &&
                                       method + n <= kM3dVertexStreamBase + kMaxVbStreams * 4u) {
                                // Packed stream packets often change only addresses. Mark
                                // exactly the changed lanes, as for short packets, so the
                                // emitter can retain its stride and divisor cache.
                                uint32_t mask = 0u;
                                for (size_t k = 0; k < n; ++k) {
                                    const auto v = src[k];
                                    mask |= dst[k] != v ? reg_dirty_bits_[method + k] : 0u;
                                    dst[k] = v;
                                }
                                jit_ctx_.state_dirty_mask |= mask;
                            } else {
                                uint32_t diff = 0u;
                                for (size_t k = 0; k < n; ++k) diff |= dst[k] ^ src[k];
                                if (diff) {
                                    std::memcpy(dst, src, n * sizeof(uint32_t));
                                    uint32_t mask = reg_dirty_bits_[method];
                                    if (!uniform) {
                                        for (size_t k = 1; k < n; ++k) mask |= reg_dirty_bits_[method + k];
                                    }
                                    jit_ctx_.state_dirty_mask |= mask;
                                }
                            }
                        }
                        i += n;
                        if (__builtin_expect(n < arg_count, 0)) {
                            rem_words_ = arg_count - static_cast<uint32_t>(n);
                            rem_mode_ = 1u;
                            rem_method_ = method + static_cast<uint32_t>(n);
                            rem_subch_ = 0u;
                        }
                        continue;
                    }
                }
                if (__builtin_expect(subchannel == 0u && fast_macro_3d_ && n == 2u && arg_count == 2u &&
                                     !entry_may_overlap_gw_ssbo &&
                                     method >= kM3dMacroBase && (method & 1u) == 0u &&
                                     ((i + 2u < count) || next_hdr != 0u) &&
                                     (((i + 2u < count ? words[i + 2u] : next_hdr) & 0xEFFFu) != method + 1u) &&
                                     pending_macro_method_ == 0u &&
                                     TryExec3dMacroFast(method, words + i, 2u), 0)) {
                    i += 2u;
                    continue;
                } else {
                    bool handled_split = false;
                    const size_t res = ParseWordsSlowMode1(method, subchannel, words, n, arg_count,
                                                           base_gpu_va, false, entry_may_overlap_gw_ssbo,
                                                           count, i, next_hdr, &handled_split);
                    if (handled_split) {
                        i = res;
                    } else {
                        i += res;
                        if (res < arg_count) {
                            rem_words_ = arg_count - static_cast<uint32_t>(res);
                            rem_mode_ = 1u;
                            rem_method_ = method + static_cast<uint32_t>(res);
                            rem_subch_ = subchannel;
                        }
                    }
                }
            } else if (mode == 4u) {
                if (__builtin_expect(method < kM3dMacroBase, 1)) {
                    if (__builtin_expect(pending_macro_method_ != 0u, 0)) {
                        FlushPendingMacro();
                        if (__builtin_expect(suspend_now_ | resume_pending_, 0) && check_sched() != 0) return i;
                    }
                    if (__builtin_expect(subchannel == 0u && fast_3d_pure_ && method > 0x01Eu &&
                                         !method_needs_action_[method], 1)) {
                        const uint32_t old_v = regs_[method];
                        regs_[method] = arg_count;
                        if (__builtin_expect((method - kM3dCbSize) <= 3u, 0)) jit_ctx_.cb_fast_rem = 0u;
                        jit_ctx_.state_dirty_mask |= (old_v != arg_count) ? reg_dirty_bits_[method] : 0u;
                        continue;
                    }
                    ParseWordsSlowMode4(method, subchannel, arg_count);
                } else if (subchannel <= 1u) {
                    bool did_exec = false;
                    if ((method & 1u) == 0u) {
                        const uint32_t peek = (i < count) ? words[i] : next_hdr;
                        if (subchannel == 0u) {
                            if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
                            if (__builtin_expect((i < count || next_hdr != 0u) && (peek & 0xEFFFu) != method + 1u, 1)) {
                                if (!TryExec3dMacroFast(method, &arg_count, 1u)) {
                                    ExecuteMacroCall(method, &arg_count, 1u, 0u);
                                }
                                did_exec = true;
                            }
                        } else if (__builtin_expect((i < count || next_hdr != 0u) &&
                                                    (peek & 0xEFFFu) != ((1u << 13) | (method + 1u)), 1)) {
                            ParseWordsCompMacro(method, &arg_count, 1u, 0ull, false);
                            did_exec = true;
                        }
                    }
                    if (!did_exec) QueueMacroWord(method, arg_count, subchannel);
                } else {
                    if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
                    ParseWordsSlowMode4(method, subchannel, arg_count);
                }
            } else if (mode == 5u) {
                const uint32_t consumed = arg_count;
                if (subchannel == 0u && method >= kM3dMacroBase && (method & 1u) == 0u &&
                    consumed > 0u && consumed <= count - i) {
                    if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
                    const size_t end = i + consumed;
                    const uint32_t peek = (end < count) ? words[end] : next_hdr;
                    const bool exec_now = (end < count || next_hdr != 0u) && (peek & 0xEFFFu) != method + 1u;
                    if (__builtin_expect(!entry_may_overlap_gw_ssbo, 1)) {
                        if (__builtin_expect(exec_now, 1)) {
                            // Stay in the macro dispatcher for adjacent complete 3D calls.
                            // Leave split packets, scheduling and progress to the outer loop.
                            uint32_t m = method, n = consumed;
                            for (;;) {
                                if (!TryExec3dMacroFast(m, words + i, n)) {
                                    const uint64_t pgva = base_gpu_va ? base_gpu_va + i * 4ull : 0ull;
                                    const uint64_t p1 = (n >= 2u && pgva != 0ull) ? pgva + 4ull : 0ull;
                                    ExecuteMacroCall(m, words + i, n, 0u, pgva, false, p1, false,
                                                     0ull, false, 0ull, false);
                                    i += n;
                                    break;
                                }
                                i += n;
                                if (i >= chunk_end || suspend_now_ || resume_pending_ || pending_macro_method_) break;
                                const uint32_t next = words[i];
                                constexpr uint32_t mask = (7u << 29) | (7u << 13) | kM3dMacroBase | 1u;
                                if ((next & mask) != ((5u << 29) | kM3dMacroBase)) break;
                                m = next & 0xFFFu;
                                n = (next >> 16) & 0x1FFFu;
                                if (!n || n >= count - i - 1u || (words[i + 1u + n] & 0xEFFFu) == m + 1u) break;
                                ++i;
                            }
                        } else if (end == count && next_hdr == 0u && consumed <= 4096u) {
                            pending_macro_method_ = method;
                            pending_macro_subch_ = 0u;
                            pending_macro_count_ = consumed;
                            if (__builtin_expect(pending_macro_has_gva_, 0)) {
                                pending_macro_p0_gva_ = 0; pending_macro_p1_gva_ = 0;
                                pending_macro_p4_gva_ = 0; pending_macro_p5_gva_ = 0;
                                pending_macro_p0_indirect_ = false; pending_macro_p1_indirect_ = false;
                                pending_macro_p4_indirect_ = false; pending_macro_p5_indirect_ = false;
                                pending_macro_has_gva_ = false;
                            }
                            std::memcpy(pending_macro_buf_, words + i, consumed * sizeof(uint32_t));
                            i = end;
                        } else {
                            bool split_done = false;
                            if (end + 1u < count && (words[end] >> 29) == 3u && (words[end] & 0xEFFFu) == method + 1u) {
                                const uint32_t k = (words[end] >> 16) & 0x1FFFu;
                                const uint32_t total = consumed + k;
                                if (k > 0u && total <= 36u && (end + 1u + k) <= count) {
                                    const size_t end2 = end + 1u + k;
                                    const uint32_t peek2 = (end2 < count) ? words[end2] : next_hdr;
                                    if ((end2 < count || next_hdr != 0u) && (peek2 & 0xEFFFu) != method + 1u &&
                                        TryExecSplit3dMacro(method, words + i, consumed, words + end + 1u, k)) {
                                        i = end2;
                                        split_done = true;
                                    }
                                }
                            }
                            if (!split_done) {
                                i = ParseWordsMode5(method, subchannel, arg_count, words, i, count, base_gpu_va, false,
                                                    false, next_hdr);
                            }
                        }
                    } else {
                        const uint64_t pgva = base_gpu_va ? (base_gpu_va + i * 4ull) : 0ull;
                        const bool p_ind = pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull);
                        if (__builtin_expect(exec_now, 1)) {
                            if (p_ind || !TryExec3dMacroFast(method, words + i, consumed)) {
                                const uint64_t p1 = (consumed >= 2u && pgva != 0ull) ? (pgva + 4ull) : 0ull;
                                const uint64_t p4 = (p_ind && consumed >= 5u && pgva != 0ull) ? (pgva + 16ull) : 0ull;
                                const uint64_t p5 = (p_ind && consumed >= 6u && pgva != 0ull) ? (pgva + 20ull) : 0ull;
                                ExecuteMacroCall(method, words + i, consumed, 0u, pgva, p_ind, p1, p_ind && consumed >= 2u,
                                                 p4, p4 != 0ull, p5, p5 != 0ull);
                            }
                            i = end;
                        } else if (!p_ind && end == count && next_hdr == 0u && consumed <= 4096u) {
                            pending_macro_method_ = method;
                            pending_macro_subch_ = 0u;
                            pending_macro_count_ = consumed;
                            if (__builtin_expect(pending_macro_has_gva_, 0)) {
                                pending_macro_p0_gva_ = 0; pending_macro_p1_gva_ = 0;
                                pending_macro_p4_gva_ = 0; pending_macro_p5_gva_ = 0;
                                pending_macro_p0_indirect_ = false; pending_macro_p1_indirect_ = false;
                                pending_macro_p4_indirect_ = false; pending_macro_p5_indirect_ = false;
                                pending_macro_has_gva_ = false;
                            }
                            std::memcpy(pending_macro_buf_, words + i, consumed * sizeof(uint32_t));
                            i = end;
                        } else {
                            i = ParseWordsMode5(method, subchannel, arg_count, words, i, count, base_gpu_va, false,
                                                entry_may_overlap_gw_ssbo, next_hdr);
                        }
                    }
                } else if (__builtin_expect(subchannel == 0u && fast_3d_pure_ && method == kM3dCbPos &&
                                            arg_count >= 2u && arg_count <= count - i, 0)) {
                    if (__builtin_expect(pending_macro_method_ != 0u, 0)) FlushPendingMacro();
                    regs_[kM3dCbPos] = words[i];
                    jit_ctx_.cb_fast_rem = 0u;
                    const size_t nw = static_cast<size_t>(arg_count) - 1u;
                    UploadInlineWords(words + i + 1u, nw);
                    if (__builtin_expect((regs_[kM3dPipelineBase + 0x10 + 6] |
                                          regs_[kM3dPipelineBase + 0x10 + 5] |
                                          regs_[kM3dPipelineBase + 0x10 + 1]) == 0u, 0)) {
                        const size_t take = nw < 64u ? nw : 64u;
                        std::memcpy(inline_ubo_words_, words + i + 1u, take * 4u);
                        inline_ubo_count_ = static_cast<uint32_t>(take);
                    }
                    i += arg_count;
                } else if (__builtin_expect(subchannel == 1u && method >= kM3dMacroBase && (method & 1u) == 0u &&
                                            consumed > 0u && consumed <= count - i &&
                                            ((consumed + i < count || next_hdr != 0u) &&
                                             ((((consumed + i < count) ? words[i + consumed] : next_hdr) & 0xEFFFu) !=
                                              ((1u << 13) | (method + 1u)))), 0)) {
                    const size_t end = i + consumed;
                    const uint64_t pgva = base_gpu_va ? (base_gpu_va + i * 4ull) : 0ull;
                    const bool p_ind = __builtin_expect(entry_may_overlap_gw_ssbo, 0) && pgva != 0ull && IsInsideGpuWrittenSsbo(pgva, 4ull);
                    ParseWordsCompMacro(method, words + i, consumed, pgva, p_ind);
                    i = end;
                } else {
                    i = ParseWordsMode5(method, subchannel, arg_count, words, i, count, base_gpu_va, false,
                                        entry_may_overlap_gw_ssbo, next_hdr);
                }
            } else if (mode == 3u) {
                // Complete non-incrementing writes to plain methods only
                // expose the last word. Keep split and action packets ordered.
                if (subchannel == 0u && fast_3d_pure_ && pending_macro_method_ == 0u &&
                    method - 0x1fu < kM3dMacroBase - 0x1fu && !method_needs_action_[method] &&
                    arg_count != 0u && arg_count <= count - i) {
                    i += arg_count;
                    const uint32_t value = words[i - 1u];
                    if (value != regs_[method]) {
                        regs_[method] = value;
                        jit_ctx_.state_dirty_mask |= reg_dirty_bits_[method];
                    }
                    continue;
                }
                i = ParseWordsMode3(method, subchannel, arg_count, words, i, count, base_gpu_va, false,
                                    entry_may_overlap_gw_ssbo, next_hdr);
            }
            if (__builtin_expect(suspend_now_ | resume_pending_, 0)) {
                if (check_sched() != 0) return i;
            }
        }
    }
    --parse_depth_;
    return i;
}

} // namespace mariachii::gpu

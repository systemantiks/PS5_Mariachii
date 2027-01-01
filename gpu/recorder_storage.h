// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include "gpu/arena_allocator.h"
#include "gpu/storage_writes.h"
#include "gpu/storage_span.h"
#include "gpu/ssbo_read_watch.h"
#include "gpu/memory_version.h"
#include "gpu/ubo_ring.h"
#include "gpu/texture_cache.h"
#include <memory>
#include <cstring>
#include <mutex>
#include <atomic>
#include <deque>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <pthread.h>

namespace mariachii::gpu::recorder {

class StorageResources {
protected:
    static constexpr uint32_t kSsboHashBlockShift = 10u; // 1024 u32 words = 4 KiB
    static constexpr uint32_t kSsboHashBlockWords = 1u << kSsboHashBlockShift;
    static constexpr uint32_t kMaxSsboHashBlocks = 32768u; // up to 128 MiB of readback SSBOs per frame
    static constexpr uint32_t kSsboHashMinWords = 16384u;  // 64 KiB threshold for GPU hash dispatch
    static constexpr size_t kSsboHashJobsBase = 0u;
    static constexpr size_t kSsboHashOutBase = static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    static constexpr size_t kSsboHashSlotBytes = kSsboHashOutBase + static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    struct SsboHashJob {
        uint64_t src_va;
        uint32_t word_count;
        uint32_t pad;
    };
    struct SsboHashPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint32_t job_count;
        uint32_t pad0;
    };
    struct SsboHashEntryMeta {
        uint32_t entry_idx;
        size_t host_off;
        uint32_t first_job;
        uint32_t block_count;
        uint32_t word_count;
    };
    struct SsboBlockDigest {
        uint32_t h[4]{};
        bool valid = false;
    };
    static_assert(sizeof(SsboHashJob) == 16 && sizeof(SsboHashPushConsts) == 24);
    DeviceBumpBuffer ssbo_hash_buf_{};
    VkPipelineLayout ssbo_hash_layout_ = VK_NULL_HANDLE;
    VkPipeline ssbo_hash_pipe_ = VK_NULL_HANDLE;
    std::vector<SsboHashEntryMeta> ssbo_hash_meta_[kFramesInFlight];
    uint32_t ssbo_hash_job_count_[kFramesInFlight]{};
    bool force_ssbo_block_hash_ = false;
    uint64_t last_rb_hash_skipped_blocks_ = 0;
    uint64_t last_rb_hash_checked_blocks_ = 0;

    static constexpr size_t kSsboCacheBuckets = 65536;
    static constexpr uint8_t kSsboWordGpuWrote = 1u << 0;
    static constexpr uint8_t kSsboWordCpuWrote = 1u << 1;
    static constexpr uint8_t kSsboWordCpuZeroReset = 1u << 2;
    static constexpr uint8_t kSsboWordForceDmaReadback = 1u << 3;
    static constexpr uint8_t kSsboWordDeferredCpuWrote = 1u << 4;
    // Pre-sync witnessed conflicting writers before the CPU patches erased
    // that evidence in the GPU shadow. This does not grow the per-word flags.
    static constexpr uint8_t kSsboWordDeferredReuse = 1u << 5;
    static constexpr uint8_t kSsboDeferredMask = kSsboWordDeferredCpuWrote | kSsboWordDeferredReuse;
    static constexpr uint32_t kLargeSsboPageShift = 12u; // 4 KiB pages (matches kSsboHashBlockShift == 10 words)
    static constexpr uint32_t kLargeSsboPageBytes = 1u << kLargeSsboPageShift;
    static constexpr uint32_t kLargeSsboPageWords = kLargeSsboPageBytes / 4u;
    static constexpr uint32_t kMaxLargeShadowPages = 4096u; // up to 16 MiB demand-tracked per >512 KiB GW SSBO
    static constexpr uint32_t kMaxFullHashLargePages = 16384u; // up to 64 MiB full-page GPU digest scan per entry
    static inline void MixSsboHashWordCpu(uint32_t& hx, uint32_t& hy, uint32_t& hz, uint32_t& hw,
                                          uint32_t w, uint32_t idx) {
        uint32_t a = hx ^ (w * 0x9E3779B1u + idx * 0x85EBCA77u + 0xC2B2AE3Du);
        a = (a << 13) | (a >> 19);
        a *= 0x85EBCA77u;

        uint32_t b = hy + (w ^ (idx * 0x27D4EB2Du)) * 0xC2B2AE3Du;
        b = (b << 17) | (b >> 15);
        b *= 0x165667B1u;

        uint32_t c = hz ^ (a + (w * 0x165667B1u));
        c = (c << 11) | (c >> 21);
        c *= 0x9E3779B1u;

        uint32_t d = hw + (b ^ (c >> 16) ^ w);
        d = (d << 15) | (d >> 17);
        d *= 0x27D4EB2Du;

        hx = a ^ (d >> 13);
        hy = b ^ (a >> 17);
        hz = c ^ (b >> 11);
        hw = d ^ (c >> 15);
    }
    static inline SsboBlockDigest ComputeSsboBlockDigestCpuRaw(const uint8_t* bytes, uint32_t cnt) {
        SsboBlockDigest out{};
        if (bytes == nullptr || cnt == 0u) return out;
        uint32_t ax[64], ay[64], az[64], aw[64];
        for (uint32_t tid = 0u; tid < 64u; ++tid) {
            uint32_t hx = 0x243F6A88u ^ (tid * 0x9E3779B1u) ^ cnt;
            uint32_t hy = 0x85A308D3u ^ (tid * 0x85EBCA77u);
            uint32_t hz = 0x13198A2Eu ^ (tid * 0xC2B2AE3Du) ^ (cnt * 0x165667B1u);
            uint32_t hw = 0x03707344u ^ (tid * 0x27D4EB2Du);
            for (uint32_t i = tid; i < cnt; i += 64u) {
                uint32_t w = 0u;
                std::memcpy(&w, bytes + static_cast<size_t>(i) * 4u, 4u);
                MixSsboHashWordCpu(hx, hy, hz, hw, w, i);
            }
            ax[tid] = hx;
            ay[tid] = hy;
            az[tid] = hz;
            aw[tid] = hw;
        }
        for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
            for (uint32_t tid = 0u; tid < stride; ++tid) {
                const uint32_t salt = stride * 17u + tid;
                const uint32_t o = tid + stride;
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], ax[o], salt);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], ay[o], salt + 1u);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], az[o], salt + 2u);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], aw[o], salt + 3u);
            }
        }
        MixSsboHashWordCpu(ax[0], ay[0], az[0], aw[0], cnt, 0x7F4A7C15u);
        out.h[0] = ax[0];
        out.h[1] = ay[0];
        out.h[2] = az[0];
        out.h[3] = aw[0];
        out.valid = true;
        return out;
    }
    static inline SsboBlockDigest ZeroPageSsboBlockDigest(uint32_t cnt = kLargeSsboPageWords) {
        static constexpr uint8_t kZeroPage[kLargeSsboPageBytes]{};
        if (cnt == kLargeSsboPageWords) {
            static const SsboBlockDigest kZeroFull = ComputeSsboBlockDigestCpuRaw(kZeroPage, kLargeSsboPageWords);
            return kZeroFull;
        }
        return ComputeSsboBlockDigestCpuRaw(kZeroPage, cnt);
    }
    static inline SsboBlockDigest ComputeSsboBlockDigestCpu(const uint8_t* bytes, uint32_t cnt) {
        if (bytes == nullptr || cnt == 0u) return SsboBlockDigest{};
        if (cnt == kLargeSsboPageWords) {
            uint64_t any = 0ull;
            for (uint32_t off = 0u; off < kLargeSsboPageBytes; off += 8u) {
                uint64_t q = 0ull;
                std::memcpy(&q, bytes + off, 8u);
                any |= q;
            }
            if (any == 0ull) return ZeroPageSsboBlockDigest(kLargeSsboPageWords);
        }
        return ComputeSsboBlockDigestCpuRaw(bytes, cnt);
    }
    struct LargeSsboPageShadow {
        uint32_t page_idx = 0;
        uint32_t word_count = 0;
        uint32_t created_frame = 0;
        bool needs_init_sync = false;
        uint32_t shadow_words[kLargeSsboPageWords]{};
        uint32_t gpu_words[kLargeSsboPageWords]{};
        uint8_t shadow_flags[kLargeSsboPageWords]{};
        SsboBlockDigest block_hash{};
    };
    static inline uint64_t HashLargeSsboPageBytes(const uint8_t* p, uint32_t byte_len) {
        uint64_t h0 = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(byte_len);
        uint64_t h1 = 0xbf58476d1ce4e5b9ull;
        uint32_t i = 0u;
        for (; i + 16u <= byte_len; i += 16u) {
            uint64_t a = 0, b = 0;
            std::memcpy(&a, p + i, 8);
            std::memcpy(&b, p + i + 8u, 8);
            h0 = (h0 ^ a) * 0x9e3779b97f4a7c15ull;
            h1 = (h1 ^ b) * 0x94d049bb133111ebull;
            h0 ^= h0 >> 27;
            h1 ^= h1 >> 31;
        }
        for (; i + 4u <= byte_len; i += 4u) {
            uint32_t w = 0;
            std::memcpy(&w, p + i, 4);
            h0 = (h0 ^ w) * 0x9e3779b97f4a7c15ull;
            h0 ^= h0 >> 29;
        }
        uint64_t h = h0 ^ (h1 * 0xbf58476d1ce4e5b9ull);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return h;
    }
    static inline uint64_t ZeroPageInitHash(uint32_t byte_len = kLargeSsboPageBytes) {
        static constexpr uint8_t kZeroPage[kLargeSsboPageBytes]{};
        if (byte_len == kLargeSsboPageBytes) {
            static const uint64_t kZeroFull = HashLargeSsboPageBytes(kZeroPage, kLargeSsboPageBytes);
            return kZeroFull;
        }
        return HashLargeSsboPageBytes(kZeroPage, byte_len);
    }
    template <typename ReadSpanFn>
    static uint64_t HashGuestLargeSsboPageImpl(uint64_t guest_va, uint32_t entry_size, uint32_t page_idx,
                                               const uint8_t* fastmem_base, ReadSpanFn&& read_span,
                                               uint8_t* out_page_bytes) {
        const uint64_t page_off_b = static_cast<uint64_t>(page_idx) << kLargeSsboPageShift;
        if (page_off_b >= entry_size) return 0ull;
        const uint32_t rem = entry_size - static_cast<uint32_t>(page_off_b);
        const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
        if (len_b == 0u) return 0ull;
        const uint64_t base_gva = guest_va + page_off_b;
        uint64_t contig = 0ull;
        const uint64_t cva0 = read_span(base_gva, &contig);
        if (cva0 >= 0x100000ull && cva0 < 0x4000000000ull && contig >= len_b) {
            const uint8_t* p = fastmem_base + cva0;
            if (out_page_bytes != nullptr) std::memcpy(out_page_bytes, p, len_b);
            return HashLargeSsboPageBytes(p, len_b);
        }
        alignas(16) uint8_t tmp[kLargeSsboPageBytes];
        uint32_t done = 0u;
        while (done < len_b) {
            uint64_t cg = 0ull;
            const uint64_t g = base_gva + done;
            const uint64_t c = read_span(g, &cg);
            const uint32_t need = len_b - done;
            if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) {
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
                const uint32_t step = (need < pg_rem) ? need : pg_rem;
                std::memset(tmp + done, 0, step);
                done += step;
                continue;
            }
            const uint32_t take = (need < cg) ? need : static_cast<uint32_t>(cg);
            std::memcpy(tmp + done, fastmem_base + c, take);
            done += take;
        }
        if (out_page_bytes != nullptr) std::memcpy(out_page_bytes, tmp, len_b);
        return HashLargeSsboPageBytes(tmp, len_b);
    }
    struct LargeSsboShadowTable {
        std::vector<std::unique_ptr<LargeSsboPageShadow>> pages; // sorted by page_idx
        std::vector<uint64_t> init_page_hashes; // 64-bit digest of initial guest RAM per 4 KiB page
        std::vector<SsboBlockDigest> page_gpu_hashes; // 128-bit GPU block digest per 4 KiB page (<=64 MiB)
        bool has_pending_init_sync = false;

        bool HasInitPageHash(uint32_t page_idx) const {
            return page_idx < init_page_hashes.size();
        }
        void InitPageHashes(const uint8_t* init_bytes, uint32_t entry_size) {
            if (!init_bytes || entry_size < 4u) {
                init_page_hashes.clear();
                page_gpu_hashes.clear();
                return;
            }
            const uint32_t num_pages = (entry_size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            init_page_hashes.resize(num_pages);
            const bool track_gpu = (num_pages <= kMaxFullHashLargePages);
            if (track_gpu) page_gpu_hashes.resize(num_pages);
            else page_gpu_hashes.clear();
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t off_b = p << kLargeSsboPageShift;
                const uint32_t rem = entry_size - off_b;
                const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                init_page_hashes[p] = HashLargeSsboPageBytes(init_bytes + off_b, len_b);
                if (track_gpu) {
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(init_bytes + off_b, len_b >> 2);
                }
            }
        }
        void ExtendInitPageHashes(uint32_t old_size, uint32_t new_size, const uint8_t* full_bytes) {
            if (!full_bytes || new_size < 4u) return;
            const uint32_t new_pages = (new_size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            if (init_page_hashes.empty()) {
                InitPageHashes(full_bytes, new_size);
                return;
            }
            const uint32_t prev_pages = static_cast<uint32_t>(init_page_hashes.size());
            if (new_pages > prev_pages) {
                init_page_hashes.resize(new_pages, 0ull);
            }
            const bool track_gpu = (new_pages <= kMaxFullHashLargePages);
            const bool fill_all_gpu = track_gpu && page_gpu_hashes.empty();
            if (track_gpu) {
                if (new_pages > page_gpu_hashes.size()) page_gpu_hashes.resize(new_pages);
            } else {
                page_gpu_hashes.clear();
            }
            const uint32_t start_p = (old_size > 0u && (old_size & (kLargeSsboPageBytes - 1u)) != 0u)
                                         ? ((old_size - 1u) >> kLargeSsboPageShift)
                                         : (old_size >> kLargeSsboPageShift);
            if (fill_all_gpu) {
                for (uint32_t p = 0u; p < start_p && p < new_pages; ++p) {
                    const uint32_t off_b = p << kLargeSsboPageShift;
                    const uint32_t rem = new_size - off_b;
                    const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(full_bytes + off_b, len_b >> 2);
                }
            }
            for (uint32_t p = start_p; p < new_pages; ++p) {
                const uint32_t off_b = p << kLargeSsboPageShift;
                const uint32_t rem = new_size - off_b;
                const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                init_page_hashes[p] = HashLargeSsboPageBytes(full_bytes + off_b, len_b);
                if (track_gpu) {
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(full_bytes + off_b, len_b >> 2);
                }
            }
        }

        LargeSsboPageShadow* FindPage(uint32_t page_idx) const {
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            return (it != pages.end() && (*it)->page_idx == page_idx) ? it->get() : nullptr;
        }
        bool HasRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size) const {
            if (pages.size() >= kMaxLargeShadowPages) return true;
            if (byte_len == 0u || byte_off >= entry_size) return true;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return true;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            auto it = std::lower_bound(
                pages.begin(), pages.end(), p0,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            for (uint32_t p = p0; p <= p1; ++p, ++it) {
                if (it == pages.end() || (*it)->page_idx != p) return false;
            }
            return true;
        }
        LargeSsboPageShadow* EnsurePage(uint32_t page_idx, uint32_t entry_words,
                                        const uint8_t* pool_entry_base, bool* out_created = nullptr,
                                        uint32_t cur_frame = 0u,
                                        const uint8_t* guest_shadow_bytes = nullptr,
                                        bool mark_gpu_wrote = false) {
            if (out_created) *out_created = false;
            const uint32_t base_w = page_idx << (kLargeSsboPageShift - 2u);
            if (base_w >= entry_words) return nullptr;
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            if (it != pages.end() && (*it)->page_idx == page_idx) {
                return it->get();
            }
            if (pages.size() >= kMaxLargeShadowPages) return nullptr;
            auto pg = std::make_unique<LargeSsboPageShadow>();
            pg->page_idx = page_idx;
            pg->created_frame = cur_frame;
            const uint32_t rem = entry_words - base_w;
            pg->word_count = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
            const size_t nbytes = static_cast<size_t>(pg->word_count) * 4u;
            if (pool_entry_base != nullptr) {
                std::memcpy(pg->gpu_words, pool_entry_base + static_cast<size_t>(base_w) * 4u, nbytes);
                if (guest_shadow_bytes != nullptr) {
                    std::memcpy(pg->shadow_words, guest_shadow_bytes, nbytes);
                } else {
                    std::memcpy(pg->shadow_words, pg->gpu_words, nbytes);
                    if (mark_gpu_wrote) {
                        for (uint32_t lw = 0u; lw < pg->word_count; ++lw) {
                            if (pg->gpu_words[lw] != 0u) pg->shadow_flags[lw] = kSsboWordGpuWrote;
                        }
                    }
                }
            } else if (guest_shadow_bytes != nullptr) {
                std::memcpy(pg->shadow_words, guest_shadow_bytes, nbytes);
                std::memcpy(pg->gpu_words, guest_shadow_bytes, nbytes);
            }
            LargeSsboPageShadow* raw = pg.get();
            pages.insert(it, std::move(pg));
            if (out_created) *out_created = true;
            return raw;
        }
        bool EnsureRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size,
                         const uint8_t* pool_entry_base, uint32_t cur_frame = 0u) {
            if (byte_len == 0u || byte_off >= entry_size) return false;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return false;
            const uint32_t entry_words = entry_size / 4u;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            bool any_created = false;
            for (uint32_t p = p0; p <= p1; ++p) {
                bool cr = false;
                if (!EnsurePage(p, entry_words, pool_entry_base, &cr, cur_frame)) break;
                if (cr) any_created = true;
            }
            return any_created;
        }
    };
    // A GPU writer owns one backing across its in-flight slots. Pre-sync can
    // cache a newer CPU translation before the preceding slot has drained.
    // Keep the writer identity independent of that mutable translation.
    struct SsboWriterMap {
        uint32_t bytes = 0;
        uint32_t key[3]{};
        bool Linear() const { return key[2] == 0; }
        uint64_t Base() const { return key[0] | (static_cast<uint64_t>(key[1]) << 32u); }
        bool operator==(const SsboWriterMap&) const = default;
    };
    template<class Translate>
    static SsboWriterMap DescribeSsboWriter(uint64_t gva, uint32_t bytes, uint64_t cpu,
                                           uint64_t span, Translate next) {
        // The common contiguous case is exact, with no extra translations.
        SsboWriterMap map{bytes, {static_cast<uint32_t>(cpu), static_cast<uint32_t>(cpu >> 32u), 0u}};
        if (span >= bytes) return map;
        // Mix only physical discontinuities. TLB clipping, compaction and
        // page-by-page lookup must agree on an unchanged split mapping.
        uint32_t a = map.key[0], b = map.key[1], c = bytes, d = 0, i = 0;
        for (uint32_t off = 0u; span < bytes - off;) {
            if (!span) span = 4096u - ((gva + off) & 4095u);
            if (span >= bytes - off) break;
            off += static_cast<uint32_t>(span);
            const uint64_t expected = cpu ? cpu + span : 0u;
            span = 0u;
            cpu = next(gva + off, &span);
            if (cpu == expected) continue;
            MixSsboHashWordCpu(a, b, c, d, off, i++);
            MixSsboHashWordCpu(a, b, c, d, static_cast<uint32_t>(cpu), i++);
            MixSsboHashWordCpu(a, b, c, d, static_cast<uint32_t>(cpu >> 32u), i++);
        }
        if (i) {
            map.key[0] = a ^ d;
            map.key[1] = b;
            map.key[2] = c ? c : 1u;
        }
        return map;
    }
    struct PersistentSsboEntry {
        uint64_t guest_va = 0;
        uint64_t host_va[kFramesInFlight]{};
        size_t host_off[kFramesInFlight]{};
        uint32_t size = 0;
        uint32_t pool_sz = 0;
        uint32_t gw_active_size = 0; // 0 = full size; < size when shrunk to explicit descriptor end
        uint32_t frame_max_explicit_sz = 0;
        uint32_t frame_explicit_frame = 0;
        uint8_t frame_had_unbounded = 0;
        uint8_t shrink_streak = 0;
        uint8_t dma_rb_pending_slots = 0;
        uint8_t writer_slots = 0;
        uint32_t last_upload_frame[kFramesInFlight]{};
        uint32_t last_checked_frame = 0;
        uint32_t last_used_frame = 0;
        uint16_t clean_streak = 0;
        uint8_t active_slot = 0;
        bool gpu_written = false;
        bool xfb_only = false;
        bool in_active_ro = false;
        bool clamped_ro = false;
        bool in_gw_range = false;
        bool probed_compute_span = false;
        bool cpu_no_access = false;
        bool last_eff_vis_cpu_visible = false;
        bool tex_alias_sync = false;
        uint32_t tex_alias_last_frame = 0;
        uint32_t tex_alias_lo_off = UINT32_MAX;
        uint32_t tex_alias_hi_off = 0;
        uint8_t gpu_rb_deferred = 0; // 1 = latest GPU writes stay GPU-resident in ssbo_pool_ until flushed
        uint8_t rb_from_deferred = 0; // 1 = current pending readback was flushed from deferred/dormant state
        uint8_t cpu_read_tier = 0; // bitmask of SsboReadWatcher::kTier*
        bool feedback_osc_locked = false;
        uint32_t last_cpu_write_frame = 0;
        uint8_t osc_streak = 0;
        int8_t prev_drain_dir = 0;
        uint16_t gw_drain_count = 0;
        uint32_t last_dma_copy_rb_frame = 0;
        uint32_t gpu_dirty_min_off = UINT32_MAX;
        uint32_t gpu_dirty_max_off = 0;
        double prev_drain_sig = 0.0;
        double prev2_drain_sig = 0.0;
        uint32_t entry_gen = 0;
        uint32_t last_presync_frame = 0;
        uint32_t last_dormant_verify_frame = 0;
        void TouchFromWorker(uint32_t frame) {
            if (__atomic_load_n(&last_used_frame, __ATOMIC_RELAXED) != frame)
                __atomic_store_n(&last_used_frame, frame, __ATOMIC_RELAXED);
        }
        uint32_t last_gpu_write_frame = 0;
        uint32_t last_written_list_frame = 0;
        uint32_t last_prep_visit_frame = 0;
        uint32_t first_gpu_write_cs_idx = UINT32_MAX;
        uint32_t last_gpu_write_cs_idx = UINT32_MAX;
        uint32_t first_gpu_write_pass = UINT32_MAX;
        uint32_t cached_vidx = UINT32_MAX;
        uint64_t last_writer_cs_va = 0;
        uint32_t last_rb_enqueued_frame = 0;
        uint32_t prev_rb_enqueued_frame = 0;
        uint64_t cached_cpu_va = 0;
        uint64_t cached_contig = 0;
        uint64_t cached_tlb_epoch = 0;
        SsboWriterMap writer_map{};
        GpuMapMeta cached_map_meta{};
        uint64_t cached_meta_epoch = 0; // generation of writer_map as well as cached_map_meta
        void QueueDeferredMap(uint32_t slot) {
            writer_slots |= static_cast<uint8_t>(1u << slot);
        }
        std::vector<uint32_t> shadow_words;
        std::vector<uint32_t> gpu_words;   // exact ssbo_pool_ state before in-flight GPU frame shaders execute
        std::vector<uint8_t> shadow_flags; // bit0=GPU wrote, bit1=CPU non-zero wrote, bit2=CPU zero reset
        std::vector<SsboBlockDigest> block_hashes; // 128-bit digest of gpu_words per 4 KiB block
        std::vector<uint32_t> cpu_dirty_page_frame_16k; // last frame guest CPU wrote each 16 KiB page
        std::unique_ptr<LargeSsboShadowTable> large_shadow; // sparse 4 KiB shadows for >512 KiB GW SSBOs
        void EnsureCpuDirtyPageFrame16k() {
            const size_t n_pg = (static_cast<size_t>(size) + 16383u) >> 14u;
            if (cpu_dirty_page_frame_16k.size() < n_pg) {
                cpu_dirty_page_frame_16k.resize(n_pg, 0u);
            }
        }
        bool IsPage16kRecentlyCpuDirty(uint32_t pg16, uint32_t cur_frame) const {
            if (pg16 >= cpu_dirty_page_frame_16k.size()) return false;
            const uint32_t f = __atomic_load_n(&cpu_dirty_page_frame_16k[pg16], __ATOMIC_RELAXED);
            return f != 0u && cur_frame <= f + 16u;
        }
        void MarkPage16kCpuDirtyAtomic(uint32_t pg16, uint32_t cur_frame) {
            if (pg16 < cpu_dirty_page_frame_16k.size()) {
                __atomic_store_n(&cpu_dirty_page_frame_16k[pg16], cur_frame, __ATOMIC_RELAXED);
            }
        }
        bool UsesLargeShadow() const { return gpu_written && size > 524288u; }
        LargeSsboPageShadow* EnsureLargeShadowPage(uint32_t page_idx, const uint8_t* pool_entry_base,
                                                   bool* out_created = nullptr, uint32_t cur_frame = 0u,
                                                   bool mark_gpu_wrote = false) {
            if (!UsesLargeShadow()) return nullptr;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            return large_shadow->EnsurePage(page_idx, size / 4u, pool_entry_base, out_created, cur_frame,
                                            nullptr, mark_gpu_wrote);
        }
        bool EnsureLargeShadowRange(uint64_t byte_off, uint32_t byte_len, const uint8_t* pool_entry_base,
                                    uint32_t cur_frame = 0u) {
            if (!UsesLargeShadow()) return false;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            return large_shadow->EnsureRange(byte_off, byte_len, size, pool_entry_base, cur_frame);
        }
        void InvalidateBlockHash(uint32_t word_idx) {
            if (UsesLargeShadow()) {
                if (large_shadow) {
                    const uint32_t p = word_idx >> kSsboHashBlockShift;
                    if (auto* pg = large_shadow->FindPage(p)) {
                        pg->block_hash.valid = false;
                    }
                    if (p < large_shadow->page_gpu_hashes.size()) {
                        large_shadow->page_gpu_hashes[p].valid = false;
                    }
                }
                return;
            }
            const uint32_t b = word_idx >> kSsboHashBlockShift;
            if (b < block_hashes.size()) block_hashes[b].valid = false;
        }
    };
    static_assert(sizeof(PersistentSsboEntry) <= 400, "keep writer tracking in the existing entry budget");
    std::vector<PersistentSsboEntry> ssbo_entries_;
    std::vector<uint32_t> ro_ssbo_indices_;
    std::vector<uint32_t> large_ro_ssbo_indices_;
    std::vector<uint32_t> gpu_written_ssbo_indices_;
    std::vector<int32_t> ssbo_hash_;
    FreeListAllocator ssbo_alloc_{};
    struct RetiredSsboSlice { uint64_t off = 0; uint64_t size = 0; uint32_t retire_frame = 0; };
    std::vector<RetiredSsboSlice> retired_ssbo_slices_;
    std::vector<uint32_t> free_ssbo_entry_slots_;
    struct SsboReloc { uint64_t old_hva = 0; uint32_t old_sz = 0; uint64_t new_hva = 0; uint32_t new_sz = 0; };
    std::vector<SsboReloc> ssbo_relocs_;
    struct DeferredGwGrowth {
        uint32_t entry_idx = 0;
        size_t old_off = 0;
        size_t new_off = 0;
        uint32_t old_bytes = 0;
        uint32_t old_words = 0;
        bool copy_old_prefix = false;
        bool is_absorbed_copy = false;
        std::vector<uint8_t> staged_tail;
        bool intermediate = false;
    };
    std::vector<DeferredGwGrowth> deferred_gw_growths_;
    std::vector<uint32_t> frame_written_gw_indices_;
    std::vector<uint32_t> worker_written_gw_[kMaxWorkers];
    std::vector<uint32_t> worker_write_candidates_[kMaxWorkers];
    std::vector<uint32_t> recent_written_gw_ring_[4];
    uint32_t gw_written_list_epoch_ = 1u;
    std::vector<uint32_t> pending_ssbo_readback_[kFramesInFlight];
    bool pending_ssbo_has_cpu_visible_[kFramesInFlight]{};
    bool pending_ssbo_has_prev_frame_read_[kFramesInFlight]{};
    bool pending_ssbo_has_dma_rb_[kFramesInFlight]{};
    bool slot_has_gw_dma_rb_[kFramesInFlight]{};
    bool slot_has_same_frame_occ_[kFramesInFlight]{false, false};
    bool slot_has_prev_frame_occ_[kFramesInFlight]{false, false};
    bool deferred_ubo_trim_pending_ = false;
    uint64_t deferred_ubo_trim_idle_ms_ = 3000ull;
    double ema_cpu_prod_ms_ = 0.0;
    double ema_serial_ms_ = 0.0;
    uint32_t high_cpu_prod_streak_ = 0u;
    uint32_t low_cpu_prod_streak_ = 0u;
    bool passive_overlap_active_ = false;
    bool steady_rendering_ = false;
    bool flush_deferred_gpu_only_ = false;
    uint32_t slot_cpu_rb_first_cs_[kFramesInFlight]{UINT32_MAX, UINT32_MAX};
    uint32_t slot_cpu_rb_last_cs_[kFramesInFlight]{0u, 0u};
    uint32_t slot_mid_rb_max_cs_[kFramesInFlight]{UINT32_MAX, UINT32_MAX};
    uint32_t pending_rb_map_epoch_[kFramesInFlight]{};
    VkEvent guest_writes_event_[kFramesInFlight]{};
    bool guest_writes_armed_[kFramesInFlight]{};
    VkEvent cpu_rb_event_[kFramesInFlight]{};
    std::atomic<bool> cpu_rb_event_armed_[kFramesInFlight]{};
    std::atomic<bool> slot_has_mid_frame_cpu_rb_[kFramesInFlight]{};
    std::atomic<bool> slot_occ_ready_at_mid_rb_[kFramesInFlight]{};
    bool slot_occ_direct_pool_[kFramesInFlight]{false, false};
    uint64_t slot_gen_[kFramesInFlight]{};
    uint64_t next_slot_gen_ = 1ull;
    QueryMapMetaFn query_map_meta_fn_ = nullptr;
    void* query_map_meta_user_ = nullptr;
    SsboReadWatcher* read_watcher_ = nullptr;
    std::vector<SsboReadWatcher::WatchedRange> watched_ssbo_scratch_;
    struct RecentLinearRt {
        uint64_t rt_va = 0;
        uint32_t bytes = 0;
        uint32_t write_frame = 0;
    };
    std::vector<RecentLinearRt> recent_lin_rts_[4];
    struct RecentOccWatch {
        uint64_t query_va = 0;
        uint32_t write_frame = 0;
    };
    std::vector<RecentOccWatch> recent_occ_vas_[4];
    MemoryVersionTable mem_versions_{};
    std::mutex ssbo_drain_mtx_;
    std::atomic<uint64_t> readback_revision_{0};
    // Texels of GPU copies and direct-readback RTs, written back to guest RAM once the frame's fence completes.
    struct CopyReadback {
        uint64_t guest_va = 0;
        int32_t pitch = 0;
        uint32_t row_bytes = 0, rows = 0, buf_off = 0;
        uint16_t width = 0;
        uint8_t bpp = 0;
        uint8_t block_height = 0;     // 0 = pitch-linear; >0 = Tegra block-linear height in GOBs (1..16)
        uint8_t maxwell_gob = 0;      // 0 = Switch 2 native GOB; 1 = Maxwell GOB
        uint8_t gpu_rb_mark_only = 0; // 1 = MarkGuestGpuReadbackPages (don't mark pages CPU-dirty)
        uint8_t d24_from_f32 = 0;     // 1 = quantize D32_SFLOAT readback words into 24-bit D24_UNORM in low bits
    };
    static constexpr uint32_t kCopyReadbackSlotBytes = 8u * 1024u * 1024u;
    DeviceBumpBuffer copy_readback_{};
    std::vector<CopyReadback> pending_copy_readback_[kFramesInFlight];
    uint32_t copy_readback_cursor_ = 0;
    static constexpr uint32_t kMaxOccQueries = 4096u;
    static constexpr uint32_t kOccReadbackSlotBytes = kMaxOccQueries * 16u; // {u64 count, u64 avail}
    struct PendingOccQuery {
        uint64_t guest_va = 0;
        uint32_t first_slot = 0;
        uint32_t slot_count = 0;
        uint32_t span_count = 0;
        bool long_report = true;
        bool overflow = false;
    };
    VkQueryPool occ_query_pools_[kFramesInFlight]{};
    VkQueryPool occ_query_pool_ = VK_NULL_HANDLE;
    DeviceBumpBuffer occ_readback_buf_{};
    std::vector<PendingOccQuery> pending_occ_queries_[kFramesInFlight];
    struct ChunkOccSubSpan {
        uint32_t start_draw = 0;
        uint32_t end_draw = 0;
        uint32_t qslot = 0;
    };
    std::vector<ChunkOccSubSpan> chunk_occ_spans_;
    uint32_t chunk_occ_first_[kMaxSecChunksPerFrame]{};
    uint16_t chunk_occ_cnt_[kMaxSecChunksPerFrame]{};
    uint8_t chunk_submitted_[kMaxSecChunksPerFrame]{};
    std::atomic<uint8_t> occ_qslot_state_[kMaxOccQueries]{};
    uint8_t occ_qslot_valid_[kFramesInFlight][kMaxOccQueries]{};
    uint32_t slot_occ_qslots_[kFramesInFlight]{};
    uint64_t occ_host_results_[kMaxOccQueries * 2u]{};
    uint32_t total_occ_qslots_ = 0;
    StorageWrites pending_cpu_ssbo_patches_;
    uint32_t patch_batch_[16384];
    struct PendingCpuDmaCopy {
        uint32_t copy_idx = 0;
        uint32_t dst_sei = 0;
        size_t src_vtx_off = 0;
        size_t dst_ssbo_off = 0;
        uint32_t copy_bytes = 0;
    };
    std::vector<PendingCpuDmaCopy> pending_cpu_dma_copies_;
    bool replay_restored_storage_ = false;
#ifdef MARIACHII_HOST_BUILD
    // Stable while the original allocation grows or shrinks. Recycling a slot
    // ends that snapshot's ownership even when the next guest address is equal.
    std::vector<uint8_t> replay_input_live_;
#endif
    struct CbSplicePiece {
        uint32_t entry_idx = 0;
        uint32_t src_in_entry_off = 0;
        uint32_t dst_rel_off = 0;
        uint32_t copy_bytes = 0;
    };
    struct PendingCbSplice {
        uint32_t before_pass_index = 0;
        uint32_t before_compute_index = UINT32_MAX; // UINT32_MAX for graphics pass splice
        uint64_t base_ubo_off = 0;
        uint64_t splice_ubo_off = 0;
        uint32_t cb_size = 0;
        uint32_t first_piece = 0;
        uint32_t piece_count = 0;
    };
    std::vector<PendingCbSplice> pending_cb_splices_;
    std::vector<CbSplicePiece> pending_cb_splice_pieces_;
    struct PreSyncChunk { uint32_t gidx; uint32_t w_begin; uint32_t w_end; uint8_t is_large; uint8_t use_dp; };
    std::vector<PreSyncChunk> psync_chunks_;
    std::vector<uint32_t> psync_need_idx_[kMaxWorkers];
    StorageWrites psync_patches_[kMaxWorkers];
    struct GpuSsboRange { uint64_t gva; uint64_t end; uint64_t hva; uint32_t entry_idx; uint64_t prefix_max_end; bool xfb_only; };
    std::vector<GpuSsboRange> gpu_written_ranges_;
    std::vector<GpuSsboRange> gpu_written_disjoint_;
    std::vector<GpuSsboRange> gpu_written_overlap_ranges_;
    bool gpu_written_has_overlaps_ = false;
    uint64_t gpu_written_min_g_ = 0;
    SkippedVertexStreams skipped_vbs_;
    SafeReadGuestCpuFn safe_read_guest_cpu_ = nullptr;
    void* safe_read_guest_cpu_user_ = nullptr;
    bool shader_reader_worker_safe_ = false;
    uint64_t gpu_written_max_e_ = 0;
    uint64_t gpu_written_bloom_[kRecGwBloomWords]{};
    bool gpu_written_bloom_all_ = false;
    uint32_t gpu_written_frame_ = 0;
    uint32_t gpu_written_valid_until_ = 0;
    uint64_t gpu_written_ranges_gen_ = 1ull;
    bool gpu_written_dirty_ = true;
    std::atomic<bool> gw_small_reactivated_{false};
    // Complete sorted range index over ALL live gpu_written_ssbo_indices_ (rebuilt only on mutation),
    // fronted by an 8 KiB L1-resident 64 KiB-page bloom filter so transient RO SSBO misses skip binary search.
    std::vector<GpuSsboRange> all_gw_ranges_;
    uint64_t all_gw_min_g_ = 0;
    uint64_t all_gw_max_e_ = 0;
    uint64_t all_gw_bloom_[kRecGwBloomWords]{};
    bool all_gw_bloom_all_ = false;
    uint32_t all_gw_bloom_pages_ = 0u;
    bool all_gw_ranges_dirty_ = true;
    // Mirror range index + L1 bloom over live read-only SSBOs for O(1) InlineBufferWrite overlap checks.
    std::vector<GpuSsboRange> all_ro_ranges_;
    uint64_t all_ro_min_g_ = 0;
    uint64_t all_ro_max_e_ = 0;
    uint64_t all_ro_bloom_[kRecGwBloomWords]{};
    bool all_ro_bloom_all_ = false;
    uint32_t all_ro_bloom_pages_ = 0u;
    bool all_ro_ranges_dirty_ = true;
    bool any_xfb_ssbo_ = false;
    struct ActiveXfbRange {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t guest_hash = 0;
        uint32_t last_write_frame = 0;
        uint32_t write_draw_idx = UINT32_MAX;
        uint64_t prefix_max_end = 0;
    };
    std::vector<ActiveXfbRange> active_xfb_ranges_;
    uint32_t deferred_prev_drain_slot_ = UINT32_MAX;
    void (*deferred_prev_drain_cb_)(void*) = nullptr;
    void* deferred_prev_drain_user_ = nullptr;
    uint64_t deferred_prev_fence_wait_ns_ = 0ull;
    uint64_t deferred_prev_drain_rb_ns_ = 0ull;
    uint64_t last_resolve_fence_wait_ns_ = 0ull;
    bool defer_patch_shadow_commit_ = false;
    struct GpuCopyDstRange {
        uint64_t gva;
        uint64_t end;
    };
    std::vector<GpuCopyDstRange> gpu_copy_dst_ranges_;
    std::vector<GpuCopyDstRange> presync_gpu_exec_dsts_;
    std::vector<uint64_t> gpu_copy_src_cva_;
    std::vector<uint64_t> gpu_copy_dst_cva_;
    uint64_t gpu_copy_dst_min_g_ = 0;
    uint64_t gpu_copy_dst_max_e_ = 0;
    uint64_t gpu_copy_dst_built_seq_ = UINT64_MAX;
    const std::vector<GpuCopyPacket>* gpu_copy_dst_built_ptr_ = nullptr;
    uint32_t prof_presync_cnt_ = 0;
    uint32_t prof_presync_kb_ = 0;
    uint32_t prof_presync_dirty_ = 0;
    struct WorkerTicSlot { uint32_t tic_idx; uint32_t epoch_live; const CachedTexture* tex; };
    struct SharedTicSlot { std::atomic<uint32_t> state{0}; uint32_t tic_idx_live = 0; uint64_t pool_va = 0; const CachedTexture* tex = nullptr; };
    struct WorkerTscSlot { uint64_t pool_va; uint32_t tsc_idx; uint32_t epoch; uint64_t sampler; };
    struct WorkerSsboSlot { uint64_t gva; uint64_t hva; uint32_t hsz; uint32_t epoch; uint8_t wr; };
    struct WorkerBindSetSlot { uint64_t hash; uint32_t draw_idx; uint32_t epoch_flags; };
    static constexpr uint32_t kWorkerTicSlots = 2048u;
    static constexpr uint32_t kSharedTicSlots = 8192u;
    static constexpr uint32_t kWorkerBindSetSlots = 1024u;
    static constexpr uint32_t kWorkerSsboSlots = 2048u;
    std::vector<WorkerTicSlot> worker_tic_[kMaxWorkers];
    std::unique_ptr<SharedTicSlot[]> shared_tic_;
    std::vector<WorkerTscSlot> worker_tsc_[kMaxWorkers];
    std::vector<WorkerSsboSlot> worker_ssbo_[kMaxWorkers];
    WorkerBindSetSlot worker_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_ssbo_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_tex_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    VbAssignRangeFn pending_vb_assign_fn_ = nullptr;
    void* pending_vb_assign_user_ = nullptr;
    uint32_t worker_tex_epoch_ = 0;
    uint32_t worker_desc_epoch_ = 1u;
    uint64_t cur_tlb_epoch_ = 0;
    uint32_t desc_cache_epoch_ = 1;
    uint32_t ssbo_pool_epoch_ = 1;
    uint32_t ssbo_pool_reset_count_ = 0;
    bool ssbo_reset_retry_active_ = false;
    uint32_t ssbo_ro_evict_epoch_ = 1;
    uint32_t ssbo_gw_add_epoch_ = 1;
    static constexpr uint32_t kRecentGwAddedCap = 16u;
    struct RecentGwSpan { uint64_t gva = 0; uint64_t end = 0; };
    RecentGwSpan recent_gw_added_[kRecentGwAddedCap]{};
    uint32_t next_ssbo_entry_gen_ = 1;
    TranslateSpanWorkerFn cur_frame_translate_span_ts_ = nullptr;
    uint32_t prof_ssbo_fence_waits_[4]{};
    uint32_t prof_ssbo_fence_reasons_[6]{}; // 0=non_iso, 1=already_def, 2=large, 3=no_shadow, 4=unaligned, 5=dbl_buf
    uint64_t oom_sweep_frame_ = 0;
    uint64_t rt_oom_hard_frame_ = 0;
    PresentPaceFn present_pace_fn_ = nullptr;
    void* present_pace_user_ = nullptr;
    PresentDoneFn present_done_fn_ = nullptr;
    void* present_done_user_ = nullptr;
    uint32_t session_gen_ = 0;
    uint64_t next_present_pace_tick_ = 0;
    uint64_t accelerated_period_ns_ = 0, next_physical_flip_ns_ = 0, physical_flip_early_ns_ = 0;
    bool offscreen_reports_ = false;
    uint64_t menu_last_present_ = 0;
    unsigned menu_pictures_ = 0;
    bool menu_step_ = false;
    uint64_t next_present_seq_ = 0;
    struct PendingPresent {
        uint32_t swap_idx = 0;
        VkSemaphore wait_sem = VK_NULL_HANDLE;
        uint64_t pace_tick = 0;
        uint64_t pres_seq = 0;
        bool guest_picture = false;
    };
    static constexpr size_t kMaxPendingPresents = 4;
    // PendingPresent::swap_idx of a frame that completes without a flip.
    static constexpr uint32_t kOffscreenPresent = 0xFFFFFFFFu;
    pthread_t present_thread_{};
    bool present_thread_created_ = false;
    bool present_thread_running_ = false;
    bool present_stop_ = false;
    bool present_active_ = false;
    pthread_mutex_t present_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t present_work_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t present_space_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<PendingPresent> present_queue_;
};

} // namespace mariachii::gpu::recorder

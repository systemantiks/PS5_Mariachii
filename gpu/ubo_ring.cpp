// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/ubo_ring.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/memory.h>
#endif

#include <algorithm>
#include <cstring>
#include <new>
#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

namespace mariachii::gpu {

static bool QueryLiveDmFree(uint64_t& out_free, uint64_t& out_largest) noexcept {
#ifndef MARIACHII_HOST_BUILD
    ps5_memory_stats stats{};
    if (ps5_memory_query(&stats)) {
        platform::UpdateCachedDmStats(stats.total_bytes, stats.free_bytes, stats.largest_bytes);
        out_free = stats.free_bytes;
        out_largest = stats.largest_bytes;
        return true;
    }
#endif
    return platform::GetCachedDmStats(&out_free, &out_largest);
}

// Keep normal 4 MiB binds and the same GPU VA even when the kernel only has
// smaller holes. Nodes are owned either by one active chunk or by a pending
// unbind. The scratch arrays are reused under sparse_mtx_, off worker stacks.
struct DeviceBumpBuffer::SparseState {
    static constexpr uint32_t kMaxBinds = 2 * kMaxSparseChunks;
    static constexpr uint16_t kNodes = kMaxBinds + kMaxSparseChunks;
    struct Node {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint16_t next = 0;
        uint32_t bytes = 0;
    };
    Node nodes[kNodes + 1]{};
    uint16_t free_head = 1;
    uint16_t active[kMaxSparseChunks]{};
    uint16_t pending[kMaxSparseChunks]{};
    uint32_t pending_count = 0;
    size_t pending_bytes = 0;
    VkSparseMemoryBind binds[kMaxBinds]{};
    uint16_t indices[kMaxSparseChunks]{};
    bool fresh[kMaxSparseChunks]{};
    size_t alignment;
    uint32_t split_chunks = 0;
    uint32_t allocation_failures = 0;
    bool safe_auto_trim = false;
    uint64_t last_completed_submit = 0;
    uint32_t last_min_reclaim_chunk = 0;
    uint64_t last_reclaim_cf = UINT64_MAX;
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t bind_ns = 0, longest_bind_ns = 0;
    uint32_t submissions = 0, queue_errors = 0;
#endif

    explicit SparseState(size_t unit) : alignment(unit) {
        for (uint16_t i = 1; i < kNodes; ++i) nodes[i].next = i + 1;
    }

    void Release(VkContext& ctx, uint16_t& head) {
        while (head) {
            const uint16_t index = head;
            auto& node = nodes[index];
            head = node.next;
            ctx.FreeMemory(ctx.device, node.memory, nullptr);
            node = {VK_NULL_HANDLE, free_head};
            free_head = index;
        }
    }

    // A failed queue operation can already have changed part of a range.
    // Re-establish every mapping from the same backing before republishing.
    bool Repair(uint32_t chunk, size_t bytes, uint32_t& count) {
        VkDeviceSize offset = VkDeviceSize{chunk} << kSparseChunkShift;
        for (uint16_t i = active[chunk]; i; i = nodes[i].next) {
            const auto& node = nodes[i];
            if (count == kMaxBinds || node.bytes > bytes) return false;
            binds[count++] = {offset, node.bytes, node.memory, 0, 0};
            offset += node.bytes;
            bytes -= node.bytes;
        }
        return !bytes;
    }

    // Until queue submission, all fresh pieces can be rolled back together.
    bool Allocate(VkContext& ctx, uint32_t chunk, size_t bytes, VkMemoryAllocateInfo& info,
                  uint32_t& count) {
        size_t done = 0;
        size_t step = bytes;
        auto* tail = &active[chunk];
        while (done < bytes) {
            if (!free_head || count == kMaxBinds) return false;
            info.allocationSize = std::min(step, bytes - done);
            VkDeviceMemory memory = VK_NULL_HANDLE;
            const VkResult result = ctx.AllocateMemory(ctx.device, &info, nullptr, &memory);
            if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
                // Smaller than 2 MiB also avoids the driver's large-page alignment.
                // Under severe fragmentation the remaining holes may be
                // single guest units. Respect the driver's bind alignment.
                const size_t smaller = step > (1u << 20) ? 1u << 20 :
                                       step > (256u << 10) ? 256u << 10 : 64u << 10;
                const size_t next = std::max(smaller, alignment);
                if (next >= info.allocationSize || next % alignment ||
                    bytes - done > (kMaxBinds - count) * next) return false;
                step = next;
                continue;
            }
            if (result != VK_SUCCESS || !memory) return false;
            const auto index = free_head;
            free_head = nodes[index].next;
            nodes[index] = {memory, 0, static_cast<uint32_t>(info.allocationSize)};
            *tail = index;
            tail = &nodes[index].next;
            binds[count++] = {(VkDeviceSize{chunk} << kSparseChunkShift) + done,
                              info.allocationSize, memory, 0, 0};
            done += info.allocationSize;
        }
        return true;
    }
};

bool DeviceBumpBuffer::Init(VkContext* ctx, size_t size_bytes, VkBufferUsageFlags usage,
                            bool demand_sparse, bool gpu_only) {
    Shutdown();
    ctx_ = ctx;
    size_ = size_bytes;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        slots_[i].base = 0;
        slots_[i].offset.store(0, std::memory_order_relaxed);
        slots_[i].limit = size_bytes;
    }
    gpu_only_ = gpu_only;

    const size_t needed_chunks = (size_bytes + kSparseChunkBytes - 1u) >> kSparseChunkShift;
#ifdef MARIACHII_HOST_BUILD
    // On desktop/lavapipe host builds, non-unified CPU+GPU buffers use standard vkMapMemory,
    // whereas GPU-only buffers (mesh_arena_) use standard Vulkan sparse buffer residency.
    const bool can_try_sparse =
        demand_sparse && gpu_only && ctx_ && ctx_->has_sparse_buffer &&
        ctx_->QueueBindSparse != nullptr && size_bytes >= kSparseChunkBytes &&
        needed_chunks > 0u && needed_chunks <= kMaxSparseChunks;
#else
    // On PS5 RADV, sparse buffers reserve a single contiguous unified virtual range (in window32
    // for descriptor buffers or RADV_PS5_REGION_BASE for BDA buffers) where CPU VA == GPU VA.
    const bool can_try_sparse =
        demand_sparse && ctx_ && ctx_->has_sparse_buffer &&
        ctx_->QueueBindSparse != nullptr && size_bytes >= kSparseChunkBytes &&
        needed_chunks > 0u && needed_chunks <= kMaxSparseChunks;
#endif

    if (can_try_sparse) {
        VkBufferCreateInfo sbci{};
        sbci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sbci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
        sbci.size = size_bytes;
        sbci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        sbci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (ctx_->CreateBuffer(ctx_->device, &sbci, nullptr, &buffer_) == VK_SUCCESS &&
            buffer_ != VK_NULL_HANDLE) {
            VkMemoryRequirements req{};
            ctx_->GetBufferMemoryRequirements(ctx_->device, buffer_, &req);
            uint32_t mem_type = UINT32_MAX;
            if (gpu_only) {
                mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                coherent_ = true;
                cached_ = false;
            } else {
                mem_type = ctx_->FindMemoryType(
                    req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                cached_ = (mem_type != UINT32_MAX);
                if (mem_type == UINT32_MAX) {
                    mem_type = ctx_->FindMemoryType(
                        req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                }
                coherent_ = (mem_type != UINT32_MAX);
            }

            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            if (mem_type != UINT32_MAX &&
                ctx_->CreateFence(ctx_->device, &fci, nullptr, &sparse_bind_fence_) == VK_SUCCESS &&
                ctx_->CreateFence(ctx_->device, &fci, nullptr, &sparse_unbind_fence_) == VK_SUCCESS) {
                VkBufferDeviceAddressInfo bdai{};
                bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                bdai.buffer = buffer_;
                gpu_va_ = ctx_->GetBufferDeviceAddress(ctx_->device, &bdai);
                if (gpu_va_ != 0ull && req.alignment && kSparseChunkBytes % req.alignment == 0 &&
                    req.size >= size_bytes && req.size <= kMaxSparseChunks * kSparseChunkBytes &&
                    req.size % req.alignment == 0 &&
                    (sparse_ = new (std::nothrow) SparseState(req.alignment)) != nullptr) {
                    is_sparse_ = true;
                    sparse_mem_type_ = mem_type;
                    sparse_total_bytes_ = static_cast<size_t>(req.size);
                    num_chunks_ = static_cast<uint32_t>(
                        (sparse_total_bytes_ + kSparseChunkBytes - 1u) >> kSparseChunkShift);
                    platform::MemoryAccount::AddPoolBytes(
                        platform::MemPool::SparseReserved, static_cast<int64_t>(sparse_total_bytes_));
#ifndef MARIACHII_HOST_BUILD
                    if (!gpu_only) {
                        mapped_ = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(gpu_va_));
                    }
#endif
                    return true;
                }
            }
            // Clean up partial sparse attempt before falling back to committed buffer.
            if (sparse_bind_fence_ != VK_NULL_HANDLE) {
                ctx_->DestroyFence(ctx_->device, sparse_bind_fence_, nullptr);
                sparse_bind_fence_ = VK_NULL_HANDLE;
            }
            if (sparse_unbind_fence_ != VK_NULL_HANDLE) {
                ctx_->DestroyFence(ctx_->device, sparse_unbind_fence_, nullptr);
                sparse_unbind_fence_ = VK_NULL_HANDLE;
            }
            ctx_->DestroyBuffer(ctx_->device, buffer_, nullptr);
            buffer_ = VK_NULL_HANDLE;
            gpu_va_ = 0;
        }
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size_bytes;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx_->CreateBuffer(ctx_->device, &bci, nullptr, &buffer_) != VK_SUCCESS) {
        platform::Log("bump_buf: vkCreateBuffer(%zu) failed", size_bytes);
        return false;
    }

    VkMemoryRequirements req{};
    ctx_->GetBufferMemoryRequirements(ctx_->device, buffer_, &req);

    uint32_t mem_type = UINT32_MAX;
    if (gpu_only) {
        mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        coherent_ = true;
        cached_ = false;
    }
    if (mem_type == UINT32_MAX) {
        // Prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (fast CPU reads on unified PS5 GDDR6);
        // fallback to HOST_VISIBLE | HOST_COHERENT, then HOST_VISIBLE.
        mem_type = ctx_->FindMemoryType(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        cached_ = (mem_type != UINT32_MAX);
        if (mem_type == UINT32_MAX) {
            mem_type = ctx_->FindMemoryType(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        coherent_ = (mem_type != UINT32_MAX);
        if (!coherent_) {
            mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }
    }
    if (mem_type == UINT32_MAX) {
        platform::Log("bump_buf: no suitable memory type");
        Shutdown();
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &flags_info;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &memory_) != VK_SUCCESS) {
        platform::Log("bump_buf: vkAllocateMemory(%zu) failed", static_cast<size_t>(req.size));
        Shutdown();
        return false;
    }
    alloc_bytes_ = static_cast<size_t>(req.size);
    platform::MemoryAccount::AddPoolBytes(
        platform::MemPool::GpuFixedRings, static_cast<int64_t>(alloc_bytes_));

    if (ctx_->BindBufferMemory(ctx_->device, buffer_, memory_, 0) != VK_SUCCESS) {
        Shutdown();
        return false;
    }

    if (!gpu_only) {
        void* ptr = nullptr;
        if (ctx_->MapMemory(ctx_->device, memory_, 0, size_bytes, 0, &ptr) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        mapped_ = static_cast<uint8_t*>(ptr);
    }

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = buffer_;
    gpu_va_ = ctx_->GetBufferDeviceAddress(ctx_->device, &bdai);
    return gpu_va_ != 0;
}

void DeviceBumpBuffer::Shutdown() {
    if (ctx_ && ctx_->device) {
        if (is_sparse_) {
            pthread_mutex_lock(&sparse_mtx_);
            platform::MemoryAccount::AddPoolBytes(
                platform::MemPool::SparseReserved, -static_cast<int64_t>(sparse_total_bytes_));
            ReapCompletedChunksLocked(true);
#ifndef MARIACHII_PUBLIC_BUILD
            if (sparse_->submissions)
                platform::Log("gpu_sparse: capacity=%zu MiB submissions=%u splits=%u alloc_fail=%u queue_errors=%u "
                              "bind_us=%llu max_us=%llu", size_ >> 20, sparse_->submissions,
                              sparse_->split_chunks, sparse_->allocation_failures, sparse_->queue_errors,
                              static_cast<unsigned long long>(sparse_->bind_ns / 1000),
                              static_cast<unsigned long long>(sparse_->longest_bind_ns / 1000));
#endif
            if (buffer_) {
                ctx_->DestroyBuffer(ctx_->device, buffer_, nullptr);
                buffer_ = VK_NULL_HANDLE;
            }
            for (uint32_t c = 0; c < num_chunks_; ++c) {
                chunk_resident_[c].store(0u, std::memory_order_relaxed);
                chunk_last_frame_[c].store(0ull, std::memory_order_relaxed);
                chunk_last_touch_ms_[c].store(0ull, std::memory_order_relaxed);
                if (sparse_->active[c]) {
                    sparse_->Release(*ctx_, sparse_->active[c]);
                    platform::MemoryAccount::AddPoolBytes(
                        platform::MemPool::GpuSparseChunks, -static_cast<int64_t>(ChunkBytes(c)));
                }
            }
            delete sparse_;
            sparse_ = nullptr;
            bound_bytes_.store(0u, std::memory_order_relaxed);
            if (sparse_bind_fence_ != VK_NULL_HANDLE) {
                ctx_->DestroyFence(ctx_->device, sparse_bind_fence_, nullptr);
                sparse_bind_fence_ = VK_NULL_HANDLE;
            }
            if (sparse_unbind_fence_ != VK_NULL_HANDLE) {
                ctx_->DestroyFence(ctx_->device, sparse_unbind_fence_, nullptr);
                sparse_unbind_fence_ = VK_NULL_HANDLE;
            }
            mapped_ = nullptr;
            pthread_mutex_unlock(&sparse_mtx_);
        } else {
            if (mapped_ && memory_) {
                ctx_->UnmapMemory(ctx_->device, memory_);
                mapped_ = nullptr;
            }
            if (buffer_) {
                ctx_->DestroyBuffer(ctx_->device, buffer_, nullptr);
                buffer_ = VK_NULL_HANDLE;
            }
            if (memory_) {
                ctx_->FreeMemory(ctx_->device, memory_, nullptr);
                memory_ = VK_NULL_HANDLE;
                if (alloc_bytes_ > 0u) {
                    platform::MemoryAccount::AddPoolBytes(
                        platform::MemPool::GpuFixedRings, -static_cast<int64_t>(alloc_bytes_));
                }
            }
        }
    }
    is_sparse_ = false;
    gpu_only_ = false;
    sparse_mem_type_ = UINT32_MAX;
    num_chunks_ = 0;
    sparse_total_bytes_ = 0;
    alloc_bytes_ = 0;
    gpu_va_ = 0;
    size_ = 0;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        slots_[i].offset.store(0, std::memory_order_relaxed);
        slots_[i].limit = 0;
    }
}

bool DeviceBumpBuffer::EnsureSparseRangeCommitted(size_t offset, size_t size) {
    if (!is_sparse_ || size == 0u) return true;
    if (offset >= size_ || size > size_ - offset) return false;

    const uint32_t c_first = static_cast<uint32_t>(offset >> kSparseChunkShift);
    const uint32_t c_last = static_cast<uint32_t>((offset + size - 1u) >> kSparseChunkShift);
    if (c_last >= num_chunks_) return false;

    const uint64_t cf = cur_frame_.load(std::memory_order_relaxed);
    const uint64_t now_ms = platform::StallWatchdog::CoarseNowMs();
    bool all_resident = true;
    for (uint32_t c = c_first; c <= c_last; ++c) {
        if (chunk_resident_[c].load(std::memory_order_acquire) == 0u) {
            all_resident = false;
        } else if (chunk_last_frame_[c].load(std::memory_order_relaxed) != cf) {
            chunk_last_frame_[c].store(cf, std::memory_order_relaxed);
            chunk_last_touch_ms_[c].store(now_ms, std::memory_order_relaxed);
        }
    }
    if (__builtin_expect(all_resident, 1)) {
        return true;
    }

    pthread_mutex_lock(&sparse_mtx_);
    ReapCompletedChunksLocked(false);
    auto& pages = *sparse_;
    uint32_t chunk_count = 0;
    uint32_t bind_cnt = 0;
    size_t newly_bound_bytes = 0;
    bool ok = true;
    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &flags_info;
    ai.memoryTypeIndex = sparse_mem_type_;

    size_t full_need_bytes = 0;
    for (uint32_t c = c_first; c <= c_last; ++c) {
        if (chunk_resident_[c].load(std::memory_order_relaxed) == 0u && !pages.active[c]) {
            full_need_bytes += ChunkBytes(c);
        }
    }
    auto trim_safe_idle = [&](uint64_t dm_free_bytes) {
        if (!(pages.safe_auto_trim && pages.pending_count == 0u &&
              dm_free_bytes < (512ull << 20))) {
            return;
        }
        uint32_t unbind_cnt = 0u;
        size_t reclaimed_bytes = 0u;
        for (uint32_t uc = pages.last_min_reclaim_chunk; uc < num_chunks_; ++uc) {
            if (uc >= c_first && uc <= c_last) continue;
            if (!pages.active[uc]) continue;
            const uint64_t lf = chunk_last_frame_[uc].load(std::memory_order_relaxed);
            if (lf > pages.last_completed_submit || cf < lf || cf - lf < 3u) continue;
            const size_t coff = static_cast<size_t>(uc) << kSparseChunkShift;
            const size_t ucsz = ChunkBytes(uc);
            chunk_resident_[uc].store(0u, std::memory_order_release);
            VkSparseMemoryBind& b = pages.binds[unbind_cnt];
            b.resourceOffset = coff;
            b.size = ucsz;
            b.memory = VK_NULL_HANDLE;
            b.memoryOffset = 0;
            b.flags = 0;
            pages.indices[unbind_cnt] = static_cast<uint16_t>(uc);
            ++unbind_cnt;
            reclaimed_bytes += ucsz;
        }
        if (unbind_cnt > 0u) {
            VkSparseBufferMemoryBindInfo ubuf_bind{};
            ubuf_bind.buffer = buffer_;
            ubuf_bind.bindCount = unbind_cnt;
            ubuf_bind.pBinds = pages.binds;
            VkBindSparseInfo ubsi{};
            ubsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            ubsi.bufferBindCount = 1u;
            ubsi.pBufferBinds = &ubuf_bind;
            ctx_->LockQueue();
            ctx_->ResetFence(sparse_unbind_fence_);
            const VkResult ubres =
                ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &ubsi, sparse_unbind_fence_);
            ctx_->UnlockQueue();
            if (ubres == VK_SUCCESS) {
                for (uint32_t ui = 0; ui < unbind_cnt; ++ui) {
                    const size_t uc = pages.indices[ui];
                    pages.pending[ui] = pages.active[uc];
                    pages.active[uc] = 0;
                }
                pages.pending_count = unbind_cnt;
                pages.pending_bytes = reclaimed_bytes;
                deferred_free_pending_.store(true, std::memory_order_release);
                ReapCompletedChunksLocked(true);
            }
        }
    };
    auto rollback_fresh = [&]() {
        for (uint32_t i = 0; i < chunk_count; ++i) {
            if (pages.fresh[i]) {
                pages.Release(*ctx_, pages.active[pages.indices[i]]);
                pages.fresh[i] = false;
            }
        }
        chunk_count = 0;
        bind_cnt = 0;
        newly_bound_bytes = 0;
        ok = false;
    };

    uint64_t dm_free_before = 0;
    uint64_t dm_largest_before = 0;
    const bool have_dm_before = QueryLiveDmFree(dm_free_before, dm_largest_before);
    if (full_need_bytes >= (32ull << 20) ||
        (gpu_only_ && full_need_bytes > 0u && have_dm_before &&
         dm_free_before < full_need_bytes + (256ull << 20))) {
        uint64_t dm_free = dm_free_before;
        uint64_t dm_largest = dm_largest_before;
        if ((!have_dm_before ? QueryLiveDmFree(dm_free, dm_largest) : true) &&
            dm_free < full_need_bytes + (256ull << 20)) {
            ReapCompletedChunksLocked(true);
            (void)QueryLiveDmFree(dm_free, dm_largest);
            trim_safe_idle(dm_free);
            (void)QueryLiveDmFree(dm_free, dm_largest);
            if (dm_free < full_need_bytes + (256ull << 20) &&
                (pages.last_reclaim_cf == UINT64_MAX || cf < pages.last_reclaim_cf ||
                 cf >= pages.last_reclaim_cf + 180ull)) {
                pages.last_reclaim_cf = cf;
                (void)platform::RequestExternalDmReclaim(
                    std::max<size_t>(192ull << 20, full_need_bytes + (64ull << 20)),
                    16ull << 20);
            }
        }
    }

    bool retried = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        chunk_count = 0;
        bind_cnt = 0;
        newly_bound_bytes = 0;
        ok = true;
        for (uint32_t c = c_first; c <= c_last; ++c) {
            if (chunk_resident_[c].load(std::memory_order_relaxed) != 0u) {
                chunk_last_frame_[c].store(cf, std::memory_order_relaxed);
                chunk_last_touch_ms_[c].store(now_ms, std::memory_order_relaxed);
                continue;
            }
            const bool fresh = !pages.active[c];
            pages.fresh[chunk_count] = fresh;
            pages.indices[chunk_count++] = static_cast<uint16_t>(c);
            const size_t csz = ChunkBytes(c);
            const bool chunk_ok = csz && (fresh ? pages.Allocate(*ctx_, c, csz, ai, bind_cnt)
                                                : pages.Repair(c, csz, bind_cnt));
            if (!chunk_ok) {
                rollback_fresh();
                if (!retried) {
                    retried = true;
                    ReapCompletedChunksLocked(true);
                    uint64_t dm_free = 0;
                    uint64_t dm_largest = 0;
                    if (QueryLiveDmFree(dm_free, dm_largest)) {
                        trim_safe_idle(dm_free);
                    }
                    if (pages.last_reclaim_cf == UINT64_MAX || cf < pages.last_reclaim_cf ||
                        cf >= pages.last_reclaim_cf + 180ull) {
                        pages.last_reclaim_cf = cf;
                        (void)platform::RequestExternalDmReclaim(
                            std::max<size_t>(192ull << 20, full_need_bytes + (64ull << 20)),
                            std::max<size_t>(csz, 16ull << 20));
                    }
                } else if (++pages.allocation_failures <= 8u) {
                    platform::Log("bump_buf: sparse chunk[%u/%u] failed bytes=%zu serial=%llu "
                                  "resident=%zu pending=%zu splits=%u",
                                  c, num_chunks_, csz, static_cast<unsigned long long>(cf),
                                  CommittedBytes(), pages.pending_bytes, pages.split_chunks);
                }
                break;
            }
            if (fresh) newly_bound_bytes += csz;
        }
        if (ok) break;
    }

    if (ok && bind_cnt && newly_bound_bytes > 0u &&
        (gpu_only_ || newly_bound_bytes >= (32ull << 20))) {
        uint64_t dm_free = 0;
        uint64_t dm_largest = 0;
        if (QueryLiveDmFree(dm_free, dm_largest)) {
            const bool low_free = (dm_free < (224ull << 20));
            bool low_largest = false;
            if (gpu_only_) {
                // gpu_only_ (mesh_arena_) uses 4 MiB split-capable chunks. Rolling back a small
                // chunk when dm_largest was ALREADY < 16 MiB (fragmented DM with ample dm_free)
                // cannot create a 16 MiB block and drops 100% of mesh/foliage draws.
                // Protect RADV with a hard 4 MiB critical contiguous floor, and only roll back
                // on < 16 MiB if this >= 16 MiB commit itself collapsed the last >= 16 MiB hole
                // while dm_free is tight (< 384 MiB).
                const bool collapsed_16m =
                    have_dm_before && dm_largest_before >= (16ull << 20) &&
                    dm_largest < (16ull << 20) &&
                    newly_bound_bytes >= (16ull << 20) &&
                    dm_free < (384ull << 20);
                low_largest = (dm_largest < (4ull << 20)) || collapsed_16m;
            } else {
                low_largest = (dm_largest < (16ull << 20));
            }
            // After a successful split-capable allocation the packer already
            // monitors fragmentation. Waiting for a larger hole here can stall
            // a bind for 600 ms and consume the retry for a real failure.
            if (low_free || low_largest) {
                if (++pages.allocation_failures <= 8u) {
                    platform::Log("bump_buf: radv_reserve rollback need=%zu free_mib=%llu largest_mib=%llu "
                                  "before_largest_mib=%llu gpu_only=%u serial=%llu",
                                  newly_bound_bytes,
                                  static_cast<unsigned long long>(dm_free >> 20),
                                  static_cast<unsigned long long>(dm_largest >> 20),
                                  static_cast<unsigned long long>(have_dm_before ? (dm_largest_before >> 20) : 0ull),
                                  gpu_only_ ? 1u : 0u,
                                  static_cast<unsigned long long>(cf));
                }
                rollback_fresh();
            }
        }
    }

    // Never bind part of a requested range. A retry sees the old resident set.
    if (ok && bind_cnt) {
        VkSparseBufferMemoryBindInfo buf_bind{};
        buf_bind.buffer = buffer_;
        buf_bind.bindCount = bind_cnt;
        buf_bind.pBinds = pages.binds;

        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.bufferBindCount = 1u;
        bsi.pBufferBinds = &buf_bind;

#ifndef MARIACHII_PUBLIC_BUILD
        const auto bind_start = platform::NowNs();
#endif
        ctx_->LockQueue();
#ifdef MARIACHII_HOST_BUILD
        ctx_->ResetFence(sparse_bind_fence_);
        const VkResult bres =
            ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sparse_bind_fence_);
        if (bres == VK_SUCCESS) {
            platform::ScopedStallNote note(platform::StallWaitKind::VkFenceWait, 0x53504152ull);
            ctx_->WaitFence(sparse_bind_fence_, "ubo_sparse_bind");
        }
#else
        // PS5 RADV advertises has_sparse_cpu_binds=true and maps direct memory synchronously
        // inside vkQueueBindSparse when wait_count==0. Passing a fence would force an empty
        // cs_submit tagged with the prior graphics frame's sequence, stalling CPU 20-33 ms.
        const VkResult bres =
            ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, VK_NULL_HANDLE);
#endif
        ctx_->UnlockQueue();

#ifndef MARIACHII_PUBLIC_BUILD
        const auto elapsed = platform::NowNs() - bind_start;
        pages.bind_ns += elapsed;
        pages.longest_bind_ns = std::max(pages.longest_bind_ns, elapsed);
        ++pages.submissions;
        if (bres != VK_SUCCESS) ++pages.queue_errors;
#endif
        // The CPU-bind driver changes mappings in order. After an error the
        // prefix may refer to these handles. Keep them charged but hidden
        // until a full rebind, a fenced trim or destruction of the buffer.
        bound_bytes_.fetch_add(newly_bound_bytes, std::memory_order_relaxed);
        platform::MemoryAccount::AddPoolBytes(
            platform::MemPool::GpuSparseChunks, static_cast<int64_t>(newly_bound_bytes));
        if (bres == VK_SUCCESS) {
            for (uint32_t i = 0; i < chunk_count; ++i) {
                const uint32_t c = pages.indices[i];
                if (pages.fresh[i] && pages.nodes[pages.active[c]].next) ++pages.split_chunks;
                chunk_last_frame_[c].store(cf, std::memory_order_relaxed);
                chunk_last_touch_ms_[c].store(now_ms, std::memory_order_relaxed);
                chunk_resident_[c].store(1u, std::memory_order_release);
            }
        } else {
            ok = false;
        }
    } else if (!ok) {
        for (uint32_t i = 0; i < chunk_count; ++i) {
            if (pages.fresh[i]) pages.Release(*ctx_, pages.active[pages.indices[i]]);
        }
    }

    pthread_mutex_unlock(&sparse_mtx_);
    return ok;
}

size_t DeviceBumpBuffer::ReapCompletedChunksLocked(bool wait) {
    auto& pages = *sparse_;
    if (!pages.pending_count) return 0;
    if (wait) {
        ctx_->WaitFence(sparse_unbind_fence_, "ubo_sparse_unbind");
    } else {
        const VkResult st = ctx_->GetFenceStatus(ctx_->device, sparse_unbind_fence_);
        if (st == VK_NOT_READY) return 0;
        if (st != VK_SUCCESS) VkContext::StopOnGpuError("GetFenceStatus(sparse_unbind)", st);
    }
    for (uint32_t i = 0; i < pages.pending_count; ++i)
        pages.Release(*ctx_, pages.pending[i]);
    const size_t bytes = pages.pending_bytes;
    bound_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    platform::MemoryAccount::AddPoolBytes(platform::MemPool::GpuSparseChunks, -static_cast<int64_t>(bytes));
    pages.pending_count = 0;
    pages.pending_bytes = 0;
    deferred_free_pending_.store(false, std::memory_order_release);
    return bytes;
}

size_t DeviceBumpBuffer::ReapCompletedChunks() {
    if (!is_sparse_ || !deferred_free_pending_.load(std::memory_order_acquire)) return 0;
    pthread_mutex_lock(&sparse_mtx_);
    const size_t freed = ReapCompletedChunksLocked(false);
    pthread_mutex_unlock(&sparse_mtx_);
    return freed;
}

size_t DeviceBumpBuffer::TrimIdleChunks(uint64_t completed_submit, uint64_t idle_timeout_ms,
                                        uint32_t min_reclaim_chunk,
                                        CanReclaimChunkFn can_reclaim, void* user) {
    if (!is_sparse_ || !ctx_ || !ctx_->device || num_chunks_ <= min_reclaim_chunk) return 0u;
    const uint64_t now_ms = platform::StallWatchdog::CoarseNowMs();
    const uint64_t current = cur_frame_.load(std::memory_order_relaxed);
    uint64_t eff_idle_ms = idle_timeout_ms;
    uint64_t dm_free_bytes = 0;
    const size_t resident_bytes = bound_bytes_.load(std::memory_order_relaxed);
    if (idle_timeout_ms > 0ull && platform::GetCachedDmStats(&dm_free_bytes) &&
        dm_free_bytes < (1408ull << 20)) {
        const uint64_t cap_ms = gpu_only_
                                    ? ((dm_free_bytes < (320ull << 20)) ? 500ull : 1500ull)
                                    : ((dm_free_bytes < (1024ull << 20) || resident_bytes > (64ull << 20))
                                           ? 100ull
                                           : 250ull);
        if (cap_ms < eff_idle_ms) eff_idle_ms = cap_ms;
    }
    pthread_mutex_lock(&sparse_mtx_);
    const size_t freed_now = ReapCompletedChunksLocked(false);
    auto& pages = *sparse_;
    if (can_reclaim != nullptr) {
        pages.safe_auto_trim = false;
    } else if (completed_submit != UINT64_MAX) {
        pages.safe_auto_trim = true;
        pages.last_completed_submit = completed_submit;
        pages.last_min_reclaim_chunk = min_reclaim_chunk;
    }
    if (pages.pending_count) {
        pthread_mutex_unlock(&sparse_mtx_);
        return freed_now;
    }
    auto& unbinds = pages.binds;
    uint32_t unbind_cnt = 0u;
    size_t reclaimed_bytes = 0u;

    for (uint32_t c = min_reclaim_chunk; c < num_chunks_; ++c) {
        if (!pages.active[c]) continue;
        const uint64_t lf = chunk_last_frame_[c].load(std::memory_order_relaxed);
        const uint64_t lt = chunk_last_touch_ms_[c].load(std::memory_order_relaxed);
        if (completed_submit != UINT64_MAX &&
            (lf > completed_submit || current < lf || current - lf < 3u)) continue;
        if (lt != 0ull && (now_ms < lt || now_ms - lt < eff_idle_ms)) continue;
        const size_t coff = static_cast<size_t>(c) << kSparseChunkShift;
        const size_t csz = ChunkBytes(c);
        if (can_reclaim != nullptr && !can_reclaim(coff, csz, user)) continue;

        chunk_resident_[c].store(0u, std::memory_order_release);
        VkSparseMemoryBind& b = unbinds[unbind_cnt];
        b.resourceOffset = coff;
        b.size = csz;
        b.memory = VK_NULL_HANDLE;
        b.memoryOffset = 0;
        b.flags = 0;
        pages.indices[unbind_cnt] = static_cast<uint16_t>(c);
        ++unbind_cnt;
        reclaimed_bytes += csz;
    }

    if (unbind_cnt > 0u) {
        VkSparseBufferMemoryBindInfo buf_bind{};
        buf_bind.buffer = buffer_;
        buf_bind.bindCount = unbind_cnt;
        buf_bind.pBinds = unbinds;

        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.bufferBindCount = 1u;
        bsi.pBufferBinds = &buf_bind;

        ctx_->LockQueue();
        ctx_->ResetFence(sparse_unbind_fence_);
        const VkResult bres =
            ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sparse_unbind_fence_);
        ctx_->UnlockQueue();

        if (bres != VK_SUCCESS) {
#ifndef MARIACHII_PUBLIC_BUILD
            ++pages.queue_errors;
#endif
            // Retain the handles. Some bytes may already point at the
            // driver's zero page. Require a full rebind before reuse.
            pthread_mutex_unlock(&sparse_mtx_);
            return freed_now;
        }
        for (uint32_t i = 0; i < unbind_cnt; ++i) {
            const size_t c = pages.indices[i];
            pages.pending[i] = pages.active[c];
            pages.active[c] = 0;
        }
        pages.pending_count = unbind_cnt;
        pages.pending_bytes = reclaimed_bytes;
        deferred_free_pending_.store(true, std::memory_order_release);
    }

    pthread_mutex_unlock(&sparse_mtx_);
    return freed_now;
}

void DeviceBumpBuffer::LogOverflow(size_t aligned, size_t size, size_t cap, bool is_atomic) const {
    if (quiet_full_) return;
    if (is_atomic) {
        static std::atomic<uint32_t> s_ovf_logs{0};
        if (s_ovf_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
            platform::Log("bump_buf: FULL(atomic) aligned=%zu size=%zu cap=%zu total=%zu",
                          aligned, size, cap, size_);
        }
    } else {
        static uint32_t s_ovf_logs = 0;
        if (s_ovf_logs < 8u) {
            ++s_ovf_logs;
            platform::Log("bump_buf: FULL aligned=%zu size=%zu cap=%zu total=%zu",
                          aligned, size, cap, size_);
        }
    }
}

void DeviceBumpBuffer::FlushSlot(uint32_t slot) {
    const auto& s = slots_[slot % kMaxSlots];
    const size_t lo = s.base;
    const size_t hi = s.offset.load(std::memory_order_relaxed);
    if (hi <= lo || lo >= size_) return;
    const size_t clamped_hi = (hi <= size_) ? hi : size_;
#ifndef MARIACHII_HOST_BUILD
    FlushCpuRange(lo, clamped_hi - lo);
#else
    if (!is_sparse_ && !coherent_ && ctx_ && memory_) {
        FlushCpuRange(lo, clamped_hi - lo);
    }
#endif
}

void DeviceBumpBuffer::FlushWritten() {
#ifndef MARIACHII_HOST_BUILD
    bool flushed = false;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        const size_t lo = slots_[i].base;
        const size_t hi = slots_[i].offset.load(std::memory_order_relaxed);
        if (hi > lo && lo < size_) {
            const size_t clamped_hi = (hi <= size_) ? hi : size_;
            FlushCpuRangeNoFence(lo, clamped_hi - lo);
            flushed = true;
        }
    }
    if (flushed) FlushCpuFence();
#else
    bool any_written = false;
    for (uint32_t i = 0; i < kMaxSlots; ++i) {
        if (slots_[i].offset.load(std::memory_order_relaxed) > slots_[i].base) {
            any_written = true;
            break;
        }
    }
    if (!is_sparse_ && !coherent_ && any_written && ctx_ && memory_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        ctx_->FlushMappedMemoryRanges(ctx_->device, 1, &range);
    }
#endif
}

void DeviceBumpBuffer::FlushAll() {
    if (!is_sparse_ && !coherent_ && size_ > 0 && ctx_ && memory_) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        ctx_->FlushMappedMemoryRanges(ctx_->device, 1, &range);
    }
}

void DeviceBumpBuffer::FlushCpuRangeNoFence(size_t offset, size_t bytes) {
    if (bytes == 0u || offset >= size_) return;
    const size_t clamped = (bytes > size_ - offset) ? (size_ - offset) : bytes;
#ifndef MARIACHII_HOST_BUILD
    if (mapped_ != nullptr) {
        if (!is_sparse_) {
            const uintptr_t start = reinterpret_cast<uintptr_t>(mapped_ + offset) & ~uintptr_t{63u};
            const uintptr_t end = reinterpret_cast<uintptr_t>(mapped_ + offset + clamped);
            for (uintptr_t p = start; p < end; p += 64u) {
                _mm_clflushopt(reinterpret_cast<const void*>(p));
            }
        } else {
            const uint32_t c0 = static_cast<uint32_t>(offset >> kSparseChunkShift);
            const uint32_t c1 = static_cast<uint32_t>((offset + clamped - 1u) >> kSparseChunkShift);
            const size_t range_end = offset + clamped;
            for (uint32_t c = c0; c <= c1 && c < num_chunks_; ++c) {
                if (chunk_resident_[c].load(std::memory_order_acquire) == 0u) continue;
                const size_t c_lo = static_cast<size_t>(c) << kSparseChunkShift;
                const size_t c_hi = std::min(c_lo + kSparseChunkBytes, size_);
                const size_t lo = (offset > c_lo) ? offset : c_lo;
                const size_t hi = (range_end < c_hi) ? range_end : c_hi;
                if (hi <= lo) continue;
                const uintptr_t start = reinterpret_cast<uintptr_t>(mapped_ + lo) & ~uintptr_t{63u};
                const uintptr_t end = reinterpret_cast<uintptr_t>(mapped_ + hi);
                for (uintptr_t p = start; p < end; p += 64u) {
                    _mm_clflushopt(reinterpret_cast<const void*>(p));
                }
            }
        }
    }
#else
    FlushCpuRange(offset, clamped);
#endif
}

void DeviceBumpBuffer::FlushCpuFence() {
#ifndef MARIACHII_HOST_BUILD
    if (mapped_ != nullptr) {
        _mm_mfence();
    }
#endif
}

void DeviceBumpBuffer::FlushCpuRange(size_t offset, size_t bytes) {
    if (bytes == 0u || offset >= size_) return;
    const size_t clamped = (bytes > size_ - offset) ? (size_ - offset) : bytes;
#ifndef MARIACHII_HOST_BUILD
    if (mapped_ != nullptr) {
        FlushCpuRangeNoFence(offset, clamped);
        _mm_mfence();
    }
#else
    if (!is_sparse_ && !coherent_ && ctx_ && memory_ && ctx_->FlushMappedMemoryRanges != nullptr) {
        const VkDeviceSize align = (ctx_->props.limits.nonCoherentAtomSize > 0ull)
                                       ? ctx_->props.limits.nonCoherentAtomSize
                                       : 64ull;
        const VkDeviceSize off_a = (static_cast<VkDeviceSize>(offset) / align) * align;
        const VkDeviceSize end_raw = static_cast<VkDeviceSize>(offset + clamped);
        const VkDeviceSize end_a = ((end_raw + align - 1ull) / align) * align;
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = off_a;
        range.size = (end_a >= size_) ? VK_WHOLE_SIZE : (end_a - off_a);
        ctx_->FlushMappedMemoryRanges(ctx_->device, 1, &range);
    }
#endif
}

void DeviceBumpBuffer::InvalidateCpuRange(size_t offset, size_t bytes) {
    if (bytes == 0u || offset >= size_) return;
    const size_t clamped = (bytes > size_ - offset) ? (size_ - offset) : bytes;
#ifndef MARIACHII_HOST_BUILD
    if (mapped_ != nullptr) {
        FlushCpuRangeNoFence(offset, clamped);
        _mm_mfence();
    }
#else
    if (!is_sparse_ && !coherent_ && ctx_ && memory_ && ctx_->InvalidateMappedMemoryRanges != nullptr) {
        const VkDeviceSize align = (ctx_->props.limits.nonCoherentAtomSize > 0ull)
                                       ? ctx_->props.limits.nonCoherentAtomSize
                                       : 64ull;
        const VkDeviceSize off_a = (static_cast<VkDeviceSize>(offset) / align) * align;
        const VkDeviceSize end_raw = static_cast<VkDeviceSize>(offset + clamped);
        const VkDeviceSize end_a = ((end_raw + align - 1ull) / align) * align;
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory_;
        range.offset = off_a;
        range.size = (end_a >= size_) ? VK_WHOLE_SIZE : (end_a - off_a);
        ctx_->InvalidateMappedMemoryRanges(ctx_->device, 1, &range);
    }
#endif
}

} // namespace mariachii::gpu

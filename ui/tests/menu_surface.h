// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/ui_renderer.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <png.h>
#include <string>

namespace mariachii::ui::test {
inline void Require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "menu test failed: %s\n", what);
        std::exit(1);
    }
}

struct Surface {
    gpu::VkContext vk;
    gpu::DeviceBumpBuffer readback;
    VkImage image{};
    VkImageView target{};
    VkDeviceMemory mem{};
    VkCommandPool pool{};
    VkCommandBuffer cb{};
    uint32_t frame = 0;
    std::string output;

    explicit Surface(const char* dir, bool full_size = false) : output(dir ? dir : "") {
        Require(vk.Init(false), "Vulkan context");
        auto& size = vk.swapchain_extent;
        size = output.empty() && !full_size ? VkExtent2D{768, 432} : VkExtent2D{1920, 1080};
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = vk.swapchain_format;
        ci.extent = {size.width, size.height, 1};
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.mipLevels = ci.arrayLayers = 1;
        ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Require(!vk.CreateImage(vk.device, &ci, nullptr, &image), "create target");
        VkMemoryRequirements req{};
        vk.GetImageMemoryRequirements(vk.device, image, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vk.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Require(!vk.AllocateMemory(vk.device, &ai, nullptr, &mem) &&
                    !vk.BindImageMemory(vk.device, image, mem, 0),
                "target memory");
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = ci.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        Require(!vk.CreateImageView(vk.device, &vi, nullptr, &target), "target view");
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex = vk.graphics_queue_family;
        Require(!vk.CreateCommandPool(vk.device, &pi, nullptr, &pool), "pool");
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;
        Require(!vk.AllocateCommandBuffers(vk.device, &alloc, &cb), "buffer");
        Require(readback.Init(&vk, size.width * size.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT) &&
                    readback.IsCoherent(),
                "mapped readback");
    }

    ~Surface() {
        readback.Shutdown();
        vk.DestroyCommandPool(vk.device, pool, nullptr);
        vk.DestroyImageView(vk.device, target, nullptr);
        vk.DestroyImage(vk.device, image, nullptr);
        vk.FreeMemory(vk.device, mem, nullptr);
        vk.Shutdown();
    }

    // `over` paints on the guest picture in a pass that loads and blends, as the recorder runs
    // the in-game overlay after its swapchain blit.
    using Paint = std::function<void(VkCommandBuffer, VkImageView, uint32_t, uint32_t, uint32_t)>;
    void Submit(ui::UiRenderer& ren, VkBuffer guest = VK_NULL_HANDLE, const Paint& over = {}) {
        const auto size = vk.swapchain_extent;
        vk.ResetCommandPool(vk.device, pool, 0);
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        Require(!vk.BeginCommandBuffer(cb, &begin), "begin");
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {size.width, size.height, 1};
        VkPipelineStageFlags stage = guest ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                           : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        b.dstAccessMask = guest ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.newLayout = guest ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stage, 0, 0, nullptr, 0, nullptr, 1, &b);
        if (guest) vk.CmdCopyBufferToImage(cb, guest, image, b.newLayout, 1, &copy);
        else ren.RecordMenu(cb, target, frame++ % ui::UiRenderer::kFrameSlots);
        if (guest && over) {
            b.srcAccessMask = b.dstAccessMask;
            b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            b.oldLayout = b.newLayout;
            b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            vk.CmdPipelineBarrier(cb, stage, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  0, 0, nullptr, 0, nullptr, 1, &b);
            stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            over(cb, target, size.width, size.height, frame++ % ui::UiRenderer::kFrameSlots);
        }
        b.srcAccessMask = b.dstAccessMask;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = b.newLayout;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vk.CmdPipelineBarrier(cb, stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &b);
        vk.CmdCopyImageToBuffer(cb, image, b.newLayout, readback.Handle(), 1, &copy);
        VkMemoryBarrier host{};
        host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0,
                              nullptr, 0, nullptr);
        Require(!vk.EndCommandBuffer(cb), "end");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        Require(!vk.QueueSubmit(vk.graphics_queue, 1, &si, VK_NULL_HANDLE) && !vk.DeviceWaitIdle(vk.device),
                "submit");
    }

    uint64_t Draw(ui::UiRenderer& ren, const std::string& name, bool compact_hud = false) {
        Submit(ren);
        const auto size = vk.swapchain_extent;
        auto* data = readback.MappedBase();
        uint64_t hash = 0;
        size_t bright = 0, dark = 0;
        const size_t pixels = size.width * size.height;
        for (size_t i = 0; i < pixels; ++i) {
            const int y = data[4 * i] + data[4 * i + 1] + data[4 * i + 2];
            hash = hash * 1099511628211ULL + y;
            bright += y > 440;
            dark += y < 275;
        }
        const size_t min_bright = compact_hud ? 12u : pixels / 1400;
        Require(bright > min_bright && dark > pixels / 1800, name.c_str());
        Save(name);
        return hash;
    }

    // Write the last submitted frame to the output folder, when there is one.
    void Save(const std::string& name) {
        if (output.empty()) return;
        png_image png{};
        png.version = PNG_IMAGE_VERSION;
        png.width = vk.swapchain_extent.width;
        png.height = vk.swapchain_extent.height;
        png.format = PNG_FORMAT_BGRA;
        Require(png_image_write_to_file(&png, (output + "/" + name + ".png").c_str(), 0, readback.MappedBase(), 0,
                                        nullptr) != 0,
                "write screenshot");
    }
};
} // namespace mariachii::ui::test

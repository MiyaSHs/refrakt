// SPDX-License-Identifier: MIT-0
// Shared scaffolding for the fx GPU tests (REFRAKT_GPU_TESTS=1): a Vulkan device
// with a graphics+compute queue, an RGBA16F working image with centre-texel
// readback, and a FrameContext builder that runs one "present" per call.
#pragma once

#include <refrakt/dispatch.h>
#include <refrakt/frame.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include "refrakt_fx/fx_effect.h"

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace fxgpu {

inline const VkClearColorValue kClear = {{0.1f, 0.2f, 0.3f, 1.0f}};

inline float halfToFloat(uint16_t h) {
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 1024u), int(e) - 25);
  return s ? -v : v;
}

struct Gpu {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  refrakt::DeviceDispatch vk{};

  bool init() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto pd : pds) {
      uint32_t qn = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
      std::vector<VkQueueFamilyProperties> qs(qn);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
      for (uint32_t i = 0; i < qn; ++i)
        if ((qs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
          phys = pd;
          family = i;
          break;
        }
      VkPhysicalDeviceProperties pp;
      vkGetPhysicalDeviceProperties(pd, &pp);
      if (phys && pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
    }
    if (!phys) return false;
    VkPhysicalDeviceFeatures feats;
    vkGetPhysicalDeviceFeatures(phys, &feats);
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
    vkGetDeviceQueue(dev, family, 0, &queue);
    if (!refrakt::loadDeviceDispatch(vk, inst, vkGetInstanceProcAddr, dev, vkGetDeviceProcAddr)) return false;
    refrakt::fx::setDeviceProcAddr(vkGetDeviceProcAddr);
    refrakt::fx::setPhysicalDeviceMemoryProperties(vkGetPhysicalDeviceMemoryProperties);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    vkCreateCommandPool(dev, &cpi, nullptr, &cmdPool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmdPool;
    cai.commandBufferCount = 1;
    vkAllocateCommandBuffers(dev, &cai, &cmd);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);
    return true;
  }

  uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return 0;
  }
};

// Working image (RGBA16F) + a host-visible buffer for the centre texel.
struct Target {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkBuffer rb = VK_NULL_HANDLE;
  VkDeviceMemory rbMem = VK_NULL_HANDLE;
  VkExtent2D ext{};
  bool fresh = true;

  bool create(Gpu& g, VkExtent2D e) {
    ext = e;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ci.extent = {e.width, e.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(g.dev, &ci, nullptr, &image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g.dev, image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = g.memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(g.dev, &ai, nullptr, &mem) != VK_SUCCESS) return false;
    vkBindImageMemory(g.dev, image, mem, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.dev, &vi, nullptr, &view) != VK_SUCCESS) return false;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = 8;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(g.dev, &bci, nullptr, &rb) != VK_SUCCESS) return false;
    vkGetBufferMemoryRequirements(g.dev, rb, &req);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = g.memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(g.dev, &ai, nullptr, &rbMem) != VK_SUCCESS) return false;
    vkBindBufferMemory(g.dev, rb, rbMem, 0);
    return true;
  }
  void centre(Gpu& g, float out[3]) {
    void* p = nullptr;
    vkMapMemory(g.dev, rbMem, 0, 8, 0, &p);
    uint16_t h[4];
    std::memcpy(h, p, 8);
    vkUnmapMemory(g.dev, rbMem);
    for (int i = 0; i < 3; ++i) out[i] = halfToFloat(h[i]);
  }
  void destroy(Gpu& g) {
    vkDestroyBuffer(g.dev, rb, nullptr);
    vkFreeMemory(g.dev, rbMem, nullptr);
    vkDestroyImageView(g.dev, view, nullptr);
    vkDestroyImage(g.dev, image, nullptr);
    vkFreeMemory(g.dev, mem, nullptr);
  }
};

struct Frames {
  Gpu& g;
  refrakt::ResourcePool& pool;
  refrakt::ShaderCache& shaders;
  refrakt::ProviderSet& providers;
  bool graphicsQueue = true;
  uint64_t index = 0;

  refrakt::FrameContext ctx(Target& t) {
    refrakt::FrameContext c;
    c.device = g.dev;
    c.phys = g.phys;
    c.vk = &g.vk;
    c.cmd = g.cmd;
    c.queueFamily = g.family;
    c.graphicsQueue = graphicsQueue;
    c.frameIndex = index;
    c.timeSeconds = double(index) / 60.0;
    c.deltaSeconds = 1.0 / 60.0;
    c.color = {t.image, t.view, VK_FORMAT_R16G16B16A16_SFLOAT, t.ext, VK_IMAGE_LAYOUT_GENERAL};
    c.providers = &providers;
    c.pool = &pool;
    c.shaders = &shaders;
    c.framesInFlight = 2;
    return c;
  }

  // One "present": clear the frame to kClear, run `body`, read the centre texel back.
  template <class F>
  bool frame(Target& t, F&& body) {
    vkResetCommandBuffer(g.cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(g.cmd, &bi);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = t.fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    t.fresh = false;
    vkCmdClearColorImage(g.cmd, t.image, VK_IMAGE_LAYOUT_GENERAL, &kClear, 1, &b.subresourceRange);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    refrakt::FrameContext c = ctx(t);
    body(c);
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageOffset = {int32_t(t.ext.width / 2), int32_t(t.ext.height / 2), 0};
    r.imageExtent = {1, 1, 1};
    vkCmdCopyImageToBuffer(g.cmd, t.image, VK_IMAGE_LAYOUT_GENERAL, t.rb, 1, &r);
    vkEndCommandBuffer(g.cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g.cmd;
    if (vkQueueSubmit(g.queue, 1, &si, g.fence) != VK_SUCCESS) return false;
    vkWaitForFences(g.dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(g.dev, 1, &g.fence);
    ++index;
    return true;
  }
};

inline bool contains(const std::vector<std::string>& v, const std::string& s) {
  for (const auto& x : v)
    if (x.find(s) != std::string::npos) return true;
  return false;
}

inline bool near3(const float a[3], const float b[3], float tol) {
  for (int i = 0; i < 3; ++i)
    if (!(std::fabs(a[i] - b[i]) <= tol)) return false;
  return true;
}

}  // namespace fxgpu

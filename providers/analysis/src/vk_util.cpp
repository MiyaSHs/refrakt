// SPDX-License-Identifier: MIT-0
#include "vk_util.h"

#include <refrakt_analysis/analysis.h>
#include <refrakt/resources.h>  // ShaderCache::vkCache (shared on-disk pipeline cache)

#include <dlfcn.h>

#include <cstdarg>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>

namespace refrakt::analysis {

void alog(const char* fmt, ...) {
  std::fprintf(stderr, "[refrakt/analysis] ");
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
}

namespace {
std::mutex g_mutex;
std::map<VkDevice, std::unique_ptr<Vk>> g_devices;

bool fill(Vk& vk, VkDevice dev, PFN_vkGetDeviceProcAddr gdpa) {
  vk.dev = dev;
  bool ok = true;
#define X(n)                                                                  \
  vk.n = reinterpret_cast<PFN_vk##n>(gdpa(dev, "vk" #n));                     \
  if (!vk.n) { alog("missing vk" #n); ok = false; }
  REFRAKT_ANALYSIS_VK_FNS(X)
#undef X
  return ok;
}

uint32_t findMemType(const Vk& vk, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback) {
  for (VkMemoryPropertyFlags f : {want, fallback})
    for (uint32_t i = 0; i < vk.mem.memoryTypeCount; ++i)
      if ((bits & (1u << i)) && (vk.mem.memoryTypes[i].propertyFlags & f) == f) return i;
  return UINT32_MAX;
}
}  // namespace

void setDeviceLoader(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const VkPhysicalDeviceMemoryProperties& mp) {
  auto vk = std::make_unique<Vk>();
  vk->mem = mp;
  if (!fill(*vk, device, gdpa)) return;
  std::lock_guard lk(g_mutex);
  g_devices[device] = std::move(vk);
}

void forgetDevice(VkDevice device) {
  std::lock_guard lk(g_mutex);
  g_devices.erase(device);
}

const Vk* vkFor(const FrameContext& ctx) {
  std::lock_guard lk(g_mutex);
  auto it = g_devices.find(ctx.device);
  if (it != g_devices.end()) {
    it->second->cache = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
    return it->second.get();
  }
  // Fallback: an already loaded Vulkan loader.
  void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) return nullptr;
  auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(lib, "vkGetDeviceProcAddr"));
  auto gpmp = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
      dlsym(lib, "vkGetPhysicalDeviceMemoryProperties"));
  if (!gdpa || !gpmp || ctx.phys == VK_NULL_HANDLE) return nullptr;
  auto vk = std::make_unique<Vk>();
  gpmp(ctx.phys, &vk->mem);
  if (!fill(*vk, ctx.device, gdpa)) return nullptr;
  vk->cache = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
  alog("using libvulkan fallback loader (layer did not call setDeviceLoader)");
  return (g_devices[ctx.device] = std::move(vk)).get();
}

bool createImage(const Vk& vk, VkExtent2D e, VkFormat f, uint32_t mips, VkImageUsageFlags usage, Image& out) {
  out = {};
  out.format = f; out.extent = e; out.mipLevels = mips;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = f;
  ci.extent = {e.width, e.height, 1};
  ci.mipLevels = mips;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (vk.CreateImage(vk.dev, &ci, nullptr, &out.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vk.GetImageMemoryRequirements(vk.dev, out.image, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = findMemType(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  if (ai.memoryTypeIndex == UINT32_MAX || vk.AllocateMemory(vk.dev, &ai, nullptr, &out.memory) != VK_SUCCESS ||
      vk.BindImageMemory(vk.dev, out.image, out.memory, 0) != VK_SUCCESS) {
    destroyImage(vk, out);
    return false;
  }
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = out.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = f;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
  if (vk.CreateImageView(vk.dev, &vi, nullptr, &out.full) != VK_SUCCESS) { destroyImage(vk, out); return false; }
  if (mips > 1) {
    for (uint32_t m = 0; m < mips; ++m) {
      vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
      VkImageView v = VK_NULL_HANDLE;
      if (vk.CreateImageView(vk.dev, &vi, nullptr, &v) != VK_SUCCESS) { destroyImage(vk, out); return false; }
      out.mips.push_back(v);
    }
  }
  return true;
}

void destroyImage(const Vk& vk, Image& img) {
  for (auto v : img.mips) vk.DestroyImageView(vk.dev, v, nullptr);
  if (img.full) vk.DestroyImageView(vk.dev, img.full, nullptr);
  if (img.image) vk.DestroyImage(vk.dev, img.image, nullptr);
  if (img.memory) vk.FreeMemory(vk.dev, img.memory, nullptr);
  img = {};
}

bool createBuffer(const Vk& vk, VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buffer& out) {
  out = {};
  out.size = size;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vk.CreateBuffer(vk.dev, &ci, nullptr, &out.buffer) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vk.GetBufferMemoryRequirements(vk.dev, out.buffer, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex =
      host ? findMemType(vk, req.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
           : findMemType(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  if (ai.memoryTypeIndex == UINT32_MAX || vk.AllocateMemory(vk.dev, &ai, nullptr, &out.memory) != VK_SUCCESS ||
      vk.BindBufferMemory(vk.dev, out.buffer, out.memory, 0) != VK_SUCCESS) {
    destroyBuffer(vk, out);
    return false;
  }
  if (host) {
    out.coherent = vk.mem.memoryTypes[ai.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk.MapMemory(vk.dev, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
      destroyBuffer(vk, out);
      return false;
    }
  }
  return true;
}

void destroyBuffer(const Vk& vk, Buffer& b) {
  if (b.mapped) vk.UnmapMemory(vk.dev, b.memory);
  if (b.buffer) vk.DestroyBuffer(vk.dev, b.buffer, nullptr);
  if (b.memory) vk.FreeMemory(vk.dev, b.memory, nullptr);
  b = {};
}

VkSampler createLinearClampSampler(const Vk& vk) {
  VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  ci.magFilter = ci.minFilter = VK_FILTER_LINEAR;
  ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  ci.addressModeU = ci.addressModeV = ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  ci.maxLod = VK_LOD_CLAMP_NONE;
  VkSampler s = VK_NULL_HANDLE;
  if (vk.CreateSampler(vk.dev, &ci, nullptr, &s) != VK_SUCCESS) return VK_NULL_HANDLE;
  return s;
}

bool createPipeline(const Vk& vk, const uint32_t* spirv, size_t bytes, const std::vector<VkDescriptorType>& types,
                    uint32_t pushBytes, Pipeline& out) {
  out = {};
  std::vector<VkDescriptorSetLayoutBinding> b(types.size());
  for (uint32_t i = 0; i < types.size(); ++i)
    b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = static_cast<uint32_t>(b.size());
  dl.pBindings = b.data();
  if (vk.CreateDescriptorSetLayout(vk.dev, &dl, nullptr, &out.setLayout) != VK_SUCCESS) return false;
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &out.setLayout;
  pl.pushConstantRangeCount = pushBytes ? 1 : 0;
  pl.pPushConstantRanges = &pr;
  if (vk.CreatePipelineLayout(vk.dev, &pl, nullptr, &out.layout) != VK_SUCCESS) { destroyPipeline(vk, out); return false; }
  VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sm.codeSize = bytes;
  sm.pCode = spirv;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (vk.CreateShaderModule(vk.dev, &sm, nullptr, &mod) != VK_SUCCESS) { destroyPipeline(vk, out); return false; }
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp.stage.module = mod;
  cp.stage.pName = "main";
  cp.layout = out.layout;
  VkResult r = vk.CreateComputePipelines(vk.dev, vk.cache, 1, &cp, nullptr, &out.pipeline);
  vk.DestroyShaderModule(vk.dev, mod, nullptr);
  if (r != VK_SUCCESS) { destroyPipeline(vk, out); return false; }
  return true;
}

void destroyPipeline(const Vk& vk, Pipeline& p) {
  if (p.pipeline) vk.DestroyPipeline(vk.dev, p.pipeline, nullptr);
  if (p.layout) vk.DestroyPipelineLayout(vk.dev, p.layout, nullptr);
  if (p.setLayout) vk.DestroyDescriptorSetLayout(vk.dev, p.setLayout, nullptr);
  p = {};
}

VkDescriptorPool createPool(const Vk& vk, uint32_t sets, uint32_t samplers, uint32_t storageImages,
                            uint32_t storageBuffers) {
  std::vector<VkDescriptorPoolSize> sizes;
  if (samplers) sizes.push_back({VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, samplers});
  if (storageImages) sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storageImages});
  if (storageBuffers) sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storageBuffers});
  VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  ci.maxSets = sets;
  ci.poolSizeCount = static_cast<uint32_t>(sizes.size());
  ci.pPoolSizes = sizes.data();
  VkDescriptorPool p = VK_NULL_HANDLE;
  if (vk.CreateDescriptorPool(vk.dev, &ci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
  return p;
}

VkDescriptorSet allocSet(const Vk& vk, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &layout;
  VkDescriptorSet s = VK_NULL_HANDLE;
  if (vk.AllocateDescriptorSets(vk.dev, &ai, &s) != VK_SUCCESS) return VK_NULL_HANDLE;
  return s;
}

void DescWriter::sampled(VkDescriptorSet s, uint32_t b, VkSampler smp, VkImageView v) {
  images.push_back({smp, v, VK_IMAGE_LAYOUT_GENERAL});
  pending.push_back({s, b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, true, images.size() - 1});
}
void DescWriter::storageImage(VkDescriptorSet s, uint32_t b, VkImageView v) {
  images.push_back({VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL});
  pending.push_back({s, b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, true, images.size() - 1});
}
void DescWriter::storageBuffer(VkDescriptorSet s, uint32_t b, VkBuffer buf, VkDeviceSize size) {
  buffers.push_back({buf, 0, size});
  pending.push_back({s, b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, false, buffers.size() - 1});
}
void DescWriter::flush(const Vk& vk) {
  writes.clear();
  for (const auto& p : pending) {
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = p.set;
    w.dstBinding = p.binding;
    w.descriptorCount = 1;
    w.descriptorType = p.type;
    if (p.image) w.pImageInfo = &images[p.idx]; else w.pBufferInfo = &buffers[p.idx];
    writes.push_back(w);
  }
  if (!writes.empty()) vk.UpdateDescriptorSets(vk.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
  images.clear(); buffers.clear(); writes.clear(); pending.clear();
}

void barrier(const Vk& vk, VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcAccess,
             VkPipelineStageFlags dst, VkAccessFlags dstAccess) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = srcAccess;
  mb.dstAccessMask = dstAccess;
  vk.CmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void toGeneral(const Vk& vk, VkCommandBuffer cmd, VkImage img, uint32_t mips) {
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  ib.srcAccessMask = 0;
  ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  ib.image = img;
  ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
  vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                        nullptr, 1, &ib);
}

void Graveyard::collect(uint64_t frame, uint64_t delay) {
  for (size_t i = 0; i < items_.size();) {
    if (frame >= items_[i].frame + delay) {
      items_[i].fn();
      items_[i] = std::move(items_.back());
      items_.pop_back();
    } else {
      ++i;
    }
  }
}

void Graveyard::flushAll() {
  for (auto& it : items_) it.fn();
  items_.clear();
}

}  // namespace refrakt::analysis

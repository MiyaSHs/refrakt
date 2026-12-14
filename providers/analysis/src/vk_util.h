// SPDX-License-Identifier: MIT-0
// Minimal self-contained Vulkan helpers for the analysis providers.
#pragma once
#include <refrakt/frame.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace refrakt::analysis {

#define REFRAKT_ANALYSIS_VK_FNS(X)                                                        \
  X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(BindImageMemory)         \
  X(CreateImageView) X(DestroyImageView) X(CreateBuffer) X(DestroyBuffer)                  \
  X(GetBufferMemoryRequirements) X(BindBufferMemory) X(AllocateMemory) X(FreeMemory)       \
  X(MapMemory) X(UnmapMemory) X(CreateSampler) X(DestroySampler) X(CreateShaderModule)     \
  X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout)        \
  X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines)               \
  X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool)                      \
  X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CmdBindPipeline)                     \
  X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CmdPipelineBarrier)        \
  X(CmdFillBuffer) X(CmdClearColorImage) X(InvalidateMappedMemoryRanges)

struct Vk {
  VkDevice dev = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mem{};
  VkPipelineCache cache = VK_NULL_HANDLE;  // core ShaderCache pipeline cache (refreshed by vkFor)
#define X(n) PFN_vk##n n = nullptr;
  REFRAKT_ANALYSIS_VK_FNS(X)
#undef X
};

// Per-device function table (nullptr if it cannot be loaded). Lives until forgetDevice.
const Vk* vkFor(const FrameContext& ctx);

void alog(const char* fmt, ...);

struct Image {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView full = VK_NULL_HANDLE;   // all mips
  std::vector<VkImageView> mips;       // one view per mip (only when mipLevels > 1)
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  uint32_t mipLevels = 1;
};

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  bool coherent = false;
};

bool createImage(const Vk& vk, VkExtent2D e, VkFormat f, uint32_t mips, VkImageUsageFlags usage, Image& out);
void destroyImage(const Vk& vk, Image& img);
bool createBuffer(const Vk& vk, VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible, Buffer& out);
void destroyBuffer(const Vk& vk, Buffer& b);
VkSampler createLinearClampSampler(const Vk& vk);

struct Pipeline {
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
};
// bindings: descriptor types in binding order (binding i = types[i]).
bool createPipeline(const Vk& vk, const uint32_t* spirv, size_t bytes,
                    const std::vector<VkDescriptorType>& types, uint32_t pushBytes, Pipeline& out);
void destroyPipeline(const Vk& vk, Pipeline& p);

VkDescriptorPool createPool(const Vk& vk, uint32_t sets, uint32_t samplers, uint32_t storageImages,
                            uint32_t storageBuffers);
VkDescriptorSet allocSet(const Vk& vk, VkDescriptorPool pool, VkDescriptorSetLayout layout);

// Descriptor writing helpers.
struct DescWriter {
  std::vector<VkDescriptorImageInfo> images;
  std::vector<VkDescriptorBufferInfo> buffers;
  std::vector<VkWriteDescriptorSet> writes;
  struct Pending { VkDescriptorSet set; uint32_t binding; VkDescriptorType type; bool image; size_t idx; };
  std::vector<Pending> pending;
  void sampled(VkDescriptorSet s, uint32_t b, VkSampler smp, VkImageView v);
  void storageImage(VkDescriptorSet s, uint32_t b, VkImageView v);
  void storageBuffer(VkDescriptorSet s, uint32_t b, VkBuffer buf, VkDeviceSize size);
  void flush(const Vk& vk);
};

// Global memory barrier between compute/transfer passes.
void barrier(const Vk& vk, VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcAccess,
             VkPipelineStageFlags dst, VkAccessFlags dstAccess);
inline void computeToCompute(const Vk& vk, VkCommandBuffer cmd) {
  barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
// UNDEFINED -> GENERAL for a freshly created image.
void toGeneral(const Vk& vk, VkCommandBuffer cmd, VkImage img, uint32_t mips);

// Deferred destruction: resources replaced on resize may still be used by frames in flight.
class Graveyard {
 public:
  void add(uint64_t frame, std::function<void()> fn) { items_.push_back({frame, std::move(fn)}); }
  // delay >= the layer's max frames in flight (refrakt::FrameContext::framesInFlight <= 8)
  void collect(uint64_t frame, uint64_t delay = 8);
  void flushAll();
  ~Graveyard() { flushAll(); }
 private:
  struct Item { uint64_t frame; std::function<void()> fn; };
  std::vector<Item> items_;
};

inline uint32_t groupsOf(uint32_t n, uint32_t local) { return (n + local - 1) / local; }

}  // namespace refrakt::analysis

// SPDX-License-Identifier: MIT-0
// Per-device state shared by all motion provider instances of a VkDevice:
// function table (next layer's entry points), memory properties, OF queue.
#pragma once

#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "refrakt/motion/motion_layer.h"

namespace refrakt::motion {

#define REFRAKT_MOTION_DEVICE_FNS(X)                                                        \
  X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory)            \
  X(FreeMemory) X(BindImageMemory) X(CreateImageView) X(DestroyImageView) X(CreateBuffer)   \
  X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory) X(CreateSampler)      \
  X(DestroySampler) X(CreateShaderModule) X(DestroyShaderModule)                            \
  X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreatePipelineLayout)        \
  X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline)                     \
  X(CreateDescriptorPool) X(DestroyDescriptorPool) X(AllocateDescriptorSets)                \
  X(UpdateDescriptorSets) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants)   \
  X(CmdDispatch) X(CmdPipelineBarrier) X(CmdClearColorImage) X(CmdFillBuffer) X(CmdCopyImage) \
  X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers)                      \
  X(FreeCommandBuffers) X(ResetCommandBuffer) X(BeginCommandBuffer) X(EndCommandBuffer)     \
  X(QueueSubmit) X(CreateSemaphore) X(DestroySemaphore) X(GetDeviceQueue)

#define REFRAKT_MOTION_DEVICE_FNS_OPT(X)                                                    \
  X(GetSemaphoreCounterValue) X(WaitSemaphores) X(CreateOpticalFlowSessionNV)               \
  X(DestroyOpticalFlowSessionNV) X(BindOpticalFlowSessionImageNV) X(CmdOpticalFlowExecuteNV) \
  X(CreateQueryPool) X(DestroyQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp)           \
  X(GetQueryPoolResults)

struct Fns {
#define X(n) PFN_vk##n n = nullptr;
  REFRAKT_MOTION_DEVICE_FNS(X)
  REFRAKT_MOTION_DEVICE_FNS_OPT(X)
#undef X
  bool load(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa);  // true if all required found
  // Not a function: core ShaderCache pipeline cache (set by MotionProvider::init).
  VkPipelineCache pipelineCache = VK_NULL_HANDLE;
};

// A recorded optical-flow job waiting for the frame submission.
struct OfJob {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkSemaphore waitMain = VK_NULL_HANDLE;  // signalled by the frame (or pre) submit
  uint64_t waitValue = 0;
  VkSemaphore signalOf = VK_NULL_HANDLE;
  uint64_t signalValue = 0;
};

// What one provider instance wants from the frame submission.
struct ProviderSync {
  // main submit: wait (OF results consumed by this frame's cmd, late mode)
  VkSemaphore waitSem = VK_NULL_HANDLE;
  uint64_t waitValue = 0;
  // main submit: signal (this frame's luma written, late mode)
  VkSemaphore signalSem = VK_NULL_HANDLE;
  uint64_t signalValue = 0;
  // same-frame split: luma prologue, submitted in the pre part
  VkCommandBuffer preCmd = VK_NULL_HANDLE;
  VkSemaphore preWaitSem = VK_NULL_HANDLE;
  uint64_t preWaitValue = 0;
  VkSemaphore preSignalSem = VK_NULL_HANDLE;
  uint64_t preSignalValue = 0;
  bool sameFrameJob = false;  // job is submitted by afterPreSubmit, main waits on it
  bool preSubmitted = false;  // set by afterPreSubmit(true)

  bool recorded = false;   // record() ran since the last afterSubmit
  bool collected = false;  // set by collectSubmitSync
  bool submitted = false;  // set by afterSubmit(true)
  bool hasJob = false;     // recorded, not yet submitted
  bool jobOk = false;      // last job reached the OF queue (its signal will happen)
  OfJob job;
};

struct DeviceState {
  VkDevice device = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  Fns fn;
  VkPhysicalDeviceMemoryProperties memProps{};
  PFN_vkSetDeviceLoaderData setLoaderData = nullptr;
  float timestampPeriodNs = 0.0f;
  std::vector<uint32_t> timestampBits;  // per queue family (timestampValidBits)

  bool ofEnabled = false;            // extension + feature + timeline + sync2 + queue
  uint32_t ofFamily = UINT32_MAX;
  VkQueue ofQueue = VK_NULL_HANDLE;
  std::mutex ofQueueMutex;           // OF queue is ours alone, but providers share it
  VkPhysicalDeviceOpticalFlowPropertiesNV ofProps{};
  VkFormat ofInputFormat = VK_FORMAT_R8_UNORM;
  VkFormat ofFlowFormat = VK_FORMAT_R16G16_SFIXED5_NV;
  VkFormat ofCostFormat = VK_FORMAT_UNDEFINED;  // R8_UINT / R32_UINT when supported
  bool ofFormatsOk = false;

  std::mutex mutex;                  // guards `syncs` and `status`
  std::vector<ProviderSync*> syncs;  // registered by live providers
  MotionStatus status;
  bool haveStatus = false;

  int32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags want) const;
  bool timestamps(uint32_t family) const {
    return timestampPeriodNs > 0 && family < timestampBits.size() && timestampBits[family] > 0;
  }
};

// Lookup (nullptr when the layer never called onDeviceCreated for `dev`).
std::shared_ptr<DeviceState> deviceState(VkDevice dev);

void registerSync(DeviceState& ds, ProviderSync* s);
void unregisterSync(DeviceState& ds, ProviderSync* s);

// beginFrame() value for this thread and device (false if never called).
bool splitAvailable(VkDevice dev);

}  // namespace refrakt::motion

// SPDX-License-Identifier: MIT-0
// DeviceDispatch: Vulkan function pointers used by every module. The layer fills
// it with the *next* layer's entry points (so our own hooks are bypassed) via
// loadDeviceDispatch(). Unavailable (extension) functions stay nullptr.
#pragma once

#include <vulkan/vulkan.h>

namespace refrakt {

// Physical-device / instance-level functions (loaded via vkGetInstanceProcAddr).
#define REFRAKT_INSTANCE_FUNCS(X)              \
    X(GetPhysicalDeviceProperties)             \
    X(GetPhysicalDeviceProperties2)            \
    X(GetPhysicalDeviceFeatures2)              \
    X(GetPhysicalDeviceMemoryProperties)       \
    X(GetPhysicalDeviceFormatProperties)       \
    X(GetPhysicalDeviceImageFormatProperties)  \
    X(GetPhysicalDeviceQueueFamilyProperties)  \
    X(GetPhysicalDeviceOpticalFlowImageFormatsNV)

// Device-level functions (loaded via vkGetDeviceProcAddr).
#define REFRAKT_DEVICE_FUNCS(X)          \
    X(GetDeviceQueue)                    \
    X(DeviceWaitIdle)                    \
    X(QueueSubmit)                       \
    X(QueueSubmit2)                      \
    X(QueueWaitIdle)                     \
    X(AllocateMemory)                    \
    X(FreeMemory)                        \
    X(MapMemory)                         \
    X(UnmapMemory)                       \
    X(FlushMappedMemoryRanges)           \
    X(InvalidateMappedMemoryRanges)      \
    X(CreateImage)                       \
    X(DestroyImage)                      \
    X(GetImageMemoryRequirements)        \
    X(BindImageMemory)                   \
    X(CreateImageView)                   \
    X(DestroyImageView)                  \
    X(CreateBuffer)                      \
    X(DestroyBuffer)                     \
    X(GetBufferMemoryRequirements)       \
    X(BindBufferMemory)                  \
    X(CreateSampler)                     \
    X(DestroySampler)                    \
    X(CreateShaderModule)                \
    X(DestroyShaderModule)               \
    X(CreateDescriptorSetLayout)         \
    X(DestroyDescriptorSetLayout)        \
    X(CreatePipelineLayout)              \
    X(DestroyPipelineLayout)             \
    X(CreateComputePipelines)            \
    X(DestroyPipeline)                   \
    X(CreatePipelineCache)               \
    X(DestroyPipelineCache)              \
    X(GetPipelineCacheData)              \
    X(CreateDescriptorPool)              \
    X(DestroyDescriptorPool)             \
    X(ResetDescriptorPool)               \
    X(AllocateDescriptorSets)            \
    X(FreeDescriptorSets)                \
    X(UpdateDescriptorSets)              \
    X(CreateCommandPool)                 \
    X(DestroyCommandPool)                \
    X(ResetCommandPool)                  \
    X(AllocateCommandBuffers)            \
    X(FreeCommandBuffers)                \
    X(BeginCommandBuffer)                \
    X(EndCommandBuffer)                  \
    X(ResetCommandBuffer)                \
    X(CreateSemaphore)                   \
    X(DestroySemaphore)                  \
    X(CreateFence)                       \
    X(DestroyFence)                      \
    X(WaitForFences)                     \
    X(ResetFences)                       \
    X(GetFenceStatus)                    \
    X(CreateQueryPool)                   \
    X(DestroyQueryPool)                  \
    X(GetQueryPoolResults)               \
    X(ResetQueryPool)                    \
    X(CmdResetQueryPool)                 \
    X(CmdWriteTimestamp)                 \
    X(CmdBindPipeline)                   \
    X(CmdBindDescriptorSets)             \
    X(CmdPushConstants)                  \
    X(CmdDispatch)                       \
    X(CmdDispatchIndirect)               \
    X(CmdPipelineBarrier)                \
    X(CmdPipelineBarrier2)               \
    X(CmdCopyImage)                      \
    X(CmdBlitImage)                      \
    X(CmdCopyBuffer)                     \
    X(CmdCopyBufferToImage)              \
    X(CmdCopyImageToBuffer)              \
    X(CmdClearColorImage)                \
    X(CmdFillBuffer)                     \
    X(CmdUpdateBuffer)                   \
    X(GetSemaphoreCounterValue)          \
    X(WaitSemaphores)                    \
    X(SignalSemaphore)                   \
    X(CmdPushDescriptorSetKHR)           \
    X(GetSemaphoreFdKHR)                 \
    X(ImportSemaphoreFdKHR)              \
    X(GetMemoryFdKHR)                    \
    X(GetMemoryFdPropertiesKHR)          \
    X(GetSwapchainImagesKHR)             \
    X(SetLatencySleepModeNV)             \
    X(LatencySleepNV)                    \
    X(SetLatencyMarkerNV)                \
    X(GetLatencyTimingsNV)               \
    X(QueueNotifyOutOfBandNV)            \
    X(CreateOpticalFlowSessionNV)        \
    X(DestroyOpticalFlowSessionNV)       \
    X(BindOpticalFlowSessionImageNV)     \
    X(CmdOpticalFlowExecuteNV)           \
    X(SetDebugUtilsObjectNameEXT)        \
    X(CmdBeginDebugUtilsLabelEXT)        \
    X(CmdEndDebugUtilsLabelEXT)

struct DeviceDispatch {
#define REFRAKT_DECL_PFN(name) PFN_vk##name name = nullptr;
    REFRAKT_INSTANCE_FUNCS(REFRAKT_DECL_PFN)
    REFRAKT_DEVICE_FUNCS(REFRAKT_DECL_PFN)
#undef REFRAKT_DECL_PFN
};

// Fill `d`. `gipa` must be the next layer's vkGetInstanceProcAddr for `instance`,
// `gdpa` the next layer's vkGetDeviceProcAddr for `device`.
// Returns false if any core-1.0 function the core library relies on is missing.
inline bool loadDeviceDispatch(DeviceDispatch& d, VkInstance instance,
                               PFN_vkGetInstanceProcAddr gipa, VkDevice device,
                               PFN_vkGetDeviceProcAddr gdpa)
{
#define REFRAKT_LOAD_I(name) \
    d.name = gipa ? reinterpret_cast<PFN_vk##name>(gipa(instance, "vk" #name)) : nullptr;
#define REFRAKT_LOAD_D(name) \
    d.name = gdpa ? reinterpret_cast<PFN_vk##name>(gdpa(device, "vk" #name)) : nullptr;
    REFRAKT_INSTANCE_FUNCS(REFRAKT_LOAD_I)
    REFRAKT_DEVICE_FUNCS(REFRAKT_LOAD_D)
#undef REFRAKT_LOAD_I
#undef REFRAKT_LOAD_D
    // Core-1.1+ aliases that some drivers only expose under the KHR name.
    if (!d.CmdPipelineBarrier2 && gdpa)
        d.CmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(
            gdpa(device, "vkCmdPipelineBarrier2KHR"));
    if (!d.QueueSubmit2 && gdpa)
        d.QueueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(gdpa(device, "vkQueueSubmit2KHR"));
    return d.GetPhysicalDeviceProperties && d.GetPhysicalDeviceMemoryProperties &&
           d.CreateImage && d.AllocateMemory && d.CreateComputePipelines &&
           d.CmdDispatch && d.CmdPipelineBarrier && d.CmdBlitImage &&
           d.UpdateDescriptorSets && d.CreatePipelineCache;
}

}  // namespace refrakt

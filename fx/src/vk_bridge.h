// SPDX-License-Identifier: MIT-0
// Everything refrakt_fx assumes about other modules (layer dispatch, core log,
// provider lookup) lives behind this header, so the integrator only has to
// adjust vk_bridge.cpp if a guess is wrong.
#pragma once

#include <vulkan/vulkan.h>

#include <string_view>

#if __has_include(<refrakt/frame.h>)
#include <refrakt/frame.h>
#endif
#include <refrakt/effect.h>

namespace refrakt::fx {

#define REFRAKT_FX_VK_DEVICE_FUNCS(X) \
  X(DeviceWaitIdle) X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory) \
  X(FreeMemory) X(BindImageMemory) X(CreateImageView) X(DestroyImageView) X(CreateBuffer)         \
  X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory) X(CreateSampler)            \
  X(DestroySampler) X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout)    \
  X(DestroyDescriptorSetLayout) X(CreatePipelineLayout) X(DestroyPipelineLayout)                 \
  X(CreateDescriptorPool) X(DestroyDescriptorPool) X(AllocateDescriptorSets)                     \
  X(UpdateDescriptorSets) X(CreateGraphicsPipelines) X(CreateComputePipelines) X(DestroyPipeline) \
  X(CreateRenderPass) X(DestroyRenderPass) X(CreateFramebuffer) X(DestroyFramebuffer)            \
  X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdBindPipeline) X(CmdBindDescriptorSets)          \
  X(CmdDraw) X(CmdDispatch) X(CmdSetViewport) X(CmdSetScissor) X(CmdPipelineBarrier)             \
  X(CmdCopyImage) X(CmdUpdateBuffer) X(CmdClearColorImage) X(CmdClearDepthStencilImage)          \
  X(CmdBlitImage) X(CmdCopyBufferToImage) X(MapMemory) X(UnmapMemory)

struct Vk {
#define REFRAKT_FX_DECL(n) PFN_vk##n n = nullptr;
  REFRAKT_FX_VK_DEVICE_FUNCS(REFRAKT_FX_DECL)
#undef REFRAKT_FX_DECL
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
};

// Fill `out` for ctx.device. Order: explicit setters (fx_effect.h) -> members of
// the layer's DeviceDispatch (GetDeviceProcAddr & co, probed at compile time)
// -> libvulkan.so.1 loader entry points.
bool loadVk(const FrameContext& ctx, Vk& out);

// Depth provider output for this frame, or nullptr.
const ImageRef* findDepth(const FrameContext& ctx);
// Motion provider output (RG16F px offset current -> previous), or nullptr.
const ImageRef* findMotion(const FrameContext& ctx);

enum class LogLevel { Debug, Info, Warn, Error };
void logf(LogLevel, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

}  // namespace refrakt::fx

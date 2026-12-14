// SPDX-License-Identifier: MIT-0
// Per-frame types shared by every module (see docs/contracts.md).
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string_view>

namespace refrakt {

struct DeviceDispatch;  // include/refrakt/dispatch.h
class ProviderSet;      // include/refrakt/provider.h
class ResourcePool;     // include/refrakt/resources.h
class ShaderCache;      // include/refrakt/resources.h
struct CameraInfo;      // include/refrakt/camera.h

enum class Stage : uint8_t { Analysis, Scene, Neural, Temporal, FinalLook };

const char* stageName(Stage s);
// Accepts "Analysis","Scene","Neural","Temporal","FinalLook" (case-insensitive),
// plus aliases "final", "final_look".
std::optional<Stage> parseStage(std::string_view s);

// Colour encoding of FrameContext::color (the RGBA16F working image).
//  DisplaySdr : display-referred 0..1, sRGB-encoded as presented (SDR swapchains).
//  LinearScRGB: linear, scene-referred, BT.709 primaries, 1.0 = 80 nits (scRGB);
//               values > 1 and < 0 are legal. Used for HDR swapchains
//               (HDR10/ST2084 A2B10G10R10 is PQ-decoded + BT.2020->709; scRGB
//               RGBA16F is taken as is) and converted back after the chain.
// Generic shaders get it as specialization constant 100 (refrakt_common.glsl:
// RFX_WORKING_SPACE / rfx_is_hdr()).
enum class WorkingSpace : uint8_t { DisplaySdr = 0, LinearScRGB = 1 };

// Encoding of FrameContext::color as handed to Chain::recordFrame when it is the
// swapchain image itself (CoreDirect copy path). AsWorking: the copied values
// are already in `workingSpace`. Pq2020: HDR10 (PQ, BT.2020); the chain
// PQ-decodes to linear scRGB after copying in and encodes before copying out
// (workingSpace must then be LinearScRGB). Effects never see it.
enum class ColorEncoding : uint8_t { AsWorking = 0, Pq2020 = 1 };

struct ImageRef {  // an image valid for this frame only
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{0, 0};
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;  // layout on entry and expected on exit
};

struct FrameContext {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    const DeviceDispatch* vk = nullptr;  // function table filled by the layer
    VkCommandBuffer cmd = VK_NULL_HANDLE;  // recording, compute-capable queue
    uint32_t queueFamily = 0;
    // ctx.cmd's queue family supports graphics. False on compute-only queues
    // (gamescope's composite queue, games presenting from async compute): then
    // no graphics-only command may be recorded (render passes, draws,
    // vkCmdBlitImage, graphics pipeline stages); on NVIDIA they raise Xid 13
    // "Graphics Exception: ... Subchannel Mismatch" (2026-12-10).
    bool graphicsQueue = true;
    uint64_t frameIndex = 0;
    double timeSeconds = 0;
    double deltaSeconds = 0;
    ImageRef color;      // the frame being processed, read/write (GENERAL layout)
    ImageRef colorPrev;  // previous final input frame (unprocessed), may be null image
    // Optional, set by the caller of Chain::recordFrame: unmodified copy of this
    // frame's input (same extent, GENERAL, sampled). When color is already an
    // RGBA16F storage image and source is given, the chain makes no copies.
    ImageRef source;
    ProviderSet* providers = nullptr;
    ResourcePool* pool = nullptr;
    ShaderCache* shaders = nullptr;
    // Upper bound on submissions of this swapchain that may still be executing
    // when a new one is recorded (the layer enforces it; = swapchain image
    // count clamped to [2, 8]). Per-frame descriptor rings indexed by
    // frameIndex need at least this many entries. 0 = unknown -> assume 8.
    uint32_t framesInFlight = 0;
    // Effective Vulkan API version of the device (min of the app's instance
    // apiVersion and the device's); 0 = unknown (assume what the build targets).
    // SPIR-V 1.3+ modules need >= 1.1.
    uint32_t apiVersion = 0;
    WorkingSpace workingSpace = WorkingSpace::DisplaySdr;  // encoding of `color`
    ColorEncoding colorEncoding = ColorEncoding::AsWorking;  // CoreDirect input only (see above)
    // Sub-pixel projection jitter the game rendered this frame with (injector
    // engine_jitter, Source games), in pixels of `color`: the content at pixel p
    // is the unjittered image at p - jitter (+x right, +y down; same sign as
    // FSR2's projection jitter). {0, 0} and jitterPhases 0 when not jittered.
    // The "motion" provider's vectors are unjittered when this is set.
    float jitter[2] = {0.0f, 0.0f};
    uint32_t jitterPhases = 0;
    // Engine camera of this frame (injector, engine camera scan; docs/contracts.md
    // "Camera uniforms"). nullptr or !valid = unknown (post mode, unknown games,
    // frames without a camera): effects fall back to depth-only maths.
    const CameraInfo* camera = nullptr;
    // Set by Chain::recordFrame for the effects: this frame's camera uniform block
    // (refrakt/camera.h CameraUbo, std140, host-visible ring) at cameraOffset,
    // always valid while the chain records (flags 0 when the camera is unknown).
    VkBuffer cameraBuffer = VK_NULL_HANDLE;
    VkDeviceSize cameraOffset = 0;
};

// Ring size for per-frame resources: max(ctx.framesInFlight (or 8 if unknown), minimum).
inline uint32_t frameRingSize(const FrameContext& ctx, uint32_t minimum = 2)
{
    const uint32_t n = ctx.framesInFlight ? ctx.framesInFlight : 8u;
    return n > minimum ? n : minimum;
}

}  // namespace refrakt

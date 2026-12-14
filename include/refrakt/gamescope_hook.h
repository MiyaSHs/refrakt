/* SPDX-License-Identifier: MIT-0 */
/* C ABI between the refrakt gamescope soft-fork patch
 * (patches/gamescope/0002-*.patch, src/refrakt_gshook.h in gamescope) and
 * librefrakt_gamescope.so (gshook/). The patch carries its own copy of these
 * structs: change both together and bump REFRAKT_GS_ABI.
 *
 * gamescope dlopen()s the library only when REFRAKT_GS_HOOK is set (path to the
 * .so, or "1" = ~/.local/lib/refrakt/librefrakt_gamescope.so), calls
 * refrakt_gs_init() once after its Vulkan device exists, and then, inside
 * vulkan_composite(), refrakt_gs_process() once per composited frame for the
 * base (game) layer, before any overlay/cursor is composited on top.
 *
 * Patch 0008 (still ABI 1: its additions are optional symbols and a longer,
 * size-gated RefraktGsFrame) lets the hook use NVIDIA optical flow in post mode:
 * refrakt_gs_patch_device()/refrakt_gs_device_created() around gamescope's
 * vkCreateDevice (extension, features, an extra optical-flow queue), and timeline
 * waits/signals the hook hands back for the composite submit (RefraktGsSync),
 * followed by refrakt_gs_submitted(). An older gamescope passes the shorter frame
 * struct and calls none of these: the hook then keeps the compute fallback. */
#ifndef REFRAKT_GAMESCOPE_HOOK_H
#define REFRAKT_GAMESCOPE_HOOK_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REFRAKT_GS_ABI 1u

/* Colour encoding of the game layer (gamescope GamescopeAppTextureColorspace). */
#define REFRAKT_GS_SDR 0u    /* sRGB / linear / passthru: processed as display-referred SDR */
#define REFRAKT_GS_HDR10 1u  /* PQ + BT.2020 (A2B10G10R10) */
#define REFRAKT_GS_SCRGB 2u  /* linear scRGB (RGBA16F) */

typedef struct RefraktGsInit {
    uint32_t abi;                    /* REFRAKT_GS_ABI */
    uint32_t size;                   /* sizeof(RefraktGsInit) */
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    uint32_t queueFamily;            /* family of the composite command buffers (compute) */
    uint32_t framesInFlight;         /* gamescope keeps at most this many hooked frames in flight */
    VkQueue queue;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;
} RefraktGsInit;

/* Timeline waits/signals the hook asks gamescope to add to the composite submit
 * of the frame just processed (timeline semaphores owned by the hook). */
#define REFRAKT_GS_MAX_SYNC 8u
typedef struct RefraktGsSync {
    uint32_t waitCount;
    uint32_t signalCount;
    VkSemaphore waitSemaphores[REFRAKT_GS_MAX_SYNC];
    uint64_t waitValues[REFRAKT_GS_MAX_SYNC];
    VkSemaphore signalSemaphores[REFRAKT_GS_MAX_SYNC];
    uint64_t signalValues[REFRAKT_GS_MAX_SYNC];
} RefraktGsSync;

typedef struct RefraktGsFrame {
    uint32_t abi;
    uint32_t size;                   /* sizeof(RefraktGsFrame) */
    VkCommandBuffer cmd;             /* gamescope's composite command buffer, recording */
    /* Game layer: sampled, VK_IMAGE_LAYOUT_GENERAL, already acquired by gamescope.
     * The view is the raw (non-sRGB-decoding) view; X formats read alpha = 1. */
    VkImage inImage;
    VkImageView inView;
    VkFormat inFormat;
    /* Output: refrakt's result, storage, GENERAL, contents undefined on entry.
     * outFormat is R8G8B8A8_UNORM, A2B10G10R10_UNORM_PACK32 or R16G16B16A16_SFLOAT. */
    VkImage outImage;
    VkImageView outView;
    VkFormat outFormat;
    VkExtent2D extent;               /* of both images */
    uint32_t colorspace;             /* REFRAKT_GS_* */
    uint32_t reserved;
    /* --- patch 0008 (present when size >= sizeof(RefraktGsFrame)) --- */
    /* The game layer's acquire point (gamescope's composite submit waits on it);
     * work on inImage the hook submits itself must wait on it too.
     * VK_NULL_HANDLE when the client has no explicit-sync acquire point. */
    VkSemaphore inWaitSemaphore;     /* timeline */
    uint64_t inWaitValue;
    /* VK_QUEUE_FAMILY_FOREIGN_EXT / _EXTERNAL when inImage is an imported image
     * (own submits need an ownership acquire + release), else
     * VK_QUEUE_FAMILY_IGNORED. gamescope's composite command buffer does its own. */
    uint32_t inSrcQueueFamily;
    uint32_t reserved2;
    /* Out, zeroed by gamescope: waits/signals for the composite submit. gamescope
     * adds them whatever refrakt_gs_process returns, and calls
     * refrakt_gs_submitted() after that submit. */
    RefraktGsSync* sync;
} RefraktGsFrame;

/* RefraktGsFrame size of patch 0002 (gamescope without 0008). */
#define REFRAKT_GS_FRAME_V1_SIZE ((uint32_t)offsetof(RefraktGsFrame, inWaitSemaphore))

/* 0 = ok; anything else: gamescope unloads the hook and behaves like stock. */
int refrakt_gs_init(const RefraktGsInit* info);
/* 1 = commands recorded, outImage holds the processed frame (gamescope composites it
 * instead of inImage); 0 = nothing usable recorded (gamescope uses inImage). */
int refrakt_gs_process(const RefraktGsFrame* frame);
void refrakt_gs_shutdown(void);

/* Optional (patch 0008), looked up with dlsym. Right before each vkCreateDevice
 * of gamescope: returns the create info to use (`in` itself when nothing is
 * added), valid until refrakt_gs_device_created(), which gamescope calls with the
 * result of a call made with a create info != in. On failure gamescope retries
 * with `in`; the hook then assumes its additions are absent. */
const VkDeviceCreateInfo* refrakt_gs_patch_device(VkInstance instance, PFN_vkGetInstanceProcAddr gipa,
                                                  VkPhysicalDevice phys, const VkDeviceCreateInfo* in);
void refrakt_gs_device_created(VkResult result, VkDevice device);
/* Optional (patch 0008). After the composite submit of a frame whose
 * refrakt_gs_process() got a sync pointer; submitted = 1 if it was submitted. */
void refrakt_gs_submitted(int submitted);
/* Optional (patch 0012). Called once per frame before gamescope decides whether
 * to composite: 1 = refrakt needs the composite (effects active), 0 = nothing to
 * do, gamescope may scan out / pass the game's buffer through. Without this
 * export gamescope forces composition whenever the hook is loaded. */
int refrakt_gs_wants_composite(void);

#ifdef __cplusplus
}
#endif

#endif /* REFRAKT_GAMESCOPE_HOOK_H */

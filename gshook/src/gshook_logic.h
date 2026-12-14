// SPDX-License-Identifier: MIT-0
// Pure helpers of librefrakt_gamescope.so (unit tested in gshook/tests).
#pragma once

#include <refrakt/gamescope_hook.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::gshook {

// copy_out shader variant (storage format qualifier) for gamescope's output texture.
enum class CopyOut : uint8_t { None, Rgba8, Rgb10a2, Rgba16f };

inline CopyOut copyOutFor(VkFormat f) {
  switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: return CopyOut::Rgba8;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return CopyOut::Rgb10a2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return CopyOut::Rgba16f;
    default: return CopyOut::None;
  }
}

// hdr_transfer.glsl kTransfer: 0 none (SDR), 1 PQ/BT.2020 <-> linear scRGB, 2 scRGB.
// HDR10 needs a 10-bit image, scRGB a float one; anything else is processed as SDR.
inline int32_t transferFor(uint32_t colorspace, VkFormat outFormat) {
  if (colorspace == REFRAKT_GS_HDR10 && outFormat == VK_FORMAT_A2B10G10R10_UNORM_PACK32) return 1;
  if (colorspace == REFRAKT_GS_SCRGB && outFormat == VK_FORMAT_R16G16B16A16_SFLOAT) return 2;
  return 0;
}

// Frames in flight the hook may assume: gamescope's bound clamped to [2, ring].
inline uint32_t clampInFlight(uint32_t n, uint32_t ring) {
  if (n < 2) n = 2;
  return n > ring ? ring : n;
}

// Does gamescope need to composite for refrakt (refrakt_gs_wants_composite,
// patch 0012)? Only when the chain is enabled and has an effect that changes
// the image; "passthrough" alone does not (bench / A-B chain).
inline bool wantsComposite(bool chainEnabled, const std::vector<std::string>& activeNames) {
  if (!chainEnabled) return false;
  for (const auto& n : activeNames)
    if (n != "passthrough") return true;
  return false;
}

// Frame struct accepted at all (patch 0002 size or longer).
inline bool frameSizeOk(uint32_t size) { return size >= REFRAKT_GS_FRAME_V1_SIZE; }

// After a fatal error / device loss the hook stops recording; its objects may
// still be referenced by composites gamescope already submitted (up to its
// frames in flight). They are released once more composites than that (+2 of
// margin) went by: failCalls = refrakt_gs_process calls since the failure.
inline bool releaseDue(uint32_t failCalls, uint32_t inFlight) { return failCalls > inFlight + 2; }
// gamescope with patch 0008: acquire point, ownership info and the sync out-pointer.
inline bool frameHasSync(const RefraktGsFrame& f) {
  return f.size >= sizeof(RefraktGsFrame) && f.sync != nullptr;
}

// Same-frame NVOF split (the hook submits copy-in + the motion luma prologue
// before gamescope's composite submit): only with an NVOF-patched device, a 0008
// gamescope, and REFRAKT_MOTION_SAMEFRAME not "0" (the motion provider's own
// default is 1; with 0 it hands its flow over one frame late).
inline bool splitWanted(bool nvofDevice, bool frameSync, const char* sameFrameEnv) {
  if (!nvofDevice || !frameSync) return false;
  return !(sameFrameEnv && sameFrameEnv[0] == '0' && sameFrameEnv[1] == '\0');
}

// Appends n timeline waits (or signals) to `sem`/`val` with capacity
// REFRAKT_GS_MAX_SYNC. false (nothing appended) on overflow.
inline bool appendSync(VkSemaphore* sem, uint64_t* val, uint32_t& count, const VkSemaphore* add,
                       const uint64_t* addVal, size_t n) {
  if (count + n > REFRAKT_GS_MAX_SYNC) return false;
  for (size_t i = 0; i < n; ++i) {
    sem[count] = add[i];
    val[count] = addVal[i];
    ++count;
  }
  return true;
}

// Does the configured chain ([general] chain, comma list) contain an effect that
// needs a graphics queue? ReShade .fx effects ("fx:..."): render passes, draws and
// blits, which fault on gamescope's compute-only composite queue (Xid 13).
inline bool chainNeedsGraphics(std::string_view chain) {
  size_t i = 0;
  while (i < chain.size()) {
    while (i < chain.size() && (chain[i] == ',' || chain[i] == ' ' || chain[i] == '\t')) ++i;
    if (chain.substr(i, 3) == "fx:") return true;
    while (i < chain.size() && chain[i] != ',') ++i;
  }
  return false;
}

// One extra graphics queue for the hook's own .fx submits, added to gamescope's
// vkCreateDevice (patch 0010's refrakt_gs_patch_device). The hook never touches
// gamescope's queues from its own submits. `queues` is replaced by the patched
// list; `priorities` owns the priority arrays it points to (keep both alive until
// vkCreateDevice returns).
struct GfxQueueRequest {
  uint32_t family = UINT32_MAX;  // graphics family the hook's queue is on
  uint32_t index = 0;            // queue index within it
};
inline bool addGraphicsQueue(std::vector<VkDeviceQueueCreateInfo>& queues,
                             std::vector<std::vector<float>>& priorities, const VkQueueFamilyProperties* fams,
                             uint32_t famCount, uint32_t compositeFamily, GfxQueueRequest& out) {
  if (compositeFamily < famCount && (fams[compositeFamily].queueFlags & VK_QUEUE_GRAPHICS_BIT))
    return false;  // composite queue can already do graphics (AMD/Intel): nothing to add
  uint32_t fam = UINT32_MAX;
  for (const auto& q : queues)  // prefer a graphics family gamescope already uses
    if (q.queueFamilyIndex < famCount && (fams[q.queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
      fam = q.queueFamilyIndex;
      break;
    }
  if (fam == UINT32_MAX)
    for (uint32_t i = 0; i < famCount; ++i)
      if (fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
        fam = i;
        break;
      }
  if (fam == UINT32_MAX) return false;
  priorities.clear();
  priorities.reserve(queues.size() + 1);
  bool found = false;
  for (auto& q : queues) {
    std::vector<float> p(q.pQueuePriorities, q.pQueuePriorities + q.queueCount);
    if (q.queueFamilyIndex == fam && !found) {
      if (q.queueCount >= fams[fam].queueCount) return false;  // family full: no own queue
      out.index = q.queueCount;
      p.push_back(p.empty() ? 1.0f : p.front());
      ++q.queueCount;
      found = true;
    }
    priorities.push_back(std::move(p));
    q.pQueuePriorities = priorities.back().data();
  }
  if (!found) {
    priorities.push_back({1.0f});
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = fam;
    q.queueCount = 1;
    q.pQueuePriorities = priorities.back().data();
    queues.push_back(q);
    out.index = 0;
  }
  out.family = fam;
  return true;
}

}  // namespace refrakt::gshook

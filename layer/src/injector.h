// SPDX-License-Identifier: MIT-0
// Injector mode (layer inside the game process): engine depth capture, the
// "depth" provider override (engine depth, falling back to the model), the
// training-data recorder (REFRAKT_RECORD=dir) and hybrid calibration logging.
// layer.cpp only calls the functions below; everything else is in injector.cpp.
#pragma once

#include "layer.h"

#include <refrakt/camera.h>

#include <string>

namespace refrakt::layer::inj {

// vkCreateDevice succeeded on an injector-mode device (dd fully filled).
void onDeviceCreated(DeviceData* dd);
// Before the real vkDestroyDevice (device already idle).
void onDeviceDestroyed(DeviceData* dd);

// Hook for `name` if it is one of the injector-only entry points, else nullptr.
// Return it only for injector-mode devices/instances.
PFN_vkVoidFunction deviceHook(const char* name);

void onSwapchainCreated(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci, VkSwapchainKHR sc);
void onSwapchainDestroyed(DeviceData* dd, VkSwapchainKHR sc);

// Called first in vkQueuePresentKHR. May submit the depth resolve / recorder
// copies (waiting on the app's semaphores) and then returns a present info
// that waits on that submission instead (thread-local storage, valid until
// the next call on this thread). Otherwise returns `info` unchanged.
const VkPresentInfoKHR* onPresent(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info);

// engine_jitter: sub-pixel jitter (px, content shift, +x right, +y down) the
// frame just presented was rendered with and the sequence length; false (0, 0)
// when not jittering. Valid after onPresent for that present.
bool frameJitter(DeviceData* dd, float out[2], uint32_t& phases);
// The active chain has a jitter-aware temporal effect (dlss_dlaa, accumulate): engine_jitter = auto
// jitters only then. Called by swapchain.cpp once per frame.
void setTemporalChain(DeviceData* dd, bool on);
// "refrakt (...)", "game (...)", "none: ..." for stats.json jitter_source; empty without engine camera.
std::string jitterStatus(DeviceData* dd);

// Engine camera of the frame just presented (camera scan on, the camera stamped on this
// present's engine depth) for FrameContext::camera; false (out.valid = false) otherwise.
// Valid after onPresent for that present.
bool frameCamera(DeviceData* dd, refrakt::CameraInfo& out);

// ---- pre-UI colour grab (HUD) ------------------------------------------------------
// The injector snapshots the image that reaches the screen right after the 3D scene
// is finished and before the UI is drawn on it (inj_logic.h PreUiTracker). The
// snapshot targets are owned by swapchain.cpp (swapchain format and extent).
constexpr uint32_t kPreRing = 3;
struct PreUiFrame {
  int slot = -1;     // target holding this present's snapshot, -1 none
  int k = -1;        // boundary it was taken at (for preUiFeedback)
  bool use = false;  // validated: composite the HUD back over effects run on the snapshot
  bool hard = false; // engine profile: composite with a hard UI mask (snapshot = finished scene)
};
bool preUiEnabled(DeviceData* dd);
// imgs: kPreRing images (GENERAL after a copy), or nullptr to stop snapshots.
void preUiSetTargets(DeviceData* dd, VkFormat format, VkExtent2D extent, const VkImage* imgs);
// This present's snapshot. Valid after onPresent for that present.
PreUiFrame preUiFrame(DeviceData* dd);
// GPU result of a present with a snapshot: share of pixels where the final frame differs.
void preUiFeedback(DeviceData* dd, int k, double diffFrac);
// Status line for stats.json / logs.
std::string preUiStatus(DeviceData* dd);

}  // namespace refrakt::layer::inj

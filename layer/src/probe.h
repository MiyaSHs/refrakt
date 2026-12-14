// SPDX-License-Identifier: MIT-0
// Latency probe (bench only, off unless REFRAKT_PROBE_OUT is set).
//
// In the layer loaded into gamescope it:
//  - timestamps every vkQueuePresentKHR (CLOCK_MONOTONIC) and reads back the
//    frame-id blocks drawn by tests/latency/latency_app.cpp from the presented
//    image (33 single-pixel copies, decoded asynchronously a few frames later);
//  - timestamps every return of vkWaitForPresentKHR (gamescope's own
//    present-wait thread, i.e. "displayed" by the parent compositor).
// CSV lines (written by a background-free flush on present / at exit):
//   P,<seq>,<t_present_ns>,<present_id>,<app_frame or -1>
//   W,<present_id>,<t_return_ns>,<result>
// Env: REFRAKT_PROBE_OUT=<file>, REFRAKT_PROBE_BLOCK=<px, default 24>,
//      REFRAKT_PROBE_SRC_W=<app width, default = swapchain width>.
#pragma once

#include <vulkan/vulkan.h>

#include <functional>

namespace refrakt::layer {

struct DeviceData;

namespace probe {

bool enabled();
// Adds TRANSFER_SRC usage when the probe is on; returns ci unchanged otherwise.
const VkSwapchainCreateInfoKHR* patchSwapchainInfo(const VkSwapchainCreateInfoKHR* ci,
                                                   VkSwapchainCreateInfoKHR* storage);
void onSwapchainCreated(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci, VkSwapchainKHR sc);
void onSwapchainDestroyed(DeviceData* dd, VkSwapchainKHR sc);
// Wraps the present: probes the image (waiting on the app's semaphores) and
// calls `next` with a present info that waits on the probe's semaphore.
VkResult present(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info,
                 const std::function<VkResult(const VkPresentInfoKHR*)>& next);
void noteWaitForPresent(uint64_t presentId, VkResult r);

}  // namespace probe
}  // namespace refrakt::layer

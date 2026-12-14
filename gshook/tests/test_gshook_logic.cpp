// SPDX-License-Identifier: MIT-0
#include "gshook_logic.h"

#include <cstdio>
#include <vector>

using namespace refrakt::gshook;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
  CHECK(!wantsComposite(false, {"sharpen"}));
  CHECK(!wantsComposite(true, {}));
  CHECK(!wantsComposite(true, {"passthrough"}));
  CHECK(wantsComposite(true, {"passthrough", "sharpen"}));
  CHECK(copyOutFor(VK_FORMAT_R8G8B8A8_UNORM) == CopyOut::Rgba8);
  CHECK(copyOutFor(VK_FORMAT_A2B10G10R10_UNORM_PACK32) == CopyOut::Rgb10a2);
  CHECK(copyOutFor(VK_FORMAT_R16G16B16A16_SFLOAT) == CopyOut::Rgba16f);
  CHECK(copyOutFor(VK_FORMAT_B8G8R8A8_UNORM) == CopyOut::None);  // the patch never hands out BGRA
  CHECK(transferFor(REFRAKT_GS_SDR, VK_FORMAT_R8G8B8A8_UNORM) == 0);
  CHECK(transferFor(REFRAKT_GS_HDR10, VK_FORMAT_A2B10G10R10_UNORM_PACK32) == 1);
  CHECK(transferFor(REFRAKT_GS_HDR10, VK_FORMAT_R8G8B8A8_UNORM) == 0);
  CHECK(transferFor(REFRAKT_GS_SCRGB, VK_FORMAT_R16G16B16A16_SFLOAT) == 2);
  CHECK(transferFor(REFRAKT_GS_SDR, VK_FORMAT_A2B10G10R10_UNORM_PACK32) == 0);
  CHECK(clampInFlight(0, 8) == 2);
  CHECK(clampInFlight(4, 8) == 4);
  CHECK(clampInFlight(16, 8) == 8);

  // patch 0002 frame (shorter) accepted, no sync; 0008 frame with a sync pointer.
  CHECK(REFRAKT_GS_FRAME_V1_SIZE < sizeof(RefraktGsFrame));
  CHECK(frameSizeOk(REFRAKT_GS_FRAME_V1_SIZE));
  CHECK(!frameSizeOk(REFRAKT_GS_FRAME_V1_SIZE - 4));
  RefraktGsSync sync{};
  RefraktGsFrame fr{};
  fr.size = REFRAKT_GS_FRAME_V1_SIZE;
  CHECK(!frameHasSync(fr));
  fr.size = sizeof(RefraktGsFrame);
  CHECK(!frameHasSync(fr));
  fr.sync = &sync;
  CHECK(frameHasSync(fr));

  CHECK(splitWanted(true, true, nullptr));
  CHECK(splitWanted(true, true, "1"));
  CHECK(!splitWanted(true, true, "0"));
  CHECK(!splitWanted(false, true, "1"));
  CHECK(!splitWanted(true, false, "1"));

  VkSemaphore sems[REFRAKT_GS_MAX_SYNC + 1];
  uint64_t vals[REFRAKT_GS_MAX_SYNC + 1];
  for (uint32_t i = 0; i <= REFRAKT_GS_MAX_SYNC; ++i) {
    sems[i] = reinterpret_cast<VkSemaphore>(uintptr_t(i + 1));
    vals[i] = i * 10;
  }
  CHECK(appendSync(sync.waitSemaphores, sync.waitValues, sync.waitCount, sems, vals, 3));
  CHECK(sync.waitCount == 3 && sync.waitValues[2] == 20 && sync.waitSemaphores[0] == sems[0]);
  CHECK(!appendSync(sync.waitSemaphores, sync.waitValues, sync.waitCount, sems, vals, REFRAKT_GS_MAX_SYNC));
  CHECK(sync.waitCount == 3);
  CHECK(appendSync(sync.waitSemaphores, sync.waitValues, sync.waitCount, sems, vals, REFRAKT_GS_MAX_SYNC - 3));
  CHECK(sync.waitCount == REFRAKT_GS_MAX_SYNC);
  CHECK(!chainNeedsGraphics(""));
  CHECK(!chainNeedsGraphics("refrakt_gtao, bloom_lite, sharpen"));
  CHECK(!chainNeedsGraphics("refrakt_ssgi, fog_depth, bloom_lite, sharpen"));  // compute-only
  CHECK(chainNeedsGraphics("refrakt_ssgi, fx:crcgi/CRCGI_v3.fx:CRCGI_v3, sharpen"));
  CHECK(chainNeedsGraphics("refrakt_gtao, fx:crcgi/CRCGI_v3.fx:CRCGI_v3, sharpen"));
  CHECK(chainNeedsGraphics("fx:SMAA.fx"));
  CHECK(!chainNeedsGraphics("myfx:thing"));  // only a leading fx: prefix counts
  {
    // NVIDIA-like: 0 = graphics+compute (16), 1 = transfer, 2 = compute-only (8)
    VkQueueFamilyProperties fams[3]{};
    fams[0].queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT; fams[0].queueCount = 16;
    fams[1].queueFlags = VK_QUEUE_TRANSFER_BIT; fams[1].queueCount = 2;
    fams[2].queueFlags = VK_QUEUE_COMPUTE_BIT; fams[2].queueCount = 8;
    const float one = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qs(2, VkDeviceQueueCreateInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO});
    qs[0].queueFamilyIndex = 2; qs[0].queueCount = 1; qs[0].pQueuePriorities = &one;
    qs[1].queueFamilyIndex = 0; qs[1].queueCount = 1; qs[1].pQueuePriorities = &one;
    std::vector<std::vector<float>> pr;
    GfxQueueRequest req;
    CHECK(addGraphicsQueue(qs, pr, fams, 3, 2, req));
    CHECK(req.family == 0 && req.index == 1);
    CHECK(qs.size() == 2 && qs[1].queueCount == 2 && qs[1].pQueuePriorities[1] == 1.0f);
    CHECK(qs[0].queueCount == 1);
    // gamescope without a general queue entry: appended
    std::vector<VkDeviceQueueCreateInfo> q1(1, qs[0]);
    q1[0].queueCount = 1; q1[0].pQueuePriorities = &one;
    GfxQueueRequest r1;
    CHECK(addGraphicsQueue(q1, pr, fams, 3, 2, r1));
    CHECK(q1.size() == 2 && q1[1].queueFamilyIndex == 0 && r1.index == 0);
    // composite queue already graphics (AMD): nothing to add
    std::vector<VkDeviceQueueCreateInfo> q2(1, qs[1]);
    q2[0].queueCount = 1; q2[0].pQueuePriorities = &one;
    GfxQueueRequest r2;
    CHECK(!addGraphicsQueue(q2, pr, fams, 3, 0, r2));
    // family full
    fams[0].queueCount = 1;
    std::vector<VkDeviceQueueCreateInfo> q3(2, qs[0]);
    q3[1].queueFamilyIndex = 0; q3[0].queueCount = q3[1].queueCount = 1;
    q3[0].pQueuePriorities = q3[1].pQueuePriorities = &one;
    GfxQueueRequest r3;
    CHECK(!addGraphicsQueue(q3, pr, fams, 3, 2, r3));
  }
  // release after a fatal error: only once gamescope's in-flight composites retired
  CHECK(!releaseDue(0, 4));
  CHECK(!releaseDue(6, 4));
  CHECK(releaseDue(7, 4));
  CHECK(releaseDue(5, 2));
  std::printf("%s\n", fails ? "FAILED" : "ok");
  return fails ? 1 : 0;
}

// SPDX-License-Identifier: MIT-0
// Pure-logic tests for the motion provider (no GPU).
#include <cmath>
#include <cstdio>
#include <cstring>

#include "motion_math.h"
#include "refrakt/motion/motion_layer.h"

using namespace refrakt::motion;

static int g_fail = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                          \
    }                                                                    \
  } while (0)
static bool near(float a, float b, float e = 1e-4f) { return std::fabs(a - b) <= e; }

static void testParabola() {
  // Samples of (x - 0.3)^2 at -1, 0, 1 -> minimum at 0.3.
  auto q = [](float x) { return (x - 0.3f) * (x - 0.3f); };
  CHECK(near(parabolaOffset(q(-1), q(0), q(1)), 0.3f));
  CHECK(near(parabolaOffset(1, 1, 1), 0.0f));          // flat
  CHECK(near(parabolaOffset(0, 1, 0), 0.0f));          // concave
  CHECK(parabolaOffset(0, 0.1f, 10) <= -0.0f);
  CHECK(parabolaOffset(10, 0, 0.0001f) <= 0.5f);
}

static void testConsistency() {
  CHECK(near(consistencyConfidence(3, -2, -3, 2), 1.0f));
  CHECK(consistencyConfidence(3, 0, 3, 0) == 0.0f);
  float c = consistencyConfidence(10, 0, -9.9f, 0);
  CHECK(c > 0.9f && c < 1.0f);
}

static void testDims() {
  CHECK((lumaDim({3840, 2160}, 2) == Dim{1920, 1080}));
  CHECK((lumaDim({3840, 2160}, 4) == Dim{960, 540}));
  CHECK((lumaDim({5, 3}, 4) == Dim{2, 1}));
  auto p = pyramidDims({1920, 1080});
  CHECK(p.size() == 6);
  CHECK((p.back() == Dim{60, 34}));
  auto p4 = pyramidDims({960, 540});
  CHECK(p4.size() == 5);
  CHECK((blockGrid({1920, 1080}, 8) == Dim{240, 135}));
  CHECK((nvofGrid({1921, 1080}, 4) == Dim{481, 270}));
  CHECK(near(sfixed5ToFloat(-48), -1.5f));
}

static void testArgmin() {
  int r = 2;
  std::vector<float> sad(25);
  // bowl centred at (1.25, -0.5)
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx)
      sad[candIndex(dx, dy, r)] = (dx - 1.25f) * (dx - 1.25f) + (dy + 0.5f) * (dy + 0.5f) + 1;
  Vec2 v = refineArgmin(sad, r);
  CHECK(near(v.x, 1.25f, 1e-3f));
  CHECK(std::fabs(v.y + 0.5f) <= 0.5f + 1e-3f);
}

static DeviceCaps nvCaps() {
  DeviceCaps c;
  c.extensions = {"VK_NV_optical_flow", "VK_KHR_synchronization2", "VK_KHR_timeline_semaphore",
                  "VK_KHR_format_feature_flags2", "VK_KHR_swapchain"};
  VkQueueFamilyProperties gfx{VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 16, 64, {1, 1, 1}};
  VkQueueFamilyProperties of{VK_QUEUE_OPTICAL_FLOW_BIT_NV, 1, 0, {1, 1, 1}};
  c.queueFamilies = {gfx, of};
  c.opticalFlowFeature = true;
  c.apiVersion = VK_API_VERSION_1_3;
  return c;
}

static bool hasName(const VkDeviceCreateInfo* ci, const char* n) {
  for (uint32_t i = 0; i < ci->enabledExtensionCount; ++i)
    if (!std::strcmp(ci->ppEnabledExtensionNames[i], n)) return true;
  return false;
}

static void testPatch() {
  float prio = 1.0f;
  VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  q.queueFamilyIndex = 0;
  q.queueCount = 1;
  q.pQueuePriorities = &prio;
  const char* exts[] = {"VK_KHR_swapchain"};
  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkDeviceCreateInfo in{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  in.pNext = &v12;
  in.queueCreateInfoCount = 1;
  in.pQueueCreateInfos = &q;
  in.enabledExtensionCount = 1;
  in.ppEnabledExtensionNames = exts;

  DeviceCreatePatch p;
  const VkDeviceCreateInfo* out = p.applyWith(in, nvCaps());
  CHECK(p.modified() && p.opticalFlowEnabled());
  CHECK(out != &in);
  CHECK(p.ofQueueFamily() == 1 && p.ofQueueIndex() == 0);
  CHECK(out->queueCreateInfoCount == 2);
  CHECK(out->pQueueCreateInfos[1].queueFamilyIndex == 1);
  CHECK(hasName(out, "VK_NV_optical_flow") && hasName(out, "VK_KHR_swapchain"));
  CHECK(v12.timelineSemaphore == VK_TRUE);  // widened in place
  // Chain: OF features prepended, v12 kept, no timeline struct, no sync2 feature
  // (enabling it changes VVL layout tracking of foreign acquires; not needed).
  bool sawOf = false, sawSync2 = false, sawTimeline = false, sawV12 = false;
  for (auto* s = static_cast<const VkBaseInStructure*>(out->pNext); s; s = s->pNext) {
    sawOf |= s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV;
    sawSync2 |= s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sawTimeline |= s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    sawV12 |= s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  }
  CHECK(sawOf && !sawSync2 && !sawTimeline && sawV12);

  // App already uses the OF family -> one extra queue in the same create info.
  VkDeviceQueueCreateInfo qs[2] = {q, q};
  qs[1].queueFamilyIndex = 1;
  in.pQueueCreateInfos = qs;
  in.queueCreateInfoCount = 2;
  DeviceCaps caps = nvCaps();
  caps.queueFamilies[1].queueCount = 2;
  DeviceCreatePatch p2;
  out = p2.applyWith(in, caps);
  CHECK(p2.opticalFlowEnabled() && p2.ofQueueIndex() == 1);
  CHECK(out->queueCreateInfoCount == 2 && out->pQueueCreateInfos[1].queueCount == 2);
  // ... but not when the family is exhausted.
  caps.queueFamilies[1].queueCount = 1;
  DeviceCreatePatch p3;
  CHECK(p3.applyWith(in, caps) == &in && !p3.opticalFlowEnabled());

  // No extension -> untouched.
  DeviceCaps none = nvCaps();
  none.extensions = {"VK_KHR_swapchain"};
  DeviceCreatePatch p4;
  CHECK(p4.applyWith(in, none) == &in && !p4.modified());
}

static void testNvofSettings() {
  constexpr uint32_t all = 1 | 2 | 4 | 8;
  CHECK(chooseNvofGrid(1, all) == 1 && chooseNvofGrid(8, all) == 8);
  CHECK(chooseNvofGrid(1, 4 | 8) == 4);   // unsupported -> 4
  CHECK(chooseNvofGrid(3, all) == 4 && chooseNvofGrid(0, all) == 4 && chooseNvofGrid(16, all) == 4);
  CHECK(parsePerfLevel(nullptr) == 2 && parsePerfLevel("slow") == 1 && parsePerfLevel("FAST") == 3);
  CHECK(parsePerfLevel("medium") == 2 && parsePerfLevel("bogus") == 2 && parsePerfLevel("slower") == 2);
  CHECK(!std::strcmp(perfName(1), "slow") && !std::strcmp(perfName(3), "fast"));
  CHECK(parseFlag("0", true) == false && parseFlag("1", false) == true);
  CHECK(parseFlag(nullptr, true) && !parseFlag("", false) && parseFlag("?", true));
}

static void testSessions() {
  for (bool hints : {false, true}) {
    for (uint32_t c = 0; c < 2; ++c) {
      uint32_t f = fwdSession(c, hints), b = bwdSession(c, hints);
      CHECK(f < nvofSessionCount(hints) && b < nvofSessionCount(hints) && f != b);
      // forward: input = current slot c, reference = previous; backward the reverse.
      CHECK(sessionInputSlot(f) == c);
      CHECK(sessionInputSlot(b) == 1 - c);
    }
  }
  // With hints every session keeps one role across parities.
  CHECK(fwdSession(0, true) != fwdSession(1, true) && bwdSession(0, true) != bwdSession(1, true));
  CHECK(bwdSession(0, true) >= 2 && bwdSession(1, true) >= 2);
  // Without hints session k is forward at parity k and backward at parity 1-k.
  CHECK(bwdSession(0, false) == fwdSession(1, false) && bwdSession(1, false) == fwdSession(0, false));
}

static void testConfidenceAndSmoothing() {
  CHECK(textureConfidence(0, 0, 0, 0.008f, 0.03f) == 0.0f);                 // flat
  CHECK(textureConfidence(0.01f, 0, 0.01f, 0.008f, 0.03f) == 1.0f);         // corner-like texture
  float edge = textureConfidence(0.005f, 0, 0.0f, 0.008f, 0.03f);             // single edge
  CHECK(edge > 0.0f && edge < 1.0f);
  // Rotation invariance of the eigenvalues.
  CHECK(near(textureConfidence(0.0005f, 0.0005f, 0.0005f, 0.008f, 0.03f),
             textureConfidence(0.001f, 0.0f, 0.0f, 0.008f, 0.03f)));
  CHECK(costConfidence(0, 128) == 1.0f && costConfidence(200, 128) == 0.0f &&
        near(costConfidence(64, 128), 0.5f));
  // Confident vector kept, unconfident replaced by its confident neighbourhood.
  std::vector<WeightedVec> nb = {{2, 0, 1}, {2, 0, 1}, {2, 0, 1}};
  Vec2 keep = smoothVector({10, 5}, 1.0f, nb, {0, 0}, 0.05f);
  CHECK(near(keep.x, 10) && near(keep.y, 5));
  Vec2 repl = smoothVector({10, 5}, 0.0f, nb, {2, 0}, 0.05f);
  CHECK(near(repl.x, 2) && near(repl.y, 0));
  // No confident neighbours -> global motion.
  Vec2 glob = smoothVector({10, 5}, 0.0f, {{0, 0, 0}}, {3, -1}, 0.05f);
  CHECK(near(glob.x, 3) && near(glob.y, -1));
  // Nothing at all -> unchanged.
  Vec2 none = smoothVector({10, 5}, 0.0f, {}, {0, 0}, 0.0f);
  CHECK(near(none.x, 10) && near(none.y, 5));
  Vec2 half = smoothVector({4, 0}, 0.5f, {{0, 0, 0.5f}}, {0, 0}, 0.0f);
  CHECK(near(half.x, 3.0f));  // avg 2, mix(2, 4, 0.5)
}

int main() {
  testNvofSettings();
  testSessions();
  testConfidenceAndSmoothing();
  testParabola();
  testConsistency();
  testDims();
  testArgmin();
  testPatch();
  if (g_fail) std::fprintf(stderr, "%d check(s) failed\n", g_fail);
  else std::printf("motion tests: ok\n");
  return g_fail ? 1 : 0;
}

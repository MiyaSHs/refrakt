// SPDX-License-Identifier: MIT-0
// Pure-logic tests for the latency module (no GPU, no window).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "refrakt/latency/device_ext.h"
#include "refrakt/latency/frame_gate.h"
#include "refrakt/latency/frame_limiter.h"
#include "refrakt/latency/mode.h"
#include "refrakt/latency/nv_low_latency.h"

using namespace refrakt::latency;

static int g_fail = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) { std::fprintf(stderr, "%s:%d CHECK(%s)\n", __FILE__, __LINE__, #c); ++g_fail; } \
  } while (0)

static void testMode() {
  CHECK(parseMode("off") == Mode::Off);
  CHECK(parseMode("  Limiter ") == Mode::Limiter);
  CHECK(parseMode("NV_SLEEP") == Mode::NvSleep);
  CHECK(parseMode("reflex") == Mode::NvSleep);
  CHECK(!parseMode("bogus"));
  CHECK(modeName(Mode::NvSleep) == "nv_sleep");

  auto p = makePlan(Mode::Off, 60, true);
  CHECK(!p.useLimiter && !p.useNvSleep && p.effective == Mode::Off);
  p = makePlan(Mode::Limiter, 0, true);
  CHECK(p.effective == Mode::Off && !p.useLimiter);
  p = makePlan(Mode::Limiter, 60, true);
  CHECK(p.useLimiter && p.limiterFps == 60 && !p.useNvSleep);
  p = makePlan(Mode::NvSleep, 60, true);
  CHECK(p.useNvSleep && !p.useLimiter && p.nvMinIntervalUs == 16667);
  p = makePlan(Mode::NvSleep, 0, true);
  CHECK(p.useNvSleep && p.nvMinIntervalUs == 0);
  p = makePlan(Mode::NvSleep, 120, false);
  CHECK(p.effective == Mode::Limiter && p.useLimiter && p.limiterFps == 120);
  p = makePlan(Mode::NvSleep, 0, false);
  CHECK(p.effective == Mode::Off);

  // auto (default)
  CHECK(parseMode("AUTO") == Mode::Auto);
  CHECK(modeName(Mode::Auto) == "auto");
  Context post;  // layer in gamescope: auto = off, a cap still caps
  p = makePlan(Mode::Auto, 0, true, post);
  CHECK(p.effective == Mode::Off && !p.useNvSleep && !p.useGate && !p.afterPresent);
  p = makePlan(Mode::Auto, 90, true, post);
  CHECK(p.effective == Mode::Limiter && p.useLimiter && !p.useGate && !p.afterPresent);
  Context inj;
  inj.injector = true;
  p = makePlan(Mode::Auto, 0, true, inj);  // NVIDIA: driver sleep + queue gate, after the present
  CHECK(p.effective == Mode::NvSleep && p.useNvSleep && p.useGate && p.afterPresent);
  p = makePlan(Mode::NvSleep, 0, true, inj);  // explicit nv_sleep: driver sleep only
  CHECK(p.effective == Mode::NvSleep && p.useNvSleep && !p.useGate);
  p = makePlan(Mode::Auto, 0, false, inj);  // no VK_NV_low_latency2: queue gate
  CHECK(p.effective == Mode::Limiter && p.useGate && !p.useLimiter && p.afterPresent);
  p = makePlan(Mode::Auto, 120, false, inj);
  CHECK(p.useGate && p.useLimiter && p.limiterFps == 120);
  p = makePlan(Mode::Limiter, 0, true, inj);  // explicit limiter in the game: gate
  CHECK(p.effective == Mode::Limiter && p.useGate && !p.useNvSleep);
  p = makePlan(Mode::Off, 0, true, inj);
  CHECK(p.effective == Mode::Off && !p.useGate && !p.afterPresent);
  Context reflex = inj;  // the game does its own Reflex: never a second sleep/gate
  reflex.appOwnsNvLatency = true;
  p = makePlan(Mode::Auto, 0, true, reflex);
  CHECK(p.effective == Mode::Off && !p.useNvSleep && !p.useGate);
  p = makePlan(Mode::NvSleep, 0, true, reflex);
  CHECK(!p.useNvSleep && !p.useGate);
  p = makePlan(Mode::Auto, 60, true, reflex);
  CHECK(p.useLimiter && !p.useNvSleep && !p.useGate);
  CHECK(wantNvExtension(Mode::Auto, inj) && !wantNvExtension(Mode::Auto, post) &&
        !wantNvExtension(Mode::Auto, reflex) && wantNvExtension(Mode::NvSleep, post) &&
        !wantNvExtension(Mode::Off, inj));
}

static void testSchedule() {
  LimiterSchedule s;
  CHECK(s.next(1000) == 1000);  // disabled
  s.setInterval(100);
  CHECK(s.next(1000) == 1000);  // first frame anchors, no wait
  CHECK(s.deadline == 1100);
  CHECK(s.next(1050) == 1100);  // early -> wait until deadline
  CHECK(s.deadline == 1200);
  CHECK(s.next(1250) == 1200);  // slightly late -> no wait, keep cadence
  CHECK(s.deadline == 1300);
  CHECK(s.next(1500) == 1500);  // >1 interval late -> re-anchor
  CHECK(s.deadline == 1600);
}

static void testStats() {
  IntervalStats st;
  CHECK(st.percentile(0.5) == 0);
  for (int i = 1; i <= 100; ++i) st.push(i);
  CHECK(st.count() == 100);
  CHECK(st.percentile(0.0) == 1);
  CHECK(st.percentile(1.0) == 100);
  Nanos p50 = st.percentile(0.5);
  CHECK(p50 == 50 || p50 == 51);
  CHECK(st.meanNs() == 50.5);
  for (int i = 0; i < 1000; ++i) st.push(7);
  CHECK(st.count() == IntervalStats::kCap && st.percentile(0.99) == 7);
}

static void testLimiterTiming() {
  // Short real-clock smoke test: 500 fps for 50 frames ~ 100 ms.
  FrameLimiter lim;
  lim.setTarget(500);
  const Nanos t0 = monotonicNowNs();
  for (int i = 0; i < 51; ++i) lim.waitBeforePresent();
  const double ms = double(monotonicNowNs() - t0) / 1e6;
  CHECK(ms > 95 && ms < 140);
  auto s = lim.stats();
  CHECK(s.frames == 51);
  CHECK(s.intervalP50Ms > 1.9 && s.intervalP50Ms < 2.2);
  std::printf("limiter: p50 %.3f ms p99 %.3f ms overshoot p99 %.1f us mean fps %.1f\n",
              s.intervalP50Ms, s.intervalP99Ms, s.overshootP99Us, s.meanFps);
  lim.setTarget(0);
  CHECK(!lim.enabled());
}

static void testDevicePatch() {
  std::vector<VkExtensionProperties> avail(2);
  std::strcpy(avail[0].extensionName, VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
  std::strcpy(avail[1].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  const char* req[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

  VkDeviceCreateInfo in{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  in.enabledExtensionCount = 1;
  in.ppEnabledExtensionNames = req;
  {
    DeviceCreatePatch p;
    auto* out = p.apply(in, avail, true);
    CHECK(p.modified() && p.nvLowLatency2Enabled());
    CHECK(out->enabledExtensionCount == 2);
    CHECK(std::strcmp(out->ppEnabledExtensionNames[1], VK_NV_LOW_LATENCY_2_EXTENSION_NAME) == 0);
    auto* tl = static_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures*>(out->pNext);
    CHECK(tl && tl->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES &&
          tl->timelineSemaphore);
    CHECK(in.enabledExtensionCount == 1);  // original untouched
  }
  {
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkDeviceCreateInfo in2 = in;
    in2.pNext = &v12;
    DeviceCreatePatch p;
    auto* out = p.apply(in2, avail, true);
    CHECK(out->pNext == &v12 && v12.timelineSemaphore == VK_TRUE);
  }
  {
    DeviceCreatePatch p;
    CHECK(p.apply(in, avail, false) == &in && !p.nvLowLatency2Enabled());
    std::vector<VkExtensionProperties> none(1);
    std::strcpy(none[0].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    CHECK(p.apply(in, none, true) == &in && !p.nvLowLatency2Enabled());
  }
  {
    // The app enables VK_NV_low_latency2 itself (its own Reflex): untouched, not ours.
    const char* req2[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_NV_LOW_LATENCY_2_EXTENSION_NAME};
    VkDeviceCreateInfo in3 = in;
    in3.enabledExtensionCount = 2;
    in3.ppEnabledExtensionNames = req2;
    DeviceCreatePatch p;
    CHECK(p.apply(in3, avail, true) == &in3 && !p.nvLowLatency2Enabled() &&
          p.appEnablesNvLowLatency2() && !p.modified());
  }
  {
    VkSwapchainCreateInfoKHR sc{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    SwapchainCreatePatch sp;
    auto* out = sp.apply(sc);
    auto* l = static_cast<const VkSwapchainLatencyCreateInfoNV*>(out->pNext);
    CHECK(l && l->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV &&
          l->latencyModeEnable && l->pNext == nullptr);
  }
}

// ---- fake driver for NvLowLatency ----
static uint64_t g_signaled = 0, g_waitedFor = 0;
static VkLatencySleepModeInfoNV g_mode{};
static VKAPI_ATTR VkResult VKAPI_CALL fSetMode(VkDevice, VkSwapchainKHR, const VkLatencySleepModeInfoNV* i) {
  g_mode = *i;
  return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL fSleep(VkDevice, VkSwapchainKHR, const VkLatencySleepInfoNV* i) {
  g_signaled = i->value;
  return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL fCreateSem(VkDevice, const VkSemaphoreCreateInfo* ci,
                                                 const VkAllocationCallbacks*, VkSemaphore* s) {
  auto* t = static_cast<const VkSemaphoreTypeCreateInfo*>(ci->pNext);
  if (!t || t->semaphoreType != VK_SEMAPHORE_TYPE_TIMELINE) return VK_ERROR_UNKNOWN;
  *s = reinterpret_cast<VkSemaphore>(uintptr_t(0x1234));
  return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL fDestroySem(VkDevice, VkSemaphore, const VkAllocationCallbacks*) {}
static VKAPI_ATTR VkResult VKAPI_CALL fWait(VkDevice, const VkSemaphoreWaitInfo* w, uint64_t) {
  g_waitedFor = w->pValues[0];
  return g_waitedFor <= g_signaled ? VK_SUCCESS : VK_TIMEOUT;
}

// ---- fake driver for FrameGate ----
static int g_submits = 0, g_waits = 0;
static VkFence g_lastWaited = VK_NULL_HANDLE;
static VkResult g_waitResult = VK_SUCCESS;
static VKAPI_ATTR VkResult VKAPI_CALL gSubmit(VkQueue, uint32_t n, const VkSubmitInfo*, VkFence f) {
  ++g_submits;
  return n == 0 && f ? VK_SUCCESS : VK_ERROR_UNKNOWN;
}
static uintptr_t g_nextFence = 0x100;
static VKAPI_ATTR VkResult VKAPI_CALL gCreateFence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                                                   VkFence* f) {
  *f = reinterpret_cast<VkFence>(g_nextFence++);
  return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL gDestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*) {}
static VKAPI_ATTR VkResult VKAPI_CALL gWait(VkDevice, uint32_t, const VkFence* f, VkBool32, uint64_t) {
  ++g_waits;
  g_lastWaited = *f;
  return g_waitResult;
}
static VKAPI_ATTR VkResult VKAPI_CALL gReset(VkDevice, uint32_t, const VkFence*) { return VK_SUCCESS; }

static void testGate() {
  FrameGateFns fns{gSubmit, gCreateFence, gDestroyFence, gWait, gReset};
  FrameGate g;
  VkDevice dev = reinterpret_cast<VkDevice>(uintptr_t(0x10));
  VkQueue q = reinterpret_cast<VkQueue>(uintptr_t(0x20));
  CHECK(!g.afterPresent(q));  // not initialised
  const uintptr_t first = g_nextFence;
  CHECK(g.init(dev, fns) && g.ready());
  CHECK(g.afterPresent(q, 1) && g_submits == 1 && g_waits == 0);  // frame 0: nothing older
  CHECK(g.afterPresent(q, 1) && g_waits == 1);                    // frame 1 waits for frame 0
  CHECK(g_lastWaited == reinterpret_cast<VkFence>(first));
  CHECK(g.afterPresent(q, 1) && g_lastWaited == reinterpret_cast<VkFence>(first + 1));
  for (int i = 0; i < 10; ++i) CHECK(g.afterPresent(q, 2));  // ring reuse, deeper
  g_waitResult = VK_TIMEOUT;
  CHECK(!g.afterPresent(q, 1));  // fail-open: the caller stops using the gate
  g_waitResult = VK_SUCCESS;
  g.destroy();
  CHECK(!g.ready());
}

static void testNv() {
  NvLowLatencyFns f;
  f.setLatencySleepModeNV = fSetMode;
  f.latencySleepNV = fSleep;
  f.createSemaphore = fCreateSem;
  f.destroySemaphore = fDestroySem;
  f.waitSemaphores = fWait;
  auto dev = reinterpret_cast<VkDevice>(uintptr_t(1));
  auto sc = reinterpret_cast<VkSwapchainKHR>(uintptr_t(2));
  NvLowLatency nv;
  CHECK(!nv.init(dev, f, false));
  CHECK(nv.init(dev, f, true) && nv.available());
  CHECK(nv.sleep(sc) == VK_SUCCESS && g_waitedFor == 0);  // no mode set -> no-op
  CHECK(nv.setMode(sc, NvSleepMode{true, true, 16667}) == VK_SUCCESS);
  CHECK(g_mode.lowLatencyMode && g_mode.lowLatencyBoost && g_mode.minimumIntervalUs == 16667);
  CHECK(nv.sleep(sc) == VK_SUCCESS && g_waitedFor == 1);
  CHECK(nv.sleep(sc) == VK_SUCCESS && g_waitedFor == 2);
  nv.disable(sc);
  CHECK(!g_mode.lowLatencyMode);
  CHECK(nv.sleep(sc) == VK_SUCCESS && g_waitedFor == 2);
  nv.destroy();
  CHECK(!nv.available());
}

int main() {
  testMode();
  testSchedule();
  testStats();
  testDevicePatch();
  testNv();
  testGate();
  testLimiterTiming();
  if (g_fail) std::fprintf(stderr, "%d failures\n", g_fail);
  else std::printf("latency tests OK\n");
  return g_fail ? EXIT_FAILURE : EXIT_SUCCESS;
}

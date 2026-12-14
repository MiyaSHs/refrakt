// SPDX-License-Identifier: MIT-0
#include "vk_bridge.h"

#include "refrakt_fx/fx_effect.h"

#include <dlfcn.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <string>

#if __has_include(<refrakt/provider.h>)
#include <refrakt/provider.h>
#endif
#if __has_include(<refrakt/log.h>)
#include <refrakt/log.h>
#define REFRAKT_FX_HAVE_LOG 1
#endif
#if __has_include("dispatch.h")
#include "dispatch.h"
#endif

namespace refrakt::fx {

static std::atomic<PFN_vkGetDeviceProcAddr> g_gdpa{nullptr};
static std::atomic<PFN_vkGetPhysicalDeviceMemoryProperties> g_memprops{nullptr};

void setDeviceProcAddr(PFN_vkGetDeviceProcAddr p) { g_gdpa = p; }
void setPhysicalDeviceMemoryProperties(PFN_vkGetPhysicalDeviceMemoryProperties p) { g_memprops = p; }

template <class D>
static PFN_vkGetDeviceProcAddr probeGdpa(const D* d) {
  if (!d) return nullptr;
  if constexpr (requires { d->GetDeviceProcAddr; }) return reinterpret_cast<PFN_vkGetDeviceProcAddr>(d->GetDeviceProcAddr);
  else if constexpr (requires { d->getDeviceProcAddr; }) return reinterpret_cast<PFN_vkGetDeviceProcAddr>(d->getDeviceProcAddr);
  else if constexpr (requires { d->vkGetDeviceProcAddr; }) return reinterpret_cast<PFN_vkGetDeviceProcAddr>(d->vkGetDeviceProcAddr);
  else if constexpr (requires { d->gdpa; }) return reinterpret_cast<PFN_vkGetDeviceProcAddr>(d->gdpa);
  else if constexpr (requires { d->nextGetDeviceProcAddr; }) return reinterpret_cast<PFN_vkGetDeviceProcAddr>(d->nextGetDeviceProcAddr);
  else return nullptr;
}

template <class D>
static PFN_vkGetPhysicalDeviceMemoryProperties probeMemProps(const D* d) {
  if (!d) return nullptr;
  if constexpr (requires { d->GetPhysicalDeviceMemoryProperties; })
    return reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(d->GetPhysicalDeviceMemoryProperties);
  else if constexpr (requires { d->vkGetPhysicalDeviceMemoryProperties; })
    return reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(d->vkGetPhysicalDeviceMemoryProperties);
  else return nullptr;
}

static void* loaderLib() {
  static void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  return h;
}

bool loadVk(const FrameContext& ctx, Vk& out) {
  PFN_vkGetDeviceProcAddr gdpa = g_gdpa.load();
  PFN_vkGetPhysicalDeviceMemoryProperties memprops = g_memprops.load();
#if __has_include("dispatch.h")
  if (!gdpa) gdpa = probeGdpa(ctx.vk);
  if (!memprops) memprops = probeMemProps(ctx.vk);
#endif
  if (!gdpa && loaderLib()) {
    gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(loaderLib(), "vkGetDeviceProcAddr"));
    if (gdpa) logf(LogLevel::Warn, "fx: using loader vkGetDeviceProcAddr (no dispatch GDPA found)");
  }
  if (!memprops && loaderLib())
    memprops = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        dlsym(loaderLib(), "vkGetPhysicalDeviceMemoryProperties"));
  if (!gdpa || !memprops || !ctx.device) return false;
  out.GetPhysicalDeviceMemoryProperties = memprops;
  bool ok = true;
#define REFRAKT_FX_LOAD(n)                                                         \
  out.n = reinterpret_cast<PFN_vk##n>(gdpa(ctx.device, "vk" #n));                  \
  if (!out.n) { logf(LogLevel::Error, "fx: missing vk" #n); ok = false; }
  REFRAKT_FX_VK_DEVICE_FUNCS(REFRAKT_FX_LOAD)
#undef REFRAKT_FX_LOAD
  return ok;
}

template <class P>
static const ImageRef* providerOutput(P* ps, std::string_view name) {
  if (!ps) return nullptr;
  const Provider* p = nullptr;
  if constexpr (requires { { ps->get(name) } -> std::convertible_to<const Provider*>; })
    p = ps->get(name);
  else if constexpr (requires { { ps->find(name) } -> std::convertible_to<const Provider*>; })
    p = ps->find(name);
  else if constexpr (requires { { ps->lookup(name) } -> std::convertible_to<const Provider*>; })
    p = ps->lookup(name);
  else if constexpr (requires { { ps->get(std::string(name)) } -> std::convertible_to<const Provider*>; })
    p = ps->get(std::string(name));
  if (!p) return nullptr;
  const ImageRef* r = p->output();
  return (r && r->image != VK_NULL_HANDLE && r->view != VK_NULL_HANDLE) ? r : nullptr;
}

const ImageRef* findDepth(const FrameContext& ctx) {
#if __has_include(<refrakt/provider.h>)
  return providerOutput(ctx.providers, "depth");
#else
  (void)ctx;
  return nullptr;
#endif
}

const ImageRef* findMotion(const FrameContext& ctx) {
#if __has_include(<refrakt/provider.h>)
  return providerOutput(ctx.providers, "motion");
#else
  (void)ctx;
  return nullptr;
#endif
}

void logf(LogLevel lvl, const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
#ifdef REFRAKT_FX_HAVE_LOG
  switch (lvl) {
    case LogLevel::Debug: refrakt::log(refrakt::Level::Debug, "%s", buf); break;
    case LogLevel::Info: refrakt::log(refrakt::Level::Info, "%s", buf); break;
    case LogLevel::Warn: refrakt::log(refrakt::Level::Warn, "%s", buf); break;
    case LogLevel::Error: refrakt::log(refrakt::Level::Error, "%s", buf); break;
  }
#else
  static const char* names[] = {"debug", "info", "warn", "error"};
  std::fprintf(stderr, "refrakt[%s] %s\n", names[static_cast<int>(lvl)], buf);
#endif
}

}  // namespace refrakt::fx

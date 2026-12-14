// SPDX-License-Identifier: MIT-0
// Where refrakt sits relative to gamescope's WSI layer (see layer_order.h).
#include "layer_order.h"

#include <dlfcn.h>
#include <link.h>

#include <cstring>

namespace refrakt::layer {
namespace {

constexpr const char* kWsiLib = "gamescope_wsi";

int findWsi(struct dl_phdr_info* info, size_t, void* data) {
  if (info->dlpi_name && std::strstr(info->dlpi_name, kWsiLib)) {
    *static_cast<bool*>(data) = true;
    return 1;
  }
  return 0;
}

bool inWsiLib(const void* fn) {
  Dl_info di{};
  return fn && dladdr(fn, &di) && di.dli_fname && std::strstr(di.dli_fname, kWsiLib);
}

}  // namespace

WsiOrder gamescopeWsiOrder(const VkLayerInstanceLink* ourLink) {
  bool loaded = false;
  dl_iterate_phdr(findWsi, &loaded);
  if (!loaded) return WsiOrder::Absent;
  // ourLink->pfnNextGetInstanceProcAddr is the GIPA of the layer right below
  // us; following pNext walks every layer below (the last one is the loader).
  for (const VkLayerInstanceLink* l = ourLink; l; l = l->pNext)
    if (inWsiLib(reinterpret_cast<const void*>(l->pfnNextGetInstanceProcAddr))) return WsiOrder::Below;
  return WsiOrder::Above;
}

}  // namespace refrakt::layer

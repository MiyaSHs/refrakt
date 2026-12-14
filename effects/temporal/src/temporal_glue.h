// SPDX-License-Identifier: MIT-0
// The ONLY place where the temporal module assumes core/layer APIs that
// docs/contracts.md names but does not spell out (ProviderSet lookup,
// ResourcePool image acquisition, DeviceDispatch member names, log levels).
// If core/layer chose different spellings, fix them here and nowhere else.
#pragma once

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/frame.h>
#include <refrakt/resources.h>

#include <cstdio>

#if __has_include(<refrakt/dispatch.h>)
#include <refrakt/dispatch.h>
#else
#include "dispatch.h"  // layer/dispatch.h (DeviceDispatch)
#endif

#include <string_view>

// Device function call through the layer's dispatch table.
// Assumption: DeviceDispatch has PFN members named without the "vk" prefix
// (CmdDispatch, CreateSampler, ...). Change this macro if not.
#ifndef REFRAKT_VK
#define REFRAKT_VK(table, Fn) ((table)->Fn)
#endif

namespace refrakt::temporal::glue {

// Assumption: ProviderSet::get(std::string_view) -> Provider* (nullptr if absent
// or not valid this frame).
inline const Provider* findProvider(FrameContext& ctx, std::string_view name) {
  return ctx.providers ? ctx.providers->get(name) : nullptr;
}

// Assumption: ResourcePool::image(owner, name, extent, format) -> const ImageRef*
// that persists across frames for the same key (re-created on extent/format
// change), created with STORAGE|SAMPLED usage, colour aspect, 1 mip/layer.
// Fresh images are in VK_IMAGE_LAYOUT_UNDEFINED; we transition them ourselves.
inline const ImageRef* poolImage(FrameContext& ctx, const void* owner, std::string_view name,
                                 VkExtent2D extent, VkFormat format) {
  // Core keys pool images by an owner *string*; derive a unique one per instance.
  char key[40];
  std::snprintf(key, sizeof key, "temporal@%p", owner);
  return ctx.pool ? ctx.pool->image(key, name, extent, format) : nullptr;
}

template <typename... A>
inline void warn(const char* fmt, A... a) { refrakt::log(refrakt::Level::Warn, fmt, a...); }
template <typename... A>
inline void info(const char* fmt, A... a) { refrakt::log(refrakt::Level::Info, fmt, a...); }

}  // namespace refrakt::temporal::glue

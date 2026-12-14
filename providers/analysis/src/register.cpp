// SPDX-License-Identifier: MIT-0
#include <refrakt_analysis/analysis.h>

#include <atomic>

#include "providers.h"

namespace refrakt::analysis {

void registerProviders() {
  static std::atomic<bool> done{false};
  if (done.exchange(true)) return;
  registerProvider("luma_pyramid", [] { return std::make_unique<LumaPyramidProvider>(); });
  registerProvider("scene_cut", [] { return std::make_unique<SceneCutProvider>(); });
  registerProvider("hud_mask", [] { return std::make_unique<HudMaskProvider>(); });
}

namespace {
[[maybe_unused]] const bool g_registered = (registerProviders(), true);
}

}  // namespace refrakt::analysis

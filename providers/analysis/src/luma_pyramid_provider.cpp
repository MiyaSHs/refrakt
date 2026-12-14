// SPDX-License-Identifier: MIT-0
#include "providers.h"

namespace refrakt::analysis {

bool LumaPyramidProvider::init(FrameContext& ctx) {
  pyr_ = LumaPyramid::acquire(ctx);
  return pyr_ != nullptr;
}

void LumaPyramidProvider::record(FrameContext& ctx) { valid_ = pyr_ && pyr_->record(ctx); }

}  // namespace refrakt::analysis

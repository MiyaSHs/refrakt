// SPDX-License-Identifier: MIT-0
// Luma pyramid geometry (pure logic, unit tested).
#pragma once
#include <algorithm>
#include <cstdint>

namespace refrakt::analysis {

struct Extent2 { uint32_t w, h; };

// Level 0 is half the frame resolution (rounded up); further levels follow the Vulkan
// mip rule (max(1, base >> i)) down to 1x1, so the pyramid is one image with mips.
inline Extent2 pyramidBaseExtent(Extent2 frame) {
  return {std::max(1u, (frame.w + 1) / 2), std::max(1u, (frame.h + 1) / 2)};
}

inline Extent2 pyramidLevelExtent(Extent2 frame, uint32_t level) {
  const Extent2 b = pyramidBaseExtent(frame);
  return {std::max(1u, b.w >> level), std::max(1u, b.h >> level)};
}

inline uint32_t pyramidLevelCount(Extent2 frame) {
  const Extent2 b = pyramidBaseExtent(frame);
  uint32_t m = std::max(b.w, b.h), n = 1;
  while (m > 1) { m >>= 1; ++n; }
  return n;
}

// Smallest-index level whose width is <= maxWidth (histogram input for scene_cut).
inline uint32_t pyramidLevelForWidth(Extent2 frame, uint32_t maxWidth) {
  const uint32_t n = pyramidLevelCount(frame);
  for (uint32_t i = 0; i < n; ++i)
    if (pyramidLevelExtent(frame, i).w <= maxWidth) return i;
  return n - 1;
}

inline uint32_t groups(uint32_t n, uint32_t local) { return (n + local - 1) / local; }

}  // namespace refrakt::analysis

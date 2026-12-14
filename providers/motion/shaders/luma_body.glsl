// SPDX-License-Identifier: MIT-0
// Colour -> luma downsample (box filter div x div). Included by luma_*.comp,
// which define COLOR_QUALIFIER (storage format of the working colour image).
#extension GL_GOOGLE_include_directive : require
#include "motion_common.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, COLOR_QUALIFIER) uniform readonly image2D uColor;
layout(set = 0, binding = 1, r16f) uniform writeonly image2D uLuma;      // fallback / refine
layout(set = 0, binding = 2, r8) uniform writeonly image2D uLumaOf;      // NVOF input
layout(push_constant) uniform PC {
  ivec2 srcSize; ivec2 dstSize; int div; int writeOf;
} pc;

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p, pc.dstSize))) return;
  float sum = 0.0;
  int n = 0;
  for (int y = 0; y < pc.div; ++y)
    for (int x = 0; x < pc.div; ++x) {
      ivec2 s = p * pc.div + ivec2(x, y);
      if (any(greaterThanEqual(s, pc.srcSize))) continue;
      sum += lumaOf(clamp(imageLoad(uColor, s).rgb, 0.0, 1.0));
      ++n;
    }
  float l = n > 0 ? sum / float(n) : 0.0;
  imageStore(uLuma, p, vec4(l));
  if (pc.writeOf != 0) imageStore(uLumaOf, p, vec4(l));
}

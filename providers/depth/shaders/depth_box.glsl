// SPDX-License-Identifier: MIT-0
// Box-downscale of the working colour image to one model texel (depth_downscale.comp,
// depth_warp.comp). Needs `uColor` (rgba16f image2D) declared before the include.
// Alpha = sub-texel colour detail: 4 x the largest per-channel standard deviation
// of the taps (fence mesh, wires, foliage the model cannot resolve).
#ifndef DEPTH_BOX_GLSL
#define DEPTH_BOX_GLSL

vec4 boxColor(ivec2 p, ivec2 srcSize, ivec2 dstSize) {
  vec2 scale = vec2(srcSize) / vec2(dstSize);
  ivec2 lo = ivec2(floor(vec2(p) * scale));
  ivec2 hi = max(lo + 1, min(ivec2(ceil(vec2(p + 1) * scale)), srcSize));
  // At most 4x4 taps spread over the footprint (7.4x at 4K -> 518 wide).
  ivec2 n = min(hi - lo, ivec2(4));
  vec3 acc = vec3(0), acc2 = vec3(0);
  for (int j = 0; j < n.y; ++j) {
    for (int i = 0; i < n.x; ++i) {
      ivec2 q = lo + ivec2((vec2(i, j) + 0.5) * vec2(hi - lo) / vec2(n));
      vec3 c = clamp(imageLoad(uColor, min(q, srcSize - 1)).rgb, 0.0, 1.0);
      acc += c;
      acc2 += c * c;
    }
  }
  float inv = 1.0 / float(n.x * n.y);
  vec3 m = acc * inv;
  vec3 sd = sqrt(max(acc2 * inv - m * m, vec3(0.0)));
  return vec4(m, clamp(4.0 * max(sd.r, max(sd.g, sd.b)), 0.0, 1.0));
}

#endif

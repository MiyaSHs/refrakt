// SPDX-License-Identifier: MIT-0
// Shared helpers for the motion provider shaders. Mirrors src/motion_math.h.
#ifndef MOTION_COMMON_GLSL
#define MOTION_COMMON_GLSL

float lumaOf(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

float parabolaOffset(float a, float b, float c) {
  float den = a - 2.0 * b + c;
  if (!(den > 1e-6)) return 0.0;
  return clamp(0.5 * (a - c) / den, -0.5, 0.5);
}

float consistencyConfidence(vec2 f, vec2 b, float alpha, float beta) {
  vec2 e = f + b;
  float tol = alpha * (dot(f, f) + dot(b, b)) + beta;
  return clamp(1.0 - dot(e, e) / tol, 0.0, 1.0);
}

// Mirrors textureConfidence() in src/motion_math.h.
float textureConfidence(float sxx, float sxy, float syy, float lo, float hi) {
  float tr = 0.5 * (sxx + syy);
  float d = sqrt(max(0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy, 0.0));
  float lmax = tr + d, lmin = max(tr - d, 0.0);
  return smoothstep(lo, hi, sqrt(lmin + 0.1 * lmax));
}

// Global-motion buffer (std430), written by gm_sad/gm_pick, read by block_match.
#define GM_MAX_RADIUS 8
#define GM_MAX_CANDS ((2 * GM_MAX_RADIUS + 1) * (2 * GM_MAX_RADIUS + 1))

#endif

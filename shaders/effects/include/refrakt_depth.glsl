// SPDX-License-Identifier: MIT-0
// Helpers for the affine inverse-depth input (uDepth.r). See docs/depth-effects.md.
//
// The depth provider (refraktd, Depth Anything V2 style models) delivers
// relative inverse depth ("disparity"), normalised per frame to 0..1 between
// robust 1st/99th percentiles and smoothed over time: 1 = nearest thing in
// view, 0 = farthest (sky lands at or near 0). Scale and shift are unknown,
// so absolute distance cannot be recovered. Effects assume the frame spans a
// depth ratio `far` (far / near, near = 1):
//   disparity = mix(1/far, 1, invd)  ->  z = 1 / disparity  in [1, far]
// and work in that pseudo view space (SSAO, fog) or directly in inverse depth
// (DoF: the circle of confusion is linear in disparity).
#ifndef REFRAKT_DEPTH_GLSL
#define REFRAKT_DEPTH_GLSL

// Pseudo view distance in [1, far] for an inverse-depth sample.
float rfx_view_z(float invd, float far)
{
    float f = max(far, 1.001);
    return 1.0 / mix(1.0 / f, 1.0, clamp(invd, 0.0, 1.0));
}

// 0 at near, 1 at far (linear in pseudo distance).
float rfx_depth01(float invd, float far)
{
    float f = max(far, 1.001);
    return (rfx_view_z(invd, f) - 1.0) / (f - 1.0);
}

#endif

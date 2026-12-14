// SPDX-License-Identifier: MIT-0
// effects/screenspace: depth -> view space helpers (no bindings), shared by
// refrakt_gtao (through ss_common.glsl) and dlss_dlaa's normals pass.
#ifndef SS_VIEW_GLSL
#define SS_VIEW_GLSL

// ---- depth ------------------------------------------------------------------
// uDepth.r is affine relative inverse depth (1 = near, 0 = far); assume the
// frame spans a depth ratio `far` (docs/depth-effects.md). View z in [1, far].
float ss_view_z(float invd, float far)
{
    float f = max(far, 1.001);
    return 1.0 / mix(1.0 / f, 1.0, clamp(invd, 0.0, 1.0));
}

// View space (XeGTAO convention): x right, y up, z forward (positive depth);
// pos.xy = (ndcToViewMul * uv + ndcToViewAdd) * z with
// ndcToViewMul = (2 tanX, -2 tanY), ndcToViewAdd = (-tanX, tanY).
struct SsCam {
    vec2 mul;
    vec2 add;
};
SsCam ss_cam(float vfovDeg, float aspect)
{
    float ty = tan(radians(clamp(vfovDeg, 20.0, 140.0)) * 0.5);
    float tx = ty * aspect;
    SsCam c;
    c.mul = vec2(2.0 * tx, -2.0 * ty);
    c.add = vec2(-tx, ty);
    return c;
}
vec3 ss_view_pos(SsCam c, vec2 uv, float z) { return vec3((c.mul * uv + c.add) * z, z); }
vec2 ss_project(SsCam c, vec3 p) { return ((p.xy / p.z) - c.add) / c.mul; }

#endif

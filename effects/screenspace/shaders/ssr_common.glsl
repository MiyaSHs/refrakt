// SPDX-License-Identifier: MIT-0
// refrakt_ssr: shared bits of refrakt's own passes around AMD FidelityFX SSSR
// (ssr_prep.comp before it, ssr_apply.comp after it). Push block layout =
// src/ssr_effect.cpp SsrPush; camera convention = src/ssr_logic.h (view x right,
// y up, z forward; SSSR device depth = inverse depth = ca + cb / z).
#ifndef SSR_COMMON_GLSL
#define SSR_COMMON_GLSL

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(push_constant) uniform SsrPush {
    vec2 full;      // full-resolution frame extent
    vec2 invFull;
    vec2 size;      // trace (SSSR render) extent
    vec2 invSize;
    float tx, ty;   // tan of the half FOV
    float ca, cb;   // device depth = ca + cb / z
    uint flags;
    uint frame;
    float p[18];    // pass-specific
} pc;

const uint SSR_FLAG_DEPTHCONF = 1u;   // depth.2 bound (estimated depth)
const uint SSR_FLAG_HUD = 2u;         // hud_mask bound and respected
const uint SSR_FLAG_MOTION = 4u;      // motion provider bound
const uint SSR_FLAG_NORMALS = 8u;     // "normals" provider bound (planned G-buffer normals)
const uint SSR_FLAG_MATERIAL = 16u;   // "material" provider bound (planned roughness / reflectivity)
const uint SSR_FLAG_HDR = 32u;        // working space is linear scRGB
const uint SSR_FLAG_ENGINE = 64u;     // engine depth (no AI-depth heuristics)
const uint SSR_FLAG_GUARD = 128u;     // silhouette guard
bool ssr_flag(uint f) { return (pc.flags & f) != 0u; }

float ssr_view_z(float d) { return pc.cb / max(d - pc.ca, 1e-6); }
vec3 ssr_view_pos(vec2 uv, float d)
{
    float z = ssr_view_z(d);
    return vec3((2.0 * uv.x - 1.0) * pc.tx * z, (1.0 - 2.0 * uv.y) * pc.ty * z, z);
}

float ssr_luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
const float SSR_PAPER_WHITE = 2.5375;  // 203 / 80 nits
vec3 ssr_srgb_to_linear(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
vec3 ssr_linear_to_srgb(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
vec3 ssr_to_linear(vec3 c) { return ssr_flag(SSR_FLAG_HDR) ? max(c, vec3(0.0)) / SSR_PAPER_WHITE : ssr_srgb_to_linear(c); }
vec3 ssr_from_linear(vec3 c) { return ssr_flag(SSR_FLAG_HDR) ? max(c, vec3(0.0)) * SSR_PAPER_WHITE : ssr_linear_to_srgb(c); }
vec3 ssr_saturate(vec3 c)
{
    c = mix(c, vec3(0.0), isnan(c));
    return clamp(c, vec3(0.0), vec3(ssr_flag(SSR_FLAG_HDR) ? 125.0 : 1.0));
}

#endif

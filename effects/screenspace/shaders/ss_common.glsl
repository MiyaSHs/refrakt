// SPDX-License-Identifier: MIT-0
// effects/screenspace: shared pass interface + helpers for refrakt_gtao / refrakt_ssgi.
// Include after `#version 460` and `#extension GL_GOOGLE_include_directive : require`.
//
// Every pass uses one descriptor layout (src/ss_passes.h):
//   bindings 0..3  storage images (outputs; each shader declares its formats)
//   bindings 4..11 combined image samplers (inputs, tIn0..tIn7)
// and one 128-byte push block. Unused bindings hold a dummy image.
#ifndef SS_COMMON_GLSL
#define SS_COMMON_GLSL

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 4) uniform sampler2D tIn0;
layout(set = 0, binding = 5) uniform sampler2D tIn1;
layout(set = 0, binding = 6) uniform sampler2D tIn2;
layout(set = 0, binding = 7) uniform sampler2D tIn3;
layout(set = 0, binding = 8) uniform sampler2D tIn4;
layout(set = 0, binding = 9) uniform sampler2D tIn5;
layout(set = 0, binding = 10) uniform sampler2D tIn6;
layout(set = 0, binding = 11) uniform sampler2D tIn7;

layout(push_constant) uniform SsPush {
    vec2 size;      // output (dispatch) extent in px
    vec2 invSize;
    vec2 full;      // full-resolution frame extent (ctx.color)
    vec2 invFull;
    uint frame;
    uint flags;
    float p[22];    // pass-specific, see each shader
} pc;

// Flags shared by the C++ side (src/ss_logic.h kFlag*).
const uint SS_FLAG_RESET = 1u;      // history invalid (first frame, resize, scene cut)
const uint SS_FLAG_MOTION = 2u;     // motion provider bound
const uint SS_FLAG_CONF = 4u;       // motion confidence bound
const uint SS_FLAG_HUD = 8u;        // hud_mask bound
const uint SS_FLAG_HDR = 16u;       // working space is linear scRGB
const uint SS_FLAG_HALF = 32u;      // trace/AO buffers are at half resolution
const uint SS_FLAG_SMOOTH = 4096u;  // refrakt_gtao: depth smoothed (gtao_smooth.comp); ssgi uses 64..2048

bool ss_coords(out ivec2 px)
{
    px = ivec2(gl_GlobalInvocationID.xy);
    return all(lessThan(px, ivec2(pc.size)));
}

// ---- colour (mirrors refrakt_common.glsl; flag instead of spec constant) ----
float ss_luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 ss_srgb_to_linear(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
vec3 ss_linear_to_srgb(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
bool ss_hdr() { return (pc.flags & SS_FLAG_HDR) != 0u; }
const float SS_PAPER_WHITE = 2.5375;  // 203 / 80 nits
// Working space -> linear light (1 = paper white) and back.
vec3 ss_to_linear(vec3 c) { return ss_hdr() ? max(c, vec3(0.0)) / SS_PAPER_WHITE : ss_srgb_to_linear(c); }
vec3 ss_from_linear(vec3 c) { return ss_hdr() ? max(c, vec3(0.0)) * SS_PAPER_WHITE : ss_linear_to_srgb(c); }
vec3 ss_saturate(vec3 c)
{
    c = mix(c, vec3(0.0), isnan(c));
    return clamp(c, vec3(0.0), vec3(ss_hdr() ? 125.0 : 1.0));
}


// Motion at a lower internal resolution, dilated: the motion (current ->
// previous, full-res px) of the nearest-depth texel in the 3x3 internal-res
// neighbourhood of `px`, so thin foreground keeps its own vector at edges (the
// idea of TAA's nearest-depth dilation; own helper, the temporal module's file
// is not included across module boundaries). `zTex` holds view z at internal
// res (nearest), `mvTex` the motion provider (linear).
vec2 ss_dilated_motion(sampler2D zTex, sampler2D mvTex, ivec2 px, ivec2 size)
{
    float best = 1e30;
    ivec2 bq = px;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            ivec2 q = clamp(px + ivec2(i, j), ivec2(0), size - 1);
            float z = texelFetch(zTex, q, 0).r;
            if (z < best) { best = z; bq = q; }
        }
    return textureLod(mvTex, (vec2(bq) + 0.5) / vec2(size), 0.0).rg;
}

#include "ss_view.glsl"

#endif

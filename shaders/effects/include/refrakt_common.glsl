// SPDX-License-Identifier: MIT-0
// refrakt generic compute effect interface (docs/contracts.md).
// Include after `#version 460` and `#extension GL_GOOGLE_include_directive : require`.
#ifndef REFRAKT_COMMON_GLSL
#define REFRAKT_COMMON_GLSL

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba16f) uniform image2D uColor;   // frame, read/write
layout(set = 0, binding = 1) uniform sampler2D uColorPrev;       // previous input frame
layout(set = 0, binding = 2) uniform sampler2D uDepth;           // R = inverse depth 0..1
layout(set = 0, binding = 3) uniform sampler2D uMotion;          // RG = px offset to prev
layout(set = 0, binding = 4) uniform sampler2D uHudMask;         // R = 1 static overlay
layout(set = 0, binding = 5) uniform sampler2D uSource;          // unmodified input of frame
// Extension (effects with "inputCopy": true in effects.json): snapshot of uColor
// taken right before this dispatch. Needed by any shader that reads neighbouring
// pixels, since in-place neighbourhood reads of uColor race across workgroups.
layout(set = 0, binding = 6) uniform sampler2D uInput;

layout(push_constant) uniform PC {
    vec2 size;
    vec2 invSize;
    float time;
    uint frame;
    float p[16];  // kMaxGenericParams (include/refrakt/effect.h)
} pc;

// Returns false for invocations outside the image. Sets pixel and uv (pixel centre).
bool rfx_coords(out ivec2 px, out vec2 uv)
{
    px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(uColor);
    uv = (vec2(px) + 0.5) / vec2(sz);
    return all(lessThan(px, sz));
}

float rfx_luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 rfx_srgb_to_linear(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 rfx_linear_to_srgb(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

// Working space of uColor (spec constant 100, set by core from FrameContext):
// 0 = SDR display-referred 0..1 (sRGB-encoded), 1 = HDR linear scRGB (BT.709,
// 1.0 = 80 nits, may exceed 1).
//
// Three domains for effect maths (identical in SDR up to the encoding):
//  * working  : what uColor / uInput / uSource hold (see above).
//  * linear   : rfx_to_linear()/rfx_from_linear(). Linear light, 1.0 = SDR /
//               paper white (SDR: sRGB-decoded; HDR: scRGB / paper white),
//               HDR highlights go up to rfx_peak() (> 1). Use for light maths:
//               exposure, bloom, vignette, fog, AO, DoF, tonemapping.
//  * display  : rfx_to_display()/rfx_from_display(). sRGB-encoded linear,
//               paper white = 1.0, HDR highlights stay > 1. Use for perceptual
//               maths: contrast, lift/gamma/gain, sharpening, grain, luma edges.
// Write results with rfx_store(), which clamps to the legal range of the space.
layout(constant_id = 100) const int RFX_WORKING_SPACE = 0;
// HDR peak luminance in nits (spec constant 101; 0 = default 1000 nits).
layout(constant_id = 101) const float RFX_HDR_PEAK_NITS = 0.0;
bool rfx_is_hdr() { return RFX_WORKING_SPACE == 1; }
// SDR reference white in scRGB units (203 nits / 80).
const float RFX_HDR_PAPER_WHITE = 2.5375;
// Largest scRGB value we keep (PQ ceiling, 10000 nits / 80).
const float RFX_SCRGB_MAX = 125.0;

// Peak brightness in the linear domain (1 = paper white): SDR 1, HDR peak/203.
float rfx_peak()
{
    return rfx_is_hdr() ? (RFX_HDR_PEAK_NITS > 0.0 ? RFX_HDR_PEAK_NITS : 1000.0) / 203.0 : 1.0;
}

vec3 rfx_to_linear(vec3 c)
{
    return rfx_is_hdr() ? max(c, vec3(0.0)) / RFX_HDR_PAPER_WHITE : rfx_srgb_to_linear(c);
}
vec3 rfx_from_linear(vec3 c)
{
    return rfx_is_hdr() ? max(c, vec3(0.0)) * RFX_HDR_PAPER_WHITE : rfx_linear_to_srgb(c);
}
// Working colour -> display-referred, roughly 0..1 sRGB-encoded (HDR: scaled to
// paper white, highlights stay > 1). Identity in SDR.
vec3 rfx_to_display(vec3 c)
{
    return rfx_is_hdr() ? rfx_linear_to_srgb(c / RFX_HDR_PAPER_WHITE) : c;
}
vec3 rfx_from_display(vec3 c)
{
    return rfx_is_hdr() ? rfx_srgb_to_linear(c) * RFX_HDR_PAPER_WHITE : c;
}
// Clamp a working-space colour to its legal range (SDR 0..1, HDR 0..10000 nits)
// and scrub NaNs.
vec3 rfx_saturate(vec3 c)
{
    c = mix(c, vec3(0.0), isnan(c));
    return clamp(c, vec3(0.0), vec3(rfx_is_hdr() ? RFX_SCRGB_MAX : 1.0));
}
void rfx_store(ivec2 px, vec3 c, float a) { imageStore(uColor, px, vec4(rfx_saturate(c), a)); }

// PCG-style integer hash -> [0,1)
uint rfx_hash_u(uint v)
{
    v = v * 747796405u + 2891336453u;
    uint w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
float rfx_hash(uvec3 v)
{
    return float(rfx_hash_u(v.x ^ rfx_hash_u(v.y ^ rfx_hash_u(v.z)))) * (1.0 / 4294967296.0);
}

// Interleaved gradient noise (spatial dither), [0,1)
float rfx_ign(vec2 px)
{
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

#endif

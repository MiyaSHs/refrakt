// SPDX-License-Identifier: MIT-0
// refrakt_ssgi shared helpers: flags, packed normals, scene depth ratio state
// and the visibility-bitmask maths (docs/ssgi.md section 2). Mirrors
// src/ssgi_logic.h (unit-tested there). Idea from SSILVB (Therrien et al.
// 2023, paper only) on the GTAO slice integral (Jimenez et al. 2016); written
// from the maths, no code from either sample.
// Include after ss_common.glsl.
#ifndef SSGI_BITMASK_GLSL
#define SSGI_BITMASK_GLSL

const uint SSGI_FLAG_GI = 64u;
const uint SSGI_FLAG_ENGINE = 128u;
const uint SSGI_FLAG_TEMPORAL = 256u;
const uint SSGI_FLAG_NORMALCHK = 512u;
const uint SSGI_FLAG_DEPTHCONF = 1024u;
const uint SSGI_FLAG_GUARD = 2048u;  // far-side silhouette guard (main march)
bool ssgi_flag(uint f) { return (pc.flags & f) != 0u; }

const float SSGI_PI = 3.14159265358979;
const float SSGI_HALF_PI = 1.57079632679490;

// ---- scene depth ratio (1x1 state image: r = ratio this frame, g = ratio of
// the previous frame). p[19] = fallback / user ratio, p[18] > 0.5 = auto.
vec2 ssgi_ratios(sampler2D state)
{
    if (pc.p[18] < 0.5) return vec2(pc.p[19]);
    vec2 r = texelFetch(state, ivec2(0), 0).rg;
    // never written / NaN / Inf / garbage -> fallback (auto target is 8..60,
    // user ratio <= 200); ssgi_logic.h ratioStateValid
    if (!(r.x >= 2.0 && r.x <= 256.0)) return vec2(pc.p[19]);
    return vec2(r.x, (r.y >= 2.0 && r.y <= 256.0) ? r.y : r.x);
}

// ---- AO / GI channel layout ----
// AO+GI: RGBA16F (gi.rgb, ao). AO-only: raw / denoise images are R16F with AO
// in .r (a sampler returns (ao, 0, 0, 1)); the temporal history (RGBA16F)
// stores (ao, 0, 0, ao) so .r works for every AO-only image.
float ssgi_ao(vec4 v) { return ssgi_flag(SSGI_FLAG_GI) ? v.a : v.r; }
vec4 ssgi_empty() { return ssgi_flag(SSGI_FLAG_GI) ? vec4(0.0, 0.0, 0.0, 1.0) : vec4(1.0); }
// non-finite -> fallback (one NaN would otherwise live in the history forever)
bool ssgi_bad(vec4 v) { return any(isnan(v)) || any(isinf(v)); }

// ---- u_eff packed into the z atlas (4 low mantissa bits, written by prep) ----
float ssgi_pack_u(float z, float u)
{
    return uintBitsToFloat((floatBitsToUint(z) & ~15u) | uint(clamp(u, 0.0, 1.0) * 15.0 + 0.5));
}
float ssgi_unpack_u(float z) { return float(floatBitsToUint(z) & 15u) * (1.0 / 15.0); }

// ---- octahedral normal packing (RGBA8 unorm xy) ----
vec2 ssgi_oct_encode(vec3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 e = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return e * 0.5 + 0.5;
}
vec3 ssgi_oct_decode(vec2 e)
{
    e = e * 2.0 - 1.0;
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-n.z, 0.0);
    n.xy += vec2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

// ---- bitmask ----
// GTAO per-side slice integral of cos(t - n)|sin t| from 0 to h.
float ssgi_iarc(float h, float n, float cosN, float sinN) { return (cosN + 2.0 * h * sinN - cos(2.0 * h - n)) * 0.25; }
float ssgi_cum(float h, float n, float cosN, float sinN) { return (h < 0.0 ? -1.0 : 1.0) * ssgi_iarc(h, n, cosN, sinN); }

struct SsgiSlice {
    float n, cosN, sinN;
    float f0, invRange;  // cumulative at the hemisphere start, 1 / total
    float total;         // unoccluded slice weight (before projLen)
};
SsgiSlice ssgi_slice(float n)
{
    SsgiSlice s;
    s.n = n;
    s.cosN = cos(n);
    s.sinN = sin(n);
    s.f0 = ssgi_cum(n - SSGI_HALF_PI, n, s.cosN, s.sinN);
    float f1 = ssgi_cum(n + SSGI_HALF_PI, n, s.cosN, s.sinN);
    s.total = f1 - s.f0;
    s.invRange = 1.0 / max(s.total, 1e-6);
    return s;
}
// Signed angle from the view vector -> sector coordinate in [0,1], uniform in
// the cosine-weighted slice measure (a sector = the same share of visibility).
float ssgi_sector(SsgiSlice s, float theta)
{
    float t = clamp(theta, s.n - SSGI_HALF_PI, s.n + SSGI_HALF_PI);
    return clamp((ssgi_cum(t, s.n, s.cosN, s.sinN) - s.f0) * s.invRange, 0.0, 1.0);
}
uint ssgi_range_mask(int a, int b)
{
    a = clamp(a, 0, 32);
    b = clamp(b, 0, 32);
    if (b <= a) return 0u;
    uint hi = b >= 32 ? 0xffffffffu : ((1u << uint(b)) - 1u);
    uint lo = a >= 32 ? 0xffffffffu : ((1u << uint(a)) - 1u);
    return hi & ~lo;
}
// Same mapping without trigonometry: the angle given with its cosine c and
// signed sine s (the march has c = dot(dir, V) already; cos(2t - n) expands
// into c, s, cos n, sin n). This is what the march uses (ALU-bound pass).
float ssgi_sector_cs(SsgiSlice S, float theta, float c, float s)
{
    if (theta <= S.n - SSGI_HALF_PI) return 0.0;
    if (theta >= S.n + SSGI_HALF_PI) return 1.0;
    float cos2 = 2.0 * c * c - 1.0, sin2 = 2.0 * s * c;
    float iarc = (S.cosN + 2.0 * theta * S.sinN - (cos2 * S.cosN + sin2 * S.sinN)) * 0.25;
    float f = s < 0.0 ? -iarc : iarc;
    return clamp((f - S.f0) * S.invRange, 0.0, 1.0);
}
uint ssgi_bits_x(float x0, float x1) { return ssgi_range_mask(int(round(x0 * 32.0)), int(round(x1 * 32.0))); }

// Bits of the angular interval [a, b] (a <= b), ends rounded.
uint ssgi_bits(SsgiSlice s, float a, float b)
{
    return ssgi_range_mask(int(round(ssgi_sector(s, a) * 32.0)), int(round(ssgi_sector(s, b) * 32.0)));
}

#endif

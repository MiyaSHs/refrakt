// SPDX-License-Identifier: MIT-0
// refrakt_ssgi pass 5-7 (0..3 iterations): edge-aware spatial denoise of both
// channels (docs/ssgi.md section 12). Iteration 0: 3x3 on AO. GI: a-trous
// 5-tap cross with step 1, 2, 4 per iteration (AO every iteration in stable
// mode, no temporal accumulation), doubled where the history is
// short (n < 4: disocclusions blur more; SVGF's history-length idea).
// Weights: depth (loose on AI depth: 0.1 + 0.2 u relative), normal
// (dot^8 by three squarings) and, in GI mode, colour luma (dominant: colour
// edges are more reliable than AI depth edges).
// Compiled twice: ssgi_denoise.comp (AO+GI, RGBA16F out) and
// ssgi_denoise_ao.comp (SSGI_AO_ONLY: R16F out, AO in .r).
// tIn0 = input (gi.rgb, ao | ao; nearest), tIn1 = ngu, tIn2 = zatlas, tIn3 = catlas
// (GI), tIn4 = meta (history length; dummy when no temporal pass).
// out0 = RGBA16F / R16F. p: 0 iteration, 1 meta bound, 2 AO on every iteration (stable mode), 20/21 internal size.
#ifndef SSGI_DENOISE_GLSL
#define SSGI_DENOISE_GLSL
#include "ss_common.glsl"
#include "ssgi_bitmask.glsl"

#if SSGI_AO_ONLY
layout(set = 0, binding = 0, r16f) uniform writeonly image2D oOut;
#else
layout(set = 0, binding = 0, rgba16f) uniform writeonly image2D oOut;
#endif

ivec2 gSize;
float zc, tolc, yc;
vec3 nc;
bool gi, engine;

float weight(ivec2 q)
{
    float z = texelFetch(tIn2, q, 0).r;
    vec4 g = texelFetch(tIn1, q, 0);
    float w = clamp(1.0 - abs(z - zc) / (zc * tolc), 0.0, 1.0);
    float d = max(dot(ssgi_oct_decode(g.xy), nc), 0.0);
    d *= d;
    d *= d;
    w *= d * d;  // dot^8
#if !SSGI_AO_ONLY
    if (gi) w *= exp(-abs(sqrt(max(texelFetch(tIn3, q, 0).a, 0.0)) - yc) * 16.0);
#endif
    return w;
}

void main()
{
    ivec2 px;
    if (!ss_coords(px)) return;
    gSize = ivec2(pc.size);
#if SSGI_AO_ONLY
    gi = false;
#else
    gi = ssgi_flag(SSGI_FLAG_GI);
#endif
    engine = ssgi_flag(SSGI_FLAG_ENGINE);
    int it = int(pc.p[0] + 0.5);
    vec4 c = texelFetch(tIn0, px, 0);
    zc = texelFetch(tIn2, px, 0).r;
    vec4 g = texelFetch(tIn1, px, 0);
    nc = ssgi_oct_decode(g.xy);
    tolc = engine ? 0.05 : 0.1 + 0.2 * g.z;
    yc = gi ? sqrt(max(texelFetch(tIn3, px, 0).a, 0.0)) : 0.0;
    float ao = ssgi_ao(c);
    if (it == 0 || pc.p[2] > 0.5) {  // AO: 3x3
        float sw = 1.0, sa = ao;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                if (i == 0 && j == 0) continue;
                ivec2 q = clamp(px + ivec2(i, j), ivec2(0), gSize - 1);
                float w = weight(q) * ((i == 0 || j == 0) ? 0.6 : 0.36);
                sa += w * ssgi_ao(texelFetch(tIn0, q, 0));
                sw += w;
            }
        ao = sa / sw;
    }
#if SSGI_AO_ONLY
    imageStore(oOut, px, vec4(ao));
#else
    vec4 o = vec4(c.rgb, ao);
    if (gi) {  // GI: a-trous cross
        float n = pc.p[1] > 0.5 ? texelFetch(tIn4, px, 0).g : 0.0;
        int step = (1 << it) * (n < 4.0 ? 2 : 1);
        vec3 sg = c.rgb;
        float sw = 1.0;
        const ivec2 dirs[4] = ivec2[](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
        for (int k = 0; k < 4; ++k) {
            ivec2 q = clamp(px + dirs[k] * step, ivec2(0), gSize - 1);
            float w = weight(q) * 0.6;
            sg += w * texelFetch(tIn0, q, 0).rgb;
            sw += w;
        }
        o.rgb = sg / sw;
    }
    imageStore(oOut, px, o);
#endif
}
#endif

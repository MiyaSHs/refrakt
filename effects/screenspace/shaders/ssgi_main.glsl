// SPDX-License-Identifier: MIT-0
// refrakt_ssgi pass 3: visibility-bitmask horizon march (docs/ssgi.md section 2).
// One march per slice yields AO and (SSGI_GI = 1) one-bounce indirect light
// from this frame's lit colour. Slice setup, sample distribution, MIP choice
// and noise follow XeGTAO (MIT, third_party/xegtao); occlusion is a 32-sector
// bitmask with a finite thickness per sample instead of a single horizon, so
// light passes behind thin objects and unreliable AI-depth samples occlude less.
// Compiled twice: ssgi_main_ao.comp (SSGI_GI 0), ssgi_main_gi.comp (SSGI_GI 1).
// Receiver normals are made in place (docs/ssgi.md section 7): a 3x3 smoothed
// (Gaussian across, sigma = normal_smooth) central difference with a one-sided
// fallback where the two sides differ by > 3x; on AI depth this beats XeGTAO's
// best-of-4 on flat areas. Sample reliability u_eff comes packed in the z atlas
// (ssgi_prefilter.comp).
// GI light is gathered with bilinear lookups from the colour atlas (no 4x4
// blocks from nearest MIP 2 texels) and only from samples that rise above the
// receiver's tangent plane (same-surface rejection: on AI depth a printed
// texture's depth bumps would otherwise light the surface with its own colour).
// tIn0 = zatlas (nearest), tIn1 = motion (linear, GI bounce reprojection),
// tIn2 = catlas (linear, GI), tIn3 = state, tIn4 = previous history (linear,
// GI bounce). out0 = raw RGBA16F (gi.rgb, visibility; AO variant: R16F
// visibility), out1 = ngu RGBA8 (oct normal xy, u_eff, edge) for the later passes.
// p: 0 vfov deg, 1 radius, 2 falloff range, 3 radius multiplier, 4 sample
//    distribution power, 5 thickness (x radius; >= 3.99 = infinite), 6 depth
//    noise (centre bias in inverse-depth units, AI depth; the MIP sampling
//    offset is XeGTAO's constant 3.30), 7 slices, 8 steps per side, 9 noise index, 10/11 min/max
//    screen radius (internal px), 12 GI radius (x radius), 13 occluder
//    confidence, 14 GI bounce, 15 edge fade, 16 sky cutoff (inverse depth),
//    17 normal smoothing sigma (px), 18/19 ratio, 20/21 internal size.
#ifndef SSGI_MAIN_GLSL
#define SSGI_MAIN_GLSL

#extension GL_EXT_control_flow_attributes : require
#include "ss_common.glsl"
#include "gtao_atlas.glsl"
#include "xegtao.glsl"
#include "ssgi_bitmask.glsl"

#if SSGI_GI
layout(set = 0, binding = 0, rgba16f) uniform writeonly image2D oRaw;
#else
layout(set = 0, binding = 0, r16f) uniform writeonly image2D oRaw;
#endif
layout(set = 0, binding = 1, rgba8) uniform writeonly image2D oNgu;

ivec2 gMipSize[5];
ivec2 gMipOrigin[5];

float xe_sample_z(vec2 uv, float mip) { return 0.0; }
vec2 xe_load_ao_edges(ivec2 px) { return vec2(0.0); }

float zat(vec2 uv, int k)
{
    ivec2 t = clamp(ivec2(floor(uv * vec2(gMipSize[k]))), ivec2(0), gMipSize[k] - 1);
    return texelFetch(tIn0, gMipOrigin[k] + t, 0).r;
}

float z0(ivec2 p) { return texelFetch(tIn0, clamp(p, ivec2(0), gMipSize[0] - 1), 0).r; }

// Emitter normal at a sample (GI High+): from the z gradient at its MIP.
vec3 sample_normal(SsCam cam, vec2 suv, int k, float sz)
{
    vec2 ts = 1.0 / vec2(gMipSize[k]);
    vec3 S = ss_view_pos(cam, suv, sz);
    vec3 X = ss_view_pos(cam, suv + vec2(ts.x, 0.0), zat(suv + vec2(ts.x, 0.0), k)) - S;
    vec3 Y = ss_view_pos(cam, suv + vec2(0.0, ts.y), zat(suv + vec2(0.0, ts.y), k)) - S;
    vec3 n = cross(X, Y);
    n *= inversesqrt(max(dot(n, n), 1e-20));
    return dot(n, S) > 0.0 ? -n : n;
}

#if SSGI_GI
vec3 colour_at(vec2 uv, int k)
{
    // bilinear inside MIP k's rectangle of the atlas (clamped half a texel in)
    vec2 ms = vec2(gMipSize[k]);
    vec2 t = clamp(uv * ms, vec2(0.5), ms - 0.5);
    return textureLod(tIn2, (vec2(gMipOrigin[k]) + t) / vec2(textureSize(tIn2, 0)), 0.0).rgb;
}
float edge_fade(vec2 uv)
{
    float d = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    return pc.p[15] > 0.0 ? smoothstep(0.0, pc.p[15], d) : 1.0;
}
#endif

// Sector coordinate of the direction with cosine c to the view vector, on the
// slice side sgn (+1 towards the slice direction, -1 away).
float sector_x(SsgiSlice S, float sgn, float c)
{
    return ssgi_sector_cs(S, sgn * XeGTAO_FastACos(c), c, sgn * sqrt(max(1.0 - c * c, 0.0)));
}

void main()
{
    ivec2 px;
    if (!ss_coords(px)) return;
    for (int k = 0; k < 5; ++k) {
        gMipSize[k] = atlas_mip_size(k);
        gMipOrigin[k] = atlas_mip_origin(k);
    }
    const bool engine = ssgi_flag(SSGI_FLAG_ENGINE);
    float far = ssgi_ratios(tIn3).x;
    float zSky = ss_view_z(max(pc.p[16], 1e-4), far);
    SsCam cam = ss_cam(pc.p[0], pc.size.x / pc.size.y);
    vec2 uv = (vec2(px) + 0.5) * pc.invSize;
    // 3x3 neighbourhood (MIP 0): normal, edge, own u_eff
    float zz[9];
    [[unroll]] for (int j = 0; j < 3; ++j)
        [[unroll]] for (int i = 0; i < 3; ++i) zz[j * 3 + i] = z0(px + ivec2(i - 1, j - 1));
    float z = zz[4];
    float ueff = ssgi_unpack_u(z);
    if (z >= zSky * 0.999) {
        imageStore(oRaw, px, ssgi_empty());
        imageStore(oNgu, px, vec4(0.5, 0.5, 0.0, 0.0));
        return;
    }
    float e = max(max(abs(zz[3] - z), abs(zz[5] - z)), max(abs(zz[1] - z), abs(zz[7] - z))) > 0.05 * z ? 1.0 : 0.0;
    vec3 N;
    {
        vec3 Pp[9];
        [[unroll]] for (int j = 0; j < 3; ++j)
            [[unroll]] for (int i = 0; i < 3; ++i)
                Pp[j * 3 + i] = ss_view_pos(cam, uv + vec2(i - 1, j - 1) * pc.invSize, zz[j * 3 + i]);
        float sig = max(pc.p[17], 0.05);
        float k1 = exp(-0.5 / (sig * sig));
        vec3 dx = vec3(0.0), dy = vec3(0.0);
        float wx = 0.0, wy = 0.0;
        [[unroll]] for (int r = 0; r < 3; ++r) {
            // row r: x difference; column r: y difference. Off-centre rows/columns
            // count k1 and only on the same surface as the centre (10 %)
            float wr = r == 1 ? 1.0 : k1 * (abs(zz[r * 3 + 1] - z) < 0.1 * z ? 1.0 : 0.0);
            vec3 l = Pp[r * 3 + 1] - Pp[r * 3], rr = Pp[r * 3 + 2] - Pp[r * 3 + 1];
            float al = abs(l.z), ar = abs(rr.z);
            dx += wr * ((max(al, ar) > 3.0 * min(al, ar) + 1e-6) ? (al < ar ? l : rr) : 0.5 * (l + rr));
            wx += wr;
            float wc = r == 1 ? 1.0 : k1 * (abs(zz[3 + r] - z) < 0.1 * z ? 1.0 : 0.0);
            vec3 t = Pp[3 + r] - Pp[r], b = Pp[6 + r] - Pp[3 + r];
            float at = abs(t.z), ab = abs(b.z);
            dy += wc * ((max(at, ab) > 3.0 * min(at, ab) + 1e-6) ? (at < ab ? t : b) : 0.5 * (t + b));
            wy += wc;
        }
        N = cross(dx / wx, dy / wy);
        float ln = length(N);
        N = ln > 1e-12 ? N / ln : vec3(0.0, 0.0, -1.0);
        if (dot(N, Pp[4]) > 0.0) N = -N;  // face the camera
    }
    imageStore(oNgu, px, vec4(ssgi_oct_encode(N), ueff, e));
    vec2 pixView = cam.mul * pc.invSize;  // view-space size of one px at z = 1
    // centre bias: a constant step in inverse depth (estimated depth has a
    // roughly constant error there; z = 1 / disparity magnifies it far away),
    // see gtao_main.comp
    float zCen = z * 0.9992;
    if (pc.p[6] > 0.0) zCen = min(zCen, 1.0 / (1.0 / z + pc.p[6] * (1.0 - 1.0 / max(far, 1.001))));
    vec3 P = ss_view_pos(cam, uv, zCen);
    vec3 V = normalize(-P);
#if SSGI_GI
    const vec3 N0 = N;  // unleaned: same-surface test
    // a sample must rise this far above the tangent plane (sine of its
    // elevation) to emit; looser on engine depth (no texture bumps)
    const vec2 planeRise = engine ? vec2(0.03, 0.10) : vec2(0.12, 0.30);
    const bool motionOk = (pc.flags & SS_FLAG_MOTION) != 0u;
#endif
    // uncertain receivers lean their normal towards the viewer
    N = normalize(mix(N, V, 0.5 * ueff));

    // radius: viewspace, clamped to [min, max] screen px
    float pxSize = z * abs(pixView.x);
    float effR = pc.p[1] * pc.p[3];
    float screenR = clamp(effR / pxSize, pc.p[10], max(pc.p[11], pc.p[10]));
    effR = screenR * pxSize;
#if SSGI_GI
    float giR = effR * clamp(pc.p[12], 0.5, 2.0);
    float marchR = max(giR, effR);
#else
    float marchR = effR;
#endif
    float marchPx = marchR / pxSize;
    float aoFalloffRange = max(pc.p[2] * effR, 1e-4);
    float aoFalloffMul = -1.0 / aoFalloffRange;
    float aoFalloffAdd = effR * (1.0 - pc.p[2]) / aoFalloffRange + 1.0;
#if SSGI_GI
    float giFalloffRange = max(pc.p[2] * giR, 1e-4);
    float giFalloffMul = -1.0 / giFalloffRange;
    float giFalloffAdd = giR * (1.0 - pc.p[2]) / giFalloffRange + 1.0;
    const bool normalChk = ssgi_flag(SSGI_FLAG_NORMALCHK);
#endif
    const bool infinite = pc.p[5] >= 3.99;
    // far-side silhouette guard (docs/screenspace.md "AO halos"): a sample
    // nearer than the receiver by more than the radius and 15 % of z, within
    // ~18 deg of the view ray (not a floor / wall rising in a crease), is a
    // silhouette; the side's AO bits gathered before it (ramp / "moat" of
    // estimated depth on the background) are dropped and the side stops
    const bool guard = ssgi_flag(SSGI_FLAG_GUARD);
    const float silGap = max(effR, 0.15 * z);
    float thick = pc.p[5] * effR;
    float occConf = clamp(pc.p[13], 0.0, 1.0);

    float sliceCount = pc.p[7], stepsPerSlice = pc.p[8];
    vec2 noise = XeGTAO_SpatioTemporalNoise(uvec2(px), uint(pc.p[9]));
    float minS = 1.3 / marchPx;
    float visibility = clamp((10.0 - screenR) / 100.0, 0.0, 1.0) * 0.5;  // XeGTAO small-radius fade
    vec3 gi = vec3(0.0);

    for (float slice = 0.0; slice < sliceCount; slice++) {
        float phi = (slice + noise.x) / sliceCount * SSGI_PI;
        float cosPhi = cos(phi), sinPhi = sin(phi);
        vec2 omega = vec2(cosPhi, -sinPhi) * marchPx;
        vec3 dirV = vec3(cosPhi, sinPhi, 0.0);
        vec3 ortho = dirV - dot(dirV, V) * V;
        vec3 axis = normalize(cross(ortho, V));
        vec3 projN = N - axis * dot(N, axis);
        float projLen = length(projN);
        float signN = sign(dot(ortho, projN));
        float cosNorm = clamp(dot(projN, V) / max(projLen, 1e-6), 0.0, 1.0);
        float n = signN * XeGTAO_FastACos(cosNorm);
        SsgiSlice S = ssgi_slice(n);
        float lowCos0 = cos(n + SSGI_HALF_PI), lowCos1 = cos(n - SSGI_HALF_PI);
        uint aoSide[2] = uint[](0u, 0u);
        bool sideDone[2] = bool[](false, false);
        // previous (nearer) sample per side: consecutive samples on one surface
        // occlude the angles between them too (fills the gaps a sparse march
        // leaves between thin slabs; a depth jump > thickness keeps thin
        // objects thin so light still passes behind them)
        float prevZ[2] = float[](-1.0, -1.0), prevXa[2] = float[](0.0, 0.0), prevXf[2] = float[](0.0, 0.0);
#if SSGI_GI
        uint giMask = 0u;
        vec3 giSlice = vec3(0.0);
#endif
        for (float stp = 0.0; stp < stepsPerSlice; stp++) {
            float stepNoise = fract(noise.y + (slice + stp * stepsPerSlice) * 0.6180339887498948482);
            float s = pow((stp + stepNoise) / stepsPerSlice, pc.p[4]) + minS;
            vec2 off = s * omega;
            float offLen = length(off);
            int mip = int(clamp(log2(offLen) - 3.30, 0.0, 3.0) + 0.5);  // u_eff lives in MIPs 0..3
            off = round(off) * pc.invSize;
            // fetch both sides first so the loads are in flight together
            vec2 suvs[2] = vec2[](uv + off, uv - off);
            float szs[2] = float[](zat(suvs[0], mip), zat(suvs[1], mip));
            [[unroll]] for (int side = 0; side < 2; ++side) {
                if (sideDone[side]) continue;
                vec2 suv = suvs[side];
                if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0)))) { prevZ[side] = -1.0; continue; }
                float sz = szs[side];
                if (sz >= zSky * 0.999) { prevZ[side] = -1.0; continue; }  // sky neither occludes nor emits
                if (guard && (z - sz) > silGap && dot(normalize(ss_view_pos(cam, suv, sz) - P), V) > 0.95) {
                    aoSide[side] = 0u;
                    sideDone[side] = true;
                    continue;
                }
                float us = ssgi_unpack_u(sz) * occConf;  // u_eff packed by prep
                if (us > 0.6) { prevZ[side] = -1.0; continue; }  // unreliable sample: no occlusion, no light
                vec3 Sp = ss_view_pos(cam, suv, sz);
                vec3 D = Sp - P;
                float dist = length(D);
                if (dist < 1e-6) continue;
                vec3 Dn = D / dist;
                float sgn = side == 0 ? 1.0 : -1.0;
                float cf = clamp(dot(Dn, V), -1.0, 1.0);
                // back face of the sample: pushed away from the camera by the thickness
                float xb = side == 0 ? 1.0 : 0.0;
                if (!infinite) {
                    // back point = S moved along -V by the thickness (SSILVB's
                    // constant-thickness model): |D - V t|^2 = dist^2 - 2 t dot(D,V) + t^2
                    float t = thick * (1.0 - 0.5 * us);
                    float dv = cf * dist;
                    float cb = (dv - t) * inversesqrt(max(dist * dist - 2.0 * t * dv + t * t, 1e-12));
                    xb = sector_x(S, sgn, clamp(cb, -1.0, 1.0));
                }
                bool cont = prevZ[side] > 0.0 && abs(sz - prevZ[side]) < max(thick, 0.1 * sz);
                prevZ[side] = sz;
                // AO: XeGTAO falloff lowers the front angle towards the hemisphere edge
                float wAo = clamp(dist * aoFalloffMul + aoFalloffAdd, 0.0, 1.0);
                float xa = sector_x(S, sgn, mix(side == 0 ? lowCos0 : lowCos1, cf, wAo));
                float a0 = min(xa, xb), a1 = max(xa, xb);
                if (cont) {
                    a0 = min(a0, prevXa[side]);
                    a1 = max(a1, prevXa[side]);
                }
                prevXa[side] = xa;
                if (wAo > 0.0) aoSide[side] |= ssgi_bits_x(a0, a1);
#if SSGI_GI
                float xf = sector_x(S, sgn, cf);
                float g0 = min(xf, xb), g1 = max(xf, xb);
                if (cont) {
                    g0 = min(g0, prevXf[side]);
                    g1 = max(g1, prevXf[side]);
                }
                prevXf[side] = xf;
                uint bits = ssgi_bits_x(g0, g1);
                uint fresh = bits & ~giMask;
                giMask |= bits;
                if (fresh != 0u) {
                    float wGi = clamp(dist * giFalloffMul + giFalloffAdd, 0.0, 1.0) * (1.0 - us) * edge_fade(suv);
                    wGi *= smoothstep(planeRise.x, planeRise.y, dot(Dn, N0));
                    int cm = clamp(int(log2(max(offLen, 1.0)) - 1.5), 0, 2);
                    vec3 L = colour_at(suv, cm);
                    if (pc.p[14] > 0.0) {
                        // last frame's GI at this sample, reprojected with its motion
                        vec2 puv = motionOk ? suv + textureLod(tIn1, suv, 0.0).xy * pc.invFull : suv;
                        vec3 b = textureLod(tIn4, clamp(puv, vec2(0.0), vec2(1.0)), 0.0).rgb;
                        if (!any(isnan(b)) && !any(isinf(b))) L += pc.p[14] * 0.5 * b;
                    }
                    if (normalChk) wGi *= clamp(dot(sample_normal(cam, suv, mip, sz), -Dn), 0.0, 1.0);
                    giSlice += L * (wGi * float(bitCount(fresh)));
                }
#endif
            }
        }
        projLen = mix(projLen, 1.0, 0.05);  // XeGTAO: slight over-darkening on slopes
        float w = projLen * S.total;
        visibility += w * (1.0 - float(bitCount(aoSide[0] | aoSide[1])) / 32.0);
#if SSGI_GI
        gi += w * giSlice / 32.0;
#endif
    }
    visibility = max(visibility / sliceCount, 0.0);
#if SSGI_GI
    gi /= sliceCount;
#endif
#if SSGI_GI
    imageStore(oRaw, px, vec4(gi, visibility));
#else
    imageStore(oRaw, px, vec4(visibility));
#endif
}

#endif

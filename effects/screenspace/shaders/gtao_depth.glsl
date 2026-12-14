// SPDX-License-Identifier: MIT-0
// refrakt_gtao: depth provider -> inverse depth at the AO resolution (MIP 0
// texel p), shared by the smoothing pass and the prefilter. Full resolution:
// one texel. Half resolution: the 2x2 footprint is averaged when it lies on
// one surface; when it straddles a silhouette (relative z spread > 5 %) the
// farthest sample is kept instead of a blend, which would invent geometry
// between the layers (thin foreground would grow AO rings around itself).
// tex = depth provider (full res, texelFetch); mip0 = AO-res extent.
#ifndef GTAO_DEPTH_GLSL
#define GTAO_DEPTH_GLSL
float gtao_load_inv(sampler2D tex, ivec2 p, vec2 mip0)
{
    ivec2 m = ivec2(pc.full) - 1;
    if (pc.full.x <= mip0.x * 1.5) {
        ivec2 q = clamp(ivec2((vec2(p) + 0.5) * pc.full / mip0), ivec2(0), m);
        return clamp(texelFetch(tex, q, 0).r, 0.0, 1.0);
    }
    ivec2 q = ivec2(floor((vec2(p) + 0.5) * pc.full / mip0 - 0.5));
    float i0 = texelFetch(tex, clamp(q, ivec2(0), m), 0).r;
    float i1 = texelFetch(tex, clamp(q + ivec2(1, 0), ivec2(0), m), 0).r;
    float i2 = texelFetch(tex, clamp(q + ivec2(0, 1), ivec2(0), m), 0).r;
    float i3 = texelFetch(tex, clamp(q + ivec2(1, 1), ivec2(0), m), 0).r;
    float imin = min(min(i0, i1), min(i2, i3)), imax = max(max(i0, i1), max(i2, i3));
    // z spread > 5 %  <=>  imax / imin > 1.05 (z = 1 / affine inverse depth)
    float v = (imax - imin) > 0.05 * max(imin, 1e-6) ? imin : 0.25 * (i0 + i1 + i2 + i3);
    return clamp(v, 0.0, 1.0);
}

// Weight of one tap of the edge-preserving depth smoothing (`depth_smooth`).
// AI depth reaches the effect as R16F upsampled from the model resolution:
// model-texel facets and fp16 terraces (slow inverse-depth ramps quantised to
// 2^-12 steps, i.e. 1-3 px stripes on floors) become stair-stepped normals and
// blocky AO. Gaussian `sigma` px x a range term on the relative inverse-depth
// difference, so silhouettes and sky are never blended. Planes are linear in
// inverse depth: with symmetric tap pairs the filter keeps them exact.
float gtao_smooth_weight(float c, float v, float k, float sigma, float tol)
{
    float r = (v - c) / (tol * max(c, 1e-4));
    float w = exp(-0.5 * (k * k) / (sigma * sigma) - r * r);
    return v > 1e-5 ? w : 0.0;
}
#endif

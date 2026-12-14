// SPDX-License-Identifier: MIT-0
// effects/screenspace: view-space normal from five view-z taps (centre, left,
// right, top, bottom), XeGTAO's edge-aware best-of-4 cross products, facing the
// camera. Used by refrakt_gtao's main pass and by dlss_dlaa's normals guide.
// Include after xegtao.glsl.
#ifndef SS_NORMALS_GLSL
#define SS_NORMALS_GLSL

vec3 ss_normal_from_z(vec2 uv, vec2 invSize, float zc, float zl, float zr, float zt, float zb, XeGtaoConsts c,
                      out vec4 edges)
{
    edges = XeGTAO_CalculateEdges(zc, zl, zr, zt, zb);
    vec3 C = XeGTAO_ComputeViewspacePosition(uv, zc, c);
    vec3 L = XeGTAO_ComputeViewspacePosition(uv + vec2(-1, 0) * invSize, zl, c);
    vec3 R = XeGTAO_ComputeViewspacePosition(uv + vec2(1, 0) * invSize, zr, c);
    vec3 T = XeGTAO_ComputeViewspacePosition(uv + vec2(0, -1) * invSize, zt, c);
    vec3 B = XeGTAO_ComputeViewspacePosition(uv + vec2(0, 1) * invSize, zb, c);
    return XeGTAO_CalculateNormal(edges, C, L, R, T, B);
}

#endif

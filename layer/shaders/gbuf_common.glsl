// SPDX-License-Identifier: MIT-0
// Engine G-buffer decode (injector "normals" / "material" providers, docs/engine-profiles.md).
// Shared by gbuf_fit.comp, gbuf_solve.comp, gbuf_decode.comp.
//
// View space (refrakt's convention, the one refrakt_ssr / GTAO use): x right, y up, z away from
// the camera; a normal facing the camera has z < 0.

layout(push_constant) uniform PC {
    uvec2 size;      // G-buffer (= engine depth) extent
    vec2 tanHalf;    // tan(fov/2) of the assumed camera: x (aspect applied), y
    uint layoutId;   // GBUF_* below
    uint frame;
    float alpha;     // weight of this frame's rotation fit (1 = no temporal smoothing)
    uint nSamples;   // fit samples (gbuf_fit grid)
} pc;

const uint GBUF_UE = 0u;   // Unreal 4/5: A = world normal n*0.5+0.5, B = metallic/specular/roughness/shading model, C = base colour
const uint GBUF_RED = 1u;  // REDengine 4 (Cyberpunk 2077): world normal + metal/rough/class/emissive + base colour

const uint FIT_W = 128u, FIT_H = 72u;

struct FitSample {
    vec4 a;  // engine normal (world space), w = weight (0 = unused)
    vec4 b;  // depth-derived view-space normal
};

// Rotation state (persistent, host visible: the layer logs it).
struct GbufState {
    vec4 r0, r1, r2;  // rows of R (view = R * world)
    vec4 stats;       // x valid (1), y inliers (< 10 deg), z mean inlier angle (deg), w samples used
};

vec3 gbufViewPos(vec2 uv, float inv)
{
    float z = 1.0 / max(inv, 1e-6);
    return vec3((2.0 * uv.x - 1.0) * pc.tanHalf.x * z, (1.0 - 2.0 * uv.y) * pc.tanHalf.y * z, z);
}

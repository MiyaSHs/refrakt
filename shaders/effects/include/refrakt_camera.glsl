// SPDX-License-Identifier: MIT-0
// Engine camera uniforms for generic effects (docs/contracts.md "Camera uniforms",
// include/refrakt/camera.h CameraUbo). Include after refrakt_common.glsl.
// Valid only in injector mode when the engine camera is known (Source games);
// everywhere else flags.x = 0 and effects must keep their depth-only maths.
// World-position reconstruction adapted from Photon (github.com/MiyaSHs/photon,
// MIT-0): ndc = (2u - 1, 1 - 2v, device z), world = invViewProj * ndc.

layout(set = 0, binding = 7, std140) uniform RfxCamera {
    mat4 viewProj;      // clip from world (clip.w = view depth)
    mat4 invViewProj;   // world from clip
    mat4 view;          // view from world: x right, y up, z forward (= view depth)
    mat4 invView;
    mat4 proj;          // clip from view
    mat4 invProj;
    mat4 prevViewProj;  // previous frame's clip from world (= viewProj without RFX_CAM_PREV)
    vec4 eye;           // xyz world eye; w world units per metre (0 unknown)
    vec4 up;            // xyz unit world up (RFX_CAM_UP)
    vec4 forward;       // xyz view forward in world space
    vec4 nearFar;       // x near, y far (0 = infinite), z 1 reversed-Z, w vertical fov (rad)
    vec4 depthDecode;   // device z = x * depth.r + y (RFX_CAM_DEPTH); zw jitter (px)
    uvec4 flags;        // x RFX_CAM_* bits, y frame, z engine (1 Source), w layout version
} uCam;

const uint RFX_CAM_VALID = 1u;  // this frame's camera
const uint RFX_CAM_PREV = 2u;   // prevViewProj is the previous frame's
const uint RFX_CAM_DEPTH = 4u;  // uDepth is the engine depth of this camera (decode exact)
const uint RFX_CAM_UP = 8u;     // up / eye.w (units) known

bool rfx_cam_valid() { return (uCam.flags.x & RFX_CAM_VALID) != 0u; }
// Camera + engine depth + world frame: world positions from uDepth are exact.
bool rfx_cam_world() { return (uCam.flags.x & (RFX_CAM_VALID | RFX_CAM_DEPTH | RFX_CAM_UP)) == (RFX_CAM_VALID | RFX_CAM_DEPTH | RFX_CAM_UP); }

// Device depth (as in the game's depth buffer) of a "depth" provider value.
float rfx_cam_device_z(float invDepth) { return uCam.depthDecode.x * invDepth + uCam.depthDecode.y; }
// Sky / far plane: device z at the far plane (standard Z 1, reversed 0).
bool rfx_cam_is_far(float deviceZ) { return uCam.nearFar.z > 0.5 ? deviceZ <= 1e-6 : deviceZ >= 0.999999; }

// World position of pixel uv (0..1, top-left origin) at device depth z.
vec3 rfx_cam_world_pos_z(vec2 uv, float deviceZ)
{
    vec4 w = uCam.invViewProj * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, deviceZ, 1.0);
    return w.xyz / w.w;
}
vec3 rfx_cam_world_pos(vec2 uv, float invDepth) { return rfx_cam_world_pos_z(uv, rfx_cam_device_z(invDepth)); }

// Unit world-space view ray through uv (eye -> scene).
vec3 rfx_cam_ray(vec2 uv)
{
    vec3 p = rfx_cam_world_pos_z(uv, 0.5);  // any point on the ray in front of the eye
    return normalize(p - uCam.eye.xyz);
}

// uv of a world point in the previous frame (reprojection); false if behind it.
bool rfx_cam_prev_uv(vec3 world, out vec2 uv)
{
    vec4 c = uCam.prevViewProj * vec4(world, 1.0);
    uv = vec2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    return c.w > 0.0;
}

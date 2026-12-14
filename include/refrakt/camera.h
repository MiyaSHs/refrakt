// SPDX-License-Identifier: MIT-0
// Engine camera for effects (docs/contracts.md "Camera uniforms").
//
// When the injector knows the game's camera (engine camera scan, Source
// profile: layer/src/cam_logic.h) it fills a CameraInfo per frame and hangs
// it on FrameContext::camera. The chain packs it into a std140 uniform block
// (CameraUbo) that every generic effect gets at set 0, binding 7
// (shaders/effects/include/refrakt_camera.glsl). Post mode, unknown games and
// frames without a camera: CameraInfo::valid = false (the block is still
// bound, flags = 0) and effects must fall back to their depth-only maths.
//
// Idea and world-position maths adapted from Photon (github.com/MiyaSHs/photon,
// MIT-0): its screen passes get the inverse view-projection, the eye and the
// previous frame's matrix.
//
// Conventions (refrakt clip space, D3D style, what Source gives us):
//   clip = M * (x, y, z, 1) with M row-major here (m[r * 4 + c]);
//   ndc.x = clip.x / clip.w =  2u - 1  (u = 0 left .. 1 right of the frame),
//   ndc.y = clip.y / clip.w =  1 - 2v  (v = 0 top .. 1 bottom),
//   ndc.z = device depth as stored in the game's depth buffer (0..1, reversed or not),
//   clip.w = view depth (distance along the view forward axis, > 0 in front).
// View space: x right, y up, z forward (= view depth), in world units.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace refrakt {

enum class CameraEngine : uint32_t { Unknown = 0, Source = 1, Unreal = 2, RedEngine = 3, Unity = 4 };

// What the layer knows about this frame's camera (pure data, no Vulkan).
struct CameraInfo {
    bool valid = false;      // viewProj is this frame's camera
    bool prevValid = false;  // prevViewProj is the previous presented frame's camera
    // The "depth" provider this frame is the engine depth this camera rendered,
    // so device z = depthScale * depth.r + depthBias is exact (up to R16F).
    bool depthValid = false;
    CameraEngine engine = CameraEngine::Unknown;
    std::array<float, 16> viewProj{};      // clip from world, row-major
    std::array<float, 16> prevViewProj{};  // previous frame's, row-major
    float worldUp[3] = {0.f, 0.f, 0.f};    // unit world up; 0 = unknown (no height effects)
    float unitsPerMeter = 0.f;             // world units per metre; 0 = unknown
    float depthScale = 0.f, depthBias = 0.f;
};

// World up / units of an engine (Source: +z, 1 unit = 0.75 inch = 1.905 cm).
void engineWorldFrame(CameraEngine e, float up[3], float& unitsPerMeter);

// Quantities derived from a perspective view-projection (pure, unit tested).
using Mat4f = std::array<float, 16>;  // row-major
struct CameraDerived {
    bool ok = false;
    Mat4f view{}, invView{};  // view from world, x right / y up / z forward
    Mat4f proj{}, invProj{};  // clip from view
    Mat4f invViewProj{};
    float eye[3] = {0, 0, 0};
    float right[3] = {0, 0, 0}, up[3] = {0, 0, 0}, forward[3] = {0, 0, 0};  // camera axes in world space
    float nearZ = 0, farZ = 0;  // view depth of the near / far planes; farZ 0 = infinite
    bool reversedZ = false;     // device z 1 at the near plane
    float fovY = 0;             // vertical field of view (radians)
};
// Decomposes clip-from-world rows into view and projection: r3 = (forward, -forward.eye),
// r0 / r1 = right / up scaled + an off-centre forward part, r2 = A * r3 + (0, 0, 0, B).
CameraDerived deriveCamera(const Mat4f& viewProj);

bool invert4(const Mat4f& m, Mat4f& out);
Mat4f mul4(const Mat4f& a, const Mat4f& b);

// std140 uniform block, GLSL `RfxCamera` (refrakt_camera.glsl). Matrices are
// column-major (GLSL mat4), so `viewProj * vec4(p, 1)` works in the shader.
struct CameraUbo {
    float viewProj[16];
    float invViewProj[16];
    float view[16];
    float invView[16];
    float proj[16];
    float invProj[16];
    float prevViewProj[16];
    float eye[4];          // xyz world eye, w world units per metre (0 unknown)
    float up[4];           // xyz world up (unit; 0 unknown)
    float forward[4];      // xyz view forward in world space
    float nearFar[4];      // x near, y far (0 = infinite), z 1 = reversed-Z, w vertical fov (rad)
    float depthDecode[4];  // device z = x * depth.r + y; z, w: jitter (px) of this frame
    uint32_t flags[4];     // x: kCamValid | kCamPrevValid | kCamDepthValid | kCamWorldUp; y frame; z engine; w version
};
static_assert(sizeof(CameraUbo) == 7 * 64 + 6 * 16, "std140 layout");
static_assert(offsetof(CameraUbo, eye) == 448 && offsetof(CameraUbo, flags) == 528, "std140 layout");

constexpr uint32_t kCamValid = 1, kCamPrevValid = 2, kCamDepthValid = 4, kCamWorldUp = 8;
constexpr uint32_t kCameraUboVersion = 1;

// Packs `cam` (nullptr = unknown) for frame `frame` with jitter `jit` (px).
// An invalid or non-decomposable camera gives flags.x = 0 and identity matrices.
CameraUbo packCameraUbo(const CameraInfo* cam, uint64_t frame, const float jit[2]);

}  // namespace refrakt

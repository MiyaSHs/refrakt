// SPDX-License-Identifier: MIT-0
// Injector mode, engine camera: pure logic (no Vulkan), unit tested in
// layer/tests/test_cam_logic.cpp.
//
// Finding a D3D9 game's camera view-projection matrix in vertex shader
// constant data (Source engine: cModelViewProj c4..c7, cViewProj c8..c11,
// cModelViewProjZ c12, cViewProjZ c13; SDK 2013 common_vs_fxc.h). HLSL
// `mul(float4 v, float4x4 M)` with the default column-major packing makes
// register i hold the dot-product vector of clip component i, so the 4
// registers are the 4 ROWS of the clip-from-world matrix: r0 -> x, r1 -> y,
// r2 -> z, r3 -> w. A perspective camera has a distinctive signature:
//   r3.xyz = view forward (unit length), r3.w = -dot(forward, eye)  (clip w = view depth)
//   r2 = A * r3 + (0, 0, 0, B)                                       (z affine in view depth)
//   r0.xyz, r1.xyz orthogonal once their forward part is removed     (right / up axes)
// DXVK compacts the constants a shader reads (DXVK 3 static layouts), and
// fxc drops c10 / c6 when the shader overwrites clip z with c13 / c12, so
// the rows can come as (r0, r1, r2, r3) or (r0, r1, r3, rZ): both are tried.
// The main view's matrix is the most frequent one among the draws of the main
// depth pass (cViewProj in every model draw, and cModelViewProj == cViewProj
// in every world-brush draw).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace refrakt::layer::inj {

using Mat4d = std::array<double, 16>;  // row-major: m[r * 4 + c]

// Rows r0..r3 at `v` (16 floats) in clip-row order; true if they look like a
// perspective camera (see above).
bool isPerspectiveRows(const float* r0, const float* r1, const float* r2, const float* r3);

// Scans `nvec4` 16-byte constants for perspective matrices (both row orders).
// Writes up to `max` matches (row-major clip-from-world, floats) and returns
// how many were found.
size_t findViewProj(const float* data, size_t nvec4, std::array<float, 16>* out, size_t max);

// Frequency vote over the matrices found in one frame's main pass.
struct CamVotes {
  static constexpr size_t kMax = 8;
  std::array<std::array<float, 16>, kMax> m{};
  std::array<uint32_t, kMax> n{};
  size_t used = 0;
  uint32_t total = 0;
  void add(const std::array<float, 16>& x);
  void clear() { used = 0, total = 0; }
  // Winner when it has >= minVotes and >= minShare of all votes.
  bool winner(std::array<float, 16>& out, uint32_t minVotes = 3, double minShare = 0.3) const;
};

bool sameMatrix(const std::array<float, 16>& a, const std::array<float, 16>& b);

Mat4d toD(const std::array<float, 16>& f);
Mat4d mul(const Mat4d& a, const Mat4d& b);
bool invert(const Mat4d& m, Mat4d& out);

// Push constants of the reprojection shader (layer/shaders/engine_motion.comp).
// ndc_cur = (2u - 1, 1 - 2v, z, 1) (D3D: y up, z 0..1 as stored in the depth
// buffer); clip_prev ~ M * ndc_cur; view depth of the current point =
// 1 / dot(rCur, ndc_cur); view depth of a previous-frame depth sample =
// 1 / dot(qPrev, ndc_prev).
struct ReprojPC {
  float M[16];
  float rCur[4];
  float qPrev[4];
};
bool makeReproj(const Mat4d& vpCur, const Mat4d& vpPrev, ReprojPC& pc);

// CPU reference of the shader's per-pixel math (tests, offline tools):
// current -> previous offset in pixels for pixel centre (px, py) with raw z.
// Returns false when the point is behind the previous camera.
bool reprojectPixel(const ReprojPC& pc, double w, double h, double px, double py, double z, double& dx,
                    double& dy, double& prevDepth);

// Projection jitter (engine_jitter): Halton(2,3) point `phase` (0-based) of an
// n-phase sequence, centred: offsets in pixels in (-0.5, 0.5). The jitter is
// applied as a framebuffer shift of the 3D draws: the content of a jittered
// frame at pixel p is the unjittered image at p - j (+x right, +y down).
void jitterOffset(uint32_t phase, uint32_t n, float out[2]);

// Make the reprojection consume jittered depth and give UNJITTERED motion:
// jc / jp = jitter (px) of the current / previous frame, (zw, zh) = depth
// (render) extent. The shader output must then get mvOffset (output px, add to
// every vector, camera and optical-flow fallback alike) = (jc - jp) * out / z.
void applyJitter(ReprojPC& pc, const float jc[2], const float jp[2], double zw, double zh);

// Source engine process names (Windows exes under Proton and native Linux builds).
bool isSourceEngineProcess(const char* procName);
// Source processes that get engine-reproject automatically (backend unset/auto): the Windows
// builds under Proton (DXVK 3.x push-data path, validated). Native Linux builds (DXVK 2.3
// descriptor path) are left out: in TF2 the camera paired with the depth was one frame off on
// about a third of moving frames (2026-12-11); they need backend = engine-reproject explicitly.
bool isSourceAutoCameraProcess(const char* procName);

}  // namespace refrakt::layer::inj

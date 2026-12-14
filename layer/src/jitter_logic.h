// SPDX-License-Identifier: MIT-0
// Injector mode, camera jitter policy: pure logic (no Vulkan), unit tested in
// layer/tests/test_jitter_logic.cpp.
//
// 1. Detecting a jitter the game (or a mod such as Photon's TAA) already puts
//    into its projection. A projection jitter of (jx, jy) NDC adds jx * w-row to
//    the clip x row and jy * w-row to the clip y row of clip-from-world (rows
//    r0..r3 as cam_logic.h finds them). With r3.xyz the unit view forward and
//    r0.xyz / r1.xyz otherwise orthogonal to it, the off-centre term is
//    dot(r0.xyz, r3.xyz) / |r3.xyz|^2 (same for y): independent of camera
//    position and rotation, so it can be watched while the camera moves.
//    A constant off-centre (an asymmetric frustum) is not jitter; a sub-pixel
//    term that takes several distinct values in a short window is.
// 2. When refrakt jitters itself (viewport shift, engine_jitter): only with a
//    temporal consumer in the chain, never over a detected game jitter or a
//    game whose own AA is temporal, and with a phase count matched to the
//    upscale factor (DLSS guidance: 8 * (output / render)^2 phases).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace refrakt::layer::inj {

// Off-centre term of a clip-from-world matrix (row-major, rows r0..r3, D3D clip:
// x right, y up) in NDC units. False when r3 is degenerate.
bool projOffCentreNdc(const std::array<float, 16>& m, double out[2]);

// The same matrix with the off-centre removed (r0 -= ox * r3, r1 -= oy * r3):
// the unjittered camera, for reprojection that must not contain the jitter.
std::array<float, 16> stripOffCentre(const std::array<float, 16>& m, const double off[2]);

// NDC off-centre -> refrakt's jitter convention (px of a w x h view, the content at
// pixel p is the unjittered image at p - j, +x right, +y down; FrameContext::jitter).
void offCentreToPx(const double ndc[2], double w, double h, float out[2]);

// Watches the per-frame off-centre (px) of the game's camera and decides whether
// the game jitters on its own. Feed every presented frame (ok = camera found).
class GameJitterDetector {
 public:
  static constexpr size_t kWindow = 32;
  void feed(bool ok, float jx, float jy);
  bool detected() const { return detected_; }
  // Distinct sub-pixel positions seen in the window (a period estimate for the
  // sequence length handed to temporal effects), >= 2 when detected.
  uint32_t phases() const { return phases_; }
  // Frames since the decision last changed.
  uint64_t stableFor() const { return stable_; }
  void reset() { *this = GameJitterDetector{}; }

 private:
  std::array<float, kWindow * 2> s_{};
  std::array<bool, kWindow> ok_{};
  size_t n_ = 0, next_ = 0;
  bool detected_ = false;
  uint32_t phases_ = 0;
  uint32_t quiet_ = 0;  // consecutive windows without jitter evidence while detected
  uint64_t stable_ = 0;
};

// Phases for a given upscale factor (output / render per axis, 1 = DLAA / native AA).
uint32_t jitterPhasesForScale(double scale);

enum class JitterMode { Off, On, Auto };
JitterMode parseJitterMode(const char* s);  // "on/1/true/yes" -> On, "auto"/empty -> Auto, else Off

struct JitterGateIn {
  JitterMode mode = JitterMode::Auto;
  bool temporalConsumer = false;  // a jitter-aware temporal effect is in the active chain
  bool gameJitter = false;        // GameJitterDetector::detected()
  bool gameTemporalAa = false;    // data/game_hints.json aa.has without an off path, or another known TAA
  bool cameraFound = false;       // engine-reproject can remove the jitter this frame
  bool connects = false;          // online: never touch the game's rendering
  bool toggle = true;             // REFRAKT_JITTER_TOGGLE A/B file
};
// Whether refrakt injects its own jitter this frame; `why` gets a short reason.
bool jitterGate(const JitterGateIn& in, const char** why);

}  // namespace refrakt::layer::inj

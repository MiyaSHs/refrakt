// SPDX-License-Identifier: MIT-0
// CPU side of the FSR2 constant buffers used by the "accumulate" effect.
// Layouts mirror the std140 blocks in third_party/fidelityfx/gpu/fsr2/
// ffx_fsr2_callbacks_glsl.h (cbFSR2_t, cbSPD_t); values follow the logic of
// AMD's ffx_fsr2.cpp (MIT), reimplemented here for native-resolution use.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace refrakt::accum {

struct Fsr2Constants {        // std140, 124 bytes
  int32_t renderSize[2];
  int32_t maxRenderSize[2];
  int32_t displaySize[2];
  int32_t inputColorResourceDimensions[2];
  int32_t lumaMipDimensions[2];
  int32_t lumaMipLevelToUse;
  int32_t frameIndex;
  float deviceToViewDepth[4];
  float jitter[2];
  float motionVectorScale[2];
  float downscaleFactor[2];
  float motionVectorJitterCancellation[2];
  float preExposure;
  float previousFramePreExposure;
  float tanHalfFOV;
  float jitterSequenceLength;
  float deltaTime;
  float dynamicResChangeFactor;
  float viewSpaceToMetersFactor;
};
static_assert(offsetof(Fsr2Constants, frameIndex) == 44);
static_assert(offsetof(Fsr2Constants, deviceToViewDepth) == 48);
static_assert(offsetof(Fsr2Constants, jitter) == 64);
static_assert(offsetof(Fsr2Constants, preExposure) == 96);
static_assert(sizeof(Fsr2Constants) == 124);

struct SpdConstants {         // std140
  uint32_t mips;
  uint32_t numWorkGroups;
  uint32_t workGroupOffset[2];
  uint32_t renderSize[2];
};
static_assert(sizeof(SpdConstants) == 24);

constexpr int32_t kShadingChangeMip = 4;   // FFX_FSR2_SHADING_CHANGE_MIP_LEVEL

// Native resolution (render == display), no jitter, inverted (1 = near) depth.
inline Fsr2Constants makeFsr2Constants(uint32_t w, uint32_t h, int32_t frameIndex, float deltaSeconds,
                                       float nearZ = 0.1f, float farZ = 100.0f,
                                       float fovYRad = 1.0471976f) {
  Fsr2Constants c{};
  const int32_t W = int32_t(w), H = int32_t(h);
  c.renderSize[0] = c.maxRenderSize[0] = c.displaySize[0] = c.inputColorResourceDimensions[0] = W;
  c.renderSize[1] = c.maxRenderSize[1] = c.displaySize[1] = c.inputColorResourceDimensions[1] = H;
  c.lumaMipLevelToUse = kShadingChangeMip;
  const float mipDiv = float(2 << kShadingChangeMip);
  c.lumaMipDimensions[0] = int32_t(float(W) / mipDiv);
  c.lumaMipDimensions[1] = int32_t(float(H) / mipDiv);
  c.frameIndex = frameIndex;

  // setupDeviceDepthToViewSpaceDepthParams: inverted, not infinite.
  const float fMin = farZ, fMax = nearZ;  // swapped for inverted depth
  const float fQ = fMax / (fMin - fMax);
  c.deviceToViewDepth[0] = -1.0f * fQ;
  c.deviceToViewDepth[1] = fQ * fMin;
  const float aspect = float(W) / float(std::max(H, 1));
  const float cotHalfFovY = std::cos(0.5f * fovYRad) / std::sin(0.5f * fovYRad);
  c.deviceToViewDepth[2] = aspect / cotHalfFovY;
  c.deviceToViewDepth[3] = 1.0f / cotHalfFovY;

  c.motionVectorScale[0] = 1.0f / float(std::max(W, 1));   // provider motion is in px
  c.motionVectorScale[1] = 1.0f / float(std::max(H, 1));
  c.downscaleFactor[0] = c.downscaleFactor[1] = 1.0f;
  c.preExposure = c.previousFramePreExposure = 1.0f;
  const float fovX = std::atan(std::tan(fovYRad / 2.0f) * aspect) * 2.0f;
  c.tanHalfFOV = std::tan(fovX * 0.5f);
  c.jitterSequenceLength = 8.0f;  // ffxFsr2GetJitterPhaseCount at ratio 1
  c.deltaTime = std::clamp(deltaSeconds, 0.0f, 1.0f);
  c.dynamicResChangeFactor = 0.0f;
  c.viewSpaceToMetersFactor = 1.0f;
  return c;
}

struct SpdSetup {
  uint32_t groupsX, groupsY;
  SpdConstants c;
};

// ffxSpdSetup for rect (0, 0, w, h), automatic mip count.
inline SpdSetup makeSpd(uint32_t w, uint32_t h) {
  SpdSetup s{};
  s.groupsX = (w - 1) / 64 + 1;
  s.groupsY = (h - 1) / 64 + 1;
  s.c.workGroupOffset[0] = s.c.workGroupOffset[1] = 0;
  s.c.numWorkGroups = s.groupsX * s.groupsY;
  s.c.mips = uint32_t(std::min(std::floor(std::log2(float(std::max(w, h)))), 12.0f));
  s.c.renderSize[0] = w;
  s.c.renderSize[1] = h;
  return s;
}

// Mip count of the scene-luminance chain (maxRenderSize / 2, full chain).
inline uint32_t lumaMipLevels(uint32_t w, uint32_t h) {
  uint32_t m = std::max(std::max(w / 2, h / 2), 1u), n = 1;
  while (m > 1) { m >>= 1; ++n; }
  return n;
}

}  // namespace refrakt::accum

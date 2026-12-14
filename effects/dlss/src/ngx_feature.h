// SPDX-License-Identifier: MIT-0
// One NGX DLSS feature instance (Ray Reconstruction "dlssd" or Super Sampling)
// configured as DLAA: render res == output res, jitter 0. outW/outH > render size
// (ngx probe only, upscaler feasibility) creates it with a quality mode instead.
#pragma once

#include "dlss_logic.h"
#include "ngx_runtime.h"

namespace refrakt::dlss {

struct NgxImage {
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 0, height = 0;
  bool readWrite = false;
};

// Optional RR guide buffers (dummy/flat versions are allowed).
struct GuideImages {
  const NgxImage* diffuseAlbedo = nullptr;
  const NgxImage* specularAlbedo = nullptr;
  const NgxImage* normals = nullptr;
  const NgxImage* roughness = nullptr;
  // Camera (dlss_logic.h viewToClipMatrix): 16 floats, row-major; must stay
  // valid for the evaluate call. nullptr = not passed.
  const float* worldToView = nullptr;
  const float* viewToClip = nullptr;
  // "Bias current colour" mask (R > 0: trust the current frame there; dynamic pixels whose
  // motion is not known). Passed to RR and SR. nullptr = none.
  const NgxImage* biasMask = nullptr;
};

enum class FeatureKind { RayReconstruction, SuperSampling };
const char* featureKindName(FeatureKind);
// Reflex 2 Frame Warp: NGX feature 15 (NVSDK_NGX_Feature_Reserved15, "latewarp").
inline constexpr int kNgxFeatureLatewarp = 15;
// "Latewarp.Available=… init=… needsDriver=… minDriver=…" from the core's capability block.
std::string latewarpCapabilitySummary();

class DlaaFeature {
public:
  ~DlaaFeature() { release(); }
  // Records feature creation into `cmd` (NGX may record uploads); submit it.
  NVSDK_NGX_Result create(VkDevice, VkCommandBuffer, FeatureKind, uint32_t w, uint32_t h,
                          bool depthInverted, bool hwDepth, uint32_t outW = 0, uint32_t outH = 0,
                          int perfQuality = -1);
  // Images must be in VK_IMAGE_LAYOUT_GENERAL. Output must be storage-capable.
  // jitterX/Y: NGX Jitter_Offset (px, render res); 0 = unjittered input.
  float jitterX = 0.0f, jitterY = 0.0f;
  NVSDK_NGX_Result evaluate(VkCommandBuffer, const NgxImage& color, const NgxImage& output,
                            const NgxImage& depth, const NgxImage& motion, MvScale,
                            bool reset, float frameTimeMs, const GuideImages* guides);
  void release();
  bool valid() const { return handle_ != nullptr; }
  FeatureKind kind() const { return kind_; }

private:
  NVSDK_NGX_Handle* handle_ = nullptr;
  NVSDK_NGX_Parameter* params_ = nullptr;
  FeatureKind kind_ = FeatureKind::RayReconstruction;
  uint32_t w_ = 0, h_ = 0;
};

// Reads "<feature>.Available" and FeatureInitResult from the capability
// parameters. Returns a short human-readable summary.
std::string capabilitySummary();

}  // namespace refrakt::dlss

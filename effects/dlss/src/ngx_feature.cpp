// SPDX-License-Identifier: MIT-0
#include "ngx_feature.h"

#include <cstdio>

namespace refrakt::dlss {

const char* featureKindName(FeatureKind k) {
  return k == FeatureKind::RayReconstruction ? "dlssd(RayReconstruction)" : "dlss(SuperSampling)";
}

static NVSDK_NGX_Resource_VK toRes(const NgxImage& img) {
  NVSDK_NGX_Resource_VK r{};
  r.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW;
  r.Resource.ImageViewInfo.ImageView = img.view;
  r.Resource.ImageViewInfo.Image = img.image;
  r.Resource.ImageViewInfo.SubresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  r.Resource.ImageViewInfo.Format = img.format;
  r.Resource.ImageViewInfo.Width = img.width;
  r.Resource.ImageViewInfo.Height = img.height;
  r.ReadWrite = img.readWrite;
  return r;
}

NVSDK_NGX_Result DlaaFeature::create(VkDevice dev, VkCommandBuffer cmd, FeatureKind kind,
                                     uint32_t w, uint32_t h, bool depthInverted, bool hwDepth,
                                     uint32_t outW, uint32_t outH, int perfQuality) {
  release();
  NgxCore& c = core();
  NVSDK_NGX_Result r = ngxCall([&] { return c.AllocateParameters(&params_); });
  if (!succeeded(r) || !params_) return r;
  kind_ = kind;
  w_ = w;
  h_ = h;
  NVSDK_NGX_Parameter* p = params_;
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_Width, w);
  p->Set(NVSDK_NGX_Parameter_Height, h);
  p->Set(NVSDK_NGX_Parameter_OutWidth, outW ? outW : w);
  p->Set(NVSDK_NGX_Parameter_OutHeight, outH ? outH : h);
  p->Set(NVSDK_NGX_Parameter_PerfQualityValue,
         perfQuality >= 0 ? perfQuality : static_cast<int>(NVSDK_NGX_PerfQuality_Value_DLAA));
  int flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;  // MVs at render res (== output res)
  if (depthInverted) flags |= NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
  p->Set(NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, flags);
  p->Set(NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects, 0);
  NVSDK_NGX_Feature id = NVSDK_NGX_Feature_SuperSampling;
  if (kind == FeatureKind::RayReconstruction) {
    p->Set(NVSDK_NGX_Parameter_DLSS_Denoise_Mode, static_cast<int>(NVSDK_NGX_DLSS_Denoise_Mode_DLUnified));
    p->Set(NVSDK_NGX_Parameter_DLSS_Roughness_Mode, static_cast<unsigned>(NVSDK_NGX_DLSS_Roughness_Mode_Unpacked));
    p->Set(NVSDK_NGX_Parameter_Use_HW_Depth, static_cast<unsigned>(hwDepth ? 1 : 0));
    id = NVSDK_NGX_Feature_RayReconstruction;
  }
  r = ngxCall([&] { return c.CreateFeature1(dev, cmd, id, p, &handle_); });
  if (!succeeded(r)) handle_ = nullptr;
  return r;
}

NVSDK_NGX_Result DlaaFeature::evaluate(VkCommandBuffer cmd, const NgxImage& color,
                                       const NgxImage& output, const NgxImage& depth,
                                       const NgxImage& motion, MvScale mv, bool reset,
                                       float frameTimeMs, const GuideImages* g) {
  if (!handle_ || !params_) return NVSDK_NGX_Result_FAIL_NotInitialized;
  // NGX keeps the pointers only for the duration of the call.
  NVSDK_NGX_Resource_VK rc = toRes(color), ro = toRes(output), rd = toRes(depth), rm = toRes(motion);
  NVSDK_NGX_Resource_VK ra{}, rs{}, rn{}, rr{}, rb{};
  NVSDK_NGX_Parameter* p = params_;
  p->Set(NVSDK_NGX_Parameter_Color, static_cast<void*>(&rc));
  p->Set(NVSDK_NGX_Parameter_Output, static_cast<void*>(&ro));
  p->Set(NVSDK_NGX_Parameter_Depth, static_cast<void*>(&rd));
  p->Set(NVSDK_NGX_Parameter_MotionVectors, static_cast<void*>(&rm));
  p->Set(NVSDK_NGX_Parameter_Jitter_Offset_X, jitterX);
  p->Set(NVSDK_NGX_Parameter_Jitter_Offset_Y, jitterY);
  p->Set(NVSDK_NGX_Parameter_Reset, reset ? 1 : 0);
  p->Set(NVSDK_NGX_Parameter_MV_Scale_X, mv.x);
  p->Set(NVSDK_NGX_Parameter_MV_Scale_Y, mv.y);
  p->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, w_);
  p->Set(NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, h_);
  p->Set(NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1.f);
  p->Set(NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.f);
  p->Set(NVSDK_NGX_Parameter_FrameTimeDeltaInMsec, frameTimeMs);
  if (g && g->biasMask) {
    rb = toRes(*g->biasMask);
    p->Set(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask, static_cast<void*>(&rb));
  } else {
    p->Set(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask, static_cast<void*>(nullptr));
  }
  if (kind_ == FeatureKind::RayReconstruction) {
    auto setOpt = [&](const char* name, const NgxImage* img, NVSDK_NGX_Resource_VK& slot) {
      if (img) {
        slot = toRes(*img);
        p->Set(name, static_cast<void*>(&slot));
      } else {
        p->Set(name, static_cast<void*>(nullptr));
      }
    };
    setOpt(NVSDK_NGX_Parameter_DiffuseAlbedo, g ? g->diffuseAlbedo : nullptr, ra);
    setOpt(NVSDK_NGX_Parameter_SpecularAlbedo, g ? g->specularAlbedo : nullptr, rs);
    setOpt(NVSDK_NGX_Parameter_GBuffer_Normals, g ? g->normals : nullptr, rn);
    setOpt(NVSDK_NGX_Parameter_GBuffer_Roughness, g ? g->roughness : nullptr, rr);
    p->Set(NVSDK_NGX_Parameter_DLSS_WORLD_TO_VIEW_MATRIX,
           static_cast<void*>(const_cast<float*>(g ? g->worldToView : nullptr)));
    p->Set(NVSDK_NGX_Parameter_DLSS_VIEW_TO_CLIP_MATRIX,
           static_cast<void*>(const_cast<float*>(g ? g->viewToClip : nullptr)));
  }
  return ngxCall([&] { return core().EvaluateFeature(cmd, handle_, p, nullptr); });
}

void DlaaFeature::release() {
  NgxCore& c = core();
  if (handle_ && c.ReleaseFeature) ngxCall([&] { c.ReleaseFeature(handle_); });
  handle_ = nullptr;
  if (params_ && c.DestroyParameters) ngxCall([&] { c.DestroyParameters(params_); });
  params_ = nullptr;
}

std::string capabilitySummary() {
  NgxCore& c = core();
  NVSDK_NGX_Parameter* caps = nullptr;
  if (!c.GetCapabilityParameters || !succeeded(ngxCall([&] { return c.GetCapabilityParameters(&caps); })) || !caps)
    return "capability parameters unavailable";
  char buf[512];
  int ssAvail = -1, rrAvail = -1, ssInit = 0, rrInit = 0, ssUpd = -1, rrUpd = -1;
  caps->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &ssAvail);
  caps->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rrAvail);
  caps->Get(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &ssInit);
  caps->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &rrInit);
  caps->Get(NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &ssUpd);
  caps->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &rrUpd);
  std::snprintf(buf, sizeof buf,
                "SuperSampling.Available=%d init=0x%x(%s) needsDriver=%d; "
                "SuperSamplingDenoising.Available=%d init=0x%x(%s) needsDriver=%d",
                ssAvail, ssInit, resultName(static_cast<uint32_t>(ssInit)), ssUpd, rrAvail, rrInit,
                resultName(static_cast<uint32_t>(rrInit)), rrUpd);
  if (c.DestroyParameters) ngxCall([&] { c.DestroyParameters(caps); });
  return buf;
}

std::string latewarpCapabilitySummary() {
  NgxCore& c = core();
  NVSDK_NGX_Parameter* caps = nullptr;
  if (!c.GetCapabilityParameters || !succeeded(ngxCall([&] { return c.GetCapabilityParameters(&caps); })) || !caps)
    return "capability parameters unavailable";
  int avail = -1, init = 0, upd = -1;
  unsigned minMaj = 0, minMin = 0;
  caps->Get("Latewarp.Available", &avail);
  caps->Get("Latewarp.FeatureInitResult", &init);
  caps->Get("Latewarp.NeedsUpdatedDriver", &upd);
  caps->Get("Latewarp.MinDriverVersionMajor", &minMaj);
  caps->Get("Latewarp.MinDriverVersionMinor", &minMin);
  char buf[256];
  std::snprintf(buf, sizeof buf, "Latewarp.Available=%d init=0x%x(%s) needsDriver=%d minDriver=%u.%u", avail,
                init, resultName(static_cast<uint32_t>(init)), upd, minMaj, minMin);
  if (c.DestroyParameters) ngxCall([&] { c.DestroyParameters(caps); });
  return buf;
}

}  // namespace refrakt::dlss

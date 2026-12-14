// SPDX-License-Identifier: MIT-0
// Per-effect lower resolution (EffectInfo::resolutionScale < 1), internal to core.
//
// For a low-res slot, Chain runs instead of effect.record(ctx):
//   down:   full-res colour -> lowSrc (guide) + lowColor (effect target), box filter
//   effect: record(ctx with color = lowColor, extent = lowResExtent())
//   up:     colour += joint-bilateral upsample of (lowColor - lowSrc), guided by colour
#pragma once

#include <refrakt/effect.h>

#include <memory>
#include <string>
#include <vector>

namespace refrakt {

class LowResPass {
public:
    // nullptr if the shaders were not built into core or pipeline creation fails.
    static std::shared_ptr<LowResPass> create(FrameContext& ctx, std::string owner, float scale);
    ~LowResPass();

    // Records down -> effect -> up on ctx.color (RGBA16F, GENERAL). Returns false
    // (and records nothing) if the low-res images are unavailable.
    bool record(FrameContext& ctx, Effect& effect);
    float scale() const { return scale_; }

private:
    LowResPass() = default;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    std::string owner_;
    float scale_ = 1.0f;
    VkDescriptorSetLayout downDsl_ = VK_NULL_HANDLE, upDsl_ = VK_NULL_HANDLE;  // ShaderCache-owned
    VkPipelineLayout downPl_ = VK_NULL_HANDLE, upPl_ = VK_NULL_HANDLE;         // ShaderCache-owned
    VkPipeline down_ = VK_NULL_HANDLE, up_ = VK_NULL_HANDLE;                   // ShaderCache-owned
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> downSets_, upSets_;  // ring of frameRingSize(ctx)
};

}  // namespace refrakt

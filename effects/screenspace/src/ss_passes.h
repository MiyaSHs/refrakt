// SPDX-License-Identifier: MIT-0
// effects/screenspace: tiny multi-pass compute helper. Every pass shares one
// descriptor layout (4 storage images + 8 samplers, shaders/ss_common.glsl)
// and a 128-byte push block, so an effect is a list of dispatches.
#pragma once

#include <refrakt/dispatch.h>
#include <refrakt/frame.h>
#include <refrakt/resources.h>

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::ss {

struct Push {
    float size[2];
    float invSize[2];
    float full[2];
    float invFull[2];
    uint32_t frame;
    uint32_t flags;
    float p[22];
};
static_assert(sizeof(Push) == 128);

inline constexpr uint32_t kOutputs = 4;
inline constexpr uint32_t kInputs = 8;

struct Input {
    const ImageRef* img = nullptr;  // nullptr -> dummy
    bool linear = true;             // linear or nearest sampler
};

class PassKit {
public:
    ~PassKit();
    // maxPassesPerFrame = most dispatches one record() issues.
    bool init(FrameContext& ctx, std::string owner, uint32_t maxPassesPerFrame);
    VkPipeline pipeline(FrameContext& ctx, std::span<const uint32_t> spirv) const;
    void beginFrame(FrameContext& ctx);
    // Pool image in GENERAL layout (transitions fresh ones). `fresh` set when it
    // was (re)created this frame.
    ImageRef* image(FrameContext& ctx, std::string_view name, VkExtent2D e, VkFormat f, bool* fresh = nullptr);
    // Records one dispatch of `groups` workgroups (barrier before it).
    void dispatch(FrameContext& ctx, VkPipeline pipe, std::span<const ImageRef* const> outs,
                  std::span<const Input> ins, const Push& push, uint32_t gx, uint32_t gy);
    void release();

private:
    // $REFRAKT_SS_PROFILE=1 (debug): GPU timestamps around every dispatch,
    // median ms per pass logged every 240 frames (GpuTimer only times whole effects).
    void profileInit(FrameContext& ctx);
    void profileBegin(FrameContext& ctx);
    void profileMark(FrameContext& ctx);
    VkQueryPool prof_ = VK_NULL_HANDLE;
    static constexpr uint32_t kProfFrames = 16;
    float periodNs_ = 0.f;
    uint32_t profCur_ = 0;
    uint64_t profFrame_[kProfFrames] = {};
    uint32_t profUsed_[kProfFrames] = {};
    std::vector<std::vector<double>> profMs_;
    std::vector<double> profTotal_;  // per frame: first to last timestamp
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    ResourcePool* pool_ = nullptr;
    std::string owner_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;  // owned by ShaderCache
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;      // owned by ShaderCache
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;
    VkSampler linear_ = VK_NULL_HANDLE, nearest_ = VK_NULL_HANDLE;
    uint32_t perFrame_ = 0, ring_ = 0, slot_ = 0;
    uint64_t frame_ = 0;
};

void computeBarrier(const FrameContext& ctx);

}  // namespace refrakt::ss

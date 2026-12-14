// SPDX-License-Identifier: MIT-0
// "dlss5" (Stage::Neural): NVIDIA DLSS Neural Rendering ("DLSS5") through the
// user's EXTERNAL dlssnr-helper process (Windows NGX helper under Wine/Proton
// with user-supplied DLLs), over its shared-memory channel (nr_wire.h).
// refrakt contains no helper code and no NVIDIA binaries; see docs/dlss5.md.
//
// Asynchronous, never blocks the present path:
//   frame W   : pack the clean frame (before our edit) into a host-visible
//               RGBA8 buffer;
//   frame W+fif+1 (readback complete): hand it to the worker thread, which
//               does the blocking round trip with the helper and writes
//               answer + sent proxy into a free host-visible upload slot;
//   next frame: copy that slot to a device-local buffer once; while the
//               answer is young (EditPairing, max_age_ms) every frame adds
//               (answer - sent proxy) to the current frame, only where the
//               current frame still matches the proxy (frame match gate).
// Every answer carries the frame id of its proxy; scene cuts, camera jumps and
// resizes drop the held edit. No helper, a foreign protocol version, a timeout
// or a stale answer all mean: record nothing, the frame passes through
// untouched (fail-open). REFRAKT_LOG_LEVEL=debug logs the ids per frame.
#include "dlss5_agent_proto.h"  // daemon/include: auto-start requests to refraktd
#include "dlss5_logic.h"
#include "nr_client.h"
#include "nr_wire.h"

#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "dlss5_compose_spv.h"  // generated: rdl5_compose_spv[]
#include "dlss5_pack_spv.h"     // generated: rdl5_pack_spv[]

namespace refrakt::dlss5 {
namespace {

constexpr uint32_t kRing = 8;       // descriptor sets per pipeline (>= framesInFlight)
constexpr uint32_t kMaxSlots = 12;  // upload slots (>= framesInFlight + 3)
constexpr uint32_t kCntRing = 16;   // GPU counter entries (> kRing: read back after framesInFlight)
// The auto-start request stays while this instance is in the chain and the
// chain ran it in the last 2 minutes. Not shorter: in the gamescope hook (and
// for some games) frames stop while the window is hidden, in menus or loading
// screens; a 3 s window made refraktd stop the helper it had just started.
constexpr uint64_t kWantGraceMs = 120000;

// Process-wide: one round trip at a time on the helper channel, whatever the
// number of swapchains.
std::mutex& channelMutex()
{
    static std::mutex m;
    return m;
}

uint64_t nowMs()
{
    using namespace std::chrono;
    return uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

struct WorkingSpaceSpec {
    explicit WorkingSpaceSpec(const FrameContext& ctx) : value(int32_t(ctx.workingSpace)) {}
    int32_t value;
    VkSpecializationMapEntry entry{100, 0, sizeof(int32_t)};
    VkSpecializationInfo info{1, &entry, sizeof(int32_t), &value};
};

// State of the single outstanding request (present thread <-> worker).
enum JobState : int { kIdle = 0, kRecorded = 1, kHanded = 2, kDone = 3 };

class Dlss5Effect final : public Effect {
public:
    Dlss5Effect()
    {
        info_.name = "dlss5";
        info_.stage = Stage::Neural;
        info_.importance = 40;
        info_.params = {
            {"style", ParamDesc::Int, 2.f, 0.f, 2.f, "Preset: 0 Native, 1 Natural, 2 Cinematic"},
            {"intensity", ParamDesc::Float, 1.f, 0.f, 1.f, "Intensity"},
            {"tone", ParamDesc::Float, 1.f, 0.f, 4.f, "Tone (local)"},
            {"structure", ParamDesc::Float, 1.f, 0.f, 4.f, "Structure (local)"},
            {"skin", ParamDesc::Float, -1.f, -1.f, 4.f, "Skin structure (-1 = follow structure)"},
            {"sharpness", ParamDesc::Float, 0.f, 0.f, 1.f, "Sharpness"},
            {"passes", ParamDesc::Int, 1.f, 1.f, 5.f, "Model passes (multipass)"},
            {"motion", ParamDesc::Bool, 1.f, 0.f, 1.f, "Helper motion vectors (optical flow)"},
            {"motion_quality", ParamDesc::Int, 1.f, 0.f, 2.f, "Motion quality: 0 fast, 1 balanced, 2 quality"},
            {"mix", ParamDesc::Float, 1.f, 0.f, 1.f, "Blend with the original frame"},
            {"ghost_guard", ParamDesc::Float, 0.5f, 0.f, 4.f, "Ghost guard (lower = safer in motion, 4 = off)"},
            {"send_every", ParamDesc::Int, 1.f, 1.f, 8.f, "Send every Nth frame to the helper"},
            {"max_age_ms", ParamDesc::Int, 500.f, 20.f, 1000.f, "Oldest answer still shown (ms since its frame)"},
            {"helper", ParamDesc::Int, 0.f, 0.f, 2.f, "Helper: 0 auto, 1 refrakt (refrakt-ngx-helper), 2 external"},
        };
        owner_ = "dlss5@" + std::to_string(reinterpret_cast<uintptr_t>(this));
        const char* uid = std::getenv("DLSSNR_UID");
        path_ = wire::channelPath(std::getenv("REFRAKT_DLSS5_SHM"), std::getenv("DLSSNR_SHM"), uid,
                                  unsigned(::getuid()));
        static std::atomic<uint32_t> instances{0};
        agentDir_ = dlss5agent::agentDir();
        wantPath_ = agentDir_ + "/want-" + std::to_string(::getpid()) + "-" + std::to_string(instances++);
    }

    ~Dlss5Effect() override
    {
        stop_ = true;
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        ::unlink(wantPath_.c_str());
        if (vk_ && dpool_) vk_->DestroyDescriptorPool(device_, dpool_, nullptr);
        if (pool_) pool_->release(owner_);
    }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        device_ = ctx.device;
        vk_ = ctx.vk;
        pool_ = ctx.pool;
        const VkDescriptorSetLayoutBinding pb[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        const VkDescriptorSetLayoutBinding cb[4] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        packDsl_ = ctx.shaders->setLayout(pb);
        compDsl_ = ctx.shaders->setLayout(cb);
        VkDescriptorSetLayout l1[] = {packDsl_}, l2[] = {compDsl_};
        packPl_ = ctx.shaders->pipelineLayout(l1, 8);
        compPl_ = ctx.shaders->pipelineLayout(l2, 24);
        const WorkingSpaceSpec ws(ctx);
        packPipe_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rdl5_pack_spv, sizeof(rdl5_pack_spv) / 4), packPl_, "main", &ws.info);
        compPipe_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rdl5_compose_spv, sizeof(rdl5_compose_spv) / 4), compPl_, "main",
            &ws.info);
        if (!packPipe_ || !compPipe_) return false;

        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * kRing},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * kRing}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 2 * kRing;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = ps;
        if (vk_->CreateDescriptorPool(device_, &dpi, nullptr, &dpool_) != VK_SUCCESS) return false;
        VkDescriptorSetLayout ls[2 * kRing];
        for (uint32_t i = 0; i < kRing; ++i) {
            ls[i] = packDsl_;
            ls[kRing + i] = compDsl_;
        }
        VkDescriptorSet all[2 * kRing];
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool_;
        ai.descriptorSetCount = 2 * kRing;
        ai.pSetLayouts = ls;
        if (vk_->AllocateDescriptorSets(device_, &ai, all) != VK_SUCCESS) return false;
        std::copy(all, all + kRing, packSets_);
        std::copy(all + kRing, all + 2 * kRing, compSets_);

        worker_ = std::thread([this] { workerLoop(); });
        log(Level::Info, "dlss5: using helper channel %s (fail-open until a helper answers)",
            path_.c_str());
        return true;
    }

    std::vector<std::string> statusWarnings() const override
    {
        std::lock_guard lk(statusMtx_);
        if (status_.empty()) return {};
        return {status_};
    }

    void setParam(std::string_view n, float v) override
    {
        std::lock_guard lk(paramMtx_);
        if (applyParam(params_, n, v)) paramsDirty_ = true;
    }

    void record(FrameContext& ctx) override
    {
        lastRecordMs_.store(nowMs(), std::memory_order_relaxed);  // "in an active chain" for the agent
        if (!packPipe_ || ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) return;
        const VkExtent2D ext = ctx.color.extent;
        const uint64_t frame = ctx.frameIndex;
        const uint32_t fif = std::min<uint32_t>(frameRingSize(ctx), kRing);
        ComposeSettings comp;
        {
            std::lock_guard lk(paramMtx_);
            comp = params_.compose;
        }

        const uint64_t now = nowMs();
        harvestCounters(frame, fif);

        // 1. Collect a finished round trip: accepted only if it answers the
        // proxy we submitted last (frame id) and no reset happened since.
        if (state_.load(std::memory_order_acquire) == kDone) {
            const bool sameSize = jobW_ == ext.width && jobH_ == ext.height;
            if (pairing_.returned(jobFrame_, jobOk_ && sameSize, frame, now)) {
                if (published_ >= 0 && published_ != jobSlot_ && newPublish_) slots_.markUsed(published_, frame);
                published_ = jobSlot_;
                pubW_ = jobW_;
                pubH_ = jobH_;
                newPublish_ = true;
                logDebug("dlss5: frame %llu: answer for frame %llu returned (%llu frames later)",
                         (unsigned long long)frame, (unsigned long long)jobFrame_,
                         (unsigned long long)(frame - jobFrame_));
            } else {
                slots_.release(jobSlot_);
                if (jobOk_)
                    logDebug("dlss5: frame %llu: answer for frame %llu refused (reset, resize or not ours)",
                             (unsigned long long)frame, (unsigned long long)jobFrame_);
            }
            state_.store(kIdle, std::memory_order_release);
        }

        // 2. (Re)allocate on size change, only with no request outstanding.
        if (ext.width != bufExt_.width || ext.height != bufExt_.height) {
            if (state_.load(std::memory_order_acquire) != kIdle) return;
            if (!allocate(ext, fif)) return;
            pairing_.reset(frame);
        }
        const VkDeviceSize n = VkDeviceSize(ext.width) * ext.height;

        // 3. Hand a completed readback to the worker.
        if (state_.load(std::memory_order_acquire) == kRecorded && readbackDone(recFrame_, frame, fif)) {
            const int s = slots_.pick(frame, fif, published_);
            if (s >= 0) {
                slots_.markBusy(s);
                jobSlot_ = s;
                jobFrame_ = recFrame_;
                jobW_ = ext.width;
                jobH_ = ext.height;
                jobProxy_ = static_cast<const uint8_t*>(readback_->mapped);
                jobDst_ = static_cast<uint8_t*>(slotBufs_[size_t(s)]->mapped);
                state_.store(kHanded, std::memory_order_release);
                cv_.notify_one();
            }
        }

        const auto& v = *vk_;
        bool packed = false;
        // 4. Pack this (clean) frame for the next request.
        if (state_.load(std::memory_order_acquire) == kIdle && ready_.load(std::memory_order_acquire) &&
            frame >= nextSend_) {
            VkDescriptorSet set = packSets_[frame % kRing];
            VkDescriptorImageInfo ii{VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo bi{readback_->buffer, 0, n * 4};
            VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
            w[0].dstSet = w[1].dstSet = set;
            w[0].dstBinding = 0;
            w[0].descriptorCount = 1;
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[0].pImageInfo = &ii;
            w[1].dstBinding = 1;
            w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[1].pBufferInfo = &bi;
            v.UpdateDescriptorSets(device_, 2, w, 0, nullptr);
            memBarrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            const int32_t pc[2] = {int32_t(ext.width), int32_t(ext.height)};
            v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packPipe_);
            v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, packPl_, 0, 1, &set, 0, nullptr);
            v.CmdPushConstants(ctx.cmd, packPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
            v.CmdDispatch(ctx.cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
            memBarrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            recFrame_ = frame;
            pairing_.submitted(frame, now);
            nextSend_ = frame + comp.sendEvery;
            packed = true;
            state_.store(kRecorded, std::memory_order_release);
        }

        // Scene cut (when the analysis provider is live): drop the old edit and
        // refuse the answer in flight (its proxy is from before the cut).
        if (ctx.providers && ctx.providers->get("scene_cut") && ctx.providers->scalar("scene_cut") > 0.5f) {
            if (pairing_.holding())
                log(Level::Info, "dlss5: scene cut at frame %llu: edit dropped", (unsigned long long)frame);
            pairing_.reset(frame);
        }

        // 5. Upload a newly published answer once.
        if (newPublish_ && published_ >= 0) {
            newPublish_ = false;
            if (pubW_ == ext.width && pubH_ == ext.height) {
                memBarrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                VkBufferCopy bc{0, 0, n * 8};
                v.CmdCopyBuffer(ctx.cmd, slotBufs_[size_t(published_)]->buffer, editDev_->buffer, 1, &bc);
                slots_.markUsed(published_, frame);
                devValid_ = true;
                devFrame_ = pairing_.heldFrame();
                if (!loggedFirst_) {
                    loggedFirst_ = true;
                    log(Level::Info, "dlss5: first helper answer applied (%ux%u)", ext.width, ext.height);
                }
            } else {
                slots_.markUsed(published_, frame);
            }
        }

        // 6. Compose, only with the edit of the frame the pairing holds.
        const EditPairing::Decision dec = pairing_.decide(frame, now, comp.maxAgeMs);
        const bool use = dec.apply && devValid_ && devFrame_ == dec.editFrame && comp.mix > 0.f;
        if (use)
            logDebug("dlss5: frame %llu: composite edit of frame %llu (age %llu frames)", (unsigned long long)frame,
                     (unsigned long long)dec.editFrame, (unsigned long long)dec.age);
        else
            logDebug("dlss5: frame %llu: pass-through (%s)", (unsigned long long)frame,
                     dec.apply ? "edit not uploaded" : skipName(dec.why));
        logPairingStats(now);
        if (!use) return;
        ImageRef* src = pool_->image(owner_, "src", ext, VK_FORMAT_R16G16B16A16_SFLOAT);
        if (!src || !src->image) return;
        VkImageMemoryBarrier bs[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER},
                                      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
        bs[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        bs[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bs[0].oldLayout = bs[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bs[0].image = ctx.color.image;
        bs[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bs[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bs[1].oldLayout = src->layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
        bs[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bs[1].image = src->image;
        for (auto& b : bs) {
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, bs);
        src->layout = VK_IMAGE_LAYOUT_GENERAL;
        VkImageCopy cp{};
        cp.srcSubresource = cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.extent = {ext.width, ext.height, 1};
        v.CmdCopyImage(ctx.cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, src->image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        memBarrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT | (packed ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0),
                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        // GPU counters of this frame (read back in harvestCounters()).
        const uint32_t ce = uint32_t(frame % kCntRing);
        auto* cnt = static_cast<uint32_t*>(counters_->mapped);
        cnt[ce * 2] = cnt[ce * 2 + 1] = 0;
        cntMeta_[ce] = {frame, dec.editFrame, true};

        VkDescriptorSet set = compSets_[frame % kRing];
        VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, src->view, VK_IMAGE_LAYOUT_GENERAL}};
        VkDescriptorBufferInfo bi[2] = {{editDev_->buffer, 0, n * 8}, {counters_->buffer, 0, kCntRing * 8}};
        VkWriteDescriptorSet w[4] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].dstSet = set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (i < 2) w[i].pImageInfo = &ii[i];
            else w[i].pBufferInfo = &bi[i - 2];
        }
        v.UpdateDescriptorSets(device_, 4, w, 0, nullptr);
        struct {
            int32_t size[2];
            float mix, guard;
            uint32_t count, cntBase;
        } pc{{int32_t(ext.width), int32_t(ext.height)}, comp.mix, comp.ghostGuard, uint32_t(n), ce * 2};
        static_assert(sizeof(pc) == 24);
        v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compPipe_);
        v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compPl_, 0, 1, &set, 0, nullptr);
        v.CmdPushConstants(ctx.cmd, compPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        v.CmdDispatch(ctx.cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
        memBarrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                   VK_ACCESS_HOST_READ_BIT);
    }

private:
    template <class... A>
    void logDebug(const char* fmt, A... a)
    {
        if (debugIds_) log(Level::Debug, fmt, a...);
    }

    // Counters of frames that finished on the GPU: stale-pixel statistics, and
    // a camera jump (most edited pixels stale) resets the held edit.
    void harvestCounters(uint64_t frame, uint32_t fif)
    {
        if (!counters_ || !counters_->mapped) return;
        const auto* cnt = static_cast<const uint32_t*>(counters_->mapped);
        for (uint32_t e = 0; e < kCntRing; ++e) {
            CntMeta& m = cntMeta_[e];
            if (!m.pending || !readbackDone(m.frame, frame, fif)) continue;
            m.pending = false;
            const uint32_t edited = cnt[e * 2], stale = cnt[e * 2 + 1];
            logDebug("dlss5: frame %llu (edit of frame %llu): %u edited px, %u stale px blocked",
                     (unsigned long long)m.frame, (unsigned long long)m.editFrame, edited, stale);
            if (pairing_.feedback(m.editFrame, frame, edited, stale))
                logDebug("dlss5: frame %llu: camera jump (%u of %u edited px stale): edit dropped",
                         (unsigned long long)frame, stale, edited);
        }
    }

    void logPairingStats(uint64_t now)
    {
        if (!pairStatT0_) pairStatT0_ = now;
        if (now - pairStatT0_ < 5000) return;
        const double secs = double(now - pairStatT0_) / 1000.0;
        pairStatT0_ = now;
        const EditPairing::Stats st = pairing_.takeStats();
        const uint32_t frames = st.composited + st.skipped[1] + st.skipped[2] + st.skipped[3];
        if (!st.submitted && !st.composited) return;
        log(Level::Info,
            "dlss5: pairing %.1f s: %u sent, %u answered (%u refused), latency avg %.1f ms / %.1f frames "
            "(max %.0f ms); %u of %u frames composited (edit age avg %.1f, max %llu frames), pass-through: "
            "%u no answer, %u too old, %u after reset; %u resets, %u camera jumps; stale px blocked %.1f%% of %llu edited",
            secs, st.submitted, st.answered, st.refused, st.answered ? st.latencyMsSum / st.answered : 0.0,
            st.answered ? double(st.latencyFramesSum) / st.answered : 0.0, st.latencyMsMax, st.composited, frames,
            st.composited ? double(st.ageSum) / st.composited : 0.0, (unsigned long long)st.ageMax, st.skipped[1],
            st.skipped[2], st.skipped[3], st.resets, st.jumps,
            st.editedPx ? 100.0 * double(st.stalePx) / double(st.editedPx) : 0.0, (unsigned long long)st.editedPx);
    }

    void memBarrier(const FrameContext& ctx, VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds,
                    VkAccessFlags da)
    {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = sa;
        mb.dstAccessMask = da;
        vk_->CmdPipelineBarrier(ctx.cmd, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool allocate(VkExtent2D ext, uint32_t fif)
    {
        if (ext.width > wire::kMaxW || ext.height > wire::kMaxH) return false;
        const VkDeviceSize n = VkDeviceSize(ext.width) * ext.height;
        const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        readback_ = pool_->buffer(owner_, "readback", n * 4, u, true);
        editDev_ = pool_->buffer(owner_, "edit", n * 8, u, false);
        counters_ = pool_->buffer(owner_, "counters", kCntRing * 8, u, true);
        const uint32_t count = std::min(kMaxSlots, fif + 3);
        slotBufs_.assign(count, nullptr);
        for (uint32_t i = 0; i < count; ++i)
            slotBufs_[i] = pool_->buffer(owner_, "slot" + std::to_string(i), n * 8, u, true);
        const bool ok = readback_ && readback_->mapped && editDev_ && counters_ && counters_->mapped &&
                        std::all_of(slotBufs_.begin(), slotBufs_.end(), [](BufferRef* b) { return b && b->mapped; });
        if (!ok) {
            if (!warnedAlloc_) log(Level::Warn, "dlss5: buffer allocation failed at %ux%u", ext.width, ext.height);
            warnedAlloc_ = true;
            return false;
        }
        slots_.reset(count);
        published_ = -1;
        newPublish_ = false;
        devValid_ = false;
        for (auto& m : cntMeta_) m = {};
        bufExt_ = ext;
        return true;
    }

    // Auto-start (docs/dlss5.md): keep our want file fresh while the chain
    // runs us, and turn refraktd's agent.status into the status line.
    // Worker thread, about once a second.
    // The backend this instance uses. refrakt's helper is not usable for DLSSNR
    // yet (its DLSSNR feature create fails on every route tried, see
    // docs/ngx-helper.md), so auto = external until it is proven.
    static constexpr bool kRefraktHelperUsable = false;
    HelperChoice backend()
    {
        std::lock_guard lk(paramMtx_);
        return resolveHelper(params_.helper, kRefraktHelperUsable);
    }

    void agentStep(uint64_t now, NrClient& c, const std::string& why, bool backingOff)
    {
        if (now - lastAgentMs_ < 1000) return;
        lastAgentMs_ = now;
        const uint64_t rec = lastRecordMs_.load(std::memory_order_relaxed);
        const bool active = rec && (rec >= now || now - rec < kWantGraceMs);
        const bool alive = ready_.load();
        if (active) {
            if (!agentDirOk_) agentDirOk_ = dlss5agent::ensureDir(agentDir_);
            if (agentDirOk_) {
                const uint32_t hs = c.attached() ? c.helperState() : wire::kStateStopped;
                std::string reason = alive ? std::string() : why;
                if (!alive && c.attached()) {
                    const std::string r = c.helperReason();
                    reason = "helper state " + std::to_string(hs) + (r.empty() ? "" : ": " + r);
                }
                dlss5agent::writeFields(wantPath_, {{"pid", std::to_string(::getpid())},
                                                    {"helper", helperName(backend())},
                                                    {"alive", alive ? "1" : "0"},
                                                    {"helper_state", std::to_string(hs)},
                                                    {"reason", reason}});
                wantWritten_ = true;
            }
        } else if (wantWritten_) {
            ::unlink(wantPath_.c_str());
            wantWritten_ = false;
        }

        std::string line;
        if (backend() == HelperChoice::Refrakt) {
            // refrakt-ngx-helper cannot create DLSSNR yet (docs/ngx-helper.md):
            // say so instead of pretending to start it; auto never lands here.
            line = "DLSS5: helper = refrakt selected, but refrakt-ngx-helper cannot run DLSSNR yet "
                   "(docs/ngx-helper.md); pass-through. Use helper = 0 (auto) or 2 (external)";
        } else if (alive) {
            line = "DLSS5: helper running";
        } else if (backingOff) {
            line = "DLSS5: another client (dlssnr layer?) is using the helper; pass-through";
        } else {
            dlss5agent::Fields st;
            const bool have = dlss5agent::readFields(agentDir_ + "/agent.status", st) &&
                              dlss5agent::realtimeS() - std::atof(dlss5agent::get(st, "time", "0").c_str()) <
                                  dlss5agent::kStatusStaleS;
            const std::string state = dlss5agent::get(st, "state"), msg = dlss5agent::get(st, "message");
            if (!have)
                line = "DLSS5: helper not running and refraktd (which starts it) is not running; "
                       "start it with: dlssnr-helper start";
            else if (state == dlss5agent::kFailed || state == dlss5agent::kMissing)
                line = "DLSS5: helper failed: " + msg;
            else if (state == dlss5agent::kOff)
                line = "DLSS5: helper not running (" + msg + ")";
            else if (state == dlss5agent::kRunning)
                line = "DLSS5: helper running, waiting for it to answer" + (why.empty() ? "" : " (" + why + ")");
            else
                line = "DLSS5: starting helper\u2026";  // starting, or refraktd has not seen our request yet
        }
        std::lock_guard lk(statusMtx_);
        status_ = active ? line : std::string();
    }

    void workerLoop()
    {
        NrClient c;
        std::string lastWhy;
        uint64_t retryAt = 0, backoffUntil = 0;
        bool firstAnswer = true;
        stat_.reset(nowMs());
        while (!stop_) {
            const uint64_t now = nowMs();
            if (!c.attached()) {
                ready_ = false;
                if (now >= retryAt) {
                    std::string why;
                    if (c.attach(path_, &why)) {
                        const std::string st = "attached, helper state " + std::to_string(c.helperState());
                        if (st != lastWhy)
                            log(Level::Info, "dlss5: %s (%s)", st.c_str(), path_.c_str());
                        lastWhy = st;
                        c.announce(true);
                        std::lock_guard lk(paramMtx_);
                        paramsDirty_ = true;
                    } else {
                        if (why != lastWhy) log(Level::Info, "dlss5: pass-through: %s", why.c_str());
                        lastWhy = why;
                        retryAt = now + 2000;
                    }
                }
            } else if (!c.helperAlive(now)) {
                if (ready_) {
                    const std::string r = c.helperReason();
                    log(Level::Warn, "dlss5: helper not running (state %u%s%s); pass-through", c.helperState(),
                        r.empty() ? "" : ": ", r.c_str());
                }
                ready_ = false;
                if (c.helperState() != wire::kStateRunning && c.helperState() != wire::kStateStarting) {
                    c.detach();  // re-attach later (the helper may re-create the file)
                    retryAt = now + 2000;
                }
            } else if (now < backoffUntil) {
                ready_ = false;
            } else {
                if (!ready_) log(Level::Info, "dlss5: helper running, sending frames");
                ready_ = true;
            }

            agentStep(nowMs(), c, lastWhy, now < backoffUntil);

            if (c.attached() && ready_) {
                ModelSettings ms;
                bool dirty = false;
                {
                    std::lock_guard lk(paramMtx_);
                    if (paramsDirty_) {
                        ms = params_.model;
                        dirty = true;
                        paramsDirty_ = false;
                    }
                }
                if (dirty) {
                    std::lock_guard lk(channelMutex());
                    c.applySettings(ms);
                    log(Level::Info, "dlss5: settings %s passes=%u intensity=%.2f tone=%.2f structure=%.2f "
                                     "skin=%.2f sharpness=%.2f motion=%u/%u",
                        styleName(ms.style), ms.passes, ms.intensity, ms.tone, ms.structure, ms.skin,
                        ms.sharpness, ms.motion, ms.motionQuality);
                }
            }

            {
                std::unique_lock lk(jobMtx_);
                cv_.wait_for(lk, std::chrono::milliseconds(250),
                             [this] { return stop_.load() || state_.load() == kHanded; });
            }
            if (stop_ || state_.load(std::memory_order_acquire) != kHanded) continue;

            NrClient::Result r = NrClient::Result::Gone;
            if (c.attached() && ready_) {
                if (c.otherClientActive()) {
                    log(Level::Warn, "dlss5: another client (dlssnr layer?) is using the helper; backing off 5 s");
                    backoffUntil = nowMs() + 5000;
                    r = NrClient::Result::Failed;
                } else {
                    const uint32_t w = jobW_, h = jobH_;
                    const size_t bytes = size_t(w) * h * 4;
                    // One read of the (possibly uncached) readback memory.
                    proxyCpu_.resize(bytes);
                    std::memcpy(proxyCpu_.data(), jobProxy_, bytes);
                    const uint64_t t0 = nowMs();
                    std::lock_guard lk(channelMutex());
                    // Slot layout: answer, then the proxy it belongs to (compose reads answer | proxy).
                    // The first answer (model load, feature creation at this size)
                    // can take longer than the want file's freshness: keep it fresh.
                    r = c.exchange(proxyCpu_.data(), w, h, jobDst_, firstAnswer ? 20000 : 3000, stop_,
                                   [&] { agentStep(nowMs(), c, lastWhy, false); });
                    if (r == NrClient::Result::Ok) {
                        std::memcpy(jobDst_ + bytes, proxyCpu_.data(), bytes);
                        // Sparse sample of how much the model changed (mean |answer - proxy|, 0..255).
                        double sum = 0;
                        size_t cnt = 0;
                        for (size_t i = 0; i < bytes; i += 4 * 61) {
                            for (int ch = 0; ch < 3; ++ch)
                                sum += std::abs(int(jobDst_[i + ch]) - int(proxyCpu_[i + ch]));
                            cnt += 3;
                        }
                        stat_.add(double(nowMs() - t0), cnt ? sum / double(cnt) : 0.0);
                    }
                }
                if (r == NrClient::Result::Ok) firstAnswer = false;
                if (stat_.due(nowMs())) {
                    log(Level::Info, "dlss5: %u answers in %.1f s, round trip avg %.1f ms, mean edit %.2f/255",
                        stat_.n, stat_.secs(nowMs()), stat_.avgMs(), stat_.avgEdit());
                    stat_.reset(nowMs());
                }
                if (r == NrClient::Result::Timeout) {
                    log(Level::Warn, "dlss5: helper did not answer in time; pass-through");
                    backoffUntil = nowMs() + 2000;
                }
                if (r == NrClient::Result::Gone) c.detach();
            }
            jobOk_ = r == NrClient::Result::Ok;
            state_.store(kDone, std::memory_order_release);
        }
        if (c.attached()) c.announce(false);
    }

    EffectInfo info_;
    std::string owner_, path_;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    ResourcePool* pool_ = nullptr;
    VkDescriptorSetLayout packDsl_ = VK_NULL_HANDLE, compDsl_ = VK_NULL_HANDLE;
    VkPipelineLayout packPl_ = VK_NULL_HANDLE, compPl_ = VK_NULL_HANDLE;
    VkPipeline packPipe_ = VK_NULL_HANDLE, compPipe_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet packSets_[kRing] = {}, compSets_[kRing] = {};

    // Present-thread state.
    VkExtent2D bufExt_{0, 0};
    BufferRef* readback_ = nullptr;
    BufferRef* editDev_ = nullptr;
    std::vector<BufferRef*> slotBufs_;
    SlotRing slots_;
    int published_ = -1;
    uint32_t pubW_ = 0, pubH_ = 0;
    bool newPublish_ = false, devValid_ = false, loggedFirst_ = false, warnedAlloc_ = false;
    uint64_t recFrame_ = 0, nextSend_ = 0, devFrame_ = 0, pairStatT0_ = 0;
    EditPairing pairing_;
    BufferRef* counters_ = nullptr;
    struct CntMeta {
        uint64_t frame = 0, editFrame = 0;
        bool pending = false;
    } cntMeta_[kCntRing];
    const bool debugIds_ = [] {
        const char* l = std::getenv("REFRAKT_LOG_LEVEL");
        return l && std::strcmp(l, "debug") == 0;
    }();

    // Shared with the worker.
    std::mutex paramMtx_;
    Params params_;
    bool paramsDirty_ = true;
    std::mutex jobMtx_;
    std::condition_variable cv_;
    std::atomic<int> state_{kIdle};
    std::atomic<bool> ready_{false}, stop_{false};
    int jobSlot_ = -1;
    uint64_t jobFrame_ = 0;  // frame id of the proxy in flight
    uint32_t jobW_ = 0, jobH_ = 0;
    const uint8_t* jobProxy_ = nullptr;
    uint8_t* jobDst_ = nullptr;
    bool jobOk_ = false;
    std::vector<uint8_t> proxyCpu_;  // worker only
    struct Stat {  // worker only: 5 s log window
        uint32_t n = 0;
        double ms = 0, edit = 0;
        uint64_t t0 = 0;
        void add(double m, double e) { ++n, ms += m, edit += e; }
        bool due(uint64_t now) const { return n && now - t0 >= 5000; }
        double secs(uint64_t now) const { return double(now - t0) / 1000.0; }
        double avgMs() const { return n ? ms / n : 0; }
        double avgEdit() const { return n ? edit / n : 0; }
        void reset(uint64_t now) { *this = Stat{}; t0 = now; }
    } stat_;
    std::thread worker_;

    // Auto-start (agentStep): worker only, except the atomics and status_.
    std::string agentDir_, wantPath_;
    bool agentDirOk_ = false, wantWritten_ = false;
    uint64_t lastAgentMs_ = 0;
    std::atomic<uint64_t> lastRecordMs_{0};
    mutable std::mutex statusMtx_;
    std::string status_;
};

const bool kRegistered = [] {
    registerEffect("dlss5", [] { return std::make_unique<Dlss5Effect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::dlss5

// SPDX-License-Identifier: MIT-0
// refrakt-upscale-eval: offline, headless run of gamescope's spatial upscalers (linear, FSR 1
// EASU + RCAS, SGSR 1 + RCAS, NIS) on PNG frames, with GPU timestamps. The shader code is
// gamescope's own (headers included from its source tree, see build.sh); only the bindings differ.
//
//   refrakt-upscale-eval --spv DIR --method M --in-dir IN --out-dir OUT --out-size WxH [--sharpness S]
//       upscales every IN/*.png to OUT/<name>.ppm
//   refrakt-upscale-eval --spv DIR --method M --time IN.png --in-size WxH --out-size WxH [--iters N]
//       resizes IN.png to the input size on the CPU (box/nearest), then times N runs; prints JSON
// Methods: linear | easu | fsr (easu + rcas) | sgsr (sgsr + rcas) | nis.
// --sharpness: gamescope units (0 = sharpest .. 20, default 2 = gamescope's default):
//   RCAS gets sharpness / 10 stops, NIS gets (20 - sharpness) / 20, as gamescope does.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define A_CPU 1
#include "ffx_a.h"
#include "ffx_fsr1.h"
#include "NIS_Config.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace fs = std::filesystem;

namespace {

[[noreturn]] void die(const std::string& m)
{
    std::fprintf(stderr, "refrakt-upscale-eval: %s\n", m.c_str());
    std::exit(1);
}
#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) die(std::string(#x) + " = " + std::to_string(r_)); } while (0)

struct Ctx {
    VkInstance inst{};
    VkPhysicalDevice phys{};
    VkDevice dev{};
    VkQueue q{};
    uint32_t fam = 0;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkQueryPool qp{};
    float tsPeriod = 1;
    VkPhysicalDeviceMemoryProperties mem{};
    VkSampler linear{};
};

uint32_t memType(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < c.mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
    die("no memory type");
}

struct Buf { VkBuffer b{}; VkDeviceMemory m{}; void* p{}; VkDeviceSize size = 0; };
Buf makeBuf(const Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage)
{
    Buf b; b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size; ci.usage = usage;
    VK(vkCreateBuffer(c.dev, &ci, nullptr, &b.b));
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(c.dev, b.b, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = r.size;
    ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK(vkAllocateMemory(c.dev, &ai, nullptr, &b.m));
    VK(vkBindBufferMemory(c.dev, b.b, b.m, 0));
    VK(vkMapMemory(c.dev, b.m, 0, size, 0, &b.p));
    return b;
}

struct Img { VkImage i{}; VkDeviceMemory m{}; VkImageView v{}; VkExtent2D e{}; VkFormat f{}; };
Img makeImg(const Ctx& c, VkFormat f, VkExtent2D e, VkImageUsageFlags u)
{
    Img im; im.e = e; im.f = f;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D; ci.format = f; ci.extent = {e.width, e.height, 1};
    ci.mipLevels = 1; ci.arrayLayers = 1; ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = u; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK(vkCreateImage(c.dev, &ci, nullptr, &im.i));
    VkMemoryRequirements r; vkGetImageMemoryRequirements(c.dev, im.i, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = r.size; ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK(vkAllocateMemory(c.dev, &ai, nullptr, &im.m));
    VK(vkBindImageMemory(c.dev, im.i, im.m, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.i; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = f;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK(vkCreateImageView(c.dev, &vi, nullptr, &im.v));
    return im;
}
void freeImg(const Ctx& c, Img& im)
{
    if (!im.i) return;
    vkDestroyImageView(c.dev, im.v, nullptr); vkDestroyImage(c.dev, im.i, nullptr); vkFreeMemory(c.dev, im.m, nullptr);
    im = {};
}

void barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout from, VkImageLayout to)
{
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from; b.newLayout = to; b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

Ctx createCtx()
{
    Ctx c;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "refrakt-upscale-eval"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VK(vkCreateInstance(&ici, nullptr, &c.inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(c.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> ds(n); vkEnumeratePhysicalDevices(c.inst, &n, ds.data());
    for (auto d : ds) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (!c.phys || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { c.phys = d; c.tsPeriod = p.limits.timestampPeriod; }
    }
    if (!c.phys) die("no Vulkan device");
    vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem);
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn); vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &qn, qs.data());
    c.fam = UINT32_MAX;
    for (uint32_t i = 0; i < qn; i++)
        if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qs[i].timestampValidBits) { c.fam = i; break; }
    if (c.fam == UINT32_MAX) die("no compute queue with timestamps");
    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c.fam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.scalarBlockLayout = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VK(vkCreateDevice(c.phys, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.fam, 0, &c.q);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = c.fam;
    VK(vkCreateCommandPool(c.dev, &pci, nullptr, &c.pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c.pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VK(vkAllocateCommandBuffers(c.dev, &cai, &c.cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK(vkCreateFence(c.dev, &fci, nullptr, &c.fence));
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 8;
    VK(vkCreateQueryPool(c.dev, &qpi, nullptr, &c.qp));
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0;
    VK(vkCreateSampler(c.dev, &si, nullptr, &c.linear));
    return c;
}

void begin(const Ctx& c)
{
    VK(vkResetCommandBuffer(c.cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(c.cmd, &bi));
}
void submitWait(const Ctx& c)
{
    VK(vkEndCommandBuffer(c.cmd));
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    s.commandBufferCount = 1; s.pCommandBuffers = &c.cmd;
    VK(vkQueueSubmit(c.q, 1, &s, c.fence));
    VK(vkWaitForFences(c.dev, 1, &c.fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(c.dev, 1, &c.fence));
}

// One compute pass: shader + uniform data + output + inputs.
struct Pass {
    std::string shader;
    std::vector<uint8_t> ubo;
    Img* out = nullptr;
    Img* in = nullptr;
    Img* coef0 = nullptr;
    Img* coef1 = nullptr;
    uint32_t gx = 1, gy = 1;
    VkPipeline pipe{};
    VkDescriptorSet set{};
    Buf ubuf;
};

struct Pipes {
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout pl{};
    VkDescriptorPool dp{};
};

Pipes makePipes(const Ctx& c)
{
    Pipes p;
    VkDescriptorSetLayoutBinding b[5]{};
    b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    for (uint32_t i = 2; i < 5; i++) b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 5; li.pBindings = b;
    VK(vkCreateDescriptorSetLayout(c.dev, &li, nullptr, &p.dsl));
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &p.dsl;
    VK(vkCreatePipelineLayout(c.dev, &pli, nullptr, &p.pl));
    VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
                                  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 48}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 16; dpi.poolSizeCount = 3; dpi.pPoolSizes = ps;
    VK(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &p.dp));
    return p;
}

VkPipeline loadPipe(const Ctx& c, const Pipes& p, const fs::path& spv)
{
    std::ifstream f(spv, std::ios::binary);
    if (!f) die("cannot read " + spv.string());
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size(); mi.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m; VK(vkCreateShaderModule(c.dev, &mi, nullptr, &m));
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
    ci.layout = p.pl;
    VkPipeline pipe; VK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe));
    vkDestroyShaderModule(c.dev, m, nullptr);
    return pipe;
}

void writeSet(const Ctx& c, const Pipes& p, Pass& ps)
{
    if (!ps.set) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = p.dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &p.dsl;
        VK(vkAllocateDescriptorSets(c.dev, &ai, &ps.set));
    }
    std::vector<VkWriteDescriptorSet> w;
    VkDescriptorBufferInfo bi{ps.ubuf.b, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo oi{VK_NULL_HANDLE, ps.out->v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ii[3];
    Img* ins[3] = {ps.in, ps.coef0, ps.coef1};
    VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    x.dstSet = ps.set; x.descriptorCount = 1;
    x.dstBinding = 0; x.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; x.pBufferInfo = &bi; w.push_back(x);
    x.pBufferInfo = nullptr;
    x.dstBinding = 1; x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; x.pImageInfo = &oi; w.push_back(x);
    for (int i = 0; i < 3; i++) {
        Img* im = ins[i] ? ins[i] : ps.in;
        ii[i] = {c.linear, im->v, VK_IMAGE_LAYOUT_GENERAL};
        x.dstBinding = 2 + i; x.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; x.pImageInfo = &ii[i];
        w.push_back(x);
    }
    vkUpdateDescriptorSets(c.dev, uint32_t(w.size()), w.data(), 0, nullptr);
}

void upload(const Ctx& c, Img& dst, const void* data, size_t bytes)
{
    Buf st = makeBuf(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    std::memcpy(st.p, data, bytes);
    begin(c);
    barrier(c.cmd, dst.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; r.imageExtent = {dst.e.width, dst.e.height, 1};
    vkCmdCopyBufferToImage(c.cmd, st.b, dst.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    barrier(c.cmd, dst.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    submitWait(c);
    vkUnmapMemory(c.dev, st.m); vkDestroyBuffer(c.dev, st.b, nullptr); vkFreeMemory(c.dev, st.m, nullptr);
}

std::vector<uint8_t> download(const Ctx& c, Img& src)
{
    size_t bytes = size_t(src.e.width) * src.e.height * 4;
    Buf st = makeBuf(c, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    begin(c);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; r.imageExtent = {src.e.width, src.e.height, 1};
    vkCmdCopyImageToBuffer(c.cmd, src.i, VK_IMAGE_LAYOUT_GENERAL, st.b, 1, &r);
    submitWait(c);
    std::vector<uint8_t> out(bytes);
    std::memcpy(out.data(), st.p, bytes);
    vkUnmapMemory(c.dev, st.m); vkDestroyBuffer(c.dev, st.b, nullptr); vkFreeMemory(c.dev, st.m, nullptr);
    return out;
}

template <class T> std::vector<uint8_t> bytesOf(const T& v)
{
    std::vector<uint8_t> b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    return b;
}

uint32_t divUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

struct Method {
    std::string name;
    float sharpness = 2;
    Img tmp;
    Img coefScale, coefUsm;
    std::vector<Pass> passes;
};

// Builds the passes of a method for in -> out (gamescope's constants for each filter).
void build(const Ctx& c, const Pipes& p, const fs::path& spvDir, Method& m, Img& in, Img& out)
{
    const uint32_t iw = in.e.width, ih = in.e.height, ow = out.e.width, oh = out.e.height;
    auto pipe = [&](const std::string& s) { return loadPipe(c, p, spvDir / ("ue_" + s + ".spv")); };
    auto addRcas = [&](Img& src) {
        Pass r; r.shader = "rcas"; r.in = &src; r.out = &out;
        uint32_t con[4] = {};
        FsrRcasCon(con, m.sharpness / 10.0f);
        r.ubo = bytesOf(con);
        r.gx = divUp(ow, 16); r.gy = divUp(oh, 16);
        m.passes.push_back(r);
    };
    if (m.name == "linear") {
        Pass s; s.shader = "linear"; s.in = &in; s.out = &out; s.ubo.resize(16);
        s.gx = divUp(ow, 8); s.gy = divUp(oh, 8);
        m.passes.push_back(s);
    } else if (m.name == "easu" || m.name == "fsr" || m.name == "sgsr") {
        bool rcas = m.name != "easu";
        if (rcas) m.tmp = makeImg(c, VK_FORMAT_R8G8B8A8_UNORM, out.e, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        Pass s; s.in = &in; s.out = rcas ? &m.tmp : &out;
        if (m.name == "sgsr") {
            s.shader = "sgsr"; s.ubo.resize(16); s.gx = divUp(ow, 16); s.gy = divUp(oh, 16);
        } else {
            s.shader = "easu";
            uint32_t con[16] = {};
            FsrEasuCon(con, con + 4, con + 8, con + 12, float(iw), float(ih), float(iw), float(ih), float(ow), float(oh));
            s.ubo.assign(reinterpret_cast<uint8_t*>(con), reinterpret_cast<uint8_t*>(con) + sizeof(con));
            s.gx = divUp(ow, 16); s.gy = divUp(oh, 16);
        }
        m.passes.push_back(s);
        if (rcas) addRcas(m.tmp);
    } else if (m.name == "nis") {
        NISConfig cfg{};
        float sharp = (20.0f - m.sharpness) / 20.0f;
        NVScalerUpdateConfig(cfg, sharp, 0, 0, iw, ih, iw, ih, 0, 0, ow, oh, ow, oh, NISHDRMode::None);
        m.coefScale = makeImg(c, VK_FORMAT_R32G32B32A32_SFLOAT, {kFilterSize / 4, kPhaseCount}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        m.coefUsm = makeImg(c, VK_FORMAT_R32G32B32A32_SFLOAT, {kFilterSize / 4, kPhaseCount}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        upload(c, m.coefScale, coef_scale, sizeof(coef_scale));
        upload(c, m.coefUsm, coef_usm, sizeof(coef_usm));
        Pass s; s.shader = "nis"; s.in = &in; s.out = &out; s.coef0 = &m.coefScale; s.coef1 = &m.coefUsm;
        s.ubo = bytesOf(cfg);
        s.gx = divUp(ow, 32); s.gy = divUp(oh, 24);
        m.passes.push_back(s);
    } else {
        die("unknown method " + m.name);
    }
    for (Pass& s : m.passes) {
        s.pipe = pipe(s.shader);
        s.ubuf = makeBuf(c, std::max<size_t>(s.ubo.size(), 16), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        std::memcpy(s.ubuf.p, s.ubo.data(), s.ubo.size());
        writeSet(c, p, s);
    }
}

// Records the method; timestamp k*2 / k*2+1 around the whole thing when timed.
void record(const Ctx& c, const Pipes& p, Method& m, bool timed)
{
    if (timed) {
        vkCmdResetQueryPool(c.cmd, c.qp, 0, 2);
        vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qp, 0);
    }
    for (size_t i = 0; i < m.passes.size(); i++) {
        Pass& s = m.passes[i];
        if (i) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
        vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &s.set, 0, nullptr);
        vkCmdDispatch(c.cmd, s.gx, s.gy, 1);
    }
    if (timed) vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qp, 1);
}

bool parseSize(const std::string& s, VkExtent2D& e)
{
    unsigned w = 0, h = 0;
    if (std::sscanf(s.c_str(), "%ux%u", &w, &h) != 2 || !w || !h) return false;
    e = {w, h};
    return true;
}

std::vector<uint8_t> loadPng(const fs::path& p, VkExtent2D& e)
{
    int w, h, n;
    stbi_uc* d = stbi_load(p.c_str(), &w, &h, &n, 4);
    if (!d) die("cannot load " + p.string());
    std::vector<uint8_t> v(d, d + size_t(w) * h * 4);
    stbi_image_free(d);
    e = {uint32_t(w), uint32_t(h)};
    return v;
}

// Box (down) / nearest (up) resample on the CPU, only for timing inputs.
std::vector<uint8_t> resampleCpu(const std::vector<uint8_t>& s, VkExtent2D se, VkExtent2D de)
{
    std::vector<uint8_t> d(size_t(de.width) * de.height * 4);
    for (uint32_t y = 0; y < de.height; y++)
        for (uint32_t x = 0; x < de.width; x++) {
            uint32_t x0 = x * se.width / de.width, x1 = std::max(x0 + 1, (x + 1) * se.width / de.width);
            uint32_t y0 = y * se.height / de.height, y1 = std::max(y0 + 1, (y + 1) * se.height / de.height);
            uint32_t acc[4] = {}, n = 0;
            for (uint32_t yy = y0; yy < y1; yy++)
                for (uint32_t xx = x0; xx < x1; xx++, n++)
                    for (int k = 0; k < 4; k++) acc[k] += s[(size_t(yy) * se.width + xx) * 4 + k];
            for (int k = 0; k < 4; k++) d[(size_t(y) * de.width + x) * 4 + k] = uint8_t(acc[k] / n);
        }
    return d;
}

void writePpm(const fs::path& p, const std::vector<uint8_t>& rgba, VkExtent2D e)
{
    std::ofstream f(p, std::ios::binary);
    f << "P6\n" << e.width << " " << e.height << "\n255\n";
    std::vector<uint8_t> rgb(size_t(e.width) * e.height * 3);
    for (size_t i = 0; i < size_t(e.width) * e.height; i++)
        for (int k = 0; k < 3; k++) rgb[i * 3 + k] = rgba[i * 4 + k];
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
}

}  // namespace

int main(int argc, char** argv)
{
    std::string method, spv, inDir, outDir, timeImg;
    VkExtent2D outSize{}, inSize{};
    float sharpness = 2;
    int iters = 200;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) die("missing value for " + a); return argv[++i]; };
        if (a == "--method") method = val();
        else if (a == "--spv") spv = val();
        else if (a == "--in-dir") inDir = val();
        else if (a == "--out-dir") outDir = val();
        else if (a == "--time") timeImg = val();
        else if (a == "--iters") iters = std::stoi(val());
        else if (a == "--sharpness") sharpness = std::stof(val());
        else if (a == "--out-size") { if (!parseSize(val(), outSize)) die("bad --out-size"); }
        else if (a == "--in-size") { if (!parseSize(val(), inSize)) die("bad --in-size"); }
        else die("unknown argument " + a);
    }
    if (method.empty() || spv.empty() || !outSize.width) die("need --method, --spv and --out-size");
    Ctx c = createCtx();
    Pipes p = makePipes(c);
    const VkImageUsageFlags inUse = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags outUse = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    if (!timeImg.empty()) {
        if (!inSize.width) die("--time needs --in-size");
        VkExtent2D se;
        auto src = loadPng(timeImg, se);
        auto px = resampleCpu(src, se, inSize);
        Img in = makeImg(c, VK_FORMAT_R8G8B8A8_UNORM, inSize, inUse);
        Img out = makeImg(c, VK_FORMAT_R8G8B8A8_UNORM, outSize, outUse);
        upload(c, in, px.data(), px.size());
        begin(c);
        barrier(c.cmd, out.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        submitWait(c);
        Method m; m.name = method; m.sharpness = sharpness;
        build(c, p, spv, m, in, out);
        if (m.tmp.i) { begin(c); barrier(c.cmd, m.tmp.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL); submitWait(c); }
        std::vector<double> ms;
        for (int k = 0; k < iters + 10; k++) {
            begin(c);
            record(c, p, m, true);
            submitWait(c);
            uint64_t ts[2];
            VK(vkGetQueryPoolResults(c.dev, c.qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            if (k >= 10) ms.push_back(double(ts[1] - ts[0]) * c.tsPeriod * 1e-6);
        }
        std::sort(ms.begin(), ms.end());
        auto q = [&](double f) { return ms[std::min(ms.size() - 1, size_t(f * ms.size()))]; };
        std::printf("{\"method\": \"%s\", \"in\": \"%ux%u\", \"out\": \"%ux%u\", \"ms_min\": %.4f, \"ms_p10\": %.4f, "
                    "\"ms_median\": %.4f, \"ms_p90\": %.4f, \"iters\": %d}\n",
                    method.c_str(), inSize.width, inSize.height, outSize.width, outSize.height,
                    ms.front(), q(0.1), q(0.5), q(0.9), iters);
        return 0;
    }

    if (inDir.empty() || outDir.empty()) die("need --in-dir and --out-dir (or --time)");
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(inDir))
        if (e.path().extension() == ".png") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.empty()) die("no PNGs in " + inDir);
    fs::create_directories(outDir);
    VkExtent2D e0;
    loadPng(files[0], e0);
    Img in = makeImg(c, VK_FORMAT_R8G8B8A8_UNORM, e0, inUse);
    Img out = makeImg(c, VK_FORMAT_R8G8B8A8_UNORM, outSize, outUse);
    begin(c);
    barrier(c.cmd, out.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    submitWait(c);
    Method m; m.name = method; m.sharpness = sharpness;
    build(c, p, spv, m, in, out);
    if (m.tmp.i) { begin(c); barrier(c.cmd, m.tmp.i, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL); submitWait(c); }
    for (auto& f : files) {
        VkExtent2D e;
        auto px = loadPng(f, e);
        if (e.width != e0.width || e.height != e0.height) die("size changed at " + f.string());
        upload(c, in, px.data(), px.size());
        begin(c);
        record(c, p, m, false);
        submitWait(c);
        writePpm(fs::path(outDir) / (f.stem().string() + ".ppm"), download(c, out), outSize);
    }
    std::printf("%s: %zu frames -> %s\n", method.c_str(), files.size(), outDir.c_str());
    return 0;
}

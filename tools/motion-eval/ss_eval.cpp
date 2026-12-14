// SPDX-License-Identifier: MIT-0
// refrakt-ss-eval: offline, headless replay of PNG frames through one refrakt
// effect (refrakt_gtao / refrakt_ssgi QA, docs/screenspace.md "AO quality").
// Deterministic inputs per frame: colour (PNG), depth (engine inverse depth as
// an .npy uploaded as the "depth" image, or model-res AI depth through the
// depth provider's file mode, which gives the shipped upsample + refine +
// depth.2), optional ground-truth motion (<id>_flow.npy, current -> previous px)
// as "motion". Saves the processed frame (R channel or RGB) as f16 .npy and the
// GPU time of the effect's record() per frame. See tools/motion-eval/README.md.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <refrakt/camera.h>
#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/frame.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#ifdef REFRAKT_EVAL_HAVE_DEPTH
#include "vk_glue.h"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace fs = std::filesystem;

namespace {

const uint32_t kReadbackSpv[] = {
#include "readback.comp.inc"
};

[[noreturn]] void die(const std::string& m)
{
    std::fprintf(stderr, "refrakt-ss-eval: %s\n", m.c_str());
    std::exit(1);
}
#define VKCHECK(x)                                                                         \
    do {                                                                                   \
        VkResult r_ = (x);                                                                 \
        if (r_ != VK_SUCCESS) die(std::string(#x) + " failed: " + std::to_string(r_));    \
    } while (0)

uint16_t toHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0u));
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        m |= 0x800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = sign | (uint32_t(e) << 10) | (m >> 13);
    if (m & 0x1000u) ++h;
    return uint16_t(h);
}

bool writeNpyF16(const fs::path& p, const std::vector<size_t>& shape, const std::vector<uint16_t>& data)
{
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    sh += ")";
    std::string hdr = "{'descr': '<f2', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t total = 10 + hdr.size() + 1;
    hdr.append((64 - total % 64) % 64, ' ');
    hdr += '\n';
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t len = uint16_t(hdr.size());
    f.write(reinterpret_cast<const char*>(&len), 2);
    f.write(hdr.data(), std::streamsize(hdr.size()));
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 2));
    return bool(f);
}

// Minimal .npy reader: <f2 / <f4, C order.
bool readNpy(const fs::path& p, std::vector<float>& out, std::vector<size_t>& shape)
{
    std::ifstream f(p, std::ios::binary);
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint32_t len = 0;
    if (magic[6] == 1) {
        uint16_t l;
        f.read(reinterpret_cast<char*>(&l), 2);
        len = l;
    } else {
        f.read(reinterpret_cast<char*>(&len), 4);
    }
    std::string hdr(len, ' ');
    f.read(hdr.data(), len);
    const bool f16 = hdr.find("'<f2'") != std::string::npos;
    if (!f16 && hdr.find("'<f4'") == std::string::npos) return false;
    size_t a = hdr.find('(', hdr.find("'shape'")), b = hdr.find(')', a);
    shape.clear();
    size_t n = 1;
    for (std::string t = hdr.substr(a + 1, b - a - 1); !t.empty();) {
        size_t c = t.find(',');
        std::string v = t.substr(0, c);
        if (v.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoul(v)), n *= shape.back();
        if (c == std::string::npos) break;
        t = t.substr(c + 1);
    }
    out.resize(n);
    if (f16) {
        std::vector<uint16_t> h(n);
        f.read(reinterpret_cast<char*>(h.data()), std::streamsize(n * 2));
        for (size_t i = 0; i < n; ++i) {
            const uint32_t e = (h[i] >> 10) & 0x1f, m = h[i] & 0x3ffu;
            float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 0x400u), int(e) - 25);
            out[i] = (h[i] & 0x8000u) ? -v : v;
        }
    } else {
        f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * 4));
    }
    return bool(f);
}

double percentile(std::vector<double> v, double q)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double pos = q * double(v.size() - 1);
    size_t i = size_t(pos);
    double f = pos - double(i);
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

std::string subst(std::string pat, const std::string& id)
{
    for (size_t p; (p = pat.find("{id}")) != std::string::npos;) pat.replace(p, 4, id);
    return pat;
}

struct Args {
    std::vector<std::string> frames;  // PNG paths
    std::string out, effect = "refrakt_gtao";
    std::vector<std::pair<std::string, float>> params;
    std::string engineDepth;  // .npy pattern ({id} = frame stem), refrakt engine format 0..1
    std::string aiDepth;      // model-res .npy pattern through the depth provider (file mode)
    std::string flow;         // .npy pattern, HxWx2 current -> previous px (at the PNG size)
    std::string camera;       // engine camera for every frame (camera uniforms, docs/contracts.md)
    uint32_t resW = 0, resH = 0;
    int repeat = 1;           // records per frame (static accumulation)
    int saveFrom = 0;         // save records with index >= this (default: the last record of every frame)
    bool saveAll = false;     // save every record from saveFrom on
    bool rgb = false;         // save RGB instead of R
    bool save = true;
    bool saveDepth = false;   // also save the depth provider's output (working res, R) as <n>_<id>_depth.npy
    bool timeDepth = false;   // GPU time of the depth provider's record() (upsample + refine) -> timing.json
    int gpu = -1;
};

Args parseArgs(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + s);
            return argv[++i];
        };
        if (s == "--frames") {
            std::stringstream ss(next());
            for (std::string t; std::getline(ss, t, ',');) a.frames.push_back(t);
        } else if (s == "--seq") {  // DIR:FIRST:COUNT, frames DIR/seq-%06d.png
            std::string v = next();
            size_t c2 = v.rfind(':'), c1 = v.rfind(':', c2 - 1);
            std::string dir = v.substr(0, c1);
            int first = std::stoi(v.substr(c1 + 1, c2 - c1 - 1)), count = std::stoi(v.substr(c2 + 1));
            for (int k = first; k < first + count; ++k) {
                char b[64];
                std::snprintf(b, sizeof b, "/seq-%06d.png", k);
                a.frames.push_back(dir + b);
            }
        } else if (s == "--out") a.out = next();
        else if (s == "--effect") a.effect = next();
        else if (s == "--param") {
            std::string v = next();
            size_t e = v.find('=');
            if (e == std::string::npos) die("--param NAME=VALUE");
            a.params.emplace_back(v.substr(0, e), std::stof(v.substr(e + 1)));
        } else if (s == "--engine-depth") a.engineDepth = next();
        else if (s == "--ai-depth") a.aiDepth = next();
        else if (s == "--flow") a.flow = next();
        else if (s == "--camera") a.camera = next();
        else if (s == "--res") {
            std::string v = next();
            if (std::sscanf(v.c_str(), "%ux%u", &a.resW, &a.resH) != 2) die("--res WxH");
        } else if (s == "--repeat") a.repeat = std::max(1, std::stoi(next()));
        else if (s == "--save-from") a.saveFrom = std::stoi(next()), a.saveAll = true;
        else if (s == "--rgb") a.rgb = true;
        else if (s == "--no-save") a.save = false;
        else if (s == "--save-depth") a.saveDepth = true;
        else if (s == "--time-depth") a.timeDepth = true;
        else if (s == "--gpu") a.gpu = std::stoi(next());
        else {
            std::puts(
                "usage: refrakt-ss-eval (--frames A.png,B.png | --seq DIR:FIRST:COUNT) --out DIR\n"
                "  --effect NAME --param K=V ...   effect and its parameters\n"
                "  --engine-depth PAT   engine inverse depth .npy (refrakt format 0..1, {id} = frame stem)\n"
                "  --ai-depth PAT       model-res depth .npy through the depth provider (upsample, refine, depth.2)\n"
                "  --flow PAT           ground-truth motion .npy HxWx2 (current -> previous px)\n"
                "  --camera FILE        Source engine camera for every frame: 16 floats clip-from-world\n"
                "                       (row-major, as frames.jsonl \"viewproj\"), then the depth decode\n"
                "                       device z = A * depth + B (A B) of the --engine-depth values\n"
                "  --res WxH --repeat N --save-from K --rgb --no-save\n"
                "  --save-depth         also save the AI depth provider output as <n>_<id>_depth.npy\n"
                "  --time-depth         GPU time of the depth provider record() (timing.json depth_*)");
            std::exit(s == "-h" || s == "--help" ? 0 : 2);
        }
    }
    if (a.frames.empty() || a.out.empty()) die("need frames and --out");
    if (a.engineDepth.empty() == a.aiDepth.empty()) die("need exactly one of --engine-depth / --ai-depth");
    return a;
}

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    float tsPeriod = 1;
    VkPhysicalDeviceMemoryProperties mem{};
};

uint32_t memType(const Ctx& c, uint32_t bits, VkMemoryPropertyFlags want)
{
    for (uint32_t i = 0; i < c.mem.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (c.mem.memoryTypes[i].propertyFlags & want) == want) return i;
    die("no memory type");
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    VkDeviceSize size = 0;
};
Buf makeBuf(const Ctx& c, VkDeviceSize size, VkBufferUsageFlags usage)
{
    Buf b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    VKCHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(c.dev, b.buf, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = r.size;
    ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.mem));
    VKCHECK(vkBindBufferMemory(c.dev, b.buf, b.mem, 0));
    VKCHECK(vkMapMemory(c.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}
void freeBuf(const Ctx& c, Buf& b)
{
    if (b.buf) vkDestroyBuffer(c.dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(c.dev, b.mem, nullptr);
    b = {};
}

struct Image {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkExtent2D ext{};
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};
Image makeImage(const Ctx& c, VkFormat fmt, VkExtent2D ext, VkImageUsageFlags usage)
{
    Image im;
    im.ext = ext;
    im.fmt = fmt;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {ext.width, ext.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    VKCHECK(vkCreateImage(c.dev, &ci, nullptr, &im.img));
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(c.dev, im.img, &r);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = r.size;
    ai.memoryTypeIndex = memType(c, r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &im.mem));
    VKCHECK(vkBindImageMemory(c.dev, im.img, im.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VKCHECK(vkCreateImageView(c.dev, &vi, nullptr, &im.view));
    return im;
}
void freeImage(const Ctx& c, Image& im)
{
    if (im.view) vkDestroyImageView(c.dev, im.view, nullptr);
    if (im.img) vkDestroyImage(c.dev, im.img, nullptr);
    if (im.mem) vkFreeMemory(c.dev, im.mem, nullptr);
    im = {};
}

void imageBarrier(VkCommandBuffer cmd, VkImage img, VkImageLayout from, VkImageLayout to)
{
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}
void memoryBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

Ctx createDevice(const Args& a)
{
    Ctx c;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "refrakt-ss-eval";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VKCHECK(vkCreateInstance(&ici, nullptr, &c.inst));
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(c.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(c.inst, &n, devs.data());
    if (devs.empty()) die("no Vulkan device");
    c.phys = devs[0];
    if (a.gpu >= 0 && size_t(a.gpu) < devs.size()) c.phys = devs[size_t(a.gpu)];
    else
        for (auto d : devs) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { c.phys = d; break; }
        }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c.phys, &props);
    c.tsPeriod = props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> fams(n);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, fams.data());
    c.family = UINT32_MAX;
    for (uint32_t i = 0; i < n; ++i)
        if ((fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            c.family = i;
            break;
        }
    if (c.family == UINT32_MAX) die("no graphics+compute queue");
    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = c.family;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    VKCHECK(vkCreateDevice(c.phys, &dci, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.family, 0, &c.queue);
    return c;
}

#ifdef REFRAKT_EVAL_HAVE_DEPTH
refrakt::depth::VkHost g_depthHost;
bool g_depthHostSet = false;
void setDepthHost(const Ctx& c)
{
    g_depthHost.getDeviceProcAddr = vkGetDeviceProcAddr;
    g_depthHost.memProps = c.mem;
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(c.phys, &p2);
    std::memcpy(g_depthHost.deviceUUID, id.deviceUUID, 16);
    g_depthHost.vendorID = p2.properties.vendorID;
    g_depthHost.externalMemoryFd = false;
    g_depthHostSet = true;
}
#endif

// Copies a sampled float image into a float32 buffer (readback.comp).
struct Readback {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    void init(const Ctx& c)
    {
        VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 2;
        dl.pBindings = b;
        VKCHECK(vkCreateDescriptorSetLayout(c.dev, &dl, nullptr, &dsl));
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &dsl;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pr;
        VKCHECK(vkCreatePipelineLayout(c.dev, &pl, nullptr, &layout));
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = sizeof(kReadbackSpv);
        sm.pCode = kReadbackSpv;
        VkShaderModule mod;
        VKCHECK(vkCreateShaderModule(c.dev, &sm, nullptr, &mod));
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = mod;
        cp.stage.pName = "main";
        cp.layout = layout;
        VKCHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));
        vkDestroyShaderModule(c.dev, mod, nullptr);
        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 4;
        dp.poolSizeCount = 2;
        dp.pPoolSizes = ps;
        VKCHECK(vkCreateDescriptorPool(c.dev, &dp, nullptr, &pool));
        VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
        sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VKCHECK(vkCreateSampler(c.dev, &sc, nullptr, &sampler));
    }
    void destroy(const Ctx& c)
    {
        vkDestroySampler(c.dev, sampler, nullptr);
        vkDestroyDescriptorPool(c.dev, pool, nullptr);
        vkDestroyPipeline(c.dev, pipe, nullptr);
        vkDestroyPipelineLayout(c.dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(c.dev, dsl, nullptr);
    }
    // reset() once per command buffer before its record() calls (up to 4 per command buffer)
    void reset(const Ctx& c) { vkResetDescriptorPool(c.dev, pool, 0); }
    void record(const Ctx& c, VkCommandBuffer cmd, VkImageView view, VkExtent2D ext, int ch, const Buf& out)
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet set;
        VKCHECK(vkAllocateDescriptorSets(c.dev, &ai, &set));
        VkDescriptorImageInfo ii{sampler, view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bi{out.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstSet = w[1].dstSet = set;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &ii;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &bi;
        vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        int32_t pc[4] = {int32_t(ext.width), int32_t(ext.height), ch, 0};
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
    }
};

// Uploads a float .npy (H x W x ch, ch 1 or 2) into an R32F / RG32F image at `ext`
// (nearest resample; motion vectors are scaled with the size).
void uploadNpy(VkCommandBuffer cmd, const fs::path& p, VkExtent2D ext, int ch, Buf& stage, const Image& dst)
{
    std::vector<float> v;
    std::vector<size_t> sh;
    if (!readNpy(p, v, sh) || sh.size() < 2) die("cannot read " + p.string());
    const size_t H = sh[0], W = sh[1], C = sh.size() > 2 ? sh[2] : 1;
    if (int(C) < ch) die(p.string() + ": too few channels");
    float* o = static_cast<float*>(stage.map);
    const float sx = float(ext.width) / float(W), sy = float(ext.height) / float(H);
    for (uint32_t y = 0; y < ext.height; ++y)
        for (uint32_t x = 0; x < ext.width; ++x) {
            const size_t ix = std::min(W - 1, size_t((x + 0.5) * W / ext.width));
            const size_t iy = std::min(H - 1, size_t((y + 0.5) * H / ext.height));
            for (int k = 0; k < ch; ++k) {
                float f = v[(iy * W + ix) * C + size_t(k)];
                if (ch == 2) f *= k == 0 ? sx : sy;
                if (!std::isfinite(f)) f = 0.f;
                o[(size_t(y) * ext.width + x) * size_t(ch) + size_t(k)] = f;
            }
        }
    imageBarrier(cmd, dst.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {ext.width, ext.height, 1};
    vkCmdCopyBufferToImage(cmd, stage.buf, dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    imageBarrier(cmd, dst.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
}

}  // namespace

int main(int argc, char** argv)
{
    Args a = parseArgs(argc, argv);
    fs::create_directories(a.out);
    if (!std::getenv("REFRAKT_LOG_FILE")) setenv("REFRAKT_LOG_FILE", (fs::path(a.out) / "refrakt.log").c_str(), 1);
    int w0, h0, n0;
    if (!stbi_info(a.frames[0].c_str(), &w0, &h0, &n0)) die("cannot read " + a.frames[0]);
    const VkExtent2D ext = a.resW ? VkExtent2D{a.resW, a.resH} : VkExtent2D{uint32_t(w0), uint32_t(h0)};
    Ctx c = createDevice(a);
    refrakt::DeviceDispatch dispatch{};
    if (!refrakt::loadDeviceDispatch(dispatch, c.inst, vkGetInstanceProcAddr, c.dev, vkGetDeviceProcAddr))
        die("device dispatch incomplete");
    refrakt::ResourcePool pool(c.dev, c.phys, &dispatch);
    refrakt::ShaderCache shaders(c.dev, c.phys, &dispatch, (fs::path(a.out) / ".cache").string());
    refrakt::ProviderSet providers;

    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image color = makeImage(c, VK_FORMAT_R16G16B16A16_SFLOAT, ext, u);
    Image src{}, depthImg{}, flowImg{};
    if (!a.engineDepth.empty()) depthImg = makeImage(c, VK_FORMAT_R32_SFLOAT, ext, u);
    if (!a.flow.empty()) flowImg = makeImage(c, VK_FORMAT_R32G32_SFLOAT, ext, u);
    Buf upload{}, depthStage{}, flowStage{};
    if (depthImg.img) depthStage = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (flowImg.img) flowStage = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf outBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Buf depthBuf;
    if (a.saveDepth) depthBuf = makeBuf(c, VkDeviceSize(ext.width) * ext.height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Readback rb;
    rb.init(c);

    VkCommandPool cpool;
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = c.family;
    VKCHECK(vkCreateCommandPool(c.dev, &cpi, nullptr, &cpool));
    VkCommandBuffer cmds[2];
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cpool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 2;
    VKCHECK(vkAllocateCommandBuffers(c.dev, &cai, cmds));
    VkCommandBuffer pre = cmds[0], cmd = cmds[1];
    VkFence fence;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHECK(vkCreateFence(c.dev, &fci, nullptr, &fence));
    VkQueryPool qpool;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 4;
    VKCHECK(vkCreateQueryPool(c.dev, &qci, nullptr, &qpool));

    auto submit = [&](std::vector<VkCommandBuffer> cbs) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = uint32_t(cbs.size());
        si.pCommandBuffers = cbs.data();
        VKCHECK(vkQueueSubmit(c.queue, 1, &si, fence));
        VKCHECK(vkWaitForFences(c.dev, 1, &fence, VK_TRUE, 20'000'000'000ull));
        VKCHECK(vkResetFences(c.dev, 1, &fence));
    };
    refrakt::CameraInfo camera;
    if (!a.camera.empty()) {
        std::ifstream cf(a.camera);
        for (float& v : camera.viewProj) cf >> v;
        cf >> camera.depthScale >> camera.depthBias;
        if (!cf) die("--camera: need 18 numbers in " + a.camera);
        camera.valid = camera.depthValid = true;
        camera.engine = refrakt::CameraEngine::Source;
        refrakt::engineWorldFrame(camera.engine, camera.worldUp, camera.unitsPerMeter);
        if (!refrakt::deriveCamera(camera.viewProj).ok) die("--camera: not a perspective camera");
    }
    auto makeCtx = [&](uint64_t frame) {
        refrakt::FrameContext ctx;
        if (camera.valid) ctx.camera = &camera;
        ctx.device = c.dev;
        ctx.phys = c.phys;
        ctx.vk = &dispatch;
        ctx.cmd = cmd;
        ctx.queueFamily = c.family;
        ctx.frameIndex = frame;
        ctx.deltaSeconds = 1.0 / 60.0;
        ctx.timeSeconds = double(frame) / 60.0;
        ctx.color = {color.img, color.view, color.fmt, ext, VK_IMAGE_LAYOUT_GENERAL};
        ctx.providers = &providers;
        ctx.pool = &pool;
        ctx.shaders = &shaders;
        ctx.framesInFlight = 2;
        ctx.apiVersion = VK_API_VERSION_1_3;
        return ctx;
    };
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cmd, &bi));
        imageBarrier(cmd, color.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VKCHECK(vkEndCommandBuffer(cmd));
        submit({cmd});
    }

    std::unique_ptr<refrakt::Provider> depth;
    if (!a.aiDepth.empty()) {
#ifdef REFRAKT_EVAL_HAVE_DEPTH
        setDepthHost(c);
        setenv("REFRAKT_DEPTH_FILE", subst(a.aiDepth, fs::path(a.frames[0]).stem().string()).c_str(), 1);
        depth = refrakt::createProvider("depth");
        if (!depth) die("depth provider not registered");
        refrakt::FrameContext ctx = makeCtx(0);
        if (!depth->init(ctx)) die("depth provider init failed");
#else
        die("built without the depth provider");
#endif
    }
    // shader-only effects from effects.json (REFRAKT_EFFECTS_DIR=<build>/shaders/effects first)
    if (!refrakt::hasEffect(a.effect)) refrakt::registerGenericEffectsFromDefaultDirs();
    std::unique_ptr<refrakt::Effect> effect = refrakt::createEffect(a.effect);
    if (!effect) die("unknown effect " + a.effect);
    for (auto& [k, v] : a.params) effect->setParam(k, v);
    {
        refrakt::FrameContext ctx = makeCtx(0);
        if (!effect->init(ctx)) die("effect init failed");
    }

    std::vector<double> gpuMs, depthMs;
    std::ofstream frames(fs::path(a.out) / "frames.jsonl");
    uint64_t frameIndex = 0;
    const int total = int(a.frames.size()) * a.repeat;
    for (size_t fi = 0; fi < a.frames.size(); ++fi) {
        const std::string& png = a.frames[fi];
        const std::string id = fs::path(png).stem().string();
        int w, h, nc;
        stbi_uc* px = stbi_load(png.c_str(), &w, &h, &nc, 4);
        if (!px) die("cannot decode " + png);
        VkDeviceSize bytes = VkDeviceSize(w) * h * 4;
        if (!upload.buf || upload.size < bytes) {
            freeBuf(c, upload);
            upload = makeBuf(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        std::memcpy(upload.map, px, bytes);
        stbi_image_free(px);
        if (!src.img || src.ext.width != uint32_t(w) || src.ext.height != uint32_t(h)) {
            vkDeviceWaitIdle(c.dev);
            freeImage(c, src);
            src = makeImage(c, VK_FORMAT_R8G8B8A8_UNORM, {uint32_t(w), uint32_t(h)},
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        if (depth) setenv("REFRAKT_DEPTH_FILE", subst(a.aiDepth, id).c_str(), 1);
        for (int rep = 0; rep < a.repeat; ++rep, ++frameIndex) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHECK(vkBeginCommandBuffer(pre, &bi));
            vkCmdResetQueryPool(pre, qpool, 0, 4);
            // copy-in: PNG -> RGBA16F working image (DisplaySdr), every record (the effect writes it)
            imageBarrier(pre, src.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {uint32_t(w), uint32_t(h), 1};
            vkCmdCopyBufferToImage(pre, upload.buf, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            imageBarrier(pre, src.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            imageBarrier(pre, color.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageBlit blit{};
            blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            blit.srcOffsets[1] = {w, h, 1};
            blit.dstOffsets[1] = {int32_t(ext.width), int32_t(ext.height), 1};
            vkCmdBlitImage(pre, src.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, color.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &blit, VK_FILTER_LINEAR);
            imageBarrier(pre, color.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
            if (rep == 0 && depthImg.img) uploadNpy(pre, subst(a.engineDepth, id), ext, 1, depthStage, depthImg);
            if (flowImg.img) {
                if (rep == 0 && fi > 0) uploadNpy(pre, subst(a.flow, id), ext, 2, flowStage, flowImg);
                else if (rep == 1 || (rep == 0 && fi == 0)) {  // static repeats / first frame: zero motion
                    std::memset(flowStage.map, 0, size_t(ext.width) * ext.height * 8);
                    imageBarrier(pre, flowImg.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    VkBufferImageCopy r{};
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    r.imageExtent = {ext.width, ext.height, 1};
                    vkCmdCopyBufferToImage(pre, flowStage.buf, flowImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
                    imageBarrier(pre, flowImg.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
                }
            }
            memoryBarrier(pre);
            VKCHECK(vkEndCommandBuffer(pre));

            VKCHECK(vkBeginCommandBuffer(cmd, &bi));
            refrakt::FrameContext ctx = makeCtx(frameIndex);
            pool.beginFrame(frameIndex);
            providers.clearImages();
            if (flowImg.img) providers.setImage("motion", {flowImg.img, flowImg.view, flowImg.fmt, ext, VK_IMAGE_LAYOUT_GENERAL});
            if (depthImg.img) providers.setImage("depth", {depthImg.img, depthImg.view, depthImg.fmt, ext, VK_IMAGE_LAYOUT_GENERAL});
            if (depth) {
                if (a.timeDepth) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 2);
                depth->record(ctx);
                if (a.timeDepth) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);
                if (const refrakt::ImageRef* o = depth->output()) providers.setImage("depth", *o);
                if (const refrakt::ImageRef* o = depth->output2()) providers.setImage("depth.2", *o);
            }
            memoryBarrier(cmd);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            effect->record(ctx);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            memoryBarrier(cmd);
            const bool lastRep = rep == a.repeat - 1;
            const bool saveThis = a.save && (a.saveAll ? int(frameIndex) >= a.saveFrom : lastRep);
            rb.reset(c);
            if (saveThis) rb.record(c, cmd, color.view, ext, a.rgb ? 3 : 1, outBuf);
            const refrakt::ImageRef* dOut = depth ? depth->output() : nullptr;
            if (saveThis && a.saveDepth && dOut) rb.record(c, cmd, dOut->view, ext, 1, depthBuf);
            VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0,
                                 nullptr, 0, nullptr);
            VKCHECK(vkEndCommandBuffer(cmd));
            submit({pre, cmd});
            uint64_t ts[2] = {0, 0};
            double gms = -1;
            if (vkGetQueryPoolResults(c.dev, qpool, 0, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                gms = double(ts[1] - ts[0]) * c.tsPeriod * 1e-6;
            if (frameIndex >= 4) gpuMs.push_back(gms);
            if (a.timeDepth && depth && frameIndex >= 4 &&
                vkGetQueryPoolResults(c.dev, qpool, 2, 2, 16, ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                depthMs.push_back(double(ts[1] - ts[0]) * c.tsPeriod * 1e-6);
            if (saveThis) {
                const int ch = a.rgb ? 3 : 1;
                const float* v = static_cast<const float*>(outBuf.map);
                std::vector<uint16_t> h16(size_t(ext.width) * ext.height * size_t(ch));
                for (size_t i = 0; i < h16.size(); ++i) h16[i] = toHalf(v[i]);
                char name[96];
                std::snprintf(name, sizeof name, "%05llu_%s.npy", (unsigned long long)frameIndex, id.c_str());
                std::vector<size_t> shape{ext.height, ext.width};
                if (ch > 1) shape.push_back(size_t(ch));
                writeNpyF16(fs::path(a.out) / name, shape, h16);
                if (a.saveDepth && dOut) {
                    const float* dv = static_cast<const float*>(depthBuf.map);
                    std::vector<uint16_t> d16(size_t(ext.width) * ext.height);
                    for (size_t i = 0; i < d16.size(); ++i) d16[i] = toHalf(dv[i]);
                    std::snprintf(name, sizeof name, "%05llu_%s_depth.npy", (unsigned long long)frameIndex, id.c_str());
                    writeNpyF16(fs::path(a.out) / name, {ext.height, ext.width}, d16);
                }
            }
            frames << "{\"index\": " << frameIndex << ", \"id\": \"" << id << "\", \"gpu_ms\": " << gms << "}\n";
        }
    }
    std::ofstream tj(fs::path(a.out) / "timing.json");
    tj << "{\"effect\": \"" << a.effect << "\", \"width\": " << ext.width << ", \"height\": " << ext.height
       << ", \"records\": " << total << ", \"median_ms\": " << percentile(gpuMs, 0.5)
       << ", \"p10_ms\": " << percentile(gpuMs, 0.1) << ", \"p90_ms\": " << percentile(gpuMs, 0.9);
    if (!depthMs.empty())
        tj << ", \"depth_median_ms\": " << percentile(depthMs, 0.5) << ", \"depth_p10_ms\": " << percentile(depthMs, 0.1);
    tj << "}\n";
    tj.close();
    std::printf("%s %ux%u: %d records, gpu median %.3f ms p10 %.3f ms\n", a.effect.c_str(), ext.width, ext.height,
                total, percentile(gpuMs, 0.5), percentile(gpuMs, 0.1));
    vkDeviceWaitIdle(c.dev);
    effect.reset();
    depth.reset();
    pool.destroyAll();
    shaders.destroy();
    vkDestroyQueryPool(c.dev, qpool, nullptr);
    vkDestroyFence(c.dev, fence, nullptr);
    vkDestroyCommandPool(c.dev, cpool, nullptr);
    freeBuf(c, upload);
    freeBuf(c, depthStage);
    freeBuf(c, flowStage);
    freeBuf(c, outBuf);
    freeBuf(c, depthBuf);
    freeImage(c, src);
    freeImage(c, color);
    freeImage(c, depthImg);
    freeImage(c, flowImg);
    rb.destroy(c);
    vkDestroyDevice(c.dev, nullptr);
    vkDestroyInstance(c.inst, nullptr);
    return 0;
}

#ifdef REFRAKT_EVAL_HAVE_DEPTH
namespace refrakt::depth {
bool depthQueryVkHost(const FrameContext&, VkHost& out)
{
    if (!g_depthHostSet) return false;
    out = g_depthHost;
    return true;
}
}  // namespace refrakt::depth
#endif

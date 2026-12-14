// SPDX-License-Identifier: MIT-0
// refrakt-lw-bench: Linux end of lw_protocol.h without a game. Starts the Wine Frame Warp
// helper (--serve), takes its shared images (pidfd_getfd), and runs N frames of the
// per-frame hop the layer will do, timing each part:
//   copy-in   GPU copy of the HUD-less frame + depth (+ UI) into the shared images, fence wait
//   hop       REQ write -> helper reads, records, submits NGX latewarp, waits -> DONE read
//   copy-out  GPU copy of the warped output into a "swapchain" image, fence wait
// "added" = copy-in + hop + copy-out: what Frame Warp adds between the latest mouse
// sample (cameras written right before REQ: only hop + copy-out) and present.
//   refrakt-lw-bench [--replay DIR] [--frames N] [--hud] [--spin] [--png OUT.ppm] -- <wine helper.exe ...>
// The helper command gets "--serve CTRL REQ DONE W H" appended.
#include "../include/lw_protocol.h"

#include <vulkan/vulkan.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif

using namespace refrakt::lw;
using Clock = std::chrono::steady_clock;

namespace {
VkDevice dev;
VkQueue queue;
VkCommandPool pool;
VkPhysicalDeviceMemoryProperties memProps;

uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

struct Image {
  VkImage img = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
};

bool createImage(Image& o, VkFormat fmt, uint32_t w, uint32_t h, int importFd, VkDeviceSize importSize) {
  VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
  emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.pNext = importFd >= 0 ? &emi : nullptr;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {w, h, 1};
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = kUsage;
  if (vkCreateImage(dev, &ci, nullptr, &o.img) != VK_SUCCESS) return false;
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(dev, o.img, &req);
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  imp.fd = importFd;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.image = o.img;
  if (importFd >= 0) imp.pNext = &ded;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = importFd >= 0 ? static_cast<void*>(&imp) : static_cast<void*>(&ded);
  ai.allocationSize = importFd >= 0 ? importSize : req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkResult r = vkAllocateMemory(dev, &ai, nullptr, &o.mem);
  if (r != VK_SUCCESS) {
    std::printf("allocate/import (fd %d) = %d\n", importFd, r);
    return false;
  }
  vkBindImageMemory(dev, o.img, o.mem, 0);
  return true;
}

VkCommandBuffer cmdBegin() {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool;
  ai.commandBufferCount = 1;
  VkCommandBuffer c;
  vkAllocateCommandBuffers(dev, &ai, &c);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(c, &bi);
  return c;
}
void submitWait(VkCommandBuffer c, VkFence f) {
  vkEndCommandBuffer(c);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &c;
  vkResetFences(dev, 1, &f);
  vkQueueSubmit(queue, 1, &si, f);
  vkWaitForFences(dev, 1, &f, VK_TRUE, UINT64_MAX);
  vkFreeCommandBuffers(dev, pool, 1, &c);
}
void barrier(VkCommandBuffer c) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                       nullptr, 0, nullptr);
}
void toGeneral(VkCommandBuffer c, VkImage i) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = i;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &b);
}
void copyImg(VkCommandBuffer c, VkImage src, VkImage dst, uint32_t w, uint32_t h) {
  VkImageCopy r{};
  r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.extent = {w, h, 1};
  vkCmdCopyImage(c, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
}
struct Staging {
  VkBuffer buf;
  VkDeviceMemory mem;
  void* map;
};
Staging staging(size_t bytes, VkBufferUsageFlags usage) {
  Staging s{};
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = bytes;
  bci.usage = usage;
  vkCreateBuffer(dev, &bci, nullptr, &s.buf);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, s.buf, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  vkAllocateMemory(dev, &ai, nullptr, &s.mem);
  vkBindBufferMemory(dev, s.buf, s.mem, 0);
  vkMapMemory(dev, s.mem, 0, bytes, 0, &s.map);
  return s;
}
bool readAll(const std::string& p, std::vector<uint8_t>& out) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  out.resize(size_t(std::ftell(f)));
  std::fseek(f, 0, SEEK_SET);
  bool ok = std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

// Row-vector camera maths (same convention as the helper).
void ident(float* m) { std::memset(m, 0, 64); m[0] = m[5] = m[10] = m[15] = 1; }
void yawView(float* m, float deg) {
  float y = deg * 3.14159265f / 180.f;
  ident(m);
  m[0] = std::cos(y); m[2] = -std::sin(y); m[8] = std::sin(y); m[10] = std::cos(y);
}
void persp(float* m, float fovy, float aspect, float n) {  // reversed Z, far at infinity
  std::memset(m, 0, 64);
  float ys = 1.f / std::tan(fovy * 3.14159265f / 360.f);
  m[0] = ys / aspect; m[5] = ys; m[10] = 0; m[11] = 1; m[14] = n;
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))];
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string replay, png;
  int frames = 300;
  bool hud = false, spin = false;
  int sep = 1;
  for (; sep < argc && std::strcmp(argv[sep], "--") != 0; ++sep) {
    std::string a = argv[sep];
    if (a == "--replay" && sep + 1 < argc) replay = argv[++sep];
    else if (a == "--frames" && sep + 1 < argc) frames = std::atoi(argv[++sep]);
    else if (a == "--hud") hud = true;
    else if (a == "--spin") spin = true;
    else if (a == "--png" && sep + 1 < argc) png = argv[++sep];
  }
  if (sep + 1 >= argc) {
    std::fprintf(stderr, "usage: %s [--replay DIR] [--frames N] [--hud] [--spin] -- <helper command>\n", argv[0]);
    return 2;
  }
  uint32_t W = 1920, H = 1080;
  float fovy = 59.8f, nearZ = 7.f;
  std::vector<uint8_t> colour, depthBytes, ui, fin;
  if (!replay.empty()) {
    std::vector<uint8_t> meta;
    if (!readAll(replay + "/meta.txt", meta)) return 2;
    meta.push_back(0);
    float farZ;
    int inv;
    std::sscanf(reinterpret_cast<char*>(meta.data()), "%u %u %f %f %f %d", &W, &H, &fovy, &nearZ, &farZ, &inv);
    readAll(replay + "/hudless.rgba", colour);
    readAll(replay + "/depth.f32", depthBytes);
    if (hud) { readAll(replay + "/ui.rgba", ui); readAll(replay + "/final.rgba", fin); }
  }
  if (colour.size() != size_t(W) * H * 4) colour.assign(size_t(W) * H * 4, 128);
  if (depthBytes.size() != size_t(W) * H * 4) {
    std::vector<float> d(size_t(W) * H, 0.05f);
    depthBytes.assign(reinterpret_cast<uint8_t*>(d.data()), reinterpret_cast<uint8_t*>(d.data()) + d.size() * 4);
  }
  if (hud && ui.size() != colour.size()) ui.assign(colour.size(), 0);
  if (hud && fin.size() != colour.size()) fin = colour;

  // Vulkan.
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst;
  if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return 3;
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> pds(n);
  vkEnumeratePhysicalDevices(inst, &n, pds.data());
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  for (auto p : pds) {
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(p, &pp);
    if (pp.vendorID == 0x10DE) { phys = p; break; }
  }
  if (!phys) return 3;
  vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = 0;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  const char* exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 1;
  dci.ppEnabledExtensionNames = exts;
  if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return 3;
  vkGetDeviceQueue(dev, 0, 0, &queue);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  vkCreateCommandPool(dev, &pci, nullptr, &pool);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  vkCreateFence(dev, &fci, nullptr, &fence);

  // Control block + FIFOs.
  const char* rt = std::getenv("XDG_RUNTIME_DIR");
  std::string dir = std::string(rt && *rt ? rt : "/tmp") + "/refrakt-lw-" + std::to_string(getpid());
  mkdir(dir.c_str(), 0700);
  std::string ctrl = dir + "/ctrl", req = dir + "/req", done = dir + "/done";
  int cfd = open(ctrl.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (cfd < 0 || ftruncate(cfd, sizeof(LwControl)) != 0) return 4;
  auto* ctl = static_cast<LwControl*>(mmap(nullptr, sizeof(LwControl), PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0));
  std::memset(ctl, 0, sizeof *ctl);
  ctl->magic = kMagic;
  ctl->version = kVersion;
  ctl->width = W;
  ctl->height = H;
  ctl->depthInverted = 1;
  ctl->useHud = hud;
  mkfifo(req.c_str(), 0600);
  mkfifo(done.c_str(), 0600);
  int reqFd = open(req.c_str(), O_RDWR), doneFd = open(done.c_str(), O_RDWR);
  auto winPath = [](const std::string& p) {
    std::string w = "Z:" + p;
    std::replace(w.begin(), w.end(), '/', '\\');
    return w;
  };
  std::vector<std::string> args(argv + sep + 1, argv + argc);
  for (auto s : {std::string("--serve"), winPath(ctrl), winPath(req), winPath(done), std::to_string(W),
                 std::to_string(H)})
    args.push_back(s);
  if (spin) args.push_back("--spin");
  std::vector<char*> av;
  for (auto& a : args) av.push_back(a.data());
  av.push_back(nullptr);
  auto tStart = Clock::now();
  pid_t pid = fork();
  if (pid == 0) {
    close(reqFd);
    close(doneFd);
    execvp(av[0], av.data());
    _exit(127);
  }
  auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  LwMsg m{};
  if (read(doneFd, &m, sizeof m) != sizeof m || m.type != kReady) {
    std::printf("RESULT bench: helper failed (%s)\n", ctl->status);
    kill(pid, SIGTERM);
    waitpid(pid, nullptr, 0);
    return 5;
  }
  std::printf("bench: helper ready after %.0f ms: %s\n", ms(tStart, Clock::now()), ctl->status);
  int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
  Image shared[kSlots];
  int nslots = hud ? kSlots : 3;
  for (int i = 0; i < nslots; ++i) {
    int fd = static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, ctl->fd[i], 0));
    VkFormat fmt = i == kDepth ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    if (fd < 0 || !createImage(shared[i], fmt, W, H, fd, ctl->size[i])) {
      std::printf("RESULT bench: import of slot %d (helper fd %d) failed: %s\n", i, ctl->fd[i], std::strerror(errno));
      return 6;
    }
  }
  // Own images: the "game" frame, depth, UI, final and a "swapchain" target.
  Image srcC, srcD, srcU, srcF, swap;
  createImage(srcC, VK_FORMAT_R8G8B8A8_UNORM, W, H, -1, 0);
  createImage(srcD, VK_FORMAT_R32_SFLOAT, W, H, -1, 0);
  createImage(swap, VK_FORMAT_R8G8B8A8_UNORM, W, H, -1, 0);
  if (hud) { createImage(srcU, VK_FORMAT_R8G8B8A8_UNORM, W, H, -1, 0); createImage(srcF, VK_FORMAT_R8G8B8A8_UNORM, W, H, -1, 0); }
  {
    size_t bytes = colour.size();
    Staging st = staging(bytes * (hud ? 4 : 2), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    std::memcpy(st.map, colour.data(), bytes);
    std::memcpy(static_cast<char*>(st.map) + bytes, depthBytes.data(), bytes);
    if (hud) {
      std::memcpy(static_cast<char*>(st.map) + 2 * bytes, ui.data(), bytes);
      std::memcpy(static_cast<char*>(st.map) + 3 * bytes, fin.data(), bytes);
    }
    VkCommandBuffer c = cmdBegin();
    for (auto* im : {&srcC, &srcD, &swap, &shared[0], &shared[1], &shared[2]}) toGeneral(c, im->img);
    if (hud) for (auto* im : {&srcU, &srcF, &shared[3], &shared[4]}) toGeneral(c, im->img);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {W, H, 1};
    vkCmdCopyBufferToImage(c, st.buf, srcC.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    r.bufferOffset = bytes;
    vkCmdCopyBufferToImage(c, st.buf, srcD.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    if (hud) {
      r.bufferOffset = 2 * bytes;
      vkCmdCopyBufferToImage(c, st.buf, srcU.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
      r.bufferOffset = 3 * bytes;
      vkCmdCopyBufferToImage(c, st.buf, srcF.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    barrier(c);
    submitWait(c, fence);
  }

  std::vector<double> tIn, tHop, tOut, tAdd, tMouse, hGpu, hCpu;
  int bad = 0;
  float proj[16];
  persp(proj, fovy, float(W) / H, nearZ);
  for (int f = 0; f < frames; ++f) {
    auto t0 = Clock::now();
    VkCommandBuffer c = cmdBegin();
    copyImg(c, srcC.img, shared[kHudless].img, W, H);
    copyImg(c, srcD.img, shared[kDepth].img, W, H);
    if (hud) { copyImg(c, srcU.img, shared[kUi].img, W, H); copyImg(c, srcF.img, shared[kBackbuffer].img, W, H); }
    barrier(c);
    submitWait(c, fence);
    auto t1 = Clock::now();
    // Latest "mouse": a small yaw that varies per frame.
    ident(ctl->cam.renderedWorldToView);
    yawView(ctl->cam.worldToView, 1.5f * std::sin(f * 0.1f));
    std::memcpy(ctl->cam.viewToClip, proj, 64);
    std::memcpy(ctl->cam.renderedViewToClip, proj, 64);
    LwMsg w{kWarp, 0, uint64_t(f + 1), 0, 0};
    if (spin) {
      __atomic_store_n(&ctl->frameId, uint64_t(f + 1), __ATOMIC_RELEASE);
    } else if (write(reqFd, &w, sizeof w) != sizeof w) {
      break;
    }
    if (read(doneFd, &m, sizeof m) != sizeof m) break;
    auto t2 = Clock::now();
    if (m.type != kDone || m.frame != uint64_t(f + 1) || m.result != 1) ++bad;
    c = cmdBegin();
    barrier(c);
    copyImg(c, shared[kOutput].img, swap.img, W, H);
    barrier(c);
    submitWait(c, fence);
    auto t3 = Clock::now();
    if (f >= 10) {  // warm-up
      tIn.push_back(ms(t0, t1));
      tHop.push_back(ms(t1, t2));
      tOut.push_back(ms(t2, t3));
      tAdd.push_back(ms(t0, t3));
      tMouse.push_back(ms(t1, t3));
      hGpu.push_back(m.gpuUs / 1000.0);
      hCpu.push_back(m.cpuUs / 1000.0);
    }
  }
  LwMsg q{kQuit, 0, 0, 0, 0};
  if (!spin) { ssize_t wr = write(reqFd, &q, sizeof q); (void)wr; }
  else kill(pid, SIGTERM);
  if (!png.empty()) {  // warped output of the last frame
    Staging st = staging(colour.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    VkCommandBuffer c = cmdBegin();
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(c, swap.img, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &r);
    submitWait(c, fence);
    FILE* f = std::fopen(png.c_str(), "wb");
    std::fprintf(f, "P6\n%u %u\n255\n", W, H);
    auto* p = static_cast<uint8_t*>(st.map);
    for (size_t i = 0; i < size_t(W) * H; ++i) std::fwrite(p + i * 4, 1, 3, f);
    std::fclose(f);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  auto line = [&](const char* name, const std::vector<double>& v) {
    std::printf("RESULT %-9s median %.3f ms  p95 %.3f ms  max %.3f ms\n", name, pct(v, 0.5), pct(v, 0.95),
                pct(v, 1.0));
  };
  std::printf("RESULT bench %ux%u hud=%d sync=%s frames=%zu bad=%d\n", W, H, hud ? 1 : 0, spin ? "spin" : "fifo",
              tAdd.size(), bad);
  line("copy-in", tIn);
  line("hop", tHop);
  line("  helper-cpu", hCpu);
  line("  ngx-gpu", hGpu);
  line("copy-out", tOut);
  line("added", tAdd);
  line("mouse->out", tMouse);
  unlink(req.c_str());
  unlink(done.c_str());
  unlink(ctrl.c_str());
  rmdir(dir.c_str());
  return bad ? 7 : 0;
}

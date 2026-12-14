// SPDX-License-Identifier: MIT-0
// refrakt-lw-share-probe: zero-copy GPU sharing between a Linux Vulkan process and
// the Wine Frame Warp helper (docs/framewarp.md "Vulkan route: sharing").
//
// Direction that works (Wine 11): the helper (a Wine process) allocates exportable
// memory and timeline semaphores in winevulkan (OPAQUE_WIN32). winevulkan keeps the
// host driver's opaque fd in a wineserver D3DKMT object; the helper turns the handle
// into a Unix fd in its own process (ntdll wine_server_handle_to_fd) and prints the
// number. This program is the helper's ancestor, so pidfd_getfd() may take the fd
// (Yama ptrace_scope 1 allows ancestors), and imports it as OPAQUE_FD.
// (The other direction does not: winevulkan only imports handles that name D3DKMT
// objects, and a handle made with wine_server_fd_to_handle is not one; it then
// allocates fresh memory silently.)
//
//   refrakt-lw-share-probe -- <command that runs: wine refrakt-lw-helper.exe>
// The helper is started with "--export-test" appended; it prints
//   EXPORT img <fd> <size> <w> <h> sem <fd> ...
// The image holds (x, y, 77, 255) per pixel; the semaphore was signalled to 7.
#include <vulkan/vulkan.h>

#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif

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

int takeFd(int pidfd, int remote) {
  if (remote < 0) return -1;
  return static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, remote, 0));
}
}  // namespace

int main(int argc, char** argv) {
  int sep = 1;
  while (sep < argc && std::strcmp(argv[sep], "--") != 0) ++sep;
  if (sep + 1 >= argc) {
    std::fprintf(stderr, "usage: %s -- <helper command...>\n", argv[0]);
    return 2;
  }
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
  const char* exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.timelineSemaphore = VK_TRUE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &f12;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 2;
  dci.ppEnabledExtensionNames = exts;
  if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return 3;
  vkGetDeviceQueue(dev, 0, 0, &queue);
  auto importSem = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(vkGetDeviceProcAddr(dev, "vkImportSemaphoreFdKHR"));

  // Start the helper with a pipe on stdout (fd numbers) and stdin (keep-alive).
  int out[2], in[2];
  if (pipe(out) || pipe(in)) return 4;
  std::vector<std::string> args(argv + sep + 1, argv + argc);
  args.push_back("--export-test");
  std::vector<char*> av;
  for (auto& a : args) av.push_back(a.data());
  av.push_back(nullptr);
  auto t0 = std::chrono::steady_clock::now();
  pid_t pid = fork();
  if (pid == 0) {
    dup2(out[1], 1);
    dup2(in[0], 0);
    close(out[0]); close(in[1]);
    execvp(av[0], av.data());
    _exit(127);
  }
  close(out[1]); close(in[0]);
  FILE* f = fdopen(out[0], "r");
  char line[512];
  int imgFd = -1, semFd = -1;
  unsigned long long size = 0;
  unsigned w = 0, h = 0;
  while (std::fgets(line, sizeof line, f)) {
    std::fputs(line, stdout);
    if (std::sscanf(line, "EXPORT img %d %llu %u %u sem %d", &imgFd, &size, &w, &h, &semFd) == 5) break;
  }
  double startMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  // The pid is the Wine process if the command execs wine directly (or through env/timeout,
  // which exec too). Otherwise find the helper among our descendants.
  int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
  int lImg = takeFd(pidfd, imgFd), lSem = takeFd(pidfd, semFd);
  std::printf("probe: helper up after %.0f ms; pidfd_getfd img %d -> %d, sem %d -> %d\n", startMs, imgFd, lImg,
              semFd, lSem);
  int rc = 0;
  if (lImg < 0) {
    std::printf("RESULT share: could not take the image fd (%s)\n", std::strerror(errno));
    rc = 5;
  } else {
    VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &emi;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage img;
    vkCreateImage(dev, &ci, nullptr, &img);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, img, &req);
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    imp.fd = lImg;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.image = img;
    imp.pNext = &ded;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp;
    ai.allocationSize = size;
    ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory mem;
    VkResult vr = vkAllocateMemory(dev, &ai, nullptr, &mem);
    std::printf("probe: import (size %llu, req %llu) = %d\n", size, (unsigned long long)req.size, vr);
    if (vr != VK_SUCCESS) rc = 6;
    else {
      vkBindImageMemory(dev, img, mem, 0);
      VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bci.size = size_t(w) * h * 4;
      bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      VkBuffer buf;
      vkCreateBuffer(dev, &bci, nullptr, &buf);
      VkMemoryRequirements breq;
      vkGetBufferMemoryRequirements(dev, buf, &breq);
      VkMemoryAllocateInfo bai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      bai.allocationSize = breq.size;
      bai.memoryTypeIndex = memType(breq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      VkDeviceMemory bmem;
      vkAllocateMemory(dev, &bai, nullptr, &bmem);
      vkBindBufferMemory(dev, buf, bmem, 0);
      VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      vkCreateCommandPool(dev, &pci, nullptr, &pool);
      VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      cai.commandPool = pool;
      cai.commandBufferCount = 1;
      VkCommandBuffer cmd;
      vkAllocateCommandBuffers(dev, &cai, &cmd);
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      vkBeginCommandBuffer(cmd, &bi);
      VkBufferImageCopy reg{};
      reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      reg.imageExtent = {w, h, 1};
      // The helper left it in GENERAL.
      vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
      vkEndCommandBuffer(cmd);
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cmd;
      vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
      vkQueueWaitIdle(queue);
      uint8_t* p;
      vkMapMemory(dev, bmem, 0, bci.size, 0, reinterpret_cast<void**>(&p));
      int bad = 0;
      for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
          const uint8_t* q = p + (size_t(y) * w + x) * 4;
          bad += !(q[0] == uint8_t(x) && q[1] == uint8_t(y) && q[2] == 77 && q[3] == 255);
        }
      std::printf("RESULT share image: %ux%u read back, %d of %u pixels wrong (pixel 10,20 = %u %u %u %u)\n", w, h,
                  bad, w * h, p[(20 * w + 10) * 4], p[(20 * w + 10) * 4 + 1], p[(20 * w + 10) * 4 + 2],
                  p[(20 * w + 10) * 4 + 3]);
      if (bad) rc = 7;
    }
  }
  if (lSem >= 0) {
    VkSemaphoreTypeCreateInfo stc{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    stc.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &stc;
    VkSemaphore sem;
    vkCreateSemaphore(dev, &sci, nullptr, &sem);
    VkImportSemaphoreFdInfoKHR isf{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    isf.semaphore = sem;
    isf.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    isf.fd = lSem;
    VkResult vr = importSem(dev, &isf);
    uint64_t v = 0;
    if (vr == VK_SUCCESS) vkGetSemaphoreCounterValue(dev, sem, &v);
    std::printf("RESULT share semaphore: import = %d, counter = %llu (expected 7)\n", vr, (unsigned long long)v);
    if (vr != VK_SUCCESS || v != 7) rc = rc ? rc : 8;
  } else {
    std::printf("RESULT share semaphore: no fd\n");
    rc = rc ? rc : 8;
  }
  close(in[1]);  // helper exits
  int st = 0;
  waitpid(pid, &st, 0);
  return rc;
}

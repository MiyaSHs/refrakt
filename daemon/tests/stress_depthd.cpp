// SPDX-License-Identifier: MIT-0
// refraktd stress client: many connect/disconnect cycles, frame-size changes,
// re-HELLO on a live connection, invalid HELLOs, clients that vanish mid-frame
// and clients SIGKILLed from outside, over both transports (memfd and Vulkan
// opaque-fd memory, the layer's real path). Run by stress_depthd.sh, which
// owns the daemon, the time limit and the Xid watch.
//
//   stress_depthd --socket PATH [--cycles N] [--seed S] [--vk] [--fixed]
//                 [--procs N] [--deadline SECONDS]
//
// Exit 0 = every cycle got its replies (or an expected refusal), 1 = protocol
// failure (daemon gone / hung), 2 = usage.
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef REFRAKT_STRESS_VK
#include <vulkan/vulkan.h>
#endif

#include "depthd_proto.h"

namespace {

std::string g_sock;
bool g_vk = false, g_fixed = false;
double g_deadline = 0;
std::chrono::steady_clock::time_point g_t0;

double elapsed() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count(); }

// ---- exchange memory ---------------------------------------------------------
struct Mem {
  int fd = -1;        // fd handed to the daemon (dup'ed for each HELLO)
  uint64_t size = 0;  // mem_size
  uint8_t* map = nullptr;
  bool dedicated = false;
#ifdef REFRAKT_STRESS_VK
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkBuffer buf = VK_NULL_HANDLE;
#endif
};

#ifdef REFRAKT_STRESS_VK
struct Vk {
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  uint8_t uuid[16] = {};
  PFN_vkGetMemoryFdKHR getFd = nullptr;
  bool init() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    for (auto p : pds) {
      VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 pr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      pr.pNext = &id;
      vkGetPhysicalDeviceProperties2(p, &pr);
      if (pr.properties.vendorID == 0x10de) {
        pd = p;
        memcpy(uuid, id.deviceUUID, 16);
        break;
      }
    }
    if (!pd) return false;
    float prio = 1.f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    const char* exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return false;
    getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR"));
    return getFd != nullptr;
  }
  bool alloc(uint64_t size, Mem& m) {
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &ext;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (vkCreateBuffer(dev, &bi, nullptr, &m.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, m.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    int t = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount && t < 0; ++i)
      if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        t = int(i);
    if (t < 0) return false;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.buffer = m.buf;
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    exp.pNext = &ded;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &exp;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = uint32_t(t);
    if (vkAllocateMemory(dev, &ai, nullptr, &m.mem) != VK_SUCCESS) return false;
    vkBindBufferMemory(dev, m.buf, m.mem, 0);
    VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gi.memory = m.mem;
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (getFd(dev, &gi, &m.fd) != VK_SUCCESS) return false;
    m.size = req.size;
    m.dedicated = true;
    return true;
  }
  void free(Mem& m) {
    if (m.fd >= 0) close(m.fd);
    if (m.buf) vkDestroyBuffer(dev, m.buf, nullptr);
    if (m.mem) vkFreeMemory(dev, m.mem, nullptr);
    m = Mem{};
  }
  ~Vk() {
    if (dev) vkDestroyDevice(dev, nullptr);
    if (inst) vkDestroyInstance(inst, nullptr);
  }
};
Vk* g_vkctx = nullptr;
#endif

bool allocMem(uint64_t size, Mem& m) {
#ifdef REFRAKT_STRESS_VK
  if (g_vk) return g_vkctx->alloc(size, m);
#endif
  m.fd = memfd_create("refrakt-stress", MFD_CLOEXEC);
  if (m.fd < 0 || ftruncate(m.fd, off_t(size)) != 0) return false;
  void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, m.fd, 0);
  if (p == MAP_FAILED) return false;
  m.map = static_cast<uint8_t*>(p);
  m.size = size;
  for (uint64_t i = 0; i < size; i += 4096) m.map[i] = uint8_t(i >> 12);
  return true;
}

void freeMem(Mem& m) {
#ifdef REFRAKT_STRESS_VK
  if (g_vk) return g_vkctx->free(m);
#endif
  if (m.map) munmap(m.map, m.size);
  if (m.fd >= 0) close(m.fd);
  m = Mem{};
}

// ---- protocol ----------------------------------------------------------------
int connectSock() {
  int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  snprintf(a.sun_path, sizeof a.sun_path, "%s", g_sock.c_str());
  for (int i = 0; i < 100; ++i) {  // daemon may be restarting
    if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) return fd;
    usleep(50000);
  }
  close(fd);
  return -1;
}

bool sendFd(int s, const void* msg, size_t len, int fd) {
  iovec iov{const_cast<void*>(msg), len};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))];
  if (fd >= 0) {
    m.msg_control = ctrl;
    m.msg_controllen = sizeof ctrl;
    cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof fd);
  }
  return sendmsg(s, &m, MSG_NOSIGNAL) == ssize_t(len);
}

// Receive one message of the given type within timeoutMs. -1 = timeout/gone.
ssize_t recvType(int s, void* buf, size_t len, int timeoutMs) {
  pollfd p{s, POLLIN, 0};
  if (poll(&p, 1, timeoutMs) <= 0) return -1;
  ssize_t n = recv(s, buf, len, 0);
  return n > 0 ? n : -1;
}

struct Stats {
  unsigned hellos = 0, helloOk = 0, helloRefused = 0, frames = 0, ok = 0, busy = 0, other = 0, abrupt = 0,
           bad = 0;
};

// Frame sizes: mostly the daemon's warm-up size, else a small per-process pool
// (each new size makes the daemon free and reallocate its buffers and warm up
// again, ~1-8 s, so a pool keeps the run from being all BUSY). --fixed adds
// odd sizes (fixed-size models resample any frame; dynamic ones refuse them).
void pickSize(std::mt19937& rng, uint32_t& w, uint32_t& h) {
  static std::vector<std::pair<uint32_t, uint32_t>> pool;
  if (pool.empty()) {
    std::uniform_int_distribution<uint32_t> d(8, 74);  // multiples of 14: 112..1036
    for (int i = 0; i < 3; ++i) pool.push_back({d(rng) * 14, d(rng) * 14});
    if (g_fixed) pool.insert(pool.end(), {{1279, 719}, {641, 359}, {33, 17}, {1931, 1087}});
  }
  if (rng() % 10 < 6) {
    w = 518, h = 294;
    return;
  }
  auto& p = pool[rng() % pool.size()];
  w = p.first, h = p.second;
}

// One HELLO; returns ack status or -1 if the daemon went away.
int hello(int s, Mem& m, uint32_t w, uint32_t h, uint32_t slots, bool corrupt, std::mt19937& rng, Stats& st) {
  rdp_hello hm{};
  rdp_init_header(&hm.h, RDP_HELLO, sizeof hm);
  hm.width = w, hm.height = h, hm.slots = slots;
  hm.transport = g_vk ? RDP_TRANSPORT_VK_OPAQUE_FD : RDP_TRANSPORT_HOST_FD;
  hm.flags = m.dedicated ? RDP_HELLO_FLAG_DEDICATED : 0;
  rdp_layout(w, h, slots, hm.in_offset, hm.out_offset);
  hm.mem_size = m.size;
#ifdef REFRAKT_STRESS_VK
  if (g_vk) memcpy(hm.device_uuid, g_vkctx->uuid, 16);
#endif
  if (corrupt) {  // the daemon must refuse these without touching memory
    // Never "mem_size larger than the fd" over Vulkan: an opaque fd doesn't
    // report its size, so only CUDA's import could catch it; not worth a fault.
    switch (rng() % (g_vk ? 4 : 5)) {
      case 0: hm.out_offset[0] = m.size - 8; break;                // past the end
      case 1: hm.in_offset[0] = ~0ull - 100; break;                // overflow
      case 2: hm.in_offset[0] += 3; break;                         // misaligned
      case 3: hm.out_offset[0] = hm.in_offset[0]; break;           // overlap
      case 4: hm.mem_size = m.size * 4; break;                     // larger than the memfd
    }
    ++st.bad;
  }
  int dupfd = dup(m.fd);  // the daemon owns what it receives (CUDA closes on import)
  bool sent = sendFd(s, &hm, sizeof hm, dupfd);
  close(dupfd);
  if (!sent) return -1;
  rdp_hello_ack ack{};
  ++st.hellos;
  if (recvType(s, &ack, sizeof ack, 20000) != ssize_t(sizeof ack) || ack.h.type != RDP_HELLO_ACK) return -1;
  if (ack.status == RDP_OK) ++st.helloOk;
  else ++st.helloRefused;
  if (corrupt && ack.status == RDP_OK) {
    fprintf(stderr, "stress: corrupt hello accepted\n");
    return -2;
  }
  return int(ack.status);
}

// Send up to n frames, keeping `slots` in flight. abruptAfter >= 0: close the
// socket right after sending that frame (no BYE, replies unread).
int frames(int s, uint32_t slots, int n, int abruptAfter, Stats& st, uint64_t& id) {
  int inFlight = 0, sent = 0, busyRetries = 0;
  while (sent < n || inFlight > 0) {
    while (sent < n && inFlight < int(slots)) {
      rdp_frame f{};
      rdp_init_header(&f.h, RDP_FRAME, sizeof f);
      f.id = ++id;
      f.slot = uint32_t(sent % slots);
      if (!sendFd(s, &f, sizeof f, -1)) return -1;
      ++sent, ++inFlight, ++st.frames;
      if (sent - 1 == abruptAfter) return 1;  // caller closes now
    }
    rdp_done d{};
    if (recvType(s, &d, sizeof d, 20000) != ssize_t(sizeof d) || d.h.type != RDP_DONE) return -1;
    --inFlight;
    if (d.status == RDP_OK) ++st.ok;
    else if (d.status == RDP_ERR_BUSY) {
      ++st.busy;
      // the daemon is preparing this size: retry the frame (up to ~40 s per cycle)
      if (++busyRetries < 800) {
        usleep(50000);
        --sent;
      }
    } else ++st.other;
  }
  return 0;
}

// One client lifetime: a few HELLOs (size changes on the same connection),
// frames, then BYE / abrupt close / mid-frame close.
int clientCycle(std::mt19937& rng, Stats& st, uint64_t& id) {
  int s = connectSock();
  if (s < 0) return -1;
  int rc = 0;
  const int hellos = 1 + int(rng() % 3);
  Mem m;
  for (int k = 0; k < hellos && rc == 0; ++k) {
    uint32_t w = 0, h = 0;
    pickSize(rng, w, h);
    const uint32_t slots = 1 + rng() % RDP_MAX_SLOTS;
    uint64_t in[RDP_MAX_SLOTS], out[RDP_MAX_SLOTS];
    const uint64_t need = rdp_layout(w, h, slots, in, out);
    freeMem(m);
    if (!allocMem(need, m)) {
      fprintf(stderr, "stress: allocation of %llu bytes failed\n", (unsigned long long)need);
      rc = -1;
      break;
    }
    const bool corrupt = rng() % 8 == 0;
    int a = hello(s, m, w, h, slots, corrupt, rng, st);
    if (a < 0) {
      rc = a == -2 ? -2 : -1;
      break;
    }
    if (a != RDP_OK) continue;
    const int n = 1 + int(rng() % 24);
    const bool last = k == hellos - 1;
    const int abrupt = last && rng() % 3 == 0 ? int(rng() % n) : -1;
    int f = frames(s, slots, n, abrupt, st, id);
    if (f < 0) rc = -1;
    if (f == 1) {
      ++st.abrupt;
      close(s);  // mid-frame: the daemon is (about to be) working on our memory
      freeMem(m);  // and we free it at once, like a crashing client
      return 0;
    }
  }
  if (rc == 0 && rng() % 2) {
    rdp_bye b{};
    rdp_init_header(&b.h, RDP_BYE, sizeof b);
    sendFd(s, &b, sizeof b, -1);
  }
  close(s);
  freeMem(m);
  return rc;
}

int worker(uint32_t seed, int cycles, bool quiet) {
  std::mt19937 rng(seed);
#ifdef REFRAKT_STRESS_VK
  if (g_vk) {  // one per (forked) process, lives until it exits
    g_vkctx = new Vk;
    if (!g_vkctx->init()) {
      fprintf(stderr, "stress: Vulkan init failed\n");
      return 2;
    }
  }
#endif
  Stats st;
  uint64_t id = 0;
  int rc = 0;
  int c = 0;
  for (; c < cycles && rc == 0; ++c) {
    if (g_deadline > 0 && elapsed() > g_deadline) break;
    int r = clientCycle(rng, st, id);
    if (r == -2) rc = 1;
    else if (r < 0) {
      fprintf(stderr, "stress[%u]: cycle %d: daemon did not answer\n", seed, c);
      rc = 1;
    }
  }
  if (!quiet)
    printf("stress[%u]: %d cycles, %u hellos (%u ok, %u refused, %u corrupt), %u frames: %u ok, %u busy, %u other; "
           "%u abrupt closes\n",
           seed, c, st.hellos, st.helloOk, st.helloRefused, st.bad, st.frames, st.ok, st.busy, st.other, st.abrupt);
#ifdef REFRAKT_STRESS_VK
  delete g_vkctx;
  g_vkctx = nullptr;
#endif
  fflush(stdout);  // workers end in _exit
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  int cycles = 50, procs = 1;
  uint32_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) exit(2);
      return argv[++i];
    };
    if (a == "--socket") g_sock = next();
    else if (a == "--cycles") cycles = atoi(next());
    else if (a == "--seed") seed = uint32_t(strtoul(next(), nullptr, 10));
    else if (a == "--vk") g_vk = true;
    else if (a == "--fixed") g_fixed = true;
    else if (a == "--procs") procs = std::max(1, atoi(next()));
    else if (a == "--deadline") g_deadline = atof(next());
    else {
      fprintf(stderr, "usage: stress_depthd --socket PATH [--cycles N] [--seed S] [--vk] [--fixed] [--procs N] "
                      "[--deadline S]\n");
      return 2;
    }
  }
#ifndef REFRAKT_STRESS_VK
  if (g_vk) {
    fprintf(stderr, "stress: built without Vulkan\n");
    return 2;
  }
#endif
  if (g_sock.empty()) return 2;
  g_t0 = std::chrono::steady_clock::now();
  signal(SIGPIPE, SIG_IGN);
  // procs > 1: concurrent clients; one extra child per round is SIGKILLed at a
  // random moment (a crashing game) while the others keep going.
  std::vector<pid_t> kids;
  for (int p = 0; p < procs; ++p) {
    pid_t k = fork();
    if (k == 0) _exit(worker(seed * 1000 + uint32_t(p), cycles, false));
    kids.push_back(k);
  }
  std::mt19937 rng(seed);
  unsigned killed = 0;
  int rc = 0;
  for (int round = 0; procs > 1; ++round) {
    bool anyAlive = false;
    for (pid_t k : kids) anyAlive |= waitpid(k, nullptr, WNOHANG) == 0;
    if (!anyAlive || (g_deadline > 0 && elapsed() > g_deadline)) break;
    pid_t victim = fork();
    if (victim == 0) _exit(worker(seed * 7919 + uint32_t(round), 1000000, true));
    usleep(50000 + rng() % 1500000);
    kill(victim, SIGKILL);
    waitpid(victim, nullptr, 0);
    ++killed;
  }
  for (pid_t k : kids) {
    int ws = 0;
    waitpid(k, &ws, 0);
    if (!WIFEXITED(ws) || WEXITSTATUS(ws) != 0) rc = 1;
  }
  printf("stress: %d procs done, %u clients SIGKILLed mid-run, %.0f s, %s\n", procs, killed, elapsed(),
         rc ? "FAILED" : "ok");
  return rc;
}

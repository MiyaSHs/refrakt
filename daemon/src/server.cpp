// SPDX-License-Identifier: MIT-0
#include "server.h"

#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "depthd_proto.h"
#include "hello_check.h"

namespace refrakt::depthd {

namespace {
volatile sig_atomic_t g_stop = 0;
void onSignal(int) { g_stop = 1; }

int64_t nowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Watchdog. GPU work on the socket thread is bracketed with enter()/leave();
// if one call blocks longer than REFRAKT_DEPTH_WATCHDOG_S (default 20 s; a
// healthy frame takes milliseconds) the GPU or driver is wedged and nothing
// we can queue will help: log and _exit so systemd restarts us. Teardown gets
// its own deadline (arm()). A plain exit is the last resort: the kernel driver
// still tears the channels down when the process goes away.
class Watchdog {
 public:
  Watchdog() {
    const char* e = getenv("REFRAKT_DEPTH_WATCHDOG_S");
    limitMs_ = int64_t((e && *e ? atof(e) : 20.0) * 1000);
    if (limitMs_ <= 0) return;
    th_ = std::thread([this] {
      while (!quit_.load(std::memory_order_acquire)) {
        usleep(200000);
        const int64_t t = nowMs(), since = busySince_.load(std::memory_order_acquire),
                      dl = deadline_.load(std::memory_order_acquire);
        if (since && t - since > limitMs_) die("a GPU call has not returned", 4);
        if (dl && t > dl) die("teardown did not finish in time", 5);
      }
    });
  }
  ~Watchdog() {
    quit_.store(true, std::memory_order_release);
    if (th_.joinable()) th_.join();
  }
  void enter() { busySince_.store(nowMs(), std::memory_order_release); }
  void leave() { busySince_.store(0, std::memory_order_release); }
  void arm(double seconds) { deadline_.store(nowMs() + int64_t(seconds * 1000), std::memory_order_release); }

 private:
  [[noreturn]] void die(const char* what, int code) {
    fprintf(stderr, "refraktd: watchdog: %s, exiting\n", what);
    fflush(stderr);
    _exit(code);
  }
  int64_t limitMs_ = 0;
  std::atomic<int64_t> busySince_{0}, deadline_{0};
  std::atomic<bool> quit_{false};
  std::thread th_;
};

struct GpuScope {
  Watchdog& w;
  explicit GpuScope(Watchdog& wd) : w(wd) { w.enter(); }
  ~GpuScope() { w.leave(); }
};

struct Client {
  int fd = -1;
  bool ready = false;
  rdp_hello hello{};
  uint8_t* map = nullptr;  // HOST_FD
  size_t mapSize = 0;
  cu::CUexternalMemory ext = nullptr;  // VK_OPAQUE_FD
  cu::CUdeviceptr dptr = 0;
  void* vkMem = nullptr;  // VK_OPAQUE_FD imported into the Vulkan backend
  RangeTracker range;
  uint32_t nStatus[8] = {};
  std::vector<float> okMs;
  std::chrono::steady_clock::time_point lastStat{};
  uint32_t inferFails = 0;  // consecutive
};

// Engine (re)preparation for a new frame size runs on a worker thread: a
// TensorRT engine build takes tens of seconds and must not stall the socket
// loop. While it runs, frames are answered at once with RDP_ERR_BUSY (the
// layer keeps its last depth / shows none) and the engine is not touched by
// the main thread.
class Preparer {
 public:
  explicit Preparer(Engine& e) : e_(e) {}
  ~Preparer() {
    if (th_.joinable()) th_.join();
  }
  bool busy() const { return busy_.load(std::memory_order_acquire); }
  bool join(double maxSeconds) {  // shutdown: wait a little, else give up
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(maxSeconds);
    while (busy() && std::chrono::steady_clock::now() < end) usleep(20000);
    if (busy()) return false;
    if (th_.joinable()) th_.join();
    return true;
  }
  // RDP_OK = engine ready for w x h now; RDP_ERR_BUSY = preparing; RDP_ERR_SIZE = failed for this size.
  uint32_t ensure(uint32_t w, uint32_t h, bool verbose) {
    if (busy()) return RDP_ERR_BUSY;
    if (th_.joinable()) th_.join();
    if (e_.width() == w && e_.height() == h) return RDP_OK;
    if (failW_ == w && failH_ == h) return RDP_ERR_SIZE;
    busy_.store(true, std::memory_order_release);
    th_ = std::thread([this, w, h, verbose] {
      auto t0 = std::chrono::steady_clock::now();
      if (verbose) fprintf(stderr, "refraktd: preparing %ux%u in the background\n", w, h);
      std::string err;
      if (!e_.prepare(w, h, err)) {
        fprintf(stderr, "refraktd: prepare %ux%u: %s\n", w, h, err.c_str());
        failW_ = w, failH_ = h;
      } else {
        failW_ = failH_ = 0;
        fprintf(stderr, "refraktd: ready for %ux%u (%.0f ms)\n", w, h,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      busy_.store(false, std::memory_order_release);
    });
    return RDP_ERR_BUSY;
  }

 private:
  Engine& e_;
  std::thread th_;
  std::atomic<bool> busy_{false};
  uint32_t failW_ = 0, failH_ = 0;  // written by the worker, read only when !busy
};

void closeFds(const std::vector<int>& fds) {
  for (int f : fds)
    if (f >= 0) close(f);
}

// Receive one datagram + up to 4 fds.
ssize_t recvMsg(int fd, void* buf, size_t len, std::vector<int>& fds) {
  iovec iov{buf, len};
  alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int) * 4)];
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  m.msg_control = ctrl;
  m.msg_controllen = sizeof ctrl;
  ssize_t n = recvmsg(fd, &m, MSG_CMSG_CLOEXEC);
  if (n <= 0) return n;
  for (cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      size_t k = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      for (size_t i = 0; i < k; ++i) {
        int f;
        memcpy(&f, CMSG_DATA(c) + i * sizeof(int), sizeof f);
        fds.push_back(f);
      }
    }
  }
  if (m.msg_flags & MSG_TRUNC) return -2;
  return n;
}

bool sendRaw(int fd, const void* p, size_t n) { return send(fd, p, n, MSG_NOSIGNAL) == ssize_t(n); }

void releaseClient(Engine& e, Client& c) {
  // Frames run synchronously, but an error path or a frame of this client still
  // draining must not outlive its memory: wait for the engine stream first.
  if (c.map || c.ext || c.vkMem) e.syncStream();
  if (c.vkMem) e.vkRelease(c.vkMem);
  c.vkMem = nullptr;
  if (c.map) munmap(c.map, c.mapSize);
  c.map = nullptr;
  if (c.ext) {
    if (c.dptr) e.cuda().MemFree(c.dptr);  // mapped buffers are freed with cuMemFree
    e.cuda().DestroyExternalMemory(c.ext);
  }
  c.ext = nullptr;
  c.dptr = 0;
  c.ready = false;
}

uint32_t handleHello(Engine& e, Preparer& prep, Client& c, const rdp_hello& h, std::vector<int>& fds,
                     bool verbose) {
  releaseClient(e, c);
  if (fds.size() != 1) return RDP_ERR_PROTO;
  int memfd = fds[0];
  fds.clear();
  std::string why;
  if (!validateHello(h, memfd, why)) {
    fprintf(stderr, "refraktd: client %d: hello rejected: %s\n", c.fd, why.c_str());
    close(memfd);
    return RDP_ERR_PROTO;
  }
  if (!e.deviceMatches(h.device_uuid) && h.transport == RDP_TRANSPORT_VK_OPAQUE_FD) {
    close(memfd);
    return RDP_ERR_TRANSPORT;
  }
  if (!e.sizeOk(h.width, h.height)) {
    fprintf(stderr, "refraktd: client %d: unusable size %ux%u\n", c.fd, h.width, h.height);
    close(memfd);
    return RDP_ERR_SIZE;
  }
  prep.ensure(h.width, h.height, verbose);  // may start a background build; frames get BUSY meanwhile
  if (h.transport == RDP_TRANSPORT_HOST_FD) {
    void* p = mmap(nullptr, h.mem_size, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
    close(memfd);
    if (p == MAP_FAILED) return RDP_ERR_IMPORT;
    c.map = static_cast<uint8_t*>(p);
    c.mapSize = h.mem_size;
  } else if (h.transport == RDP_TRANSPORT_VK_OPAQUE_FD && e.vulkan()) {
    // Vulkan backend: import the layer's memory into our own Vulkan device (no CUDA).
    uint64_t inOff[RDP_MAX_SLOTS], outOff[RDP_MAX_SLOTS];
    const uint64_t bufSize = rdp_layout(h.width, h.height, h.slots, inOff, outOff);
    std::string ierr;
    c.vkMem = e.vkImport(memfd, bufSize, h.mem_size, (h.flags & RDP_HELLO_FLAG_DEDICATED) != 0, ierr);
    if (!c.vkMem) {  // on success the driver owns the fd
      close(memfd);
      fprintf(stderr, "refraktd: vulkan import: %s\n", ierr.c_str());
      return RDP_ERR_IMPORT;
    }
  } else if (h.transport == RDP_TRANSPORT_VK_OPAQUE_FD) {
    if (!e.gpu()) {
      close(memfd);
      return RDP_ERR_TRANSPORT;
    }
    cu::ExternalMemoryHandleDesc d{};
    d.type = cu::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    d.handle.fd = memfd;
    d.size = h.mem_size;
    d.flags = (h.flags & RDP_HELLO_FLAG_DEDICATED) ? cu::CU_EXTERNAL_MEMORY_DEDICATED : 0;
    cu::CUresult r = e.cuda().ImportExternalMemory(&c.ext, &d);
    if (r) {  // on success CUDA owns the fd
      close(memfd);
      c.ext = nullptr;
      fprintf(stderr, "refraktd: cuImportExternalMemory: %s\n", e.cuda().str(r).c_str());
      return RDP_ERR_IMPORT;
    }
    cu::ExternalMemoryBufferDesc b{};
    b.offset = 0;
    b.size = h.mem_size;
    if ((r = e.cuda().ExternalMemoryGetMappedBuffer(&c.dptr, c.ext, &b))) {
      fprintf(stderr, "refraktd: cuExternalMemoryGetMappedBuffer: %s\n", e.cuda().str(r).c_str());
      e.cuda().DestroyExternalMemory(c.ext);
      c.ext = nullptr;
      return RDP_ERR_IMPORT;
    }
  } else {
    close(memfd);
    return RDP_ERR_TRANSPORT;
  }
  c.hello = h;
  c.ready = true;
  c.range.reset();
  if (verbose)
    fprintf(stderr, "refraktd: client %d: %ux%u, %u slots, %s\n", c.fd, h.width, h.height, h.slots,
            h.transport == RDP_TRANSPORT_HOST_FD ? "shm" : "vulkan opaque fd");
  return RDP_OK;
}

void handleFrame(Engine& e, Preparer& prep, Watchdog& wd, Client& c, const rdp_frame& f, std::vector<int>& fds,
                 bool verbose) {
  rdp_done d{};
  rdp_init_header(&d.h, RDP_DONE, sizeof d);
  d.id = f.id;
  d.slot = f.slot;
  auto t0 = std::chrono::steady_clock::now();
  if (!c.ready || f.slot >= c.hello.slots) d.status = RDP_ERR_PROTO;
  else d.status = prep.ensure(c.hello.width, c.hello.height, verbose);
  if (d.status == RDP_OK && f.has_fence && !fds.empty()) {
    pollfd p{fds[0], POLLIN, 0};
    poll(&p, 1, 200);  // sync_file becomes readable when signalled
  }
  closeFds(fds);
  fds.clear();
  if (d.status == RDP_OK && e.poisoned()) d.status = RDP_ERR_INFER;
  if (d.status == RDP_OK) {
    std::string err;
    bool ok;
    GpuScope gs(wd);
    if (c.vkMem)
      ok = e.runVk(c.vkMem, c.hello.in_offset[f.slot], c.hello.out_offset[f.slot], c.range, err);
    else if (c.map)
      ok = e.runHost(c.map + c.hello.in_offset[f.slot],
                     reinterpret_cast<uint16_t*>(c.map + c.hello.out_offset[f.slot]), c.range, err);
    else
      ok = e.runDevice(c.dptr + c.hello.in_offset[f.slot], c.dptr + c.hello.out_offset[f.slot], c.range, err);
    if (!ok) {
      d.status = RDP_ERR_INFER;
      ++c.inferFails;
      if (c.inferFails <= 3 || c.inferFails % 100 == 0)
        fprintf(stderr, "refraktd: inference failed (%u): %s\n", c.inferFails, err.c_str());
    } else {
      c.inferFails = 0;
      d.far_ratio = e.lastFarRatio();
    }
  }
  d.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
  sendRaw(c.fd, &d, sizeof d);
  if (verbose) {  // per-client summary every ~5 s
    ++c.nStatus[std::min<uint32_t>(d.status, 7)];
    if (d.status == RDP_OK) c.okMs.push_back(d.ms);
    auto now = std::chrono::steady_clock::now();
    if (now - c.lastStat > std::chrono::seconds(5)) {
      c.lastStat = now;
      float mn = 0, p50 = 0;
      if (!c.okMs.empty()) {
        std::sort(c.okMs.begin(), c.okMs.end());
        mn = c.okMs.front();
        p50 = c.okMs[c.okMs.size() / 2];
      }
      fprintf(stderr, "refraktd: client %d: %u ok (ms min %.2f p50 %.2f), %u busy, %u other\n", c.fd, c.nStatus[0],
              mn, p50, c.nStatus[RDP_ERR_BUSY],
              c.nStatus[1] + c.nStatus[2] + c.nStatus[3] + c.nStatus[4] + c.nStatus[5] + c.nStatus[7]);
      for (auto& n : c.nStatus) n = 0;
      c.okMs.clear();
    }
  }
}
// Capability report for `refrakt gpu` / the panel: "<socket>.provider" holds
// the execution provider frames run on ("tensorrt", "cuda", "cpu", ...),
// rewritten when it changes (TensorRT swap-in), removed on exit.
static void writeProviderReport(const std::string& sock, const char* provider) {
  const std::string f = sock + ".provider", tmp = f + ".tmp";
  if (FILE* fp = fopen(tmp.c_str(), "w")) {
    fprintf(fp, "%s\n", provider);
    fclose(fp);
    rename(tmp.c_str(), f.c_str());
  }
}
}  // namespace

std::string defaultSocketPath() {
  const char* rt = getenv("XDG_RUNTIME_DIR");
  std::string base = rt && *rt ? rt : "/tmp";
  return base + "/" + RDP_SOCKET_NAME;
}

int runServer(Engine& engine, const std::string& path, uint32_t defW, uint32_t defH, bool verbose) {
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof addr.sun_path) {
    fprintf(stderr, "refraktd: socket path too long\n");
    return 1;
  }
  memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  {
    std::string dir = path.substr(0, path.find_last_of('/'));
    mkdir(dir.c_str(), 0700);
  }
  int lfd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (lfd < 0) {
    perror("refraktd: socket");
    return 1;
  }
  // Refuse to steal the socket from a live daemon; remove a stale one.
  {
    int probe = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
      fprintf(stderr, "refraktd: already running on %s\n", path.c_str());
      close(probe);
      close(lfd);
      return 2;
    }
    close(probe);
    unlink(path.c_str());
  }
  if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0 || listen(lfd, 8) < 0) {
    perror("refraktd: bind/listen");
    close(lfd);
    return 1;
  }
  chmod(path.c_str(), 0600);
  struct sigaction sa{};
  sa.sa_handler = onSignal;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGHUP, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);

  Watchdog wd;
  int rc = 0;
  Preparer prep(engine);
  if (defW && defH) prep.ensure(defW, defH, verbose);  // warm-up off the socket loop
  fprintf(stderr, "refraktd: listening on %s (%s)\n", path.c_str(), engine.providerName());
  std::string reported = engine.providerName();
  writeProviderReport(path, reported.c_str());

  std::vector<std::unique_ptr<Client>> clients;
  while (!g_stop) {
    if (engine.poisoned()) {  // an MMU fault / failed launch: the context is gone
      fprintf(stderr, "refraktd: stopping after a fatal CUDA error (%s)\n", engine.poisonReason().c_str());
      rc = 3;
      break;
    }
    if (reported != engine.providerName()) {
      reported = engine.providerName();
      writeProviderReport(path, reported.c_str());
    }
    std::vector<pollfd> pfds;
    pfds.push_back({lfd, POLLIN, 0});
    for (auto& c : clients) pfds.push_back({c->fd, POLLIN, 0});
    int n = poll(pfds.data(), pfds.size(), 1000);
    if (n < 0) {
      if (errno == EINTR) continue;
      perror("refraktd: poll");
      break;
    }
    if (pfds[0].revents & POLLIN) {
      int cfd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
      if (cfd >= 0) {
        auto c = std::make_unique<Client>();
        c->fd = cfd;
        clients.push_back(std::move(c));
      }
    }
    for (size_t i = 1; i < pfds.size(); ++i) {
      Client& c = *clients[i - 1];
      if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      alignas(8) uint8_t buf[RDP_MAX_MSG];
      std::vector<int> fds;
      ssize_t len = recvMsg(c.fd, buf, sizeof buf, fds);
      bool drop = len == 0 || len == -1;
      uint16_t type = len > 0 ? rdp_check(buf, uint32_t(len)) : 0;
      if (!drop && type == RDP_HELLO) {
        rdp_hello h;
        memcpy(&h, buf, sizeof h);
        rdp_hello_ack a{};
        rdp_init_header(&a.h, RDP_HELLO_ACK, sizeof a);
        {
          GpuScope gs(wd);  // releases the old import, imports the new one
          a.status = handleHello(engine, prep, c, h, fds, verbose);
        }
        a.width = h.width;
        a.height = h.height;
        snprintf(a.provider, sizeof a.provider, "%s", engine.providerName());
        snprintf(a.model, sizeof a.model, "%s", engine.modelName().c_str());
        if (!sendRaw(c.fd, &a, sizeof a)) drop = true;
      } else if (!drop && type == RDP_FRAME) {
        rdp_frame f;
        memcpy(&f, buf, sizeof f);
        handleFrame(engine, prep, wd, c, f, fds, verbose);
      } else if (!drop && type == RDP_BYE) {
        drop = true;
      } else if (!drop) {
        if (verbose) fprintf(stderr, "refraktd: client %d: bad message (len %zd)\n", c.fd, len);
        drop = len == -2;  // truncated: protocol mismatch
      }
      closeFds(fds);
      if (drop) {
        GpuScope gs(wd);
        releaseClient(engine, c);
        close(c.fd);
        c.fd = -1;
      }
    }
    clients.erase(std::remove_if(clients.begin(), clients.end(), [](auto& c) { return c->fd < 0; }),
                  clients.end());
  }
  // Ordered teardown (SIGTERM, fatal error): stop taking clients, drain and
  // release every client's memory, let a running prepare finish, then the
  // engine syncs the context and frees buffers -> sessions -> stream -> context.
  wd.arm(30.0);
  close(lfd);
  unlink(path.c_str());
  unlink((path + ".provider").c_str());
  for (auto& c : clients) {
    releaseClient(engine, *c);
    close(c->fd);
  }
  clients.clear();
  const bool prepDone = prep.join(10.0);
  if (!prepDone) engine.syncContext();
  if (!prepDone || !engine.shutdown(engine.poisoned() ? 0.0 : 5.0)) {
    // A prepare or TensorRT build still owns ORT objects, or the context is
    // dead: our own work is drained, so leave without static destructors.
    fprintf(stderr, "refraktd: exiting (%s)\n",
            engine.poisoned() ? "CUDA context lost" : "an engine build was still running");
    fflush(stderr);
    _exit(rc);
  }
  fprintf(stderr, "refraktd: clean shutdown\n");
  return rc;
}

}  // namespace refrakt::depthd

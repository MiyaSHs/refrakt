// SPDX-License-Identifier: MIT-0
#include "depth_client.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace refrakt::depth {

namespace {
double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr double kReconnectSeconds = 2.0;
constexpr double kInputTimeout = 1.0;   // input never became ready (frame not submitted)
constexpr double kDaemonTimeout = 2.0;  // daemon did not answer: drop the connection
}  // namespace

std::string depthdSocketPath() {
  if (const char* e = getenv("REFRAKT_DEPTH_SOCKET"); e && *e) return e;
  const char* rt = getenv("XDG_RUNTIME_DIR");
  return std::string(rt && *rt ? rt : "/tmp") + "/" + RDP_SOCKET_NAME;
}

void DepthClient::start(Config cfg) {
  stop();
  cfg_ = std::move(cfg);
  stop_ = false;
  state_ = State::Disconnected;
  if (pipe2(wake_, O_CLOEXEC | O_NONBLOCK) != 0) wake_[0] = wake_[1] = -1;
  thread_ = std::thread([this] { run(); });
}

void DepthClient::stop() {
  if (thread_.joinable()) {
    stop_ = true;
    if (wake_[1] >= 0) (void)!write(wake_[1], "x", 1);
    thread_.join();
  }
  for (int& f : wake_)
    if (f >= 0) close(f), f = -1;
  if (sock_ >= 0) close(sock_), sock_ = -1;
  if (cfg_.memfd >= 0) close(cfg_.memfd), cfg_.memfd = -1;
  std::lock_guard lk(mu_);
  pending_.clear();
  done_.clear();
}

std::string DepthClient::daemonProvider() const {
  std::lock_guard lk(mu_);
  return daemonProvider_;
}

bool DepthClient::submit(uint32_t slot, uint64_t id) {
  if (state_ != State::Connected) return false;
  {
    std::lock_guard lk(mu_);
    pending_.push_back({slot, id, now(), false});
  }
  if (wake_[1] >= 0) (void)!write(wake_[1], "x", 1);
  return true;
}

bool DepthClient::poll(Completion& c) {
  std::lock_guard lk(mu_);
  if (done_.empty()) return false;
  c = done_.front();
  done_.pop_front();
  return true;
}

void DepthClient::complete(uint32_t slot, uint64_t id, bool ok, float ms, float farRatio) {
  done_.push_back({slot, id, ok, ms, farRatio});  // caller holds mu_
}

void DepthClient::failAll() {
  std::lock_guard lk(mu_);
  for (auto& p : pending_) complete(p.slot, p.id, false, 0);
  pending_.clear();
}

bool DepthClient::connectOnce() {
  int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (s < 0) return false;
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  if (cfg_.socketPath.size() >= sizeof a.sun_path) {
    close(s);
    return false;
  }
  memcpy(a.sun_path, cfg_.socketPath.c_str(), cfg_.socketPath.size() + 1);
  if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    close(s);
    return false;
  }
  rdp_hello h = cfg_.hello;
  rdp_init_header(&h.h, RDP_HELLO, sizeof h);
  iovec iov{&h, sizeof h};
  alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))] = {};
  msghdr m{};
  m.msg_iov = &iov;
  m.msg_iovlen = 1;
  m.msg_control = ctrl;
  m.msg_controllen = sizeof ctrl;
  cmsghdr* c = CMSG_FIRSTHDR(&m);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &cfg_.memfd, sizeof(int));  // kernel duplicates it
  if (sendmsg(s, &m, MSG_NOSIGNAL) != ssize_t(sizeof h)) {
    close(s);
    return false;
  }
  // Wait for the ack (the daemon may warm up a new resolution: allow 30 s), interruptible by stop.
  pollfd p[2] = {{s, POLLIN, 0}, {wake_[0], POLLIN, 0}};
  double deadline = now() + 30.0;
  while (!stop_ && now() < deadline) {
    if (::poll(p, wake_[0] >= 0 ? 2 : 1, 200) > 0 && (p[0].revents & (POLLIN | POLLHUP | POLLERR))) break;
    if (p[1].revents & POLLIN) {
      char buf[64];
      while (read(wake_[0], buf, sizeof buf) > 0) {
      }
    }
  }
  rdp_hello_ack ack{};
  ssize_t n = recv(s, &ack, sizeof ack, MSG_DONTWAIT);
  if (n != ssize_t(sizeof ack) || rdp_check(&ack, uint32_t(n)) != RDP_HELLO_ACK) {
    close(s);
    return false;
  }
  lastStatus_ = ack.status;
  if (ack.status != RDP_OK) {
    close(s);
    state_ = State::Rejected;
    return false;
  }
  {
    std::lock_guard lk(mu_);
    ack.provider[sizeof ack.provider - 1] = 0;
    daemonProvider_ = ack.provider;
  }
  sock_ = s;
  state_ = State::Connected;
  return true;
}

void DepthClient::run() {
  double nextConnect = 0;
  while (!stop_) {
    if (state_ != State::Connected) {
      failAll();
      if (state_ == State::Disconnected && now() >= nextConnect) {
        if (!connectOnce()) nextConnect = now() + kReconnectSeconds;
        continue;
      }
      pollfd w{wake_[0], POLLIN, 0};
      ::poll(&w, wake_[0] >= 0 ? 1 : 0, 250);
      char buf[64];
      while (wake_[0] >= 0 && read(wake_[0], buf, sizeof buf) > 0) {
      }
      continue;
    }

    // Send every request whose input is ready; expire stale ones.
    bool waitingInput = false, drop = false;
    {
      std::unique_lock lk(mu_);
      double t = now();
      for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->sent) {
          if (t - it->queuedAt > kDaemonTimeout) drop = true;
          ++it;
          continue;
        }
        Pending p = *it;
        lk.unlock();
        bool ready = !cfg_.inputReady || cfg_.inputReady(p.slot);
        if (ready && cfg_.beforeSend) cfg_.beforeSend(p.slot);
        bool sentOk = false;
        if (ready) {
          rdp_frame f{};
          rdp_init_header(&f.h, RDP_FRAME, sizeof f);
          f.id = p.id;
          f.slot = p.slot;
          sentOk = send(sock_, &f, sizeof f, MSG_NOSIGNAL) == ssize_t(sizeof f);
          if (!sentOk) drop = true;
        }
        lk.lock();
        if (ready && sentOk) {
          it->sent = true;
          it->queuedAt = now();
          ++it;
        } else if (!ready && t - it->queuedAt > kInputTimeout) {
          complete(it->slot, it->id, false, 0);
          it = pending_.erase(it);
        } else {
          waitingInput |= !ready;
          ++it;
        }
      }
    }

    pollfd p[2] = {{sock_, POLLIN, 0}, {wake_[0], POLLIN, 0}};
    if (!drop) ::poll(p, wake_[0] >= 0 ? 2 : 1, waitingInput ? 1 : 100);
    if (wake_[0] >= 0 && (p[1].revents & POLLIN)) {
      char buf[64];
      while (read(wake_[0], buf, sizeof buf) > 0) {
      }
    }
    if (!drop && (p[0].revents & POLLIN)) {
      alignas(8) uint8_t buf[RDP_MAX_MSG];
      ssize_t n = recv(sock_, buf, sizeof buf, MSG_DONTWAIT);
      if (n <= 0) {
        drop = true;
      } else if (rdp_check(buf, uint32_t(n)) == RDP_DONE) {
        rdp_done d;
        memcpy(&d, buf, sizeof d);
        if (d.status == RDP_OK && cfg_.afterDone) cfg_.afterDone(d.slot);
        std::lock_guard lk(mu_);
        for (auto it = pending_.begin(); it != pending_.end(); ++it)
          if (it->sent && it->slot == d.slot && it->id == d.id) {
            complete(d.slot, d.id, d.status == RDP_OK, d.ms, d.far_ratio);
            pending_.erase(it);
            break;
          }
      }
    } else if (!drop && (p[0].revents & (POLLHUP | POLLERR))) {
      drop = true;
    }
    if (drop) {
      close(sock_);
      sock_ = -1;
      state_ = State::Disconnected;
      nextConnect = now() + kReconnectSeconds;
    }
  }
  if (sock_ >= 0) {
    rdp_bye b{};
    rdp_init_header(&b.h, RDP_BYE, sizeof b);
    send(sock_, &b, sizeof b, MSG_NOSIGNAL | MSG_DONTWAIT);
  }
}

}  // namespace refrakt::depth

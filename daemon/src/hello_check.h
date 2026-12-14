// SPDX-License-Identifier: MIT-0
// refraktd: HELLO layout validation (header-only so the unit test can use it).
#pragma once
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <string>

#include "depthd_proto.h"

namespace refrakt::depthd {

// Layout checks before anything touches the client's memory: every slot must
// lie inside the allocation (overflow-safe), be aligned for the kernels'
// uchar4 / half accesses, and the fd must really be that large (a short memfd
// would SIGBUS us; a short Vulkan allocation would fault the GPU).
inline bool validateHello(const rdp_hello& h, int memfd, std::string& why) {
  if (h.slots < 1 || h.slots > RDP_MAX_SLOTS) return why = "slot count", false;
  if (h.width < 1 || h.height < 1 || h.width > 4096 || h.height > 4096) return why = "size out of 1..4096", false;
  if (h.mem_size == 0 || h.mem_size > (uint64_t(4) << 30)) return why = "mem_size", false;
  const uint64_t in_sz = uint64_t(h.width) * h.height * 4, out_sz = uint64_t(h.width) * h.height * 2;
  for (uint32_t s = 0; s < h.slots; ++s) {
    const uint64_t io = h.in_offset[s], oo = h.out_offset[s];
    if (io > h.mem_size || in_sz > h.mem_size - io || oo > h.mem_size || out_sz > h.mem_size - oo)
      return why = "slot outside the allocation", false;
    if (io % 16 || oo % 16) return why = "slot offset not 16-byte aligned", false;
    if (io < oo + out_sz && oo < io + in_sz) return why = "input and output regions of a slot overlap", false;
  }
  if (memfd >= 0) {
    off_t end = -1;
    if (h.transport == RDP_TRANSPORT_HOST_FD) {
      struct stat st{};
      if (fstat(memfd, &st) == 0) end = st.st_size;
      if (end == 0) return why = "empty memfd", false;
    } else {
      end = lseek(memfd, 0, SEEK_END);  // dma-buf style fds report their size; opaque fds may not
      lseek(memfd, 0, SEEK_SET);
    }
    if (end > 0 && uint64_t(end) < h.mem_size) return why = "fd smaller than mem_size", false;
  }
  return true;
}

}  // namespace refrakt::depthd

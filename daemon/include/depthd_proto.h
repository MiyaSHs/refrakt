// SPDX-License-Identifier: MIT-0
// refraktd wire protocol. Shared by the daemon (daemon/) and the layer-side
// depth provider (providers/depth/). Plain C layout, little endian, no
// pointers. Every message is one SOCK_SEQPACKET datagram starting with
// rdp_header. File descriptors travel as SCM_RIGHTS ancillary data.
//
// Session:
//   layer -> HELLO  (+1 fd: the shared memory object, see transport)
//   daemon -> HELLO_ACK {status, model w/h actually used}
//   layer -> FRAME{id, slot} (+0 or 1 fd: optional sync_file the daemon waits on
//            before reading input; without it the input must already be complete)
//   daemon -> DONE{id, slot, ms, status}   (output slot fully written when sent)
//   either -> BYE
//
// Shared memory layout (one object, both transports):
//   in  slot s : RGBA8 (R first byte), tightly packed, width*height*4 bytes at in_offset[s]
//   out slot s : IEEE half, inverse depth normalised to 0..1 (1 = near),
//                tightly packed, width*height*2 bytes at out_offset[s]
// Transports:
//   RDP_TRANSPORT_VK_OPAQUE_FD : fd from vkGetMemoryFdKHR(OPAQUE_FD) of a
//       device-local VkDeviceMemory; daemon imports it into CUDA (zero copy).
//       (CUDA cannot import dma-buf; OPAQUE_FD is NVIDIA's Vulkan<->CUDA path.)
//   RDP_TRANSPORT_HOST_FD : memfd/POSIX shm fd, daemon mmaps it ("v0" fallback).
#ifndef REFRAKT_DEPTHD_PROTO_H
#define REFRAKT_DEPTHD_PROTO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDP_MAGIC 0x44504652u /* "RFPD" */
#define RDP_VERSION 1u
#define RDP_SOCKET_NAME "refrakt/depthd.sock" /* relative to $XDG_RUNTIME_DIR */
#define RDP_MAX_SLOTS 4u
#define RDP_MAX_MSG 512u

enum rdp_type {
  RDP_HELLO = 1,
  RDP_HELLO_ACK = 2,
  RDP_FRAME = 3,
  RDP_DONE = 4,
  RDP_BYE = 5,
};

enum rdp_transport {
  RDP_TRANSPORT_HOST_FD = 0,
  RDP_TRANSPORT_VK_OPAQUE_FD = 1,
};

enum rdp_status {
  RDP_OK = 0,
  RDP_ERR_VERSION = 1,
  RDP_ERR_SIZE = 2,       /* width/height not usable by the model */
  RDP_ERR_IMPORT = 3,     /* could not import / map the memory */
  RDP_ERR_TRANSPORT = 4,  /* transport not supported by this daemon build/GPU */
  RDP_ERR_INFER = 5,
  RDP_ERR_BUSY = 6,
  RDP_ERR_PROTO = 7,
};

#define RDP_HELLO_FLAG_DEDICATED 1u /* memory was a dedicated allocation */

typedef struct rdp_header {
  uint32_t magic;   /* RDP_MAGIC */
  uint16_t version; /* RDP_VERSION */
  uint16_t type;    /* rdp_type */
  uint32_t size;    /* sizeof the whole message */
  uint32_t reserved;
} rdp_header;

typedef struct rdp_hello {
  rdp_header h;
  uint32_t width, height; /* model input resolution (multiple of 14 for DA2) */
  uint32_t transport;     /* rdp_transport */
  uint32_t flags;         /* RDP_HELLO_FLAG_* */
  uint32_t slots;         /* 1..RDP_MAX_SLOTS */
  uint32_t pad0;
  uint64_t mem_size;      /* size of the allocation behind the fd */
  uint64_t in_offset[RDP_MAX_SLOTS];
  uint64_t out_offset[RDP_MAX_SLOTS];
  uint8_t device_uuid[16]; /* VkPhysicalDeviceIDProperties::deviceUUID, zero = any */
} rdp_hello;

typedef struct rdp_hello_ack {
  rdp_header h;
  uint32_t status; /* rdp_status */
  uint32_t width, height;
  uint32_t pad0;
  char model[64];   /* model file basename, informational */
  char provider[32]; /* "cuda", "tensorrt", "cpu" */
} rdp_hello_ack;

typedef struct rdp_frame {
  rdp_header h;
  uint64_t id;
  uint32_t slot;
  uint32_t has_fence; /* 1 = one sync_file fd attached */
} rdp_frame;

typedef struct rdp_done {
  rdp_header h;
  uint64_t id;
  uint32_t slot;
  uint32_t status; /* rdp_status */
  float ms;        /* daemon-side wall time for this frame */
  float far_ratio; /* scene far/near estimate (raw hi/lo of the model output), 0 = unknown
                     or far content (sky, open view); old daemons send 0 */
} rdp_done;

typedef struct rdp_bye {
  rdp_header h;
} rdp_bye;

static inline void rdp_init_header(rdp_header* h, uint16_t type, uint32_t size) {
  h->magic = RDP_MAGIC;
  h->version = (uint16_t)RDP_VERSION;
  h->type = type;
  h->size = size;
  h->reserved = 0;
}

/* Returns the message type if the buffer holds a well-formed message, else 0. */
static inline uint16_t rdp_check(const void* buf, uint32_t len) {
  const rdp_header* h = (const rdp_header*)buf;
  if (len < sizeof(rdp_header) || h->magic != RDP_MAGIC || h->version != RDP_VERSION ||
      h->size != len)
    return 0;
  switch (h->type) {
    case RDP_HELLO: return len == sizeof(rdp_hello) ? h->type : 0;
    case RDP_HELLO_ACK: return len == sizeof(rdp_hello_ack) ? h->type : 0;
    case RDP_FRAME: return len == sizeof(rdp_frame) ? h->type : 0;
    case RDP_DONE: return len == sizeof(rdp_done) ? h->type : 0;
    case RDP_BYE: return len == sizeof(rdp_bye) ? h->type : 0;
    default: return 0;
  }
}

/* Layout helper used by both sides: slot regions, 256-byte aligned. */
static inline uint64_t rdp_align(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
static inline uint64_t rdp_layout(uint32_t w, uint32_t h, uint32_t slots,
                                  uint64_t* in_off, uint64_t* out_off) {
  uint64_t o = 0, in_sz = (uint64_t)w * h * 4u, out_sz = (uint64_t)w * h * 2u;
  for (uint32_t s = 0; s < slots; ++s) { in_off[s] = o; o = rdp_align(o + in_sz, 256); }
  for (uint32_t s = 0; s < slots; ++s) { out_off[s] = o; o = rdp_align(o + out_sz, 256); }
  return rdp_align(o, 4096);
}

#ifdef __cplusplus
}
#endif
#endif

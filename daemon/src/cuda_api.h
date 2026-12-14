// SPDX-License-Identifier: MIT-0
// Minimal runtime-loaded CUDA driver API + NVRTC. Own declarations of the
// handful of entry points we use (no CUDA toolkit needed at build time).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace refrakt::depthd::cu {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUexternalMemory = struct CUextMemory_st*;

enum : int {
  CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1,
  CU_EXTERNAL_MEMORY_DEDICATED = 1,
  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
};

struct ExternalMemoryHandleDesc {
  int type;
  union {
    int fd;
    struct {
      void* handle;
      const void* name;
    } win32;
    const void* nvSciBufObject;
  } handle;
  unsigned long long size;
  unsigned int flags;
  unsigned int reserved[16];
};

struct ExternalMemoryBufferDesc {
  unsigned long long offset;
  unsigned long long size;
  unsigned int flags;
  unsigned int reserved[16];
};

struct Api {
  void* lib = nullptr;
  CUresult (*Init)(unsigned);
  CUresult (*DeviceGetCount)(int*);
  CUresult (*DeviceGet)(CUdevice*, int);
  CUresult (*DeviceGetAttribute)(int*, int, CUdevice);
  CUresult (*DeviceGetUuid)(unsigned char*, CUdevice);  // CUuuid is 16 bytes
  CUresult (*DeviceGetName)(char*, int, CUdevice);
  CUresult (*DevicePrimaryCtxRetain)(CUcontext*, CUdevice);
  CUresult (*CtxSetCurrent)(CUcontext);
  CUresult (*StreamCreate)(CUstream*, unsigned);
  CUresult (*StreamSynchronize)(CUstream);
  CUresult (*StreamDestroy)(CUstream);
  CUresult (*CtxSynchronize)();
  CUresult (*DevicePrimaryCtxRelease)(CUdevice);
  CUresult (*MemGetInfo)(size_t* free, size_t* total);
  CUresult (*MemAlloc)(CUdeviceptr*, size_t);
  CUresult (*MemFree)(CUdeviceptr);
  CUresult (*MemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
  CUresult (*MemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
  CUresult (*MemsetD32Async)(CUdeviceptr, unsigned, size_t, CUstream);
  CUresult (*ModuleLoadData)(CUmodule*, const void*);
  CUresult (*ModuleUnload)(CUmodule);
  CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*);
  CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                           unsigned, CUstream, void**, void**);
  CUresult (*ImportExternalMemory)(CUexternalMemory*, const ExternalMemoryHandleDesc*);
  CUresult (*ExternalMemoryGetMappedBuffer)(CUdeviceptr*, CUexternalMemory,
                                            const ExternalMemoryBufferDesc*);
  CUresult (*DestroyExternalMemory)(CUexternalMemory);
  CUresult (*GetErrorString)(CUresult, const char**);

  bool load(std::string& err);
  std::string str(CUresult r) const;
};

// Errors after which the context is unusable (CUDA "sticky" errors: an MMU
// fault / Xid, a failed launch). Every later call fails too; the only way out
// is to stop issuing work, tear down and exit (systemd restarts the daemon).
bool isSticky(CUresult r);

// Fault injection for tests (never a real GPU fault): REFRAKT_DEPTH_FAULT=KIND@N
// wraps the loaded entry points so that, from the N-th frame (faultFrame()
// calls) on:
//   sticky  every later call returns CUDA_ERROR_ILLEGAL_ADDRESS (700), as after
//           an MMU fault / Xid 31: the engine must poison itself and exit (3)
//   hang    cuStreamSynchronize never returns (wedged GPU): the watchdog exits (4)
//   oom     the next cuMemAlloc calls fail with CUDA_ERROR_OUT_OF_MEMORY (non-sticky)
//   import  the next cuImportExternalMemory fails once (client error path)
// Returns true when injection is armed (logged once). No-op without the env.
bool faultInit(Api& api);
void faultFrame();

// NVRTC (from the CUDA wheel or toolkit), only used to build our three kernels.
struct Nvrtc {
  void* lib = nullptr;
  int (*CreateProgram)(void**, const char*, const char*, int, const char* const*,
                       const char* const*);
  int (*CompileProgram)(void*, int, const char* const*);
  int (*GetPTXSize)(void*, size_t*);
  int (*GetPTX)(void*, char*);
  int (*GetProgramLogSize)(void*, size_t*);
  int (*GetProgramLog)(void*, char*);
  int (*DestroyProgram)(void**);
  bool load(const std::string& searchDir, std::string& err);
};

// GPU pre/post-processing kernels.
class Kernels {
 public:
  bool init(Api& api, CUdevice dev, const std::string& nvrtcDir, std::string& err);
  // rgba8 (w*h*4) -> NCHW float normalised
  bool prep(CUdeviceptr rgba, CUdeviceptr nchw, uint32_t w, uint32_t h, CUstream s);
  // Same with a bilinear resample from the frame size (sw x sh) to the model input (dw x dh).
  bool prepResample(CUdeviceptr rgba, CUdeviceptr nchw, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                    CUstream s);
  // norm() with a bilinear resample from the model output (sw x sh) to the frame size (dw x dh).
  bool normResample(CUdeviceptr v, CUdeviceptr outHalf, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh, float lo,
                    float inv, CUstream s);
  // mm[0..1] <- order-preserving keys of min/max over n floats (mm must be reset first)
  bool minmax(CUdeviceptr v, uint32_t n, CUdeviceptr mm, CUstream s);
  // Unload the module (teardown, before the context goes away).
  void release();
  // out half = clamp((v-lo)*inv)
  bool norm(CUdeviceptr v, CUdeviceptr outHalf, uint32_t n, float lo, float inv, CUstream s);

 private:
  Api* api_ = nullptr;
  CUmodule mod_ = nullptr;
  CUfunction prep_ = nullptr, minmax_ = nullptr, norm_ = nullptr, prepRs_ = nullptr, normRs_ = nullptr;
};

// Inverse of the key mapping used by the minmax kernel.
float keyToFloat(uint32_t k);
uint32_t floatToKey(float f);

}  // namespace refrakt::depthd::cu

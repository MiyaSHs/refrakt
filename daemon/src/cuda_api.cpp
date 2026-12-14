// SPDX-License-Identifier: MIT-0
#include "cuda_api.h"

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>


namespace refrakt::depthd::cu {

namespace {
template <typename T>
bool sym(void* lib, T& fn, std::initializer_list<const char*> names) {
  for (const char* n : names) {
    if (void* p = dlsym(lib, n)) {
      fn = reinterpret_cast<T>(p);
      return true;
    }
  }
  return false;
}

// Kernels are plain CUDA C compiled at runtime by NVRTC.
const char* kSource = R"CUDA(
__device__ __forceinline__ unsigned short f2h(float x) {
  unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h;
}
__device__ __forceinline__ unsigned int fkey(float f) {
  unsigned int u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
extern "C" __global__ void rf_prep(const unsigned char* rgba, float* out, unsigned int w,
                                   unsigned int h) {
  unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  unsigned int i = y * w + x, plane = w * h;
  uchar4 p = reinterpret_cast<const uchar4*>(rgba)[i];
  const float inv = 1.0f / 255.0f;
  out[i]             = (p.x * inv - 0.485f) / 0.229f;
  out[plane + i]     = (p.y * inv - 0.456f) / 0.224f;
  out[2 * plane + i] = (p.z * inv - 0.406f) / 0.225f;
}
__device__ __forceinline__ float bilin_u8(const unsigned char* rgba, unsigned int sw, unsigned int sh,
                                         float fx, float fy, int c) {
  fx = fminf(fmaxf(fx, 0.0f), (float)(sw - 1)); fy = fminf(fmaxf(fy, 0.0f), (float)(sh - 1));
  unsigned int x0 = (unsigned int)fx, y0 = (unsigned int)fy;
  unsigned int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
  float ax = fx - x0, ay = fy - y0;
  float a = rgba[(y0 * sw + x0) * 4 + c], b = rgba[(y0 * sw + x1) * 4 + c];
  float d = rgba[(y1 * sw + x0) * 4 + c], e = rgba[(y1 * sw + x1) * 4 + c];
  return (a + (b - a) * ax) * (1.0f - ay) + (d + (e - d) * ax) * ay;
}
// Resampling variant: rgba (sw x sh) -> NCHW (dw x dh), bilinear, pixel-centre aligned.
extern "C" __global__ void rf_prep_rs(const unsigned char* rgba, float* out, unsigned int sw,
                                      unsigned int sh, unsigned int dw, unsigned int dh) {
  unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  float fx = (x + 0.5f) * sw / dw - 0.5f, fy = (y + 0.5f) * sh / dh - 0.5f;
  unsigned int i = y * dw + x, plane = dw * dh;
  const float inv = 1.0f / 255.0f;
  out[i]             = (bilin_u8(rgba, sw, sh, fx, fy, 0) * inv - 0.485f) / 0.229f;
  out[plane + i]     = (bilin_u8(rgba, sw, sh, fx, fy, 1) * inv - 0.456f) / 0.224f;
  out[2 * plane + i] = (bilin_u8(rgba, sw, sh, fx, fy, 2) * inv - 0.406f) / 0.225f;
}
// Resampling variant of rf_norm: v (sw x sh) -> out half (dw x dh).
extern "C" __global__ void rf_norm_rs(const float* v, unsigned short* out, unsigned int sw,
                                      unsigned int sh, unsigned int dw, unsigned int dh, float lo,
                                      float inv) {
  unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dw || y >= dh) return;
  float fx = fminf(fmaxf((x + 0.5f) * sw / dw - 0.5f, 0.0f), (float)(sw - 1));
  float fy = fminf(fmaxf((y + 0.5f) * sh / dh - 0.5f, 0.0f), (float)(sh - 1));
  unsigned int x0 = (unsigned int)fx, y0 = (unsigned int)fy;
  unsigned int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
  float ax = fx - x0, ay = fy - y0;
  float a = v[y0 * sw + x0], b = v[y0 * sw + x1], c = v[y1 * sw + x0], d = v[y1 * sw + x1];
  float f = (a + (b - a) * ax) * (1.0f - ay) + (c + (d - c) * ax) * ay;
  f = (f - lo) * inv;
  f = f != f ? 0.0f : fminf(fmaxf(f, 0.0f), 1.0f);
  out[y * dw + x] = f2h(f);
}
extern "C" __global__ void rf_minmax(const float* v, unsigned int n, unsigned int* mm) {
  __shared__ unsigned int smin[256], smax[256];
  unsigned int t = threadIdx.x;
  unsigned int lo = 0xffffffffu, hi = 0u;
  for (unsigned int i = blockIdx.x * blockDim.x + t; i < n; i += gridDim.x * blockDim.x) {
    float f = v[i];
    if (f == f) { unsigned int k = fkey(f); lo = min(lo, k); hi = max(hi, k); }
  }
  smin[t] = lo; smax[t] = hi;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) { smin[t] = min(smin[t], smin[t + s]); smax[t] = max(smax[t], smax[t + s]); }
    __syncthreads();
  }
  if (t == 0) { atomicMin(&mm[0], smin[0]); atomicMax(&mm[1], smax[0]); }
}
extern "C" __global__ void rf_norm(const float* v, unsigned short* out, unsigned int n, float lo,
                                   float inv) {
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float f = (v[i] - lo) * inv;
  f = f != f ? 0.0f : fminf(fmaxf(f, 0.0f), 1.0f);
  out[i] = f2h(f);
}
)CUDA";
}  // namespace

bool Api::load(std::string& err) {
  lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    err = std::string("libcuda.so.1: ") + dlerror();
    return false;
  }
  bool ok = true;
  ok &= sym(lib, Init, {"cuInit"});
  ok &= sym(lib, DeviceGetCount, {"cuDeviceGetCount"});
  ok &= sym(lib, DeviceGet, {"cuDeviceGet"});
  ok &= sym(lib, DeviceGetAttribute, {"cuDeviceGetAttribute"});
  ok &= sym(lib, DeviceGetUuid, {"cuDeviceGetUuid", "cuDeviceGetUuid_v2"});
  ok &= sym(lib, DeviceGetName, {"cuDeviceGetName"});
  ok &= sym(lib, DevicePrimaryCtxRetain, {"cuDevicePrimaryCtxRetain"});
  ok &= sym(lib, CtxSetCurrent, {"cuCtxSetCurrent"});
  ok &= sym(lib, StreamCreate, {"cuStreamCreate"});
  ok &= sym(lib, StreamSynchronize, {"cuStreamSynchronize"});
  ok &= sym(lib, StreamDestroy, {"cuStreamDestroy_v2", "cuStreamDestroy"});
  ok &= sym(lib, CtxSynchronize, {"cuCtxSynchronize"});
  ok &= sym(lib, DevicePrimaryCtxRelease, {"cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"});
  ok &= sym(lib, MemGetInfo, {"cuMemGetInfo_v2"});
  ok &= sym(lib, MemAlloc, {"cuMemAlloc_v2"});
  ok &= sym(lib, MemFree, {"cuMemFree_v2"});
  ok &= sym(lib, MemcpyHtoDAsync, {"cuMemcpyHtoDAsync_v2"});
  ok &= sym(lib, MemcpyDtoHAsync, {"cuMemcpyDtoHAsync_v2"});
  ok &= sym(lib, MemsetD32Async, {"cuMemsetD32Async"});
  ok &= sym(lib, ModuleLoadData, {"cuModuleLoadData"});
  ok &= sym(lib, ModuleUnload, {"cuModuleUnload"});
  ok &= sym(lib, ModuleGetFunction, {"cuModuleGetFunction"});
  ok &= sym(lib, LaunchKernel, {"cuLaunchKernel"});
  ok &= sym(lib, ImportExternalMemory, {"cuImportExternalMemory"});
  ok &= sym(lib, ExternalMemoryGetMappedBuffer, {"cuExternalMemoryGetMappedBuffer"});
  ok &= sym(lib, DestroyExternalMemory, {"cuDestroyExternalMemory"});
  ok &= sym(lib, GetErrorString, {"cuGetErrorString"});
  if (!ok) err = "libcuda.so.1 is missing entry points";
  if (ok) faultInit(*this);
  return ok;
}

namespace {
// Fault injection state (REFRAKT_DEPTH_FAULT, see cuda_api.h).
enum class FaultKind { None, Sticky, Hang, Oom, Import };
struct FaultState {
  FaultKind kind = FaultKind::None;
  long at = 0;
  std::atomic<long> frames{0};
  std::atomic<bool> tripped{false};
  std::atomic<int> oneShot{0};  // oom/import: failures left once tripped
  Api real{};
} g_fault;

bool faultSticky() { return g_fault.kind == FaultKind::Sticky && g_fault.tripped.load(std::memory_order_acquire); }
constexpr CUresult kIllegalAddress = 700, kOutOfMemory = 2, kInvalidValue = 1;

CUresult fStreamSync(CUstream s) {
  if (faultSticky()) return kIllegalAddress;
  if (g_fault.kind == FaultKind::Hang && g_fault.tripped.load(std::memory_order_acquire))
    for (;;) sleep(1);  // a wedged GPU: only the watchdog gets us out
  return g_fault.real.StreamSynchronize(s);
}
CUresult fCtxSync() { return faultSticky() ? kIllegalAddress : g_fault.real.CtxSynchronize(); }
CUresult fMemAlloc(CUdeviceptr* p, size_t n) {
  if (faultSticky()) return kIllegalAddress;
  if (g_fault.kind == FaultKind::Oom && g_fault.tripped.load() && g_fault.oneShot.fetch_sub(1) > 0) return kOutOfMemory;
  return g_fault.real.MemAlloc(p, n);
}
CUresult fMemFree(CUdeviceptr p) {
  // After a sticky error the real driver still unmaps on free: do it, report the error.
  CUresult r = g_fault.real.MemFree(p);
  return faultSticky() ? kIllegalAddress : r;
}
CUresult fHtoD(CUdeviceptr d, const void* h, size_t n, CUstream s) {
  return faultSticky() ? kIllegalAddress : g_fault.real.MemcpyHtoDAsync(d, h, n, s);
}
CUresult fDtoH(void* h, CUdeviceptr d, size_t n, CUstream s) {
  return faultSticky() ? kIllegalAddress : g_fault.real.MemcpyDtoHAsync(h, d, n, s);
}
CUresult fLaunch(CUfunction f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g, unsigned sm,
                 CUstream s, void** args, void** extra) {
  return faultSticky() ? kIllegalAddress : g_fault.real.LaunchKernel(f, a, b, c, d, e, g, sm, s, args, extra);
}
CUresult fImport(CUexternalMemory* m, const ExternalMemoryHandleDesc* d) {
  if (faultSticky()) return kIllegalAddress;
  if (g_fault.kind == FaultKind::Import && g_fault.tripped.load() && g_fault.oneShot.fetch_sub(1) > 0)
    return kInvalidValue;  // like a refused import: the fd stays ours to close
  return g_fault.real.ImportExternalMemory(m, d);
}
CUresult fDestroyExt(CUexternalMemory m) {
  CUresult r = g_fault.real.DestroyExternalMemory(m);
  return faultSticky() ? kIllegalAddress : r;
}
}  // namespace

bool faultInit(Api& api) {
  const char* e = getenv("REFRAKT_DEPTH_FAULT");
  if (!e || !*e || g_fault.kind != FaultKind::None) return false;
  std::string s = e;
  const size_t at = s.find('@');
  const std::string k = s.substr(0, at);
  g_fault.at = at == std::string::npos ? 0 : atol(s.c_str() + at + 1);
  if (k == "sticky") g_fault.kind = FaultKind::Sticky;
  else if (k == "hang") g_fault.kind = FaultKind::Hang;
  else if (k == "oom") g_fault.kind = FaultKind::Oom, g_fault.oneShot = 1000000;
  else if (k == "import") g_fault.kind = FaultKind::Import, g_fault.oneShot = 1;
  else {
    fprintf(stderr, "refraktd: REFRAKT_DEPTH_FAULT=%s: unknown kind (sticky|hang|oom|import)\n", e);
    return false;
  }
  g_fault.real = api;
  api.StreamSynchronize = fStreamSync;
  api.CtxSynchronize = fCtxSync;
  api.MemAlloc = fMemAlloc;
  api.MemFree = fMemFree;
  api.MemcpyHtoDAsync = fHtoD;
  api.MemcpyDtoHAsync = fDtoH;
  api.LaunchKernel = fLaunch;
  api.ImportExternalMemory = fImport;
  api.DestroyExternalMemory = fDestroyExt;
  if (g_fault.at <= 0) g_fault.tripped = true;
  fprintf(stderr, "refraktd: FAULT INJECTION armed: %s from frame %ld (test only)\n", k.c_str(), g_fault.at);
  return true;
}

void faultFrame() {
  if (g_fault.kind == FaultKind::None || g_fault.tripped.load(std::memory_order_relaxed)) return;
  if (g_fault.frames.fetch_add(1) + 1 >= g_fault.at) {
    g_fault.tripped.store(true, std::memory_order_release);
    fprintf(stderr, "refraktd: FAULT INJECTION tripped (frame %ld)\n", g_fault.at);
  }
}

std::string Api::str(CUresult r) const {
  const char* s = nullptr;
  if (GetErrorString && GetErrorString(r, &s) == 0 && s) return s;
  return "CUDA error " + std::to_string(r);
}

bool isSticky(CUresult r) {
  switch (r) {
    case 4:    // CUDA_ERROR_DEINITIALIZED
    case 46:   // CUDA_ERROR_DEVICES_UNAVAILABLE
    case 700:  // CUDA_ERROR_ILLEGAL_ADDRESS (MMU fault)
    case 702:  // CUDA_ERROR_LAUNCH_TIMEOUT
    case 714:  // CUDA_ERROR_HARDWARE_STACK_ERROR
    case 715:  // CUDA_ERROR_ILLEGAL_INSTRUCTION
    case 716:  // CUDA_ERROR_MISALIGNED_ADDRESS
    case 717:  // CUDA_ERROR_INVALID_ADDRESS_SPACE
    case 718:  // CUDA_ERROR_INVALID_PC
    case 719:  // CUDA_ERROR_LAUNCH_FAILED
    case 999:  // CUDA_ERROR_UNKNOWN
      return true;
    default:
      return false;
  }
}

bool Nvrtc::load(const std::string& searchDir, std::string& err) {
  std::vector<std::string> cands;
  if (!searchDir.empty()) {
    cands.push_back(searchDir + "/libnvrtc.so.13");
    cands.push_back(searchDir + "/libnvrtc.so.12");
    cands.push_back(searchDir + "/libnvrtc.so");
  }
  cands.insert(cands.end(), {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"});
  for (auto& c : cands)
    if ((lib = dlopen(c.c_str(), RTLD_NOW | RTLD_GLOBAL))) break;
  if (!lib) {
    err = "libnvrtc not found";
    return false;
  }
  bool ok = true;
  ok &= sym(lib, CreateProgram, {"nvrtcCreateProgram"});
  ok &= sym(lib, CompileProgram, {"nvrtcCompileProgram"});
  ok &= sym(lib, GetPTXSize, {"nvrtcGetPTXSize"});
  ok &= sym(lib, GetPTX, {"nvrtcGetPTX"});
  ok &= sym(lib, GetProgramLogSize, {"nvrtcGetProgramLogSize"});
  ok &= sym(lib, GetProgramLog, {"nvrtcGetProgramLog"});
  ok &= sym(lib, DestroyProgram, {"nvrtcDestroyProgram"});
  if (!ok) err = "libnvrtc is missing entry points";
  return ok;
}

bool Kernels::init(Api& api, CUdevice dev, const std::string& nvrtcDir, std::string& err) {
  api_ = &api;
  Nvrtc rtc;
  if (!rtc.load(nvrtcDir, err)) return false;
  int maj = 0, min = 0;
  api.DeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  api.DeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  std::string arch = "--gpu-architecture=compute_" + std::to_string(maj * 10 + min);
  void* prog = nullptr;
  if (rtc.CreateProgram(&prog, kSource, "refraktd.cu", 0, nullptr, nullptr) != 0) {
    err = "nvrtcCreateProgram failed";
    return false;
  }
  const char* opts[] = {arch.c_str(), "--use_fast_math", "-default-device"};
  int rc = rtc.CompileProgram(prog, 3, opts);
  if (rc != 0) {
    size_t n = 0;
    rtc.GetProgramLogSize(prog, &n);
    std::string log(n, '\0');
    rtc.GetProgramLog(prog, log.data());
    err = "NVRTC compile failed (" + arch + "): " + log;
    rtc.DestroyProgram(&prog);
    return false;
  }
  size_t n = 0;
  rtc.GetPTXSize(prog, &n);
  std::string ptx(n, '\0');
  rtc.GetPTX(prog, ptx.data());
  rtc.DestroyProgram(&prog);
  release();
  CUmodule mod = nullptr;
  CUresult r = api.ModuleLoadData(&mod, ptx.c_str());
  if (r != 0) {
    err = "cuModuleLoadData: " + api.str(r);
    return false;
  }
  mod_ = mod;
  if (api.ModuleGetFunction(&prep_, mod, "rf_prep") || api.ModuleGetFunction(&minmax_, mod, "rf_minmax") ||
      api.ModuleGetFunction(&norm_, mod, "rf_norm") || api.ModuleGetFunction(&prepRs_, mod, "rf_prep_rs") ||
      api.ModuleGetFunction(&normRs_, mod, "rf_norm_rs")) {
    err = "cuModuleGetFunction failed";
    release();
    return false;
  }
  return true;
}

void Kernels::release() {
  if (api_ && mod_ && api_->ModuleUnload) api_->ModuleUnload(mod_);
  mod_ = nullptr;
  prep_ = minmax_ = norm_ = prepRs_ = normRs_ = nullptr;
}

bool Kernels::prep(CUdeviceptr rgba, CUdeviceptr nchw, uint32_t w, uint32_t h, CUstream s) {
  void* args[] = {&rgba, &nchw, &w, &h};
  return api_->LaunchKernel(prep_, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, s, args, nullptr) == 0;
}

bool Kernels::prepResample(CUdeviceptr rgba, CUdeviceptr nchw, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                           CUstream s) {
  void* args[] = {&rgba, &nchw, &sw, &sh, &dw, &dh};
  return api_->LaunchKernel(prepRs_, (dw + 15) / 16, (dh + 15) / 16, 1, 16, 16, 1, 0, s, args, nullptr) == 0;
}

bool Kernels::normResample(CUdeviceptr v, CUdeviceptr out, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                           float lo, float inv, CUstream s) {
  void* args[] = {&v, &out, &sw, &sh, &dw, &dh, &lo, &inv};
  return api_->LaunchKernel(normRs_, (dw + 15) / 16, (dh + 15) / 16, 1, 16, 16, 1, 0, s, args, nullptr) == 0;
}

bool Kernels::minmax(CUdeviceptr v, uint32_t n, CUdeviceptr mm, CUstream s) {
  void* args[] = {&v, &n, &mm};
  uint32_t blocks = (n + 255) / 256;
  if (blocks > 120) blocks = 120;
  return api_->LaunchKernel(minmax_, blocks, 1, 1, 256, 1, 1, 0, s, args, nullptr) == 0;
}

bool Kernels::norm(CUdeviceptr v, CUdeviceptr out, uint32_t n, float lo, float inv, CUstream s) {
  void* args[] = {&v, &out, &n, &lo, &inv};
  return api_->LaunchKernel(norm_, (n + 255) / 256, 1, 1, 256, 1, 1, 0, s, args, nullptr) == 0;
}

uint32_t floatToKey(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

float keyToFloat(uint32_t k) {
  uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace refrakt::depthd::cu

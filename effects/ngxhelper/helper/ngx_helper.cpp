// SPDX-License-Identifier: MIT-0
// refrakt-ngx-helper.exe: refrakt's own Windows NGX helper, run under Wine with
// the NVIDIA driver's Wine NGX core (_nvngx.dll), dxvk-nvapi and, for DLSSNR,
// vkd3d-proton. One program for every NGX feature refrakt drives from Linux
// (docs/ngx-helper.md):
//
//   Frame Warp (NGX feature 15, nvngx_latewarp.dll, Vulkan): every mode of
//     refrakt-lw-helper.exe, unchanged (--serve CTRL REQ DONE W H speaks
//     lw_protocol.h v1; --selftest, --replay, --export-test, --share-test).
//     The code is effects/framewarp/helper/lw_helper.cpp, compiled into this
//     program (included below with its main() renamed).
//   DLSS 5 / DLSS Neural Rendering (NGX feature 16 "dlssnr",
//     nvngx_dlssnr.dll, bring-your-own from refrakt's nvidia-files store),
//     on D3D12: nvngx_dlssnr.dll 310.9.16 exports Vulkan entry points, but its
//     Vulkan init never registers a device (no "InitCommon" in its log, create
//     answers UnableToInitializeFeature before logging anything), while its
//     D3D12 path is complete. So DLSSNR runs on a D3D12 device from
//     vkd3d-proton (Proton's d3d12.dll), with dxvk-nvapi providing the CUDA
//     kernel launch (NvAPI_D3D12_*Cu*) the DLL uses.
//     --nr-probe                 init, capabilities, create at --size
//     --nr-eval IN... --out DIR  offline: PPM (P6) frames in order through the
//                                model, writes nr_NNN.ppm + timing lines
//     --nr-serve DIR             the helper end of nx_protocol.h (DIR holds
//                                nr.shm, nr.req, nr.done)
//   Options for the --nr modes: --feature N (default 16), --style N
//     --preset N --intensity F --tone F --structure F --skin F --passes N
//     --automask 0|1, --color-format unorm|f16, --set NAME=uV|iV|fV (extra
//     evaluate parameter), --cset NAME=... (extra create parameter),
//     --depth FILE.f32 / --mvec FILE.rg32 (offline inputs, W*H / W*H*2
//     floats), --repeat N, --trace-init, --appid N.
//
// The DLSSNR interface used here was derived only from public material: the
// NGX SDK headers (feature enum, the generic NGX entry points), the parameter
// name strings in the user's own nvngx_dlssnr.dll and the driver's _nvngx.dll
// (DLSSNR.Color, DLSSNR.Output, DLSSNR.Intensity, ...; feature name table
// "... latewarp, dlssnr" = ids 15, 16), the DLL's export table and its own
// log, and experiments. Nothing of any other DLSS5 helper project was read
// or used (clean-room rule, docs/ngx-helper.md).
//
// Built by effects/ngxhelper/helper/build.sh (clang-cl + xwin, MSVC ABI as for
// lw_helper). Nothing NVIDIA or Microsoft is linked statically or committed.
#define main refrakt_lw_main
#include "../../framewarp/helper/lw_helper.cpp"
#undef main

#include <d3d12.h>
#include <dxgi1_4.h>

#include "../include/nx_protocol.h"

#include <cctype>

namespace nr {

using namespace refrakt;

// ---- options ---------------------------------------------------------------
struct Opts {
  std::string mode, outDir = ".", corePath, serveDir, depthFile, mvecFile;
  std::vector<std::string> inputs;
  unsigned long long appId = 231313132ull;  // NVIDIA's public sample application id (as lw_helper)
  uint32_t feature = 16;
  uint32_t W = 1280, H = 720;
  nx::NxSettings s{2, 0, 1, 1, 1.f, 1.f, 1.f, -1.f, {}};
  std::string colorFormat = "unorm";
  std::vector<std::pair<std::string, std::string>> evalSets, createSets;
  bool traceInit = false;
  int engine = -1;  // >= 0: init with a project id (NVSDK_NGX_EngineType) instead of an application id
  std::string projectId = "8a1f3c2e-6b4d-4e7a-9c15-0d2b7e6f4a93", engineVersion = "1.0";
  int repeat = 1;
  float mvecScale = 1.f;
};

// ---- NGX core, D3D12 entry points ----------------------------------------------
struct Core12 {
  NVSDK_NGX_Result(NVSDK_CONV* InitExt)(unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version,
                                        const NVSDK_NGX_Parameter*) = nullptr;
  // Core export behind the SDK's Init_with_ProjectID (argument order as Init_Ext, project id first).
  NVSDK_NGX_Result(NVSDK_CONV* InitProject)(const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*,
                                            ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*) = nullptr;
  NVSDK_NGX_Result(NVSDK_CONV* Caps)(NVSDK_NGX_Parameter**) = nullptr;
  NVSDK_NGX_Result(NVSDK_CONV* Alloc)(NVSDK_NGX_Parameter**) = nullptr;
  NVSDK_NGX_Result(NVSDK_CONV* Create)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*,
                                       NVSDK_NGX_Handle**) = nullptr;
  NVSDK_NGX_Result(NVSDK_CONV* Eval)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*,
                                     void*) = nullptr;
  NVSDK_NGX_Result(NVSDK_CONV* Release)(NVSDK_NGX_Handle*) = nullptr;
} n12;

// ---- D3D12 context ---------------------------------------------------------------
struct Dx {
  IDXGIAdapter1* adapter = nullptr;
  ID3D12Device* dev = nullptr;
  ID3D12CommandQueue* q = nullptr;
  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  ID3D12Fence* fence = nullptr;
  HANDLE ev = nullptr;
  UINT64 fv = 0;
  ID3D12QueryHeap* qh = nullptr;
  ID3D12Resource* qrb = nullptr;  // timestamp readback
  UINT64 tsFreq = 1;
  std::string gpu;
} D;

bool hok(HRESULT h, const char* what) {
  if (SUCCEEDED(h)) return true;
  std::printf("D3D12: %s failed (0x%08lx)\n", what, long(h));
  return false;
}

ID3D12GraphicsCommandList* open() {
  D.alloc->Reset();
  D.list->Reset(D.alloc, nullptr);
  return D.list;
}
bool closeAndWait(DWORD ms = 10000) {
  if (!hok(D.list->Close(), "Close")) return false;
  ID3D12CommandList* l[] = {D.list};
  D.q->ExecuteCommandLists(1, l);
  ++D.fv;
  D.q->Signal(D.fence, D.fv);
  if (D.fence->GetCompletedValue() < D.fv) {
    D.fence->SetEventOnCompletion(D.fv, D.ev);
    if (WaitForSingleObject(D.ev, ms) != WAIT_OBJECT_0) { std::printf("D3D12: fence wait timed out\n"); return false; }
  }
  return true;
}

bool initD3D12(const Opts& o) {
  HMODULE dxgi = LoadLibraryA("dxgi.dll"), d12 = LoadLibraryA("d3d12.dll");
  if (!dxgi || !d12) { std::printf("RESULT dxgi.dll / d3d12.dll not loadable\n"); return false; }
  auto mkFactory = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
  auto mkDevice = reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(GetProcAddress(d12, "D3D12CreateDevice"));
  if (!mkFactory || !mkDevice) return false;
  IDXGIFactory1* f = nullptr;
  if (!hok(mkFactory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)), "CreateDXGIFactory1")) return false;
  for (UINT i = 0; f->EnumAdapters1(i, &D.adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
    DXGI_ADAPTER_DESC1 d{};
    D.adapter->GetDesc1(&d);
    if (d.VendorId == 0x10DE) {
      char name[128] = {};
      WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name - 1, nullptr, nullptr);
      D.gpu = name;
      break;
    }
    D.adapter->Release();
    D.adapter = nullptr;
  }
  if (!D.adapter) { std::printf("RESULT no NVIDIA adapter in DXGI\n"); return false; }
  std::printf("GPU: %s\n", D.gpu.c_str());
  if (!hok(mkDevice(D.adapter, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&D.dev)),
           "D3D12CreateDevice"))
    return false;
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (!hok(D.dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&D.q)), "queue") ||
      !hok(D.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                         reinterpret_cast<void**>(&D.alloc)), "allocator") ||
      !hok(D.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D.alloc, nullptr,
                                    __uuidof(ID3D12GraphicsCommandList), reinterpret_cast<void**>(&D.list)), "list") ||
      !hok(D.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&D.fence)),
           "fence"))
    return false;
  D.list->Close();
  D.ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
  D3D12_QUERY_HEAP_DESC qhd{};
  qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qhd.Count = 2;
  D.dev->CreateQueryHeap(&qhd, __uuidof(ID3D12QueryHeap), reinterpret_cast<void**>(&D.qh));
  D.q->GetTimestampFrequency(&D.tsFreq);

  // NGX core: the D3D12 side of the same Wine core lw_helper uses.
  if (!loadCore(o.corePath)) { std::printf("RESULT NGX core (_nvngx.dll) not found\n"); return false; }
#define S(f, n) n12.f = reinterpret_cast<decltype(n12.f)>(GetProcAddress(ngx.mod, n));
  S(InitExt, "NVSDK_NGX_D3D12_Init_Ext")
  S(InitProject, "NVSDK_NGX_D3D12_Init_ProjectID")
  S(Caps, "NVSDK_NGX_D3D12_GetCapabilityParameters")
  S(Alloc, "NVSDK_NGX_D3D12_AllocateParameters")
  S(Create, "NVSDK_NGX_D3D12_CreateFeature")
  S(Eval, "NVSDK_NGX_D3D12_EvaluateFeature")
  S(Release, "NVSDK_NGX_D3D12_ReleaseFeature")
#undef S
  if (!n12.InitExt || !n12.Alloc || !n12.Create || !n12.Eval) { std::printf("RESULT NGX core lacks D3D12 entry points\n"); return false; }
  static InitParams ip;
  ip.trace = o.traceInit;
  std::wstring dataW = widen(o.outDir);
  NVSDK_NGX_Result r;
  if (o.engine >= 0 && n12.InitProject) {
    r = n12.InitProject(o.projectId.c_str(), static_cast<NVSDK_NGX_EngineType>(o.engine), o.engineVersion.c_str(),
                        dataW.c_str(), D.dev, NVSDK_NGX_Version_API, &ip);
    std::printf("RESULT init(d3d12, project %s, engine %d) = 0x%x %s\n", o.projectId.c_str(), o.engine, unsigned(r),
                resName(r));
  } else {
    r = n12.InitExt(o.appId, dataW.c_str(), D.dev, NVSDK_NGX_Version_API, &ip);
    std::printf("RESULT init(d3d12, app %llu) = 0x%x %s\n", o.appId, unsigned(r), resName(r));
  }
  return ok(r);
}

struct Caps { int nrAvail = -1, nrInit = 0, lwAvail = -1; };
Caps caps() {
  Caps c;
  NVSDK_NGX_Parameter* p = nullptr;
  if (n12.Caps && ok(n12.Caps(&p)) && p) {
    int upd = -1;
    unsigned maj = 0, mnr = 0;
    p->Get("DLSSNR.Available", &c.nrAvail);
    p->Get("DLSSNR.FeatureInitResult", &c.nrInit);
    p->Get("DLSSNR.NeedsUpdatedDriver", &upd);
    p->Get("DLSSNR.MinDriverVersionMajor", &maj);
    p->Get("DLSSNR.MinDriverVersionMinor", &mnr);
    p->Get("Latewarp.Available", &c.lwAvail);
    std::printf("caps: DLSSNR.Available=%d init=0x%x(%s) needsDriver=%d minDriver=%u.%u\n", c.nrAvail,
                unsigned(c.nrInit), resName(unsigned(c.nrInit)), upd, maj, mnr);
  }
  return c;
}

// Parameter value: "u5", "i-1", "f0.5", "d0.5", "p0" (null pointer).
void setParam(NVSDK_NGX_Parameter* p, const std::string& k, const std::string& v) {
  if (v.empty()) return;
  const char* s = v.c_str() + 1;
  switch (v[0]) {
    case 'u': p->Set(k.c_str(), unsigned(std::strtoul(s, nullptr, 0))); break;
    case 'i': p->Set(k.c_str(), int(std::strtol(s, nullptr, 0))); break;
    case 'f': p->Set(k.c_str(), std::strtof(s, nullptr)); break;
    case 'd': p->Set(k.c_str(), std::strtod(s, nullptr)); break;
    case 'p': p->Set(k.c_str(), static_cast<void*>(nullptr)); break;
    default: p->Set(k.c_str(), std::strtof(v.c_str(), nullptr)); break;
  }
}

void subrect(NVSDK_NGX_Parameter* p, const char* res, uint32_t w, uint32_t h) {
  // The DLL's names: DLSSNR.<Res>SubrectBaseX/Y, ...Width/Height.
  char n[96];
  std::snprintf(n, sizeof n, "DLSSNR.%sSubrectBaseX", res); p->Set(n, 0u);
  std::snprintf(n, sizeof n, "DLSSNR.%sSubrectBaseY", res); p->Set(n, 0u);
  std::snprintf(n, sizeof n, "DLSSNR.%sSubrectWidth", res); p->Set(n, w);
  std::snprintf(n, sizeof n, "DLSSNR.%sSubrectHeight", res); p->Set(n, h);
}

// ---- textures + staging ---------------------------------------------------------
struct Tex {
  ID3D12Resource* r = nullptr;
  DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
  uint32_t w = 0, h = 0, bpp = 0;
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
  void release() { if (r) r->Release(); r = nullptr; }
};

bool makeTex(Tex& t, DXGI_FORMAT fmt, uint32_t bpp, uint32_t w, uint32_t h, bool uav) {
  t.release();
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = w;
  d.Height = h;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = fmt;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
  if (!hok(D.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                          __uuidof(ID3D12Resource), reinterpret_cast<void**>(&t.r)),
           "CreateCommittedResource(texture)"))
    return false;
  t.fmt = fmt; t.w = w; t.h = h; t.bpp = bpp;
  t.state = D3D12_RESOURCE_STATE_COMMON;
  return true;
}

struct Buf12 {
  ID3D12Resource* r = nullptr;
  uint8_t* map = nullptr;
  size_t size = 0;
};
bool makeBuf12(Buf12& b, size_t size, bool upload) {
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = upload ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = size;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (!hok(D.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                          upload ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST,
                                          nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&b.r)),
           "CreateCommittedResource(buffer)"))
    return false;
  D3D12_RANGE none{0, 0};
  b.r->Map(0, upload ? &none : nullptr, reinterpret_cast<void**>(&b.map));
  b.size = size;
  return b.map != nullptr;
}

void barrier(ID3D12GraphicsCommandList* l, Tex& t, D3D12_RESOURCE_STATES to) {
  if (t.state == to) {
    if (to == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
      D3D12_RESOURCE_BARRIER b{};
      b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
      b.UAV.pResource = t.r;
      l->ResourceBarrier(1, &b);
    }
    return;
  }
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = t.r;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = t.state;
  b.Transition.StateAfter = to;
  l->ResourceBarrier(1, &b);
  t.state = to;
}

size_t pitchOf(const Tex& t) { return (size_t(t.w) * t.bpp + 255) & ~size_t(255); }

// Tightly packed rows (src) -> staging at `off` with 256-byte row pitch, then copy into t.
void upTex(ID3D12GraphicsCommandList* l, Buf12& st, size_t off, const uint8_t* src, Tex& t) {
  const size_t row = size_t(t.w) * t.bpp, pitch = pitchOf(t);
  if (row == pitch) std::memcpy(st.map + off, src, row * t.h);
  else
    for (uint32_t y = 0; y < t.h; ++y) std::memcpy(st.map + off + pitch * y, src + row * y, row);
  barrier(l, t, D3D12_RESOURCE_STATE_COPY_DEST);
  D3D12_TEXTURE_COPY_LOCATION dst{}, s{};
  dst.pResource = t.r;
  dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  s.pResource = st.r;
  s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  s.PlacedFootprint.Offset = off;
  s.PlacedFootprint.Footprint = {t.fmt, t.w, t.h, 1, UINT(pitch)};
  l->CopyTextureRegion(&dst, 0, 0, 0, &s, nullptr);
}
void downTex(ID3D12GraphicsCommandList* l, Tex& t, Buf12& rb) {
  barrier(l, t, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION dst{}, s{};
  s.pResource = t.r;
  s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  dst.pResource = rb.r;
  dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  dst.PlacedFootprint.Offset = 0;
  dst.PlacedFootprint.Footprint = {t.fmt, t.w, t.h, 1, UINT(pitchOf(t))};
  l->CopyTextureRegion(&dst, 0, 0, 0, &s, nullptr);
}
void readRows(const Buf12& rb, const Tex& t, uint8_t* out) {
  const size_t row = size_t(t.w) * t.bpp, pitch = pitchOf(t);
  if (row == pitch) std::memcpy(out, rb.map, row * t.h);
  else
    for (uint32_t y = 0; y < t.h; ++y) std::memcpy(out + row * y, rb.map + pitch * y, row);
}

// ---- the DLSSNR feature ------------------------------------------------------
struct Feature {
  NVSDK_NGX_Handle* h = nullptr;
  NVSDK_NGX_Parameter* p = nullptr;
  uint32_t w = 0, ht = 0;
  uint32_t style = ~0u, preset = ~0u;
};

bool createFeature(Feature& f, const Opts& o, uint32_t w, uint32_t h, const nx::NxSettings& s) {
  if (!f.p && (!ok(n12.Alloc(&f.p)) || !f.p)) { std::printf("NR: AllocateParameters failed\n"); return false; }
  NVSDK_NGX_Parameter* p = f.p;
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set("DLSSNR.Width", w);
  p->Set("DLSSNR.Height", h);
  p->Set(NVSDK_NGX_Parameter_Width, w);
  p->Set(NVSDK_NGX_Parameter_Height, h);
  p->Set(NVSDK_NGX_Parameter_OutWidth, w);
  p->Set(NVSDK_NGX_Parameter_OutHeight, h);
  p->Set(NVSDK_NGX_Parameter_PerfQualityValue, 5u);  // native (no internal downscale), see docs
  p->Set("DLSSNR.Style", s.style);
  p->Set("DLSSNR.Hint.Render.Preset", s.preset);
  for (auto& kv : o.createSets) setParam(p, kv.first, kv.second);
  LARGE_INTEGER t0, t1, fq;
  QueryPerformanceFrequency(&fq);
  QueryPerformanceCounter(&t0);
  ID3D12GraphicsCommandList* l = open();
  NVSDK_NGX_Result r = n12.Create(l, static_cast<NVSDK_NGX_Feature>(o.feature), p, &f.h);
  closeAndWait(60000);
  QueryPerformanceCounter(&t1);
  std::printf("RESULT create(feature %u, %ux%u, style %u, preset %u) = 0x%x %s (%.0f ms)\n", o.feature, w, h, s.style,
              s.preset, unsigned(r), resName(r), double(t1.QuadPart - t0.QuadPart) * 1000.0 / double(fq.QuadPart));
  if (!ok(r) || !f.h) { f.h = nullptr; return false; }
  f.w = w; f.ht = h; f.style = s.style; f.preset = s.preset;
  return true;
}

void releaseFeature(Feature& f) {
  if (f.h && n12.Release) {
    open();
    closeAndWait();
    n12.Release(f.h);
  }
  f.h = nullptr;
}

// Record one evaluate: colour -> output (same size), optional depth / motion.
NVSDK_NGX_Result recordEval(ID3D12GraphicsCommandList* l, Feature& f, const Opts& o, const nx::NxSettings& s,
                            Tex& color, Tex* depth, bool depthInverted, Tex* mvec, float mvx, float mvy, Tex& out,
                            bool reset) {
  NVSDK_NGX_Parameter* p = f.p;
  barrier(l, color, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  barrier(l, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  p->Set("DLSSNR.Color", color.r);
  p->Set("DLSSNR.Output", out.r);
  subrect(p, "Color", color.w, color.h);
  subrect(p, "Output", out.w, out.h);
  if (depth) {
    barrier(l, *depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    p->Set("DLSSNR.Depth", depth->r);
    subrect(p, "Depth", depth->w, depth->h);
    p->Set("DLSSNR.DepthInverted", depthInverted ? 1u : 0u);
  } else {
    p->Set("DLSSNR.Depth", static_cast<ID3D12Resource*>(nullptr));
  }
  if (mvec) {
    barrier(l, *mvec, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    p->Set("DLSSNR.MVec", mvec->r);
    subrect(p, "MVec", mvec->w, mvec->h);
    p->Set("DLSSNR.MVecScaleX", mvx);
    p->Set("DLSSNR.MVecScaleY", mvy);
  } else {
    p->Set("DLSSNR.MVec", static_cast<ID3D12Resource*>(nullptr));
  }
  p->Set("DLSSNR.Enabled", 1u);
  p->Set("DLSSNR.Style", s.style);
  p->Set("DLSSNR.UseAutoMask", s.useAutoMask);
  p->Set("DLSSNR.Intensity", s.intensity);
  p->Set("DLSSNR.LocalToneStrength", s.tone);
  p->Set("DLSSNR.LocalStructureStrength", s.structure);
  p->Set("DLSSNR.SkinStructureStrength", s.skin < 0.f ? s.structure : s.skin);
  p->Set("DLSSNR.Reset", reset ? 1u : 0u);
  for (auto& kv : o.evalSets) setParam(p, kv.first, kv.second);
  return n12.Eval(l, f.h, p, nullptr);
}

// ---- CPU pixel helpers (offline mode) -------------------------------------------
uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000, mant = x & 0x7FFFFF;
  int exp = int((x >> 23) & 0xFF) - 127 + 15;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00);
  return uint16_t(sign | (exp << 10) | (mant >> 13));
}
float fromHalf(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
  uint32_t x;
  if (!exp) x = sign;
  else if (exp == 31) x = sign | 0x7F800000 | (mant << 13);
  else x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}
float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float linearToSrgb(float c) {
  c = std::clamp(c, 0.f, 1.f);
  return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.f / 2.4f) - 0.055f;
}

bool readPpm(const std::string& path, std::vector<uint8_t>& rgba, uint32_t& w, uint32_t& h) {
  std::vector<uint8_t> d;
  if (!readFile(path, d) || d.size() < 16 || d[0] != 'P' || d[1] != '6') return false;
  size_t pos = 2;
  auto num = [&](uint32_t& v) {
    while (pos < d.size() && (std::isspace(d[pos]) || d[pos] == '#')) {
      if (d[pos] == '#') while (pos < d.size() && d[pos] != '\n') ++pos;
      else ++pos;
    }
    v = 0;
    while (pos < d.size() && std::isdigit(d[pos])) v = v * 10 + (d[pos++] - '0');
  };
  uint32_t mx = 0;
  num(w); num(h); num(mx);
  ++pos;
  if (mx != 255 || d.size() < pos + size_t(w) * h * 3) return false;
  rgba.resize(size_t(w) * h * 4);
  for (size_t i = 0; i < size_t(w) * h; ++i) {
    rgba[i * 4] = d[pos + i * 3]; rgba[i * 4 + 1] = d[pos + i * 3 + 1]; rgba[i * 4 + 2] = d[pos + i * 3 + 2];
    rgba[i * 4 + 3] = 255;
  }
  return true;
}

// ---- the evaluator shared by --nr-eval and --nr-serve ------------------------------
struct Runner {
  uint32_t W = 0, H = 0;
  bool f16 = false;
  Tex color, depth, mvec;
  std::vector<Tex> passOut;
  std::vector<Feature> feats;
  Buf12 up, rb;
  bool needReset = true;
  uint64_t evals = 0;
  double lastGpuMs = 0;

  bool size(uint32_t w, uint32_t h, bool half) {
    if (w == W && h == H && half == f16) return true;
    for (auto& f : feats) releaseFeature(f);
    feats.clear();
    const DXGI_FORMAT cf = half ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    const uint32_t bpp = half ? 8 : 4;
    passOut.assign(5, Tex{});
    bool good = makeTex(color, cf, bpp, w, h, false) && makeTex(depth, DXGI_FORMAT_R32_FLOAT, 4, w, h, false) &&
                makeTex(mvec, DXGI_FORMAT_R32G32_FLOAT, 8, w, h, false);
    for (auto& t : passOut) good = good && makeTex(t, cf, bpp, w, h, true);
    const size_t pitchMax = ((size_t(w) * 8 + 255) & ~size_t(255));
    if (good && (!up.r || up.size < pitchMax * h * 3)) {
      if (up.r) up.r->Release(), up = {};
      if (rb.r) rb.r->Release(), rb = {};
      good = makeBuf12(up, pitchMax * h * 3, true) && makeBuf12(rb, pitchMax * h, false);
    }
    if (!good) { W = H = 0; return false; }
    W = w; H = h; f16 = half;
    needReset = true;
    return true;
  }
  bool features(const Opts& o, const nx::NxSettings& s) {
    const uint32_t passes = std::clamp(s.passes, 1u, 5u);
    if (feats.size() == passes && feats[0].style == s.style && feats[0].preset == s.preset) return true;
    for (auto& f : feats) releaseFeature(f);
    feats.assign(passes, Feature{});
    for (auto& f : feats)
      if (!createFeature(f, o, W, H, s)) {
        for (auto& g : feats) releaseFeature(g);
        feats.clear();
        return false;
      }
    needReset = true;
    return true;
  }
  // Pixels in (tightly packed rows), answer out. Returns the NGX result (Success = 1).
  NVSDK_NGX_Result run(const Opts& o, const nx::NxSettings& s, const uint8_t* colorPx, const float* depthPx,
                       bool depthInverted, const float* mvecPx, float mvx, float mvy, bool reset, uint8_t* answer,
                       uint32_t* gpuUs) {
    ID3D12GraphicsCommandList* l = open();
    const size_t pitchMax = (size_t(W) * 8 + 255) & ~size_t(255);
    upTex(l, up, 0, colorPx, color);
    if (depthPx) upTex(l, up, pitchMax * H, reinterpret_cast<const uint8_t*>(depthPx), depth);
    if (mvecPx) upTex(l, up, pitchMax * H * 2, reinterpret_cast<const uint8_t*>(mvecPx), mvec);
    l->EndQuery(D.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    NVSDK_NGX_Result r = NVSDK_NGX_Result_Success;
    Tex* src = &color;
    Tex* last = &color;
    for (size_t k = 0; k < feats.size(); ++k) {
      r = recordEval(l, feats[k], o, s, *src, depthPx ? &depth : nullptr, depthInverted, mvecPx ? &mvec : nullptr,
                     mvx, mvy, passOut[k], reset || needReset);
      ++evals;
      last = &passOut[k];
      src = &passOut[k];
      if (!ok(r)) break;
    }
    l->EndQuery(D.qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
    if (!D.qrb) {
      Buf12 q;
      makeBuf12(q, 16, false);
      D.qrb = q.r;
    }
    l->ResolveQueryData(D.qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, D.qrb, 0);
    downTex(l, *last, rb);
    if (!closeAndWait()) return NVSDK_NGX_Result_Fail;
    UINT64* ts = nullptr;
    D3D12_RANGE rr{0, 16};
    if (SUCCEEDED(D.qrb->Map(0, &rr, reinterpret_cast<void**>(&ts))) && ts) {
      lastGpuMs = double(ts[1] - ts[0]) * 1000.0 / double(D.tsFreq);
      D3D12_RANGE none{0, 0};
      D.qrb->Unmap(0, &none);
    }
    if (gpuUs) *gpuUs = unsigned(lastGpuMs * 1000.0);
    if (ok(r)) {
      readRows(rb, *last, answer);
      needReset = false;
    }
    return r;
  }
};

// ---- --nr-probe / --nr-eval --------------------------------------------------
int probe(const Opts& o) {
  Caps c = caps();
  Feature f;
  bool good = createFeature(f, o, o.W, o.H, o.s);
  releaseFeature(f);
  std::printf("RESULT probe available=%d created=%d\n", c.nrAvail, good ? 1 : 0);
  return good ? 0 : 6;
}

int evalFiles(const Opts& o) {
  caps();
  if (o.inputs.empty()) { std::printf("RESULT no input frames\n"); return 2; }
  std::vector<uint8_t> first;
  uint32_t W = 0, H = 0;
  if (!readPpm(o.inputs[0], first, W, H)) { std::printf("RESULT cannot read %s\n", o.inputs[0].c_str()); return 2; }
  const bool half = o.colorFormat == "f16";
  Runner run;
  if (!run.size(W, H, half) || !run.features(o, o.s)) return 6;
  std::vector<float> dep, mv;
  if (!o.depthFile.empty()) {
    std::vector<uint8_t> b;
    if (readFile(o.depthFile, b) && b.size() == size_t(W) * H * 4) {
      dep.resize(size_t(W) * H);
      std::memcpy(dep.data(), b.data(), b.size());
    } else std::printf("note: depth file size mismatch, ignored\n");
  }
  if (!o.mvecFile.empty()) {
    std::vector<uint8_t> b;
    if (readFile(o.mvecFile, b) && b.size() == size_t(W) * H * 8) {
      mv.resize(size_t(W) * H * 2);
      std::memcpy(mv.data(), b.data(), b.size());
    } else std::printf("note: mvec file size mismatch, ignored\n");
  }
  const size_t px = size_t(W) * H, bpp = half ? 8 : 4;
  std::vector<uint8_t> in(px * bpp), outPx(px * bpp);
  LARGE_INTEGER fq;
  QueryPerformanceFrequency(&fq);
  double sumGpu = 0, sumCpu = 0;
  int n = 0, good = 0;
  for (int rep = 0; rep < o.repeat; ++rep)
    for (size_t fi = 0; fi < o.inputs.size(); ++fi) {
      std::vector<uint8_t> rgba;
      uint32_t w2 = 0, h2 = 0;
      if (fi == 0) rgba = first, w2 = W, h2 = H;
      else if (!readPpm(o.inputs[fi], rgba, w2, h2) || w2 != W || h2 != H) { std::printf("skip %s\n", o.inputs[fi].c_str()); continue; }
      if (half) {
        auto* hp = reinterpret_cast<uint16_t*>(in.data());
        for (size_t i = 0; i < px * 4; ++i) hp[i] = toHalf((i & 3) == 3 ? 1.f : srgbToLinear(rgba[i] / 255.f));
      } else {
        std::memcpy(in.data(), rgba.data(), px * 4);
      }
      LARGE_INTEGER t0, t1;
      QueryPerformanceCounter(&t0);
      uint32_t gpuUs = 0;
      NVSDK_NGX_Result r = run.run(o, o.s, in.data(), dep.empty() ? nullptr : dep.data(), true,
                                   mv.empty() ? nullptr : mv.data(), o.mvecScale, o.mvecScale, fi == 0 && rep == 0,
                                   outPx.data(), &gpuUs);
      QueryPerformanceCounter(&t1);
      const double cpuMs = double(t1.QuadPart - t0.QuadPart) * 1000.0 / double(fq.QuadPart);
      std::vector<uint8_t> o8(px * 4);
      if (half) {
        auto* hp = reinterpret_cast<const uint16_t*>(outPx.data());
        for (size_t i = 0; i < px * 4; ++i)
          o8[i] = uint8_t(std::lround(((i & 3) == 3 ? 1.f : linearToSrgb(fromHalf(hp[i]))) * 255.f));
      } else {
        o8 = outPx;
      }
      double diff = 0;
      for (size_t i = 0; i < px * 4; i += 4)
        for (int c = 0; c < 3; ++c) diff += std::abs(int(o8[i + c]) - int(rgba[i + c]));
      std::printf("RESULT eval[%d] %s = 0x%x %s gpu=%.3f ms cpu=%.3f ms mean_abs_diff=%.2f\n", n, o.inputs[fi].c_str(),
                  unsigned(r), resName(r), gpuUs / 1000.0, cpuMs, diff / (px * 3));
      if (ok(r)) {
        ++good;
        if (n > 0) sumGpu += gpuUs / 1000.0, sumCpu += cpuMs;
      }
      char name[64];
      std::snprintf(name, sizeof name, "\\nr_%03zu.ppm", fi);
      if (rep == o.repeat - 1) writePpm(o.outDir + name, o8, W, H);
      ++n;
    }
  std::printf("RESULT summary evaluated=%d/%d gpu_mean=%.3f ms cpu_mean=%.3f ms (%ux%u, %s, passes %u)\n", good, n,
              n > 1 ? sumGpu / (n - 1) : 0.0, n > 1 ? sumCpu / (n - 1) : 0.0, W, H, half ? "f16" : "unorm",
              unsigned(run.feats.size()));
  for (auto& f : run.feats) releaseFeature(f);
  return good == n ? 0 : 7;
}

// ---- --nr-serve: the helper end of nx_protocol.h ----------------------------
int serve(const Opts& o) {
  using namespace refrakt::nx;
  const std::string base = o.serveDir;
  HANDLE sf = openPath(base + "\\nr.shm", GENERIC_READ | GENERIC_WRITE);
  if (sf == INVALID_HANDLE_VALUE) { std::printf("nr-serve: cannot open %s\\nr.shm\n", base.c_str()); return 30; }
  HANDLE map = CreateFileMappingA(sf, nullptr, PAGE_READWRITE, DWORD(uint64_t(kFileBytes) >> 32), DWORD(kFileBytes), nullptr);
  auto* mem = map ? static_cast<uint8_t*>(MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, kFileBytes)) : nullptr;
  if (!mem) { std::printf("nr-serve: cannot map the channel (%lu)\n", GetLastError()); return 31; }
  auto* hd = reinterpret_cast<NxHeader*>(mem);
  // Read and write on both FIFOs: opening never blocks, writes never fail for lack of a reader.
  HANDLE req = openPath(base + "\\nr.req", GENERIC_READ | GENERIC_WRITE);
  HANDLE done = openPath(base + "\\nr.done", GENERIC_READ | GENERIC_WRITE);
  if (req == INVALID_HANDLE_VALUE || done == INVALID_HANDLE_VALUE) { std::printf("nr-serve: cannot open the FIFOs\n"); return 32; }
  auto send = [&](NxMsg m) { DWORD n = 0; WriteFile(done, &m, sizeof m, &n, nullptr); };
  auto status = [&](const char* fmt, auto... a) {
    char b[256];
    std::snprintf(b, sizeof b, fmt, a...);
    std::memcpy(hd->status, b, sizeof b);
    std::printf("nr-serve: %s\n", b);
  };
  hd->helperPid = int32_t(GetCurrentProcessId());
  Caps c = caps();
  hd->nrAvailable = c.nrAvail > 0 ? 1 : 0;
  hd->lwAvailable = c.lwAvail > 0 ? 1 : 0;
  hd->nrFeatureId = o.feature;
  std::snprintf(hd->gpu, sizeof hd->gpu, "%s", D.gpu.c_str());
  std::snprintf(hd->nrDll, sizeof hd->nrDll, "nvngx_dlssnr.dll");
  for (int i = 0; i < 4; ++i) hd->slotFd[i] = -1;  // D3D12 path: no exported GPU slots yet (docs)
  static volatile LONG quit = 0;
  CreateThread(nullptr, 0, [](LPVOID h) -> DWORD {
    auto* x = static_cast<NxHeader*>(h);
    while (!quit) { InterlockedIncrement(reinterpret_cast<volatile LONG*>(&x->heartbeat)); Sleep(250); }
    return 0;
  }, hd, 0, nullptr);
  if (c.nrAvail <= 0) {
    status("DLSSNR not available (init 0x%x %s): is nvngx_dlssnr.dll next to the helper?", unsigned(c.nrInit),
           resName(unsigned(c.nrInit)));
    MemoryBarrier();
    hd->state = kFailed;
    send(NxMsg{kMsgFailed, 0, 0, unsigned(c.nrInit), 0});
    Sleep(500);
    return 33;
  }
  // Prove the model works before saying ready: create once at a small size.
  {
    Feature f;
    if (!createFeature(f, o, 256, 256, o.s)) {
      status("DLSSNR feature create failed (see the helper log)");
      MemoryBarrier();
      hd->state = kFailed;
      send(NxMsg{kMsgFailed, 0, 0, 0, 0});
      Sleep(500);
      return 34;
    }
    releaseFeature(f);
  }
  status("ready (%s, DLSSNR feature %u, D3D12)", D.gpu.c_str(), o.feature);
  MemoryBarrier();
  hd->state = kReady;
  send(NxMsg{kMsgReady, 0, 0, 0, 0});

  Runner run;
  LARGE_INTEGER fq;
  QueryPerformanceFrequency(&fq);
  auto us = [&](LARGE_INTEGER a, LARGE_INTEGER b) { return unsigned((b.QuadPart - a.QuadPart) * 1000000 / fq.QuadPart); };
  for (;;) {
    NxMsg m{};
    DWORD n = 0;
    if (!ReadFile(req, &m, sizeof m, &n, nullptr) || n != sizeof m) break;
    if (m.type == kMsgQuit) break;
    if (m.type != kMsgRequest) continue;
    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    MemoryBarrier();
    const NxRequest rq = hd->req;
    NxAnswer an{};
    an.seq = m.seq;
    an.frameId = rq.frameId;
    an.result = 0xBAD00005u;  // InvalidParameter until evaluated
    auto reply = [&](uint32_t type) {
      QueryPerformanceCounter(&t1);
      an.cpuUs = us(t0, t1);
      an.evaluations = uint32_t(run.evals);
      hd->ans = an;
      MemoryBarrier();
      send(NxMsg{type, m.seq, rq.frameId, an.result, 0});
    };
    if (rq.seq != m.seq || !rq.width || !rq.height || rq.width > kMaxW || rq.height > kMaxH ||
        (rq.format != kRgba8 && rq.format != kRgba16f)) {
      reply(kMsgFailed);
      continue;
    }
    if (!run.size(rq.width, rq.height, rq.format == kRgba16f)) {
      status("allocation failed at %ux%u", rq.width, rq.height);
      reply(kMsgFailed);
      continue;
    }
    if (!run.features(o, rq.settings)) {
      status("DLSSNR create failed at %ux%u", rq.width, rq.height);
      reply(kMsgFailed);
      continue;
    }
    const bool haveD = rq.flags & kReqDepth, haveM = rq.flags & kReqMvec;
    uint32_t gpuUs = 0;
    NVSDK_NGX_Result r = run.run(o, rq.settings, mem + regionOffset(kRegColor),
                                 haveD ? reinterpret_cast<const float*>(mem + regionOffset(kRegDepth)) : nullptr,
                                 rq.flags & kReqDepthInverted,
                                 haveM ? reinterpret_cast<const float*>(mem + regionOffset(kRegMvec)) : nullptr,
                                 rq.mvecScaleX, rq.mvecScaleY, rq.flags & kReqReset, mem + regionOffset(kRegAnswer),
                                 &gpuUs);
    an.result = unsigned(r);
    an.width = rq.width;
    an.height = rq.height;
    an.gpuUs = gpuUs;
    reply(ok(r) ? kMsgDone : kMsgFailed);
    if (r == NVSDK_NGX_Result_Fail) { status("GPU submit/wait failed (device lost?)"); break; }
  }
  quit = 1;
  status("stopped");
  hd->state = kStopped;
  for (auto& f : run.feats) releaseFeature(f);
  return 0;
}

// Vulkan probe of DLSSNR (experiment; the DLL's Vulkan path does not initialise, docs/ngx-helper.md).
int probeVulkan(const Opts& o) {
  if (!loadVulkan() || !loadCore(o.corePath)) return 3;
  unsigned ni = 0, nd = 0;
  const char** ie = nullptr;
  const char** de = nullptr;
  if (ngx.RequiredExtensions) ngx.RequiredExtensions(&ni, &ie, &nd, &de);
  std::vector<const char*> iexts(ie, ie + ni);
  static std::wstring dataPath = widen(o.outDir);
  NVSDK_NGX_FeatureDiscoveryInfo di{};
  di.SDKVersion = NVSDK_NGX_Version_API;
  di.FeatureID = static_cast<NVSDK_NGX_Feature>(o.feature);
  di.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Application_Id;
  di.Identifier.v.ApplicationId = o.appId;
  di.ApplicationDataPath = dataPath.c_str();
  using InstReqF = NVSDK_NGX_Result(NVSDK_CONV*)(const NVSDK_NGX_FeatureDiscoveryInfo*, uint32_t*, VkExtensionProperties**);
  using DevReqF = NVSDK_NGX_Result(NVSDK_CONV*)(VkInstance, VkPhysicalDevice, const NVSDK_NGX_FeatureDiscoveryInfo*,
                                                uint32_t*, VkExtensionProperties**);
  auto instReq = reinterpret_cast<InstReqF>(GetProcAddress(ngx.mod, "NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements"));
  auto devReq = reinterpret_cast<DevReqF>(GetProcAddress(ngx.mod, "NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements"));
  if (instReq) {
    uint32_t n = 0;
    VkExtensionProperties* e = nullptr;
    NVSDK_NGX_Result rr = instReq(&di, &n, &e);
    std::printf("feature instance ext reqs = 0x%x, %u\n", unsigned(rr), n);
    for (uint32_t i = 0; i < n && e; ++i) {
      std::printf("  inst ext %s\n", e[i].extensionName);
      bool have = false;
      for (auto* x : iexts) have |= std::strcmp(x, e[i].extensionName) == 0;
      if (!have) iexts.push_back(e[i].extensionName);
    }
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledExtensionCount = uint32_t(iexts.size());
  ici.ppEnabledExtensionNames = iexts.data();
  if (vkCreateInstance(&ici, nullptr, &C.inst) != VK_SUCCESS) return 3;
  loadInstanceFns();
  uint32_t np = 0;
  vkEnumeratePhysicalDevices(C.inst, &np, nullptr);
  std::vector<VkPhysicalDevice> pds(np);
  vkEnumeratePhysicalDevices(C.inst, &np, pds.data());
  for (auto pd : pds) {
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(pd, &pp);
    if (pp.vendorID == 0x10DE) { C.phys = pd; break; }
  }
  if (!C.phys) return 3;
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(C.phys, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> avail(ne);
  vkEnumerateDeviceExtensionProperties(C.phys, nullptr, &ne, avail.data());
  std::vector<const char*> dexts;
  for (unsigned i = 0; i < nd; ++i) if (hasExt(avail, de[i])) dexts.push_back(de[i]);
  if (devReq) {
    uint32_t n = 0;
    VkExtensionProperties* e = nullptr;
    NVSDK_NGX_Result rr = devReq(C.inst, C.phys, &di, &n, &e);
    std::printf("feature device ext reqs = 0x%x, %u\n", unsigned(rr), n);
    for (uint32_t i = 0; i < n && e; ++i) {
      bool have = false;
      for (auto* x : dexts) have |= std::strcmp(x, e[i].extensionName) == 0;
      std::printf("  dev ext %s%s%s\n", e[i].extensionName, hasExt(avail, e[i].extensionName) ? "" : " (NOT AVAILABLE)",
                  have ? " (already)" : "");
      if (!have && hasExt(avail, e[i].extensionName)) dexts.push_back(e[i].extensionName);
    }
  }
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  f12.bufferDeviceAddress = VK_TRUE;
  f12.timelineSemaphore = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  f2.pNext = &f12;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(dexts.size());
  dci.ppEnabledExtensionNames = dexts.data();
  if (vkCreateDevice(C.phys, &dci, nullptr, &C.dev) != VK_SUCCESS) return 3;
  vkGetDeviceQueue(C.dev, 0, 0, &C.queue);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  vkCreateCommandPool(C.dev, &pci, nullptr, &C.pool);
  static InitParams ip;
  std::wstring dataW = widen(o.outDir);
  NVSDK_NGX_Result r = ngx.InitExt2(o.appId, dataW.c_str(), C.inst, C.phys, C.dev, gipa, gdpa, NVSDK_NGX_Version_API, &ip);
  std::printf("RESULT vk init = 0x%x %s\n", unsigned(r), resName(r));
  NVSDK_NGX_Parameter* p = nullptr;
  ngx.AllocateParameters(&p);
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set("DLSSNR.Width", o.W);
  p->Set("DLSSNR.Height", o.H);
  p->Set(NVSDK_NGX_Parameter_Width, o.W);
  p->Set(NVSDK_NGX_Parameter_Height, o.H);
  p->Set(NVSDK_NGX_Parameter_OutWidth, o.W);
  p->Set(NVSDK_NGX_Parameter_OutHeight, o.H);
  p->Set(NVSDK_NGX_Parameter_PerfQualityValue, 5u);
  NVSDK_NGX_Handle* h = nullptr;
  VkCommandBuffer cmd = begin();
  r = ngx.CreateFeature1(C.dev, cmd, static_cast<NVSDK_NGX_Feature>(o.feature), p, &h);
  submitWait(cmd);
  std::printf("RESULT vk create(feature %u) = 0x%x %s\n", o.feature, unsigned(r), resName(r));
  return ok(r) ? 0 : 6;
}

// CUDA probe of DLSSNR (experiment: the DLL also exports the NGX CUDA entry points;
// needs a Wine nvcuda.dll, e.g. Proton's nvidia-libs).
int probeCuda(const Opts& o) {
  HMODULE cu = LoadLibraryA("nvcuda.dll");
  if (!cu) { std::printf("RESULT cuda: nvcuda.dll not loadable (%lu)\n", GetLastError()); return 3; }
  auto cuInit = reinterpret_cast<int(WINAPI*)(unsigned)>(GetProcAddress(cu, "cuInit"));
  auto cuDeviceGet = reinterpret_cast<int(WINAPI*)(int*, int)>(GetProcAddress(cu, "cuDeviceGet"));
  auto cuCtxCreate = reinterpret_cast<int(WINAPI*)(void**, unsigned, int)>(GetProcAddress(cu, "cuCtxCreate_v2"));
  if (!cuInit || !cuDeviceGet || !cuCtxCreate) { std::printf("RESULT cuda: entry points missing\n"); return 3; }
  int dev = 0;
  void* ctx = nullptr;
  int e1 = cuInit(0), e2 = cuDeviceGet(&dev, 0), e3 = cuCtxCreate(&ctx, 0, dev);
  std::printf("RESULT cuda: cuInit=%d cuDeviceGet=%d cuCtxCreate=%d\n", e1, e2, e3);
  if (e3) return 3;
  if (!loadCore(o.corePath)) return 3;
  using InitF = NVSDK_NGX_Result(NVSDK_CONV*)(unsigned long long, const wchar_t*, NVSDK_NGX_Version, const NVSDK_NGX_Parameter*);
  using ParF = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Parameter**);
  using CreateF = NVSDK_NGX_Result(NVSDK_CONV*)(NVSDK_NGX_Feature, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
  auto init = reinterpret_cast<InitF>(GetProcAddress(ngx.mod, "NVSDK_NGX_CUDA_Init_Ext"));
  auto caps = reinterpret_cast<ParF>(GetProcAddress(ngx.mod, "NVSDK_NGX_CUDA_GetCapabilityParameters"));
  auto alloc = reinterpret_cast<ParF>(GetProcAddress(ngx.mod, "NVSDK_NGX_CUDA_AllocateParameters"));
  auto create = reinterpret_cast<CreateF>(GetProcAddress(ngx.mod, "NVSDK_NGX_CUDA_CreateFeature"));
  if (!init || !alloc || !create) { std::printf("RESULT cuda: core lacks CUDA entry points\n"); return 3; }
  static InitParams ip;
  std::wstring dataW = widen(o.outDir);
  NVSDK_NGX_Result r = init(o.appId, dataW.c_str(), NVSDK_NGX_Version_API, &ip);
  std::printf("RESULT cuda init = 0x%x %s\n", unsigned(r), resName(r));
  NVSDK_NGX_Parameter* c = nullptr;
  if (caps && ok(caps(&c)) && c) {
    int av = -1;
    c->Get("DLSSNR.Available", &av);
    std::printf("caps(cuda): DLSSNR.Available=%d\n", av);
  }
  NVSDK_NGX_Parameter* p = nullptr;
  alloc(&p);
  p->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
  p->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
  p->Set("DLSSNR.Width", o.W);
  p->Set("DLSSNR.Height", o.H);
  p->Set(NVSDK_NGX_Parameter_Width, o.W);
  p->Set(NVSDK_NGX_Parameter_Height, o.H);
  p->Set(NVSDK_NGX_Parameter_OutWidth, o.W);
  p->Set(NVSDK_NGX_Parameter_OutHeight, o.H);
  for (auto& kv : o.createSets) setParam(p, kv.first, kv.second);
  NVSDK_NGX_Handle* h = nullptr;
  r = create(static_cast<NVSDK_NGX_Feature>(o.feature), p, &h);
  std::printf("RESULT cuda create(feature %u) = 0x%x %s\n", o.feature, unsigned(r), resName(r));
  return ok(r) ? 0 : 6;
}

int runNr(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    auto kv = [&](std::vector<std::pair<std::string, std::string>>& v) {
      std::string s = next();
      size_t e = s.find('=');
      if (e != std::string::npos) v.push_back({s.substr(0, e), s.substr(e + 1)});
    };
    if (a == "--nr-probe") o.mode = "probe";
    else if (a == "--nr-vkprobe") o.mode = "vkprobe";
    else if (a == "--nr-cudaprobe") o.mode = "cudaprobe";
    else if (a == "--nr-eval") o.mode = "eval";
    else if (a == "--nr-serve") { o.mode = "serve"; o.serveDir = next(); }
    else if (a == "--size") std::sscanf(next().c_str(), "%ux%u", &o.W, &o.H);
    else if (a == "--out") o.outDir = next();
    else if (a == "--core") o.corePath = next();
    else if (a == "--appid") o.appId = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--feature") o.feature = unsigned(std::atoi(next().c_str()));
    else if (a == "--style") o.s.style = unsigned(std::atoi(next().c_str()));
    else if (a == "--preset") o.s.preset = unsigned(std::atoi(next().c_str()));
    else if (a == "--automask") o.s.useAutoMask = unsigned(std::atoi(next().c_str()));
    else if (a == "--passes") o.s.passes = unsigned(std::atoi(next().c_str()));
    else if (a == "--intensity") o.s.intensity = std::strtof(next().c_str(), nullptr);
    else if (a == "--tone") o.s.tone = std::strtof(next().c_str(), nullptr);
    else if (a == "--structure") o.s.structure = std::strtof(next().c_str(), nullptr);
    else if (a == "--skin") o.s.skin = std::strtof(next().c_str(), nullptr);
    else if (a == "--color-format") o.colorFormat = next();
    else if (a == "--depth") o.depthFile = next();
    else if (a == "--mvec") o.mvecFile = next();
    else if (a == "--mvec-scale") o.mvecScale = std::strtof(next().c_str(), nullptr);
    else if (a == "--repeat") o.repeat = std::max(1, std::atoi(next().c_str()));
    else if (a == "--set") kv(o.evalSets);
    else if (a == "--cset") kv(o.createSets);
    else if (a == "--trace-init") o.traceInit = true;
    else if (a == "--engine") o.engine = std::atoi(next().c_str());
    else if (a == "--project-id") o.projectId = next();
    else if (a == "--engine-version") o.engineVersion = next();
    else if (a.rfind("--", 0) != 0) o.inputs.push_back(a);
  }
  if (o.mode == "vkprobe") return probeVulkan(o);
  if (o.mode == "cudaprobe") return probeCuda(o);
  if (!initD3D12(o)) return 4;
  if (o.mode == "probe") return probe(o);
  if (o.mode == "eval") return evalFiles(o);
  if (o.mode == "serve") return serve(o);
  return 2;
}

}  // namespace nr

// NGX calls want a big stack under Wine (the dlss_dlaa experience: Init_Ext2
// overflowed Wine's default); run everything on a 64 MiB thread.
struct MainArgs { int argc; char** argv; int rc; bool nr; };

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  MainArgs a{argc, argv, 0, false};
  for (int i = 1; i < argc; ++i) a.nr |= std::strncmp(argv[i], "--nr-", 5) == 0;
  HANDLE t = CreateThread(nullptr, 64u << 20, [](LPVOID p) -> DWORD {
    auto* m = static_cast<MainArgs*>(p);
    m->rc = m->nr ? nr::runNr(m->argc, m->argv) : refrakt_lw_main(m->argc, m->argv);
    return 0;
  }, &a, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  if (!t) return a.nr ? nr::runNr(argc, argv) : refrakt_lw_main(argc, argv);
  WaitForSingleObject(t, INFINITE);
  return a.rc;
}

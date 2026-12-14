// SPDX-License-Identifier: MIT-0
// Unit tests for refraktd pure logic (no GPU, no ORT).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_api.h"
#include "depth_math.h"
#include "depthd_proto.h"
#include "hello_check.h"
#include "model_registry.h"

using namespace refrakt::depthd;

static int g_fail = 0;
#define CHECK(c)                                                  \
  do {                                                            \
    if (!(c)) {                                                   \
      fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                   \
    }                                                             \
  } while (0)

int main() {
  // half round trip
  for (float f : {0.f, 1.f, 0.5f, 0.25f, 0.333f, 65504.f, -2.f, 1e-5f, 6.1e-5f}) {
    float r = halfToFloat(floatToHalf(f));
    CHECK(std::fabs(r - f) <= std::fabs(f) * 1e-3f + 1e-7f);
  }
  CHECK(floatToHalf(1.f) == 0x3c00);
  CHECK(floatToHalf(0.5f) == 0x3800);
  CHECK(floatToHalf(1e6f) == 0x7c00);
  CHECK(std::isnan(halfToFloat(floatToHalf(NAN))));
  for (uint32_t h = 0; h < 0x7c00; ++h) CHECK(floatToHalf(halfToFloat(uint16_t(h))) == h);

  // key order for GPU min/max
  float vals[] = {-3.f, -0.5f, 0.f, 0.1f, 2.f, 100.f};
  for (int i = 0; i + 1 < 6; ++i) CHECK(cu::floatToKey(vals[i]) < cu::floatToKey(vals[i + 1]));
  for (float v : vals) CHECK(cu::keyToFloat(cu::floatToKey(v)) == v);

  // normalisation
  uint8_t px[2 * 4] = {255, 0, 0, 255, 0, 255, 0, 255};
  float nchw[6];
  rgba8ToNchw(px, 2, 1, nchw);
  CHECK(std::fabs(nchw[0] - (1.f - 0.485f) / 0.229f) < 1e-5f);
  CHECK(std::fabs(nchw[1] - (0.f - 0.485f) / 0.229f) < 1e-5f);
  CHECK(std::fabs(nchw[3] - (1.f - 0.456f) / 0.224f) < 1e-5f);

  // resize: uniform stays uniform, 2x box average
  std::vector<uint8_t> src(4 * 4 * 4, 0);
  for (size_t i = 0; i < 16; ++i) src[i * 4] = uint8_t(i % 2 ? 200 : 100);
  auto dst = resizeRgba8(src.data(), 4, 4, 2, 2);
  CHECK(dst.size() == 16);
  CHECK(dst[0] == 150);

  // robust range ignores outliers
  std::vector<float> d(10000);
  for (size_t i = 0; i < d.size(); ++i) d[i] = float(i) / 10000.f;
  d[0] = -1000.f;
  d[1] = 1000.f;
  float lo, hi;
  robustRange(d.data(), d.size(), lo, hi);
  CHECK(lo > -100.f && hi < 100.f);
  std::vector<uint16_t> o(d.size());
  normalizeToHalf(d.data(), d.size(), 0.f, 1.f, o.data());
  CHECK(halfToFloat(o[0]) == 0.f && halfToFloat(o[1]) == 1.f);

  RangeTracker rt;
  rt.update(0.f, 10.f);
  CHECK(rt.lo == 0.f && rt.hi == 10.f);
  rt.update(4.f, 14.f);
  CHECK(rt.lo == 1.f && rt.hi == 11.f);
  CHECK(sceneFarRatio(1.f, 11.f) == 11.f);      // interior-like: lo clearly above 0
  CHECK(sceneFarRatio(0.f, 11.f) == 0.f);       // far content
  CHECK(sceneFarRatio(0.01f, 11.f) == 0.f);     // lo ~0 (< 0.2 % of hi)
  CHECK(sceneFarRatio(-1.f, 11.f) == 0.f);
  CHECK(sceneFarRatio(1.f, 0.f) == 0.f);

  CHECK(roundToMultiple(294, 14) == 294);
  CHECK(roundToMultiple(291, 14) == 294);
  CHECK(roundToMultiple(3, 14) == 14);

  // model shape from ONNX dims
  {
    int64_t fixedDims[4] = {1, 3, 294, 518}, dyn[4] = {-1, 3, -1, -1};
    ModelShape fs = shapeFromDims(fixedDims, 4), ds = shapeFromDims(dyn, 4);
    CHECK(fs.fixed() && fs.w == 518 && fs.h == 294);
    CHECK(!ds.fixed());
    CHECK(!shapeFromDims(fixedDims, 3).fixed());
    uint32_t mw, mh;
    modelSizeFor(fs, 1036, 588, mw, mh);
    CHECK(mw == 518 && mh == 294);
    modelSizeFor(ds, 1036, 588, mw, mh);
    CHECK(mw == 1036 && mh == 588);
    float plane[4] = {0.f, 1.f, 2.f, 3.f}, up[16], same[4];
    resizeFloat(plane, 2, 2, up, 4, 4);
    CHECK(up[0] == 0.f && up[15] == 3.f && up[5] > 0.f && up[5] < 3.f);
    resizeFloat(plane, 2, 2, same, 2, 2);
    CHECK(memcmp(plane, same, sizeof same) == 0);
  }

  // registry
  CHECK(findModel("da2-small") && findModel("moge2-vits-normal") && findModel("da3-small"));
  CHECK(findModel("da3") == findModel("da3-small") && !findModel("nope"));
  CHECK(findModel("refrakt-depth-tf2-v0") && findModel("tf2") == findModel("refrakt-depth-tf2-v0"));
  CHECK(findModel("refrakt-depth-best") && findModel("refrakt-depth-fast") &&
        findModel("refrakt-depth-best") != findModel("refrakt-depth-fast"));

  // protocol
  rdp_frame f{};
  rdp_init_header(&f.h, RDP_FRAME, sizeof f);
  CHECK(rdp_check(&f, sizeof f) == RDP_FRAME);
  CHECK(rdp_check(&f, sizeof f - 1) == 0);
  f.h.magic = 0;
  CHECK(rdp_check(&f, sizeof f) == 0);
  uint64_t in[RDP_MAX_SLOTS], out[RDP_MAX_SLOTS];
  uint64_t total = rdp_layout(518, 294, 2, in, out);
  CHECK(in[0] == 0 && in[1] >= 518u * 294 * 4 && out[0] >= in[1] + 518u * 294 * 4);
  CHECK(out[1] + 518u * 294 * 2 <= total && total % 4096 == 0);
  CHECK(in[1] % 256 == 0 && out[0] % 256 == 0 && out[1] % 256 == 0);

  // HELLO validation (no fd: layout only)
  {
    rdp_hello h{};
    h.width = 518, h.height = 294, h.slots = 2, h.transport = RDP_TRANSPORT_VK_OPAQUE_FD;
    h.mem_size = rdp_layout(h.width, h.height, h.slots, h.in_offset, h.out_offset);
    std::string why;
    CHECK(validateHello(h, -1, why));
    rdp_hello b = h;
    b.out_offset[1] = b.mem_size - 8;
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.in_offset[0] = ~0ull - 100;  // offset + size would wrap
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.in_offset[1] += 2;
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.out_offset[0] = b.in_offset[0];
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.width = 5000;
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.slots = 0;
    CHECK(!validateHello(b, -1, why));
    b = h;
    b.mem_size = 0;
    CHECK(!validateHello(b, -1, why));
    // odd sizes (fixed-size models take any frame size)
    b = h;
    b.width = 1931, b.height = 1087, b.slots = 3;
    b.mem_size = rdp_layout(b.width, b.height, b.slots, b.in_offset, b.out_offset);
    CHECK(validateHello(b, -1, why));
  }

  // Fault injection (REFRAKT_DEPTH_FAULT=sticky@N, no GPU): stub entry points,
  // calls pass through until frame N, then every wrapped call fails with a
  // sticky error (as after an Xid 31) while frees still reach the driver.
  {
    static int realSyncs = 0, realFrees = 0;
    cu::Api api{};
    api.StreamSynchronize = [](cu::CUstream) -> cu::CUresult { ++realSyncs; return 0; };
    api.CtxSynchronize = []() -> cu::CUresult { return 0; };
    api.MemAlloc = [](cu::CUdeviceptr* p, size_t) -> cu::CUresult { *p = 1; return 0; };
    api.MemFree = [](cu::CUdeviceptr) -> cu::CUresult { ++realFrees; return 0; };
    api.MemcpyHtoDAsync = [](cu::CUdeviceptr, const void*, size_t, cu::CUstream) -> cu::CUresult { return 0; };
    api.MemcpyDtoHAsync = [](void*, cu::CUdeviceptr, size_t, cu::CUstream) -> cu::CUresult { return 0; };
    api.LaunchKernel = [](cu::CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                          cu::CUstream, void**, void**) -> cu::CUresult { return 0; };
    api.ImportExternalMemory = [](cu::CUexternalMemory*, const cu::ExternalMemoryHandleDesc*) -> cu::CUresult {
      return 0;
    };
    api.DestroyExternalMemory = [](cu::CUexternalMemory) -> cu::CUresult { return 0; };
    CHECK(!cu::faultInit(api));  // no env: nothing wrapped
    setenv("REFRAKT_DEPTH_FAULT", "sticky@2", 1);
    CHECK(cu::faultInit(api));
    CHECK(api.StreamSynchronize(nullptr) == 0 && realSyncs == 1);
    cu::faultFrame();
    CHECK(api.StreamSynchronize(nullptr) == 0);
    cu::faultFrame();  // frame 2: tripped
    const cu::CUresult r = api.StreamSynchronize(nullptr);
    CHECK(r == 700 && cu::isSticky(r));
    CHECK(realSyncs == 2);
    cu::CUdeviceptr p = 0;
    CHECK(cu::isSticky(api.MemAlloc(&p, 16)) && p == 0);
    CHECK(cu::isSticky(api.MemFree(5)) && realFrees == 1);
    CHECK(cu::isSticky(api.CtxSynchronize()));
    unsetenv("REFRAKT_DEPTH_FAULT");
  }

  if (g_fail) fprintf(stderr, "%d failures\n", g_fail);
  else printf("test_depthd: ok\n");
  return g_fail ? 1 : 0;
}

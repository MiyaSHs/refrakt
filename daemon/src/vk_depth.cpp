// SPDX-License-Identifier: MIT-0
#include "vk_depth.h"

#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

#include <unistd.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

#include "depthd_proto.h"
#include "onnx_lite.h"
#include "vkd_attn.spv.h"
#include "vkd_attn_fma.spv.h"
#include "vkd_gemm.spv.h"
#include "vkd_gemm16.spv.h"
#include "vkd_gemm_cm2.spv.h"
#include "vkd_gemm_fma.spv.h"
#include "vkd_layernorm.spv.h"
#include "vkd_minmax.spv.h"
#include "vkd_norm.spv.h"
#include "vkd_patch.spv.h"
#include "vkd_resize.spv.h"

namespace refrakt::depthd {

namespace {

constexpr uint32_t kPatch = 14;
// GEMM epilogue flags (vkd_gemm.comp)
enum : uint32_t {
  E_BIAS = 1, E_RELU = 2, E_GELU = 4, E_RESF32 = 8, E_RES1 = 16, E_RES2 = 32, E_SHUFFLE = 64, E_HEAD = 128,
  E_OUTF32 = 256
};

uint32_t up(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }

struct GemmPC {
  uint32_t M, N, K, lda, ldb, ldc, outRowOff, reluIn;
  uint32_t IH, IW, Cin, OW, KW, stride, pad, VH;
  uint32_t VW, KS, COUT, GW;
  float b3;
};
static_assert(sizeof(GemmPC) <= 128);

// Host-side weights of the network, fp32, already in GEMM layout [K][N].
struct HostMat {
  uint32_t K = 0, N = 0;  // logical
  std::vector<float> w;   // K * N
  std::vector<float> b;   // N (may be empty)
};

struct Weights {
  uint32_t C = 384, heads = 6, mlp = 1536, layers = 12;
  std::vector<int> outLayers;  // encoder layers feeding the DPT neck
  HostMat patch;               // [3*14*14 -> C]
  std::vector<float> cls, clsPos, posGrid;  // C, C, G*G*C
  uint32_t posG = 0;
  struct Layer {
    std::vector<float> n1w, n1b, n2w, n2b, ls1, ls2;
    HostMat qkv, o, fc1, fc2;
  };
  std::vector<Layer> L;
  std::vector<float> lnw, lnb;
  // neck
  uint32_t rc[4] = {};  // reassemble channels
  HostMat re0, re1, re2, re3p, re3c;  // re0/re1 = projection folded into the ConvTranspose
  uint32_t feat = 64;
  HostMat convs[4];
  struct Fusion {
    bool hasRes1 = false;
    HostMat r1c1, r1c2, r2c1, r2c2, proj;
  } fu[4];
  HostMat h1, h2;
  std::vector<float> h3w;
  float h3b = 0;
};

// Conv weight [Co, Ci, kh, kw] -> GEMM B [(ky*kw + kx)*Ci + ci][co].
HostMat convToGemm(const onnx::Tensor& w, const onnx::Tensor* b) {
  HostMat m;
  const uint32_t co = uint32_t(w.dims[0]), ci = uint32_t(w.dims[1]), kh = uint32_t(w.dims[2]), kw = uint32_t(w.dims[3]);
  m.K = kh * kw * ci;
  m.N = co;
  m.w.resize(size_t(m.K) * m.N);
  for (uint32_t o = 0; o < co; ++o)
    for (uint32_t i = 0; i < ci; ++i)
      for (uint32_t y = 0; y < kh; ++y)
        for (uint32_t x = 0; x < kw; ++x)
          m.w[size_t((y * kw + x) * ci + i) * co + o] = w.f[((size_t(o) * ci + i) * kh + y) * kw + x];
  if (b) m.b = b->f;
  else m.b.assign(co, 0.f);
  return m;
}

// 1x1 projection (Wp [Cm, Ci], bp) followed by ConvTranspose k = stride (Wt [Cm, Co, k, k], bt):
// one GEMM [Ci -> k*k*Co], columns n = (ky*k + kx)*Co + co.
HostMat foldProjConvT(const onnx::Tensor& wp, const onnx::Tensor& bp, const onnx::Tensor& wt, const onnx::Tensor& bt) {
  const uint32_t cm = uint32_t(wp.dims[0]), ci = uint32_t(wp.dims[1]);
  const uint32_t co = uint32_t(wt.dims[1]), k = uint32_t(wt.dims[2]);
  HostMat m;
  m.K = ci;
  m.N = k * k * co;
  m.w.assign(size_t(m.K) * m.N, 0.f);
  m.b.assign(m.N, 0.f);
  for (uint32_t t = 0; t < k * k; ++t)
    for (uint32_t o = 0; o < co; ++o) {
      const uint32_t n = t * co + o;
      double bias = bt.f[o];
      for (uint32_t c = 0; c < cm; ++c) bias += double(bp.f[c]) * wt.f[(size_t(c) * co + o) * k * k + t];
      m.b[n] = float(bias);
      for (uint32_t i = 0; i < ci; ++i) {
        double s = 0;
        for (uint32_t c = 0; c < cm; ++c) s += double(wp.f[size_t(c) * ci + i]) * wt.f[(size_t(c) * co + o) * k * k + t];
        m.w[size_t(i) * m.N + n] = float(s);
      }
    }
  return m;
}

// ONNX Resize, mode cubic (a = -0.75), half_pixel, sizes given: [G, G, C] -> [gh, gw, C].
std::vector<float> cubicResize(const std::vector<float>& src, uint32_t G, uint32_t C, uint32_t gh, uint32_t gw) {
  auto coeffs = [](double t, double a, double w[4]) {
    auto c1 = [&](double x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
    auto c2 = [&](double x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
    w[0] = c2(t + 1);
    w[1] = c1(t);
    w[2] = c1(1 - t);
    w[3] = c2(2 - t);
  };
  auto axis = [&](uint32_t in, uint32_t out, std::vector<int>& idx, std::vector<double>& wt) {
    idx.resize(size_t(out) * 4);
    wt.resize(size_t(out) * 4);
    const double scale = double(out) / in;
    for (uint32_t o = 0; o < out; ++o) {
      double x = (o + 0.5) / scale - 0.5;
      double xi = std::floor(x);
      double w[4];
      coeffs(x - xi, -0.75, w);
      for (int k = 0; k < 4; ++k) {
        idx[o * 4 + k] = std::clamp(int(xi) - 1 + k, 0, int(in) - 1);
        wt[o * 4 + k] = w[k];
      }
    }
  };
  std::vector<int> iy, ix;
  std::vector<double> wy, wx;
  axis(G, gh, iy, wy);
  axis(G, gw, ix, wx);
  std::vector<float> out(size_t(gh) * gw * C);
  for (uint32_t y = 0; y < gh; ++y)
    for (uint32_t x = 0; x < gw; ++x)
      for (uint32_t c = 0; c < C; ++c) {
        double s = 0;
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b)
            s += wy[y * 4 + a] * wx[x * 4 + b] * src[(size_t(iy[y * 4 + a]) * G + ix[x * 4 + b]) * C + c];
        out[(size_t(y) * gw + x) * C + c] = float(s);
      }
  return out;
}

// The official Depth Anything V2 export (depth-anything-v2-small.onnx: DINOv2 "pretrained.*" +
// DPT "depth_head.*" names, fused qkv) mapped onto the Hugging Face names used below.
std::string officialName(const std::string& n) {
  auto rep = [](std::string s, const std::string& a, const std::string& b) {
    if (auto p = s.find(a); p != std::string::npos) s.replace(p, a.size(), b);
    return s;
  };
  std::string s = n;
  if (s.rfind("backbone.", 0) == 0) {
    s = rep(s, "backbone.embeddings.patch_embeddings.projection", "pretrained.patch_embed.proj");
    s = rep(s, "backbone.embeddings.cls_token", "pretrained.cls_token");
    s = rep(s, "backbone.encoder.layer.", "pretrained.blocks.");
    s = rep(s, "backbone.layernorm", "pretrained.norm");
    s = rep(s, "layer_scale1.lambda1", "ls1.gamma");
    s = rep(s, "layer_scale2.lambda1", "ls2.gamma");
    s = rep(s, "attention.o_proj", "attn.proj");
    return s;
  }
  const std::string ra = "neck.reassemble_stage.layers.", cv = "neck.convs.", fu = "neck.fusion_stage.layers.";
  if (s.rfind(ra, 0) == 0) {
    const std::string k(1, s[ra.size()]);
    return (s.find(".projection.") != std::string::npos ? "depth_head.projects." : "depth_head.resize_layers.") + k +
           s.substr(s.rfind('.'));
  }
  if (s.rfind(cv, 0) == 0)
    return "depth_head.scratch.layer" + std::to_string(s[cv.size()] - '0' + 1) + "_rn" + s.substr(cv.size() + 1);
  if (s.rfind(fu, 0) == 0) {
    std::string r = "depth_head.scratch.refinenet" + std::to_string(4 - (s[fu.size()] - '0')) + s.substr(fu.size() + 1);
    r = rep(r, "residual_layer1", "resConfUnit1");
    r = rep(r, "residual_layer2", "resConfUnit2");
    r = rep(r, "convolution", "conv");
    r = rep(r, ".projection", ".out_conv");
    return r;
  }
  if (s.rfind("head.conv1", 0) == 0) return "depth_head.scratch.output_conv1" + s.substr(10);
  if (s.rfind("head.conv2", 0) == 0) return "depth_head.scratch.output_conv2.0" + s.substr(10);
  if (s.rfind("head.conv3", 0) == 0) return "depth_head.scratch.output_conv2.2" + s.substr(10);
  return s;
}

bool loadWeights(const onnx::Model& m, Weights& W, std::string& err) {
  const bool official = m.inits.count("pretrained.patch_embed.proj.weight") != 0;
  auto find = [&](const std::string& n) { return m.find(official ? officialName(n) : n); };
  auto T = [&](const std::string& n) -> const onnx::Tensor* {
    const onnx::Tensor* t = find(n);
    if (!t || t->f.empty()) err = "weight not found: " + n;
    return t && !t->f.empty() ? t : nullptr;
  };
  // MatMul weight by node-name suffix: second input of the MatMul.
  auto matmul = [&](const std::string& suffix) -> const onnx::Tensor* {
    const onnx::Node* n = m.nodeBySuffix(suffix, "MatMul");
    if (!n || n->in.size() < 2) {
      err = "node not found: " + suffix;
      return nullptr;
    }
    auto it = m.inits.find(n->in[1]);
    if (it == m.inits.end() || it->second.dims.size() != 2) {
      err = "MatMul weight not found: " + suffix;
      return nullptr;
    }
    return &it->second;
  };
  const std::string bb = "backbone.";
  const onnx::Tensor* pw = T(bb + "embeddings.patch_embeddings.projection.weight");
  const onnx::Tensor* pb = T(bb + "embeddings.patch_embeddings.projection.bias");
  const onnx::Tensor* cls = T(bb + "embeddings.cls_token");
  if (!pw || !pb || !cls) {
    err = "unsupported model layout (expected a refrakt / Hugging Face Depth Anything V2 export): " + err;
    return false;
  }
  W.C = uint32_t(pw->dims[0]);
  if (pw->dims[2] != kPatch || pw->dims[3] != kPatch || pw->dims[1] != 3 || W.C % 64) {
    err = "unsupported patch embedding";
    return false;
  }
  W.heads = W.C / 64;
  W.patch = convToGemm(*pw, pb);
  // convToGemm orders k as (ky,kx,ci); the patch GEMM wants c*P*P + ky*P + kx (im2col order).
  {
    HostMat r = W.patch;
    const uint32_t P = kPatch;
    for (uint32_t c = 0; c < 3; ++c)
      for (uint32_t y = 0; y < P; ++y)
        for (uint32_t x = 0; x < P; ++x)
          for (uint32_t o = 0; o < W.C; ++o)
            r.w[size_t(c * P * P + y * P + x) * W.C + o] = W.patch.w[size_t((y * P + x) * 3 + c) * W.C + o];
    W.patch = std::move(r);
  }
  W.cls = cls->f;
  // Position embeddings: cls part [1,1,C] + patch grid [1,G*G,C] (refrakt export), or one
  // [1,1+G*G,C] tensor.
  {
    const onnx::Node* rs = m.nodeBySuffix("backbone/embeddings/Reshape", "Reshape");
    const onnx::Node* cc = m.nodeBySuffix("backbone/embeddings/Concat_3", "Concat");
    const onnx::Tensor* grid = nullptr;
    const onnx::Tensor* cpos = nullptr;
    if (rs && cc) {
      auto a = m.inits.find(rs->in[0]);
      auto b = m.inits.find(cc->in[0]);
      if (a != m.inits.end()) grid = &a->second;
      if (b != m.inits.end()) cpos = &b->second;
    }
    if (official) {
      // [1, C, G, G] grid feeding /Resize, cls position = first input of /Concat_6
      const onnx::Node* rz = m.nodeBySuffix("/Resize", "Resize");
      const onnx::Node* c6 = m.nodeBySuffix("/Concat_6", "Concat");
      auto a = rz ? m.inits.find(rz->in[0]) : m.inits.end();
      auto b = c6 ? m.inits.find(c6->in[0]) : m.inits.end();
      if (a != m.inits.end() && b != m.inits.end() && a->second.dims.size() == 4 && a->second.dims[1] == W.C &&
          a->second.dims[2] == a->second.dims[3]) {
        const uint32_t G = uint32_t(a->second.dims[2]);
        W.posG = G;
        W.posGrid.resize(size_t(G) * G * W.C);
        for (uint32_t c = 0; c < W.C; ++c)
          for (uint32_t i = 0; i < G * G; ++i) W.posGrid[size_t(i) * W.C + c] = a->second.f[size_t(c) * G * G + i];
        W.clsPos = b->second.f;
      }
    } else if (grid && cpos) {
      W.clsPos = cpos->f;
      const size_t n = grid->numel() / W.C;
      W.posG = uint32_t(std::lround(std::sqrt(double(n))));
      W.posGrid = grid->f;
    } else if (const onnx::Tensor* pe = find(bb + "embeddings.position_embeddings")) {
      const size_t n = pe->numel() / W.C - 1;
      W.posG = uint32_t(std::lround(std::sqrt(double(n))));
      W.clsPos.assign(pe->f.begin(), pe->f.begin() + W.C);
      W.posGrid.assign(pe->f.begin() + W.C, pe->f.end());
    }
    if (W.posG * W.posG * W.C != W.posGrid.size() || W.clsPos.size() != W.C) {
      err = "position embeddings not found";
      return false;
    }
  }
  // Encoder layers.
  W.layers = 0;
  while (find(bb + "encoder.layer." + std::to_string(W.layers) + ".norm1.weight")) ++W.layers;
  if (!W.layers) {
    err = "no encoder layers";
    return false;
  }
  W.L.resize(W.layers);
  for (uint32_t i = 0; i < W.layers; ++i) {
    const std::string p = bb + "encoder.layer." + std::to_string(i) + ".";
    const std::string np = "encoder/layer." + std::to_string(i) + "/";
    auto& L = W.L[i];
    const onnx::Tensor *n1w = T(p + "norm1.weight"), *n1b = T(p + "norm1.bias"), *n2w = T(p + "norm2.weight"),
                       *n2b = T(p + "norm2.bias"), *ls1 = T(p + "layer_scale1.lambda1"),
                       *ls2 = T(p + "layer_scale2.lambda1"), *ob = T(p + "attention.o_proj.bias"),
                       *f1b = T(p + "mlp.fc1.bias"), *f2b = T(p + "mlp.fc2.bias");
    const uint32_t C = W.C;
    if (official) {
      // fused qkv: columns [q | k | v], heads x 64 inside each (timm layout) = our layout
      const std::string op = "/blocks." + std::to_string(i) + "/";
      const onnx::Tensor *qkvw = matmul(op + "attn/qkv/MatMul"), *qkvb = T(p + "attn.qkv.bias"),
                         *ow = matmul(op + "attn/proj/MatMul"), *f1w = matmul(op + "mlp/fc1/MatMul"),
                         *f2w = matmul(op + "mlp/fc2/MatMul");
      if (!n1w || !n1b || !n2w || !n2b || !ls1 || !ls2 || !ob || !f1b || !f2b || !qkvw || !qkvb || !ow || !f1w ||
          !f2w)
        return false;
      if (qkvw->dims[0] != int64_t(C) || qkvw->dims[1] != int64_t(3 * C)) {
        err = "unexpected qkv shape";
        return false;
      }
      L.n1w = n1w->f, L.n1b = n1b->f, L.n2w = n2w->f, L.n2b = n2b->f, L.ls1 = ls1->f, L.ls2 = ls2->f;
      L.qkv = {C, 3 * C, qkvw->f, qkvb->f};
      L.o = {C, C, ow->f, ob->f};
      W.mlp = uint32_t(f1w->dims[1]);
      L.fc1 = {C, W.mlp, f1w->f, f1b->f};
      L.fc2 = {W.mlp, C, f2w->f, f2b->f};
      continue;
    }
    const onnx::Tensor *qb = T(p + "attention.q_proj.bias"), *kb = T(p + "attention.k_proj.bias"),
                       *vb = T(p + "attention.v_proj.bias");
    const onnx::Tensor *qw = matmul(np + "attention/q_proj/MatMul"), *kw = matmul(np + "attention/k_proj/MatMul"),
                       *vw = matmul(np + "attention/v_proj/MatMul"), *ow = matmul(np + "attention/o_proj/MatMul"),
                       *f1w = matmul(np + "mlp/fc1/MatMul"), *f2w = matmul(np + "mlp/fc2/MatMul");
    if (!n1w || !n1b || !n2w || !n2b || !ls1 || !ls2 || !qb || !kb || !vb || !ob || !f1b || !f2b || !qw || !kw ||
        !vw || !ow || !f1w || !f2w)
      return false;
    L.n1w = n1w->f, L.n1b = n1b->f, L.n2w = n2w->f, L.n2b = n2b->f, L.ls1 = ls1->f, L.ls2 = ls2->f;
    L.qkv.K = C;
    L.qkv.N = 3 * C;
    L.qkv.w.resize(size_t(C) * 3 * C);
    for (uint32_t k = 0; k < C; ++k)
      for (uint32_t n = 0; n < C; ++n) {
        L.qkv.w[size_t(k) * 3 * C + n] = qw->f[size_t(k) * C + n];
        L.qkv.w[size_t(k) * 3 * C + C + n] = kw->f[size_t(k) * C + n];
        L.qkv.w[size_t(k) * 3 * C + 2 * C + n] = vw->f[size_t(k) * C + n];
      }
    L.qkv.b = qb->f;
    L.qkv.b.insert(L.qkv.b.end(), kb->f.begin(), kb->f.end());
    L.qkv.b.insert(L.qkv.b.end(), vb->f.begin(), vb->f.end());
    L.o = {C, C, ow->f, ob->f};
    W.mlp = uint32_t(f1w->dims[1]);
    L.fc1 = {C, W.mlp, f1w->f, f1b->f};
    L.fc2 = {W.mlp, C, f2w->f, f2b->f};
  }
  const onnx::Tensor *lnw = T(bb + "layernorm.weight"), *lnb = T(bb + "layernorm.bias");
  if (!lnw || !lnb) return false;
  W.lnw = lnw->f, W.lnb = lnb->f;
  // Which layers feed the neck: inputs of backbone/layernorm[_k] nodes.
  for (auto& n : m.nodes) {
    if (n.op != "LayerNormalization" || n.name.find("backbone/layernorm") == std::string::npos || n.in.empty())
      continue;
    auto a = n.in[0].find("encoder/layer.");
    if (a == std::string::npos) continue;
    W.outLayers.push_back(atoi(n.in[0].c_str() + a + 14));
  }
  if (official) {
    // The final norm is applied to 4 block outputs (DINOv2 get_intermediate_layers). The exporter
    // shares the normalisation with the next block's norm1, so trace each "pretrained.norm.weight"
    // Mul back to "/blocks.N/Add_1" (= layer N) or "/blocks.N/norm1" (= layer N-1).
    for (auto& n : m.nodes) {
      if (n.op != "Mul" || n.in.size() < 2 || n.in[1] != "pretrained.norm.weight") continue;
      std::string v = n.in[0];
      for (int hop = 0; hop < 4; ++hop) {
        if (auto b = v.find("/blocks."); b != std::string::npos) {
          const int k = atoi(v.c_str() + b + 8);
          W.outLayers.push_back(v.find("/norm1/") != std::string::npos ? k - 1 : k);
          break;
        }
        const onnx::Node* pr = m.producer(v);
        if (!pr || pr->in.empty()) break;
        v = pr->in[0];
      }
    }
  }
  std::sort(W.outLayers.begin(), W.outLayers.end());
  if (W.outLayers.size() != 4) {
    err = "expected 4 backbone outputs for the DPT neck";
    return false;
  }
  // Neck.
  const std::string nk = "neck.";
  auto conv = [&](const std::string& n, bool bias) -> HostMat {
    const onnx::Tensor* w = T(n + ".weight");
    const onnx::Tensor* b = bias ? T(n + ".bias") : nullptr;
    if (!w || (bias && !b)) return {};
    return convToGemm(*w, b);
  };
  {
    const std::string r = nk + "reassemble_stage.layers.";
    const onnx::Tensor *p0w = T(r + "0.projection.weight"), *p0b = T(r + "0.projection.bias"),
                       *t0w = T(r + "0.resize.weight"), *t0b = T(r + "0.resize.bias"),
                       *p1w = T(r + "1.projection.weight"), *p1b = T(r + "1.projection.bias"),
                       *t1w = T(r + "1.resize.weight"), *t1b = T(r + "1.resize.bias");
    if (!p0w || !p0b || !t0w || !t0b || !p1w || !p1b || !t1w || !t1b) return false;
    if (t0w->dims[2] != 4 || t1w->dims[2] != 2) {
      err = "unexpected reassemble factors";
      return false;
    }
    W.re0 = foldProjConvT(*p0w, *p0b, *t0w, *t0b);
    W.re1 = foldProjConvT(*p1w, *p1b, *t1w, *t1b);
    W.rc[0] = uint32_t(t0w->dims[1]);
    W.rc[1] = uint32_t(t1w->dims[1]);
    W.re2 = conv(r + "2.projection", true);
    W.re3p = conv(r + "3.projection", true);
    W.re3c = conv(r + "3.resize", true);
    W.rc[2] = W.re2.N;
    W.rc[3] = W.re3c.N;
    if (W.re2.w.empty() || W.re3p.w.empty() || W.re3c.w.empty()) return false;
  }
  for (int i = 0; i < 4; ++i) {
    W.convs[i] = conv(nk + "convs." + std::to_string(i), false);
    if (W.convs[i].w.empty()) return false;
  }
  W.feat = W.convs[0].N;
  for (int i = 0; i < 4; ++i) {
    const std::string f = nk + "fusion_stage.layers." + std::to_string(i) + ".";
    auto& F = W.fu[i];
    F.hasRes1 = find(f +"residual_layer1.convolution1.weight") != nullptr;
    if (F.hasRes1) {
      F.r1c1 = conv(f + "residual_layer1.convolution1", true);
      F.r1c2 = conv(f + "residual_layer1.convolution2", true);
    }
    F.r2c1 = conv(f + "residual_layer2.convolution1", true);
    F.r2c2 = conv(f + "residual_layer2.convolution2", true);
    F.proj = conv(f + "projection", true);
    if (F.r2c1.w.empty() || F.r2c2.w.empty() || F.proj.w.empty() || (F.hasRes1 && F.r1c2.w.empty())) return false;
    if ((i == 0) == F.hasRes1) {
      err = "unexpected fusion layout";
      return false;
    }
  }
  W.h1 = conv("head.conv1", true);
  W.h2 = conv("head.conv2", true);
  HostMat h3 = conv("head.conv3", true);
  if (W.h1.w.empty() || W.h2.w.empty() || h3.w.empty() || h3.N != 1 || h3.K != W.h2.N || W.h2.N % 4) {
    if (err.empty()) err = "unexpected head layout";
    return false;
  }
  W.h3w = h3.w;
  W.h3b = h3.b[0];
  err.clear();
  return true;
}

#define VKCHECK(x, what)                                                   \
  do {                                                                     \
    VkResult r_ = (x);                                                     \
    if (r_ != VK_SUCCESS) {                                                \
      err = std::string(what) + " failed (VkResult " + std::to_string(int(r_)) + ")"; \
      return false;                                                        \
    }                                                                      \
  } while (0)

}  // namespace

struct VRange {
  VkDeviceSize off = 0, size = 0;
};
struct VBind {
  VkBuffer b = VK_NULL_HANDLE;
  VRange r;
};

// ---------------------------------------------------------------------------------------

struct VkDepth::Impl {
  VkDepthOptions opt;
  Weights W;
  ModelShape shape;
  std::string devName, provider = "vulkan";
  uint8_t devUuid[16] = {};

  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfam = 0;
  VkPhysicalDeviceMemoryProperties memProps{};
  VkDeviceSize align = 256;
  float tsPeriod = 1.f;
  bool coop = false, acc16 = false, sub32 = false;

  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkCommandPool cpool = VK_NULL_HANDLE;
  VkCommandBuffer cmdIn = VK_NULL_HANDLE, cmdNet = VK_NULL_HANDLE, cmdOut = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkQueryPool qpool = VK_NULL_HANDLE;
  std::map<std::string, VkShaderModule> modules;
  std::map<std::tuple<std::string, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, VkPipeline> pipes;
  bool cm2 = false;  // VK_NV_cooperative_matrix2 (workgroup scope, tensor addressing, per-element ops)
  bool atomicF32 = false;  // VK_EXT_shader_atomic_float: split-K GEMMs
  int splitTarget = 160;   // split-K: aim for about this many workgroups per GEMM (0 = off)
  bool noSched = false;    // REFRAKT_VK_NO_SCHED=1: program order, a barrier after every dispatch
  // REFRAKT_VK_LN_FUSE=1: LayerNorm fused into the qkv / fc1 A loads (GEMM AMODE 4). Off by
  // default: 16 % slower end to end on the RTX 5060 Ti (every column tile recomputes the row
  // stats and the K loop reads fp32), more than the 24 dispatches + barriers it saves.
  bool lnFuse = false;

  struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
  };
  // Device weights: one arena; GPU matrices are fp16 [Kpad][Npad8], biases/vectors fp32.
  Buf wbuf;
  using Range = VRange;
  struct GMat {
    uint32_t K = 0, N = 0, ldb = 0;
    Range w, b;
  };
  std::vector<uint8_t> wHost;  // staged weight bytes (uploaded once)
  struct LayerW {
    Range n1w, n1b, n2w, n2b, ls1, ls2;
    GMat qkv, o, fc1, fc2;
  };
  GMat patch, re0, re1, re2, re3p, re3c, convs[4], h1, h2;
  struct FuW {
    GMat r1c1, r1c2, r2c1, r2c2, proj;
  } fu[4];
  std::vector<LayerW> LW;
  Range lnw, lnb, h3w, onesR;

  // Per-size state.
  uint32_t w = 0, h = 0, mw = 0, mh = 0, gh = 0, gw = 0, T = 0, Mpad = 0;
  Buf act;  // activation arena
  Buf posBuf;
  Buf rb;   // host-visible readback: range state (A.mm copy) + 2 raw depth slots (frame parity)
  VkDeviceSize rawSlot = 0;  // bytes per raw slot in rb (from offset 256)
  uint32_t frameNo = 0;      // frames run since prepare (raw slot = frameNo & 1)
  Buf hostIo;  // host path staging (in + out)
  struct Act {
    Range in, P, X, H, QKV, AO, F, feat[4], R[4], R3a, Lf[4], t1, t2, s, f[4], p, hc1, depth, mm, ws;
  } A;
  struct Op {
    std::string name;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<uint8_t> pc;
    uint32_t gx = 1, gy = 1, gz = 1;
    double flops = 0;
    // activation ranges read / written (barrier scheduling: record())
    std::vector<VRange> rd, wr;
    uint32_t level = 0;
  };
  std::vector<Op> ops;
  std::vector<double> opMs;
  double gpuMs = 0;
  int profileReps = 1;
  VkDescriptorSet normSetHost = VK_NULL_HANDLE;
  std::vector<float> raw;
  float farRatio = 0.f;

  struct Import {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDescriptorSet normSet = VK_NULL_HANDLE;
    uint32_t normW = 0, normH = 0;
  };

  ~Impl() { destroy(); }

  // ---- basics ----
  int memType(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
      if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want) return int(i);
    return -1;
  }
  bool makeBuf(Buf& b, VkDeviceSize size, bool host, std::string& err) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(size, 256);
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VKCHECK(vkCreateBuffer(dev, &bi, nullptr, &b.b), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.b, &req);
    int t = host ? memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                 : memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (t < 0 && host)
      t = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (t < 0) {
      err = "no suitable memory type";
      return false;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = uint32_t(t);
    VKCHECK(vkAllocateMemory(dev, &ai, nullptr, &b.m), "vkAllocateMemory");
    VKCHECK(vkBindBufferMemory(dev, b.b, b.m, 0), "vkBindBufferMemory");
    b.size = bi.size;
    if (host) VKCHECK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    return true;
  }
  void freeBuf(Buf& b) {
    if (!dev) return;
    if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
    if (b.m) vkFreeMemory(dev, b.m, nullptr);
    b = {};
  }

  void destroy() {
    if (dev) {
      vkDeviceWaitIdle(dev);
      freeSized();
      freeBuf(wbuf);
      for (auto& [k, p] : pipes) vkDestroyPipeline(dev, p, nullptr);
      pipes.clear();
      for (auto& [k, m] : modules) vkDestroyShaderModule(dev, m, nullptr);
      modules.clear();
      if (qpool) vkDestroyQueryPool(dev, qpool, nullptr);
      if (fence) vkDestroyFence(dev, fence, nullptr);
      if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
      if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
      if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      vkDestroyDevice(dev, nullptr);
    }
    if (inst) vkDestroyInstance(inst, nullptr);
    dev = VK_NULL_HANDLE;
    inst = VK_NULL_HANDLE;
    qpool = VK_NULL_HANDLE, fence = VK_NULL_HANDLE, cpool = VK_NULL_HANDLE, dpool = VK_NULL_HANDLE;
    pl = VK_NULL_HANDLE, dsl = VK_NULL_HANDLE;
  }
  void freeSized() {
    freeBuf(act);
    freeBuf(posBuf);
    freeBuf(rb);
    freeBuf(hostIo);
    if (dpool) vkResetDescriptorPool(dev, dpool, 0);
    normSetHost = VK_NULL_HANDLE;
    ops.clear();
    w = h = 0;
  }

  // ---- device ----
  bool pickDevice(std::string& err);
  bool createDevice(std::string& err);
  bool createCommon(std::string& err);
  VkPipeline pipeline(const std::string& shader, uint32_t s0 = 0, uint32_t s1 = 0, uint32_t s2 = 0, uint32_t s3 = 0,
                      uint32_t s4 = 1, uint32_t s5 = 128);
  bool uploadWeights(std::string& err);
  bool build(std::string& err);
  bool record(std::string& err);
  bool submitWait(std::initializer_list<VkCommandBuffer> cbs, std::string& err);
  bool runFrame(VkBuffer io, VkDescriptorSet normSet, uint64_t inOff, uint64_t outOff, RangeTracker& rt,
                std::string& err);
  void writeNormSet(VkDescriptorSet set, VkBuffer io);

  // weight arena helpers
  Range putF32(const std::vector<float>& v) {
    Range r;
    r.off = up(uint32_t(wHost.size()), uint32_t(align));
    r.size = v.size() * 4;
    wHost.resize(r.off + r.size);
    memcpy(wHost.data() + r.off, v.data(), r.size);
    return r;
  }
  GMat putMat(const HostMat& m) {
    GMat g;
    g.K = m.K;
    g.N = m.N;
    g.ldb = up(m.N, 8);
    const uint32_t kp = up(m.K, 32);
    std::vector<uint16_t> h(size_t(kp) * g.ldb, 0);
    for (uint32_t k = 0; k < m.K; ++k)
      for (uint32_t n = 0; n < m.N; ++n) h[size_t(k) * g.ldb + n] = floatToHalf(m.w[size_t(k) * m.N + n]);
    g.w.off = up(uint32_t(wHost.size()), uint32_t(align));
    g.w.size = h.size() * 2;
    wHost.resize(g.w.off + g.w.size);
    memcpy(wHost.data() + g.w.off, h.data(), g.w.size);
    std::vector<float> b = m.b;
    b.resize(up(m.N, 8), 0.f);
    g.b = putF32(b);
    return g;
  }

  // op builders
  using Bind = VBind;
  Bind Wt(Range r) { return {wbuf.b, r}; }
  Bind Ab(Range r) { return {act.b, r}; }
  Op& addOp(const std::string& name, VkPipeline p, std::initializer_list<std::pair<uint32_t, Bind>> binds,
            const void* pc, size_t pcSize, uint32_t gx, uint32_t gy, uint32_t gz = 1);
  Range wsA;  // split-K workspace ring (= A.ws once allocated); each split GEMM takes the next piece
  VkDeviceSize wsHead = 0;
  Range wsTake(VkDeviceSize bytes) {
    bytes = (bytes + 255) / 256 * 256;
    if (wsHead + bytes > wsA.size) wsHead = 0;
    Range r{wsA.off + wsHead, bytes};
    wsHead += bytes;
    return r;
  }
  Op& gemm(const std::string& name, uint32_t amode, uint32_t epi, Bind a, uint32_t lda, const GMat& B, Bind out,
           uint32_t ldc, uint32_t M, GemmPC pc, Bind r1 = {}, Bind r2 = {});
};

bool VkDepth::Impl::pickDevice(std::string& err) {
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(inst, &n, devs.data());
  bool anyUuid = false;
  for (int i = 0; i < 16; ++i) anyUuid |= opt.uuid[i] != 0;
  int best = -1, bestScore = -1;
  const char* forced = getenv("REFRAKT_VK_DEVICE");
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
    vkGetPhysicalDeviceProperties2(devs[i], &p2);
    if (p2.properties.apiVersion < VK_API_VERSION_1_3) continue;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(devs[i], &f2);
    if (!f11.storageBuffer16BitAccess || !f12.shaderFloat16) continue;
    int score = 1;
    if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
    else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
    else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
    if (anyUuid && memcmp(idp.deviceUUID, opt.uuid, 16) == 0) score = 100;
    if (forced && *forced && uint32_t(atoi(forced)) == i) score = 1000;
    if (score > bestScore) bestScore = score, best = int(i);
  }
  if (best < 0) {
    err = "no Vulkan 1.3 device with fp16 storage + arithmetic";
    return false;
  }
  if (anyUuid && bestScore < 100) {
    err = "the client's GPU (device UUID) has no usable Vulkan 1.3 device here";
    return false;
  }
  phys = devs[best];
  VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
  vkGetPhysicalDeviceProperties2(phys, &p2);
  devName = p2.properties.deviceName;
  memcpy(devUuid, idp.deviceUUID, 16);
  align = std::max<VkDeviceSize>(p2.properties.limits.minStorageBufferOffsetAlignment, 16);
  tsPeriod = p2.properties.limits.timestampPeriod;
  vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
  return true;
}

bool VkDepth::Impl::createDevice(std::string& err) {
  // Queue: prefer a compute-only family (async compute next to the game's graphics work).
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
  int fam = -1;
  for (uint32_t i = 0; i < nq; ++i)
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
        qf[i].timestampValidBits) {
      fam = int(i);
      break;
    }
  if (fam < 0)
    for (uint32_t i = 0; i < nq; ++i)
      if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        fam = int(i);
        break;
      }
  if (fam < 0) {
    err = "no compute queue";
    return false;
  }
  qfam = uint32_t(fam);
  // Extensions.
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> ex(ne);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, ex.data());
  auto has = [&](const char* n) {
    for (auto& e : ex)
      if (!strcmp(e.extensionName, n)) return true;
    return false;
  };
  std::vector<const char*> exts;
  if (has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME)) exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
  // Cooperative matrix: fp16 x fp16 -> fp32 (and fp16 for acc16) 16x16x16, subgroup scope, 32 lanes.
  VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13};
  vkGetPhysicalDeviceProperties2(phys, &pp);
  VkPhysicalDeviceVulkan13Features q13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) q13.pNext = &qcm;
  VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q13};
  vkGetPhysicalDeviceFeatures2(phys, &qf2);
  sub32 = q13.subgroupSizeControl && q13.computeFullSubgroups && p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32;
  bool cmOk = false, cm16 = false;
  if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && qcm.cooperativeMatrix && sub32) {
    auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t np = 0;
    if (getProps && getProps(phys, &np, nullptr) == VK_SUCCESS && np) {
      std::vector<VkCooperativeMatrixPropertiesKHR> cp(np, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
      getProps(phys, &np, cp.data());
      for (auto& c : cp) {
        if (c.MSize != 16 || c.NSize != 16 || c.KSize != 16 || c.scope != VK_SCOPE_SUBGROUP_KHR ||
            c.AType != VK_COMPONENT_TYPE_FLOAT16_KHR || c.BType != VK_COMPONENT_TYPE_FLOAT16_KHR)
          continue;
        if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) cmOk = true;
        if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) cm16 = true;
      }
    }
  }
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT qaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  if (has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 af2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &qaf};
    vkGetPhysicalDeviceFeatures2(phys, &af2);
  }
  atomicF32 = qaf.shaderBufferFloat32AtomicAdd;
  if (const char* e = getenv("REFRAKT_VK_SPLITK"); e && *e) splitTarget = atoi(e);
  if (const char* e = getenv("REFRAKT_VK_NO_SCHED"); e && *e) noSched = atoi(e) != 0;
  if (const char* e = getenv("REFRAKT_VK_LN_FUSE"); e && *e) lnFuse = atoi(e) != 0;
  if (atomicF32) exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
  coop = cmOk && opt.coopmat != 0;
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV qc2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
  if (coop && has(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME)) {
    VkPhysicalDeviceFeatures2 c2f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &qc2};
    vkGetPhysicalDeviceFeatures2(phys, &c2f);
    cm2 = qc2.cooperativeMatrixWorkgroupScope && qc2.cooperativeMatrixFlexibleDimensions &&
          qc2.cooperativeMatrixPerElementOperations && qc2.cooperativeMatrixTensorAddressing &&
          qc2.cooperativeMatrixConversions && qc2.cooperativeMatrixReductions;
    // opt-in: the workgroup-scope GEMM measured slower than the KHR subgroup kernel (driver 620.85)
    if (const char* e = getenv("REFRAKT_VK_CM2"); !(e && *e && atoi(e) != 0)) cm2 = false;
  }
  if (cm2) exts.push_back(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
  if (opt.coopmat == 1 && !coop) {
    err = "cooperative matrix (fp16 16x16x16, 32-lane subgroups) not supported on " + devName;
    return false;
  }
  acc16 = coop && opt.acc16 && cm16;
  if (coop) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  fcm.cooperativeMatrix = VK_TRUE;
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.subgroupSizeControl = q13.subgroupSizeControl;
  f13.computeFullSubgroups = q13.computeFullSubgroups;
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT faf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  faf.shaderBufferFloat32AtomicAdd = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV fc2 = qc2;
  fc2.pNext = nullptr;
  fcm.pNext = cm2 ? &fc2 : nullptr;
  faf.pNext = coop ? &fcm : nullptr;
  f13.pNext = atomicF32 ? static_cast<void*>(&faf) : (coop ? static_cast<void*>(&fcm) : nullptr);
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.shaderFloat16 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  float prio = 1.f;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = qfam;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = uint32_t(exts.size());
  di.ppEnabledExtensionNames = exts.data();
  VKCHECK(vkCreateDevice(phys, &di, nullptr, &dev), "vkCreateDevice");
  vkGetDeviceQueue(dev, qfam, 0, &queue);
  provider = cm2 ? "vulkan-coopmat2" : coop ? (acc16 ? "vulkan-coopmat-acc16" : "vulkan-coopmat") : "vulkan-fma";
  return true;
}

bool VkDepth::Impl::createCommon(std::string& err) {
  VkDescriptorSetLayoutBinding b[7];
  for (uint32_t i = 0; i < 7; ++i)
    b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 7;
  li.pBindings = b;
  VKCHECK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl), "vkCreateDescriptorSetLayout");
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pr;
  VKCHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "vkCreatePipelineLayout");
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 * 512};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  dpi.maxSets = 512;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &ps;
  VKCHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool), "vkCreateDescriptorPool");
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  ci.queueFamilyIndex = qfam;
  VKCHECK(vkCreateCommandPool(dev, &ci, nullptr, &cpool), "vkCreateCommandPool");
  VkCommandBuffer cbs[3];
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = cpool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 3;
  VKCHECK(vkAllocateCommandBuffers(dev, &ai, cbs), "vkAllocateCommandBuffers");
  cmdIn = cbs[0], cmdNet = cbs[1], cmdOut = cbs[2];
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VKCHECK(vkCreateFence(dev, &fi, nullptr, &fence), "vkCreateFence");
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 1024;
  VKCHECK(vkCreateQueryPool(dev, &qi, nullptr, &qpool), "vkCreateQueryPool");
  return true;
}

VkPipeline VkDepth::Impl::pipeline(const std::string& shader, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
                                   uint32_t s4, uint32_t s5) {
  auto key = std::make_tuple(shader, s0, s1, s2, s3, s4, s5);
  if (auto it = pipes.find(key); it != pipes.end()) return it->second;
  struct Code {
    const uint32_t* p;
    size_t n;
  };
  static const std::map<std::string, Code> codes = {
      {"gemm", {vkd_gemm_spv, sizeof vkd_gemm_spv}},
      {"gemm16", {vkd_gemm16_spv, sizeof vkd_gemm16_spv}},
      {"gemm_fma", {vkd_gemm_fma_spv, sizeof vkd_gemm_fma_spv}},
      {"gemm_cm2", {vkd_gemm_cm2_spv, sizeof vkd_gemm_cm2_spv}},
      {"attn", {vkd_attn_spv, sizeof vkd_attn_spv}},
      {"attn_fma", {vkd_attn_fma_spv, sizeof vkd_attn_fma_spv}},
      {"layernorm", {vkd_layernorm_spv, sizeof vkd_layernorm_spv}},
      {"patch", {vkd_patch_spv, sizeof vkd_patch_spv}},
      {"resize", {vkd_resize_spv, sizeof vkd_resize_spv}},
      {"minmax", {vkd_minmax_spv, sizeof vkd_minmax_spv}},
      {"norm", {vkd_norm_spv, sizeof vkd_norm_spv}},
  };
  VkShaderModule& mod = modules[shader];
  if (!mod) {
    const Code& c = codes.at(shader);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = c.n;
    mi.pCode = c.p;
    if (vkCreateShaderModule(dev, &mi, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
  }
  uint32_t sv[6] = {s0, s1, s2, s3, s4, s5};
  VkSpecializationMapEntry me[6];
  for (uint32_t i = 0; i < 6; ++i) me[i] = {i, i * 4, 4};
  VkSpecializationInfo si{6, me, sizeof sv, sv};
  const bool isGemm = shader.rfind("gemm", 0) == 0;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  rs.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = mod;
  ci.stage.pName = "main";
  ci.stage.pSpecializationInfo = isGemm ? &si : nullptr;
  if (sub32 && (shader == "gemm" || shader == "gemm16" || shader == "attn" || shader == "gemm_cm2")) {
    ci.stage.pNext = &rs;
    ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  }
  ci.layout = pl;
  VkPipeline p = VK_NULL_HANDLE;
  if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
  pipes[key] = p;
  return p;
}

bool VkDepth::Impl::uploadWeights(std::string& err) {
  wHost.clear();
  const Weights& w = W;
  patch = putMat(w.patch);
  LW.resize(w.layers);
  for (uint32_t i = 0; i < w.layers; ++i) {
    auto& s = w.L[i];
    auto& d = LW[i];
    d.n1w = putF32(s.n1w), d.n1b = putF32(s.n1b), d.n2w = putF32(s.n2w), d.n2b = putF32(s.n2b);
    d.ls1 = putF32(s.ls1), d.ls2 = putF32(s.ls2);
    d.qkv = putMat(s.qkv), d.o = putMat(s.o), d.fc1 = putMat(s.fc1), d.fc2 = putMat(s.fc2);
  }
  lnw = putF32(w.lnw), lnb = putF32(w.lnb);
  re0 = putMat(w.re0), re1 = putMat(w.re1), re2 = putMat(w.re2), re3p = putMat(w.re3p), re3c = putMat(w.re3c);
  for (int i = 0; i < 4; ++i) convs[i] = putMat(w.convs[i]);
  for (int i = 0; i < 4; ++i) {
    if (w.fu[i].hasRes1) fu[i].r1c1 = putMat(w.fu[i].r1c1), fu[i].r1c2 = putMat(w.fu[i].r1c2);
    fu[i].r2c1 = putMat(w.fu[i].r2c1), fu[i].r2c2 = putMat(w.fu[i].r2c2), fu[i].proj = putMat(w.fu[i].proj);
  }
  h1 = putMat(w.h1);
  h2 = putMat(w.h2);
  std::vector<float> h3 = w.h3w;
  h3.resize(up(uint32_t(h3.size()), 8), 0.f);
  h3w = putF32(h3);
  onesR = putF32(std::vector<float>(w.C, 1.f));
  wHost.resize(up(uint32_t(wHost.size()), 256));
  if (!makeBuf(wbuf, wHost.size(), false, err)) return false;
  Buf st;
  if (!makeBuf(st, wHost.size(), true, err)) return false;
  memcpy(st.map, wHost.data(), wHost.size());
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmdIn, &bi);
  VkBufferCopy c{0, 0, wHost.size()};
  vkCmdCopyBuffer(cmdIn, st.b, wbuf.b, 1, &c);
  vkEndCommandBuffer(cmdIn);
  bool ok = submitWait({cmdIn}, err);
  freeBuf(st);
  std::vector<uint8_t>().swap(wHost);
  return ok;
}

bool VkDepth::Impl::submitWait(std::initializer_list<VkCommandBuffer> cbs, std::string& err) {
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = uint32_t(cbs.size());
  si.pCommandBuffers = cbs.begin();
  VKCHECK(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
  VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
  vkResetFences(dev, 1, &fence);
  if (r != VK_SUCCESS) {
    err = "vkWaitForFences failed (VkResult " + std::to_string(int(r)) + ")";
    return false;
  }
  return true;
}

VkDepth::Impl::Op& VkDepth::Impl::addOp(const std::string& name, VkPipeline p,
                                        std::initializer_list<std::pair<uint32_t, Bind>> binds, const void* pc,
                                        size_t pcSize, uint32_t gx, uint32_t gy, uint32_t gz) {
  Op op;
  op.name = name;
  op.pipe = p;
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = dpool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &dsl;
  vkAllocateDescriptorSets(dev, &ai, &op.set);
  VkDescriptorBufferInfo bi[7];
  VkWriteDescriptorSet wr[7];
  bool set[7] = {};
  for (auto& [slot, b] : binds) {
    if (!b.b) continue;
    bi[slot] = {b.b, b.r.off, b.r.size ? b.r.size : VK_WHOLE_SIZE};
    set[slot] = true;
  }
  uint32_t n = 0;
  for (uint32_t i = 0; i < 7; ++i) {
    if (!set[i]) bi[i] = {wbuf.b, 0, VK_WHOLE_SIZE};  // unused bindings: any valid buffer
    wr[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr[n].dstSet = op.set;
    wr[n].dstBinding = i;
    wr[n].descriptorCount = 1;
    wr[n].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[n].pBufferInfo = &bi[i];
    ++n;
  }
  vkUpdateDescriptorSets(dev, n, wr, 0, nullptr);
  // Activation ranges: the output binding is 3 when bound (gemm, layernorm), else 1 (attention,
  // patch, resize, minmax); 6 = the split-K workspace the AMODE 3 pass clears. Written ranges also
  // count as read (read-modify-write: residuals in place, atomics).
  bool has3 = false;
  for (auto& [slot, b] : binds) has3 |= slot == 3 && b.b;
  for (auto& [slot, b] : binds) {
    if (b.b != act.b) continue;
    VRange r = b.r;
    if (!r.size) r.size = act.size - r.off;
    const bool w = slot == 6 || slot == (has3 ? 3u : 1u);
    op.rd.push_back(r);
    if (w) op.wr.push_back(r);
  }
  op.pc.assign(static_cast<const uint8_t*>(pc), static_cast<const uint8_t*>(pc) + pcSize);
  op.gx = gx, op.gy = gy, op.gz = gz;
  ops.push_back(std::move(op));
  return ops.back();
}

VkDepth::Impl::Op& VkDepth::Impl::gemm(const std::string& name, uint32_t amode, uint32_t epi, Bind a, uint32_t lda,
                                       const GMat& B, Bind out, uint32_t ldc, uint32_t M, GemmPC pc, Bind r1,
                                       Bind r2) {
  // Tile shape by N: narrow outputs use 128x32 tiles, wide ones 64x64.
  uint32_t wm = 2, wn = 2;
  if (B.N <= 32 || (epi & E_HEAD)) wm = 4, wn = 1;
  if (epi & E_HEAD) {
    // the head epilogue reduces a whole row in one tile
    if (B.N > 32) wm = 2, wn = 2;
  } else if (const char* e = getenv("REFRAKT_VK_TILE"); e && *e && B.N > 32) {
    sscanf(e, "%u,%u", &wm, &wn);  // experiments: force WMxWN subgroups
  }
  const char* sh = coop ? (acc16 ? "gemm16" : "gemm") : "gemm_fma";
  pc.M = M;
  pc.N = B.N;
  pc.K = B.K;
  pc.lda = lda;
  pc.ldb = B.ldb;
  pc.ldc = ldc;
  const uint32_t bm = wm * 32, bn = wn * 32;
  const uint32_t gx = (B.N + bn - 1) / bn, gy = (M + bm - 1) / bm;
  Bind bias = Wt(B.b);
  const bool inPlace = (epi & E_RESF32) && r1.b == out.b && r1.r.off == out.r.off;
  if (cm2 && amode == 0 && !(epi & (E_SHUFFLE | E_HEAD | E_RES2)) && (!(epi & E_RESF32) || inPlace) &&
      !getenv("REFRAKT_VK_NO_CM2_GEMM")) {
    uint32_t cbm = 64, cbn = 64, cbk = 32, cwg = 128;
    if (const char* e = getenv("REFRAKT_VK_CM2_TILE"); e && *e) sscanf(e, "%ux%ux%ux%u", &cbm, &cbn, &cbk, &cwg);
    struct {
      uint32_t M, N, K, lda, ldb, ldc, outRowOff, reluIn;
    } p2{M, B.N, B.K, lda, B.ldb, ldc, pc.outRowOff, 0};
    Op& op = addOp(name, pipeline("gemm_cm2", cbm, cbn, cbk, epi, 1, cwg),
                   {{0, a}, {1, Wt(B.w)}, {2, bias}, {3, out}, {4, r1}, {5, r2}}, &p2, sizeof p2,
                   (B.N + cbn - 1) / cbn, (M + cbm - 1) / cbm);
    op.flops = 2.0 * M * B.N * B.K;
    return op;
  }
  // Split-K when the grid is too small to fill the GPU and K is long (fp32 atomics).
  uint32_t split = 1;
  const bool inPlaceRes = (epi & E_RESF32) && r1.b == out.b && r1.r.off == out.r.off;
  const bool linear = !(epi & (E_RELU | E_GELU | E_HEAD | E_SHUFFLE));
  if (atomicF32 && splitTarget > 0 && amode != 3 && ((epi & E_RESF32) ? inPlaceRes : true) && !(epi & E_HEAD)) {
    const uint32_t tiles = gx * gy, kTiles = (B.K + 31) / 32;
    split = std::clamp<uint32_t>((uint32_t(splitTarget) + tiles / 2) / tiles, 1, std::max<uint32_t>(1, std::min<uint32_t>(16, kTiles / 4)));
    if (!(epi & E_RESF32) && (wsA.size == 0 || VkDeviceSize(M) * B.N * 4 > wsA.size)) split = 1;
  }
  (void)linear;
  if (split > 1 && (epi & E_RESF32)) {
    Op& op = addOp(name, pipeline(sh, wm, wn, amode, epi, split),
                   {{0, a}, {1, Wt(B.w)}, {2, bias}, {3, out}, {4, r1}, {5, r2}}, &pc, sizeof pc, gx, gy, split);
    op.flops = 2.0 * M * B.N * B.K;
    return op;
  }
  if (split > 1) {
    // partial sums into the zeroed fp32 workspace, then the epilogue pass (AMODE 3)
    GemmPC ps = pc;
    ps.ldc = B.N;
    ps.outRowOff = 0;
    // the workspace is zero on entry: the AMODE 3 pass clears what it read (binding 6)
    Range ws = wsTake(VkDeviceSize(M) * B.N * 4);
    Op& op = addOp(name + ".k", pipeline(sh, wm, wn, amode, epi & ~uint32_t(E_RESF32), split),
                   {{0, a}, {1, Wt(B.w)}, {2, bias}, {3, Ab(ws)}}, &ps, sizeof ps, gx, gy, split);
    op.flops = 2.0 * M * B.N * B.K;
    GemmPC pe = pc;
    pe.lda = B.N;
    return addOp(name, pipeline(sh, wm, wn, 3, epi),
                 {{0, Ab(ws)}, {1, Wt(B.w)}, {2, bias}, {3, out}, {4, r1}, {5, r2}, {6, Ab(ws)}}, &pe, sizeof pe, gx, gy);
  }
  Op& op = addOp(name, pipeline(sh, wm, wn, amode, epi), {{0, a}, {1, Wt(B.w)}, {2, bias}, {3, out}, {4, r1}, {5, r2}},
                 &pc, sizeof pc, gx, gy);
  op.flops = 2.0 * M * B.N * B.K;
  return op;
}

bool VkDepth::Impl::build(std::string& err) {
  const uint32_t C = W.C, P = kPatch;
  gh = mh / P;
  gw = mw / P;
  T = 1 + gh * gw;
  Mpad = up(T, 128);
  const uint32_t np = gh * gw, npPad = up(np, 128);
  const uint32_t ldp = up(3 * P * P, 32);
  // Spatial sizes of the neck.
  const uint32_t H0 = gh * 4, W0 = gw * 4, H1 = gh * 2, W1 = gw * 2, H2 = gh, W2 = gw;
  const uint32_t H3 = (gh - 1) / 2 + 1, W3 = (gw - 1) / 2 + 1;  // 3x3 stride 2 pad 1
  const uint32_t HH = H0 * 2, WH = W0 * 2;                       // head conv1 resolution
  const uint32_t F = W.feat;
  const uint32_t hs[4] = {H0, H1, H2, H3}, ws[4] = {W0, W1, W2, W3};
  // Activation arena.
  VkDeviceSize top = 0;
  auto take = [&](VkDeviceSize bytes) {
    Range r;
    r.off = (top + 255) / 256 * 256;
    r.size = (bytes + 15) / 16 * 16;
    top = r.off + r.size;
    return r;
  };
  A.in = take(VkDeviceSize(w) * h * 4);
  A.P = take(VkDeviceSize(npPad) * ldp * 2);
  A.X = take(VkDeviceSize(Mpad) * C * 4);
  A.H = take(VkDeviceSize(Mpad) * C * 2);
  A.QKV = take(VkDeviceSize(Mpad) * 3 * C * 2);
  A.AO = take(VkDeviceSize(Mpad) * C * 2);
  A.F = take(VkDeviceSize(Mpad) * W.mlp * 2);
  for (int i = 0; i < 4; ++i) A.feat[i] = take(VkDeviceSize(npPad) * C * 2);
  for (int i = 0; i < 4; ++i) A.R[i] = take(VkDeviceSize(hs[i]) * ws[i] * W.rc[i] * 2);
  A.R3a = take(VkDeviceSize(H2) * W2 * W.re3p.N * 2);
  for (int i = 0; i < 4; ++i) A.Lf[i] = take(VkDeviceSize(hs[i]) * ws[i] * F * 2);
  A.t1 = take(VkDeviceSize(H0) * W0 * F * 2);
  A.t2 = take(VkDeviceSize(H0) * W0 * F * 2);
  A.s = take(VkDeviceSize(H0) * W0 * F * 2);
  A.p = take(VkDeviceSize(H0) * W0 * F * 2);
  for (int i = 0; i < 4; ++i) A.f[i] = take(VkDeviceSize(i < 3 ? hs[2 - i] * ws[2 - i] : HH * WH) * F * 2);
  A.hc1 = take(VkDeviceSize(HH) * WH * W.h1.N * 2);
  A.depth = take(VkDeviceSize(mw) * mh * 4);
  A.mm = take(32);  // min/max keys + the updated range (vkd_norm)
  // two of the largest split-K partial sums: neighbouring independent split GEMMs get their own
  // pieces of the ring and can run without a barrier between them
  A.ws = take(2 * VkDeviceSize(std::max({HH * WH * W.h1.N, H0 * W0 * F, np * W.re3c.N, H0 * W0 * W.rc[0]})) * 4 + 512);
  wsA = A.ws;
  wsHead = 0;
  if (!makeBuf(act, top, false, err)) return false;
  // Position table [Mpad, C] fp32: row 0 = cls + cls pos (written to X directly), rows 1.. = grid.
  std::vector<float> pos = cubicResize(W.posGrid, W.posG, C, gh, gw);
  std::vector<float> posT(size_t(T) * C, 0.f);
  for (uint32_t c = 0; c < C; ++c) posT[c] = W.cls[c] + W.clsPos[c];
  memcpy(posT.data() + C, pos.data(), pos.size() * 4);
  if (!makeBuf(posBuf, posT.size() * 4, false, err)) return false;
  rawSlot = (VkDeviceSize(mw) * mh * 4 + 255) / 256 * 256;
  frameNo = 0;
  if (!makeBuf(rb, 256 + 2 * rawSlot, true, err)) return false;
  {
    Buf st;
    if (!makeBuf(st, posT.size() * 4, true, err)) return false;
    memcpy(st.map, posT.data(), posT.size() * 4);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmdIn, &bi);
    VkBufferCopy c{0, 0, posT.size() * 4};
    vkCmdCopyBuffer(cmdIn, st.b, posBuf.b, 1, &c);
    vkCmdFillBuffer(cmdIn, act.b, 0, VK_WHOLE_SIZE, 0);  // padded rows stay finite (zero)
    vkEndCommandBuffer(cmdIn);
    bool ok = submitWait({cmdIn}, err);
    freeBuf(st);
    if (!ok) return false;
  }
  if (!makeBuf(hostIo, VkDeviceSize(w) * h * 6 + 256, true, err)) return false;

  ops.clear();
  ops.reserve(256);
  auto bindPos = [&](Range r) { return Bind{posBuf.b, r}; };
  // 1. patch rows (im2col) from the frame
  {
    struct {
      uint32_t inOff, sw, sh, mw, mh, gw, npatch, ldp, P;
    } pc{uint32_t(A.in.off / 4), w, h, mw, mh, gw, np, ldp, P};
    pc.inOff = 0;
    addOp("patch_im2col", pipeline("patch"), {{0, Ab(A.in)}, {1, Ab(A.P)}}, &pc, sizeof pc,
          (np * ldp / 2 + 255) / 256, 1);
  }
  // 2. patch embedding GEMM + bias + position rows (fp32 residual stream X rows 1..T-1);
  //    row 0 (cls + its position) is copied in by the command buffer.
  {
    GemmPC pc{};
    pc.outRowOff = 1;
    gemm("patch_embed", 0, E_BIAS | E_RESF32, Ab(A.P), ldp, patch, Ab(A.X), C, np, pc,
         bindPos({0, VkDeviceSize(T) * C * 4}), Wt(onesR));
  }

  // 3. encoder
  const float eps = 1e-6f;
  struct LnPC {
    uint32_t C, inRow0, outRow0;
    float eps;
  };
  const char* attnSh = coop ? "attn" : "attn_fma";
  for (uint32_t l = 0; l < W.layers; ++l) {
    const auto& L = LW[l];
    const std::string p = "L" + std::to_string(l) + ".";
    LnPC ln{C, 0, 0, eps};
    GemmPC lnpc{};
    lnpc.b3 = eps;  // AMODE 4: LayerNorm fused into the A loads (lnFuse)
    if (lnFuse)
      gemm(p + "qkv", 4, E_BIAS, Ab(A.X), C, L.qkv, Ab(A.QKV), 3 * C, T, lnpc, Wt(L.n1w), Wt(L.n1b));
    else {
      addOp(p + "ln1", pipeline("layernorm"), {{0, Ab(A.X)}, {1, Wt(L.n1w)}, {2, Wt(L.n1b)}, {3, Ab(A.H)}}, &ln,
            sizeof ln, T, 1);
      gemm(p + "qkv", 0, E_BIAS, Ab(A.H), C, L.qkv, Ab(A.QKV), 3 * C, T, {});
    }
    struct {
      uint32_t T, C;
      float scale;
    } apc{T, C, float(1.0 / std::sqrt(64.0) * 1.4426950408889634)};
    Op& at = addOp(p + "attn", pipeline(attnSh), {{0, Ab(A.QKV)}, {1, Ab(A.AO)}}, &apc, sizeof apc, coop ? (T + 31) / 32 : (T + 63) / 64,
                   W.heads);
    at.flops = 4.0 * T * T * C;
    gemm(p + "o", 0, E_BIAS | E_RESF32, Ab(A.AO), C, L.o, Ab(A.X), C, T, {}, Ab(A.X), Wt(L.ls1));
    if (lnFuse)
      gemm(p + "fc1", 4, E_BIAS | E_GELU, Ab(A.X), C, L.fc1, Ab(A.F), W.mlp, T, lnpc, Wt(L.n2w), Wt(L.n2b));
    else {
      addOp(p + "ln2", pipeline("layernorm"), {{0, Ab(A.X)}, {1, Wt(L.n2w)}, {2, Wt(L.n2b)}, {3, Ab(A.H)}}, &ln,
            sizeof ln, T, 1);
      gemm(p + "fc1", 0, E_BIAS | E_GELU, Ab(A.H), C, L.fc1, Ab(A.F), W.mlp, T, {});
    }
    gemm(p + "fc2", 0, E_BIAS | E_RESF32, Ab(A.F), W.mlp, L.fc2, Ab(A.X), C, T, {}, Ab(A.X), Wt(L.ls2));
    for (int k = 0; k < 4; ++k)
      if (W.outLayers[k] == int(l)) {
        LnPC lf{C, 1, 0, eps};  // drop the cls token: rows 1..T-1 -> NHWC gh x gw x C
        addOp(p + "lnout", pipeline("layernorm"), {{0, Ab(A.X)}, {1, Wt(lnw)}, {2, Wt(lnb)}, {3, Ab(A.feat[k])}}, &lf,
              sizeof lf, np, 1);
      }
  }
  // 4. reassemble
  {
    GemmPC pc{};
    pc.KS = 4;
    pc.COUT = W.rc[0];
    pc.GW = gw;
    gemm("re0", 0, E_BIAS | E_SHUFFLE, Ab(A.feat[0]), C, re0, Ab(A.R[0]), 0, np, pc);
    pc.KS = 2;
    pc.COUT = W.rc[1];
    gemm("re1", 0, E_BIAS | E_SHUFFLE, Ab(A.feat[1]), C, re1, Ab(A.R[1]), 0, np, pc);
    gemm("re2", 0, E_BIAS, Ab(A.feat[2]), C, re2, Ab(A.R[2]), W.rc[2], np, {});
    gemm("re3p", 0, E_BIAS, Ab(A.feat[3]), C, re3p, Ab(A.R3a), re3p.N, np, {});
    GemmPC cp{};
    cp.IH = H2, cp.IW = W2, cp.Cin = re3p.N, cp.OW = W3, cp.KW = 3, cp.stride = 2, cp.pad = 1;
    gemm("re3c", 1, E_BIAS, Ab(A.R3a), 0, re3c, Ab(A.R[3]), W.rc[3], H3 * W3, cp);
  }
  // 5. per-level 3x3 convs (no bias) -> 64 ch
  for (int i = 0; i < 4; ++i) {
    GemmPC cp{};
    cp.IH = hs[i], cp.IW = ws[i], cp.Cin = W.rc[i], cp.OW = ws[i], cp.KW = 3, cp.stride = 1, cp.pad = 1;
    gemm("conv" + std::to_string(i), 1, E_BIAS, Ab(A.R[i]), 0, convs[i], Ab(A.Lf[i]), F, hs[i] * ws[i], cp);
  }
  // 6. fusion: level 3 (deepest) first. RCU(x) = conv2(relu(conv1(relu(x)))) + x
  auto conv3 = [&](GemmPC& cp, uint32_t H, uint32_t Wd, uint32_t cin, uint32_t relu) {
    cp = {};
    cp.IH = H, cp.IW = Wd, cp.Cin = cin, cp.OW = Wd, cp.KW = 3, cp.stride = 1, cp.pad = 1, cp.reluIn = relu;
  };
  Range prevF{};
  for (int i = 0; i < 4; ++i) {
    const int lv = 3 - i;  // feature level
    const uint32_t H = hs[lv], Wd = ws[lv], M = H * Wd;
    const std::string p = "fu" + std::to_string(i) + ".";
    GemmPC cp;
    Range x = A.Lf[lv];
    if (W.fu[i].hasRes1) {
      conv3(cp, H, Wd, F, 1);
      gemm(p + "r1c1", 1, E_BIAS | E_RELU, Ab(x), 0, fu[i].r1c1, Ab(A.t1), F, M, cp);
      conv3(cp, H, Wd, F, 0);
      gemm(p + "r1c2", 1, E_BIAS | E_RES1 | E_RES2, Ab(A.t1), 0, fu[i].r1c2, Ab(A.s), F, M, cp, Ab(x), Ab(prevF));
      x = A.s;
    }
    conv3(cp, H, Wd, F, 1);
    gemm(p + "r2c1", 1, E_BIAS | E_RELU, Ab(x), 0, fu[i].r2c1, Ab(A.t1), F, M, cp);
    conv3(cp, H, Wd, F, 0);
    gemm(p + "r2c2", 1, E_BIAS | E_RES1, Ab(A.t1), 0, fu[i].r2c2, Ab(A.t2), F, M, cp, Ab(x));
    // projection (1x1) before the bilinear resize: both linear, weights sum to 1 -> same result
    gemm(p + "proj", 0, E_BIAS, Ab(A.t2), F, fu[i].proj, Ab(A.p), F, M, {});
    if (i < 3) {
      const uint32_t OH = hs[lv - 1], OW = ws[lv - 1];
      struct {
        uint32_t IH, IW, OH, OW, C;
      } rp{H, Wd, OH, OW, F};
      addOp(p + "resize", pipeline("resize"), {{0, Ab(A.p)}, {1, Ab(A.f[i])}}, &rp, sizeof rp,
            (OH * OW * F / 8 + 255) / 256, 1);
      prevF = A.f[i];
    }
  }
  // 7. head: conv1 over the 2x upsample of the last fusion output (fused into the loads),
  //    conv2 over the upsample to the model size (fused), + ReLU, conv3 1x1 + ReLU (fused).
  {
    GemmPC cp{};
    cp.IH = H0, cp.IW = W0, cp.VH = HH, cp.VW = WH, cp.Cin = F, cp.OW = WH, cp.KW = 3, cp.stride = 1, cp.pad = 1;
    gemm("head1", 2, E_BIAS, Ab(A.p), 0, h1, Ab(A.hc1), h1.N, HH * WH, cp);
    GemmPC c2{};
    c2.IH = HH, c2.IW = WH, c2.VH = mh, c2.VW = mw, c2.Cin = h1.N, c2.OW = mw, c2.KW = 3, c2.stride = 1, c2.pad = 1;
    c2.b3 = W.h3b;
    gemm("head2", 2, E_HEAD, Ab(A.hc1), 0, h2, Ab(A.depth), 0, mw * mh, c2, {}, Wt(h3w));
  }
  // 8. min/max of the raw depth
  {
    struct {
      uint32_t n;
    } mp{mw * mh};
    addOp("minmax", pipeline("minmax"), {{0, Ab(A.depth)}, {1, Ab(A.mm)}}, &mp, sizeof mp, 64, 1);
  }
  for (auto& o : ops)
    if (!o.pipe) {
      err = "pipeline creation failed for " + o.name;
      return false;
    }
  return true;
}

namespace {
void memBarrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags srcA, VkPipelineStageFlags dst,
                VkAccessFlags dstA) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = srcA;
  mb.dstAccessMask = dstA;
  vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
}  // namespace

bool VkDepth::Impl::record(std::string& err) {
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VKCHECK(vkBeginCommandBuffer(cmdNet, &bi), "vkBeginCommandBuffer");
  const uint32_t nq = std::min<uint32_t>(uint32_t(ops.size()) + 1, 1024);
  if (opt.profile) vkCmdResetQueryPool(cmdNet, qpool, 0, nq);
  // cls row of X, min/max init
  VkBufferCopy c0{0, A.X.off, VkDeviceSize(W.C) * 4};
  vkCmdCopyBuffer(cmdNet, posBuf.b, act.b, 1, &c0);
  const uint32_t mm[4] = {0xffffffffu, 0u, 0u, 0u};
  vkCmdUpdateBuffer(cmdNet, act.b, A.mm.off, 16, mm);
  memBarrier(cmdNet, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  if (opt.profile) vkCmdWriteTimestamp(cmdNet, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
  auto bar = [&] {
    memBarrier(cmdNet, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  };
  auto bind = [&](const Op& o) {
    vkCmdBindPipeline(cmdNet, VK_PIPELINE_BIND_POINT_COMPUTE, o.pipe);
    vkCmdBindDescriptorSets(cmdNet, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &o.set, 0, nullptr);
    vkCmdPushConstants(cmdNet, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, uint32_t(o.pc.size()), o.pc.data());
  };
  if (opt.profile || noSched) {
    // Profile mode: program order, a barrier after every dispatch, each op `reps` times back to
    // back (output is garbage then; timing only).
    for (size_t i = 0; i < ops.size(); ++i) {
      bind(ops[i]);
      for (int r = 0; r < std::max(1, opt.profile ? profileReps : 1); ++r) {
        vkCmdDispatch(cmdNet, ops[i].gx, ops[i].gy, ops[i].gz);
        bar();
      }
      if (opt.profile && i + 1 < nq)
        vkCmdWriteTimestamp(cmdNet, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, uint32_t(i + 1));
    }
  } else {
    // Dependency levels: an op depends on every earlier op it conflicts with (read after write,
    // write after write, write after read on overlapping activation ranges). Ops of one level
    // are independent and run without a barrier between them; one barrier per level.
    auto overlap = [](const std::vector<VRange>& a, const std::vector<VRange>& b) {
      for (auto& x : a)
        for (auto& y : b)
          if (x.off < y.off + y.size && y.off < x.off + x.size) return true;
      return false;
    };
    uint32_t levels = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
      uint32_t lv = 0;
      for (size_t j = 0; j < i; ++j)
        if (ops[j].level + 1 > lv &&
            (overlap(ops[i].rd, ops[j].wr) || overlap(ops[i].wr, ops[j].rd)))
          lv = ops[j].level + 1;
      ops[i].level = lv;
      levels = std::max(levels, lv + 1);
    }
    for (uint32_t lv = 0; lv < levels; ++lv) {
      for (const Op& o : ops)
        if (o.level == lv) {
          bind(o);
          vkCmdDispatch(cmdNet, o.gx, o.gy, o.gz);
        }
      bar();
    }
    if (opt.verbose) fprintf(stderr, "refraktd: vulkan network: %zu dispatches, %u barriers\n", ops.size(), levels);
    if (getenv("REFRAKT_VK_DUMP_LEVELS"))
      for (uint32_t lv = 0; lv < levels; ++lv) {
        fprintf(stderr, "  level %u:", lv);
        for (const Op& o : ops)
          if (o.level == lv) fprintf(stderr, " %s", o.name.c_str());
        fprintf(stderr, "\n");
      }
  }
  // the per-frame tail (cmdOut: norm + readback copies) follows in the same submission
  VKCHECK(vkEndCommandBuffer(cmdNet), "vkEndCommandBuffer");
  // descriptor set for the host path's norm (writes into hostIo)
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = dpool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &dsl;
  VKCHECK(vkAllocateDescriptorSets(dev, &ai, &normSetHost), "vkAllocateDescriptorSets");
  writeNormSet(normSetHost, hostIo.b);
  return true;
}

void VkDepth::Impl::writeNormSet(VkDescriptorSet set, VkBuffer io) {
  VkDescriptorBufferInfo bi[7];
  VkWriteDescriptorSet wr[7];
  for (uint32_t i = 0; i < 7; ++i) {
    bi[i] = {wbuf.b, 0, VK_WHOLE_SIZE};
    if (i == 0) bi[i] = {act.b, A.depth.off, A.depth.size};
    if (i == 1) bi[i] = {io, 0, VK_WHOLE_SIZE};
    if (i == 2) bi[i] = {act.b, A.mm.off, A.mm.size};
    wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr[i].dstSet = set;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &bi[i];
  }
  vkUpdateDescriptorSets(dev, 7, wr, 0, nullptr);
}

bool VkDepth::Impl::runFrame(VkBuffer io, VkDescriptorSet normSet, uint64_t inOff, uint64_t outOff,
                             RangeTracker& rt, std::string& err) {
  if (!w || !cmdNet) {
    err = "vulkan engine not prepared";
    return false;
  }
  // One submission per frame: copy in, the pre-recorded network, then the tail recorded here
  // (range update + normalise on the GPU, readback copies). No host round trip mid-frame.
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VKCHECK(vkBeginCommandBuffer(cmdIn, &bi), "vkBeginCommandBuffer");
  VkBufferCopy c{inOff, A.in.off, VkDeviceSize(w) * h * 4};
  vkCmdCopyBuffer(cmdIn, io, act.b, 1, &c);
  VKCHECK(vkEndCommandBuffer(cmdIn), "vkEndCommandBuffer");
  const uint32_t slot = frameNo & 1u;
  VKCHECK(vkBeginCommandBuffer(cmdOut, &bi), "vkBeginCommandBuffer");
  memBarrier(cmdOut, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  struct {
    uint32_t outOff, sw, sh, dw, dh;
    float lo, hi, alpha;
    uint32_t valid;
  } np{uint32_t(outOff / 2), mw, mh, w, h, rt.lo, rt.hi, rt.alpha, rt.valid ? 1u : 0u};
  vkCmdBindPipeline(cmdOut, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline("norm"));
  vkCmdBindDescriptorSets(cmdOut, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &normSet, 0, nullptr);
  vkCmdPushConstants(cmdOut, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof np, &np);
  vkCmdDispatch(cmdOut, (w + 15) / 16, (h + 15) / 16, 1);
  memBarrier(cmdOut, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy cs[2] = {{A.mm.off, 0, 32}, {A.depth.off, 256 + slot * rawSlot, VkDeviceSize(mw) * mh * 4}};
  vkCmdCopyBuffer(cmdOut, act.b, rb.b, 2, cs);
  memBarrier(cmdOut, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT);
  VKCHECK(vkEndCommandBuffer(cmdOut), "vkEndCommandBuffer");
  VkCommandBuffer cbs[3] = {cmdIn, cmdNet, cmdOut};
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 3;
  si.pCommandBuffers = cbs;
  VKCHECK(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
  // Scene scale from the previous frame's raw output (the other slot) while the GPU runs:
  // one frame late, off the frame's critical path.
  if (frameNo > 0) {
    const float* d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(rb.map) + 256 + (slot ^ 1u) * rawSlot);
    float lo, hi;
    robustRange(d, size_t(mw) * mh, lo, hi, 0.02f);
    farRatio = sceneFarRatio(lo, hi);
  }
  VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
  vkResetFences(dev, 1, &fence);
  if (r != VK_SUCCESS) {
    err = "vkWaitForFences failed (VkResult " + std::to_string(int(r)) + ")";
    return false;
  }
  ++frameNo;
  if (opt.profile) {
    std::vector<uint64_t> ts(ops.size() + 1);
    if (vkGetQueryPoolResults(dev, qpool, 0, uint32_t(ts.size()), ts.size() * 8, ts.data(), 8,
                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
      opMs.resize(ops.size());
      for (size_t i = 0; i < ops.size(); ++i) opMs[i] = double(ts[i + 1] - ts[i]) * tsPeriod * 1e-6 / std::max(1, profileReps);
      gpuMs = double(ts.back() - ts.front()) * tsPeriod * 1e-6;
    }
  }
  // the range as the GPU updated it
  const uint32_t* st = static_cast<const uint32_t*>(rb.map);
  memcpy(&rt.lo, &st[4], 4);
  memcpy(&rt.hi, &st[5], 4);
  rt.valid = st[6] != 0;
  return true;
}

// ---------------------------------------------------------------------------------------

VkDepth::VkDepth() : p_(std::make_unique<Impl>()) {}
VkDepth::~VkDepth() = default;

bool VkDepth::init(const VkDepthOptions& o, std::string& err) {
  Impl& I = *p_;
  I.opt = o;
  if (const char* e = getenv("REFRAKT_VK_COOPMAT"); e && *e) I.opt.coopmat = atoi(e);
  if (const char* e = getenv("REFRAKT_VK_ACC16"); e && *e) I.opt.acc16 = atoi(e) != 0;
  if (const char* e = getenv("REFRAKT_VK_PROFILE"); e && *e) I.opt.profile = atoi(e) != 0, I.profileReps = std::max(1, atoi(e));
  onnx::Model m;
  if (!onnx::load(o.model, m, err)) return false;
  if (!loadWeights(m, I.W, err)) return false;
  if (!m.inputs.empty() && m.inputs[0].second.size() == 4) {
    const auto& d = m.inputs[0].second;
    int64_t dims[4] = {d[0], d[1], d[2], d[3]};
    I.shape = shapeFromDims(dims, 4);
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "refraktd";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  VKCHECK(vkCreateInstance(&ii, nullptr, &I.inst), "vkCreateInstance");
  if (!I.pickDevice(err) || !I.createDevice(err) || !I.createCommon(err) || !I.uploadWeights(err)) return false;
  if (o.verbose)
    fprintf(stderr, "refraktd: vulkan backend on %s (%s), %u layers, C=%u\n", I.devName.c_str(), I.provider.c_str(),
            I.W.layers, I.W.C);
  return true;
}

void VkDepth::shutdown() { p_->destroy(); }

bool VkDepth::sizeOk(uint32_t w, uint32_t h) const {
  if (!p_->shape.fixed() && (w < 28 || h < 28 || w % kPatch || h % kPatch)) return false;
  return w >= 1 && h >= 1 && w <= 4096 && h <= 4096;
}

bool VkDepth::prepare(uint32_t w, uint32_t h, std::string& err) {
  Impl& I = *p_;
  if (w == I.w && h == I.h) return true;
  if (!sizeOk(w, h)) {
    err = "unusable size";
    return false;
  }
  vkDeviceWaitIdle(I.dev);
  I.freeSized();
  uint32_t mw = 0, mh = 0;
  modelSizeFor(I.shape, w, h, mw, mh);
  if (mw % kPatch || mh % kPatch || mw < 28 || mh < 28) {
    err = "model size must be a multiple of 14";
    return false;
  }
  I.w = w, I.h = h, I.mw = mw, I.mh = mh;
  if (!I.build(err) || !I.record(err)) {
    I.freeSized();
    return false;
  }
  // warm-up
  std::vector<uint8_t> grey(size_t(w) * h * 4, 128);
  std::vector<uint16_t> out(size_t(w) * h);
  RangeTracker rt;
  for (int i = 0; i < 2; ++i)
    if (!runHost(grey.data(), out.data(), rt, err)) {
      I.freeSized();
      return false;
    }
  return true;
}

const ModelShape& VkDepth::modelShape() const { return p_->shape; }
uint32_t VkDepth::width() const { return p_->w; }
uint32_t VkDepth::height() const { return p_->h; }
uint32_t VkDepth::modelWidth() const { return p_->mw; }
uint32_t VkDepth::modelHeight() const { return p_->mh; }
const char* VkDepth::providerName() const { return p_->provider.c_str(); }
const std::string& VkDepth::deviceName() const { return p_->devName; }
float VkDepth::lastFarRatio() const { return p_->farRatio; }
double VkDepth::lastGpuMs() const { return p_->gpuMs; }
void VkDepth::idle() {
  if (p_->dev) vkQueueWaitIdle(p_->queue);
}

bool VkDepth::deviceMatches(const uint8_t uuid[16]) const {
  bool any = false;
  for (int i = 0; i < 16; ++i) any |= uuid[i] != 0;
  return !any || memcmp(uuid, p_->devUuid, 16) == 0;
}

const std::vector<float>& VkDepth::lastRaw() const {
  Impl& I = *p_;
  I.raw.resize(size_t(I.mw) * I.mh);
  const uint32_t slot = (I.frameNo + 1u) & 1u;  // the last frame's slot
  if (I.rb.map) memcpy(I.raw.data(), static_cast<const uint8_t*>(I.rb.map) + 256 + slot * I.rawSlot, I.raw.size() * 4);
  return I.raw;
}

std::string VkDepth::profileReport() const {
  const Impl& I = *p_;
  std::string s;
  char line[256];
  std::map<std::string, std::pair<double, double>> agg;  // by op kind: ms, flops
  for (size_t i = 0; i < I.ops.size() && i < I.opMs.size(); ++i) {
    std::string k = I.ops[i].name;
    if (auto d = k.find('.'); d != std::string::npos && k[0] == 'L') k = "L*." + k.substr(d + 1);
    agg[k].first += I.opMs[i];
    agg[k].second += I.ops[i].flops;
  }
  for (auto& [k, v] : agg) {
    snprintf(line, sizeof line, "  %-16s %7.3f ms  %7.2f GFLOP  %6.1f TFLOP/s\n", k.c_str(), v.first, v.second * 1e-9,
             v.first > 0 ? v.second / (v.first * 1e-3) * 1e-12 : 0.0);
    s += line;
  }
  double sum = 0;
  for (double v : I.opMs) sum += v;
  snprintf(line, sizeof line, "  sum of ops %.3f ms (network GPU span %.3f ms)\n", sum, I.gpuMs);
  s += line;
  return s;
}

void* VkDepth::importFd(int fd, uint64_t bufSize, uint64_t allocSize, bool dedicated, std::string& err) {
  Impl& I = *p_;
  auto* im = new Impl::Import;
  auto fail = [&](const std::string& e) -> void* {
    err = e;
    if (im->b) vkDestroyBuffer(I.dev, im->b, nullptr);
    if (im->m) vkFreeMemory(I.dev, im->m, nullptr);
    delete im;
    return nullptr;
  };
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext};
  bi.size = bufSize;
  // Same usage as the exporter (providers/depth): an identical buffer for a dedicated import.
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  if (vkCreateBuffer(I.dev, &bi, nullptr, &im->b) != VK_SUCCESS) return fail("vkCreateBuffer (import)");
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(I.dev, im->b, &req);
  int t = I.memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (t < 0) return fail("no device-local memory type for the import");
  VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
  imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  imp.fd = fd;
  VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
  ded.buffer = im->b;
  if (dedicated) imp.pNext = &ded;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp};
  ai.allocationSize = std::max<VkDeviceSize>(req.size, allocSize);
  ai.memoryTypeIndex = uint32_t(t);
  VkResult r = vkAllocateMemory(I.dev, &ai, nullptr, &im->m);
  if (r != VK_SUCCESS) return fail("vkAllocateMemory (import) failed: " + std::to_string(int(r)));
  // the fd now belongs to the driver
  if (vkBindBufferMemory(I.dev, im->b, im->m, 0) != VK_SUCCESS) return fail("vkBindBufferMemory (import)");
  im->size = bufSize;
  VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dai.descriptorPool = I.dpool;
  dai.descriptorSetCount = 1;
  dai.pSetLayouts = &I.dsl;
  if (vkAllocateDescriptorSets(I.dev, &dai, &im->normSet) != VK_SUCCESS) return fail("descriptor set (import)");
  return im;
}

void VkDepth::releaseImport(void* h) {
  if (!h) return;
  Impl& I = *p_;
  auto* im = static_cast<Impl::Import*>(h);
  vkQueueWaitIdle(I.queue);
  if (im->normSet) vkFreeDescriptorSets(I.dev, I.dpool, 1, &im->normSet);
  vkDestroyBuffer(I.dev, im->b, nullptr);
  vkFreeMemory(I.dev, im->m, nullptr);
  delete im;
}

bool VkDepth::runImported(void* h, uint64_t inOff, uint64_t outOff, RangeTracker& rt, std::string& err) {
  Impl& I = *p_;
  auto* im = static_cast<Impl::Import*>(h);
  if (!im) {
    err = "no imported memory";
    return false;
  }
  // The norm set points at the depth buffer of the current size: refresh after a re-prepare.
  if (im->normW != I.w || im->normH != I.h) {
    I.writeNormSet(im->normSet, im->b);
    im->normW = I.w, im->normH = I.h;
  }
  return I.runFrame(im->b, im->normSet, inOff, outOff, rt, err);
}

bool VkDepth::runHost(const uint8_t* rgba, uint16_t* outHalf, RangeTracker& rt, std::string& err) {
  Impl& I = *p_;
  const size_t n = size_t(I.w) * I.h;
  const uint64_t outOff = (n * 4 + 255) / 256 * 256;
  memcpy(I.hostIo.map, rgba, n * 4);
  if (!I.runFrame(I.hostIo.b, I.normSetHost, 0, outOff, rt, err)) return false;
  memcpy(outHalf, static_cast<const uint8_t*>(I.hostIo.map) + outOff, n * 2);
  return true;
}

VkDepthProbe vkDepthProbe() {
  VkDepthProbe r;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (vkCreateInstance(&ii, nullptr, &inst) != VK_SUCCESS) {
    r.device = "no Vulkan instance";
    return r;
  }
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(inst, &n, devs.data());
  // Same choice as VkDepth::Impl::pickDevice without a client UUID.
  const char* forced = getenv("REFRAKT_VK_DEVICE");
  int best = -1, bestScore = -1;
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_3 || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(devs[i], &f2);
    if (!f11.storageBuffer16BitAccess || !f12.shaderFloat16) continue;
    int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
                : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
    if (forced && *forced && uint32_t(atoi(forced)) == i) score = 1000;
    if (score > bestScore) bestScore = score, best = int(i);
  }
  if (best < 0) {
    r.device = "no Vulkan 1.3 GPU with fp16";
    vkDestroyInstance(inst, nullptr);
    return r;
  }
  VkPhysicalDevice d = devs[best];
  VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  VkPhysicalDeviceProperties2 pp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13};
  vkGetPhysicalDeviceProperties2(d, &pp);
  r.ok = true;
  r.device = pp.properties.deviceName;
  r.vendorId = pp.properties.vendorID;
  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> ex(ne);
  vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, ex.data());
  bool hasCm = false;
  for (auto& e : ex) hasCm |= !strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceVulkan13Features q13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, hasCm ? &qcm : nullptr};
  VkPhysicalDeviceFeatures2 qf2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q13};
  vkGetPhysicalDeviceFeatures2(d, &qf2);
  const bool sub32 = q13.subgroupSizeControl && q13.computeFullSubgroups && p13.minSubgroupSize <= 32 &&
                     p13.maxSubgroupSize >= 32;
  if (hasCm && qcm.cooperativeMatrix && sub32) {
    auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t np = 0;
    if (getProps && getProps(d, &np, nullptr) == VK_SUCCESS && np) {
      std::vector<VkCooperativeMatrixPropertiesKHR> cp(np, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
      getProps(d, &np, cp.data());
      for (auto& c : cp)
        r.coopmat |= c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.scope == VK_SCOPE_SUBGROUP_KHR &&
                     c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                     c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
    }
  }
  if (const char* e = getenv("REFRAKT_VK_COOPMAT"); e && *e && atoi(e) == 0) r.coopmat = false;
  vkDestroyInstance(inst, nullptr);
  return r;
}

bool vkDepthAvailable(std::string& desc) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ii.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (vkCreateInstance(&ii, nullptr, &inst) != VK_SUCCESS) {
    desc = "no Vulkan instance";
    return false;
  }
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(inst, &n, devs.data());
  bool ok = false;
  for (auto d : devs) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d, &p);
    if (p.apiVersion < VK_API_VERSION_1_3 || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(d, &f2);
    if (!f11.storageBuffer16BitAccess || !f12.shaderFloat16) continue;
    desc = p.deviceName;
    ok = true;
    break;
  }
  if (!ok) desc = "no Vulkan 1.3 GPU with fp16";
  vkDestroyInstance(inst, nullptr);
  return ok;
}

}  // namespace refrakt::depthd

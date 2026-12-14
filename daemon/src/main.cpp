// SPDX-License-Identifier: MIT-0
// refraktd: native depth model runner for the refrakt layer.
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "depth_math.h"
#include "dlss5_agent.h"
#include "engine.h"
#include "image_io.h"
#include "server.h"

using namespace refrakt::depthd;

namespace {
void usage() {
  fprintf(stderr,
          "usage: refraktd [options]                 run the depth daemon\n"
          "       refraktd --bench IMAGE [options]   time inference on one image (headless; IMAGE may be 'synthetic')\n"
          "options:\n"
          "  --model PATH|NAME ONNX model file or registry name (da2-small, moge2-vits-normal, da3-small;\n"
          "                    default da2-small, see refrakt-fetch-model --list)\n"
          "  --ort-lib PATH    libonnxruntime.so to load (also REFRAKT_ORT_LIB / REFRAKT_ORT_DIR)\n"
          "  --socket PATH     socket (default $XDG_RUNTIME_DIR/refrakt/depthd.sock)\n"
          "  --provider P      auto | tensorrt | cuda | cpu | vulkan (also REFRAKT_DEPTH_PROVIDER; default auto)\n"
          "  --providers       print the usable providers as JSON and exit (capability check)\n"
          "  --measure         with --providers: also time the Vulkan backend on --model (\"ms\")\n"
          "  --cpu             CPU execution provider only\n"
          "  --trt / --no-trt  force / disable the TensorRT EP (default: auto when libnvinfer is found;\n"
          "                    engines cached in ~/.cache/refrakt/trt; REFRAKT_DEPTH_NO_TRT=1 disables)\n"
          "  --no-fp16         TensorRT in fp32\n"
          "  --device N        CUDA device ordinal\n"
          "  --size WxH        model resolution (multiples of 14; bench default 518 wide, server warm-up 518x294)\n"
          "  --iters N         bench iterations (default 50)\n"
          "  --out FILE        bench: write normalised inverse depth as 16-bit PNG/PGM\n"
          "  --raw-out FILE    bench, vulkan: write the raw model output (float32, model size)\n"
          "                    (bench IMAGE may be a raw .rgba file of exactly --size WxH)\n"
          "  --no-dlss5-agent  do not auto-start/stop the DLSS5 helper (dlssnr-helper) for the dlss5 effect\n"
          "  --dlss5-agent-only  run only the DLSS5 helper agent (no depth model, no socket)\n"
          "  -v, --verbose\n");
}

int bench(Engine& e, const std::string& path, uint32_t w, uint32_t h, int iters, const std::string& out,
          const std::string& rawOut) {
  Image img;
  std::string err;
  if (path.size() > 5 && path.ends_with(".rgba")) {  // raw RGBA8 at exactly --size
    FILE* f = fopen(path.c_str(), "rb");
    if (!f || !w || !h) {
      fprintf(stderr, "refraktd: %s: cannot read (raw .rgba needs --size WxH)\n", path.c_str());
      if (f) fclose(f);
      return 1;
    }
    img.w = w, img.h = h;
    img.rgba.resize(size_t(w) * h * 4);
    size_t got = fread(img.rgba.data(), 1, img.rgba.size(), f);
    fclose(f);
    if (got != img.rgba.size()) {
      fprintf(stderr, "refraktd: %s: short file\n", path.c_str());
      return 1;
    }
  } else if (path == "synthetic") {  // no image needed: a smooth gradient with some structure
    img.w = 1280;
    img.h = 720;
    img.rgba.resize(size_t(img.w) * img.h * 4);
    for (uint32_t y = 0; y < img.h; ++y)
      for (uint32_t x = 0; x < img.w; ++x) {
        uint8_t* p = &img.rgba[(size_t(y) * img.w + x) * 4];
        p[0] = uint8_t(x * 255 / img.w);
        p[1] = uint8_t(y * 255 / img.h);
        p[2] = uint8_t(((x / 64 + y / 64) & 1) ? 200 : 60);
        p[3] = 255;
      }
  } else if (!loadImage(path, img, err)) {
    fprintf(stderr, "refraktd: %s: %s\n", path.c_str(), err.c_str());
    return 1;
  }
  if (!w && e.modelShape().fixed()) w = e.modelShape().w, h = h ? h : e.modelShape().h;
  if (!w) w = 518;
  if (!h) h = roundToMultiple(uint32_t(double(w) * img.h / img.w + 0.5), 14);
  auto small = resizeRgba8(img.rgba.data(), img.w, img.h, w, h);
  auto t0 = std::chrono::steady_clock::now();
  if (!e.prepare(w, h, err)) {
    fprintf(stderr, "refraktd: %s\n", err.c_str());
    return 1;
  }
  double warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::vector<uint16_t> depth(size_t(w) * h);
  std::vector<double> ms;
  RangeTracker rt;
  for (int i = 0; i < iters; ++i) {
    auto a = std::chrono::steady_clock::now();
    if (!e.runHost(small.data(), depth.data(), rt, err)) {
      fprintf(stderr, "refraktd: %s\n", err.c_str());
      return 1;
    }
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
  }
  std::sort(ms.begin(), ms.end());
  double sum = 0;
  for (double m : ms) sum += m;
  printf("refraktd bench: %s %ux%u -> %ux%u (model %ux%u), provider %s, warm-up %.0f ms\n", path.c_str(), img.w,
         img.h, w, h, e.modelWidth(), e.modelHeight(), e.providerName(), warm);
  printf("ms: mean %.2f  p50 %.2f  p90 %.2f  min %.2f  max %.2f  (%d iters)\n", sum / ms.size(),
         ms[ms.size() / 2], ms[ms.size() * 9 / 10], ms.front(), ms.back(), iters);
  if (!out.empty()) {
    if (!saveGrey16(out, depth.data(), w, h, halfToFloat, err)) {
      fprintf(stderr, "refraktd: %s\n", err.c_str());
      return 1;
    }
    printf("wrote %s\n", out.c_str());
  }
  if (!rawOut.empty()) {
    std::vector<float> raw;
    if (!e.lastRaw(raw)) {
      fprintf(stderr, "refraktd: --raw-out needs the vulkan provider\n");
      return 1;
    }
    FILE* f = fopen(rawOut.c_str(), "wb");
    if (!f || fwrite(raw.data(), 4, raw.size(), f) != raw.size()) {
      fprintf(stderr, "refraktd: cannot write %s\n", rawOut.c_str());
      if (f) fclose(f);
      return 1;
    }
    fclose(f);
    printf("wrote %s (%ux%u float32)\n", rawOut.c_str(), e.modelWidth(), e.modelHeight());
  }
  const std::string prof = e.profileReport();
  if (!prof.empty()) printf("per-op GPU time (last run):\n%s", prof.c_str());
  return 0;
}
int printProviders(const EngineOptions& o, bool measure) {
  printf("%s\n", Engine::probeProviders(o, measure).c_str());
  return 0;
}

volatile sig_atomic_t g_agentStop = 0;
void onAgentSignal(int) { g_agentStop = 1; }

int runAgentOnly() {
  struct sigaction sa{};
  sa.sa_handler = onAgentSignal;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGHUP, &sa, nullptr);
  fprintf(stderr, "refraktd: DLSS5 helper agent only\n");
  {
    Dlss5AgentThread agent(AgentOptions::fromEnv());
    while (!g_agentStop) usleep(200000);  // the signal may land on the agent thread
  }
  fprintf(stderr, "refraktd: agent stopped\n");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  EngineOptions o;
  std::string socketPath = defaultSocketPath(), benchImg, out, rawOut;
  bool listProviders = false, measure = false;
  uint32_t w = 0, h = 0;
  int iters = 50;
  bool agent = true, agentOnly = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        fprintf(stderr, "refraktd: %s needs a value\n", a.c_str());
        exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") o.model = next();
    else if (a == "--ort-lib") o.ortLib = next();
    else if (a == "--socket") socketPath = next();
    else if (a == "--cpu") o.cpu = true;
    else if (a == "--provider") o.provider = next();
    else if (a == "--providers") listProviders = true;
    else if (a == "--measure") measure = true;
    else if (a == "--raw-out") rawOut = next();
    else if (a == "--trt") o.trt = 1;
    else if (a == "--no-trt") o.trt = 0;
    else if (a == "--no-fp16") o.fp16 = false;
    else if (a == "--device") o.device = atoi(next());
    else if (a == "--bench") benchImg = next();
    else if (a == "--iters") iters = std::max(1, atoi(next()));
    else if (a == "--out") out = next();
    else if (a == "--no-dlss5-agent") agent = false;
    else if (a == "--dlss5-agent-only") agentOnly = true;
    else if (a == "--size") {
      if (sscanf(next(), "%ux%u", &w, &h) != 2) {
        fprintf(stderr, "refraktd: --size WxH\n");
        return 2;
      }
    } else if (a == "-v" || a == "--verbose") o.verbose = true;
    else if (a == "-h" || a == "--help") {
      usage();
      return 0;
    } else {
      fprintf(stderr, "refraktd: unknown option %s\n", a.c_str());
      usage();
      return 2;
    }
  }
  // DLSS5 helper agent (dlss5_agent.h): its own thread, independent of the
  // depth engine; stopped (and the helper it started maybe stopped) on exit.
  std::unique_ptr<Dlss5AgentThread> dlss5Agent;
  if (agentOnly) return runAgentOnly();
  if (o.model.empty()) o.model = defaultModelPath();
  else o.model = resolveModel(o.model);
  if (listProviders) return printProviders(o, measure);
  if (agent && benchImg.empty()) dlss5Agent = std::make_unique<Dlss5AgentThread>(AgentOptions::fromEnv());
  if (w && h) o.optW = w, o.optH = h;
  Engine engine;
  std::string err;
  if (!engine.init(o, err)) {
    fprintf(stderr, "refraktd: %s\n", err.c_str());
    return 1;
  }
  if (!benchImg.empty()) {
    engine.waitTrt();  // bench times the TensorRT session when there is one
    return bench(engine, benchImg, w, h, iters, out, rawOut);
  }
  if (!w && engine.modelShape().fixed()) w = engine.modelShape().w, h = engine.modelShape().h;
  return runServer(engine, socketPath, w ? w : 518, h ? h : 294, o.verbose);
}

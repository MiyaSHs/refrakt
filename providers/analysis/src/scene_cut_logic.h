// SPDX-License-Identifier: MIT-0
// CPU reference of shaders/scene_decide.comp (pure logic, unit tested).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace refrakt::analysis {

constexpr int kHistBins = 64;

struct SceneCutParams {
  float alpha = 0.15f;      // baseline histogram EMA rate
  float absThresh = 0.35f;  // absolute minimum distance for a cut
  float relK = 4.0f;        // distance must exceed relK * running mean distance
  float meanRate = 0.05f;   // running mean distance EMA rate
  float minGap = 8.0f;      // frames between two cuts
  float initMean = 0.02f;   // initial running mean distance
};

struct SceneCutState {
  std::array<float, kHistBins> baseline{};
  float meanDist = 0;
  float sinceCut = 0;
  bool initialized = false;
  float lastDist = 0;
};

inline int lumaBin(float l) {
  l = std::clamp(l, 0.0f, 1.0f);
  return std::min(static_cast<int>(l * kHistBins), kHistBins - 1);
}

// Returns true on a cut frame. `bins` are raw counts.
inline bool sceneCutStep(SceneCutState& st, const std::array<uint32_t, kHistBins>& bins,
                         const SceneCutParams& pc = {}) {
  uint64_t total = 0;
  for (auto b : bins) total += b;
  const float tot = static_cast<float>(std::max<uint64_t>(total, 1));
  std::array<float, kHistBins> p{};
  float sum = 0;
  for (int i = 0; i < kHistBins; ++i) {
    p[i] = static_cast<float>(bins[i]) / tot;
    const float b = st.initialized ? st.baseline[i] : p[i];
    sum += std::fabs(p[i] - b);
  }
  float d = 0.5f * sum;
  bool cut = false;
  const bool wasInit = st.initialized;
  if (!wasInit) {
    st.meanDist = pc.initMean;
    st.sinceCut = pc.minGap;
    st.initialized = true;
    d = 0;
  } else if (d > pc.absThresh && d > pc.relK * st.meanDist && st.sinceCut >= pc.minGap) {
    cut = true;
    st.sinceCut = 0;
  } else {
    st.meanDist += (d - st.meanDist) * pc.meanRate;
    st.sinceCut = std::min(st.sinceCut + 1.0f, 1.0e6f);
  }
  st.lastDist = d;
  for (int i = 0; i < kHistBins; ++i)
    st.baseline[i] = (cut || !wasInit) ? p[i] : st.baseline[i] + (p[i] - st.baseline[i]) * pc.alpha;
  return cut;
}

}  // namespace refrakt::analysis

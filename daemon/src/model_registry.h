// SPDX-License-Identifier: MIT-0
// Known depth models for refraktd. Files live in ~/.local/share/refrakt/models/
// and are fetched/exported by `refrakt-fetch-model <name>` (never in git).
// Only permissively licensed weights (Apache-2.0 / MIT) are listed.
// Keep in sync with daemon/data/refrakt-fetch-model.sh.
#pragma once
#include <cstring>
#include <string_view>

namespace refrakt::depthd {

struct ModelInfo {
  const char* name;     // registry name (refraktd --model NAME, refrakt-fetch-model NAME)
  const char* file;     // file name in the models dir
  const char* licence;  // weights licence
  const char* source;   // upstream weights
  const char* how;      // "download" (ready ONNX), "export" (ml/refrakt_ml/export_zoo.py) or "local"
                        // (trained on the user's own captures with ml/; never downloaded)
};

inline constexpr ModelInfo kModels[] = {
    {"da2-small", "depth-anything-v2-small.onnx", "Apache-2.0", "depth-anything/Depth-Anything-V2-Small",
     "download"},
    {"moge2-vits-normal", "moge-2-vits-normal-518x294.onnx", "MIT", "Ruicheng/moge-2-vits-normal", "export"},
    {"da3-small", "da3-small-518x294.onnx", "Apache-2.0", "depth-anything/DA3-SMALL", "export"},
    // refrakt's own student (DA2-Small fine-tuned on TF2 engine depth, ml/refrakt_ml/train.py), 518x294.
    {"refrakt-depth-tf2-v0", "refrakt-depth-tf2-v0.onnx", "Apache-2.0", "depth-anything/Depth-Anything-V2-Small",
     "local"},
    // Multi-game students (ml/refrakt_ml/train_multi.py + promote.py). Each promotion writes
    // refrakt-depth-vN.onnx / refrakt-depth-fast-vN.onnx (loadable by name: <models>/<name>.onnx) and points
    // these two symlinks at the latest best of its track: quality (DA2-S) and fast (pruned DA2-S).
    {"refrakt-depth-best", "refrakt-depth-best.onnx", "Apache-2.0", "depth-anything/Depth-Anything-V2-Small",
     "local"},
    {"refrakt-depth-fast", "refrakt-depth-fast.onnx", "Apache-2.0", "depth-anything/Depth-Anything-V2-Small",
     "local"},
};

inline const ModelInfo* findModel(std::string_view name) {
  for (const auto& m : kModels)
    if (name == m.name) return &m;
  // aliases
  if (name == "depth-anything-v2-small" || name == "da2") return &kModels[0];
  if (name == "moge2" || name == "moge-2-vits-normal") return &kModels[1];
  if (name == "da3" || name == "DA3-SMALL") return &kModels[2];
  if (name == "refrakt-tf2" || name == "tf2") return &kModels[3];
  return nullptr;
}

}  // namespace refrakt::depthd

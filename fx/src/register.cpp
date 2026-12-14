// SPDX-License-Identifier: MIT-0
// Registers one Effect factory per technique found under the shader roots.
#include "refrakt_fx/fx_effect.h"
#include "vk_bridge.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace refrakt::fx {

std::unique_ptr<Effect> makeFxEffect(TechniqueRef ref, const std::filesystem::path& root);

static std::mutex g_regMtx;
static std::vector<std::pair<std::filesystem::path, bool>> g_roots;  // registration order

// Every root registered so far (path, recursive), first registered first. The
// effects use them as include paths after their own root.
std::vector<std::pair<std::filesystem::path, bool>> registeredRoots() {
  std::lock_guard<std::mutex> lock(g_regMtx);
  return g_roots;
}

size_t registerEffects(const std::filesystem::path& root, bool recursive) {
  static std::set<std::string> done;
  std::lock_guard<std::mutex> lock(g_regMtx);
  if (root.empty()) return 0;
  bool known = false;
  for (const auto& r : g_roots) known |= r.first == root;
  if (!known) g_roots.emplace_back(root, recursive);
  size_t added = 0;
  // The same chain name from two roots: the first registered root wins (user
  // root, then bundled, then [fx] shader_dir / search_paths in order).
  for (auto& ref : scanTechniques(root, recursive)) {
    std::string name = ref.effectName();
    if (!done.insert(name).second) continue;
    refrakt::registerEffect(name, [ref, root]() { return makeFxEffect(ref, root); });
    ++added;
  }
  if (added) logf(LogLevel::Info, "fx: registered %zu ReShade technique(s) from %s", added, root.c_str());
  return added;
}

size_t registerEffects(const std::filesystem::path& root) { return registerEffects(root, true); }

namespace {
struct AutoRegister {
  AutoRegister() {
    if (const char* v = std::getenv("REFRAKT_FX_NO_AUTOREGISTER"); v && *v && *v != '0') return;
    registerEffects(defaultShaderRoot());
    if (auto b = bundledShaderRoot(); !b.empty()) registerEffects(b);
  }
} g_autoRegister;
}  // namespace

}  // namespace refrakt::fx

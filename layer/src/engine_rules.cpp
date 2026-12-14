// SPDX-License-Identifier: MIT-0
// Built-in engine profile rules: hashes and structural patterns only (no game shader
// code). How each rule was derived: docs/engine-profiles.md.
#include "engine_profile.h"

#include <vulkan/vulkan.h>

namespace refrakt::layer::eng {

const std::vector<ShaderRule>& builtinRules() {
  static const std::vector<ShaderRule> rules = [] {
    std::vector<ShaderRule> r;
    // Unreal 4/5 PostProcessTonemap (pixel shader variant): samples the 32^3 colour-grading LUT from
    // CombineLUTs (a 3D texture) with the LUT scale / offset literals 31/32 and 0.5/32. Palworld (UE5,
    // vkd3d-proton): 2 of 1262 modules match, both the first full-size draw into the backbuffer
    // after the scene; it ends the scene (post) and reads the HDR scene colour (tonemap).
    ShaderRule tm;
    tm.engine = Engine::Unreal;
    tm.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    tm.consts = {0.96875f, 0.015625f};
    tm.minImg3d = 1;
    tm.minReads = 2;
    tm.maxReads = 8;
    tm.fingerprint = true;
    tm.role = Role::ScenePost;
    tm.name = "ue-tonemap-post";
    r.push_back(tm);
    tm.role = Role::Tonemap;
    tm.name = "ue-tonemap";
    r.push_back(tm);
    // Unreal Slate element pixel shaders (UI): 1-2 texture reads, small, with the sRGB encode / decode
    // literals (12.92, 1.055, 0.055, 1/2.4). Palworld: 28 modules match; in a gameplay trace every
    // draw with them goes into the backbuffer or a widget render target, none into scene targets.
    ShaderRule ui;
    ui.engine = Engine::Unreal;
    ui.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    ui.consts = {12.92f, 1.055f, -0.055f, 0.416667f};
    ui.minReads = 1;
    ui.maxReads = 2;
    ui.maxWords = 2500;
    ui.role = Role::UiStart;
    ui.name = "ue-slate";
    r.push_back(ui);
    return r;
  }();
  return rules;
}

}  // namespace refrakt::layer::eng

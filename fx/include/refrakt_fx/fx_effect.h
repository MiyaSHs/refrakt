// SPDX-License-Identifier: MIT-0
// Vulkan Effect that runs one technique of a ReShade .fx file ("fx:<file>:<technique>").
#pragma once

#include "refrakt_fx/compiler.h"

#include <vulkan/vulkan.h>

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace refrakt {
class Effect;
}

namespace refrakt::fx {

// Scan `root` for .fx techniques and register one factory per technique with the
// core registry (refrakt::registerEffect). Idempotent per effect name. Also runs
// automatically at static-init for defaultShaderRoot() unless
// REFRAKT_FX_NO_AUTOREGISTER is set (needs link_whole). Returns the number of new effects.
size_t registerEffects(const std::filesystem::path& root = defaultShaderRoot());
// recursive=false: only root/*.fx (a ReShade EffectSearchPaths entry without "\**").
size_t registerEffects(const std::filesystem::path& root, bool recursive);

// Direct construction (no registry). nullptr if the name is malformed or the file is missing.
std::unique_ptr<refrakt::Effect> createEffect(std::string_view effectName,
                                              const std::filesystem::path& root = defaultShaderRoot());

// Extra preprocessor definitions applied to every .fx compile (e.g. from the ini).
// Changing them makes every FxEffect recompile on its next record().
void setGlobalDefines(std::map<std::string, std::string> defines);
uint64_t globalDefinesGeneration();
// Apply the [fx] section of refrakt.ini (Config::sections["fx"]): defines via
// definesFromFxSection(), per-file `defines.<file>`, `shader_dir` (extra
// root), `search_paths` (ReShade-style list, "dir/**" = recursive) and
// `texture_paths` (extra image search dirs). Call on every config (re)load;
// returns true if anything that needs a recompile changed.
bool applyFxConfig(const std::map<std::string, std::string>& fxSection);
// SPIR-V version of the .fx modules (CompileOptions::spirvVersion): 0 = auto
// (lowest the module allows, 1.0 for everything reshadefx emits today), or
// 0x10000..0x10300. Set from `[fx] spirv = 1.0|1.1|1.2|1.3|auto`;
// $REFRAKT_FX_SPIRV overrides both. Changing it recompiles like the defines.
void setSpirvTarget(uint32_t version);

// Optional overrides for function lookup (the layer can call these once at vkCreateDevice).
void setDeviceProcAddr(PFN_vkGetDeviceProcAddr);
void setPhysicalDeviceMemoryProperties(PFN_vkGetPhysicalDeviceMemoryProperties);

}  // namespace refrakt::fx

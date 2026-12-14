// SPDX-License-Identifier: MIT-0
// Named presets in ~/.config/refrakt/presets/<name>.ini. A preset has the same
// shape as refrakt.ini but only carries the look: [general] order + chain and the
// [effect.*] sections (plus the panel's [panel] list). Pure C++, no Qt.
#pragma once

#include "inidoc.h"

#include <optional>
#include <string>
#include <vector>

namespace refrakt::panel {

std::string configPath();   // $REFRAKT_CONFIG, $XDG_CONFIG_HOME/refrakt/refrakt.ini, ~/.config/...
std::string presetsDir();   // <dir of configPath()>/presets

// Allowed preset names: [A-Za-z0-9 _.-], 1..64 chars, not starting with '.'.
bool validPresetName(const std::string& name);

std::vector<std::string> listPresets(const std::string& dir = presetsDir());

// Extract the preset part of a config document.
IniDoc presetFromConfig(const IniDoc& config, const std::string& name);
// Apply a preset onto a config document: replaces order/chain, [panel] list and
// all [effect.*] sections; a preset with an [fx] section (imported ReShade
// preset) also replaces [fx] defines and adds its search paths. Other
// [general] keys (enabled, fps_limit, ...) stay.
void applyPreset(IniDoc& config, const IniDoc& preset);

bool readFile(const std::string& path, std::string* out);
// Atomic write (tmp + rename), creating parent directories.
bool writeFileAtomic(const std::string& path, const std::string& data);

bool savePreset(const IniDoc& config, const std::string& name, const std::string& dir = presetsDir());
std::optional<IniDoc> loadPreset(const std::string& name, const std::string& dir = presetsDir());
// Read-only presets shipped with refrakt: $REFRAKT_PRESETS_DIR (':'-separated),
// $XDG_DATA_HOME/refrakt/presets, <prefix>/share/refrakt/presets, /usr/share/refrakt/presets.
std::vector<std::string> systemPresetsDirs();
// User presets plus shipped ones (user wins on equal names), sorted.
std::vector<std::string> listAllPresets();
// User preset first, then the shipped ones.
std::optional<IniDoc> loadAnyPreset(const std::string& name);

bool deletePreset(const std::string& name, const std::string& dir = presetsDir());

}  // namespace refrakt::panel

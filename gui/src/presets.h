// SPDX-License-Identifier: MIT-0
// Named presets in ~/.config/refrakt/presets/<name>.ini. A preset has the same
// shape as refrakt.ini but only carries the look: [general] order + chain and the
// [effect.*] sections (plus the panel's [panel] list). Pure C++, no Qt.
#pragma once

#include "inidoc.h"

#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace refrakt::panel {

std::string configPath();   // $REFRAKT_CONFIG, $XDG_CONFIG_HOME/refrakt/refrakt.ini, ~/.config/...
std::string presetsDir();   // <dir of configPath()>/presets

// Allowed preset names: [A-Za-z0-9 _.()-], 1..64 chars, not starting with '.'.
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
// Built-in looks merged into others (2026-12-14; same table as the CLI's
// RETIRED_PRESETS): Photoreal -> Bodycam, Realism -> Natural, Realism-DLSS5 ->
// Natural (+ dlss5 option), Cinematic-GI / Film -> Cinematic, Competitive / Sharp ->
// Performance. Returns the replacement (case-insensitive), "" if `name` is not
// a retired look. Stale shipped copies of those files are ignored.
std::string retiredPresetTarget(const std::string& name);
// Looks shipped for developers only (Debug): left out of the picker.
bool hiddenPreset(const std::string& name);
// User presets plus shipped ones (user wins on equal names), sorted; stale
// shipped copies of retired looks are left out.
std::vector<std::string> listAllPresets();
// User preset first, then the shipped ones.
std::optional<IniDoc> loadAnyPreset(const std::string& name);

bool deletePreset(const std::string& name, const std::string& dir = presetsDir());

// ---- built-in looks and the save rules (pure, unit tested) ----------------------
// Built-in looks: every preset in a shipped dir plus "None" (the empty
// baseplate). They are read-only: never written, never shadowed by a user file.
inline constexpr const char* kNonePreset = "None";
std::vector<std::string> builtinPresets();
// The built-in `name` refers to (case-insensitive, trimmed), "" if none.
std::string builtinMatch(const std::string& name, const std::vector<std::string>& builtins);

struct SaveCheck {
    bool ok = false;          // Save allowed
    bool overwrite = false;   // replaces the user preset `existing`
    std::string existing;     // that preset's current file name (case may differ)
    std::string message;      // inline note: refusal reason or "Will replace <name>"; "" when new
};
// Save rules: invalid or built-in names are refused ("<Name> is a built-in look:
// choose another name"); a user preset of that name (case-insensitive) is
// replaced; anything else is a new preset.
SaveCheck checkSaveName(const std::string& name, const std::vector<std::string>& userPresets,
                        const std::vector<std::string>& builtins);
// Name the Save dialog starts with: the current user preset's own name, "<Name>
// (custom)" for a built-in, "" when no look is selected.
std::string defaultSaveName(const std::string& current, bool currentIsBuiltin);
// Writes the user preset after checkSaveName() (refuses what it refuses);
// removes a same-name file in another case so there is no twin.
bool saveUserPreset(const IniDoc& config, const std::string& name, const std::vector<std::string>& builtins,
                    const std::string& dir = presetsDir());

// ---- optional heavy parts ([preset] section; same rules as the CLI) ------------
//   [preset]
//   optional = refrakt_ssgi, dlss5
//   label.refrakt_ssgi = Bounced light (SSGI)
//   needs.refrakt_ssgi = depth             ; depth | nvidia | dlss5, comma list
//   default.refrakt_ssgi = 1
//   fallback.refrakt_ssgi = refrakt_gtao   ; takes its place when off, else dropped
//   cost.refrakt_ssgi = 1080p 1.1 ms, 1440p 1.7 ms, 4K 3.2 ms
struct PresetOption {
    std::string id, label;
    std::vector<std::string> needs;
    bool def = false;
    std::string fallback;
    std::string cost;                            // as written
    std::vector<std::pair<int, double>> costs;   // {output height, ms}
};
std::vector<PresetOption> presetOptions(const IniDoc& preset);
// "1080p 1.1 ms, 4K 3.2 ms" -> {{1080, 1.1}, {2160, 3.2}}
std::vector<std::pair<int, double>> parseOptionCost(const std::string& text);
// The declared cost nearest to `height` (1080 when <= 0); < 0 when none declared.
double costForHeight(const std::vector<std::pair<int, double>>& costs, int height);
// Option id for a name or alias ("ssgi" = "refrakt_ssgi"), case-insensitive; "" if none.
std::string resolveOption(const std::string& name, const std::vector<PresetOption>& opts);
// Retired looks that now mean "base look + this part": Realism-DLSS5 -> dlss5,
// Cinematic-GI -> refrakt_ssgi.
std::vector<std::string> retiredPresetOptions(const std::string& name);

struct OptionCaps {
    bool depth = true, nvidia = true, dlss5 = true;   // unknown = available
};
// "" when available, else the short reason ("needs an NVIDIA GPU", "needs the
// DLSS 5 runtime", "needs depth (AI depth off)").
std::string optionUnavailableReason(const PresetOption& o, const OptionCaps& caps);
// Enabled set: `with` / `without` (explicit) > `remembered` ([panel] options.<Preset>,
// present = explicit even when empty) > default.X. Unavailable parts are off
// unless in `with` (fail-open).
std::set<std::string> enabledOptions(const std::vector<PresetOption>& opts,
                                     const std::optional<std::string>& remembered, const OptionCaps& caps,
                                     const std::vector<std::string>& with = {},
                                     const std::vector<std::string>& without = {});
// Full chain with every part that is off replaced by its fallback or removed.
std::vector<std::string> effectiveChain(const std::vector<std::string>& chain,
                                        const std::vector<PresetOption>& opts,
                                        const std::set<std::string>& enabled);
// applyPreset() with the optional parts resolved: the chain written is the
// effective chain; [preset] is never copied.
void applyPreset(IniDoc& config, const IniDoc& preset, const std::set<std::string>& enabled);
// The chain a preset gives for `enabled` (no optional parts: its own chain).
std::vector<std::string> presetChain(const IniDoc& preset, const std::set<std::string>& enabled);

}  // namespace refrakt::panel

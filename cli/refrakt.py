#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""refrakt command line tool.

Stdlib only. Installed as ~/.local/bin/refrakt.

Subcommands: run, inject, play, games, dlss5, on, off, status, config
get/set/edit, effects list, order auto|manual|show, install, uninstall, setup,
bench-latency (games/play/dlss5 live in refrakt_games.py, setup in refrakt_setup.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

VERSION = "0.0.1"

# Environment the refrakt layer is enabled by. Only the gamescope process gets
# these; the game (gamescope's child) has them removed again with `env -u`.
LAYER_ENABLE_VAR = "REFRAKT"            # implicit layer enable_environment
LAYER_MODE_VAR = "REFRAKT_MODE"         # post | injector | off
FPS_OVERRIDE_VAR = "REFRAKT_FPS_LIMIT"  # per-run override of general.fps_limit
LL_OVERRIDE_VAR = "REFRAKT_LOW_LATENCY"  # per-run override of general.low_latency
PROFILE_VAR = "REFRAKT_PROFILE"         # per-game profile id (profiles/<id>.ini)
# Loader variables we may set for development builds (layer not installed).
LOADER_VARS = ("VK_ADD_IMPLICIT_LAYER_PATH", "VK_LOADER_LAYERS_ENABLE")
SMOOTH_MOTION_VAR = "NVPRESENT_ENABLE_SMOOTH_MOTION"
# refrakt's patched gamescope (patches/gamescope/0001): wake the nested composite
# this many microseconds earlier (0 = stock behaviour, patch default 6000).
GS_LEAD_VAR = "gamescope_nested_vblank_lead_us"
GS_OUTPUT_GBM_VAR = "gamescope_refrakt_output_gbm"
# Variables that Vulkan layers loaded into the *gamescope* process setenv() at
# vkCreateInstance time; gamescope spawns the game after that, so they would leak
# into the game (refrakt's DLSS effect: __NGX_CONF_FILE pointing at our runtime
# dir; dlss5all's host layer: DLSSNR_LAYER_OBJECT with a host path that does
# not exist inside a flatpak sandbox). Stripped from the child unless the user
# had them set already.
LAYER_LEAK_VARS = ("__NGX_CONF_FILE", "DLSSNR_LAYER_OBJECT")
# flatpak apps that allow one instance only: a second `flatpak run` aborts
# ("An instance of Sober is already running") or SIGSEGVs in its loader.
SINGLE_INSTANCE_APPS = ("org.vinegarhq.Sober",)
SINGLE_INSTANCE_WAIT_S = 15.0

LAYER_LIB = "libVkLayer_refrakt.so"
# Effect hook inside the patched gamescope's own composite (patches/gamescope/0002):
# gamescope dlopen()s this library when GS_HOOK_VAR names it. Works with
# `--backend wayland` and DRM; the layer needs `--backend sdl`.
GS_HOOK_LIB = "librefrakt_gamescope.so"
GS_HOOK_VAR = "REFRAKT_GS_HOOK"
GS_HOOK_SYMBOL = b"refrakt_gs_process"
LAYER_MANIFEST = "refrakt.json"
LAYER_NAME_DEFAULT = "VK_LAYER_REFRAKT_post_process"
PANEL_DESKTOP = "refrakt-panel.desktop"
LOW_LATENCY_MODES = ("auto", "off", "limiter", "nv_sleep")
# Never load the layer into this app's process (post mode via gamescope is fine).
INJECT_DENY = "org.vinegarhq.Sober"
# Forced on every game refrakt launches (run, inject, play), no opt-out; see
# docs/latency-results.md "Game environment" for the audit.
GAME_ENV = {
    "PROTON_ENABLE_NVAPI": "1",        # Proton: dxvk-nvapi (DLSS, Reflex) for D3D games
    "DXVK_ENABLE_NVAPI": "1",          # DXVK reports the real NVIDIA GPU (needed for nvapi/DLSS)
    "PROTON_ENABLE_NGX_UPDATER": "1",  # Proton: NVIDIA's DLSS DLL updates (game prefix only)
    "DXVK_NVAPI_VKREFLEX": "1",        # Proton's vkreflex layer: NvAPI Reflex in Vulkan games
}
# Newest DLSS models for games with their own DLSS under Proton: dxvk-nvapi DRS
# overrides (names checked against dxvk-nvapi in GE-Proton 11-11, CachyOS Proton
# and Proton Experimental). With PROTON_ENABLE_NGX_UPDATER the driver's newest
# DLSS DLLs replace the game's; these pick the latest preset of each model.
# Opt-out only per game in data/game_hints.json ("no_dlss_override": true).
# The *_OVERRIDE=on switches let the driver's DLLs replace the game's (settings
# alone don't override NGX snippets, dxvk-nvapi wiki "Passing driver settings").
# Frame generation: only acts in games that enable DLSS-FG themselves; then
# dynamic multi frame generation picks the multiplier (up to the max the GPU
# allows) to reach NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE (game_env sets it to the
# display refresh when known, else the driver's "auto").
DLSS_ENV = {
    "DXVK_NVAPI_DRS_NGX_DLSS_SR_OVERRIDE": "on",
    "DXVK_NVAPI_DRS_NGX_DLSS_RR_OVERRIDE": "on",
    "DXVK_NVAPI_DRS_NGX_DLSS_FG_OVERRIDE": "on",
    "DXVK_NVAPI_DRS_NGX_DLSS_SR_OVERRIDE_RENDER_PRESET_SELECTION": "render_preset_latest",
    "DXVK_NVAPI_DRS_NGX_DLSS_RR_OVERRIDE_RENDER_PRESET_SELECTION": "render_preset_latest",
    "DXVK_NVAPI_DRS_NGX_DLSS_FG_OVERRIDE_RENDER_PRESET_SELECTION": "render_preset_latest",
    "DXVK_NVAPI_DRS_NGX_DLSSG_MODE": "dynamic",
    "DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_MULTI_FRAME_COUNT_MAX": "max",
    "DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE": "auto",
}
# Smooth Motion is a fixed 2x: cap the game at refresh / 2 so every generated
# frame lands on a refresh (docs/latency-results.md).
SMOOTH_MOTION_DIVISOR = 2


def smooth_motion_cap(refresh: float | None) -> float | None:
    """Game fps cap for NVIDIA Smooth Motion at display refresh `refresh`."""
    if not refresh or refresh <= 0:
        return None
    return round(refresh / SMOOTH_MOTION_DIVISOR, 3)


def _cfg_fps(cfg: dict[str, str]) -> float:
    try:
        return max(0.0, float(cfg.get("fps_limit", "0").split(";")[0].strip() or 0))
    except ValueError:
        return 0.0


def game_hints() -> dict[str, dict]:
    """Per-game entries of data/game_hints.json (shipped read-only) by profile id:
    a game keyed by Steam AppID is steam_<appid>, its "exe" names also map to it."""
    try:
        db = _games_module().load_hints()
    except Exception:  # noqa: BLE001 - hints are advisory
        return {}
    out: dict[str, dict] = {}
    games = db.get("games") if isinstance(db, dict) else None
    for key, entry in (games or {}).items():
        if not isinstance(entry, dict):
            continue
        out[f"steam_{key}" if str(key).isdigit() else str(key)] = entry
        for exe in entry.get("exe") or []:
            out.setdefault(str(exe), entry)
    return out


# Injector mode only: vkd3d-proton must hand the pipelines real SPIR-V. With
# VK_EXT_shader_module_identifier it creates cached pipelines from a module
# identifier alone, so the injector's engine-profile shader rules (and the
# shader dump) never see the shader (found in Cyberpunk 2077, docs/engine-profiles.md).
INJECT_VKD3D_DISABLE = "VK_EXT_shader_module_identifier"


def inject_env(inherited: dict[str, str] | None = None) -> dict[str, str]:
    """Extra game environment in injector mode (VKD3D_DISABLE_EXTENSIONS, merged with the user's)."""
    inherited = os.environ if inherited is None else inherited
    have = [x for x in inherited.get("VKD3D_DISABLE_EXTENSIONS", "").split(",") if x]
    if INJECT_VKD3D_DISABLE not in have:
        have.append(INJECT_VKD3D_DISABLE)
    return {"VKD3D_DISABLE_EXTENSIONS": ",".join(have)}


def game_env(profile: str | None, refresh: float | None = None) -> dict[str, str]:
    """Forced game environment (GAME_ENV + DLSS_ENV) minus per-game exclusions;
    dynamic frame generation targets `refresh` when known."""
    env = dict(GAME_ENV)
    hint = game_hints().get(profile or "", {})
    if not hint.get("no_dlss_override"):
        env.update(DLSS_ENV)
        if refresh and refresh > 0:
            env["DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE"] = str(int(round(refresh)))
    return env
RECORD_VAR = "REFRAKT_RECORD"              # training-data recorder output dir (injector mode)
RECORD_EVERY_VAR = "REFRAKT_RECORD_EVERY"  # seconds between captures

DEFAULT_CONFIG = """\
; SPDX-License-Identifier: MIT-0
; refrakt configuration. The layer hot-reloads this file (mtime, 1 s).
[general]
enabled = true
order = auto            ; or manual
chain = sharpen, vignette
fps_limit = 0
low_latency = auto      ; auto | off | limiter | nv_sleep (auto: injector -> nv_sleep or limiter, post -> off)
smooth_motion = false   ; read by the CLI only
nested_vblank_lead_us = 6000  ; refrakt run: gamescope frame lead (0 = off), CLI only

[dlss5]
auto_start = true       ; refraktd starts/stops dlssnr-helper while dlss5 is in the chain

[effect.sharpen]
strength = 0.5

[effect.vignette]
"""

SCRIPT_PATH = Path(__file__).resolve()
SOURCE_ROOT = SCRIPT_PATH.parent.parent  # valid when run from the repo


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------

def _xdg(var: str, default: str) -> Path:
    v = os.environ.get(var)
    return Path(v) if v else Path.home() / default


def config_path() -> Path:
    override = os.environ.get("REFRAKT_CONFIG")
    if override:
        return Path(override)
    return _xdg("XDG_CONFIG_HOME", ".config") / "refrakt" / "refrakt.ini"


def runtime_dir() -> Path:
    v = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(v) / "refrakt"


def background_process() -> bool:
    """$REFRAKT_BACKGROUND=1: capture/background instance, not the user's game."""
    return os.environ.get("REFRAKT_BACKGROUND", "") not in ("", "0")


def stats_dir() -> Path:
    """Where stats.json/session.json go (core statsDir()): $REFRAKT_STATS_DIR;
    background processes get runtime_dir()/background/<pid> so they never
    replace the user's game in the panel; else runtime_dir()."""
    v = os.environ.get("REFRAKT_STATS_DIR")
    if v:
        return Path(v)
    if background_process():
        return runtime_dir() / "background" / str(os.getpid())
    return runtime_dir()


def data_home() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def install_paths() -> dict[str, Path]:
    home = Path.home()
    return {
        "bin": home / ".local/bin",
        "lib": home / ".local/lib/refrakt",
        "layer_manifest_dir": data_home() / "vulkan/implicit_layer.d",
        "share": data_home() / "refrakt",
        "applications": data_home() / "applications",
        "fish": data_home() / "fish/vendor_completions.d",
        "zsh": data_home() / "zsh/site-functions",
        "systemd_user": Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "systemd/user",
    }


# --------------------------------------------------------------------------
# INI editing (comment/format preserving, pure functions, unit tested)
# --------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:[;#].*)?$")
_KEY_RE = re.compile(r"^(\s*)([^=;#\s][^=]*?)(\s*=\s*)(.*?)(\s*)$")


def _strip_comment(value: str) -> str:
    # inline comments start with ';' or '#' preceded by whitespace
    m = re.search(r"\s[;#]", value)
    return (value[: m.start()] if m else value).strip()


def split_key(dotted: str) -> tuple[str, str]:
    """'general.enabled' -> ('general','enabled'); 'effect.sharpen.strength'
    -> ('effect.sharpen','strength'). A bare key means section general."""
    if "." not in dotted:
        return "general", dotted
    sec, key = dotted.rsplit(".", 1)
    return sec, key


def ini_parse(text: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    sec = ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in ";#":
            continue
        m = _SECTION_RE.match(line)
        if m:
            sec = m.group(1).strip()
            out.setdefault(sec, {})
            continue
        m = _KEY_RE.match(line)
        if m:
            out.setdefault(sec, {})[m.group(2).strip()] = _strip_comment(
                m.group(4) + m.group(5))
    return out


def ini_get(text: str, section: str, key: str) -> str | None:
    return ini_parse(text).get(section, {}).get(key)


def ini_set(text: str, section: str, key: str, value: str) -> str:
    """Set key in section, keeping comments and layout. Adds the section at
    the end if it does not exist."""
    lines = text.splitlines()
    cur = None
    sec_found = False
    last_in_sec = -1
    for i, line in enumerate(lines):
        m = _SECTION_RE.match(line)
        if m:
            cur = m.group(1).strip()
            if cur == section:
                sec_found = True
                last_in_sec = i
            continue
        if cur != section:
            continue
        if line.strip():
            last_in_sec = i
        km = _KEY_RE.match(line)
        if km and km.group(2).strip() == key:
            rest = km.group(4) + km.group(5)
            cm = re.search(r"\s+[;#].*$", rest)
            comment = cm.group(0) if cm else ""
            lines[i] = f"{km.group(1)}{km.group(2)}{km.group(3)}{value}{comment}"
            return "\n".join(lines) + "\n"
    if sec_found:
        lines.insert(last_in_sec + 1, f"{key} = {value}")
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"[{section}]")
        lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


def ini_remove_section(text: str, section: str) -> str:
    """Drop every [section] block (header + keys + comments up to the next header)."""
    out: list[str] = []
    skip = False
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            skip = m.group(1).strip() == section
        if not skip:
            out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n"


def ini_remove_key(text: str, section: str, key: str) -> str:
    out: list[str] = []
    cur = ""
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            cur = m.group(1).strip()
        else:
            km = _KEY_RE.match(line)
            if cur == section and km and km.group(2).strip() == key:
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def parse_bool(v: str | None, default: bool = False) -> bool:
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def parse_list(v: str | None) -> list[str]:
    if not v:
        return []
    return [x.strip() for x in v.split(",") if x.strip()]


def read_config_text() -> str:
    p = config_path()
    try:
        return p.read_text()
    except FileNotFoundError:
        return DEFAULT_CONFIG


def write_config_text(text: str) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".ini.tmp")
    tmp.write_text(text)
    os.replace(tmp, p)  # atomic, so the layer never reads half a file


def config_set(dotted: str, value: str) -> None:
    sec, key = split_key(dotted)
    write_config_text(ini_set(read_config_text(), sec, key, value))


# --------------------------------------------------------------------------
# presets (same files and rules as refrakt-panel, gui/src/presets.cpp)
# --------------------------------------------------------------------------

_PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9 _.()\-]{1,64}$")
# "None" (empty chain, the baseplate) is always a built-in look, shipped or not.
BUILTIN_ALWAYS = ("None",)
# Built-in looks merged into others (2026-12-14). An old name in a config, a
# games.ini entry or on the command line picks the replacement with a note;
# stale copies of the old files in a shared presets dir (older installs) are
# ignored, and `refrakt install` removes them. A user's own preset with one
# of these names still wins.
RETIRED_PRESETS = {
    "Photoreal": "Bodycam",
    "Realism": "Natural",
    "Realism-DLSS5": "Natural",
    "Cinematic-GI": "Cinematic",
    "Film": "Cinematic",
    "Competitive": "Performance",
    "Sharp": "Performance",
}
# Shipped but left out of `refrakt preset list` (and the panel's picker) unless
# --all: developer views.
HIDDEN_PRESETS = ("Debug",)


def retired_preset(name: str) -> str | None:
    """The look a retired built-in name now maps to (case-insensitive), else None."""
    low = name.strip().lower()
    for old, new in RETIRED_PRESETS.items():
        if old.lower() == low:
            return new
    return None


# Optional heavy parts of a look ([preset] section of a preset file; same
# rules as the panel, gui/src/presets.cpp):
#   [preset]
#   optional = refrakt_ssgi, dlss5        ; chain entries the user may leave out
#   label.refrakt_ssgi = Bounced light (SSGI)
#   needs.refrakt_ssgi = depth            ; depth | nvidia | dlss5 (comma list)
#   default.refrakt_ssgi = 1
#   fallback.refrakt_ssgi = refrakt_gtao  ; takes its place when off (else dropped)
#   cost.refrakt_ssgi = 1080p 1.1 ms, 1440p 1.7 ms, 4K 3.2 ms
# Enabled set: --with/--without > [panel] options.<Preset> (the remembered
# choice, a comma list of enabled ids) > default.X; an option whose needs this
# machine lacks is off unless asked for explicitly (then a warning: the effect
# skips itself, fail-open).
OPTION_NEEDS = ("depth", "nvidia", "dlss5")
# Retired "-GI" / "-DLSS5" looks: their base look with that part switched on.
RETIRED_OPTIONS = {"Realism-DLSS5": ["dlss5"], "Cinematic-GI": ["refrakt_ssgi"]}


def retired_options(name: str) -> list[str]:
    low = name.strip().lower()
    for old, opts in RETIRED_OPTIONS.items():
        if old.lower() == low:
            return list(opts)
    return []


_COST_RE = re.compile(r"(\d+)\s*([pPkK])\s+(\d+(?:\.\d+)?)\s*ms")


def parse_option_cost(text: str) -> dict[int, float]:
    """'1080p 1.1 ms, 1440p 1.7 ms, 4K 3.2 ms' -> {1080: 1.1, 1440: 1.7, 2160: 3.2}."""
    out: dict[int, float] = {}
    for num, unit, ms in _COST_RE.findall(text or ""):
        h = int(num)
        if unit in "kK":
            h = {4: 2160, 8: 4320, 2: 1440, 5: 2880}.get(h, h * 540)
        out[h] = float(ms)
    return out


def cost_for_height(costs: dict[int, float], height: int | None) -> float | None:
    """The declared cost nearest to an output height (1080p when unknown)."""
    if not costs:
        return None
    h = height or 1080
    return costs[min(costs, key=lambda k: (abs(k - h), k))]


def preset_options(preset_text: str) -> list[dict]:
    """[preset] optional parts in chain order: {id, label, needs, default, fallback, cost, costs}."""
    pre = ini_parse(preset_text).get("preset", {})
    out = []
    for oid in parse_list(pre.get("optional")):
        needs = [n.strip().lower() for n in parse_list(pre.get(f"needs.{oid}"))]
        out.append({"id": oid, "label": pre.get(f"label.{oid}") or oid, "needs": needs,
                    "default": (pre.get(f"default.{oid}") or "0").strip().lower() in ("1", "true", "yes", "on"),
                    "fallback": (pre.get(f"fallback.{oid}") or "").strip() or None,
                    "cost": pre.get(f"cost.{oid}") or "",
                    "costs": parse_option_cost(pre.get(f"cost.{oid}") or "")})
    return out


def resolve_option(name: str, options: list[dict]) -> str | None:
    """Option id for a name or alias (case-insensitive; 'ssgi' = 'refrakt_ssgi')."""
    low = name.strip().lower()
    for o in options:
        oid = o["id"].lower()
        if low in (oid, oid.removeprefix("refrakt_")) or "refrakt_" + low == oid:
            return o["id"]
    return None


def dlss5_runtime() -> tuple[bool, str]:
    """dlssnr-helper installed and an nvngx_dlssnr.dll runtime present (refrakt's
    NVIDIA file store, or the helper's own imported binaries)."""
    helper = shutil.which("dlssnr-helper")
    if not helper:
        loc = Path.home() / ".local/bin/dlssnr-helper"
        helper = str(loc) if loc.is_file() and os.access(loc, os.X_OK) else None
    if helper is None:
        return False, "needs the DLSS 5 helper"
    store = Path(os.environ.get("REFRAKT_NVIDIA_STORE") or data_home() / "refrakt/nvidia")
    dlls = list((store / "dlssnr").glob("*/nvngx_dlssnr.dll")) if (store / "dlssnr").is_dir() else []
    dlls.append(data_home() / "dlssnr/binaries/nvngx_dlssnr.dll")
    if not any(p.is_file() for p in dlls):
        return False, "needs the DLSS 5 runtime"
    return True, ""


def option_caps(g: dict | None = None) -> dict:
    """What optional parts can use here: {depth, depth_reason, nvidia, nvidia_reason,
    dlss5, dlss5_reason}. $REFRAKT_GPU_VENDOR mocks the GPU, $REFRAKT_DLSS5_RUNTIME=0/1
    the DLSS 5 runtime (tests)."""
    g = g or gpu_capabilities()
    caps = {"depth": bool(g["ai_depth"]), "depth_reason": "" if g["ai_depth"] else "needs depth (AI depth off)",
            "nvidia": bool(g["nvidia"]), "nvidia_reason": "" if g["nvidia"] else "needs an NVIDIA GPU"}
    mock = os.environ.get("REFRAKT_DLSS5_RUNTIME")
    if not caps["nvidia"]:
        caps["dlss5"], caps["dlss5_reason"] = False, "needs an NVIDIA GPU"
    elif mock is not None:
        ok = mock.strip() not in ("", "0")
        caps["dlss5"], caps["dlss5_reason"] = ok, "" if ok else "needs the DLSS 5 runtime"
    else:
        caps["dlss5"], caps["dlss5_reason"] = dlss5_runtime()
    return caps


def option_available(needs: list[str], caps: dict) -> tuple[bool, str]:
    for n in needs:
        if n in OPTION_NEEDS and not caps.get(n, True):
            return False, caps.get(f"{n}_reason") or f"needs {n}"
    return True, ""


def enabled_options(options: list[dict], *, remembered: str | None = None,
                    with_: list[str] | None = None, without: list[str] | None = None,
                    caps: dict | None = None) -> tuple[set[str], list[str]]:
    """(enabled ids, warnings). `with_`/`without` are resolved ids."""
    ids = {o["id"] for o in options}
    if remembered is not None:
        on = {x for x in (resolve_option(n, options) for n in parse_list(remembered)) if x}
    else:
        on = {o["id"] for o in options if o["default"]}
    explicit_on = set(with_ or [])
    warnings: list[str] = []
    if caps is not None:
        for o in options:
            ok, why = option_available(o["needs"], caps)
            if not ok:
                if o["id"] in explicit_on:
                    warnings.append(f"{o['label']}: {why}; left on, it is skipped while unavailable")
                else:
                    on.discard(o["id"])
    on |= explicit_on
    on -= set(without or [])
    return on & ids, warnings


def effective_chain(chain: list[str], options: list[dict], enabled: set[str]) -> list[str]:
    """The full chain with every optional part that is off replaced by its
    fallback (if declared) or removed."""
    by_id = {o["id"]: o for o in options}
    out: list[str] = []
    for e in chain:
        o = by_id.get(e)
        if o is not None and e not in enabled:
            if o["fallback"] and o["fallback"] not in out:
                out.append(o["fallback"])
            continue
        if e not in out:
            out.append(e)
    return out


def presets_dirs() -> list[Path]:
    """User presets first (next to refrakt.ini), then the shared ones."""
    dirs = [config_path().parent / "presets"]
    for d in os.environ.get("REFRAKT_PRESETS_DIR", "").split(":"):
        if d:
            dirs.append(Path(d))
    dirs.append(data_home() / "refrakt" / "presets")
    dirs += [Path("/usr/local/share/refrakt/presets"), Path("/usr/share/refrakt/presets")]
    src = SOURCE_ROOT / "data" / "presets"
    if src.is_dir():
        dirs.append(src)
    return dirs


def builtin_presets() -> list[str]:
    """Names of the shipped (read-only) looks: every preset in a shared dir
    (presets_dirs()[1:]) plus "None". Built-ins are never written or shadowed."""
    names: set[str] = set(BUILTIN_ALWAYS)
    for d in presets_dirs()[1:]:
        try:
            for f in d.iterdir():
                if f.suffix == ".ini" and f.is_file() and _PRESET_NAME_RE.match(f.stem) \
                        and f.stem not in RETIRED_PRESETS:
                    names.add(f.stem)
        except OSError:
            continue
    return sorted(names)


def builtin_match(name: str, builtins: list[str] | None = None) -> str | None:
    """The built-in look `name` refers to (case-insensitive), else None."""
    low = name.strip().lower()
    for b in builtins if builtins is not None else builtin_presets():
        if b.lower() == low:
            return b
    return None


def list_presets() -> list[str]:
    names: set[str] = set()
    for i, d in enumerate(presets_dirs()):
        try:
            for f in d.iterdir():
                if f.suffix == ".ini" and f.is_file() and _PRESET_NAME_RE.match(f.stem) \
                        and not f.stem.startswith("."):
                    if i > 0 and f.stem in RETIRED_PRESETS:
                        continue  # stale shipped copy of a merged look
                    names.add(f.stem)
        except OSError:
            continue
    return sorted(names)


def find_preset(name: str, quiet: bool = False) -> Path | None:
    """A preset name (searched in presets_dirs) or a path to an .ini file."""
    p = Path(name).expanduser()
    if ("/" in name or name.endswith(".ini")) and p.is_file():
        return p
    if not _PRESET_NAME_RE.match(name) or name.startswith("."):
        return None
    dirs = presets_dirs()
    if name in RETIRED_PRESETS:
        # merged look: only a user's own preset of that name counts
        dirs = dirs[:1]
    # A built-in look always means the shipped file: a user copy under the same
    # name (older panels saved those) no longer shadows it.
    shipped = [d for d in dirs[1:] if (d / f"{name}.ini").is_file()]
    for d in shipped or dirs:
        f = d / f"{name}.ini"
        if f.is_file():
            return f
    new = retired_preset(name)
    if new is not None and (f := find_preset(new)) is not None:
        if not quiet:
            print(f"refrakt: note: the '{name}' look was merged into '{new}'; using {new}", file=sys.stderr)
        return f
    return None


# Availability: a preset whose chain uses an effect that is not installed (an
# fx: entry not under any shader root, e.g. a from-author pack not fetched yet
# or a curated entry left out after its compile check; a built-in this build
# lacks, e.g. dlss_dlaa without -Ddlss=enabled) is hidden by `refrakt preset
# list` and by the panel (which reads `refrakt preset list --json --all`) until
# the effect is there. This is the one place that rule lives.

def decode_fx_name(name: str) -> tuple[str, str] | None:
    """fx:<rel>:<Technique> -> (rel, technique), %-escapes decoded."""
    if not name.startswith("fx:"):
        return None
    rel, sep, tech = name[3:].rpartition(":")
    if not sep or not rel or not tech:
        return None
    return rel.replace("%20", " ").replace("%2C", ",").replace("%2c", ",").replace("%25", "%"), tech


class EffectInventory:
    """What is installed: built-in names from effects.json (None = unknown,
    then built-ins are never reported missing) and the .fx techniques under the
    shader roots (user root, bundled, [fx] shader_dir / search_paths)."""

    def __init__(self, builtins: set[str] | None, fx_index: dict[str, list[str]],
                 curated_ok: dict[str, set[str]] | None = None, cfg: dict | None = None):
        self.builtins = builtins
        self.fx_index = fx_index
        # {pack: set of installed curated .fx files}: a file of a curated entry that
        # was left out (compile check failed) may still be on disk; it is not installed
        self.curated_ok = curated_ok or {}
        self.cfg = cfg or {}
        self._extra: dict[tuple, dict[str, list[str]]] = {}

    @classmethod
    def load(cls, cfg: dict | None = None) -> "EffectInventory":
        eff = load_effects()
        builtins = {e["name"] for e in eff} if eff else None
        fx = _fx_module()
        cfg = cfg if cfg is not None else ini_parse(read_config_text())
        index, _ = fx.scan_roots(fx.fx_roots(cfg))
        curated: dict[str, set[str]] = {}
        try:
            for pack, ids in fx.installed_curated(fx.shader_root()).items():
                curated[pack] = {fx.CURATED[i]["file"] for i in ids if i in fx.CURATED}
        except (AttributeError, OSError):
            pass
        return cls(builtins, index, curated, cfg)

    def _index_for(self, preset: dict) -> dict[str, list[str]]:
        """The fx index plus the preset's own [fx] shader_dir / search_paths
        (an imported ReShade preset brings them; applying adds them)."""
        pfx = preset.get("fx", {})
        key = (pfx.get("shader_dir", ""), pfx.get("search_paths", ""))
        if not any(key):
            return self.fx_index
        if key not in self._extra:
            fx = _fx_module()
            roots = [r for r in fx.fx_roots({"fx": {"shader_dir": key[0], "search_paths": key[1]}})
                     if r not in fx.fx_roots(self.cfg)]
            extra, _ = fx.scan_roots(roots)
            self._extra[key] = {**extra, **self.fx_index}
        return self._extra[key]

    def missing(self, preset_text: str) -> list[str]:
        preset = ini_parse(preset_text)
        index = self._index_for(preset)
        out: list[str] = []
        for name in parse_list(preset.get("general", {}).get("chain")):
            ref = decode_fx_name(name)
            if ref is None:
                ok = self.builtins is None or name in self.builtins
            else:
                rel, tech = ref
                ok = tech in index.get(rel, [])
                parts = rel.split("/", 2)
                if ok and len(parts) == 3 and parts[0] in ("curated", "from-author") and parts[1] in self.curated_ok:
                    ok = parts[2] in self.curated_ok[parts[1]]
            if not ok and name not in out:
                out.append(name)
        return out


def preset_availability(names: list[str] | None = None,
                        inv: EffectInventory | None = None) -> dict[str, list[str]]:
    """{preset name: effects it uses that are not installed} ([] = available)."""
    inv = inv or EffectInventory.load()
    out: dict[str, list[str]] = {}
    for n in names if names is not None else list_presets():
        f = find_preset(n, quiet=True)
        try:
            out[n] = inv.missing(f.read_text()) if f else []
        except OSError:
            out[n] = []
    return out


def apply_preset(config_text: str, preset_text: str, enabled: set[str] | None = None) -> str:
    """Like the panel's applyPreset: order/chain/panel.list from the preset,
    every [effect.*] section replaced by the preset's. Optional parts
    ([preset] optional) not in `enabled` (None = their defaults) are left out
    of the chain or replaced by their fallback; [preset] is not copied."""
    pre = ini_parse(preset_text)
    cur = ini_parse(config_text)
    text = config_text
    g = pre.get("general", {})
    if "order" in g:
        text = ini_set(text, "general", "order", g["order"])
    chain = g.get("chain", "")
    opts = preset_options(preset_text)
    if opts:
        if enabled is None:
            enabled = {o["id"] for o in opts if o["default"]}
        chain = ", ".join(effective_chain(parse_list(chain), opts, enabled))
    text = ini_set(text, "general", "chain", chain)
    if "list" in pre.get("panel", {}):
        text = ini_set(text, "panel", "list", pre["panel"]["list"])
    elif "list" in cur.get("panel", {}):
        text = ini_remove_key(text, "panel", "list")
    for sec in cur:
        if sec.startswith("effect."):
            text = ini_remove_section(text, sec)
    for sec, kv in pre.items():
        if sec.startswith("effect."):
            for k, v in kv.items():
                text = ini_set(text, sec, k, v)
    # ReShade presets carry preprocessor defines and shader search paths
    # ([fx], written by `refrakt preset import`): their defines replace the
    # current ones, search paths are added. Presets without [fx] leave it alone.
    pfx = pre.get("fx")
    if pfx:
        for k in cur.get("fx", {}):
            if k == "defines" or k.startswith("defines."):
                text = ini_remove_key(text, "fx", k)
        for k, v in pfx.items():
            if k in ("search_paths", "texture_paths"):
                old = parse_list_keep(cur.get("fx", {}).get(k))
                v = ", ".join(old + [x for x in parse_list_keep(v) if x not in old])
            text = ini_set(text, "fx", k, v)
    return text


def parse_list_keep(v: str | None) -> list[str]:
    """Comma list without splitting on spaces (paths may contain them)."""
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def user_presets_dir() -> Path:
    return presets_dirs()[0]


def preset_name_from(path: Path) -> str:
    """A valid preset name (_PRESET_NAME_RE) from a ReShade preset file name."""
    n = re.sub(r"[^A-Za-z0-9 _.\-]+", "_", path.stem).strip(" .") or "ReShade"
    return n[:64]


def cmd_preset_import(a: argparse.Namespace) -> int:
    fx = _fx_module()
    src = Path(a.name).expanduser()
    if not src.is_file():
        die(f"{src}: no such file")
    name = a.as_name or preset_name_from(src)
    if not _PRESET_NAME_RE.match(name) or name.startswith("."):
        die(f"invalid preset name {name!r} (letters, digits, space, _ . -; max 64)")
    try:
        plan = fx.import_reshade(src, Path(a.reshade_ini).expanduser() if a.reshade_ini else None,
                                 ini_parse(read_config_text()))
    except OSError as e:
        die(f"{src}: {e}")
    if plan.get("reshade_ini"):
        print(f"refrakt: using {plan['reshade_ini']} (search paths, global defines)", file=sys.stderr)
    fx.report_import(plan, warn)
    if not plan["chain"]:
        warn("the preset enables no technique that was found; nothing imported")
        return 1
    text = fx.preset_text(plan, name, src.name)
    dest = user_presets_dir() / f"{name}.ini"
    ok = f"{len(plan['chain'])} technique(s)"
    if plan["missing"]:
        ok += f", {len(plan['missing'])} missing (see above; re-import after adding them)"
    if a.dry_run:
        print(f"# would write {dest} ({ok})")
        sys.stdout.write(text)
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".refrakt-tmp")
    tmp.write_text(text)
    os.replace(tmp, dest)
    print(f"refrakt: preset '{name}' written to {dest} ({ok})", file=sys.stderr)
    if a.apply:
        use_preset(name)
    return 0


def preset_from_config(config_text: str, name: str) -> str:
    """The look part of refrakt.ini, same shape as the panel's presetFromConfig:
    [general] order + chain, [panel] list and every [effect.*] section."""
    cur = ini_parse(config_text)
    g = cur.get("general", {})
    out = [f'; refrakt preset "{name}" (written by refrakt preset save)', "[general]",
           f"order = {g.get('order', 'auto')}", f"chain = {g.get('chain', '')}"]
    if "list" in cur.get("panel", {}):
        out += ["", "[panel]", f"list = {cur['panel']['list']}"]
    for sec, kv in cur.items():
        if sec.startswith("effect."):
            out += ["", f"[{sec}]"] + [f"{k} = {v}" for k, v in kv.items()]
    return "\n".join(out) + "\n"


def save_preset(name: str, *, dry_run: bool = False) -> int:
    """`refrakt preset save NAME`: store the current look as a user preset.
    Built-in names (case-insensitive, incl. None) are refused; an existing user
    preset of that name is replaced."""
    name = name.strip()
    if not _PRESET_NAME_RE.match(name) or name.startswith("."):
        print(f"refrakt: invalid preset name {name!r} (letters, digits, space, _ . - ( ); max 64)",
              file=sys.stderr)
        return 1
    b = builtin_match(name)
    if b:
        print(f"refrakt: {b} is a built-in look: choose another name", file=sys.stderr)
        return 1
    udir = user_presets_dir()
    # same name in another case: replace that file instead of adding a twin
    existing = None
    try:
        existing = next((f for f in udir.iterdir()
                         if f.suffix == ".ini" and f.stem.lower() == name.lower()), None)
    except OSError:
        pass
    dest = udir / f"{name}.ini"
    cfg = read_config_text()
    text = preset_from_config(cfg, name)
    if dry_run:
        print(f"# would write {dest}" + (f" (replacing {existing.stem})" if existing else ""))
        sys.stdout.write(text)
        return 0
    udir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".refrakt-tmp")
    tmp.write_text(text)
    os.replace(tmp, dest)
    if existing is not None and existing.name != dest.name:
        existing.unlink(missing_ok=True)
    write_config_text(ini_set(cfg, "panel", "preset", name))
    if existing is not None:
        print(f"refrakt: replaced {existing.stem} ({dest})", file=sys.stderr)
    else:
        print(f"refrakt: saved {name} ({dest})", file=sys.stderr)
    return 0


def preset_choice(name: str, preset_text: str, config_text: str, *, with_: list[str] | None = None,
                  without: list[str] | None = None, caps: dict | None = None,
                  engine_depth: bool = False) -> tuple[set[str] | None, list[dict], list[str], bool]:
    """(enabled optional ids or None without options, options, warnings, explicit).
    `with_`/`without` are names or aliases; unknown ones are an error (die)."""
    opts = preset_options(preset_text)
    if not opts:
        if with_ or without:
            warn(f"preset '{name}' has no optional parts; --with/--without ignored")
        return None, [], [], False
    def ids(names):
        out = []
        for n in names or []:
            for part in parse_list(n):
                r = resolve_option(part, opts)
                if r is None:
                    die(f"preset '{name}' has no optional part '{part}' "
                        f"(options: {', '.join(o['id'] for o in opts)})")
                out.append(r)
        return out
    wo = ids(without)
    w = [x for x in dict.fromkeys(ids(with_)) if x not in wo]
    explicit = bool(w or wo)
    remembered = ini_get(config_text, "panel", f"options.{name}")
    if caps is None:
        caps = option_caps()
        if engine_depth:
            caps.update(depth=True, depth_reason="")
    on, warns = enabled_options(opts, remembered=remembered, with_=w, without=wo, caps=caps)
    return on, opts, warns, explicit


def use_preset(name: str, *, dry_run: bool = False, with_: list[str] | None = None,
               without: list[str] | None = None, engine_depth: bool = False) -> None:
    """engine_depth: Inject mode, the game's own depth counts as depth for optional parts."""
    f = find_preset(name)
    if f is None:
        avail = ", ".join(list_presets()) or "none"
        die(f"preset '{name}' not found (available: {avail})")
    is_path = "/" in name or name.endswith(".ini")
    try:
        text = f.read_text()
        cfg = read_config_text()
        on, opts, warns, explicit = preset_choice(
            f.stem, text, cfg, with_=list(with_ or []) + (
                [] if is_path or f.stem.lower() == name.strip().lower() else retired_options(name)),
            without=without, engine_depth=engine_depth)
        for w in warns:
            warn(w)
        if on is not None and explicit and not is_path:
            # remember the explicit choice for this look (same key as the panel)
            cfg = ini_set(cfg, "panel", f"options.{f.stem}", ", ".join(o["id"] for o in opts if o["id"] in on))
        new = apply_preset(cfg, text, on)
        if not is_path:
            new = ini_set(new, "panel", "preset", f.stem)
        if opts:
            print("refrakt: optional parts: " + ", ".join(
                f"{o['id']} {'on' if o['id'] in on else 'off'}" for o in opts), file=sys.stderr)
    except OSError as e:
        die(f"cannot read preset {f}: {e}")
    miss = EffectInventory.load().missing(text)
    if miss:
        warn(f"preset '{f.stem}' uses effects that are not installed (skipped until they are): "
             f"{', '.join(miss)}; see `refrakt shaders update` / `refrakt fx sources`")
    if dry_run:
        print(f"# would apply preset {f} to {config_path()}")
        return
    write_config_text(new)
    print(f"refrakt: preset '{f.stem}' applied to {config_path()}", file=sys.stderr)


def cmd_shaders(a: argparse.Namespace) -> int:
    fx = _fx_module()
    if a.action == "status":
        return fx.shaders_status()
    if a.action == "list":
        if a.json:
            print(json.dumps(fx.curated_json(), indent=1))
            return 0
        return fx.shaders_status()
    bad = [n for n in a.names if n not in fx.known_update_names()]
    if bad:
        die(f"unknown source(s): {', '.join(bad)} (known: {', '.join(fx.UPSTREAM)}, curated, curated-all, "
            "curated packs and entries from `refrakt fx sources`)")
    msgs: list[str] = []
    log = msgs.append if a.quiet else (lambda m: print(f"refrakt: {m}", file=sys.stderr))
    ok = fx.update_all(list(a.names) or None, force=a.force, accepted=a.accept_licence, log=log)
    if not ok and a.quiet:
        for m in msgs:
            print(f"refrakt: {m}", file=sys.stderr)
    return 0 if ok else 1


PRESET_ACTIONS = ("list", "show", "apply", "save", "import")


def option_rows(preset_text: str, caps: dict, config_text: str | None = None,
                name: str = "", height: int | None = None) -> list[dict]:
    """JSON rows for a preset's optional parts: {id, label, needs, default, fallback,
    cost, cost_ms (for `height`, 1080p when unknown), available, reason, enabled}."""
    opts = preset_options(preset_text)
    remembered = ini_get(config_text, "panel", f"options.{name}") if config_text is not None and name else None
    on, _ = enabled_options(opts, remembered=remembered, caps=caps)
    rows = []
    for o in opts:
        ok, why = option_available(o["needs"], caps)
        rows.append({"id": o["id"], "label": o["label"], "needs": o["needs"], "default": o["default"],
                     "fallback": o["fallback"], "cost": o["cost"],
                     "cost_ms": cost_for_height(o["costs"], height), "available": ok, "reason": why,
                     "enabled": o["id"] in on})
    return rows


def _add_option_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--with", dest="with_", action="append", metavar="PARTS",
                   help="switch on optional parts of the preset (comma list, e.g. ssgi,dlss5)")
    p.add_argument("--without", action="append", metavar="PARTS",
                   help="leave optional parts of the preset out (comma list)")


def cmd_preset(a: argparse.Namespace) -> int:
    if a.action not in PRESET_ACTIONS:
        # `refrakt preset Cinematic --with ssgi` = `refrakt preset apply Cinematic ...`
        if a.name:
            die(f"unknown preset action '{a.action}' (one of: {', '.join(PRESET_ACTIONS)})")
        a.action, a.name = "apply", a.action
    if a.action != "apply" and (a.with_ or a.without):
        die("--with/--without go with `refrakt preset apply NAME`")
    if a.action == "import":
        if not a.name:
            die("usage: refrakt preset import FILE.ini [--reshade-ini ReShade.ini] [--name NAME] [--apply]")
        return cmd_preset_import(a)
    if a.action == "list":
        avail = preset_availability()
        if a.json:
            caps = None
            cfg = read_config_text()
            rows = []
            for n, miss in avail.items():
                if not (a.all or (not miss and n not in HIDDEN_PRESETS)):
                    continue
                f = find_preset(n, quiet=True)
                text = ""
                try:
                    text = f.read_text() if f else ""
                except OSError:
                    pass
                opts = []
                if "[preset]" in text:
                    caps = caps or option_caps()
                    opts = option_rows(text, caps, cfg, n)
                rows.append({"name": n, "available": not miss, "missing": miss,
                             "path": str(f or ""), "hidden": n in HIDDEN_PRESETS, "options": opts})
            print(json.dumps(rows, indent=1))
            return 0
        for n, miss in avail.items():
            if n in HIDDEN_PRESETS:
                if a.all:
                    print(f"{n}  (developer view, hidden)")
            elif not miss:
                print(n)
            elif a.all:
                print(f"{n}  (hidden: needs {', '.join(miss)})")
        return 0
    if not a.name:
        die(f"usage: refrakt preset {a.action} NAME")
    if a.action == "save":
        return save_preset(a.name, dry_run=a.dry_run)
    if a.action == "show":
        f = find_preset(a.name)
        if f is None:
            die(f"preset '{a.name}' not found")
        print(f"# {f}")
        text = f.read_text()
        print(text, end="")
        rows = option_rows(text, option_caps(), read_config_text(), f.stem) if "[preset]" in text else []
        if rows:
            print(f"\n# optional parts (refrakt preset apply {f.stem} --with/--without ID):")
            for r in rows:
                st = "on" if r["enabled"] else "off"
                av = "" if r["available"] else f", unavailable: {r['reason']}"
                print(f"#   {r['id']:<14} {st:<3} (default {'on' if r['default'] else 'off'}; "
                      f"{r['label']}; needs {', '.join(r['needs']) or '-'}; {r['cost'] or 'cost unknown'}{av})")
        return 0
    use_preset(a.name, dry_run=a.dry_run, with_=a.with_, without=a.without)
    return 0


# --------------------------------------------------------------------------
# monitor detection (pure parsers unit tested)
# --------------------------------------------------------------------------

def parse_kscreen_json(text: str) -> tuple[int, int, float] | None:
    try:
        d = json.loads(text)
    except ValueError:
        return None
    best = None
    for o in d.get("outputs", []):
        if not o.get("enabled") or not o.get("connected"):
            continue
        mode = next((m for m in o.get("modes", [])
                     if str(m.get("id")) == str(o.get("currentModeId"))), None)
        if not mode:
            continue
        w, h = int(mode["size"]["width"]), int(mode["size"]["height"])
        if o.get("rotation") in (2, 8):  # left / right
            w, h = h, w
        prio = o.get("priority", 99) or 99
        cand = (prio, w, h, float(mode.get("refreshRate", 60)))
        if best is None or cand[0] < best[0]:
            best = cand
    return best[1:] if best else None


def parse_xrandr(text: str) -> tuple[int, int, float] | None:
    best = None
    primary = False
    for line in text.splitlines():
        if " connected" in line:
            primary = " primary " in line
            continue
        if "*" not in line:
            continue
        m = re.match(r"^\s*(\d+)x(\d+)\S*\s+(.*)$", line)
        if not m:
            continue
        rate = next((float(r.rstrip("*+")) for r in m.group(3).split() if "*" in r), 60.0)
        cand = (int(m.group(1)), int(m.group(2)), rate)
        if best is None or primary:
            best = cand
            if primary:
                break
    return best


def detect_monitor() -> tuple[int, int, float]:
    for cmd, parser in ((["kscreen-doctor", "-j"], parse_kscreen_json),
                        (["xrandr", "--current"], parse_xrandr)):
        if not shutil.which(cmd[0]):
            continue
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        r = parser(out)
        if r:
            return r
    warn("could not detect monitor mode, using 1920x1080@60")
    return 1920, 1080, 60.0


# --------------------------------------------------------------------------
# post-mode upscaling (docs/upscale.md; pure helpers unit tested)
# --------------------------------------------------------------------------
# The game renders at output / render_scale inside nested gamescope (-w/-h), and
# gamescope's own filter (-F) upscales it in the composite, after refrakt's hook
# ran the effects at render res. Filters are gamescope's shaders, nothing vendored.
UPSCALE_FILTERS = ("fsr", "sgsr", "nis", "linear", "nearest", "pixel")
UPSCALE_CHOICES = ("auto",) + UPSCALE_FILTERS
# auto: best measured quality first (offline eval, docs/upscale.md): SGSR 1 + RCAS at
# sharpness 5 had the best LPIPS/PSNR/HUD text of the cheap filters; FSR 1 where SGSR is missing
UPSCALE_AUTO_ORDER = ("sgsr", "fsr", "linear")
# GPU ms of the filter's passes minus gamescope's plain linear composite, per output
# megapixel (RTX 5060 Ti, tools/upscale-eval timings at 1440p->4K and 1080p->1440p)
UPSCALE_EXTRA_MS_PER_MPX = {"fsr": 0.031, "sgsr": 0.019, "nis": 0.035,
                            "linear": 0.0, "nearest": 0.0, "pixel": 0.0}
UPSCALE_BUDGET = 0.08        # auto: extra cost at most this share of the frame time
# gamescope --sharpness (0 = max .. 20); gamescope default 2 rings with SGSR and NIS (eval)
UPSCALE_SHARPNESS = {"fsr": 2, "sgsr": 5, "nis": 16}
RENDER_SCALE_MAX = 3.0


def parse_render_scale(v) -> float | None:
    """'1.5', '2', '67%' (render at 67 % of the output) -> output/render ratio >= 1;
    None for empty/invalid. 1 = native (no upscaling)."""
    if v is None:
        return None
    s = str(v).split(";")[0].strip().lower()
    if not s or s in ("off", "native", "none"):
        return 1.0 if s else None
    try:
        f = float(s[:-1]) / 100 if s.endswith("%") else float(s)
    except ValueError:
        return None
    if s.endswith("%"):
        f = 1.0 / f if f > 0 else 0
    if not (1.0 <= f <= RENDER_SCALE_MAX):
        return None
    return f


def render_size(width: int, height: int, scale: float) -> tuple[int, int]:
    """Game (render) size for an output size and output/render ratio: even sizes,
    aspect kept, never above the output."""
    if scale <= 1.0:
        return width, height
    rw = max(2, int(round(width / scale / 2)) * 2)
    rh = max(2, int(round(height / scale / 2)) * 2)
    return min(rw, width), min(rh, height)


def gamescope_filters(gamescope_bin: str) -> tuple[str, ...]:
    """-F filters this gamescope knows (older builds have no sgsr)."""
    path = shutil.which(gamescope_bin)
    try:
        with open(path or "", "rb") as f:
            data = f.read()
    except OSError:
        return tuple(f for f in UPSCALE_FILTERS if f != "sgsr")
    return tuple(f for f in UPSCALE_FILTERS if f != "sgsr" or b"sgsr" in data)


def auto_upscaler(out_w: int, out_h: int, refresh: float,
                  available: tuple[str, ...] = UPSCALE_FILTERS) -> tuple[str, str]:
    """Best filter (UPSCALE_AUTO_ORDER) whose extra GPU cost fits UPSCALE_BUDGET of
    the frame time at the output size. Returns (filter, why)."""
    mpx = out_w * out_h / 1e6
    frame_ms = 1000.0 / (refresh if refresh and refresh > 0 else 60.0)
    budget = UPSCALE_BUDGET * frame_ms
    for f in UPSCALE_AUTO_ORDER:
        if f not in available:
            continue
        cost = UPSCALE_EXTRA_MS_PER_MPX.get(f, 0.0) * mpx
        if cost <= budget:
            return f, f"auto: {f} (+{cost:.2f} ms at {out_w}x{out_h}, budget {budget:.2f} ms)"
    return "linear", f"auto: linear (no sharper filter fits {budget:.2f} ms at {out_w}x{out_h})"


def resolve_upscale(cli_filter: str | None, cli_scale: float | None, ini: dict,
                    hint: dict | None, out_w: int, out_h: int, refresh: float,
                    available: tuple[str, ...] = UPSCALE_FILTERS) -> dict:
    """Post-mode upscaling for one run. Filter: --upscaler, else [upscale] filter
    (unless auto), else the game's hint (data/game_hints.json "upscale"), else auto.
    Render scale: --render-scale, else [upscale] render_scale, else the hint's, else 1.
    Sharpness: [upscale] sharpness (gamescope 0..20) else the filter's default.
    Returns {filter, sharpness, scale, render: (w, h), why}."""
    hint = hint or {}
    why = ""
    f = (cli_filter or "").strip().lower() or None
    if f and f != "auto":
        why = f"--upscaler {f}"
    if not f or f == "auto":
        f = None
        ini_f = str(ini.get("filter", "") or "").split(";")[0].strip().lower()
        if ini_f and ini_f != "auto":
            if ini_f in UPSCALE_FILTERS:
                f, why = ini_f, f"[upscale] filter = {ini_f}"
            else:
                warn(f"[upscale] filter: unknown {ini_f!r}, using auto")
        if f is None and hint.get("filter") in UPSCALE_FILTERS:
            f = hint["filter"]
            why = f"game hint: {f}" + (f" ({hint['reason']})" if hint.get("reason") else "")
    if f is not None and f not in available:
        why = f"{f} not supported by this gamescope; " + why
        f = None
    if f is None:
        f, auto_why = auto_upscaler(out_w, out_h, refresh, available)
        why = (why + "; " if why else "") + auto_why
    scale = cli_scale
    if scale is None:
        raw = ini.get("render_scale")
        scale = parse_render_scale(raw)
        if scale is None and raw not in (None, ""):
            warn(f"[upscale] render_scale: expected 1..{RENDER_SCALE_MAX:g} or a percentage, got {raw!r}")
    if scale is None:
        scale = parse_render_scale(hint.get("render_scale")) or 1.0
    sharp = None
    raw = str(ini.get("sharpness", "") or "").split(";")[0].strip().lower()
    if raw and raw != "auto":
        try:
            sharp = max(0, min(20, int(round(float(raw)))))
        except ValueError:
            warn(f"[upscale] sharpness: expected 0..20, got {raw!r}")
    if sharp is None:
        sharp = UPSCALE_SHARPNESS.get(f)
    return {"filter": f, "sharpness": sharp if f in UPSCALE_SHARPNESS else None,
            "scale": scale, "render": render_size(out_w, out_h, scale), "why": why}


def _render_scale_arg(v: str) -> float:
    f = parse_render_scale(v)
    if f is None:
        raise argparse.ArgumentTypeError(f"expected 1..{RENDER_SCALE_MAX:g} or a percentage, got {v!r}")
    return f


def game_upscale_hint(profile: str | None) -> dict | None:
    """data/game_hints.json "upscale" entry of the game (or its engine); never raises."""
    if not profile:
        return None
    try:
        _, h = _games_module().hints_for_id(profile)
    except Exception:  # noqa: BLE001 - hints are advisory
        return None
    return (h or {}).get("upscale")


# --------------------------------------------------------------------------
# run (pure command builder unit tested)
# --------------------------------------------------------------------------

def is_flatpak_run(cmd: list[str]) -> int | None:
    """Index of 'run' if cmd is `flatpak [opts] run ...`, else None."""
    if not cmd or os.path.basename(cmd[0]) != "flatpak":
        return None
    for i, a in enumerate(cmd[1:], 1):
        if a == "run":
            return i
        if not a.startswith("-"):
            return None
    return None


def flatpak_app_id(cmd: list[str]) -> str | None:
    """App id of `flatpak [opts] run [opts] <id> ...`, else None."""
    fi = is_flatpak_run(cmd)
    if fi is None:
        return None
    for a in cmd[fi + 1:]:
        if not a.startswith("-"):
            return a
    return None


def parse_flatpak_ps(text: str) -> list[str]:
    """Application ids from `flatpak ps --columns=application`."""
    return [l.strip() for l in text.splitlines()
            if l.strip() and l.strip().lower() != "application"]


def flatpak_running(app: str, runner=subprocess.run) -> bool:
    try:
        r = runner(["flatpak", "ps", "--columns=application"],
                   capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and app in parse_flatpak_ps(r.stdout)


def wait_single_instance(app: str, timeout: float = SINGLE_INSTANCE_WAIT_S,
                         running=flatpak_running, sleep=time.sleep,
                         clock=time.monotonic) -> bool:
    """True when no instance of `app` runs (waits up to `timeout` s for one
    that is still shutting down)."""
    end = clock() + timeout
    while running(app):
        if clock() >= end:
            return False
        sleep(0.5)
    return True


def child_command(cmd: list[str], strip: list[str], child_env: dict[str, str]) -> list[str]:
    """`env -u VAR ... [K=V ...] cmd`, with K=V passed into a flatpak sandbox
    via --env= when cmd is `flatpak run`."""
    cmd = list(cmd)
    fi = is_flatpak_run(cmd)
    extra = []
    if fi is not None:
        cmd[fi + 1:fi + 1] = [f"--env={k}={v}" for k, v in child_env.items()]
        # also clear the layer vars inside the sandbox in case flatpak forwards them
        cmd[fi + 1:fi + 1] = [f"--unset-env={v}" for v in strip]
    else:
        extra = [f"{k}={v}" for k, v in child_env.items()]
    out = ["env"]
    for v in strip:
        out += ["-u", v]
    return out + extra + cmd


_WRAPPERS = {"env", "wine", "wine64", "proton", "umu-run", "gamemoderun", "mangohud",
             "prime-run", "nice", "taskset", "steam-runtime", "python", "python3", "sh", "bash"}


def profile_id_for_command(cmd: list[str], env: dict[str, str] | None = None) -> str | None:
    """Per-game profile id for `cmd`: Steam AppID (steam_<id>, from SteamAppId/
    SteamGameId or `steam://rungameid/<id>` / `-applaunch <id>`), the flatpak app id
    of `flatpak run <id>`, else the basename of the first real program (a *.exe
    argument wins, wrappers like wine/proton/env/gamemoderun are skipped)."""
    env = env if env is not None else dict(os.environ)
    for k in ("SteamAppId", "SteamGameId"):
        v = env.get(k, "")
        if v.isdigit() and v != "0":
            return f"steam_{v}"
    for i, a in enumerate(cmd):
        if a.startswith("steam://rungameid/") and a.rsplit("/", 1)[1].isdigit():
            return "steam_" + a.rsplit("/", 1)[1]
        if a == "-applaunch" and i + 1 < len(cmd) and cmd[i + 1].isdigit():
            return "steam_" + cmd[i + 1]
    if is_flatpak_run(cmd) is not None:
        app = flatpak_app_id(cmd)
        return app.lower() if app else None
    for a in cmd:
        if a.lower().endswith(".exe"):
            return os.path.basename(a.replace("\\", "/"))[:-4].lower()
    for a in cmd:
        if "=" in a and not a.startswith("/") and a.split("=", 1)[0].isidentifier():
            continue  # VAR=value of env
        if a.startswith("-"):
            continue
        b = os.path.basename(a)
        if b in _WRAPPERS or b in ("run", "waitforexitandrun"):
            continue
        return b.lower() or None
    return None


def build_run(cmd: list[str], *, width: int, height: int, refresh: float,
              no_gamescope: bool = False, smooth_motion: bool = False,
              fps: int | None = None, low_latency: str | None = None,
              gamescope_args: list[str] | None = None,
              layer_dir: str | None = None,
              inherited_env: dict[str, str] | None = None,
              profile: str | None = None,
              monitor_refresh: float | None = None,
              display_refresh: float | None = None,
              gamescope_bin: str = "gamescope",
              gs_hook: str | None = None,
              vblank_lead_us: int | None = None,
              gl_backend: str = "native",
              render: tuple[int, int] | None = None,
              upscale_filter: str | None = None,
              upscale_sharpness: int | None = None,
              ) -> tuple[list[str], dict[str, str]]:
    """Returns (argv, env-additions for the launched process).
    `render`: the game's size (-w/-h) when below the output (-W/-H, `width` x
    `height`); `upscale_filter`/`upscale_sharpness`: gamescope -F / --sharpness
    (resolve_upscale). A -F/--filter or --sharpness in `gamescope_args` wins.
    `gs_hook`: path of librefrakt_gamescope.so when `gamescope_bin` is the patched
    build with the composite hook: gamescope then runs with `--backend wayland`
    and the hook (REFRAKT_GS_HOOK) instead of the Vulkan layer (sdl backend).
    A `--backend` in `gamescope_args` wins; with any backend but wayland/drm the
    layer is used.
    `-r` is passed only when `refresh` differs from `monitor_refresh` (or that is
    unknown): without it nested gamescope phase-locks to the parent compositor;
    with it the timer free-runs and latency is random per run
    (docs/gamescope-latency.md).
    gamescope always runs fullscreen (`-f`): no windowed mode, by design
    (fullscreen lets the parent compositor scan gamescope out directly).
    `vblank_lead_us`: gamescope's nested frame lead (env GS_LEAD_VAR on the
    gamescope process only; None = gamescope's default), capped to
    LEAD_MAX_FRACTION of the refresh interval (nested_lead_us)."""
    inherited_env = inherited_env if inherited_env is not None else dict(os.environ)
    layer_env = {LAYER_ENABLE_VAR: "1",
                 LAYER_MODE_VAR: "injector" if no_gamescope else "post"}
    if profile is None:
        profile = profile_id_for_command(cmd, inherited_env)
    if profile:
        layer_env[PROFILE_VAR] = profile
    if fps is not None:
        layer_env[FPS_OVERRIDE_VAR] = f"{fps:g}"
    if low_latency is not None:
        layer_env[LL_OVERRIDE_VAR] = low_latency
    if layer_dir:
        layer_env["VK_ADD_IMPLICIT_LAYER_PATH"] = layer_dir
        layer_env["VK_LOADER_LAYERS_ENABLE"] = "*refrakt*"

    child_env = game_env(profile, display_refresh or refresh)
    child_env.update(game_mesa_vk_env(cmd))  # beta Mesa RADV / ANV, opt-in (AMD / Intel)
    if smooth_motion:
        child_env[SMOOTH_MOTION_VAR] = "1"
        cap = smooth_motion_cap(display_refresh or refresh) if fps is None else None
        if cap:
            if no_gamescope:  # injector: the layer caps the game (limiter / NV min interval)
                layer_env[FPS_OVERRIDE_VAR] = f"{cap:g}"
            else:  # post: the layer is in gamescope; cap the game in DXVK / vkd3d-proton
                child_env["DXVK_FRAME_RATE"] = child_env["VKD3D_FRAME_RATE"] = str(int(round(cap)))

    if no_gamescope:
        child_env.update(inject_env(inherited_env))
        if any(INJECT_DENY in c for c in cmd):
            # project rule: never inject into Sober; run it plain
            layer_env = {}
        # injector mode: the layer runs inside the game process itself
        argv = child_command(cmd, [], {**child_env, **layer_env}) \
            if is_flatpak_run(cmd) is not None else (
                ["env"] + [f"{k}={v}" for k, v in child_env.items()] + list(cmd))
        if gl_backend == "zink" and layer_env:
            # a custom Mesa dir is a host path: not for Flatpak sandboxes
            layer_env.update(zink_env(None if is_flatpak_run(cmd) is not None else zink_mesa_dir()))
            if is_flatpak_run(cmd) is not None:
                argv = child_command(cmd, [], {**child_env, **layer_env})
        return argv, layer_env

    if vblank_lead_us is not None:
        layer_env[GS_LEAD_VAR] = str(nested_lead_us(vblank_lead_us, refresh))
    extra = list(gamescope_args or [])
    user_backend = gamescope_backend(extra)
    if gs_hook and (user_backend or "wayland") in ("wayland", "drm"):
        # effects in gamescope's own composite: no Vulkan layer in gamescope
        for k in (LAYER_ENABLE_VAR, LAYER_MODE_VAR, "VK_ADD_IMPLICIT_LAYER_PATH",
                  "VK_LOADER_LAYERS_ENABLE"):
            layer_env.pop(k, None)
        layer_env[GS_HOOK_VAR] = gs_hook
        backend = user_backend or "wayland"
        # No --force-composition: the hook decides per frame (patch 0012). With
        # effects on it composites; with effects off / a passthrough chain the
        # game's buffer goes to the parent compositor as is (no recomposite, no
        # wait for gamescope's GPU work). Older hooks/gamescopes force
        # composition themselves when the hook loads (patch 0002).
        # patch 0008: GBM-allocated (contiguous) output images; fixed the purple
        # squares under KWin direct scan-out (seen on RTX 50 at 4K)
        layer_env.setdefault(GS_OUTPUT_GBM_VAR, inherited_env.get(GS_OUTPUT_GBM_VAR, "1"))
    else:
        backend = user_backend or "sdl"
    strip = sorted(set(layer_env) | set(LOADER_VARS) |
                   {LAYER_ENABLE_VAR, LAYER_MODE_VAR, GS_HOOK_VAR} |
                   {k for k in LAYER_LEAK_VARS if k not in inherited_env} |
                   {k for k in inherited_env if k.startswith("REFRAKT")})
    hz = int(round(refresh))
    rw, rh = render if render else (width, height)
    gs = [gamescope_bin] + ([] if user_backend else ["--backend", backend]) + \
        ["-f"] + [
        "-W", str(width), "-H", str(height), "-w", str(rw), "-h", str(rh)]
    if not (monitor_refresh and abs(refresh - monitor_refresh) < 0.5):
        gs += ["-r", str(hz)]
    if upscale_filter and not any(a in ("-F", "--filter") or a.startswith("--filter=")
                                  or (a.startswith("-F") and not a.startswith("--")) for a in extra):
        gs += ["-F", upscale_filter]
        if upscale_sharpness is not None and not any(
                a.startswith(("--sharpness", "--fsr-sharpness")) for a in extra):
            gs += ["--sharpness", str(upscale_sharpness)]
    gs += extra
    argv = gs + ["--"] + child_command(cmd, strip, child_env)
    return argv, layer_env


def gamescope_backend(args: list[str]) -> str | None:
    """Value of the last `--backend X` / `--backend=X` in gamescope args."""
    out = None
    for i, a in enumerate(args):
        if a == "--backend" and i + 1 < len(args):
            out = args[i + 1]
        elif a.startswith("--backend="):
            out = a.split("=", 1)[1]
    return out


def gamescope_has_hook(gamescope_bin: str) -> bool:
    """True if this gamescope binary carries refrakt's composite hook (patch 0002)."""
    path = shutil.which(gamescope_bin)
    if not path:
        return False
    try:
        with open(path, "rb") as f:
            return GS_HOOK_SYMBOL in f.read()
    except OSError:
        return False


def find_gs_hook_lib() -> str | None:
    """librefrakt_gamescope.so: $REFRAKT_GS_HOOK_LIB (development builds, tests),
    installed (~/.local/lib/refrakt) or a build tree."""
    dev = os.environ.get("REFRAKT_GS_HOOK_LIB")
    if dev and os.path.isfile(dev):
        return os.path.realpath(dev)
    # user-local install, a system install next to this script (<prefix>/lib/refrakt), build trees
    cands = [install_paths()["lib"] / GS_HOOK_LIB, SCRIPT_PATH.parent.parent / "lib/refrakt" / GS_HOOK_LIB]
    for c in cands + [b / "gshook" / GS_HOOK_LIB for b in build_dirs()]:
        if c.is_file():
            return str(c.resolve())
    return None


def normalize_run_argv(argv: list[str]) -> list[str]:
    """Makes `refrakt run -g --force-grab-cursor -- game` work: argparse refuses
    option values starting with '-', so `-g X`, `--gamescope-arg X`, `-g=X` and
    `-gX` become `--gamescope-arg=X`. Only the options of `run`, before a bare `--`."""
    i = next((k for k, a in enumerate(argv) if not a.startswith("-")), None)
    if i is None or argv[i] != "run":
        return list(argv)
    out, rest = list(argv[:i + 1]), argv[i + 1:]
    j = 0
    while j < len(rest):
        a = rest[j]
        if a == "--" or not a.startswith("-"):  # the command starts here
            out += rest[j:]
            break
        if a in ("-g", "--gamescope-arg") and j + 1 < len(rest):
            out.append("--gamescope-arg=" + rest[j + 1])
            j += 2
            continue
        if a.startswith("-g") and not a.startswith("--") and len(a) > 2:
            out.append("--gamescope-arg=" + a[3:] if a[2] == "=" else "--gamescope-arg=" + a[2:])
        elif a in _RUN_VALUE_OPTS and j + 1 < len(rest):
            out += [a, rest[j + 1]]
            j += 2
            continue
        else:
            out.append(a)
        j += 1
    return out


_RUN_VALUE_OPTS = {"--fps", "--low-latency", "--frame-lead-us", "--width", "--height", "--refresh",
                   "--upscaler", "--render-scale",
                   "--layer-path", "--profile", "--preset", "--with", "--without", "--gl-backend"}


# --------------------------------------------------------------------------
# inject (layer inside the game process; pure builders unit tested)
# --------------------------------------------------------------------------

def build_inject(cmd: list[str], *, smooth_motion: bool = False, fps: float | None = None,
                 display_refresh: float | None = None,
                 low_latency: str | None = None, layer_dir: str | None = None,
                 record: str | None = None, record_every: float | None = None,
                 record_mv: bool = False, record_gbuffer: bool = False,
                 record_trigger: str | None = None, gl_backend: str = "native",
                 ) -> tuple[list[str], dict[str, str]]:
    """Injector mode: the game itself gets REFRAKT=1 REFRAKT_MODE=injector (no gamescope).
    `gl_backend` "zink": OpenGL through Mesa Zink (zink_env()) so the layer sees it.
    Returns (argv, env-additions)."""
    env = {**game_env(profile_id_for_command(cmd), display_refresh), **inject_env(),
           LAYER_ENABLE_VAR: "1", LAYER_MODE_VAR: "injector"}
    env.update(game_mesa_vk_env(cmd))  # beta Mesa RADV / ANV, opt-in (AMD / Intel)
    if gl_backend == "zink":
        # a custom Mesa dir is a host path: not for Flatpak sandboxes
        env.update(zink_env(None if is_flatpak_run(cmd) is not None else zink_mesa_dir()))
    if smooth_motion and fps is None:
        cap = smooth_motion_cap(display_refresh)
        if cap:
            fps = cap
    if fps is not None:
        env[FPS_OVERRIDE_VAR] = f"{fps:g}"
    if low_latency is not None:
        env[LL_OVERRIDE_VAR] = low_latency
    if layer_dir:
        env["VK_ADD_IMPLICIT_LAYER_PATH"] = layer_dir
        env["VK_LOADER_LAYERS_ENABLE"] = "*refrakt*"
    if record:
        env[RECORD_VAR] = os.path.abspath(os.path.expanduser(record))
        if record_every is not None:
            env[RECORD_EVERY_VAR] = f"{record_every:g}"
        if record_mv:
            env["REFRAKT_RECORD_MV"] = "1"
        if record_gbuffer:
            env["REFRAKT_RECORD_GBUFFER"] = "1"
        if record_trigger:
            env["REFRAKT_RECORD_TRIGGER"] = os.path.abspath(os.path.expanduser(record_trigger))
    if smooth_motion:
        env[SMOOTH_MOTION_VAR] = "1"
    if is_flatpak_run(cmd) is not None:
        # the sandbox doesn't inherit our env: pass it in with --env=
        return child_command(cmd, [], env), env
    return list(cmd), env


# --------------------------------------------------------------------------
# OpenGL games in injector mode: Mesa Zink (OpenGL on Vulkan), docs/zink.md
# --------------------------------------------------------------------------

GL_BACKENDS = ("auto", "native", "zink")
GL_BACKEND_VAR = "REFRAKT_GL_BACKEND"   # per-run override of games.ini gl_backend
# Games verified on Zink + the NVIDIA driver with engine depth found (docs/zink.md
# "Results"); `auto` picks Zink only for these. Matched against the profile id and
# the basenames in the command. Everything else: games.ini [game.<id>] gl_backend = zink.
ZINK_VERIFIED = frozenset({
    "glxgears",          # Mesa demo, window-system framebuffer (upright depth)
    "java",              # Minecraft (LWJGL/GLFW); Prism Launcher / the Mojang launcher spawn java
    "prismlauncher",
})
ZINK_DRI_DIRS = {64: ("/usr/lib/dri", "/usr/lib64/dri", "/usr/lib/x86_64-linux-gnu/dri"),
                 32: ("/usr/lib32/dri", "/usr/lib/i386-linux-gnu/dri")}
EGL_VENDOR_DIRS = ("/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d")
# Run in a subprocess with the Zink environment: an EGL surfaceless context, prints
# GL_RENDERER. Mesa silently falls back to llvmpipe when Zink cannot start, so the
# renderer string (not the exit code) tells whether Zink works.
_ZINK_PROBE = r"""
import ctypes, sys
egl = ctypes.CDLL("libEGL.so.1")
egl.eglGetPlatformDisplay.restype = ctypes.c_void_p
egl.eglGetPlatformDisplay.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
egl.eglCreateContext.restype = ctypes.c_void_p
egl.eglCreateContext.argtypes = [ctypes.c_void_p] * 4
egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4
egl.eglTerminate.argtypes = [ctypes.c_void_p]
dpy = egl.eglGetPlatformDisplay(0x31DD, None, None)
if not dpy or not egl.eglInitialize(dpy, None, None):
    print("ERR no EGL display"); sys.exit(1)
egl.eglBindAPI(0x30A2)
ctx = egl.eglCreateContext(dpy, None, None, None)
if not ctx or not egl.eglMakeCurrent(dpy, None, None, ctx):
    print("ERR no GL context"); sys.exit(1)
gl = ctypes.CDLL("libOpenGL.so.0")
gl.glGetString.restype = ctypes.c_char_p
gl.glGetString.argtypes = [ctypes.c_uint]
print("RENDERER", (gl.glGetString(0x1F01) or b"").decode(errors="replace"))
egl.eglMakeCurrent(dpy, None, None, None)
egl.eglTerminate(dpy)
"""


def elf_bits(path: str | None) -> int | None:
    """32 / 64 for an ELF file, else None."""
    try:
        with open(path, "rb") as f:  # type: ignore[arg-type]
            h = f.read(5)
    except (OSError, TypeError):
        return None
    if h[:4] != b"\x7fELF":
        return None
    return {1: 32, 2: 64}.get(h[4])


def zink_driver(bits: int = 64) -> str | None:
    """Path of Mesa's zink_dri.so for this word size, None if Mesa ships no Zink."""
    for d in ZINK_DRI_DIRS.get(bits, ()):
        p = os.path.join(d, "zink_dri.so")
        if os.path.isfile(p):
            return p
    return None


ZINK_MESA_VAR = "REFRAKT_ZINK_MESA"   # dir of a newer Mesa's libs for Zink games ([zink] mesa_dir)


def _mesa_dir_valid(d: str) -> bool:
    return all(os.path.exists(os.path.join(d, f))
               for f in ("libGLX_mesa.so.0", "libEGL_mesa.so.0", "dri/zink_dri.so"))


def zink_mesa_dir(check=None) -> str | None:
    """A newer Mesa for Zink games only, never installed system-wide: the `usr/lib` of an
    extracted Mesa development snapshot package (tools/zink/fetch-mesa-dev.sh), from
    $REFRAKT_ZINK_MESA or refrakt.ini [zink] mesa_dir. Fail-open: None (system Mesa)
    when unset, incomplete or when its Zink doesn't start (zink_check with it, cached)."""
    d = os.environ.get(ZINK_MESA_VAR)
    if d is None:
        try:
            d = ini_get(read_config_text(), "zink", "mesa_dir")
        except Exception:  # noqa: BLE001
            d = None
    if not d or not d.strip():
        return None
    d = os.path.realpath(os.path.expanduser(d.strip()))
    if not _mesa_dir_valid(d):
        warn(f"[zink] mesa_dir {d}: no libGLX_mesa.so.0 / libEGL_mesa.so.0 / dri/zink_dri.so; "
             "using the system Mesa")
        return None
    ok, why = (check or zink_check)(mesa_dir=d)
    if not ok:
        warn(f"[zink] mesa_dir {d}: {why}; using the system Mesa")
        return None
    return d


def zink_env(mesa_dir: str | None = None) -> dict[str, str]:
    """Environment that makes Mesa's GLX/EGL run on Zink over the NVIDIA (or any)
    Vulkan driver. EGL lists Mesa first and the NVIDIA vendor second: on the NVIDIA
    driver Zink's vkCreateInstance fails (VK_ERROR_INCOMPATIBLE_DRIVER) for native
    Wayland EGL unless libEGL_nvidia is loaded in the process too. `mesa_dir`: Mesa
    libs to use instead of the system's (zink_mesa_dir(); glvnd loads libGLX_mesa /
    libEGL_mesa by soname, so LD_LIBRARY_PATH picks them, and the DRI loader takes
    zink_dri.so from LIBGL_DRIVERS_PATH).

    No Zink tuning variables are set: on Mesa 26.3.1 + NVIDIA 620.85 none helped
    (glthread is already on by default for Zink; ZINK_DESCRIPTORS, ZINK_DEBUG=noreorder,
    implicit layers off; docs/zink.md "Performance")."""
    env = {"__GLX_VENDOR_LIBRARY_NAME": "mesa", "MESA_LOADER_DRIVER_OVERRIDE": "zink"}
    if mesa_dir:
        inherited = os.environ.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = mesa_dir + (":" + inherited if inherited else "")
        env["LIBGL_DRIVERS_PATH"] = os.path.join(mesa_dir, "dri")
    for d in EGL_VENDOR_DIRS:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        mesa = [os.path.join(d, n) for n in names if "mesa" in n and n.endswith(".json")]
        other = [os.path.join(d, n) for n in names if "mesa" not in n and n.endswith(".json")]
        if mesa:
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = ":".join(mesa + other)
            break
    return env


def _zink_cache_file() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "refrakt/zink-check.json"


def _zink_cache_key(mesa_dir: str | None = None) -> str:
    """Changes when Mesa (zink_dri.so, or `mesa_dir`'s libGLX_mesa) or the Vulkan driver changes."""
    parts = []
    drv = os.path.join(mesa_dir, "libGLX_mesa.so.0") if mesa_dir else zink_driver(64) or ""
    for p in [drv] + sorted(str(x) for x in Path("/usr/share/vulkan/icd.d").glob("*.json")):
        try:
            st = os.stat(os.path.realpath(p))
            parts.append(f"{p}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append(p)
    try:
        parts.append(Path("/proc/driver/nvidia/version").read_text().split("\n", 1)[0])
    except OSError:
        pass
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def zink_check(runner=subprocess.run, use_cache: bool = True,
               mesa_dir: str | None = None) -> tuple[bool, str]:
    """(works, detail): Mesa has Zink and it creates a GL context on the Vulkan driver
    (not llvmpipe). 64-bit only (the refrakt layer is 64-bit only). `mesa_dir`: check
    that Mesa instead of the system's (zink_mesa_dir). Cached per Mesa/driver version
    in ~/.cache/refrakt/zink-check.json (zink-check-custom.json for `mesa_dir`)."""
    drv = os.path.join(mesa_dir, "dri", "zink_dri.so") if mesa_dir else zink_driver(64)
    if drv is None or not os.path.exists(drv):
        return False, "Mesa without Zink (no zink_dri.so; install mesa)"
    key = _zink_cache_key(mesa_dir)
    cf = _zink_cache_file()
    if mesa_dir:
        cf = cf.with_name("zink-check-custom.json")
    if use_cache:
        try:
            c = json.loads(cf.read_text())
            if c.get("key") == key:
                return bool(c["ok"]), str(c["detail"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    env = {**os.environ, **zink_env(mesa_dir)}
    for k in (LAYER_ENABLE_VAR, LAYER_MODE_VAR):
        env.pop(k, None)
    try:
        r = runner([sys.executable, "-I", "-c", _ZINK_PROBE], capture_output=True, text=True,
                   timeout=30, env=env)
        out = (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"Zink check failed: {e}"
    line = next((l for l in out.splitlines() if l.startswith("RENDERER ")), "")
    renderer = line[len("RENDERER "):].strip()
    if renderer.startswith("zink"):
        ok, detail = True, renderer
    elif renderer:
        ok, detail = False, f"Mesa fell back to {renderer} (Zink cannot start on this Vulkan driver)"
    else:
        err = next((l for l in out.splitlines() if "ZINK" in l or l.startswith("ERR")), out.strip()[:200])
        ok, detail = False, f"Zink check failed: {err or 'no output'}"
    if not use_cache:
        return ok, detail
    try:
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_name(f"{cf.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"key": key, "ok": ok, "detail": detail}))
        os.replace(tmp, cf)
    except OSError:
        pass
    return ok, detail


# --------------------------------------------------------------------------
# beta Mesa's Vulkan drivers on AMD / Intel (opt-in: `refrakt setup`, [mesa] vulkan)
# --------------------------------------------------------------------------
# The private Mesa of [zink] mesa_dir (tools/zink/fetch-mesa-dev.sh) also carries newer
# RADV / ANV Vulkan drivers; the script writes copies of the package's ICD manifests with
# absolute library paths into <mesa_dir>/vulkan-icd/. With [mesa] vulkan = true, games
# launched through refrakt (run / play / inject, not Flatpak) and refraktd (systemd drop-in
# written by `refrakt setup`) load them instead of the system's. NVIDIA has no Mesa Vulkan
# driver: there the private Mesa only serves Zink. Untested on real AMD / Intel hardware
# (mocked: REFRAKT_GPU_VENDOR + unit tests).
MESA_VK_VAR = "REFRAKT_MESA_VULKAN"    # 1 / 0: overrides [mesa] vulkan
MESA_VK_ICD_SUBDIR = "vulkan-icd"
# ICD manifest name prefixes per vendor (Mesa's file names)
MESA_VK_ICDS = {"amd": ("radeon_icd",), "intel": ("intel_icd", "intel_hasvk_icd")}
VK_ICD_DIRS = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")
MESA_DROPIN = "mesa.conf"


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


def private_vk_icds(mesa_dir: str, vendors: list[str]) -> list[str]:
    """The private Mesa's 64-bit ICD manifests for these GPU vendors (amd / intel)."""
    d = Path(mesa_dir) / MESA_VK_ICD_SUBDIR
    out: list[str] = []
    for v in vendors:
        for pre in MESA_VK_ICDS.get(v, ()):
            out += [str(p) for p in sorted(d.glob(f"{pre}.*.json")) if "i686" not in p.name]
    return list(dict.fromkeys(out))


def vk_driver_files(private: list[str], system_dirs=VK_ICD_DIRS) -> list[str]:
    """VK_DRIVER_FILES: the private ICDs, plus every system ICD they don't replace (by file
    name), so another GPU in the machine (an NVIDIA dGPU next to an Intel iGPU) stays visible."""
    names = {os.path.basename(p) for p in private}
    out = list(private)
    for d in system_dirs:
        try:
            files = sorted(os.listdir(d))
        except OSError:
            continue
        out += [os.path.join(d, n) for n in files if n.endswith(".json") and n not in names]
    return out


def mesa_vk_env(mesa_dir: str, icds: list[str], *, inherit: bool = True,
                system_dirs=VK_ICD_DIRS) -> dict[str, str]:
    """Environment that makes the Vulkan loader use the private Mesa's drivers: VK_DRIVER_FILES
    (loader >= 1.3.207), VK_ICD_FILENAMES (older loaders), and LD_LIBRARY_PATH for the
    libraries the private driver needs from its own package."""
    files = ":".join(vk_driver_files(icds, system_dirs))
    inherited = os.environ.get("LD_LIBRARY_PATH") if inherit else None
    return {"VK_DRIVER_FILES": files, "VK_ICD_FILENAMES": files,
            "LD_LIBRARY_PATH": mesa_dir + (":" + inherited if inherited else "")}


def _icd_library(p: str) -> str | None:
    try:
        lib = json.loads(Path(p).read_text())["ICD"]["library_path"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return lib if isinstance(lib, str) else None


def _mesa_vk_cache_key(icds: list[str]) -> str:
    parts = []
    for p in icds:
        for f in (p, _icd_library(p) or ""):
            try:
                st = os.stat(f)
                parts.append(f"{f}:{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                parts.append(f)
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def mesa_vk_check(icds: list[str], runner=subprocess.run, use_cache: bool = True,
                  which=shutil.which) -> tuple[bool, str]:
    """(works, detail): the private driver finds a real GPU on its own (VK_DRIVER_FILES = only
    the private ICDs): `vulkaninfo --summary` (instance + device enumeration), else
    `refraktd --providers` (creates a device). Cached per ICD / driver file in
    ~/.cache/refrakt/mesa-vk-check.json. Without either tool it is not verified, so not used."""
    if not icds:
        return False, "the private Mesa has no Vulkan driver for this GPU"
    for p in icds:
        lib = _icd_library(p)
        if lib is None:
            return False, f"{p}: not a Vulkan ICD manifest"
        if not os.path.isabs(lib) or not os.path.exists(lib):
            return False, f"{p}: driver {lib} missing"
    key = _mesa_vk_cache_key(icds)
    cf = _xdg("XDG_CACHE_HOME", ".cache") / "refrakt/mesa-vk-check.json"
    if use_cache:
        try:
            c = json.loads(cf.read_text())
            if c.get("key") == key:
                return bool(c["ok"]), str(c["detail"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    files = ":".join(icds)
    env = {**os.environ, "VK_DRIVER_FILES": files, "VK_ICD_FILENAMES": files}
    for k in (LAYER_ENABLE_VAR, LAYER_MODE_VAR):
        env.pop(k, None)
    vkinfo = which("vulkaninfo")
    exe = None if vkinfo else refraktd_exe()
    if vkinfo:
        cmd = [vkinfo, "--summary"]
    elif exe:
        cmd = [str(exe), "--providers"]
    else:
        return False, "cannot check it: no vulkaninfo (pacman -S vulkan-tools) and no refraktd"
    try:
        r = runner(cmd, capture_output=True, text=True, timeout=30, env=env)
        out, rc = (r.stdout or "") + (r.stderr or ""), r.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"check failed: {e}"
    if vkinfo:
        names = [l.split("=", 1)[1].strip() for l in out.splitlines()
                 if l.strip().startswith("deviceName") and "=" in l]
        real = [n for n in names if "llvmpipe" not in n.lower()]
        ok = rc == 0 and bool(real)
        last = (out.strip().splitlines() or ["no device"])[-1][:160]
        detail = ", ".join(real) if ok else f"vulkaninfo found no GPU on it (exit {rc}: {last})"
    else:
        try:
            d = json.loads(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else None
        except ValueError:
            d = None
        vk = vulkan_provider(d)
        ok = vk is not None
        detail = (str(vk.get("device") or vk.get("path") or "vulkan") if vk
                  else f"refraktd --providers found no Vulkan device on it (exit {rc})")
    if use_cache:
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_name(f"{cf.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"key": key, "ok": ok, "detail": detail}))
            os.replace(tmp, cf)
        except OSError:
            pass
    return ok, detail


def mesa_vk_vendors() -> list[str]:
    """The amd / intel GPUs of this machine ($REFRAKT_GPU_VENDOR mocks it)."""
    mock = (os.environ.get(GPU_VENDOR_VAR) or "").strip().lower()
    vendors = ([] if mock == "none" else [mock]) if mock else pci_display_vendors()
    return [v for v in dict.fromkeys(vendors) if v in MESA_VK_ICDS]


def mesa_vk_enabled() -> bool:
    v = os.environ.get(MESA_VK_VAR)
    if v is None:
        try:
            v = ini_get(read_config_text(), "mesa", "vulkan")
        except Exception:  # noqa: BLE001
            v = None
    return _truthy(v)


def game_mesa_vk_env(cmd: list[str], check=None) -> dict[str, str]:
    """Vulkan environment for a game launched through refrakt when beta Mesa's Vulkan drivers
    are on ([mesa] vulkan) on AMD / Intel; {} otherwise. Flatpak games never get it (host
    paths). Fail-safe: no private dir, no ICD for this GPU or a failed check keeps the
    system driver, with a warning."""
    if not mesa_vk_enabled() or is_flatpak_run(cmd) is not None:
        return {}
    vendors = mesa_vk_vendors()
    if not vendors:
        return {}
    d = os.environ.get(ZINK_MESA_VAR)
    if d is None:
        d = ini_get(read_config_text(), "zink", "mesa_dir")
    if not d or not d.strip():
        warn("[mesa] vulkan is on but [zink] mesa_dir is not set; using the system Vulkan driver")
        return {}
    d = os.path.realpath(os.path.expanduser(d.strip()))
    icds = private_vk_icds(d, vendors)
    ok, why = (check or mesa_vk_check)(icds)
    if not ok:
        warn(f"beta Mesa Vulkan driver ({d}): {why}; using the system Vulkan driver")
        return {}
    return mesa_vk_env(d, icds)


def refraktd_mesa_dropin() -> Path:
    return install_paths()["systemd_user"] / "refraktd.service.d" / MESA_DROPIN


def refraktd_mesa_dropin_text(env: dict[str, str]) -> str:
    q = " ".join(f'"{k}={v}"' for k, v in env.items())
    return ("# written by `refrakt setup`: refraktd's Vulkan depth backend on the beta Mesa driver\n"
            "# (AMD / Intel). `refrakt setup --no-mesa-beta` (or deleting this file) goes back to\n"
            "# the system driver.\n"
            f"[Service]\nEnvironment={q}\n")


def refraktd_mesa_env() -> dict[str, str]:
    """The environment the refraktd service gets from the beta Mesa drop-in ({} without one),
    so `refraktd --providers` checks see the same driver as the service."""
    try:
        text = refraktd_mesa_dropin().read_text()
    except OSError:
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("Environment="):
            for part in shlex.split(line[len("Environment="):]):
                if "=" in part:
                    k, v = part.split("=", 1)
                    out[k] = v
    return out


def kde_home_shortcut(on: bool = True, dry_run: bool = False) -> bool:
    """KDE Plasma global shortcut Home -> refrakt-panel (False without kwriteconfig6)."""
    if not shutil.which("kwriteconfig6"):
        return False
    print(("set" if on else "remove") + " KDE global shortcut Home -> refrakt-panel")
    if dry_run:
        return True
    subprocess.call(["kwriteconfig6", "--file", "kglobalshortcutsrc", "--group", "services",
                     "--group", PANEL_DESKTOP, "--key", "_launch"] + (["Home"] if on else ["--delete"]))
    _reload_kglobalaccel()
    return True


def game_binary(cmd: list[str]) -> str | None:
    """The game's executable in a launch command: the first existing ELF/PE file
    argument that is not a known wrapper (env, Steam runtime entry points, ...)."""
    for a in cmd:
        if a.startswith("-") or ("=" in a and not a.startswith("/")):
            continue
        p = a if os.path.isabs(a) else shutil.which(a)
        if not p or not os.path.isfile(p):
            continue
        b = os.path.basename(p)
        if b in _WRAPPERS or b in ("reaper", "_v2-entry-point", "srt-bwrap", "pressure-vessel-wrap",
                                    "steam-launch-wrapper") or b.endswith(".sh"):
            continue
        try:
            with open(p, "rb") as f:
                head = f.read(4)
        except OSError:
            continue
        if head == b"\x7fELF" or head[:2] == b"MZ":
            return p
    return None


def zink_verified(cmd: list[str], profile: str | None) -> bool:
    names = {os.path.basename(a).lower() for a in cmd if a and not a.startswith("-")}
    return bool((profile and profile.lower() in ZINK_VERIFIED) or names & ZINK_VERIFIED)


def choose_gl_backend(setting: str | None, *, api: str, bits: int | None, verified: bool,
                      check: tuple[bool, str] | None, idle: str | None = None) -> tuple[str, str]:
    """('zink' | 'native', why). `setting`: auto|native|zink (None = auto); `api` of the
    game binary; `bits`: its ELF word size (None: PE or unknown); `check`: zink_check()
    result (None = not run); `idle`: why the layer has nothing to do this run (refrakt
    disabled, empty chain; layer_idle_reason()), None = it has work. Zink is never used
    when it doesn't work (clean fallback), for 32-bit binaries (the refrakt layer is
    64-bit only), for non-OpenGL games under `auto`, or under `auto` when the layer is
    idle (Zink costs ~3 ms/frame in Minecraft on NVIDIA, docs/zink.md "Performance")."""
    s = (setting or "auto").strip().lower()
    if s not in GL_BACKENDS:
        s = "auto"
    if s == "native":
        return "native", "gl_backend = native"
    if s == "auto" and not verified:
        if api == "opengl":
            return "native", ("OpenGL game not verified on Zink (set gl_backend = zink to try: "
                              "refrakt games set <id> --gl-backend zink)")
        return "native", "not an OpenGL game"
    if s == "auto" and idle:
        return "native", (f"{idle}: the native OpenGL driver is faster than Zink; effects turned on "
                          "during this run won't apply (gl_backend = zink keeps Zink)")
    if bits == 32:
        return "native", "32-bit game: the refrakt layer is 64-bit only, Zink would not help"
    if check is None or not check[0]:
        return "native", (check[1] if check else "Zink not checked") + "; using the native OpenGL driver"
    return "zink", ("gl_backend = zink" if s == "zink" else "verified on Zink") + f" ({check[1]})"


def layer_idle_reason(profile: str | None) -> str | None:
    """Why the layer would do nothing in a game started now (refrakt disabled, empty
    chain: the game's profile chain over refrakt.ini, as the layer merges them), None
    when it has effects to run. Read errors count as "has work" (keeps Zink)."""
    try:
        text = read_config_text()
        g = ini_parse(text).get("general", {})
        if not parse_bool(g.get("enabled"), True):
            return "refrakt is disabled"
        chain = parse_list(g.get("chain"))
        if profile:
            prof = config_path().parent / "profiles" / f"{profile}.ini"
            if prof.is_file():
                pchain = ini_get(prof.read_text(), "general", "chain")
                if pchain is not None:
                    chain = parse_list(pchain)
        return None if chain else "no effects in the chain"
    except Exception:  # noqa: BLE001
        return None


def resolve_gl_backend(cmd: list[str], requested: str | None = None, profile: str | None = None,
                       *, checker=None, layer_needed: bool = False) -> tuple[str, str]:
    """GL backend for an injector-mode launch of `cmd`: `requested` (--gl-backend) >
    $REFRAKT_GL_BACKEND > games.ini [game.<id>] gl_backend > auto. `auto` runs native
    OpenGL when the layer would be idle (layer_idle_reason) unless `layer_needed`
    (e.g. --record)."""
    setting = requested or os.environ.get(GL_BACKEND_VAR) or None
    pid = profile or profile_id_for_command(cmd)
    if setting is None and pid:
        try:
            gm = _games_module()
            setting = gm.games_settings().get(gm.sanitize_id(pid), {}).get("gl_backend")
        except Exception:  # noqa: BLE001
            setting = None
    exe = game_binary(cmd)
    api, bits = "unknown", elf_bits(exe)
    if exe:
        try:
            api = _games_module().detect_api(exe)
        except Exception:  # noqa: BLE001
            api = "unknown"
    verified = zink_verified(cmd, pid)
    s = (setting or "auto").strip().lower()
    idle = None if layer_needed or s != "auto" or not verified else layer_idle_reason(pid)
    need_check = s == "zink" or (s not in ("native",) and verified and not idle)
    return choose_gl_backend(setting, api=api, bits=bits, verified=verified, idle=idle,
                             check=(checker or zink_check)() if need_check and bits != 32 else None)


def find_dev_layer_dir() -> str | None:
    """Manifest dir of a build-tree layer, used when the layer isn't installed."""
    installed = install_paths()["layer_manifest_dir"] / LAYER_MANIFEST
    if installed.exists():
        return None
    for b in build_dirs():
        # The build dir holds two manifests with the same layer name (installed
        # path + build path); the loader must only see the build-tree one.
        dev = b / "layer" / "VkLayer_refrakt_dev.json"
        if dev.exists():
            cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            # one dir per build tree: parallel checkouts/worktrees must not
            # overwrite each other's manifest (library_path) mid-run
            tag = hashlib.sha1(str(b.resolve()).encode()).hexdigest()[:12]
            d = cache / "refrakt" / "dev-layer" / tag
            try:
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dev, d / "VkLayer_refrakt_dev.json")
                return str(d)
            except OSError:
                pass
        for cand in (b / "layer", b):
            if (cand / LAYER_MANIFEST).exists() or list(cand.glob("*refrakt*.json")):
                return str(cand)
    return None


# --------------------------------------------------------------------------
# injection blocklist (logic lives in the compiled refrakt-blockcheck helper,
# shared with the layer; there is deliberately no override)
# --------------------------------------------------------------------------

BLOCKCHECK = "refrakt-blockcheck"
BLOCKCHECK_TAG = "refrakt-blockcheck v1 "


def find_blockcheck() -> Path | None:
    # Run from a source tree: that tree's build has the current list, which may
    # be newer than an installed helper; installed CLI: the installed helper.
    builds = [b / "layer/blocklist" / BLOCKCHECK for b in (SOURCE_ROOT / "build", SOURCE_ROOT / "builddir")]
    from_source = (SOURCE_ROOT / "meson.build").is_file()
    cands = [SCRIPT_PATH.parent / BLOCKCHECK]
    cands += builds + [install_paths()["bin"] / BLOCKCHECK] if from_source else \
        [install_paths()["bin"] / BLOCKCHECK] + builds
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def parse_blockcheck(rc: int, out: str) -> tuple[bool, str]:
    """(allowed, reason). Anything unexpected counts as blocked (fail closed)."""
    line = next((l for l in out.splitlines() if l.startswith(BLOCKCHECK_TAG)), "")
    verdict = line[len(BLOCKCHECK_TAG):]
    if rc == 0 and verdict == "ALLOWED":
        return True, ""
    if rc in (10, 11) and verdict.startswith("BLOCKED"):
        return False, verdict[len("BLOCKED"):].strip()
    return False, f"blocklist check failed (exit {rc})"


def inject_blocked(cmd: list[str], exe: str | Path | None = None,
                   runner=subprocess.run, env: dict[str, str] | None = None) -> str | None:
    """None if injection into `cmd` is allowed, else the reason. `env`: extra
    environment the game would start with (e.g. SteamAppId), checked as well."""
    if any(INJECT_DENY in c for c in cmd):
        return f"{INJECT_DENY}: refrakt never injects into this app (use `refrakt run`, post mode)"
    exe = exe or find_blockcheck()
    if exe is None:
        return f"{BLOCKCHECK} not found (build or install refrakt); refusing to inject"
    try:
        kw = {"env": {**os.environ, **env}} if env else {}
        r = runner([str(exe), "--", *cmd], capture_output=True, text=True, timeout=30, **kw)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"{BLOCKCHECK} failed: {e}"
    ok, why = parse_blockcheck(r.returncode, r.stdout)
    return None if ok else why


def write_session(cmd: list[str], *, mode: str, preset: str | None,
                  profile: str | None = None) -> None:
    """$XDG_RUNTIME_DIR/refrakt/session.json for refrakt-panel (current game).
    Written just before exec, so `pid` is the game launcher's pid. Never fails."""
    try:
        pid = profile or profile_id_for_command(cmd)
        try:
            name = _games_module().game_name_for_id(pid)
        except Exception:  # noqa: BLE001
            name = None
        d = stats_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"session.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps({"id": pid, "name": name, "mode": mode,
                                   "preset": preset or "", "command": list(cmd),
                                   "started": time.time(), "pid": os.getpid(),
                                   **({"background": True} if background_process() else {})}))
        os.replace(tmp, d / "session.json")
    except OSError:
        pass


def warn_game_hints(cmd: list[str], *, preset: str | None, profile: str | None = None) -> None:
    """Log a hint (data/game_hints.json) for each effect of the look that the
    game's hints mark off / off unless ...; never changes anything, never fails."""
    try:
        pid = profile or profile_id_for_command(cmd)
        if not pid:
            return
        text = read_config_text()
        prof = config_path().parent / "profiles" / f"{pid}.ini"
        if prof.is_file():  # a per-game profile's chain wins (merged over refrakt.ini)
            pchain = ini_get(prof.read_text(), "general", "chain")
            if pchain is not None:
                text = f"[general]\nchain = {pchain}\n"
        chain = parse_list(ini_get(text, "general", "chain"))
        for line in _games_module().hint_warnings(pid, chain, preset):
            warn(line)
    except Exception:  # noqa: BLE001 - hints are advisory
        pass


def refuse_injection(why: str) -> None:
    warn(f"injection refused: {why}")
    warn("this game is on refrakt's built-in injection blocklist (anti-cheat or "
         "shader policy). Post mode still works: refrakt run -- <command>")
    sys.exit(3)


def cmd_inject(a: argparse.Namespace) -> int:
    cmd = a.cmd
    check_only = bool(cmd) and cmd[0] == "check"
    if check_only:
        cmd = cmd[1:]
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        die("usage: refrakt inject [options] -- <command ...> | refrakt inject check -- <command ...>")
    why = inject_blocked(cmd)
    if why is not None:
        refuse_injection(why)
    if check_only:
        print("injection allowed (not on the blocklist)")
        pid = profile_id_for_command(cmd)
        if pid:
            f = config_path().parent / "profiles" / f"{pid}.ini"
            print(f"profile: {pid} ({'profiles/' + f.name if f.is_file() else 'no profile file, refrakt.ini only'})")
        return 0
    if a.preset:
        use_preset(a.preset, dry_run=a.dry_run, with_=a.with_, without=a.without,
                   engine_depth=True)
    cfg = ini_parse(read_config_text()).get("general", {})
    gl, gl_why = resolve_gl_backend(cmd, getattr(a, "gl_backend", None), layer_needed=bool(a.record))
    note_gl_backend(gl, gl_why, cmd)
    caps = gpu_capabilities()
    smooth = smooth_motion_allowed(a.smooth_motion or parse_bool(cfg.get("smooth_motion")), caps)
    fps = a.fps
    if fps is None and smooth and _cfg_fps(cfg) > 0:
        fps = _cfg_fps(cfg)  # the user's own cap wins over the Smooth Motion cap
    argv, env_add = build_inject(
        cmd, smooth_motion=smooth, display_refresh=detect_monitor()[2] or None,
        fps=fps, low_latency=a.low_latency, layer_dir=a.layer_path or find_dev_layer_dir(),
        record=a.record, record_every=a.record_every, record_mv=a.record_mv,
        record_gbuffer=a.record_gbuffer, record_trigger=a.record_trigger, gl_backend=gl)
    warn_game_hints(cmd, preset=a.preset)
    no_ai_depth_env(env_add, caps)  # the AI fallback never runs on the CPU
    if a.dry_run:
        print(" ".join(f"{k}={shlex.quote(v)}" for k, v in env_add.items()), shlex.join(argv))
        return 0
    write_session(cmd, mode="inject", preset=a.preset)
    env = dict(os.environ)
    env.update(env_add)
    try:
        os.execvpe(argv[0], argv, env)
    except OSError as e:
        die(f"cannot exec {argv[0]}: {e}")
    return 1


def note_gl_backend(gl: str, why: str, cmd: list[str]) -> None:
    """One stderr line when the GL backend matters (Zink used, asked for but not
    possible, or an OpenGL game that could try it)."""
    if gl == "zink":
        warn(f"OpenGL through Mesa Zink: {why}")
    elif why.startswith(("no effects", "refrakt is disabled")):
        warn(f"native OpenGL: {why}")
    elif not why.startswith(("not an OpenGL", "gl_backend = native")):
        warn(f"native OpenGL ({why}); the layer cannot see OpenGL frames")


LEAD_MAX_FRACTION = 0.36  # 6000 us at 60 Hz, ~2500 us at 144 Hz


def nested_lead_us(lead_us: int, refresh: float) -> int:
    """gamescope nested frame lead for this refresh: the configured value, at
    most LEAD_MAX_FRACTION of the refresh interval (the lead plus gamescope's
    own draw time + redzone must stay inside one refresh)."""
    lead = max(0, int(lead_us))
    if refresh and refresh > 0:
        lead = min(lead, int(LEAD_MAX_FRACTION * 1e6 / refresh))
    return lead


def parse_lead_us(v: str | None) -> int | None:
    """general.nested_vblank_lead_us -> microseconds, None if unset/invalid."""
    if v is None or not str(v).strip():
        return None
    try:
        n = int(round(float(str(v).split(";")[0].strip())))
    except ValueError:
        warn(f"nested_vblank_lead_us: expected microseconds, got {v!r}; using gamescope's default")
        return None
    return max(0, min(n, 50000))


def cmd_run(a: argparse.Namespace) -> int:
    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        die("usage: refrakt run [options] -- <command ...>")
    if a.preset:
        use_preset(a.preset, dry_run=a.dry_run, with_=a.with_, without=a.without)
    if not a.dry_run:
        try:  # daily upstream shader refresh in the background; never fails the run
            _fx_module().maybe_background_update(SCRIPT_PATH)
        except Exception:  # noqa: BLE001
            pass
    cfg = ini_parse(read_config_text()).get("general", {})
    caps = gpu_capabilities()
    smooth = smooth_motion_allowed(a.smooth_motion or parse_bool(cfg.get("smooth_motion")), caps)
    lead = a.frame_lead_us if a.frame_lead_us is not None else parse_lead_us(cfg.get("nested_vblank_lead_us"))
    gl = "native"
    if a.no_gamescope:
        why = inject_blocked(cmd)
        if why is not None:
            refuse_injection(why)
        w, h, r = 0, 0, 0.0
        gl, gl_why = resolve_gl_backend(cmd, getattr(a, "gl_backend", None), a.profile)
        note_gl_backend(gl, gl_why, cmd)
    else:
        gs_bin = _gamescope_module().resolve_gamescope()
        if not shutil.which(gs_bin):
            die("gamescope not found in PATH")
        gs_hook = None
        if not a.no_gs_hook and gamescope_has_hook(gs_bin):
            gs_hook = find_gs_hook_lib()
            if gs_hook is None:
                warn(f"{GS_HOOK_LIB} not found (refrakt install); using the layer (--backend sdl)")
        w, h, r = (a.width, a.height, a.refresh)
        dw, dh, dr = detect_monitor()
        w, h, r = w or dw, h or dh, r or dr
        up = resolve_upscale(a.upscaler, a.render_scale, ini_parse(read_config_text()).get("upscale", {}),
                             game_upscale_hint(a.profile or profile_id_for_command(cmd)),
                             w, h, r, gamescope_filters(gs_bin))
        if up["scale"] > 1.0:
            warn(f"upscaling: game renders at {up['render'][0]}x{up['render'][1]}, "
                 f"{up['filter']} to {w}x{h} ({up['why']})")
    fps = a.fps
    if fps is None and smooth and _cfg_fps(cfg) > 0:
        fps = _cfg_fps(cfg)  # the user's own cap wins over the Smooth Motion cap
    argv, env_add = build_run(
        cmd, width=w, height=h, refresh=r, no_gamescope=a.no_gamescope,
        display_refresh=(detect_monitor()[2] if a.no_gamescope else r) or None,
        smooth_motion=smooth, fps=fps, low_latency=a.low_latency,
        gamescope_args=sum((shlex.split(g) for g in a.gamescope_arg or []), []),
        layer_dir=a.layer_path or find_dev_layer_dir(),
        profile=a.profile, gl_backend=gl,
        **({} if a.no_gamescope else {"monitor_refresh": dr, "gamescope_bin": gs_bin,
                                      "gs_hook": gs_hook,
                                      "vblank_lead_us": lead, "render": up["render"],
                                      "upscale_filter": up["filter"],
                                      "upscale_sharpness": up["sharpness"]}))
    warn_game_hints(cmd, preset=a.preset, profile=a.profile)
    no_ai_depth_env(env_add, caps)
    try:  # one clear warning; the run always goes on (without AI depth)
        note = ai_depth_run_note(run_chain(cmd, a.profile), {e["name"]: e for e in load_effects()},
                                 caps, overlay=not a.no_gamescope)
    except Exception:  # noqa: BLE001 - advisory
        note = None
    if note:
        warn(note)
    if a.dry_run:
        print(" ".join(f"{k}={shlex.quote(v)}" for k, v in env_add.items()),
              shlex.join(argv))
        return 0
    app = flatpak_app_id(cmd)
    if app in SINGLE_INSTANCE_APPS and not wait_single_instance(app):
        die(f"{app} is already running (see `flatpak ps`); close it first. It allows "
            "one instance only: a second start aborts or crashes (SIGSEGV)")
    if not a.no_gamescope:
        warn_secure_mode(shutil.which(gs_bin) or gs_bin)
    write_session(cmd, mode="inject" if a.no_gamescope else "overlay", preset=a.preset,
                  profile=a.profile)
    env = dict(os.environ)
    env.update(env_add)
    try:
        os.execvpe(argv[0], argv, env)
    except OSError as e:
        die(f"cannot exec {argv[0]}: {e}")
    return 1


def has_file_caps(path: str) -> bool:
    try:
        return bool(os.getxattr(path, "security.capability"))
    except (OSError, AttributeError):
        return False


def warn_secure_mode(gs_path: str) -> None:
    """A gamescope with file capabilities (setcap cap_sys_nice) runs in secure
    mode: the Vulkan loader then ignores HOME/XDG_DATA_HOME/VK_ADD_IMPLICIT_LAYER_PATH
    and never finds a user-local (~/.local/share) refrakt layer."""
    if not has_file_caps(gs_path):
        return
    try:
        user_local = install_paths()["layer_manifest_dir"].resolve().is_relative_to(
            Path.home().resolve())
    except OSError:
        user_local = True
    if user_local:
        warn(f"{gs_path} has file capabilities (setcap): the Vulkan loader runs in secure "
             "mode and will not load the user-local refrakt layer; undo with "
             "`refrakt gamescope setcap --remove`")


# --------------------------------------------------------------------------
# on/off/status/config
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# GPU capabilities: AI depth and the NVIDIA-only features (`refrakt gpu`)
# --------------------------------------------------------------------------
# AI depth runs in refraktd: on NVIDIA through ONNX Runtime's CUDA / TensorRT
# provider, elsewhere (and on NVIDIA without that runtime) on refraktd's own
# Vulkan backend (docs/vulkan-depth.md). `refraktd --providers` says whether the
# GPU has cooperative matrix ("vulkan-coopmat": the fast path, AI depth is
# available) or only the plain FMA path ("vulkan-fma": several times slower, so
# reported "available (slow)" and left off until the user starts refraktd).
# CPU inference is never offered. One check for everything: `refrakt status`,
# `refrakt gpu --json`, refrakt run, the depth-model switch and refrakt-panel
# (which runs `refrakt gpu --json`).

GPU_VENDOR_VAR = "REFRAKT_GPU_VENDOR"  # tests / QA: pretend nvidia | amd | intel | none
# tests / QA: the `refraktd --providers` JSON to assume (the JSON text or a file with it)
PROVIDERS_VAR = "REFRAKT_PROVIDERS_JSON"
PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
AI_DEPTH_NO_GPU = "needs a Vulkan 1.3 GPU with fp16 compute (or NVIDIA with CUDA)"
AI_DEPTH_VULKAN_EXPERIMENTAL = "AI depth via Vulkan (experimental on AMD/Intel: untested hardware)"
# FMA path vs cooperative matrix, measured on the RTX 5060 Ti (22.6 vs 5.2 ms at 518x294)
FMA_SLOWDOWN = 4
# Set for the game session when AI depth is unavailable: the layer then never
# reaches a refraktd that would run on the CPU.
DEPTH_SOCKET_VAR = "REFRAKT_DEPTH_SOCKET"
NO_DEPTH_SOCKET = "/nonexistent/refrakt-ai-depth-unavailable"
# Effects that need NVIDIA hardware / NGX (greyed out elsewhere).
NVIDIA_ONLY_EFFECTS = ("dlss_dlaa", "dlss5")
# Same name heuristic as refrakt-panel's effectNeedsDepth (gui/src/ui_logic.cpp).
_DEPTHY_EFFECTS = ("refrakt_gtao", "refrakt_ssgi", "refrakt_ssr", "ssao", "fog_depth", "dof", "debug_depth")
_DEPTHY_FX = ("crcgi", "mxao", "rtgi", "ssao")


def pci_display_vendors(sysfs: Path = Path("/sys/bus/pci/devices")) -> list[str]:
    """Vendors ("nvidia", "amd", "intel", "0x....") of the display-class PCI devices."""
    out = []
    try:
        devs = sorted(sysfs.iterdir())
    except OSError:
        return out
    for d in devs:
        try:
            if not (d / "class").read_text().strip().startswith("0x03"):
                continue
            v = (d / "vendor").read_text().strip().lower()
        except OSError:
            continue
        out.append(PCI_VENDORS.get(v, v))
    return out


def nvidia_driver_version(proc: Path = Path("/proc/driver/nvidia/version")) -> str | None:
    """The loaded NVIDIA kernel driver's version, None if it is not loaded (nouveau, none)."""
    try:
        first = proc.read_text().split("\n", 1)[0]
    except OSError:
        return None
    m = re.search(r"\b(\d{3,}\.\d+(?:\.\d+)?)\b", first)
    return m.group(1) if m else "unknown"


def find_ort_lib() -> Path | None:
    """libonnxruntime refraktd would load (search order of daemon/src/engine.cpp ortLibCandidates)."""
    import glob
    cands = []
    if os.environ.get("REFRAKT_ORT_LIB"):
        cands.append(os.environ["REFRAKT_ORT_LIB"])
    dirs = [d for d in (os.environ.get("REFRAKT_ORT_DIR"),) if d]
    dirs.append(str(data_home() / "refrakt/ort"))
    for d in dirs:
        for pat in ("/libonnxruntime.so*", "/lib/libonnxruntime.so*",
                    "/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*"):
            cands += sorted(glob.glob(d + pat))
    for base in (data_home() / "refrakt/venv", data_home() / "dlssnr/depthenv"):
        cands += sorted(glob.glob(str(base) + "/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*"))
    cands += ["/usr/lib/libonnxruntime.so.1", "/usr/lib64/libonnxruntime.so.1",
              "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1"]
    for c in cands:
        if c and os.path.exists(c):
            return Path(c)
    return None


def ort_gpu_providers(lib: Path | None) -> list[str]:
    """GPU execution providers shipped next to an ONNX Runtime library ("tensorrt", "cuda")."""
    if lib is None:
        return []
    d = Path(os.path.realpath(lib)).parent
    return [p for p in ("tensorrt", "cuda") if (d / f"libonnxruntime_providers_{p}.so").exists()]


def daemon_provider() -> str | None:
    """The provider a running refraktd reports (daemon/src/server.cpp writes
    <socket>.provider): "tensorrt", "cuda", "cpu", ...; None when not running."""
    sock = Path(os.environ.get(DEPTH_SOCKET_VAR) or (runtime_dir() / "depthd.sock"))
    if not sock.exists():
        return None
    try:
        return Path(str(sock) + ".provider").read_text().strip() or None
    except OSError:
        return None


def refraktd_exe() -> Path | None:
    """The refraktd the user service runs: $REFRAKT_REFRAKTD, ~/.local/bin, $PATH, a build dir."""
    if os.environ.get("REFRAKT_REFRAKTD"):
        return Path(os.environ["REFRAKT_REFRAKTD"])
    p = install_paths()["bin"] / "refraktd"
    if p.is_file():
        return p
    w = shutil.which("refraktd")
    if w:
        return Path(w)
    for b in build_dirs():
        f = _find(b, ["refraktd"])
        if f:
            return f
    return None


def _measure_cache() -> Path:
    return _xdg("XDG_CACHE_HOME", ".cache") / "refrakt" / "vulkan-depth-ms.json"


def refraktd_providers(*, measure: bool = False) -> dict | None:
    """`refraktd --providers` as a dict ({"providers": [...], "auto": ...}); None when refraktd
    is missing or fails. $REFRAKT_PROVIDERS_JSON mocks it. measure: also time the Vulkan
    backend on the current depth model (cached per refraktd binary + model: "ms")."""
    mock = os.environ.get(PROVIDERS_VAR)
    if mock:
        try:
            return json.loads(mock if mock.lstrip().startswith("{") else Path(mock).read_text())
        except (OSError, ValueError):
            return None
    exe = refraktd_exe()
    if exe is None:
        return None
    model = str(data_home() / "refrakt/models" / current_depth_model()[1])
    try:
        key = f"{exe}:{exe.stat().st_mtime_ns}:{model}"
    except OSError:
        return None
    cached = None
    try:
        c = json.loads(_measure_cache().read_text())
        if c.get("key") == key:
            cached = c
    except (OSError, ValueError):
        pass
    cmd = [str(exe), "--providers"]
    if measure and cached is None:
        cmd += ["--measure", "--model", model]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120 if "--measure" in cmd else 20,
                           env=dict(os.environ, REFRAKT_DEPTH_MODEL=model, **refraktd_mesa_env()))
        d = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not isinstance(d, dict):
        return None
    vk = vulkan_provider(d)
    if vk is not None:
        if "ms" in vk:
            try:
                _measure_cache().parent.mkdir(parents=True, exist_ok=True)
                _measure_cache().write_text(json.dumps({"key": key, "ms": vk["ms"], "ms_size": vk.get("ms_size"),
                                                        "path": vk.get("path")}) + "\n")
            except OSError:
                pass
        elif cached is not None and cached.get("path") == vk.get("path"):
            vk["ms"], vk["ms_size"] = cached.get("ms"), cached.get("ms_size")
    return d


def vulkan_provider(providers: dict | None) -> dict | None:
    """The available "vulkan" entry of a `refraktd --providers` dict, else None."""
    for p in (providers or {}).get("providers") or []:
        if isinstance(p, dict) and p.get("name") == "vulkan" and p.get("available"):
            return p
    return None


def _slow_text(ms) -> str:
    if isinstance(ms, (int, float)) and ms > 0:
        return f"~{ms:.0f} ms per frame"
    return f"roughly {FMA_SLOWDOWN}x slower than with cooperative matrix; `refrakt gpu --measure` times it"


def gpu_capabilities(*, vendor: str | None = None, vendors: list[str] | None = None,
                     driver: str | None = None, ort: list[str] | None = None,
                     daemon: str | None = None, providers: dict | None = None,
                     measure: bool = False) -> dict:
    """{vendor, vendors, nvidia_driver, onnx_gpu_providers, daemon_provider, ai_depth,
    ai_depth_reason, ai_depth_provider, ai_depth_slow, ai_depth_ms, ai_depth_experimental,
    nvidia, nvidia_reason}. `vendor` (or $REFRAKT_GPU_VENDOR) mocks the machine:
    "nvidia" = GPU + driver + ORT CUDA provider, "amd" / "intel" / "none" = that GPU
    only; `providers` (or $REFRAKT_PROVIDERS_JSON) mocks `refraktd --providers`.
    Without a mock the other arguments default to the real checks.
    AI depth: a running refraktd reports a GPU provider; an NVIDIA GPU with its driver
    plus ONNX Runtime's CUDA / TensorRT provider; or refraktd's Vulkan backend with
    cooperative matrix. Vulkan without it (FMA path) is "available (slow)": ai_depth
    stays False (off by default) with ai_depth_slow True, until refraktd runs on it."""
    mock = (vendor or os.environ.get(GPU_VENDOR_VAR) or "").strip().lower()
    if mock:
        vendors = [] if mock == "none" else [mock]
        driver = "mock" if mock == "nvidia" else None
        ort = ["cuda"] if mock == "nvidia" else []
        daemon = None
        if providers is None and os.environ.get(PROVIDERS_VAR):
            providers = refraktd_providers()
    else:
        vendors = pci_display_vendors() if vendors is None else vendors
        driver = nvidia_driver_version() if driver is None else driver
        if ort is None:
            ort = ort_gpu_providers(find_ort_lib())
        daemon = daemon_provider() if daemon is None else daemon
    has_nv = "nvidia" in vendors
    primary = "nvidia" if has_nv else (vendors[0] if vendors else "none")
    nvidia = has_nv and bool(driver)
    cuda_ok = has_nv and bool(driver) and bool(ort)
    # refraktd's Vulkan backend: asked only when the CUDA route is not there
    if providers is None and not mock and not cuda_ok and not (daemon and daemon != "cpu"):
        providers = refraktd_providers(measure=measure)
    vk = vulkan_provider(providers)
    vk_path = (vk or {}).get("path") or ("vulkan-coopmat" if (vk or {}).get("coopmat") else "vulkan-fma")
    vk_vendor = (vk or {}).get("vendor") or primary
    slow, ms, prov = False, (vk or {}).get("ms"), None
    experimental = False
    if daemon and daemon != "cpu":
        prov = daemon
        slow = daemon == "vulkan-fma"
        experimental = daemon.startswith("vulkan") and primary != "nvidia"
        ai = True
        why = f"refraktd runs on {daemon}" + (f" (slow: {_slow_text(ms)})" if slow else "")
        if experimental and not slow:
            why = f"{AI_DEPTH_VULKAN_EXPERIMENTAL}; refraktd runs on {daemon}"
    elif cuda_ok:
        ai, why, prov = True, f"NVIDIA driver {driver}, ONNX Runtime {'/'.join(ort)}", ort[0]
    elif vk is not None and vk_path != "vulkan-fma":
        ai, prov = True, vk_path
        experimental = vk_vendor != "nvidia"
        why = (AI_DEPTH_VULKAN_EXPERIMENTAL if experimental
               else "AI depth via Vulkan (no ONNX Runtime with the CUDA provider)")
    elif vk is not None:
        ai, slow, prov = False, True, vk_path
        experimental = vk_vendor != "nvidia"
        why = (f"available (slow): this GPU has no cooperative matrix, so AI depth runs on the plain "
               f"Vulkan path ({_slow_text(ms)}); off by default, `systemctl --user enable --now refraktd` "
               "turns it on")
    elif has_nv and not driver:
        ai, why = False, "the NVIDIA driver is not loaded (nouveau?): install the NVIDIA driver"
    elif has_nv:
        ai, why = False, "no ONNX Runtime with the CUDA provider (re-run install.sh)"
    else:
        ai, why = False, AI_DEPTH_NO_GPU
    if nvidia:
        nv_why = f"NVIDIA driver {driver}"
    elif has_nv:
        nv_why = "the NVIDIA driver is not loaded"
    else:
        nv_why = "NVIDIA GPU required"
    return {"vendor": primary, "vendors": vendors, "nvidia_driver": driver,
            "onnx_gpu_providers": ort, "daemon_provider": daemon,
            "ai_depth": ai, "ai_depth_reason": why, "ai_depth_provider": prov,
            "ai_depth_slow": slow, "ai_depth_ms": ms if slow else None,
            "ai_depth_experimental": experimental,
            "nvidia": nvidia, "nvidia_reason": nv_why}


def effect_needs_depth(name: str, effects: dict[str, dict]) -> bool:
    """Needs depth to do anything (effects.json "needs", or a known depth .fx)."""
    e = effects.get(name)
    if e is not None and "depth" in (e.get("needs") or []):
        return True
    if name in _DEPTHY_EFFECTS:
        return True
    low = name.lower()
    return low.startswith("fx:") and any(k in low for k in _DEPTHY_FX)


def run_chain(cmd: list[str], profile: str | None = None) -> list[str]:
    """The chain a launch of `cmd` runs: the per-game profile's, else refrakt.ini's."""
    pid = profile or profile_id_for_command(cmd)
    if pid:
        prof = config_path().parent / "profiles" / f"{pid}.ini"
        if prof.is_file():
            pchain = ini_get(prof.read_text(), "general", "chain")
            if pchain is not None:
                return parse_list(pchain)
    return parse_list(ini_get(read_config_text(), "general", "chain"))


def ai_depth_run_note(chain: list[str], effects: dict[str, dict], caps: dict, *, overlay: bool) -> str | None:
    """The one warning for a launch without AI depth, None when nothing is lost.
    Overlay mode: depth effects get no depth. Inject mode uses the game's depth."""
    if caps.get("ai_depth") or not overlay:
        return None
    need = [n for n in chain if effect_needs_depth(n, effects)]
    if not need:
        return None
    return (f"AI depth unavailable: {caps.get('ai_depth_reason')}. Continuing without it: "
            f"{', '.join(need)} {'is' if len(need) == 1 else 'are'} skipped in Overlay mode "
            "(Inject mode uses the game's own depth).")


def smooth_motion_allowed(smooth: bool, caps: dict) -> bool:
    """NVIDIA Smooth Motion is a driver feature: dropped with a note elsewhere."""
    if smooth and not caps.get("nvidia"):
        warn(f"NVIDIA Smooth Motion ignored: {caps.get('nvidia_reason')}")
        return False
    return smooth


def no_ai_depth_env(env_add: dict[str, str], caps: dict) -> None:
    """No AI depth on this machine: point the layer at no refraktd, so a daemon
    started by hand never runs the game's depth on the CPU."""
    if not caps.get("ai_depth") and DEPTH_SOCKET_VAR not in os.environ:
        env_add[DEPTH_SOCKET_VAR] = NO_DEPTH_SOCKET


def gpu_lines(caps: dict) -> list[str]:
    v = caps.get("vendor", "none")
    lines = [f"gpu            {v}" + (f" (driver {caps['nvidia_driver']})" if caps.get("nvidia_driver") else "")]
    state = ("available" if caps.get("ai_depth") else "unavailable") if not caps.get("ai_depth_slow") else \
        ("available (slow)" if caps.get("ai_depth") else "available (slow, off)")
    reason = caps.get("ai_depth_reason") or ""
    lines.append(f"AI depth       {state}: {reason.removeprefix('available (slow): ')}")
    if not caps.get("nvidia"):
        lines.append("NVIDIA-only    DLSS/DLAA, DLSS5, NVIDIA low-latency sleep, Smooth Motion, "
                     f"Frame Warp: unavailable ({caps.get('nvidia_reason')})")
    return lines


def cmd_gpu(a: argparse.Namespace) -> int:
    caps = gpu_capabilities(measure=getattr(a, "measure", False))
    oc = option_caps(caps)
    caps["dlss5"], caps["dlss5_reason"] = oc["dlss5"], oc["dlss5_reason"]
    if a.json:
        print(json.dumps(caps))
    else:
        print("\n".join(gpu_lines(caps)))
    return 0


# Depth models the panel offers (refraktd REFRAKT_DEPTH_MODEL, by name or file).
DEPTH_MODELS = {
    "quality": ("refrakt-depth-v11.onnx", "refrakt v11 (quality)"),
    "fast": ("refrakt-depth-fast.onnx", "refrakt fast"),
    "stock": ("depth-anything-v2-small.onnx", "stock Depth Anything V2 Small"),
}


def _depth_dropin() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / "systemd/user/refraktd.service.d/model.conf"


def current_depth_model() -> tuple[str, str]:
    """(choice key or "custom"/"stock", model file) from refraktd's systemd drop-in."""
    try:
        text = _depth_dropin().read_text()
    except OSError:
        return "stock", DEPTH_MODELS["stock"][0]
    m = re.search(r"REFRAKT_DEPTH_MODEL=(\S+)", text)
    if not m:
        return "stock", DEPTH_MODELS["stock"][0]
    f = os.path.basename(m.group(1).strip('"'))
    for k, (file, _) in DEPTH_MODELS.items():
        if f == file or f == file.removesuffix(".onnx"):
            return k, f
    return "custom", f


def cmd_depth_model(a: argparse.Namespace) -> int:
    if not a.choice:
        k, f = current_depth_model()
        models = {k2: {"file": v[0], "title": v[1],
                       "installed": (data_home() / "refrakt/models" / v[0]).exists()}
                  for k2, v in DEPTH_MODELS.items()}
        caps = gpu_capabilities()
        if a.json:
            print(json.dumps({"current": k, "file": f, "models": models, "available": caps["ai_depth"],
                              "slow": caps.get("ai_depth_slow", False), "reason": caps["ai_depth_reason"]}))
        else:
            print(f"{k} ({f})" + ("" if caps["ai_depth"] else f" - AI depth unavailable: {caps['ai_depth_reason']}"))
        return 0
    caps = gpu_capabilities()
    if not caps["ai_depth"] and not caps.get("ai_depth_slow"):
        # never write a setting that would (re)start refraktd on a CPU-only path
        print(f"refrakt: AI depth is unavailable here: {caps['ai_depth_reason']}", file=sys.stderr)
        return 3
    file, title = DEPTH_MODELS[a.choice]
    path = data_home() / "refrakt/models" / file
    if not path.exists():
        print(f"refrakt: {path} is missing (refrakt-fetch-model / training output)", file=sys.stderr)
        return 1
    d = _depth_dropin()
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text("# written by `refrakt depth-model` (refrakt-panel Settings)\n"
                   f"[Service]\nEnvironment=REFRAKT_DEPTH_MODEL={path}\n")
    os.replace(tmp, d)
    print(f"depth model: {title} ({file})")
    if not a.no_restart and shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "try-restart", "refraktd.service"], check=False)
    return 0


def cmd_onoff(on: bool) -> int:
    config_set("general.enabled", "true" if on else "false")
    print(f"refrakt {'enabled' if on else 'disabled'}")
    return 0


# stats.json "depth_source" / "motion_source" (refrakt/provider.h) in plain words.
DEPTH_SOURCE_TEXT = {
    "engine": "engine (the game's depth buffer)",
    "model": "AI model",
    "model-calibrated": "AI model mapped to the game's depth scale",
    "none": "none",
}
MOTION_SOURCE_TEXT = {
    "engine": "engine (camera reprojection)",
    "compute": "estimated (compute optical flow)",
    "nvof": "estimated (NVIDIA optical flow, one frame late)",
    "nvof-same-frame": "estimated (NVIDIA optical flow)",
    "unknown": "estimated",
    "none": "none",
}


def source_lines(stats: dict) -> list[str]:
    """mode / depth / motion lines for `refrakt status`. In injector mode the AI
    model is only a fallback while the game's depth is missing, so it is labelled
    as such (and "AI depth off" is never the story there)."""
    mode = stats.get("mode")
    if not isinstance(mode, str) or not mode:
        return []
    inj = mode == "injector"
    out = [f"mode           {'Inject (injector)' if inj else 'Overlay (' + mode + ')'}"]
    d = stats.get("depth_source")
    if isinstance(d, str) and d:
        t = DEPTH_SOURCE_TEXT.get(d, d)
        if inj and d in ("model", "model-calibrated"):
            t += " - fallback: the game's depth is missing"
        elif inj and d == "none":
            t = "none yet (waiting for the game's depth)"
        out.append(f"depth          {t}")
    m = stats.get("motion_source")
    if isinstance(m, str) and m:
        t = MOTION_SOURCE_TEXT.get(m, m)
        if inj and m not in ("engine", "none"):
            t += " - the game gives no engine motion"
        out.append(f"motion         {t}")
    j = stats.get("jitter_source")
    if isinstance(j, str) and j:
        out.append(f"jitter         {j}")
    return out


def format_status(stats: dict) -> str:
    def g(*ks, default="?"):
        d = stats
        for k in ks:
            if not isinstance(d, dict) or k not in d:
                return default
            d = d[k]
        return d

    def num(v, fmt="{:.2f}"):
        return fmt.format(v) if isinstance(v, (int, float)) else str(v)

    lines = source_lines(stats)
    fps = g("fps")
    lines.append(f"fps            {num(fps, '{:.1f}')}")
    p50 = g("present_interval_ms", "p50", default=g("present_p50_ms"))
    p99 = g("present_interval_ms", "p99", default=g("present_p99_ms"))
    lines.append(f"present (ms)   p50 {num(p50)}  p99 {num(p99)}")
    gpu = g("gpu_ms", default=None)
    total = gpu.get("total", "?") if isinstance(gpu, dict) else g("gpu_ms_total", default=gpu if gpu is not None else "?")
    lines.append(f"GPU total (ms) {num(total)}")
    chain = g("chain", default=g("enabled_chain", default=[]))
    lines.append("chain          " + (", ".join(map(str, chain)) if chain else "(empty)"))
    if isinstance(gpu, dict) and isinstance(gpu.get("passes"), dict):  # core's stats.json
        for name, v in gpu["passes"].items():
            lines.append(f"  {'pass':<9} {name:<18} {num(v)} ms")
    for section in ("effects", "providers"):
        per = g(f"gpu_ms_{section}", default=g(section, default={}))
        if isinstance(per, dict):
            for name, v in per.items():
                if isinstance(v, dict):
                    v = v.get("gpu_ms", v.get("ms", "?"))
                lines.append(f"  {section[:-1]:<9} {name:<18} {num(v)} ms")
        elif isinstance(per, list):
            for e in per:
                if isinstance(e, dict):
                    lines.append(f"  {section[:-1]:<9} {e.get('name','?'):<18} "
                                 f"{num(e.get('gpu_ms', e.get('ms', '?')))} ms")
    for w in g("warnings", default=[]) or []:
        # an older injector layer blamed "AI depth off": not a problem when engine depth runs
        if stats.get("mode") == "injector" and "AI depth off" in str(w):
            continue
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def cmd_status(a: argparse.Namespace) -> int:
    cfg = ini_parse(read_config_text()).get("general", {})
    caps = gpu_capabilities()
    p = stats_dir() / "stats.json"
    stats, why = None, ""
    try:
        stats = json.loads(p.read_text())
    except FileNotFoundError:
        why = f"no stats ({p} missing) - is a refrakt session running?"
    except ValueError as e:
        why = f"stats.json unreadable: {e}"
    if a.json:  # the live stats plus "capabilities" (`refrakt gpu --json`)
        out = dict(stats) if isinstance(stats, dict) else {"error": why}
        out["capabilities"] = caps
        print(json.dumps(out, indent=2))
        return 0 if stats is not None else 1
    print(f"config         {config_path()} (enabled={cfg.get('enabled', 'true')}, "
          f"order={cfg.get('order', 'auto')})")
    print("\n".join(gpu_lines(caps)))
    if stats is None:
        print(why)
        return 1
    try:
        import time
        age = time.time() - p.stat().st_mtime
        if age > 3:
            print(f"(stats are {age:.0f} s old - session may have ended)")
    except OSError:
        pass
    print(format_status(stats))
    return 0


def cmd_config(a: argparse.Namespace) -> int:
    if a.action == "get":
        text = read_config_text()
        if not a.key:
            sys.stdout.write(text)
            return 0
        sec, key = split_key(a.key)
        v = ini_get(text, sec, key)
        if v is None:
            return 1
        print(v)
    elif a.action == "set":
        if not a.key or a.value is None:
            die("usage: refrakt config set <section.key> <value>")
        config_set(a.key, a.value)
    elif a.action == "edit":
        p = config_path()
        if not p.exists():
            write_config_text(DEFAULT_CONFIG)
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
        return subprocess.call(shlex.split(editor) + [str(p)])
    elif a.action == "path":
        print(config_path())
    return 0


# --------------------------------------------------------------------------
# effects / order
# --------------------------------------------------------------------------

STAGES = ("Analysis", "Scene", "Neural", "Temporal", "FinalLook")


def effects_json_paths() -> list[Path]:
    out = []
    if os.environ.get("REFRAKT_DATA_DIR"):
        out.append(Path(os.environ["REFRAKT_DATA_DIR"]) / "effects/effects.json")
    out.append(install_paths()["share"] / "effects/effects.json")
    # a build tree's copy lists only the effects that build contains (no
    # dlss_dlaa without -Ddlss=enabled); the source copy lists all of them
    out += [b / "shaders/effects/effects.json" for b in build_dirs()]
    out.append(SOURCE_ROOT / "shaders/effects/effects.json")
    # system install (meson install, refrakt-git package): <prefix>/share/refrakt
    out.append(SCRIPT_PATH.parent.parent / "share/refrakt/effects/effects.json")
    return out


def load_effects() -> list[dict]:
    for p in effects_json_paths():
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except ValueError as e:
                warn(f"{p}: {e}")
                continue
            if isinstance(d, dict):
                d = d.get("effects", [])
            return [e for e in d if isinstance(e, dict) and "name" in e]
    return []


def stage_index(s: str) -> int:
    s = (s or "").lower()
    alias = {"final": "finallook"}
    s = alias.get(s, s)
    for i, n in enumerate(STAGES):
        if n.lower() == s:
            return i
    return len(STAGES) - 1


def auto_order(chain: list[str], effects: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Mirror of the core auto order (contracts.md): stage sort, Kahn within
    stage on before/after, ties by chain (registry) order, split_view last.
    Used only for display; the layer runs core's implementation."""
    warnings: list[str] = []
    present = [n for n in dict.fromkeys(chain)]
    for n in present:
        if n not in effects:
            warnings.append(f"unknown effect '{n}'")
    pos = {n: i for i, n in enumerate(present)}
    result: list[str] = []
    split = [n for n in present if n == "split_view"]
    rest = [n for n in present if n != "split_view"]
    by_stage: dict[int, list[str]] = {}
    for n in rest:
        by_stage.setdefault(stage_index(effects.get(n, {}).get("stage", "FinalLook")), []).append(n)
    for st in sorted(by_stage):
        nodes = by_stage[st]
        ns = set(nodes)
        edges: dict[str, set[str]] = {n: set() for n in nodes}
        for n in nodes:
            e = effects.get(n, {})
            for b in e.get("before", []) or []:
                if b in ns and b != n:
                    edges[n].add(b)
            for a_ in e.get("after", []) or []:
                if a_ in ns and a_ != n:
                    edges[a_].add(n)
        indeg = {n: 0 for n in nodes}
        for n in nodes:
            for m in edges[n]:
                indeg[m] += 1
        ready = sorted([n for n in nodes if indeg[n] == 0], key=pos.get)
        out = []
        while ready:
            n = ready.pop(0)
            out.append(n)
            for m in edges[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
            ready.sort(key=pos.get)
        if len(out) != len(nodes):
            left = [n for n in nodes if n not in out]
            warnings.append(f"cycle in {STAGES[st]} stage: {', '.join(left)} (registry order used)")
            out = sorted(nodes, key=pos.get)
        result += out
    return result + split, warnings


def cmd_effects(a: argparse.Namespace) -> int:
    effects = load_effects()
    if not effects:
        print("no effects.json found (looked in: "
              + ", ".join(map(str, effects_json_paths())) + ")")
        return 1
    chain = parse_list(ini_get(read_config_text(), "general", "chain"))
    if a.names:
        for e in effects:
            print(e["name"])
        return 0
    for e in sorted(effects, key=lambda e: (stage_index(e.get("stage", "")), e["name"])):
        mark = "*" if e["name"] in chain else " "
        needs = ",".join(e.get("needs", []) or [])
        params = " ".join(f"{p.get('name')}={p.get('def')}" for p in e.get("params", []) or [])
        print(f"{mark} {e['name']:<20} {e.get('stage', '?'):<10} "
              f"{('needs:' + needs) if needs else '':<22} {params}")
    # third-party ReShade .fx sources (credits; `refrakt fx list --credits` per technique)
    try:
        fx = _fx_module()
        cred = fx.credits([r for r, _ in fx.fx_roots(ini_parse(read_config_text()))])
    except Exception:  # noqa: BLE001 - credits are informational only
        cred = {}
    if cred:
        print("\nReShade .fx sources (fx:<source>/...; `refrakt fx list --credits`):")
        for name, c in cred.items():
            print(f"  {name:<16} {c}")
    return 0


def cmd_order(a: argparse.Namespace) -> int:
    text = read_config_text()
    chain = parse_list(ini_get(text, "general", "chain"))
    effects = {e["name"]: e for e in load_effects()}
    if a.mode in ("auto", "manual"):
        config_set("general.order", a.mode)
    if a.mode == "auto" or (a.mode == "show" and ini_get(text, "general", "order") != "manual"):
        order, warns = auto_order(chain, effects)
        if a.write:
            config_set("general.chain", ", ".join(order))
    else:
        order, warns = chain, []
    print("order: " + (" -> ".join(order) if order else "(empty)"))
    for w in warns:
        print(f"warning: {w}")
    return 0


# --------------------------------------------------------------------------
# install / uninstall
# --------------------------------------------------------------------------

def build_dirs() -> list[Path]:
    out = []
    if os.environ.get("REFRAKT_BUILD_DIR"):
        out.append(Path(os.environ["REFRAKT_BUILD_DIR"]))
    out += [SOURCE_ROOT / "build", SOURCE_ROOT / "builddir", Path.cwd() / "build"]
    return [p for p in dict.fromkeys(out) if p.is_dir()]


def _find(build: Path, names: list[str]) -> Path | None:
    for n in names:
        for cand in (build / n, *build.glob(f"*/{n}"), *build.glob(f"*/*/{n}")):
            if cand.is_file():
                return cand
    return None


def refraktd_unit(exe: Path) -> str:
    return ("[Unit]\nDescription=refrakt depth model daemon\n\n"
            f"[Service]\nExecStart={exe}\nRestart=on-failure\nRestartSec=5\n\n"
            "[Install]\nWantedBy=default.target\n")


def layer_manifest(lib_path: Path, template: Path | None) -> str:
    d = None
    if template:
        try:
            d = json.loads(template.read_text())
        except ValueError:
            d = None
    if not d:
        d = {"file_format_version": "1.2.0",
             "layer": {"name": LAYER_NAME_DEFAULT, "type": "GLOBAL",
                       "api_version": "1.3.0", "implementation_version": "1",
                       "description": "refrakt post-processing layer",
                       "enable_environment": {LAYER_ENABLE_VAR: "1"},
                       "disable_environment": {"REFRAKT_DISABLE": "1"}}}
    d["layer"]["library_path"] = str(lib_path)
    d["layer"].setdefault("enable_environment", {LAYER_ENABLE_VAR: "1"})
    d["layer"].setdefault("disable_environment", {"REFRAKT_DISABLE": "1"})
    return json.dumps(d, indent=2) + "\n"


def panel_desktop(panel_exec: str) -> str:
    return f"""[Desktop Entry]
Type=Application
Name=refrakt
GenericName=Game post-processing
Comment=Pick a game, choose a look, play
Exec={panel_exec}
Icon=preferences-desktop-display
Terminal=false
Categories=Settings;Game;
NoDisplay=false
StartupNotify=false
X-KDE-Shortcuts=Home
Actions=window;

[Desktop Action window]
Name=Open as a window
Exec={panel_exec} --window
"""


def _manifest_file() -> Path:
    return install_paths()["share"] / "installed.txt"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan_install(build: Path | None) -> list[tuple[Path | None, Path, str | None]]:
    """List of (source file or None, destination, literal content or None)."""
    P = install_paths()
    plan: list[tuple[Path | None, Path, str | None]] = []
    plan.append((SCRIPT_PATH, P["bin"] / "refrakt", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_fx.py", P["lib"] / "python/refrakt_fx.py", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_games.py", P["lib"] / "python/refrakt_games.py", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_framewarp.py", P["lib"] / "python/refrakt_framewarp.py", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_nvfiles.py", P["lib"] / "python/refrakt_nvfiles.py", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_ngx.py", P["lib"] / "python/refrakt_ngx.py", None))
    plan.append((SCRIPT_PATH.parent / "refrakt_setup.py", P["lib"] / "python/refrakt_setup.py", None))
    # `refrakt setup`'s beta Mesa question (docs/zink.md)
    plan.append((SOURCE_ROOT / "tools/zink/fetch-mesa-dev.sh", P["lib"] / "fetch-mesa-dev.sh", None))
    softfork = SOURCE_ROOT / "tools/gamescope-softfork/softfork.py"
    if softfork.exists():
        plan.append((softfork, P["lib"] / "python/refrakt_gamescope.py", None))
        for pf in sorted((SOURCE_ROOT / "patches/gamescope").glob("*.patch")):
            plan.append((pf, P["share"] / "patches/gamescope" / pf.name, None))
    comp = SCRIPT_PATH.parent / "completions"
    plan.append((comp / "refrakt.fish", P["fish"] / "refrakt.fish", None))
    plan.append((comp / "_refrakt", P["zsh"] / "_refrakt", None))
    if build:
        lib = _find(build, [LAYER_LIB])
        if lib:
            dest = P["lib"] / LAYER_LIB
            plan.append((lib, dest, None))
            tmpl = _find(build, [LAYER_MANIFEST, "VkLayer_refrakt.json"])
            plan.append((None, P["layer_manifest_dir"] / LAYER_MANIFEST,
                         layer_manifest(dest, tmpl)))
        else:
            warn(f"{LAYER_LIB} not found in {build}; layer not installed")
        hook = _find(build, [f"gshook/{GS_HOOK_LIB}", GS_HOOK_LIB])
        if hook:
            plan.append((hook, P["lib"] / GS_HOOK_LIB, None))
        chk = _find(build, ["fx/refrakt-fx-check", "refrakt-fx-check"])
        if chk:  # compile check for `refrakt shaders update`
            plan.append((chk, P["lib"] / "refrakt-fx-check", None))
        for exe in ("refrakt-panel", "refraktd", BLOCKCHECK):
            f = _find(build, [exe])
            if f:
                plan.append((f, P["bin"] / exe, None))
        app = _find(build, ["refrakt-latency-app"])
        if app:
            plan.append((app, P["lib"] / "refrakt-latency-app", None))
        # compiled effect shaders, next to effects.json (core's default effect dir
        # ~/.local/share/refrakt/effects)
        for spv in sorted((build / "shaders/effects").glob("*.spv")):
            plan.append((spv, P["share"] / "effects" / spv.name, None))
        if _find(build, ["refraktd"]):
            plan.append((None, P["systemd_user"] / "refraktd.service",
                         refraktd_unit(P["bin"] / "refraktd")))
    # bundled permissive ReShade shaders (effects/third_party) -> a default
    # shader root of the layer (refrakt::fx::bundledShaderRoot)
    bundled = SOURCE_ROOT / "effects/third_party"
    if bundled.is_dir():
        for f in sorted(bundled.rglob("*")):
            if f.is_file():
                plan.append((f, P["share"] / "fx-bundled" / f.relative_to(bundled), None))
    # The build dir's copy leaves out effects this build lacks (dlss_dlaa without
    # -Ddlss=enabled), so the panel does not offer them; the source copy lists all.
    eff = build / "shaders/effects/effects.json" if build else None
    if eff is None or not eff.exists():
        eff = SOURCE_ROOT / "shaders/effects/effects.json"
    if eff.exists():
        plan.append((eff, P["share"] / "effects/effects.json", None))
    # shipped read-only presets (Natural, Realism, ...), listed by the panel
    # and `refrakt preset` next to the user's own
    for pr in sorted((SOURCE_ROOT / "data/presets").glob("*.ini")):
        plan.append((pr, P["share"] / "presets" / pr.name, None))
    # per-game effect hints (refrakt games info, the panel's Look tab, run/inject log)
    hints = SOURCE_ROOT / "data/game_hints.json"
    if hints.exists():
        plan.append((hints, P["share"] / "game_hints.json", None))
    # games known to ship NVIDIA runtime files (refrakt nvidia-files)
    nvsrc = SOURCE_ROOT / "data/nvidia_sources.json"
    if nvsrc.exists():
        plan.append((nvsrc, P["share"] / "nvidia_sources.json", None))
    fetch = SOURCE_ROOT / "daemon/data/refrakt-fetch-model.sh"
    if fetch.exists():
        plan.append((fetch, P["bin"] / "refrakt-fetch-model", None))
    for f in ("bench-latency.sh", "analyze.py", "analyze_probe.py"):
        src = SOURCE_ROOT / "tests/latency" / f
        if src.exists():
            plan.append((src, P["share"] / "latency" / f, None))
    panel_bin = P["bin"] / "refrakt-panel"
    plan.append((None, P["applications"] / PANEL_DESKTOP, panel_desktop(str(panel_bin))))
    return plan


def cmd_install(a: argparse.Namespace) -> int:
    build = Path(a.build_dir) if a.build_dir else next(iter(build_dirs()), None)
    if build is None:
        warn("no build dir found (use --build-dir); installing CLI only")
    plan = plan_install(build)
    records = []
    for src, dest, content in plan:
        if src is not None and not src.exists():
            continue
        print(f"install {dest}")
        if a.dry_run:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".refrakt-tmp")
        if content is not None:
            tmp.write_text(content)
        else:
            shutil.copyfile(src, tmp)
        mode = 0o755 if (src and os.access(src, os.X_OK)) or dest.parent.name == "bin" else 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, dest)
        records.append(f"file\t{dest}")
    # default config, only when absent; recorded with hash so uninstall only
    # removes it if unmodified
    cp = config_path()
    if not cp.exists():
        print(f"install {cp}")
        if not a.dry_run:
            write_config_text(DEFAULT_CONFIG)
            records.append(f"config\t{cp}\t{_sha(cp)}")
    # KDE global shortcut Home -> refrakt-panel
    if shutil.which("kwriteconfig6") and not a.no_shortcut:
        print("set KDE global shortcut Home -> refrakt-panel")
        if not a.dry_run:
            subprocess.call(["kwriteconfig6", "--file", "kglobalshortcutsrc",
                             "--group", "services", "--group", PANEL_DESKTOP,
                             "--key", "_launch", "Home"])
            records.append(f"kde-shortcut\t{PANEL_DESKTOP}")
            _reload_kglobalaccel()
    if a.dry_run:
        return 0
    if not a.no_shaders and not os.environ.get("REFRAKT_OFFLINE"):
        print("fetching upstream shaders (refrakt shaders update)")
        try:
            _fx_module().update_all(log=lambda m: print(f"  {m}"))
        except Exception as e:  # noqa: BLE001 - never fail the install over shaders
            warn(f"upstream shaders not fetched: {e}")
    # looks merged into others: drop the stale shipped copies of older installs
    for old_name, new_name in RETIRED_PRESETS.items():
        stale = data_home() / "refrakt" / "presets" / f"{old_name}.ini"
        if stale.is_file() and not (SOURCE_ROOT / "data/presets" / stale.name).exists():
            print(f"remove {stale} (merged into {new_name})")
            stale.unlink(missing_ok=True)
    mf = _manifest_file()
    old = mf.read_text().splitlines() if mf.exists() else []
    mf.parent.mkdir(parents=True, exist_ok=True)
    mf.write_text("\n".join(dict.fromkeys(old + records + [f"file\t{mf}"])) + "\n")
    if str(install_paths()["bin"]) not in os.environ.get("PATH", "").split(":"):
        warn(f"{install_paths()['bin']} is not in PATH")
    print("done. zsh: add ~/.local/share/zsh/site-functions to fpath for completions")
    return 0


def _reload_kglobalaccel() -> None:
    q = shutil.which("qdbus6") or shutil.which("qdbus")
    if not q:
        return
    subprocess.call([q, "org.kde.kglobalaccel", "/kglobalaccel",
                     "org.kde.KGlobalAccel.reloadConfig"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def cmd_uninstall(a: argparse.Namespace) -> int:
    mf = _manifest_file()
    if not mf.exists():
        die(f"nothing to uninstall ({mf} missing)")
    entries = [l.split("\t") for l in mf.read_text().splitlines() if l.strip()]
    dirs: set[Path] = set()
    for e in entries:
        kind = e[0]
        if kind == "file":
            p = Path(e[1])
            if p == mf:
                continue
            print(f"remove {p}")
            if not a.dry_run:
                p.unlink(missing_ok=True)
                if p.suffix == ".py":  # bytecode written when the CLI imported it
                    for c in (p.parent / "__pycache__").glob(p.stem + ".*.pyc"):
                        c.unlink(missing_ok=True)
                    dirs.add(p.parent / "__pycache__")
            dirs.add(p.parent)
        elif kind == "config":
            p = Path(e[1])
            if p.exists() and (a.purge or _sha(p) == e[2]):
                print(f"remove {p}")
                if not a.dry_run:
                    p.unlink()
                dirs.add(p.parent)
            elif p.exists():
                print(f"keep {p} (modified; use --purge to remove)")
        elif kind == "kde-shortcut" and shutil.which("kwriteconfig6"):
            print(f"remove KDE global shortcut for {e[1]}")
            if not a.dry_run:
                subprocess.call(["kwriteconfig6", "--file", "kglobalshortcutsrc",
                                 "--group", "services", "--group", e[1],
                                 "--key", "_launch", "--delete"])
                _reload_kglobalaccel()
    if a.dry_run:
        return 0
    mf.unlink(missing_ok=True)
    dirs.add(mf.parent)
    # remove now-empty directories, but only inside refrakt-owned roots
    P = install_paths()
    owned = [P["lib"], P["share"], config_path().parent]
    cands = {d for d in dirs if any(d.is_relative_to(o) for o in owned)} | set(owned)
    for d in sorted(cands, key=lambda p: len(p.parts), reverse=True):
        try:
            d.rmdir()  # fails (kept) when not empty
        except OSError:
            pass
    print("uninstalled")
    return 0


# --------------------------------------------------------------------------
# bench-latency
# --------------------------------------------------------------------------

def cmd_bench(a: argparse.Namespace) -> int:
    script = None
    for p in (SOURCE_ROOT / "tests/latency/bench-latency.sh",
              install_paths()["share"] / "latency/bench-latency.sh"):
        if p.exists():
            script = p
            break
    if not script:
        die("bench-latency.sh not found")
    app = a.app
    if not app:
        cands = [install_paths()["lib"] / "refrakt-latency-app"]
        for b in build_dirs():
            cands += [b / "tests/latency/refrakt-latency-app"]
        app = next((str(c) for c in cands if c.exists()), None)
    if not app:
        die("refrakt-latency-app not found (build it or pass --app)")
    args = ["bash", str(script), "--app", app, "--frames", str(a.frames),
            "--out", a.out]
    if a.with_refrakt:
        args.append("--with-refrakt")
    return subprocess.call(args)


# --------------------------------------------------------------------------

def warn(msg: str) -> None:
    print(f"refrakt: {msg}", file=sys.stderr)


def die(msg: str) -> None:
    warn(msg)
    sys.exit(2)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="refrakt", description="refrakt post-processor")
    p.add_argument("--version", action="version", version=f"refrakt {VERSION}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a command inside nested gamescope with refrakt")
    r.add_argument("--no-gamescope", action="store_true",
                   help="run directly, layer in the game process (injector mode)")
    r.add_argument("--smooth-motion", action="store_true",
                   help="NVIDIA Smooth Motion for the game (NVPRESENT_ENABLE_SMOOTH_MOTION=1)")
    r.add_argument("--fps", type=int, metavar="N", help="fps limit override for this run (0 = off)")
    r.add_argument("--low-latency", choices=LOW_LATENCY_MODES)
    r.add_argument("--gl-backend", choices=GL_BACKENDS,
                   help="with --no-gamescope: OpenGL through Mesa Zink so the layer sees it "
                        "(default: games.ini gl_backend, else auto = verified games only; docs/zink.md)")
    rg = r.add_argument_group("Overlay mode (gamescope) only",
                              "ignored with --no-gamescope; AI depth / estimated motion: "
                              "[depth] enabled / [motion] enabled in refrakt.ini")
    rg.add_argument("--frame-lead-us", type=int, metavar="US",
                    help="gamescope frame lead for this run (patched gamescope; 0 = off, "
                         "default general.nested_vblank_lead_us)")
    rg.add_argument("--upscaler", choices=UPSCALE_CHOICES,
                    help="gamescope upscaling filter (default [upscale] filter, else the game's "
                         "hint, else auto = best measured quality within the GPU budget; "
                         "docs/upscale.md)")
    rg.add_argument("--render-scale", type=_render_scale_arg, metavar="S",
                    help="render the game at output / S (1 = native, 1.5, 2, or a percentage "
                         "like 67%%) and upscale it (default [upscale] render_scale)")
    rg.add_argument("--width", type=int, default=0)
    rg.add_argument("--height", type=int, default=0)
    rg.add_argument("--refresh", type=float, default=0)
    rg.add_argument("-g", "--gamescope-arg", action="append", metavar="ARGS",
                    help="extra gamescope arguments (repeatable, shell-split; "
                         "`-g --force-grab-cursor` works)")
    rg.add_argument("--no-gs-hook", action="store_true",
                    help="use the Vulkan layer (--backend sdl) even if the patched gamescope "
                         "has the composite hook")
    r.add_argument("--layer-path", help="directory with a development layer manifest")
    r.add_argument("--profile", metavar="ID",
                   help="per-game profile id (profiles/<ID>.ini); default: detected from the command")
    r.add_argument("--preset", metavar="NAME",
                   help="apply a preset (name or .ini path) to refrakt.ini before starting")
    _add_option_args(r)
    r.add_argument("-n", "--dry-run", action="store_true", help="print the command only")
    r.add_argument("cmd", nargs=argparse.REMAINDER)

    j = sub.add_parser("inject", help="run a command with the layer inside the game (injector mode); "
                                      "`inject check -- <cmd>` only checks the blocklist",
                       description="Injector mode: effects get the game's own depth buffer and, for Source "
                                   "games, engine motion (camera reprojection). AI depth ([depth] enabled) is "
                                   "only a labelled fallback while the game's depth is missing; engine motion "
                                   "options: [provider.motion] backend / engine_jitter in refrakt.ini.")
    j.add_argument("--smooth-motion", action="store_true",
                   help="NVIDIA Smooth Motion for the game (NVPRESENT_ENABLE_SMOOTH_MOTION=1)")
    j.add_argument("--fps", type=int, metavar="N", help="fps limit override for this run (0 = off)")
    j.add_argument("--low-latency", choices=LOW_LATENCY_MODES)
    j.add_argument("--gl-backend", choices=GL_BACKENDS,
                   help="OpenGL games: run on Mesa Zink (OpenGL on Vulkan) so the layer sees them "
                        "(default: games.ini gl_backend, else auto = verified games only; docs/zink.md)")
    j.add_argument("--record", metavar="DIR",
                   help="training-data recorder: colour + engine depth every few seconds into DIR")
    j.add_argument("--record-every", type=float, metavar="S",
                   help="seconds between captures (default 2; 0 = every frame, in bursts of consecutive frames)")
    j.add_argument("--record-mv", action="store_true",
                   help="also record the top motion-vector (velocity buffer) candidates raw")
    j.add_argument("--record-gbuffer", action="store_true",
                   help="also record the colour attachments of the geometry pass (G-buffer) raw")
    j.add_argument("--record-trigger", metavar="FILE",
                   help="record only while FILE exists and does not start with '0' (clips)")
    j.add_argument("--layer-path", help="directory with a development layer manifest")
    j.add_argument("--preset", metavar="NAME",
                   help="apply a preset (name or .ini path) to refrakt.ini before starting")
    _add_option_args(j)
    j.add_argument("-n", "--dry-run", action="store_true", help="print the command only")
    j.add_argument("cmd", nargs=argparse.REMAINDER)

    pr = sub.add_parser("preset", help="list/show/apply presets (same files as refrakt-panel); "
                                       "save the current look (built-in names are refused, your "
                                       "own presets are replaced); import ReShade presets")
    pr.add_argument("action", nargs="?", default="list", metavar="ACTION",
                    help="list | show | apply | save | import (a preset name alone = apply NAME)")
    pr.add_argument("name", nargs="?", help="preset name, or the ReShade preset .ini for import")
    pr.add_argument("--reshade-ini", metavar="FILE",
                    help="import: the game's ReShade.ini (EffectSearchPaths, TextureSearchPaths, "
                         "global defines); default: one next to the preset")
    pr.add_argument("--name", dest="as_name", metavar="NAME",
                    help="import: name of the refrakt preset (default: the file name)")
    pr.add_argument("--apply", action="store_true", help="import: apply the preset afterwards")
    _add_option_args(pr)
    pr.add_argument("-n", "--dry-run", action="store_true")
    pr.add_argument("--json", action="store_true",
                    help="list: JSON rows {name, available, missing, path}")
    pr.add_argument("--all", action="store_true",
                    help="list: also presets hidden because an effect they use is not installed "
                         "(a from-author pack not fetched, a curated entry that failed its compile "
                         "check, a built-in this build lacks)")

    sub.add_parser("on", help="enable processing (config)")
    sub.add_parser("off", help="disable processing (config)")
    s = sub.add_parser("status", help="show live stats and what this GPU supports")
    s.add_argument("--json", action="store_true", help="stats.json plus \"capabilities\" (refrakt gpu --json)")
    g = sub.add_parser("gpu", help="what this machine supports: AI depth (CUDA/TensorRT or Vulkan) and the "
                                   "NVIDIA-only features (DLSS, low-latency sleep, Smooth Motion, Frame Warp)")
    g.add_argument("--json", action="store_true")
    g.add_argument("--measure", action="store_true",
                   help="time refraktd's Vulkan backend on this GPU (a few seconds; cached)")

    c = sub.add_parser("config", help="get/set/edit the config")
    c.add_argument("action", choices=("get", "set", "edit", "path"))
    c.add_argument("key", nargs="?")
    c.add_argument("value", nargs="?")

    e = sub.add_parser("effects", help="list effects")
    e.add_argument("action", choices=("list",), nargs="?", default="list")
    e.add_argument("--names", action="store_true", help="names only")

    o = sub.add_parser("order", help="set/show chain order")
    o.add_argument("mode", choices=("auto", "manual", "show"), nargs="?", default="show")
    o.add_argument("--write", action="store_true",
                   help="with auto: also rewrite general.chain in resolved order")

    i = sub.add_parser("install", help="user-local install")
    i.add_argument("--build-dir")
    i.add_argument("--no-shortcut", action="store_true", help="skip KDE Home shortcut")
    i.add_argument("--no-shaders", action="store_true",
                   help="skip fetching upstream shaders (CRCGI); `refrakt shaders update` later")
    i.add_argument("-n", "--dry-run", action="store_true")
    u = sub.add_parser("uninstall", help="remove what install installed")
    u.add_argument("--purge", action="store_true", help="also remove a modified config")
    u.add_argument("-n", "--dry-run", action="store_true")

    b = sub.add_parser("bench-latency", help="direct vs nested gamescope latency (headless)")
    b.add_argument("--app")
    b.add_argument("--frames", type=int, default=600)
    b.add_argument("--out", default=str(Path.cwd() / "refrakt-latency"))
    b.add_argument("--with-refrakt", action="store_true",
                   help="also measure nested gamescope with the refrakt layer")
    sh = sub.add_parser("shaders", help="upstream shader sources (CRCGI, ...): fetch the latest, "
                                         "pinned fallback, status")
    sh.add_argument("action", choices=("update", "status", "list"), nargs="?", default="status")
    sh.add_argument("names", nargs="*", help="sources (default: the install-time ones + installed ones)")
    sh.add_argument("--force", action="store_true", help="re-download even if up to date")
    sh.add_argument("--quiet", action="store_true", help="no output unless something fails (background use)")
    sh.add_argument("--accept-licence", action="store_true",
                    help="fetch a from-author pack (opt-in, personal use): you have read its licence notice")
    sh.add_argument("--json", action="store_true", help="list: curated + from-author packs as JSON (panel)")
    dm = sub.add_parser("depth-model", help="which depth model refraktd runs (Overlay mode; in Inject "
                                            "mode only the fallback while the game's depth is missing): "
                                            + ", ".join(DEPTH_MODELS))
    dm.add_argument("choice", nargs="?", choices=tuple(DEPTH_MODELS), help="omit to show the current one")
    dm.add_argument("--json", action="store_true")
    dm.add_argument("--no-restart", action="store_true", help="only write the setting")
    _fx_module().add_parser(sub)
    _games_module().add_parser(sub)
    _gamescope_module().add_parser(sub)
    _framewarp_module().add_parser(sub)
    _nvfiles_module().add_parser(sub)
    _ngx_module().add_parser(sub)
    _setup_module().add_parser(sub)
    return p


def _gamescope_module():
    """tools/gamescope-softfork/softfork.py (source tree) or
    <prefix>/lib/refrakt/python/refrakt_gamescope.py (installed)."""
    import importlib.util
    for f in (SOURCE_ROOT / "tools/gamescope-softfork/softfork.py",
              SCRIPT_PATH.parent.parent / "lib/refrakt/python/refrakt_gamescope.py"):
        if f.exists():
            spec = importlib.util.spec_from_file_location("refrakt_gamescope", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("refrakt: gamescope soft-fork module not found")


def _games_module():
    """cli/refrakt_games.py (games / play / dlss5), found like refrakt_fx."""
    _fx_module()  # puts the module dir on sys.path
    import refrakt_games  # noqa: E402
    return refrakt_games.bind(sys.modules[__name__])


def _framewarp_module():
    """cli/refrakt_framewarp.py (Reflex 2 Frame Warp install/remove/status), found like refrakt_fx."""
    _fx_module()  # puts the module dir on sys.path
    import refrakt_framewarp  # noqa: E402
    return refrakt_framewarp.bind(sys.modules[__name__])


def _nvfiles_module():
    """cli/refrakt_nvfiles.py (NVIDIA runtime files: scan/get/status), found like refrakt_fx."""
    _fx_module()  # puts the module dir on sys.path
    import refrakt_nvfiles  # noqa: E402
    return refrakt_nvfiles.bind(sys.modules[__name__])


def _ngx_module():
    """cli/refrakt_ngx.py (refrakt-ngx-helper launcher: setup/start/stop/status/exec)."""
    _fx_module()  # puts the module dir on sys.path
    import refrakt_ngx  # noqa: E402
    return refrakt_ngx.bind(sys.modules[__name__])


def _setup_module():
    """cli/refrakt_setup.py (`refrakt setup`: the installer's questions)."""
    _fx_module()  # puts the module dir on sys.path
    import refrakt_setup  # noqa: E402
    return refrakt_setup.bind(sys.modules[__name__])


def _fx_module():
    """cli/refrakt_fx.py: next to this script (source tree) or in
    <prefix>/lib/refrakt/python (installed)."""
    for d in (SCRIPT_PATH.parent, SCRIPT_PATH.parent.parent / "lib/refrakt/python",
              SCRIPT_PATH.parent.parent / "lib64/refrakt/python"):
        if (d / "refrakt_fx.py").exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import refrakt_fx  # noqa: E402
    return refrakt_fx


def main(argv: list[str] | None = None) -> int:
    a = make_parser().parse_args(normalize_run_argv(sys.argv[1:] if argv is None else list(argv)))
    c = a.command
    if c == "run":
        return cmd_run(a)
    if c == "inject":
        return cmd_inject(a)
    if c in ("on", "off"):
        return cmd_onoff(c == "on")
    if c == "fx":
        return _fx_module().main(a, sys.modules[__name__])
    if c in ("games", "play", "dlss5"):
        return _games_module().main(a, sys.modules[__name__])
    if c == "gamescope":
        return _gamescope_module().main(a)
    if c == "framewarp":
        return _framewarp_module().run(a)
    if c == "nvidia-files":
        return _nvfiles_module().run(a)
    if c == "ngx-helper":
        return _ngx_module().run(a)
    if c == "setup":
        return _setup_module().run(a)
    if c == "shaders":
        return cmd_shaders(a)
    if c == "depth-model":
        return cmd_depth_model(a)
    return {"status": cmd_status, "gpu": cmd_gpu, "config": cmd_config, "effects": cmd_effects,
            "order": cmd_order, "install": cmd_install, "uninstall": cmd_uninstall,
            "bench-latency": cmd_bench, "preset": cmd_preset}[c](a)


if __name__ == "__main__":
    sys.exit(main())

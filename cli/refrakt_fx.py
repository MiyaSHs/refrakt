# SPDX-License-Identifier: MIT-0
"""`refrakt fx ...`: ReShade .fx helpers for the refrakt CLI (stdlib only).

  refrakt fx list                 techniques found under the shader root
  refrakt fx import preset.ini    ReShade preset -> refrakt.ini chain + params + [fx] defines
  refrakt fx fetch [NAME...]      download permissively licensed shader repos
  refrakt fx sources              list the known shader repos and their licences

Pure functions (parse_reshade_preset, preset_to_ini, find_techniques, ...) are
unit tested in cli/tests/test_refrakt_fx.py.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

USER_AGENT = "refrakt-fx-fetch"


# --------------------------------------------------------------------------
# paths / scanning
# --------------------------------------------------------------------------

def shader_root() -> Path:
    v = os.environ.get("REFRAKT_SHADER_DIR")
    if v:
        return Path(v)
    x = os.environ.get("XDG_DATA_HOME")
    base = Path(x) if x else Path.home() / ".local/share"
    return base / "refrakt" / "shaders"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    # String contents (tooltips mentioning "technique ...") and preprocessor
    # directives (a technique inside a #define) are not technique declarations.
    src = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', src)
    return re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", "", src, flags=re.M)


_TECH_RE = re.compile(r"(?<![A-Za-z0-9_])technique\s+([A-Za-z_][A-Za-z0-9_]*)")


def find_techniques(src: str) -> list[str]:
    out: list[str] = []
    for m in _TECH_RE.finditer(strip_comments(src)):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out


_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', re.M)


def find_techniques_via_includes(src: str, directory: Path) -> list[str]:
    """A file without a lexical technique may declare it in an included header
    under a macro name it #defines (prod80's LUT packs). Mirrors
    refrakt::fx::findTechniqueNamesViaIncludes()."""
    defs = dict(_DEFINE_RE.findall(src))
    out: list[str] = []
    for inc in _INCLUDE_RE.findall(src):
        try:
            hdr = (directory / inc).read_text(errors="replace")
        except OSError:
            continue
        for n in find_techniques(hdr):
            for _ in range(4):
                if n not in defs:
                    break
                n = defs[n]
            if n not in defs and f"#define {n}" not in hdr and n not in out:
                out.append(n)
    return out


def _fx_files(root: Path, recursive: bool):
    if recursive:
        for dirpath, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for n in files:
                if n.lower().endswith(".fx"):
                    yield Path(dirpath) / n
    else:
        for f in root.iterdir():
            if f.name.lower().endswith(".fx"):
                yield f


def scan_fx(root: Path, recursive: bool = True) -> dict[str, list[str]]:
    """{relative .fx path ('/' separated): [technique, ...]} sorted by path.
    Symlinked folders are followed and keep their link name (like the layer)."""
    out: dict[str, list[str]] = {}
    if not root.is_dir():
        return out
    for f in sorted(_fx_files(root, recursive)):
        if not f.is_file():
            continue
        try:
            src = f.read_text(errors="replace")
        except OSError:
            continue
        out[f.relative_to(root).as_posix()] = find_techniques(src) or find_techniques_via_includes(src, f.parent)
    return dict(sorted(out.items()))


def effect_name(rel: str, tech: str) -> str:
    """Chain entry name; spaces, ',' and '%' in the path are %-encoded like
    refrakt::fx::TechniqueRef::effectName() (chain lists split on them)."""
    rel = rel.replace("%", "%25").replace(" ", "%20").replace(",", "%2C")
    return f"fx:{rel}:{tech}"


# --------------------------------------------------------------------------
# shader roots (same order and rules as fx/src/register.cpp)
# --------------------------------------------------------------------------

def bundled_root() -> Path | None:
    """Permissive shaders shipped with refrakt (effects/third_party, installed
    to <datadir>/refrakt/fx-bundled). Mirrors refrakt::fx::bundledShaderRoot()."""
    v = os.environ.get("REFRAKT_FX_BUNDLED_DIR")
    if v:
        return Path(v)
    x = os.environ.get("XDG_DATA_HOME")
    cands = [(Path(x) if x else Path.home() / ".local/share") / "refrakt/fx-bundled",
             Path("/usr/local/share/refrakt/fx-bundled"), Path("/usr/share/refrakt/fx-bundled"),
             Path(__file__).resolve().parent.parent / "effects/third_party"]
    for c in cands:
        if c.is_dir():
            return c
    return None


def parse_search_paths(v: str | None, base: Path | None = None) -> list[tuple[Path, bool]]:
    """ReShade-style comma list -> [(dir, recursive)]. A trailing '\\**' or
    '/**' means recursive; '\\' separators and '~' are accepted; relative
    paths are resolved against `base`. Proton 'Z:\\' drive paths map to '/'.
    Mirrors refrakt::fx::parseSearchPaths() (plus the drive mapping)."""
    out: list[tuple[Path, bool]] = []
    for item in (v or "").split(","):
        item = item.strip().strip('"').strip("'").replace("\\", "/")
        if not item:
            continue
        rec = item.endswith("**")
        if rec:
            item = item[:-2]
        item = item.rstrip("/") or "."
        m = re.match(r"^([A-Za-z]):(/.*)?$", item)
        if m:
            if m.group(1).upper() != "Z":
                continue  # another Windows drive: not reachable from Linux
            item = m.group(2) or "/"
        p = Path(os.path.expanduser(item))
        if not p.is_absolute() and base is not None:
            p = base / p
        p = Path(os.path.normpath(p))
        if (p, rec) not in out:
            out.append((p, rec))
    return out


def format_search_paths(paths: list[tuple[Path, bool]]) -> str:
    return ", ".join(f"{p}/**" if rec else str(p) for p, rec in paths)


def fx_roots(cfg: dict[str, dict[str, str]] | None = None) -> list[tuple[Path, bool]]:
    """Shader roots in registration order: user root, bundled, [fx] shader_dir,
    [fx] search_paths."""
    roots: list[tuple[Path, bool]] = [(shader_root(), True)]
    b = bundled_root()
    if b:
        roots.append((b, True))
    fx = (cfg or {}).get("fx", {})
    if fx.get("shader_dir"):
        roots.append((Path(os.path.expanduser(fx["shader_dir"])), True))
    for r in parse_search_paths(fx.get("search_paths")):
        if r not in roots:
            roots.append(r)
    return roots


def scan_roots(roots: list[tuple[Path, bool]]) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Merged {rel: techniques} over several roots (first root wins, like the
    layer's registry) and {rel: index of its root}."""
    index: dict[str, list[str]] = {}
    origin: dict[str, int] = {}
    for i, (r, rec) in enumerate(roots):
        for rel, techs in scan_fx(r, recursive=rec).items():
            if rel not in index:
                index[rel] = techs
                origin[rel] = i
    return index, origin


# Where a missing effect file most likely comes from. (pattern, source, how).
# "fetch" sources are offered by `refrakt fx fetch`; "byo" ones have no
# redistributable licence: point [fx] search_paths (or --reshade-ini) at your
# own copy.
_SLIM = "crosire/reshade-shaders (slim branch)"
REPO_HINTS: list[tuple[str, str, str]] = [
    (r"^qUINT_.*|^MXAO\.fx$|^ADOF\.fx$", "qUINT (martymcmodding/qUINT)", "byo"),
    (r"^MartysMods_.*|^METEOR_.*|^iMMERSE.*", "iMMERSE / METEOR (martymcmodding)", "byo"),
    (r"^PD80_.*", "prod80", "fetch"),
    (r"^AcerolaFX_.*", "acerola", "fetch"),
    (r"^vort_.*", "vort", "fetch"),
    (r"^smolbbsoop_.*", "smolbbsoop", "fetch"),
    (r"^(CRCGI.*|CTAO)\.fx$", "crcgi (`refrakt shaders update`)", "byo"),
    (r"^(ASCII|Border|CAS|CRT|Cartoon|ChromaticAberration|ColorMatrix|Compare|Curves|DPX|FXAA|FakeHDR|"
     r"FilmGrain|Layer|Levels|LiftGammaGain|LumaSharpen|Monochrome|Nostalgia|SMAA|Sepia|Splitscreen|"
     r"Technicolor2?|Tonemap|Vibrance|Vignette)\.fx$", "sweetfx", "fetch"),
    (r"^(Deband|UIMask)\.fx$", "reshade-core", "fetch"),
    (r"^(DisplayDepth|LUT|Daltonize)\.fx$", _SLIM, "byo"),
    (r"^(AdaptiveSharpen|Colourfulness|MagicBloom)\.fx$", "reshade-legacy", "fetch"),
    (r"^(AmbientLight|FakeMotionBlur|Bloom|DOF|Denoise|FilmGrain2|FilmicPass|FineSharp|GaussianBlur|Glitch|HQ4X|HSLShift|"
     r"HighPassSharpen|LevelsPlus|LightDoF|NightVision|ReflectiveBumpMapping)\.fx$",
     "crosire/reshade-shaders (legacy branch)", "byo"),
    (r"^(BloomingHDR|Clarity|Depth_Cues|DLAA_Plus|Flair|GloomAO|NFAA|RadiantGI|Smart_Sharp|Temporal_AA|"
     r"Trails|Limbo_Mod|SnowScape)\.fx$", "AstrayFX (BlueSkyDefender/AstrayFX)", "byo"),
    (r"^(NeoBloom|MagicHDR|ArcaneBloom|AdaptiveTonemapper|ArtisticVignette|AspectRatioSuite|FocalDOF|"
     r"GrainSpread|HexLensFlare|UnrealLens|Unsharp|SCurve|MultiFX|LiquidLens|FlexibleCA)\.fx$",
     "fxshaders", "fetch"),
    (r"^Glamayre_Fast_Effects\.fx$|^rj_sharpen\.fx$|^warpsharp\.fx$|^fastBlur\.fx$", "glamarye", "fetch"),
    (r"^(NGLighting|NiceGuy_Lamps|Rim|Scatter|SlowSharp|FastSharp|HoleFiller|VolumetricFog|DynamicRaindrops)\.fx$",
     "niceguy", "fetch"),
    (r"^(Uncharted2|ACESBakingLab|ACESNarkowicz|HaarmPieterDuikerSimple|Hejl2015|HejlALU|Reinhard)\.fx$",
     "filmic", "fetch"),
    (r"^(Comic|ColorIsolation|ColorfulPoster|MultiTonePoster|RemoveTint|RetroTint|MeshEdges)\.fx$", "daodan", "fetch"),
    (r"^(CanvasFog|CanvasMask|ColorMask|Flip|FreezeShot|MagnifyingGlass|StageDepthPlus|AspectRatioMultiGrid)\.fx$",
     "corgifx", "fetch"),
    (r"^(Bessel_Bloom|BilateralComic|CMAA_2|ContrastStretch|DeepFry|Dehaze|Oilify|ReVeil|SharpContrast|"
     r"LocalContrastCS|UIMaskCreator)\.fx$", "insane", "fetch"),
    (r"^(?-i:c[A-Z])[A-Za-z]+\.fx$|^k(Contour|Datamosh|Mirror)\.fx$", "cshade", "fetch"),
]


def repo_hint(fx_file: str) -> str:
    base = fx_file.replace("\\", "/").rsplit("/", 1)[-1]
    for pat, src, how in REPO_HINTS:
        if re.match(pat, base, flags=re.I):
            if how == "fetch":
                return f"from {src}: `refrakt fx fetch {src}`"
            return f"from {src} (bring your own: add its Shaders folder to [fx] search_paths, or import with --reshade-ini)"
    return "unknown repository (add its folder to [fx] search_paths)"


# --------------------------------------------------------------------------
# ReShade preset / ReShade.ini import
# --------------------------------------------------------------------------

def parse_reshade_preset(text: str) -> dict:
    """Returns {"globals": {key: value}, "sections": {file.fx: {key: value}}}.
    ReShade presets are plain `key=value` ini files; keys before any section
    are global (Techniques, TechniqueSorting, PreprocessorDefinitions, ...).
    Section names keep their case; keys are case-sensitive like ReShade's."""
    glob: dict[str, str] = {}
    secs: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line or line[0] in ";#":
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = secs.setdefault(line[1:-1].strip(), {})
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        (glob if cur is None else cur)[k.strip()] = v.strip()
    return {"globals": glob, "sections": secs}


def parse_reshade_ini(text: str, base: Path) -> dict:
    """ReShade.ini -> {"effect_paths": [(dir, recursive)], "texture_paths": [...],
    "defines": [...], "preset": path or None, "warnings": [...]}. Paths are
    relative to `base` (the directory of ReShade.ini, i.e. the game's)."""
    ini = parse_reshade_preset(text)
    gen: dict[str, str] = {}
    for sec, kv in ini["sections"].items():
        if sec.upper() == "GENERAL":
            gen.update(kv)
    warns: list[str] = []

    def paths(key: str) -> list[tuple[Path, bool]]:
        raw = gen.get(key, "")
        out = parse_search_paths(raw, base)
        dropped = [p for p in raw.split(",") if re.match(r"^\s*[A-Ya-y]:", p)]
        for d in dropped:
            warns.append(f"ReShade.ini {key}: {d.strip()} is a Windows drive path; skipped")
        for p, _ in out:
            if not p.is_dir():
                warns.append(f"ReShade.ini {key}: {p} does not exist")
        return [x for x in out if x[0].is_dir()]

    preset = gen.get("PresetPath")
    pp = parse_search_paths(preset, base) if preset else []
    return {"effect_paths": paths("EffectSearchPaths"), "texture_paths": paths("TextureSearchPaths"),
            "defines": split_preset_list(gen.get("PreprocessorDefinitions")),
            "preset": pp[0][0] if pp else None, "warnings": warns}


def split_preset_list(v: str | None) -> list[str]:
    """Comma list; commas inside parentheses are kept (macro values)."""
    if not v:
        return []
    out, depth, cur = [], 0, ""
    for ch in v:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
        if ch == "," and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _num(v: str) -> str | None:
    v = v.strip()
    if v.lower() in ("true", "false"):
        return "1" if v.lower() == "true" else "0"
    try:
        f = float(v)
    except ValueError:
        return None
    return repr(f) if not f.is_integer() or "." in v or "e" in v.lower() else str(int(f))


def _fx_name_key(name: str) -> str:
    return name.replace("\\", "/").lower()


def resolve_fx_file(name: str, fx_index: dict[str, list[str]],
                    origin: dict[str, int] | None = None,
                    prefer: set[int] | None = None) -> tuple[str | None, list[str]]:
    """Map a preset file name ('SMAA.fx', 'Sub\\SMAA.fx') to a relative path
    under the shader roots: exact path, then a case-insensitive match of the
    trailing path components. Several matches: files from the `prefer` roots
    (the ReShade.ini search paths) first, then the shallowest path.
    Returns (relpath or None, warnings)."""
    warns: list[str] = []
    name = name.replace("\\", "/").lstrip("./")
    if name in fx_index:
        return name, warns
    want = _fx_name_key(name).split("/")
    cands = [r for r in fx_index if _fx_name_key(r).split("/")[-len(want):] == want]
    if not cands and len(want) > 1:  # 'Shaders/X.fx' written relative to another root
        cands = [r for r in fx_index if _fx_name_key(r).rsplit("/", 1)[-1] == want[-1]]
    if not cands:
        return None, warns
    if len(cands) > 1:
        pref = prefer or set()
        cands.sort(key=lambda r: (0 if origin and origin.get(r) in pref else 1, r.count("/"), r))
        warns.append(f"{name}: several matches, using {cands[0]} (others: {', '.join(cands[1:])})")
    return cands[0], warns


def ordered_techniques(g: dict[str, str]) -> list[str]:
    """Enabled techniques in chain order: ReShade runs them in TechniqueSorting
    order, filtered by Techniques; enabled ones missing from the sorting list
    follow in Techniques order. Entries are 'Name@File.fx' or (old presets)
    'Name'."""
    techs = split_preset_list(g.get("Techniques"))
    full = {t for t in techs if "@" in t}
    names_only = {t for t in techs if "@" not in t}
    out: list[str] = []
    for s in split_preset_list(g.get("TechniqueSorting")):
        pick = s if s in full else s.split("@", 1)[0] if s.split("@", 1)[0] in names_only else None
        if pick and pick not in out:
            out.append(pick)
    return out + [t for t in techs if t not in out]


def preset_to_ini(preset: dict, fx_index: dict[str, list[str]], *,
                  origin: dict[str, int] | None = None, prefer: set[int] | None = None) -> dict:
    """Plan for refrakt.ini / a refrakt preset:
    {"chain": [...], "params": {section: {k: v}}, "defines": "A=1, B=2" or "",
     "file_defines": {file.fx: "A=1"}, "warnings": [...],
     "missing": [(file, technique, hint)], "notes": [...]}"""
    g = preset["globals"]
    warns: list[str] = []
    notes: list[str] = []
    missing: list[tuple[str, str, str]] = []
    chain: list[str] = []
    file_of: dict[str, list[str]] = {}  # rel -> chain entries from that file
    dup: list[str] = []
    for t in ordered_techniques(g):
        if "@" in t:
            tech, f = t.split("@", 1)
            if "+" in f:  # ReShade 6 effect duplicate ("File.fx+Name"): one instance per chain entry here
                f, inst = f.split("+", 1)
                dup.append(f"{tech}@{f}+{inst}")
            rel, w = resolve_fx_file(f, fx_index, origin, prefer)
            warns += w
            if rel is None:
                missing.append((f, tech, repo_hint(f)))
                continue
        else:  # old presets: technique name only
            tech = t
            hits = [r for r, ts in fx_index.items() if tech in ts]
            if not hits:
                missing.append(("?", tech, "no effect file under the shader roots defines it"))
                continue
            pref = prefer or set()
            rel = sorted(hits, key=lambda r: (0 if origin and origin.get(r) in pref else 1, r.count("/"), r))[0]
        if fx_index.get(rel) is not None and tech not in fx_index[rel]:
            missing.append((rel, tech, f"the file has no technique {tech} (different version of the shader?)"))
            continue
        name = effect_name(rel, tech)
        if name not in chain:
            chain.append(name)
            file_of.setdefault(rel, []).append(name)

    if dup:
        notes.append(f"effect duplicate(s) {', '.join(dup)}: refrakt runs one instance per technique; "
                     "the duplicate's parameters are ignored")
    if not split_preset_list(g.get("Techniques")) and split_preset_list(g.get("TechniqueSorting")):
        notes.append("the preset enables no technique (Techniques= is empty; only TechniqueSorting is set)")
    toggles = [k for k in g if k.startswith("Key") and k != "KeyCodes"]
    if toggles:
        notes.append(f"{len(toggles)} technique toggle key(s) ignored (refrakt has no per-technique hotkeys)")

    defines = split_preset_list(g.get("PreprocessorDefinitions"))
    file_defines: dict[str, str] = {}
    params: dict[str, dict[str, str]] = {}
    skipped_strings = 0
    for sec, kv in preset["sections"].items():
        if "+" in sec.rsplit(".fx", 1)[-1] or ".fx+" in sec:
            continue  # parameters of an effect duplicate (see above)
        rel, _ = resolve_fx_file(sec, fx_index, origin, prefer)
        entries = file_of.get(rel) if rel else None
        if kv.get("PreprocessorDefinitions"):
            # ReShade 5+: per-effect definitions in the effect's section.
            file_defines[rel or sec.replace("\\", "/")] = ", ".join(split_preset_list(kv["PreprocessorDefinitions"]))
        if not entries:
            continue  # parameters of an effect that is not enabled
        vals: dict[str, str] = {}
        for k, v in kv.items():
            if k == "PreprocessorDefinitions":
                continue
            nums = [_num(p) for p in v.split(",")]
            if any(n is None for n in nums):
                skipped_strings += 1
                continue  # strings (text overlays, file names) have no refrakt parameter
            if len(nums) == 1:
                vals[k] = nums[0]  # type: ignore[assignment]
            else:
                for i, n in enumerate(nums[:4]):
                    vals[f"{k}.{'xyzw'[i]}"] = n  # type: ignore[assignment]
        for e in entries:
            params["effect." + e] = dict(vals)
    if skipped_strings:
        notes.append(f"{skipped_strings} string value(s) ignored (only numbers, vectors and bools are parameters)")
    return {"chain": chain, "params": params, "defines": ", ".join(defines), "file_defines": file_defines,
            "warnings": warns, "missing": missing, "notes": notes}


def apply_plan(text: str, plan: dict, ini_set, ini_parse, *, append: bool = False) -> str:
    chain = plan["chain"]
    if append:
        old = [x.strip() for x in (ini_parse(text).get("general", {}).get("chain") or "").split(",") if x.strip()]
        chain = old + [c for c in chain if c not in old]
    text = ini_set(text, "general", "chain", ", ".join(chain))
    text = ini_set(text, "general", "order", "manual")  # ReShade order is explicit
    if plan["defines"]:
        text = ini_set(text, "fx", "defines", plan["defines"])
    for f, d in plan.get("file_defines", {}).items():
        text = ini_set(text, "fx", f"defines.{f}", d)
    for key in ("search_paths", "texture_paths"):
        if plan.get(key):
            text = ini_set(text, "fx", key, plan[key])
    for sec, kv in plan["params"].items():
        for k, v in kv.items():
            text = ini_set(text, sec, k, v)
    return text


def preset_text(plan: dict, title: str, source: str) -> str:
    """A refrakt preset file (data/presets format) for an imported ReShade
    preset: [general] chain + order, [fx] defines / search paths, one
    [effect.<chain entry>] section per technique."""
    # REUSE-IgnoreStart
    lines = ["; SPDX-License-Identifier: MIT-0",
    # REUSE-IgnoreEnd
             f"; refrakt preset \"{title}\": imported from the ReShade preset {source}",
             "; by `refrakt preset import`.", "[general]", "order = manual",
             f"chain = {', '.join(plan['chain'])}"]
    fx: list[str] = []
    if plan["defines"]:
        fx.append(f"defines = {plan['defines']}")
    for f, d in plan.get("file_defines", {}).items():
        fx.append(f"defines.{f} = {d}")
    for key in ("search_paths", "texture_paths"):
        if plan.get(key):
            fx.append(f"{key} = {plan[key]}")
    if fx:
        lines += ["", "[fx]"] + fx
    for sec, kv in plan["params"].items():
        lines += ["", f"[{sec}]"] + [f"{k} = {v}" for k, v in kv.items()]
    return "\n".join(lines) + "\n"


def import_reshade(preset_path: Path, reshade_ini: Path | None, cfg: dict[str, dict[str, str]]) -> dict:
    """Whole import: preset + optional ReShade.ini (auto-detected next to the
    preset) against the configured shader roots plus the ReShade.ini search
    paths. Returns the plan with "search_paths"/"texture_paths" set when the
    ReShade.ini added roots, and "reshade_ini" (path used or None)."""
    preset = parse_reshade_preset(preset_path.read_text(errors="replace"))
    if reshade_ini is None:
        for cand in ("ReShade.ini", "reshade.ini", "dxgi.ini", "d3d11.ini", "opengl32.ini"):
            if (preset_path.parent / cand).is_file():
                reshade_ini = preset_path.parent / cand
                break
    rs = None
    if reshade_ini is not None:
        rs = parse_reshade_ini(reshade_ini.read_text(errors="replace"), reshade_ini.parent)
    roots = fx_roots(cfg)
    extra = [r for r in (rs["effect_paths"] if rs else []) if r not in roots]
    prefer = set(range(len(roots), len(roots) + len(extra)))
    index, origin = scan_roots(roots + extra)
    plan = preset_to_ini(preset, index, origin=origin, prefer=prefer)
    plan["reshade_ini"] = reshade_ini
    if rs:
        plan["warnings"] = rs["warnings"] + plan["warnings"]
        defs = split_preset_list(plan["defines"])
        plan["defines"] = ", ".join(rs["defines"] + [d for d in defs if d not in rs["defines"]])
        old = parse_search_paths(cfg.get("fx", {}).get("search_paths"))
        if extra:
            plan["search_paths"] = format_search_paths(old + [e for e in extra if e not in old])
        oldt = parse_search_paths(cfg.get("fx", {}).get("texture_paths"))
        newt = [t for t in rs["texture_paths"] if t not in oldt]
        if newt:
            plan["texture_paths"] = format_search_paths(oldt + newt)
    return plan


def report_import(plan: dict, warn) -> None:
    for w in plan["warnings"]:
        warn(w)
    for f, tech, hint in plan["missing"]:
        warn(f"missing: {tech}@{f}: {hint}")
    for n in plan["notes"]:
        warn(n)


# --------------------------------------------------------------------------
# shader repo download
# --------------------------------------------------------------------------

# Only repos with a permissive OSS licence (checked 2026-12-08 via the GitHub
# API, re-checked at fetch time). Repos without a licence (e.g. qUINT, the
# crosire/reshade-shaders slim branch as a whole) or with GPL/NC terms are
# deliberately not listed. From crosire/reshade-shaders only files with an
# explicit licence header are taken.
SOURCES: dict[str, dict] = {
    "reshade-core": { "author": "crosire and contributors (per file)","repo": "crosire/reshade-shaders", "branch": "slim", "licence": None,
                     "files": {"Shaders/ReShade.fxh": "CC0-1.0", "Shaders/Deband.fx": "MIT",
                               "Shaders/UIMask.fx": "MIT"},
                     "about": "ReShade.fxh (CC0) + Deband, UIMask (MIT) from the official set"},
    # The legacy branch mixes licences per file; only files whose header carries
    # a permissive licence text are taken (checked 2026-12-09). AmbientLight.fx and
    # FakeMotionBlur.fx (Ganossa) are not: copying needs the author's permission.
    "reshade-legacy": { "author": "various (per file)","repo": "crosire/reshade-shaders", "branch": "legacy", "licence": None,
                       "files": {"Shaders/AdaptiveSharpen.fx": "BSD-2-Clause",
                                 "Shaders/Colourfulness.fx": "BSD-2-Clause",
                                 "Shaders/MagicBloom.fx": "MIT"},
                       "about": "permissive files from the legacy set (AdaptiveSharpen, MagicBloom, ...)"},
    "vort": { "author": "vortigern11","repo": "vortigern11/vort_Shaders", "branch": "main", "licence": "MIT",
             "about": "vort_Shaders: TAA-friendly sharpen, AO, motion blur, ..."},
    "prod80": { "author": "prod80","repo": "prod80/prod80-ReShade-Repository", "branch": "master", "licence": "MIT",
               "about": "prod80 colour grading suite"},
    "sweetfx": { "author": "CeeJayDK","repo": "CeeJayDK/SweetFX", "branch": "master", "licence": "MIT",
                "about": "SweetFX classics (LumaSharpen, Vibrance, Curves, ...)"},
    "fxshaders": { "author": "luluco250","repo": "luluco250/FXShaders", "branch": "master", "licence": "MIT",
                  "about": "luluco250 FXShaders (NeoBloom, MagicHDR, ...)"},
    "acerola": { "author": "Garrett Gunnell (Acerola)","repo": "GarrettGunnell/AcerolaFX", "branch": "main", "licence": "MIT",
                "about": "AcerolaFX"},
    "cshade": { "author": "papadanku","repo": "papadanku/CShade", "branch": "main", "licence": "BSD-3-Clause",
               "about": "CShade"},
    "daodan": { "author": "Daodan317081","repo": "Daodan317081/reshade-shaders", "branch": "master", "licence": "BSD-3-Clause",
               "about": "Daodan's shaders (Comic, ColorIsolation, ...)"},
    "niceguy": { "author": "mj-ehsan (NiceGuy)","repo": "mj-ehsan/NiceGuy-Shaders", "branch": "main", "licence": "CC0-1.0",
                "about": "NiceGuy shaders (NGLighting, ...)"},
    "insane": { "author": "LordOfLunacy","repo": "LordOfLunacy/Insane-Shaders", "branch": "master", "licence": "CC0-1.0",
               "about": "Insane-Shaders"},
    "corgifx": { "author": "originalnicodr","repo": "originalnicodr/CorgiFX", "branch": "master", "licence": "CC0-1.0",
                "about": "CorgiFX (photo mode helpers)"},
    "glamarye": { "author": "rj200","repo": "rj200/Glamarye_Fast_Effects_for_ReShade", "branch": "main", "licence": "MIT",
                 "about": "Glamarye Fast Effects (FXAA, sharpen, AO, GI in one pass)"},
    "filmic": { "author": "Zackin5","repo": "Zackin5/Filmic-Tonemapping-ReShade", "branch": "master", "licence": "MIT",
               "about": "Filmic tonemapping operators (Uncharted 2, ACES, ...)"},
    "smolbbsoop": { "author": "smolbbsoop","repo": "smolbbsoop/smolbbsoopshaders", "branch": "main", "licence": "MIT",
                   "about": "smolbbsoop shaders"},
}
DEFAULT_SET = ("reshade-core", "vort", "prod80", "sweetfx", "fxshaders")
PERMISSIVE = {"MIT", "MIT-0", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "Zlib", "CC0-1.0",
              "Unlicense", "ISC", "BSL-1.0"}


def _get(url: str, timeout: float = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def repo_licence(repo: str) -> str | None:
    """SPDX id GitHub reports for the repo, or None if unknown / API unavailable."""
    try:
        d = json.loads(_get(f"https://api.github.com/repos/{repo}", timeout=20))
    except (OSError, ValueError):
        return None
    return (d.get("license") or {}).get("spdx_id")


def safe_extract(data: bytes, dest: Path) -> int:
    """Extract a GitHub tarball into dest, dropping the top-level directory.
    Only regular files and directories; no links, no absolute or '..' paths."""
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            parts = Path(m.name).parts[1:]
            if not parts or any(p in ("..", "") for p in parts) or Path(m.name).is_absolute():
                continue
            out = dest.joinpath(*parts)
            if m.isdir():
                out.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                out.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    continue
                with open(out, "wb") as f:
                    shutil.copyfileobj(src, f)
                n += 1
    return n


def fetch_source(name: str, root: Path, *, dry_run: bool = False, log=print) -> bool:
    s = SOURCES[name]
    dest = root / name
    if s.get("licence"):
        lic = repo_licence(s["repo"])
        if lic is None:
            log(f"{name}: could not confirm the licence via the GitHub API; skipped (try again later)")
            return False
        if lic != s["licence"] or lic not in PERMISSIVE:
            log(f"{name}: licence is now {lic!r} (expected {s['licence']}); skipped")
            return False
    if dry_run:
        log(f"would fetch {s['repo']}@{s['branch']} -> {dest}")
        return True
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
    try:
        if "files" in s:
            for rel, lic in s["files"].items():
                data = _get(f"https://raw.githubusercontent.com/{s['repo']}/{s['branch']}/{rel}")
                if lic not in PERMISSIVE:
                    continue
                out = tmp / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            count = len(s["files"])
        else:
            data = _get(f"https://codeload.github.com/{s['repo']}/tar.gz/refs/heads/{s['branch']}", timeout=300)
            count = safe_extract(data, tmp)
        meta = {"repo": s["repo"], "branch": s["branch"],
                "licence": s.get("licence") or s.get("files"),
                "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (tmp / ".refrakt-source.json").write_text(json.dumps(meta, indent=2) + "\n")
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)
    except (OSError, tarfile.TarError) as e:
        log(f"{name}: download failed: {e}")
        shutil.rmtree(tmp, ignore_errors=True)
        return False
    log(f"{name}: {count} files -> {dest}")
    return True


# --------------------------------------------------------------------------
# upstream shader sources: fetched (latest, with a pinned fallback), never bundled
# --------------------------------------------------------------------------

# Shaders refrakt uses but may not redistribute (custom / non-permissive
# licences): `refrakt shaders update` (also run by `refrakt install`, and at
# most daily in the background by `refrakt run` once installed) downloads the
# newest upstream commit into the user's shader root, keeps its licence file
# next to it, records the commit, and falls back to the pinned known-good
# commit when the newest does not compile (refrakt-fx-check) or the network is
# down. Optional local patches: data/shader-patches/<name>/*.patch (-p1).
#   repo/branch: GitHub source; pin: known-good commit; keep: paths copied
#   (the licence file always; (src, dst) pairs rename); check: files that must compile; fetch:
#   "upstream-latest"; bundle: False (never copied into refrakt's tree).
UPSTREAM: dict[str, dict] = {
    "crcgi": {
        "repo": "FlibbertigibbetLollygagger/CRCGI-Compensated-Radiance-Cascade-SSGI", "branch": "main",
        "pin": "b9fb6a9356cf4c8f1a9286c9c9693bfecc2723ac",
        "author": "FlibbertigibbetLollygagger",
        "licence": "CRCGI licence (author's honour-based terms; fetched, not redistributed)",
        # Installed under the names upstream's install notes use (effect name
        # fx:crcgi/CRCGI_v3.fx:CRCGI_v3, as in data/presets/Cinematic-GI.ini);
        # file contents unmodified.
        "keep": [("Pixel Shaders/CRCGI_v3_PixelShader.fx", "CRCGI_v3.fx"),
                 ("Pixel Shaders/CTAO.fx", "CTAO.fx"),
                 ("Pixel Shaders/CRCGI_Tonemapper.fx", "CRCGI_Tonemapper.fx"), "LICENSE", "README.md"],
        "check": ["CRCGI_v3.fx"],
        "fetch": "upstream-latest", "bundle": False, "install": True,
        "about": "CRCGI: compensated radiance cascade SSGI + CTAO (pixel shader build)",
    },
    # AGNYA licence: no redistribution except via the author's official links,
    # so it is only ever downloaded from GitHub on the user's own request.
    "lumenitefx": {
        "repo": "lumenitefx/LumeniteFX", "branch": "mainline",
        "pin": "a6d42fc9851b55fcb134ab8bb1199122fafbda13",
        "author": "Afzaal (Kaido)",
        "licence": "AGNYA License (no redistribution; fetched from the official repo on request only)",
        "keep": ["Shaders", "Textures", "LICENSE.md", "NOTICE", "README.md"],
        "licence_file": "LICENSE.md",
        "check": ["Shaders/lumenite_LSGI.fx"],
        "fetch": "upstream-latest", "bundle": False, "install": False,
        "about": "LumeniteFX: LSGI, LSAO, SSSR, TRAA, motion vectors, anamorphic bloom",
    },
}
UPDATE_INTERVAL_S = 24 * 3600
SOURCE_META = ".refrakt-source.json"


# --------------------------------------------------------------------------
# curated packs: hand-picked effects from third-party repos, pulled at install
# --------------------------------------------------------------------------

# The best effect per job from the wider ReShade ecosystem, QA'd in refrakt
# (compiles, runs, looks right; cost measured) at one pinned commit and pulled
# from upstream at install time (`refrakt shaders update`, also run by
# `refrakt install`): third-party code never lives in refrakt's tree. Only the
# listed files (+ the licence file) are copied, unmodified, to
# <shader root>/curated/<pack>/<upstream path>, so a chain entry is
# fx:curated/<pack>/<path>:<Technique>. The licence is re-checked at install:
# `licence_marker` must appear in the licence file (or, without one, in the
# header of every listed .fx). Packs are pinned, never "latest": a new upstream
# commit is a new curation (re-run the QA, bump `commit`).
#   CURATED_PACKS[pack]: repo, commit, author, licence (SPDX), licence_file, licence_marker
#   CURATED[id]: pack, file (.fx), technique, needs (extra files/dirs), category,
#     default (installed without asking), licence (if not the pack's), why, overlap,
#     ms (1080p, 4K GPU ms measured on an RTX-class GPU), defines (needed [fx] defines.<file>)
CURATED_DIR = "curated"
# Tier 1 "curated": redistributable (permissive / attribution CC) picks; the
# default ones are installed without asking. Tier 2 "author": effects whose
# licence forbids redistribution or modification, or that have none: fetched
# only from the author's own repo at a pinned commit, byte-for-byte, never
# mirrored, stored in refrakt's repo or patched; strictly opt-in
# (`refrakt shaders update <pack> --accept-licence`, or the panel after showing
# author_notice()). Installed to <shader root>/from-author/<pack>/.
TIER_DIRS = {"curated": CURATED_DIR, "author": "from-author"}
# Licences a curated entry may carry: permissive, or attribution-only Creative
# Commons (the files are fetched from upstream, unmodified, with their headers).
# Copyleft (refrakt's licence policy, tools/check-licences.sh), NonCommercial,
# NoDerivatives, no-licence or proprietary repos (qUINT, iMMERSE, AstrayFX, most of
# Fubax, Lilium's HDR shaders) are never listed: bring your own (docs/fx.md).
CURATED_ATTRIBUTION = {"CC-BY-4.0", "CC-BY-SA-4.0"}
CURATED_PACKS: dict[str, dict] = {
    "prod80": {"repo": "prod80/prod80-ReShade-Repository", "commit": "1c2ed5b093b03c558bfa6aea45c2087052e99554",
               "author": "prod80", "licence": "MIT", "licence_file": "LICENSE", "licence_marker": "MIT License"},
    "insane": {"repo": "LordOfLunacy/Insane-Shaders", "commit": "19397d503e2fbf1ad2cbedb35fbf2ee84a32e3ec",
               "author": "LordOfLunacy", "licence": "CC0-1.0", "licence_file": "LICENSE",
               "licence_marker": "CC0 1.0 Universal"},
    "brussell": {"repo": "brussell1/Shaders", "commit": "3869218ea004d4d7d5c596fbb6179e2d38c0cc55",
                 "author": "brussell", "licence": "CC-BY-4.0", "licence_file": None,
                 "licence_marker": "License: CC BY 4.0"},
    "fxshaders": {"repo": "luluco250/FXShaders", "commit": "76365e35c48e30170985ca371e67d8daf8eb9a98",
                  "author": "luluco250 (Lucas Melo)", "licence": "MIT", "licence_file": "LICENSE",
                  "licence_marker": "MIT License"},
    # ---- tier 2: from the author (opt-in, personal use, byte-for-byte) ----
    # Licence metadata keys stay one per line (tools/check-licences.sh allows a
    # copyleft name only there).
    "immerse": {
        "tier": "author", "repo": "martymcmodding/iMMERSE", "commit": "f57d3afa1ebe5d1fd6152d4f6fb9a2e75bd1d1cb",
        "author": "Pascal Gilcher (Marty McFly)", "licence_file": "LICENSE",
        "licence": "LicenseRef-iMMERSE",
        "licence_marker": "Public propagation of this project or parts of it is strictly forbidden",
        "licence_summary": "Free to use; no public redistribution, no public modified versions, no use of its code in other projects without the author's permission. refrakt only downloads it from the author's GitHub for you and never changes it.",
    },
    "lilium": {
        "tier": "author", "repo": "EndlesslyFlowering/ReShade_HDR_shaders",
        "commit": "b1ada21b27666aa0703c6f9b9d83c389e92063a1", "author": "Lilium (EndlesslyFlowering)",
        "licence_file": "LICENSE",
        "licence": "GPL-3.0-only",
        "licence_marker": "GNU GENERAL PUBLIC LICENSE",
        "licence_summary": "Copyleft (GPL-3.0): free to use and share under the same licence. refrakt keeps copyleft code out of its own repository, so it only downloads it from the author's GitHub for you, unmodified.",
    },
    "fubax": {
        "tier": "author", "repo": "Fubaxiusz/fubax-shaders", "commit": "d902cc2e8216f10801019b02b09f7bd55449fd79",
        "author": "Jakub Maksymilian Fober (Fubax)", "licence_file": None,
        "licence": "LicenseRef-OCL-1.1-SWAtt-1",
        "licence_marker": "Open Community License v1.1",
        "licence_summary": "Open Community License v1.1 + Software Attribution v1 (community-use terms with attribution; not an OSI licence). refrakt only downloads it from the author's GitHub for you and never changes it.",
    },
}
CURATED: dict[str, dict] = {
    "pd80-cinetools-lut": {
        "pack": "prod80", "file": "Shaders/PD80_02_Cinetools_LUT.fx", "technique": "prod80_02_Cinetools_LUT",
        "needs": ["Shaders/PD80_LUT_v2.fxh", "Shaders/PD80_00_Noise_Samplers.fxh", "Shaders/PD80_00_Color_Spaces.fxh",
                  "Textures/pd80_bluenoise.png", "Textures/pd80_bluenoise_rgba.png", "Textures/pd80_gaussnoise.png",
                  "Textures/pd80_cinelut.png"],
        "category": "lut", "default": True, "ms": (0.15, 3.0),
        "why": "31 named film looks (FilmicGold, teal-orange, matte, B&W, ...) in one 64^3 LUT strip, with "
               "intensity and per-channel blending; dithered",
        "overlap": "lut_apply applies one LUT you supply; this ships the looks. The prod80 grading suite "
                   "(curves, levels, colour balance, ...) is already bundled"},
    "insane-localcontrast": {
        "pack": "insane", "file": "Shaders/LocalContrastCS.fx", "technique": "LocalContrastCS",
        "category": "clarity", "default": True, "ms": (0.34, 1.24),
        "why": "compute-shader local histogram equalisation (CLAHE-like): stronger, more even local contrast "
               "than an unsharp-mask clarity, no visible halos at the defaults",
        "overlap": "built-in clarity is a lighter unsharp-mask boost; use this for a punchier 'remaster' look"},
    "brussell-eyeadaption": {
        "pack": "brussell", "file": "Shaders/EyeAdaption.fx", "technique": "EyeAdaption",
        "category": "tonemap", "default": True, "ms": (0.18, 0.84),
        "why": "auto exposure: brightens dark scenes and tames bright ones over time, with a centre-weighted "
               "trigger area and separate up/down limits",
        "overlap": "built-in tonemap is a fixed curve with no adaptation; this adds the time-varying exposure"},
    "fx-aspect-ratio": {
        "pack": "fxshaders", "file": "Shaders/AspectRatioSuite.fx", "technique": "AspectRatioSuite",
        "category": "utility", "default": False, "ms": (0.17, 0.64),
        "why": "letterbox / pillarbox to any aspect ratio (cinematic 2.39:1 bars, 4:3 on a wide screen)",
        "overlap": "no built-in equivalent"},
    # ---- tier 2: from the author (opt-in; ms measured on a shared, busy GPU: upper bounds) ----
    "immerse-filmgrain": {
        "pack": "immerse", "file": "Shaders/MartysMods_FILMGRAIN.fx", "technique": "MartyMods_FilmGrain",
        "needs": ["Shaders/MartysMods", "Textures"], "category": "film", "default": False, "ms": (0.34, 1.10),
        "why": "physically based film emulation: analog grain from halide crystal size and dispersion with a "
               "film toe / shoulder, or digital ISO noise; monochrome or colour stock",
        "overlap": "built-in film_grain is a cheap additive noise (0.05 / 0.21 ms); this is a whole film look "
                   "(defaults to black and white stock)"},
    "immerse-solaris": {
        "pack": "immerse", "file": "Shaders/MartysMods_SOLARIS.fx", "technique": "MartysMods_SOLARIS",
        "needs": ["Shaders/MartysMods", "Textures"], "category": "bloom", "default": False, "ms": (0.49, 1.9),
        "why": "energy-conserving wide bloom with a soft physically based falloff; depth mask keeps it from "
               "bleeding across silhouettes (uses refrakt's AI depth; skipped while there is none)",
        "overlap": "built-in bloom is cheaper (0.11 / 0.52 ms) and nearly invisible at its defaults; SOLARIS "
                   "gives the hazy highlight glow. 4K figure scaled from 1080p (the 4K run had no depth)"},
    "lilium-analysis": {
        "pack": "lilium", "file": "Shaders/lilium__hdr_and_sdr_analysis.fx",
        "technique": "lilium__hdr_and_sdr_analysis",
        "needs": ["Shaders/lilium__include", "Textures/lilium__font_atlas_mtsdf.png"],
        "category": "hdr", "default": False, "defines": "__RESHADE__=60500", "ms": (0.9, 3.45),
        "why": "HDR / SDR analysis overlay: CIE gamut diagram, luminance waveform and heatmap, max / avg nits, "
               "gamut shares; the best tool for checking HDR output",
        "overlap": "no built-in equivalent (a diagnostic, not a look)"},
    "fubax-perfect-perspective": {
        "pack": "fubax", "file": "Shaders/PerfectPerspective_Fisheye.fx", "technique": "PerfectPerspectiveFisheye",
        "needs": ["Shaders/PerfectPerspective.fxh", "Shaders/LinearWorkflow.fxh", "Shaders/BlueNoiseDither.fxh",
                  "Shaders/ColorConversion.fxh", "Textures/blueNoise64.png"],
        "category": "utility", "default": False, "ms": (0.19, 0.88),
        "why": "perceptual projection for high FOV: removes the stretched-edge look of rectilinear wide angles "
               "(set it to the game's FOV), or a controlled fisheye",
        "overlap": "no built-in equivalent; a built-in lens distortion is cheaper for a plain barrel look"},
}
CURATED_CATEGORIES = ("grading", "lut", "tonemap", "sharpen", "clarity", "film", "aberration",
                      "hdr", "utility", "aa", "bloom")


def curated_for_pack(pack: str) -> list[str]:
    return [i for i, e in CURATED.items() if e["pack"] == pack]


def curated_files(ids: list[str]) -> list[str]:
    out: list[str] = []
    for i in ids:
        e = CURATED[i]
        for f in [e["file"], *e.get("needs", [])]:
            if f not in out:
                out.append(f)
    return out


def tier_of(pack: str) -> str:
    return CURATED_PACKS[pack].get("tier", "curated")


def tier_dir(pack: str) -> str:
    return TIER_DIRS[tier_of(pack)]


def _curated_meta_dir(root: Path, pack: str) -> Path:
    return root / tier_dir(pack) / pack


def installed_curated(root: Path) -> dict[str, list[str]]:
    """{pack: [entry ids]} installed below root."""
    out: dict[str, list[str]] = {}
    for pack in CURATED_PACKS:
        m = read_meta(_curated_meta_dir(root, pack))
        if m:
            out[pack] = [i for i in m.get("entries", []) if i in CURATED]
    return out


def _licence_ok(pack: str, tree: Path, ids: list[str], log=print) -> bool:
    p = CURATED_PACKS[pack]
    marker = (p.get("licence_marker") or "").lower()
    lf = p.get("licence_file")
    if lf:
        try:
            text = (tree / lf).read_text(errors="replace").lower()
        except OSError:
            log(f"curated/{pack}: licence file {lf} missing upstream; skipped")
            return False
        if marker not in text:
            log(f"curated/{pack}: {lf} no longer says {p['licence_marker']!r}; skipped")
            return False
    for i in ids:  # per-file licences (a file that differs from the pack's)
        e = CURATED[i]
        fm = (e.get("licence_marker") or ("" if lf else (p.get("licence_marker") or ""))).lower()
        if not fm:
            continue
        try:
            head = (tree / e["file"]).read_text(errors="replace")[:6000].lower()
        except OSError:
            log(f"curated/{pack}: {e['file']} missing upstream; skipped")
            return False
        if fm not in head:
            log(f"curated/{pack}: {e['file']} header no longer says {fm!r}; skipped")
            return False
    return True


def author_notice(pack: str) -> str:
    """What the user agrees to before a from-author pack is fetched (CLI and panel)."""
    p = CURATED_PACKS[pack]
    return (f"{pack}: {', '.join(curated_for_pack(pack))} by {p['author']}, downloaded from "
            f"https://github.com/{p['repo']} (commit {p['commit'][:10]}) for your personal use, "
            f"unmodified. Licence: {p['licence']}. {p['licence_summary']}")


def update_curated(pack: str, root: Path, want: list[str], *, force: bool = False, accepted: bool = False,
                   log=print) -> bool:
    """Install entries `want` of one pack (plus the ones already installed) at
    its pinned commit. No network when the installed copy already matches.
    A from-author pack is only fetched for the first time with accepted=True
    (the user saw author_notice()); once installed it is kept as is."""
    p = CURATED_PACKS[pack]
    tag = f"{tier_dir(pack)}/{pack}"
    dest = _curated_meta_dir(root, pack)
    cur = read_meta(dest)
    have = [i for i in cur.get("entries", []) if i in CURATED] if cur.get("commit") == p["commit"] else []
    ids = [i for i in CURATED if CURATED[i]["pack"] == pack and (i in want or i in cur.get("entries", []))]
    for i in [i for i in ids if CURATED[i].get("incompatible")]:
        log(f"{tag}: {i} is marked incompatible with refrakt ({CURATED[i]['incompatible']}); not installed")
        ids.remove(i)
    if not ids:
        return True
    if not force and set(ids) <= set(have):
        log(f"{tag}: up to date ({p['commit'][:10]}: {', '.join(have)})")
        return True
    if tier_of(pack) == "author" and not cur and not accepted:
        log(f"{tag}: not fetched: needs your consent. {author_notice(pack)} "
            f"Run `refrakt shaders update {pack} --accept-licence` (or use the panel) to fetch it.")
        return False
    (root / tier_dir(pack)).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{pack}-", dir=root / tier_dir(pack)))
    try:
        data = _get(f"https://codeload.github.com/{p['repo']}/tar.gz/{p['commit']}", timeout=300)
        full = tmp / ".full"
        safe_extract(data, full)
        if not _licence_ok(pack, full, ids, log):
            return dest.is_dir()
        out = tmp / "pack"
        out.mkdir()
        for rel in curated_files(ids) + ([p["licence_file"]] if p.get("licence_file") else []):
            src = full / rel
            if src.is_dir():
                shutil.copytree(src, out / rel, dirs_exist_ok=True)
            elif src.is_file():
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out / rel)
            else:
                log(f"{tag}: {rel} missing at {p['commit'][:10]}")
        defs = [d for i in ids for d in CURATED[i].get("defines", "").split(",") if d.strip()]
        ok = check_tree(out, [CURATED[i]["file"] for i in ids], lambda m: None, defs)
        bad: list[str] = []
        if ok is False:  # drop the entries that do not compile, keep the rest (files are never patched)
            good = []
            for i in ids:
                d1 = [d for d in CURATED[i].get("defines", "").split(",") if d.strip()]
                if check_tree(out, [CURATED[i]["file"]], log, d1) is not False:
                    good.append(i)
                else:
                    bad.append(i)
                    log(f"{tag}: {i} does not compile in refrakt; marked incompatible (unmodified, not used)")
            ids = good
        if not ids:
            return dest.is_dir()
        meta = {"repo": p["repo"], "commit": p["commit"], "licence": p["licence"], "author": p["author"],
                "tier": tier_of(pack), "entries": ids, "incompatible": bad, "compile_checked": ok is not None,
                "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if tier_of(pack) == "author":
            meta["consent"] = author_notice(pack)
        (out / SOURCE_META).write_text(json.dumps(meta, indent=2) + "\n")
        if dest.exists():
            shutil.rmtree(dest)
        out.rename(dest)
        log(f"{tag}: installed {p['commit'][:10]} ({', '.join(ids)}) -> {dest}")
        for i in ids:  # the file is never patched, so a needed define goes in the user's ini
            if CURATED[i].get("defines"):
                log(f"{tag}: {i} needs, in refrakt.ini [fx]: "
                    f"defines.{CURATED[i]['file'].rsplit('/', 1)[-1]} = {CURATED[i]['defines']}")
        return True
    except (OSError, tarfile.TarError) as e:
        log(f"{tag}: download failed: {e}")
        return dest.is_dir()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def resolve_curated_names(names: list[str]) -> dict[str, list[str]] | None:
    """Entry ids, pack names, 'curated' (the defaults) or 'curated-all' (every
    tier-1 entry; from-author packs are only ever named one by one) ->
    {pack: [ids]}; None if a name is unknown."""
    out: dict[str, list[str]] = {}
    for n in names:
        if n == "curated":
            ids = [i for i, e in CURATED.items() if e.get("default")]
        elif n == "curated-all":
            ids = [i for i, e in CURATED.items() if tier_of(e["pack"]) == "curated"]
        elif n in CURATED:
            ids = [n]
        elif n in CURATED_PACKS:
            ids = curated_for_pack(n)
        else:
            return None
        for i in ids:
            out.setdefault(CURATED[i]["pack"], [])
            if i not in out[CURATED[i]["pack"]]:
                out[CURATED[i]["pack"]].append(i)
    return out


def known_update_names() -> list[str]:
    return [*UPSTREAM, "curated", "curated-all", *CURATED_PACKS, *CURATED]


def _stamp() -> Path:
    x = os.environ.get("XDG_CACHE_HOME")
    return (Path(x) if x else Path.home() / ".cache") / "refrakt" / "shaders-update.stamp"


def github_head(repo: str, branch: str) -> str | None:
    """Newest commit of a branch (GitHub API), None if offline / rate limited."""
    try:
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/commits/{branch}",
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github.sha"})
        with urllib.request.urlopen(req, timeout=20) as r:
            sha = r.read().decode().strip()
    except (OSError, ValueError):
        return None
    return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def fx_checker() -> Path | None:
    """refrakt-fx-check: $REFRAKT_FX_CHECK, PATH, the installed copy, a build tree."""
    v = os.environ.get("REFRAKT_FX_CHECK")
    if v:
        return Path(v)
    w = shutil.which("refrakt-fx-check")
    if w:
        return Path(w)
    here = Path(__file__).resolve().parent
    for c in [Path.home() / ".local/lib/refrakt/refrakt-fx-check", here.parent / "refrakt-fx-check",
              *sorted(here.parent.glob("build*/fx/refrakt-fx-check"))]:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def check_tree(tree: Path, files: list[str], log=print, defines: list[str] | None = None) -> bool | None:
    """Do `files` (relative to tree) compile? None if no checker is available."""
    chk = fx_checker()
    if chk is None:
        return None
    args = [str(chk), str(tree), "--tsv", str(tree / ".refrakt-check.tsv")]
    b = bundled_root()
    if b:
        args += ["-I", str(b / "reshade-core/Shaders")]
    for d in defines or []:
        args += ["-D", d]
    try:
        import subprocess
        subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        rows = (tree / ".refrakt-check.tsv").read_text().splitlines()[1:]
    except (OSError, ValueError) as e:
        log(f"compile check failed to run: {e}")
        return None
    finally:
        (tree / ".refrakt-check.tsv").unlink(missing_ok=True)
    ok = {r.split("\t")[1] for r in rows if r.split("\t")[0].startswith("ok")}
    bad = [f for f in files if f not in ok]
    for f in bad:
        log(f"{f}: does not compile")
    return not bad


def _patch_dirs(name: str) -> list[Path]:
    here = Path(__file__).resolve().parent
    return [here.parent / "data/shader-patches" / name,
            Path.home() / ".local/share/refrakt/shader-patches" / name]


def apply_patches(name: str, tree: Path, log=print) -> bool:
    import subprocess
    for d in _patch_dirs(name):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.patch")):
            r = subprocess.run(["patch", "-p1", "-N", "-s", "-d", str(tree), "-i", str(p)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                log(f"{name}: patch {p.name} failed: {r.stdout.strip() or r.stderr.strip()}")
                return False
            log(f"{name}: applied {p.name}")
        break
    return True


def _download(s: dict, ref: str, tmp: Path) -> None:
    data = _get(f"https://codeload.github.com/{s['repo']}/tar.gz/{ref}", timeout=300)
    full = tmp / ".full"
    safe_extract(data, full)
    for k in s["keep"]:
        k, dst = (k, k) if isinstance(k, str) else k  # (upstream path, installed path)
        src = full / k
        if src.is_dir():
            shutil.copytree(src, tmp / dst)
        elif src.is_file():
            (tmp / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tmp / dst)
    shutil.rmtree(full)


def read_meta(d: Path) -> dict:
    try:
        return json.loads((d / SOURCE_META).read_text())
    except (OSError, ValueError):
        return {}


def update_upstream(name: str, root: Path, *, force: bool = False, log=print) -> bool:
    """Install/refresh one UPSTREAM source below root. True if a working copy
    is installed afterwards (latest, pinned, or the previous one)."""
    s = UPSTREAM[name]
    dest = root / name
    cur = read_meta(dest)
    head = github_head(s["repo"], s["branch"])
    if head is None:
        log(f"{name}: cannot reach GitHub; " + ("keeping " + cur.get("commit", "?")[:10] if dest.is_dir()
                                                 else "trying the pinned commit"))
        if dest.is_dir():
            return True
    elif head == cur.get("commit") and not force:
        log(f"{name}: up to date ({head[:10]})")
        return True
    root.mkdir(parents=True, exist_ok=True)
    refs = ([(head, False)] if head else []) + ([(s["pin"], True)] if s["pin"] and head != s["pin"] else [])
    for ref, pinned in refs:
        if pinned and dest.is_dir() and cur.get("commit") and not cur.get("pinned"):
            log(f"{name}: keeping the installed {cur['commit'][:10]}")
            return True
        tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
        try:
            _download(s, ref, tmp)
            if not (tmp / s.get("licence_file", "LICENSE")).is_file():
                log(f"{name}@{ref[:10]}: no LICENSE file upstream; skipped")
                continue
            if not apply_patches(name, tmp, log):
                continue
            ok = check_tree(tmp, s["check"], log)
            if ok is False:
                log(f"{name}@{ref[:10]}: does not compile" + ("; trying the pinned commit" if not pinned else ""))
                continue
            meta = {"repo": s["repo"], "commit": ref, "pinned": pinned, "licence": s["licence"],
                    "author": s["author"], "compile_checked": ok is True,
                    "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            (tmp / SOURCE_META).write_text(json.dumps(meta, indent=2) + "\n")
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
            log(f"{name}: installed {ref[:10]}{' (pinned fallback)' if pinned else ''} -> {dest}")
            return True
        except (OSError, tarfile.TarError) as e:
            log(f"{name}@{ref[:10]}: download failed: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return dest.is_dir()


def update_all(names: list[str] | None = None, *, force: bool = False, accepted: bool = False,
               log=print) -> bool:
    """Explicit names (upstream sources, curated entries / packs, 'curated',
    'curated-all'), else every source flagged install=True, the default curated
    entries, plus whatever is installed (opt-in sources stay opt-in)."""
    root = shader_root()
    if not names:
        names = [n for n, s in UPSTREAM.items() if s.get("install") or (root / n / SOURCE_META).is_file()]
        names.append("curated")
    up = [n for n in names if n in UPSTREAM]
    cur = resolve_curated_names([n for n in names if n not in UPSTREAM]) or {}
    for pack in installed_curated(root):
        cur.setdefault(pack, [])
    ok = all([update_upstream(n, root, force=force, log=log) for n in up]
             + [update_curated(p, root, ids, force=force, accepted=accepted, log=log)
                for p, ids in cur.items()])
    try:
        _stamp().parent.mkdir(parents=True, exist_ok=True)
        _stamp().write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    except OSError:
        pass
    return ok


def maybe_background_update(script: Path) -> None:
    """At `refrakt run`: if an upstream source is installed and the last check
    is older than a day, refresh in a detached background process. Never
    blocks, never fails the run."""
    try:
        if os.environ.get("REFRAKT_OFFLINE"):
            return
        root = shader_root()
        if not any((root / n / SOURCE_META).is_file() for n in UPSTREAM):
            return
        st = _stamp()
        if st.exists() and time.time() - st.stat().st_mtime < UPDATE_INTERVAL_S:
            return
        st.parent.mkdir(parents=True, exist_ok=True)
        st.touch()  # one attempt per day even if it fails
        import subprocess
        with open(st.with_suffix(".log"), "a") as logf:
            subprocess.Popen([sys.executable, str(script), "shaders", "update", "--quiet"],
                             stdout=logf, stderr=logf, stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        pass


def shaders_status(log=print) -> int:
    root = shader_root()
    st = _stamp()
    last = time.strftime("%Y-%m-%d %H:%M", time.localtime(st.stat().st_mtime)) if st.exists() else "never"
    log(f"shader root {root}; last update check: {last}")
    for n, s in UPSTREAM.items():
        m = read_meta(root / n)
        if not m:
            log(f"  {n:<8} not installed ({s['repo']}); `refrakt shaders update {n}`")
            continue
        kind = "pinned fallback" if m.get("pinned") else "latest at fetch time"
        log(f"  {n:<8} {m.get('commit', '?')[:10]} ({kind}, fetched {m.get('fetched', '?')}) "
            f"by {s['author']}: {s['licence']}")
    have = installed_curated(root)
    log("curated packs (pinned; tier 1 `refrakt shaders update <id|pack|curated-all>`, "
        "from-author packs `refrakt shaders update <pack> --accept-licence`):")
    for pack, p in CURATED_PACKS.items():
        inst = have.get(pack, [])
        log(f"  {pack:<10} [{tier_of(pack)}] {p['repo']}@{p['commit'][:10]} by {p['author']} ({p['licence']}): "
            + ", ".join(f"{i}{'*' if i in inst else ''}" for i in curated_for_pack(pack)))
    log("  (* = installed)")
    return 0


def curated_json(root: Path | None = None) -> list[dict]:
    """Curated / from-author packs for the panel (`refrakt shaders list --json`)."""
    root = root or shader_root()
    have = installed_curated(root)
    out = []
    for pack, p in CURATED_PACKS.items():
        m = read_meta(_curated_meta_dir(root, pack))
        out.append({
            "pack": pack, "tier": tier_of(pack), "repo": p["repo"], "url": f"https://github.com/{p['repo']}",
            "commit": p["commit"], "author": p["author"], "licence": p["licence"],
            "licence_summary": p.get("licence_summary", ""),
            "notice": author_notice(pack) if tier_of(pack) == "author" else "",
            "installed": pack in have, "incompatible": m.get("incompatible", []),
            "entries": [{"id": i, "category": CURATED[i]["category"], "default": bool(CURATED[i].get("default")),
                         "effect": f"fx:{tier_dir(pack)}/{pack}/{CURATED[i]['file']}:{CURATED[i]['technique']}",
                         "installed": i in have.get(pack, []), "why": CURATED[i].get("why", ""),
                         "ms": list(CURATED[i].get("ms", ()))} for i in curated_for_pack(pack)],
        })
    return out


def credits(root_dirs: list[Path]) -> dict[str, str]:
    """{top-level dir name: 'repo, licence, author'} for fetched / bundled /
    upstream sources found below the shader roots."""
    out: dict[str, str] = {}
    for r in root_dirs:
        if not r.is_dir():
            continue
        for pack in installed_curated(r):
            p = CURATED_PACKS[pack]
            out.setdefault(f"{tier_dir(pack)}/{pack}", f"{p['repo']}@{p['commit'][:10]} by {p['author']} "
                                                     f"({p['licence']}; {'curated' if tier_of(pack) == 'curated' else 'from the author, personal use'})")
        for d in sorted(r.iterdir()):
            if not d.is_dir() or d.name in out or d.name in TIER_DIRS.values():
                continue
            m = read_meta(d)
            s = UPSTREAM.get(d.name) or SOURCES.get(d.name)
            if s is None and not m:
                continue
            repo = (m.get("repo") if m else None) or (s or {}).get("repo", "?")
            lic = (s or {}).get("licence") or m.get("licence") or "per-file licences"
            if isinstance(lic, dict):
                lic = ", ".join(sorted(set(lic.values())))
            if not isinstance(lic, str):
                lic = "per-file licences"
            author = (s or {}).get("author") or m.get("author") or repo.split("/")[0]
            out[d.name] = f"{repo} by {author} ({lic})"
    return out


# --------------------------------------------------------------------------
# command glue
# --------------------------------------------------------------------------

def add_parser(sub) -> None:
    f = sub.add_parser("fx", help="ReShade .fx shaders: list, import presets, fetch repos")
    fs = f.add_subparsers(dest="fx_command", required=True)
    fl = fs.add_parser("list", help="techniques under the shader roots (chain entry names)")
    fl.add_argument("--credits", action="store_true", help="group by source with repo, author and licence")
    i = fs.add_parser("import", help="import a ReShade preset (.ini) into refrakt.ini")
    i.add_argument("preset")
    i.add_argument("--reshade-ini", metavar="FILE",
                   help="the game's ReShade.ini (search paths, global defines); default: next to the preset")
    i.add_argument("--append", action="store_true", help="append to the chain instead of replacing it")
    i.add_argument("-n", "--dry-run", action="store_true", help="print the resulting refrakt.ini")
    g = fs.add_parser("fetch", help="download permissively licensed shader repos")
    g.add_argument("names", nargs="*", help=f"default: {' '.join(DEFAULT_SET)}; 'all' for every source")
    g.add_argument("-n", "--dry-run", action="store_true")
    fs.add_parser("sources", help="known shader repos and licences")


def main(a: argparse.Namespace, rf) -> int:
    """`rf` is the refrakt CLI module (ini helpers, config IO)."""
    root = shader_root()
    c = a.fx_command
    if c == "list":
        roots = fx_roots(rf.ini_parse(rf.read_config_text()))
        idx, _ = scan_roots(roots)
        if not idx:
            print(f"no .fx files under {', '.join(str(r) for r, _ in roots)} (try `refrakt fx fetch`)")
            return 1
        cred = credits([r for r, _ in roots]) if a.credits else {}
        last = None
        for rel, techs in idx.items():
            top = ("/".join(rel.split("/", 2)[:2]) if rel.split("/", 1)[0] in TIER_DIRS.values()
                   else rel.split("/", 1)[0])
            if a.credits and top != last:
                print(f"# {top}: {cred.get(top, 'own / unknown source (see its folder for the licence)')}")
                last = top
            for t in techs:
                print(effect_name(rel, t))
        return 0
    if c == "sources":
        for n, s in SOURCES.items():
            lic = s.get("licence") or ", ".join(f"{k.rsplit('/', 1)[-1]} {v}" for k, v in s["files"].items())
            mark = "*" if n in DEFAULT_SET else " "
            print(f"{mark} {n:<13} {s['repo']:<38} {lic:<14} {s['about']} (by {s.get('author', '?')})")
        print("(* = fetched by default)")
        print("upstream sources (`refrakt shaders update`; fetched from the author's repo, never bundled):")
        for n, s in UPSTREAM.items():
            when = "at install" if s.get("install") else "on request"
            print(f"  {n:<13} {s['repo']} by {s['author']}: {s['licence']}; {when}")
        for tier, title in (("curated", "curated effects (`refrakt shaders update`; pinned, QA'd, "
                                         "* = installed by default):"),
                            ("author", "from-author packs (opt-in, personal use, fetched unmodified from the "
                                       "author: `refrakt shaders update <pack> --accept-licence`):")):
            print(title)
            for i, e in CURATED.items():
                if tier_of(e["pack"]) != tier:
                    continue
                p = CURATED_PACKS[e["pack"]]
                print(f"{'*' if e.get('default') else ' '} {i:<26} {e['category']:<10} "
                      f"{e.get('licence', p['licence']):<14} {p['repo']} ({e['file'].rsplit('/', 1)[-1]})")
        return 0
    if c == "fetch":
        names = list(a.names) or list(DEFAULT_SET)
        if names == ["all"]:
            names = list(SOURCES)
        bad = [n for n in names if n not in SOURCES]
        if bad:
            rf.warn(f"unknown source(s): {', '.join(bad)} (see `refrakt fx sources`)")
            return 2
        root.mkdir(parents=True, exist_ok=True)
        ok = all([fetch_source(n, root, dry_run=a.dry_run) for n in names])
        return 0 if ok else 1
    if c == "import":
        p = Path(a.preset)
        try:
            plan = import_reshade(p, Path(a.reshade_ini) if a.reshade_ini else None,
                                  rf.ini_parse(rf.read_config_text()))
        except OSError as e:
            rf.warn(f"{p}: {e}")
            return 2
        report_import(plan, rf.warn)
        if not plan["chain"]:
            rf.warn("preset enables no techniques; nothing imported")
            return 1
        text = apply_plan(rf.read_config_text(), plan, rf.ini_set, rf.ini_parse, append=a.append)
        if a.dry_run:
            sys.stdout.write(text)
            return 0
        rf.write_config_text(text)
        print(f"imported {len(plan['chain'])} technique(s) into {rf.config_path()}")
        return 0
    return 2

# SPDX-License-Identifier: MIT-0
"""refrakt games / play / dlss5: game library scan for refrakt-panel and the
launcher wrapper.

Stdlib only. Loaded lazily by cli/refrakt.py (like refrakt_fx); installed to
<prefix>/lib/refrakt/python/refrakt_games.py.

  refrakt games list [--json] [--no-check]   installed games (Steam, Lutris,
                                             Heroic, Flatpak, .desktop, custom)
  refrakt games add PATH [--name] [--exe]    add a game from a folder/executable
  refrakt games set ID [--mode] [--preset]   remember mode / preset per game
  refrakt games remove ID | show ID | launch ID
  refrakt games info GAME                    one game + effect hints (data/game_hints.json)
  refrakt play [--mode] [--preset] -- CMD    the stable launcher wrapper
                                             (Steam: `refrakt play -- %command%`)
  refrakt dlss5 status [--json]              optional DLSS5 helper state

Per-game settings live in games.ini next to refrakt.ini ([game.<id>]); the
layer never reads that file. Ids follow the profile id rules
(docs/latewarp-profiles-hdr.md): steam_<AppID>, flatpak app id, exe basename;
lutris_<slug> / heroic_<appName> for those launchers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import mmap
import os
import re
import shlex
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path

RF = None  # the refrakt CLI module (ini helpers, config paths, run/inject); see bind()


def bind(rf):
    global RF
    RF = rf
    return sys.modules[__name__]


STEAM_ID_BASE = 0x0110000100000000  # SteamID64 of account 0 (individual, public universe)
STEAM_LAUNCH_OPTIONS = "refrakt play -- %command%"
SOBER = "org.vinegarhq.Sober"
TOOL_PREFIXES = ("Proton", "Steam Linux Runtime", "Steamworks Common", "Steam Controller Configs")
TOOL_APPIDS = {228980}
# Fallback when appinfo.vdf can't be read: well-known Steam *applications*.
APP_APPIDS = {431960, 993090, 365670}  # Wallpaper Engine, Lossless Scaling, Blender
# appinfo common/type values that are not games
NON_GAME_TYPES = {"tool", "application", "music", "config", "dlc", "video", "series",
                  "episode", "hardware", "advertising", "media"}
INJECT_APIS = ("dx9", "dx11", "dx12", "vulkan")
SCAN_ENTRY_CAP = 2000
EXE_DEPTH = 4
ANTICHEAT_DEPTH = 3
ANTICHEAT_CAP = 60000  # entries walked when looking for anti-cheat files (whole game tree)
# REUSE-IgnoreStart
GAMES_INI_HEADER = ("# SPDX-License-Identifier: MIT-0\n"
# REUSE-IgnoreEnd
                    "# refrakt per-game launcher settings (refrakt games / refrakt-panel).\n"
                    "# [game.<id>] mode = overlay|inject, preset = <name>, gl_backend =\n"
                    "# auto|native|zink (OpenGL games in Inject mode); custom games also\n"
                    "# name/command/exe/api/source. The layer never reads this file.\n")
# .desktop "games" that are launchers / tools, not games
_TOOL_CATEGORIES = {"Utility", "Settings", "System", "PackageManager", "Development"}
_TOOL_NAME_RE = re.compile(r"(?i)launcher|goverlay|protonup|pupgui|nexusmods|mod ?manager|winetricks|protontricks")
LAUNCHER_PROGRAMS = {"steam", "lutris", "heroic", "heroic-games-launcher", "legendary",
                     "bottles", "itch", "minigalaxy", "gamehub", "playnite"}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def sanitize_id(s: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "_", s.strip().lower()).strip("._-")
    return s or "game"


def prettify(name: str) -> str:
    s = re.sub(r"[_\-]+", " ", name).strip()
    s = re.sub(r"\s+", " ", s)
    return s.title() if s == s.lower() else s


def _home() -> Path:
    return Path.home()


def _is_file(p) -> bool:
    try:
        return os.path.isfile(p)
    except OSError:
        return False


# --------------------------------------------------------------------------
# Valve KeyValues (text VDF / ACF)
# --------------------------------------------------------------------------

_VDF_TOK = re.compile(r'"((?:[^"\\]|\\.)*)"|(//[^\n]*)|([{}])|([^\s{}"]+)', re.S)
_VDF_ESC = {"n": "\n", "t": "\t", "\\": "\\", '"': '"'}


def vdf_parse(text: str) -> dict:
    """Text KeyValues -> nested dicts (values are strings). Comments, unquoted
    tokens and [$CONDITION] tags are tolerated; duplicate blocks merge."""
    root: dict = {}
    stack = [root]
    key = None
    for m in _VDF_TOK.finditer(text):
        q, comment, brace, bare = m.groups()
        if comment is not None:
            continue
        if brace == "{":
            cur = stack[-1].get(key if key is not None else "")
            if not isinstance(cur, dict):
                cur = {}
                stack[-1][key if key is not None else ""] = cur
            stack.append(cur)
            key = None
        elif brace == "}":
            if len(stack) > 1:
                stack.pop()
            key = None
        else:
            tok = re.sub(r"\\(.)", lambda e: _VDF_ESC.get(e.group(1), e.group(1)), q) \
                if q is not None else bare
            if bare is not None and bare.startswith("[$"):
                continue
            if key is None:
                key = tok
            else:
                stack[-1][key] = tok
                key = None
    return root


def vdf_get(d, *path):
    """Case-insensitive walk; None if any step is missing."""
    for k in path:
        if not isinstance(d, dict):
            return None
        if k in d:
            d = d[k]
            continue
        kl = str(k).lower()
        d = next((v for kk, v in d.items() if kk.lower() == kl), None)
        if d is None:
            return None
    return d


def _read_vdf(p) -> dict:
    try:
        return vdf_parse(Path(p).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {}


# --------------------------------------------------------------------------
# executable analysis: main exe, graphics API, anti-cheat
# --------------------------------------------------------------------------

_EXE_EXCLUDE = ("unins*", "*crash*", "*report*", "*setup*", "vc_redist*", "vcredist*",
                "dxsetup*", "ue*prereqsetup*", "easyanticheat*", "beservice*", "battleye*",
                "dotnet*", "directx*", "*redist*", "*helper*", "cefprocess*", "*webhelper*",
                "start_protected_game*", "uplayinstaller*", "*benchmark*", "*.debug",
                "vconsole*", "studiomdl*", "vpk*", "hlmv*", "hlfaceposer*", "ripent*",
                "*editor*", "*viewer*", "*webview*", "*publictools*", "scc*", "*server*",
                "*dedicated*", "*compiler*", "*tool*", "*sdk*", "*-cmd*", "*console*",
                "crashpad*", "*uploader*", "*updater*", "*patcher*", "dxwebsetup*",
                "hpatch*", "srcds*", "createdump*", "*install*", "bspzip*", "*compile*", "file-chooser*",
                "*.deck-cache-primer", "elevated_tracing*", "notification_helper*")
_SKIP_DIRS = {"_commonredist", "commonredist", "redist", "__installer", "directx", "vcredist",
              "dotnet", "support", "easyanticheat", "easyanticheat_eos", "battleye", "thirdparty",
              "prereqs", "prerequisites", "installers", "__macosx", ".git", "tools", "sdk",
              "extras", "maps", "krwebviewruntime", "webview2", "crashreporter"}
_ELF_EXTS = {"", ".x86_64", ".x86", ".bin", ".amd64", ".i386", ".elf", ".run", ".appimage"}


# (label, predicate on the lower-case file/dir name). Anywhere in the game tree.
_ANTICHEAT_MARKERS = (
    ("EasyAntiCheat", lambda n: n.startswith(("easyanticheat", "eac_launcher"))
     or n == "start_protected_game.exe" or n.startswith("eosac")),
    ("BattlEye", lambda n: n.startswith(("battleye", "beservice", "beclient", "bedaisy"))),
    ("Tencent ACE", lambda n: n.startswith(("anticheatexpert", "ace-base", "ace-setup", "sguard",
                                            "ace-core", "ace-safe"))),
    ("Riot Vanguard", lambda n: n in ("vgc.exe", "vgk.sys", "vgtray.exe", "riot vanguard")),
    ("nProtect GameGuard", lambda n: n == "gameguard" or n.startswith(("npgg", "nprotect", "gamemon"))
     and not n.endswith((".txt", ".md"))),
    ("XIGNCODE3", lambda n: n.startswith(("xigncode", "xhunter")) or n == "x3.xem"),
    ("FACEIT", lambda n: n.startswith("faceit")),
    ("HoYoverse mhyprot", lambda n: n.startswith(("mhyprot", "hoyokprotect"))),
    ("Denuvo Anti-Cheat", lambda n: n.startswith("denuvo-anticheat") or n == "denuvoanticheat"),
)


def _anticheat_label(name: str) -> str | None:
    n = name.lower()
    for label, pred in _ANTICHEAT_MARKERS:
        if pred(n):
            return label
    return None


def scan_anticheat(root: str | Path, cap: int = ANTICHEAT_CAP) -> tuple[list[str], bool]:
    """Anti-cheat files/dirs anywhere under `root` (names only, no file reads).
    Returns (labels, complete); complete is False when the walk hit `cap`."""
    labels: list[str] = []
    seen = 0
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > cap:
                    return labels, False
                lab = _anticheat_label(e.name)
                if lab and lab not in labels:
                    labels.append(lab)
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                except OSError:
                    pass
    return labels, True


def _is_elf(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def scan_dir(root: str | Path, *, max_depth: int = EXE_DEPTH,
             cap: int = SCAN_ENTRY_CAP) -> dict:
    """Breadth-first walk (depth <= max_depth, at most `cap` entries) of a game
    folder. Returns {"candidates": [(path, kind, size, shipping, depth)],
    "anticheat": [...]}; kind is "pe" or "elf"."""
    root = str(root)
    cands: list[tuple[str, str, int, bool, int]] = []
    ac: list[str] = []
    seen = 0
    level = [root]
    for depth in range(max_depth + 1):
        nxt = []
        for d in level:
            try:
                it = list(os.scandir(d))
            except OSError:
                continue
            for e in it:
                seen += 1
                if seen > cap:
                    break
                name = e.name
                try:
                    is_dir = e.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir:
                    if name.lower() not in _SKIP_DIRS and depth < max_depth:
                        nxt.append(e.path)
                    continue
                low = name.lower()
                is_exe = low.endswith(".exe")
                # Linux programs: no extension or a binary-ish one (every file of
                # a Proton game is often +x, so don't open them all)
                if not is_exe and os.path.splitext(low)[1] not in _ELF_EXTS:
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                if is_exe:
                    cands.append((e.path, "pe", st.st_size, low.endswith("-shipping.exe"), depth))
                elif (st.st_mode & 0o111) and st.st_size > 4096 and _is_elf(e.path):
                    cands.append((e.path, "elf", st.st_size, False, depth))
            if seen > cap:
                break
        if seen > cap:
            break
        level = nxt
    return {"candidates": cands, "anticheat": ac}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def rank_candidates(cands: list, prefer: str | None = None,
                    hints: tuple[str, ...] = ()) -> list[str]:
    """Main-exe order: *-Shipping.exe first, then a name matching the folder /
    game name (`hints`), then the shallowest, then the largest; excluded names
    (uninstallers, crash reporters, redists, SDK tools, ...) dropped; *launcher*
    only when nothing else is left. `prefer` = "pe"/"elf" puts that kind first."""
    hn = [h for h in (_norm(x) for x in hints) if len(h) >= 3]

    def excluded(p):
        n = os.path.basename(p).lower()
        return any(fnmatch.fnmatch(n, pat) for pat in _EXE_EXCLUDE)

    def matches(p):
        st = _norm(os.path.basename(p).rsplit(".", 1)[0] if p.lower().endswith(".exe")
                   else os.path.basename(p))
        st = re.sub(r"(win64|win32|x64|x86|64|32|linux|shipping|retail)+$", "", st) or st
        return len(st) >= 3 and any(st in h or h in st for h in hn)

    ok = [c for c in cands if not excluded(c[0])]
    main = [c for c in ok if "launcher" not in os.path.basename(c[0]).lower()]
    pool = main or ok
    pool = sorted(pool, key=lambda c: (prefer is not None and c[1] != prefer,
                                       not c[3], not matches(c[0]), c[4], -c[2], c[0]))
    rest = [c for c in ok if c not in pool]
    return [c[0] for c in pool + rest]


_PE_APIS = ((b"d3d12.dll", "dx12"), (b"d3d11.dll", "dx11"), (b"dxgi.dll", "dx11"),
            (b"d3d9.dll", "dx9"), (b"vulkan-1.dll", "vulkan"), (b"opengl32.dll", "opengl"))
_PE_SCAN_MAX = 512 * 1024 * 1024


def pe_imports(path: str) -> list[str]:
    """DLL names of the import + delay-import tables (lower-case); [] if not a PE."""
    out: list[str] = []
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            if m[:2] != b"MZ":
                return out
            pe = struct.unpack_from("<I", m, 0x3C)[0]
            if m[pe:pe + 4] != b"PE\0\0":
                return out
            nsec, = struct.unpack_from("<H", m, pe + 6)
            optsz, = struct.unpack_from("<H", m, pe + 20)
            opt = pe + 24
            magic, = struct.unpack_from("<H", m, opt)
            dd = opt + (112 if magic == 0x20B else 96)
            secs = []
            for i in range(nsec):
                s = opt + optsz + 40 * i
                vsize, va, rsize, raw = struct.unpack_from("<IIII", m, s + 8)
                secs.append((va, max(vsize, rsize), raw))

            def off(rva):
                for va, sz, raw in secs:
                    if va <= rva < va + sz:
                        return rva - va + raw
                return None

            def cstr(o):
                e = m.find(b"\0", o, o + 256)
                return m[o:e if e >= 0 else o + 256].decode("latin-1").lower()

            for idx, size, name_off in ((1, 20, 12), (13, 32, 4)):
                rva, = struct.unpack_from("<I", m, dd + 8 * idx)
                o = off(rva) if rva else None
                for _ in range(4096 if o is not None else 0):
                    ent = m[o:o + size]
                    if len(ent) < size or ent == b"\0" * size:
                        break
                    nrva, = struct.unpack_from("<I", ent, name_off)
                    no = off(nrva)
                    if no is not None:
                        out.append(cstr(no))
                    o += size
    except (OSError, ValueError, struct.error):
        pass
    return out


_API_CACHE: dict[str, str] | None = None
_API_CACHE_DIRTY = False


def _api_cache_file() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or _home() / ".cache") / "refrakt/games-api.json"


def _api_cache() -> dict[str, str]:
    global _API_CACHE
    if _API_CACHE is None:
        try:
            _API_CACHE = json.loads(_api_cache_file().read_text())
            if not isinstance(_API_CACHE, dict):
                _API_CACHE = {}
        except (OSError, ValueError):
            _API_CACHE = {}
    return _API_CACHE


def save_api_cache() -> None:
    global _API_CACHE_DIRTY
    if not _API_CACHE_DIRTY or _API_CACHE is None:
        return
    try:
        f = _api_cache_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_API_CACHE))
        os.replace(tmp, f)
        _API_CACHE_DIRTY = False
    except OSError:
        pass


def detect_api(path: str | None) -> str:
    """dx9|dx11|dx12|vulkan|opengl|unknown from the binary's imports/strings
    (cached by path, size and mtime: big exes take a while to search)."""
    global _API_CACHE_DIRTY
    if not path or not _is_file(path):
        return "unknown"
    try:
        st = os.stat(path)
    except OSError:
        return "unknown"
    key = f"{path}\0{st.st_size}\0{st.st_mtime_ns}"
    cache = _api_cache()
    if key not in cache:
        cache[key] = _detect_api(path)
        _API_CACHE_DIRTY = True
    return cache[key]


def _detect_api(path: str) -> str:
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError:
        return "unknown"
    if head == b"\x7fELF":
        try:
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                if m.find(b"libvulkan.so") >= 0:
                    return "vulkan"
                if m.find(b"libGL.so") >= 0 or m.find(b"libGLX") >= 0 or m.find(b"libEGL") >= 0:
                    return "opengl"
        except (OSError, ValueError):
            pass
        return "unknown"
    if head[:2] != b"MZ":
        return "unknown"
    imps = set(pe_imports(path))
    if "unityplayer.dll" in imps:
        # Unity: the renderer lives in UnityPlayer.dll (D3D11 by default on Windows)
        up = os.path.join(os.path.dirname(path), "UnityPlayer.dll")
        found = _pe_strings(up) if _is_file(up) else set()
        if b"d3d11.dll" in found:
            return "dx11"
        for name, api in _PE_APIS:
            if name in found:
                return api
        return "unknown"
    for name, api in _PE_APIS:
        if name.decode() in imps and api != "opengl":
            return api
    # engines that load the API at runtime (LoadLibrary) or link opengl32 only as
    # a fallback: search the file bytes
    found = _pe_strings(path)
    for name, api in _PE_APIS:
        if name in found or name.decode() in imps:
            return api
    return "unknown"


def source_engine_api(idir: str | None, runtime: str) -> str | None:
    """Valve Source / Source 2 games: the renderer is a separate library, so the
    exe tells nothing. Source 1 on Windows/Proton is D3D9 (DXVK: injectable);
    native Linux builds ship DXVK-native (Vulkan) or ToGL (OpenGL). Source 2 under
    Proton defaults to D3D11, native to Vulkan. None if not a Source game."""
    if not idir or not os.path.isdir(idir):
        return None
    base = Path(idir)
    # Source 2: game/bin/<platform>/engine2.dll | libengine2.so
    s2 = base / "game/bin"
    if (s2 / "win64/engine2.dll").is_file() or any(s2.glob("linux*/libengine2.so")):
        if runtime == "native":
            return "vulkan"
        return "dx11" if (s2 / "win64/rendersystemdx11.dll").is_file() else "vulkan"
    # Source 1: bin/ (or bin/win64, bin/x64, bin/linux64) next to the game dirs
    bins = [base / "bin", base / "bin/win64", base / "bin/x64", base / "bin/linux64"]
    has_dll = any((b / "engine.dll").is_file() for b in bins)
    has_so = any((b / "engine.so").is_file() or (b / "engine_client.so").is_file() for b in bins)
    if not (has_dll or has_so):
        return None
    if runtime in ("proton", "wine") and has_dll:
        return "dx9"
    if any((b / "libdxvk_d3d9.so").is_file() for b in bins):
        return "vulkan"
    if any((b / "libtogl.so").is_file() or (b / "libtogl_client.so").is_file() for b in bins):
        return "opengl"
    return "dx9" if has_dll else None


def _pe_strings(path: str) -> set[bytes]:
    """Which of the API DLL names occur in the file (a few case spellings;
    mmap.find is memchr-fast, a case-insensitive regex is not)."""
    found: set[bytes] = set()
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            if len(m) > _PE_SCAN_MAX:
                return found
            for name, _api in _PE_APIS:
                stem = name[:-4]
                for v in (name, name.upper(), stem.upper() + b".dll", stem.capitalize() + b".dll"):
                    if m.find(v) >= 0:
                        found.add(name)
                        break
    except (OSError, ValueError):
        pass
    return found


# --------------------------------------------------------------------------
# Steam
# --------------------------------------------------------------------------

def steam_roots() -> list[Path]:
    h = _home()
    cands = []
    env = os.environ.get("REFRAKT_STEAM_ROOT")
    if env:
        cands += [Path(p) for p in env.split(os.pathsep) if p]
    cands += [h / ".local/share/Steam", h / ".steam/steam",
              h / ".var/app/com.valvesoftware.Steam/.local/share/Steam"]
    out, seen = [], set()
    for c in cands:
        try:
            rp = os.path.realpath(c)
        except OSError:
            continue
        if rp in seen or not os.path.isdir(os.path.join(rp, "steamapps")):
            continue
        seen.add(rp)
        out.append(Path(rp))
    return out


def steam_libraries(root: Path) -> list[Path]:
    libs = [root]
    lf = _read_vdf(root / "steamapps/libraryfolders.vdf")
    for v in (vdf_get(lf, "libraryfolders") or {}).values():
        p = vdf_get(v, "path") if isinstance(v, dict) else None
        if p:
            libs.append(Path(p))
    out, seen = [], set()
    for l in libs:
        rp = os.path.realpath(l)
        if rp not in seen and os.path.isdir(os.path.join(rp, "steamapps")):
            seen.add(rp)
            out.append(Path(rp))
    return out


def steam_art(roots: list[Path], appid: str) -> dict:
    art = {"art": None, "hero": None, "header": None, "logo": None, "icon": None}
    for root in roots:
        lc = root / "appcache/librarycache"
        d = lc / appid
        if d.is_dir():
            found: dict[str, str] = {}
            for dirpath, dirs, files in os.walk(d):
                for fn in files:
                    p = os.path.join(dirpath, fn)
                    found.setdefault(fn, p)
                    if dirpath == str(d) and re.fullmatch(r"[0-9a-f]{40}\.jpg", fn):
                        found.setdefault("__icon", p)
            art["art"] = art["art"] or found.get("library_600x900.jpg") or \
                found.get("library_600x900_2x.jpg") or found.get("library_capsule.jpg")
            art["hero"] = art["hero"] or found.get("library_hero.jpg")
            art["header"] = art["header"] or found.get("library_header.jpg") or found.get("header.jpg")
            art["logo"] = art["logo"] or found.get("logo.png")
            art["icon"] = art["icon"] or found.get("__icon")
        for k, names in (("art", ("library_600x900.jpg", "library_600x900_2x.jpg")),
                         ("hero", ("library_hero.jpg",)), ("header", ("header.jpg",)),
                         ("logo", ("logo.png",)), ("icon", ("icon.jpg",))):
            if art[k] is None:
                for n in names:
                    p = lc / f"{appid}_{n}"
                    if p.is_file():
                        art[k] = str(p)
                        break
    return art


# --- appcache/appinfo.vdf (binary KeyValues; v27 / v28 / v29 with string table) ---

_APPINFO_MAGICS = {0x07564427: 27, 0x07564428: 28, 0x07564429: 29}


def _kv_skip_find(buf: bytes, pos: int, strings: list[str] | None, want: tuple[str, ...]):
    """Walk one binary KV object starting at `pos`; return (value of the nested
    key path `want` or None, position after the object's end marker)."""
    found = None
    depth_path: list[str] = []
    end = len(buf)
    while pos < end:
        t = buf[pos]
        pos += 1
        if t == 0x08:
            if not depth_path:
                return found, pos
            depth_path.pop()
            continue
        if strings is not None:
            idx = int.from_bytes(buf[pos:pos + 4], "little")
            pos += 4
            key = strings[idx] if idx < len(strings) else ""
        else:
            z = buf.index(b"\0", pos)
            key = buf[pos:z].decode("utf-8", "replace")
            pos = z + 1
        if t == 0x00:
            depth_path.append(key.lower())
            continue
        if t == 0x01:
            z = buf.index(b"\0", pos)
            if found is None and tuple(depth_path) + (key.lower(),) == want:
                found = buf[pos:z].decode("utf-8", "replace")
            pos = z + 1
        elif t in (0x02, 0x03, 0x04, 0x06):
            pos += 4
        elif t in (0x07, 0x0A):
            pos += 8
        elif t == 0x05:  # wide string
            while pos + 1 < end and buf[pos:pos + 2] != b"\0\0":
                pos += 2
            pos += 2
        else:
            raise ValueError(f"appinfo: unknown KV type {t}")
    return found, pos


def steam_app_types(root: Path, appids: set[int]) -> dict[int, str]:
    """appid -> lower-case common/type ("game", "application", "tool", ...)
    from <root>/appcache/appinfo.vdf, only for `appids`. {} if unreadable."""
    out: dict[int, str] = {}
    try:
        buf = (root / "appcache/appinfo.vdf").read_bytes()
    except OSError:
        return out
    try:
        magic = int.from_bytes(buf[0:4], "little")
        ver = _APPINFO_MAGICS.get(magic)
        if ver is None:
            return out
        pos = 8
        strings = None
        if ver >= 29:
            st_off = int.from_bytes(buf[8:16], "little")
            pos = 16
            count = int.from_bytes(buf[st_off:st_off + 4], "little")
            strings = buf[st_off + 4:].split(b"\0", count)[:count]
            strings = [x.decode("utf-8", "replace") for x in strings]
        # per app: appid u32, size u32, then `size` bytes: state u32, updated u32,
        # token u64, sha1[20], change u32, (v28+) binary sha1[20], KV
        hdr = 4 + 4 + 8 + 20 + 4 + (20 if ver >= 28 else 0)
        while pos + 8 <= len(buf):
            appid = int.from_bytes(buf[pos:pos + 4], "little")
            if appid == 0:
                break
            size = int.from_bytes(buf[pos + 4:pos + 8], "little")
            body = pos + 8
            nxt = body + size
            if appid in appids:
                typ, _ = _kv_skip_find(buf[body + hdr:nxt], 0, strings, ("appinfo", "common", "type"))
                if typ:
                    out[appid] = typ.lower()
            pos = nxt
    except (ValueError, IndexError):
        pass
    return out


class SteamContext:
    """Steam roots, libraries and per-account localconfig (parsed once)."""

    def __init__(self):
        self.roots = steam_roots()
        self._localcfg: dict[str, dict] = {}
        self._types: dict[int, str] | None = None

    def app_type(self, appid: int, all_ids: set[int]) -> str | None:
        if self._types is None:
            self._types = {}
            for r in self.roots:
                for k, v in steam_app_types(r, all_ids).items():
                    self._types.setdefault(k, v)
        return self._types.get(appid)

    def localconfig(self, root: Path, account: str) -> dict:
        key = f"{root}/{account}"
        if key not in self._localcfg:
            self._localcfg[key] = _read_vdf(root / "userdata" / account / "config/localconfig.vdf")
        return self._localcfg[key]

    def launch_options(self, appid: str, last_owner: str | None) -> str | None:
        accounts: list[tuple[Path, str]] = []
        if last_owner and last_owner.isdigit() and int(last_owner) > STEAM_ID_BASE:
            acc = str(int(last_owner) - STEAM_ID_BASE)
            accounts += [(r, acc) for r in self.roots]
        for r in self.roots:
            try:
                accounts += [(r, e.name) for e in os.scandir(r / "userdata")
                             if e.is_dir() and e.name.isdigit()]
            except OSError:
                pass
        for root, acc in accounts:
            apps = vdf_get(self.localconfig(root, acc), "UserLocalConfigStore", "Software",
                           "Valve", "Steam", "apps")
            if isinstance(apps, dict):
                app = vdf_get(apps, appid)
                if isinstance(app, dict):
                    lo = vdf_get(app, "LaunchOptions")
                    return lo if isinstance(lo, str) else ""
        return None


def discover_steam(ctx: SteamContext | None = None, only_appid: str | None = None) -> list[dict]:
    ctx = ctx or SteamContext()
    out, seen = [], set()
    all_ids = set()
    for root in ctx.roots:
        for lib in steam_libraries(root):
            for acf in (lib / "steamapps").glob("appmanifest_*.acf"):
                tail = acf.stem.split("_", 1)[-1]
                if tail.isdigit():
                    all_ids.add(int(tail))
    for root in ctx.roots:
        for lib in steam_libraries(root):
            sa = lib / "steamapps"
            pattern = f"appmanifest_{only_appid}.acf" if only_appid else "appmanifest_*.acf"
            for acf in sorted(sa.glob(pattern)):
                st = vdf_get(_read_vdf(acf), "AppState") or {}
                appid = str(vdf_get(st, "appid") or acf.stem.split("_", 1)[-1])
                name = vdf_get(st, "name") or f"Steam app {appid}"
                if not appid.isdigit() or appid in seen:
                    continue
                if int(appid) in TOOL_APPIDS or name.startswith(TOOL_PREFIXES) \
                        or re.search(r"(?i)\bsoundtrack\b|\bOST\b", name):
                    continue
                # Steam's own app type (appinfo.vdf): skip tools and applications
                # (Blender, Wallpaper Engine, Lossless Scaling, ...)
                typ = ctx.app_type(int(appid), all_ids)
                if typ in NON_GAME_TYPES or (typ is None and int(appid) in APP_APPIDS):
                    continue
                inst = vdf_get(st, "installdir")
                idir = sa / "common" / inst if inst else None
                try:
                    flags = int(vdf_get(st, "StateFlags") or 0)
                except ValueError:
                    flags = 0
                if not (flags & 4) and not (idir and idir.is_dir()):
                    continue
                seen.add(appid)
                lo = ctx.launch_options(appid, vdf_get(st, "LastOwner"))
                g = {"source": "steam", "id": f"steam_{appid}", "name": name,
                     "command": ["steam", f"steam://rungameid/{appid}"], "launch_kind": "steam",
                     "steam_appid": int(appid),
                     "install_dir": str(idir) if idir and idir.is_dir() else None,
                     "compatdata": (sa / "compatdata" / appid).is_dir(),
                     "launch_options_current": lo}
                g.update(steam_art(ctx.roots, appid))
                out.append(g)
    return out


# --------------------------------------------------------------------------
# Lutris / Heroic
# --------------------------------------------------------------------------

def _lutris_exe(slug: str, configpath: str | None, directory: str | None) -> str | None:
    h = _home()
    for d in (h / ".local/share/lutris/games", h / ".config/lutris/games"):
        for f in ([d / f"{configpath}.yml"] if configpath else []) + sorted(d.glob(f"{slug}-*.yml")):
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            m = re.search(r"^\s*exe:\s*['\"]?(.+?)['\"]?\s*$", text, re.M)
            if not m:
                continue
            exe = os.path.expanduser(m.group(1))
            if not os.path.isabs(exe) and directory:
                exe = os.path.join(directory, exe)
            return exe if _is_file(exe) else None
    return None


def discover_lutris(errors: list[str]) -> list[dict]:
    h = _home()
    db = h / ".local/share/lutris/pga.db"
    if not db.is_file():
        return []
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        con.row_factory = sqlite3.Row
        cols = {r[1] for r in con.execute("PRAGMA table_info(games)")}
        rows = con.execute("SELECT * FROM games WHERE installed = 1").fetchall()
        con.close()
    except sqlite3.Error as e:
        errors.append(f"Lutris: cannot read {db}: {e}")
        return []
    out = []
    for r in rows:
        slug = r["slug"]
        if not slug:
            continue
        runner = r["runner"] or ""
        directory = r["directory"] or None
        cfg = r["configpath"] if "configpath" in cols else None
        art = h / ".local/share/lutris/coverart" / f"{slug}.jpg"
        ban = h / ".local/share/lutris/banners" / f"{slug}.jpg"
        icon = h / ".local/share/icons/hicolor/128x128/apps" / f"lutris_{slug}.png"
        out.append({"source": "lutris", "id": f"lutris_{slug}", "name": r["name"] or slug,
                    "command": ["lutris", f"lutris:rungame/{slug}"], "launch_kind": "lutris",
                    "install_dir": directory, "exe": _lutris_exe(slug, cfg, directory),
                    "runtime_hint": "native" if runner == "linux" else (
                        "wine" if runner in ("wine", "proton") else None),
                    "art": str(art) if art.is_file() else None,
                    "header": str(ban) if ban.is_file() else None,
                    "icon": str(icon) if icon.is_file() else None})
    return out


def discover_heroic(errors: list[str]) -> list[dict]:
    h = _home()
    out = []
    seen = set()
    for f in (h / ".config/legendary/installed.json",
              h / ".config/heroic/legendaryConfig/legendary/installed.json"):
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            errors.append(f"Heroic: cannot read {f}: {e}")
            continue
        for app, v in (data or {}).items():
            if app in seen or not isinstance(v, dict) or v.get("is_dlc"):
                continue
            seen.add(app)
            idir = v.get("install_path")
            exe = os.path.join(idir, v["executable"]) if idir and v.get("executable") else None
            out.append({"source": "heroic", "id": f"heroic_{app}", "name": v.get("title") or app,
                        "command": ["xdg-open", f"heroic://launch/legendary/{app}"],
                        "launch_kind": "heroic", "install_dir": idir,
                        "exe": exe if exe and _is_file(exe) else None,
                        "runtime_hint": "native" if (v.get("platform") or "").lower() == "linux" else "wine"})
    f = h / ".config/heroic/gog_store/installed.json"
    if f.is_file():
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            errors.append(f"Heroic: cannot read {f}: {e}")
            data = {}
        titles = {}
        lib = h / ".config/heroic/gog_store/library.json"
        try:
            for g in json.loads(lib.read_text()).get("games", []):
                titles[str(g.get("app_name"))] = g.get("title")
        except (OSError, ValueError, AttributeError):
            pass
        for v in (data.get("installed") or []) if isinstance(data, dict) else []:
            app = str(v.get("appName") or "")
            if not app or app in seen:
                continue
            seen.add(app)
            idir = v.get("install_path")
            out.append({"source": "heroic", "id": f"heroic_{app}",
                        "name": titles.get(app) or (os.path.basename(idir) if idir else app),
                        "command": ["xdg-open", f"heroic://launch/gog/{app}"],
                        "launch_kind": "heroic", "install_dir": idir, "exe": None,
                        "runtime_hint": "native" if (v.get("platform") or "").lower() == "linux" else "wine"})
    return out


# --------------------------------------------------------------------------
# .desktop entries and Flatpak
# --------------------------------------------------------------------------

def parse_desktop(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    sec = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s
            continue
        if sec != "[Desktop Entry]" or "=" not in s or s.startswith("#"):
            continue
        k, v = s.split("=", 1)
        out.setdefault(k.strip(), v.strip())
    return out


def desktop_exec_argv(exec_line: str) -> list[str]:
    try:
        argv = shlex.split(exec_line)
    except ValueError:
        return []
    return [a for a in argv if not re.fullmatch(r"%[a-zA-Z]", a)]


def _is_game(entry: dict) -> bool:
    cats = [c.strip() for c in entry.get("Categories", "").split(";")]
    return "Game" in cats


def _is_tool(entry: dict, stem: str) -> bool:
    cats = {c.strip() for c in entry.get("Categories", "").split(";")}
    return bool(cats & _TOOL_CATEGORIES) or bool(
        _TOOL_NAME_RE.search(" ".join((stem, entry.get("Name", ""), entry.get("Exec", "")))))


def _hidden(entry: dict) -> bool:
    return entry.get("NoDisplay", "").lower() == "true" or entry.get("Hidden", "").lower() == "true"


def flatpak_export_dirs() -> list[Path]:
    return [*SYSTEM_FLATPAK_EXPORTS, _home() / ".local/share/flatpak/exports/share"]


def flatpak_icon(share: Path, name: str) -> str | None:
    best, best_size = None, -1
    base = share / "icons/hicolor"
    if not base.is_dir():
        return None
    for d in base.iterdir():
        for ext in (".svg", ".png"):
            p = d / "apps" / f"{name}{ext}"
            if p.is_file():
                m = re.match(r"(\d+)x", d.name)
                size = 100000 if d.name == "scalable" else int(m.group(1)) if m else 0
                if size > best_size:
                    best, best_size = str(p), size
    return best


def discover_flatpak() -> list[dict]:
    out, seen = [], set()
    for share in flatpak_export_dirs():
        apps = share / "applications"
        if not apps.is_dir():
            continue
        for f in sorted(apps.glob("*.desktop")):
            try:
                e = parse_desktop(f.read_text(errors="replace"))
            except OSError:
                continue
            app = e.get("X-Flatpak") or f.stem
            if app in seen or _hidden(e) or not (_is_game(e) or app == SOBER):
                continue
            seen.add(app)
            iname = e.get("Icon") or app
            out.append({"source": "flatpak", "id": app.lower(), "flatpak_id": app,
                        "name": e.get("Name") or app, "command": ["flatpak", "run", app],
                        "launch_kind": "direct",
                        "icon": flatpak_icon(share, iname) or iname})
    return out


SYSTEM_APP_DIRS = [Path("/usr/share/applications")]
SYSTEM_FLATPAK_EXPORTS = [Path("/var/lib/flatpak/exports/share")]


def desktop_dirs() -> list[Path]:
    h = _home()
    return [Path(os.environ.get("XDG_DATA_HOME") or h / ".local/share") / "applications",
            h / ".local/share/applications", *SYSTEM_APP_DIRS]


def discover_desktop(listed: dict[str, dict]) -> list[dict]:
    dirs = desktop_dirs()
    out, seen_dirs, seen_files = [], set(), set()
    lutris_listed = any(g["source"] == "lutris" for g in listed.values())
    for d in dirs:
        rd = os.path.realpath(d)
        if rd in seen_dirs or not os.path.isdir(rd):
            continue
        seen_dirs.add(rd)
        for f in sorted(Path(rd).glob("*.desktop")):
            if f.name in seen_files:
                continue
            seen_files.add(f.name)
            try:
                e = parse_desktop(f.read_text(errors="replace"))
            except OSError:
                continue
            if not _is_game(e) or _hidden(e) or e.get("Type", "Application") != "Application":
                continue
            argv = desktop_exec_argv(e.get("Exec", ""))
            if not argv:
                continue
            joined = " ".join(argv)
            prog = os.path.basename(argv[0])
            m = re.search(r"steam://rungameid/(\d+)", joined)
            if m:
                continue  # Steam games come from the Steam library scan only
            elif "flatpak" == prog and RF.flatpak_app_id(argv):
                if RF.flatpak_app_id(argv).lower() in listed:
                    continue
            elif "lutris:" in joined and lutris_listed:
                continue
            elif "heroic://" in joined:
                m2 = re.search(r"heroic://launch/(?:[^/]+/)?([^/\s]+)", joined)
                if m2 and f"heroic_{m2.group(1)}" in listed:
                    continue
            if prog in LAUNCHER_PROGRAMS and len(argv) == 1:
                continue  # the launcher app itself (Steam, Lutris, ...)
            if not m and _is_tool(e, f.stem):
                continue
            if e.get("X-Flatpak"):
                continue  # flatpak exports are handled by discover_flatpak
            pid = RF.profile_id_for_command(argv, {}) or f.stem
            exe = None
            for a in argv:
                b = os.path.basename(a)
                if a.startswith("-") or ("=" in a and not a.startswith("/")) or b in RF._WRAPPERS:
                    continue
                exe = a if os.path.isabs(a) else shutil.which(a)
                break
            icon = e.get("Icon") or None
            out.append({"source": "desktop", "id": sanitize_id(pid), "name": e.get("Name") or f.stem,
                        "command": argv, "launch_kind": "direct", "exe": exe if exe and _is_file(exe) else None,
                        "icon": icon, "desktop_file": str(f)})
    return out


# --------------------------------------------------------------------------
# games.ini
# --------------------------------------------------------------------------

def games_ini_path() -> Path:
    return RF.config_path().parent / "games.ini"


def read_games_ini() -> str:
    try:
        return games_ini_path().read_text()
    except (FileNotFoundError, OSError):
        return ""


def write_games_ini(text: str) -> None:
    p = games_ini_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not text.startswith("# SPDX"):
        text = GAMES_INI_HEADER + ("\n" if text.strip() else "") + text.lstrip("\n")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def games_settings() -> dict[str, dict[str, str]]:
    return {s[5:]: v for s, v in RF.ini_parse(read_games_ini()).items() if s.startswith("game.")}


def discover_custom(settings: dict[str, dict[str, str]]) -> list[dict]:
    out = []
    for gid, s in settings.items():
        if s.get("source") != "custom":
            continue
        try:
            cmd = shlex.split(s.get("command", ""))
        except ValueError:
            cmd = []
        exe = s.get("exe") or None
        if not cmd and exe:
            cmd = [exe]
        if not cmd:
            continue
        out.append({"source": "custom", "id": gid, "name": s.get("name") or gid, "command": cmd,
                    "launch_kind": "direct", "exe": exe,
                    "install_dir": os.path.dirname(exe) if exe else None,
                    "api_hint": s.get("api") or None})
    return out


def game_name_for_id(gid: str | None) -> str | None:
    """Cheap name lookup for session.json: games.ini name, or the Steam appmanifest."""
    if not gid:
        return None
    s = games_settings().get(gid, {})
    if s.get("name"):
        return s["name"]
    if gid.startswith("steam_") and gid[6:].isdigit():
        for root in steam_roots():
            for lib in steam_libraries(root):
                acf = lib / "steamapps" / f"appmanifest_{gid[6:]}.acf"
                if acf.is_file():
                    return vdf_get(_read_vdf(acf), "AppState", "name")
    return None


# --------------------------------------------------------------------------
# analysis: exe, api, runtime, inject policy, mode
# --------------------------------------------------------------------------

def _analyze_files(g: dict) -> None:
    exe = g.get("exe")
    idir = g.get("install_dir")
    cands: list[str] = []
    anticheat: list[str] = []
    ac_complete = True
    if g["source"] in ("steam", "lutris", "heroic") and idir and os.path.isdir(idir) and not exe:
        sd = scan_dir(idir)
        has_elf = any(c[1] == "elf" for c in sd["candidates"])
        proton = g.get("compatdata") or (not has_elf and any(c[1] == "pe" for c in sd["candidates"]))
        if g["source"] == "steam":
            prefer = "pe" if proton else "elf"
        else:
            prefer = "elf" if g.get("runtime_hint") == "native" else "pe"
        cands = rank_candidates(sd["candidates"], prefer,
                                (os.path.basename(idir.rstrip("/")), g.get("name") or ""))
        exe = cands[0] if cands else None
        # the top pick is sometimes a small launcher stub: take the first of the
        # top three whose graphics API is recognisable
        for c in cands[:3]:
            if detect_api(c) != "unknown":
                exe = c
                break
    root = idir or (os.path.dirname(exe) if exe else None)
    if root and os.path.isdir(root):
        anticheat, ac_complete = scan_anticheat(root)
        # an exe picked on its own (UE: <game>/Binaries/Win64/x.exe): anti-cheat
        # folders usually sit next to the top folder, so look at the parents' entries too
        if exe and g["source"] == "custom":
            par = Path(root)
            for _ in range(ANTICHEAT_DEPTH):
                par = par.parent
                if par == par.parent or par == _home() or len(par.parts) <= 3:
                    break
                try:
                    for e in os.scandir(par):
                        lab = _anticheat_label(e.name)
                        if lab and lab not in anticheat:
                            anticheat.append(lab)
                except OSError:
                    break
    g["exe"] = exe
    g["anticheat"] = anticheat
    g["anticheat_complete"] = ac_complete
    api = g.pop("api_hint", None)
    g["api"] = api if api and api != "unknown" else detect_api(exe)
    is_pe = bool(exe) and exe.lower().endswith(".exe")
    src = g["source"]
    if src == "steam":
        # a native ELF main binary wins; else compatdata/<appid> or a .exe = Proton
        g["runtime"] = "native" if exe and not is_pe else (
            "proton" if g.get("compatdata") or is_pe else "native")
    elif src == "flatpak":
        g["runtime"] = "flatpak"
    elif src in ("lutris", "heroic"):
        g["runtime"] = "wine" if is_pe else (g.get("runtime_hint") or "native")
    else:
        g["runtime"] = "wine" if is_pe else "native"
    src_api = source_engine_api(idir, g["runtime"]) if src in ("steam", "custom") else None
    if src_api:
        g["api"] = src_api
        g["engine"] = "source"
    g["candidates"] = cands[:8]


def gl_backend_for(g: dict, settings: dict, zink_ok: bool | None = None) -> tuple[str, str]:
    """('zink'|'native', why) for an analysed game in Inject mode (RF.choose_gl_backend
    with the game's games.ini gl_backend). `zink_ok` None = run RF.zink_check()."""
    s = settings.get(g["id"], {}).get("gl_backend")
    exe = g.get("exe")
    bits = RF.elf_bits(exe) if exe and not exe.lower().endswith(".exe") else None
    verified = RF.zink_verified([exe] if exe else [], g["id"])
    want = (s or "auto").strip().lower()
    check = None
    if bits != 32 and (want == "zink" or (want == "auto" and verified)):
        check = (zink_ok, "checked") if zink_ok is not None else RF.zink_check()
    return RF.choose_gl_backend(s, api=g["api"], bits=bits, verified=verified, check=check)


def inject_supported(api: str, runtime: str, gl: str = "native") -> bool:
    if api == "opengl":
        return gl == "zink"
    if api == "unknown":
        return True
    if api == "vulkan":
        return True
    return api in INJECT_APIS and runtime in ("proton", "wine")


def _blockcheck(g: dict, check: bool, bc_exe) -> tuple[bool, str]:
    cmd = g["command"]
    if any(SOBER in c for c in cmd) or g.get("flatpak_id") == SOBER:
        return False, "refrakt never injects into Sober (Roblox). Overlay mode works."
    if g.get("anticheat"):
        ac = " and ".join(g["anticheat"])
        return False, (f"This game ships {ac}; injecting could get you banned. "
                       "Overlay mode is safe.")
    if not check:
        return True, ""
    env = {"SteamAppId": str(g["steam_appid"])} if g.get("steam_appid") else None
    target = [g["exe"]] if g.get("exe") else ([cmd[0]] if g["source"] == "steam" else list(cmd))
    why = RF.inject_blocked(target, exe=bc_exe, env=env)
    if why is None:
        return True, ""
    return False, f"refrakt's injection blocklist: {why}. Overlay mode is safe."


def finish(g: dict, settings: dict, check: bool, bc_exe=None) -> dict:
    """Fills the policy/mode/launch fields of an analysed game (JSON contract)."""
    allowed, reason = _blockcheck(g, check, bc_exe)
    gl, gl_why = gl_backend_for(g, settings) if g["api"] == "opengl" else ("native", "")
    supported = inject_supported(g["api"], g["runtime"], gl)
    sure = g.get("anticheat_complete", True) and g["api"] != "unknown"
    default = "inject" if allowed and supported and sure else "overlay"
    s = settings.get(g["id"], {})
    mode, forced = default, False
    if s.get("mode") in ("overlay", "inject"):
        mode = s["mode"]
        if mode == "inject" and not allowed:
            mode, forced = "overlay", True
    steam = g["source"] == "steam"
    lo_cur = g.get("launch_options_current") if steam else None
    refrakt = str(RF.SCRIPT_PATH)
    if steam:
        play = ["xdg-open", f"steam://rungameid/{g['steam_appid']}"]
    elif g["launch_kind"] in ("lutris", "heroic"):
        play = list(g["command"])
    else:
        play = [refrakt, "play", "--", *g["command"]]
    out = {
        "id": g["id"], "name": g["name"], "source": g["source"], "command": g["command"],
        "launch_kind": g["launch_kind"], "steam_appid": g.get("steam_appid"),
        "install_dir": g.get("install_dir"), "exe": g.get("exe"), "api": g["api"],
        "runtime": g["runtime"],
        "art": g.get("art"), "hero": g.get("hero"), "header": g.get("header"),
        "logo": g.get("logo"), "icon": g.get("icon"),
        "inject": {"allowed": allowed, "reason": reason, "anticheat": g.get("anticheat", []),
                   "checked": check},
        "inject_supported": supported,
        "mode": mode, "mode_default": default, "mode_forced": forced,
        "preset": s.get("preset", ""),
        "gl_backend": s.get("gl_backend", "auto"),
        "gl_backend_effective": gl if g["api"] == "opengl" else None,
        "remembered": bool(s.get("mode") or s.get("preset") or s.get("gl_backend")),
        "launch_options": STEAM_LAUNCH_OPTIONS if steam else None,
        "launch_options_current": lo_cur,
        "steam_ready": bool(lo_cur and "refrakt" in lo_cur),
        "play_command": play,
        "hints": hints_for_game(g),
    }
    if not g.get("anticheat_complete", True):
        out["inject_note"] = ("The game folder is too big to check completely for anti-cheat "
                              "files, so refrakt suggests Overlay. Use Inject only for "
                              "offline/single-player games.")
    elif g["api"] == "unknown":
        out["inject_note"] = ("Graphics API not detected; Inject mode may or may not work. "
                              "Overlay mode always works.")
    elif not supported and g["api"] == "opengl":
        out["inject_note"] = ("This game uses OpenGL; Inject mode needs Vulkan. It can run OpenGL "
                              "on Vulkan through Mesa Zink: " + gl_why + ". Overlay mode works.")
    elif g["api"] == "opengl" and gl == "zink":
        out["inject_note"] = "OpenGL game: Inject mode runs it through Mesa Zink (OpenGL on Vulkan)."
    elif not supported:
        out["inject_note"] = ("This game uses OpenGL; Inject mode needs Vulkan or DirectX "
                              "(via Proton/Wine). Overlay mode works.")
    if g["launch_kind"] == "lutris":
        out["setup_hint"] = ("In Lutris: right-click the game > Configure > System options > "
                             "Command prefix: `refrakt play --`")
    elif g["launch_kind"] == "heroic":
        out["setup_hint"] = ("In Heroic: open the game's settings > Advanced (or Other) > "
                             "Wrapper command: `refrakt` with arguments `play --`")
    if g.get("candidates"):
        out["candidates"] = g["candidates"]
    if g.get("desktop_file"):
        out["desktop_file"] = g["desktop_file"]
    return out


def discover_all(errors: list[str], settings: dict, ctx: SteamContext | None = None) -> list[dict]:
    """Raw entries from every source (cheap: no exe analysis), deduplicated by id."""
    listed: dict[str, dict] = {}

    def add(items):
        for g in items:
            g["id"] = sanitize_id(g["id"])
            if g["id"] not in listed:
                listed[g["id"]] = g

    for name, fn in (("Steam", lambda: discover_steam(ctx)),
                     ("Lutris", lambda: discover_lutris(errors)),
                     ("Heroic", lambda: discover_heroic(errors)),
                     ("Flatpak", discover_flatpak),
                     ("Custom", lambda: discover_custom(settings))):
        try:
            add(fn())
        except Exception as e:  # noqa: BLE001 - one broken source must not hide the rest
            errors.append(f"{name}: {e}")
    try:
        add(discover_desktop(listed))
    except Exception as e:  # noqa: BLE001
        errors.append(f"Desktop entries: {e}")
    return list(listed.values())


def analyse(raw: list[dict], settings: dict, check: bool) -> list[dict]:
    bc = RF.find_blockcheck() if check else None

    def one(g):
        _analyze_files(g)
        return finish(g, settings, check, bc)

    if len(raw) <= 1:
        return [one(g) for g in raw]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(raw))) as ex:
        return list(ex.map(one, raw))


def scan(check: bool = True) -> dict:
    errors: list[str] = []
    settings = games_settings()
    games = analyse(discover_all(errors, settings), settings, check)
    save_api_cache()
    games.sort(key=lambda g: (g["name"].casefold(), g["id"]))
    return {"games": games, "errors": errors}


def find_game(gid: str, check: bool = True) -> dict | None:
    """Targeted lookup of one game (no full analysis of the others)."""
    gid = sanitize_id(gid)
    errors: list[str] = []
    settings = games_settings()
    if gid.startswith("steam_") and gid[6:].isdigit():
        raw = [g for g in discover_steam(only_appid=gid[6:])]
    else:
        raw = [g for g in discover_all(errors, settings) if sanitize_id(g["id"]) == gid]
    for g in raw:
        g["id"] = sanitize_id(g["id"])
    raw = [g for g in raw if g["id"] == gid]
    if not raw:
        return None
    g = analyse(raw[:1], settings, check)[0]
    save_api_cache()
    return g


# --------------------------------------------------------------------------
# per-game effect hints (data/game_hints.json): the game's own built-in
# effects and whether refrakt's matching effect is worth turning on. Only
# informs: nothing here changes settings (the panel's one-click does that).
# --------------------------------------------------------------------------

HINTS_FILE = "game_hints.json"
REC_ORDER = {"on": 0, "off_unless": 1, "off": 2}
REC_TEXT = {"on": "ok", "off": "off", "off_unless": "off unless"}
_hints_cache: dict[str, dict] = {}


def hints_path() -> Path | None:
    """$REFRAKT_GAME_HINTS, the source tree, then the installed copies."""
    env = os.environ.get("REFRAKT_GAME_HINTS")
    if env:
        return Path(env)
    dirs = [Path(__file__).resolve().parent.parent / "data"]
    if RF is not None:
        dirs.append(RF.data_home() / "refrakt")
    dirs += [Path("/usr/local/share/refrakt"), Path("/usr/share/refrakt")]
    for d in dirs:
        if (d / HINTS_FILE).is_file():
            return d / HINTS_FILE
    return None


def load_hints(path: str | Path | None = None) -> dict:
    """The hints database ({} when missing or broken: hints are optional)."""
    p = Path(path) if path else hints_path()
    if p is None:
        return {}
    key = str(p)
    if key not in _hints_cache:
        try:
            _hints_cache[key] = json.loads(p.read_text())
        except (OSError, ValueError):
            _hints_cache[key] = {}
    return _hints_cache[key]


def _exe_key(s: str | None) -> str:
    """Executable path/name -> the profile-id form (basename, lower case, no .exe)."""
    if not s:
        return ""
    b = os.path.basename(str(s).replace("\\", "/")).lower()
    return b[:-4] if b.endswith(".exe") else b


def detect_engine(install_dir: str | None, exe: str | None = None) -> str | None:
    """Cheap engine guess from the install folder (for games without an entry)."""
    root = Path(install_dir) if install_dir else (Path(exe).parent if exe else None)
    if root is None or not root.is_dir():
        return None
    try:
        entries = {e.name.lower(): e for e in os.scandir(root)}
    except OSError:
        return None
    if entries.keys() & {"hl2.exe", "hl2_linux", "hl2.sh", "hl2_win64.exe"}:
        return "source1"
    if "engine" in entries and entries["engine"].is_dir():
        sub = {n.lower() for n in os.listdir(entries["engine"].path)}
        if "binaries" in sub:
            return "ue4"  # UE4 and UE5 look alike on disk; UE4 defaults are the safer guess
    if entries.keys() & {"unityplayer.dll", "unityplayer.so"}:
        return "unity"
    for n, e in entries.items():
        if n.endswith("_data") and e.is_dir() and os.path.exists(os.path.join(e.path, "globalgamemanagers")):
            return "unity"
    return None


def _feature(v, unverified: bool, source: str) -> dict:
    if v is False or v is None:
        return {"has": False if v is False else None, "off": None, "note": None,
                "unverified": unverified, "source": source}
    if v is True:
        v = {}
    return {"has": v.get("has", True), "off": v.get("off"), "note": v.get("note"),
            "unverified": bool(v.get("unverified", unverified)), "source": source}


def _game_entry(db: dict, appid=None, exe: str | None = None):
    """(key, entry, matched-by) of a game entry: AppID first, then exe name."""
    games = db.get("games", {})
    key, how = None, None
    if appid is not None and str(appid) in games:
        key, how = str(appid), "appid"
    elif exe:
        k = _exe_key(exe)
        key = next((gk for gk, ge in games.items() if k and k in (ge.get("exe") or [])), None)
        how = "exe" if key else None
    if key is None:
        return None, None, None
    entry = dict(games[key])
    if entry.get("same_as") in games:  # e.g. the F.E.A.R. expansions
        base = dict(games[entry["same_as"]])
        base.update({k: v for k, v in entry.items() if k != "same_as"})
        entry = base
    return key, entry, how


def merge_features(engine: dict | None, game: dict | None) -> dict:
    """Engine defaults, then the game's own entries (per feature, the game wins)."""
    out: dict[str, dict] = {}
    game_unv = bool((game or {}).get("unverified"))
    for k, v in ((engine or {}).get("features") or {}).items():
        f = _feature(v, False, "engine")
        f["unverified"] = f["unverified"] or game_unv  # an engine default on an unchecked game is a guess
        out[k] = f
    for k, v in ((game or {}).get("features") or {}).items():
        out[k] = _feature(v, game_unv, "game")
    return out


def recommend(db: dict, features: dict, who: str, overrides: dict | None = None) -> dict:
    """Per refrakt effect: {rec: on|off|off_unless, reason, unless?, note?, feature,
    unverified}. An effect tied to several features (refrakt_ssgi: AO + GI) takes the
    strictest; the game's `recommend` entries replace the derived ones."""
    titles = db.get("feature_titles", {})
    mild = set(db.get("mild_features", []))
    out: dict[str, dict] = {}
    for feat, effects in db.get("feature_effects", {}).items():
        f = features.get(feat)
        if not f or f.get("has") is None:
            continue
        t = titles.get(feat, feat)
        if f["has"] is False:
            r = {"rec": "on", "reason": f"{who} has no built-in {t}"}
        elif feat in mild:  # stacking a light glow / sharpen is fine; say so
            r = {"rec": "on", "reason": f"{who} has its own {t}: keep refrakt's light"
                 + (f" (or turn the game's off: {f['off']})" if f.get("off") else "")}
        elif f.get("off") is False:
            r = {"rec": "off", "reason": f"{who} has its own {t} and it can't be turned off in game"}
        else:
            r = {"rec": "off_unless", "reason": f"{who} has its own {t}",
                 "unless": (f"turn it off in game: {f['off']}" if f.get("off")
                            else "turn it off in game (if it has an option)")}
        if f.get("note"):
            r["note"] = f["note"]
        r.update(feature=feat, unverified=bool(f.get("unverified")))
        for e in effects:
            o = out.get(e)
            if o is None or REC_ORDER[r["rec"]] > REC_ORDER[o["rec"]]:
                out[e] = dict(r)
            elif r["rec"] == o["rec"] != "on":  # same verdict from two features: both apply
                o["reason"] += f"; also its own {t}"
                if r.get("unless"):
                    o["unless"] = f"{o['unless']}; and {r['unless']}" if o.get("unless") else r["unless"]
                o["unverified"] = o["unverified"] or r["unverified"]
    for e, o in (overrides or {}).items():
        if o.get("rec") in REC_ORDER:
            out[e] = {"rec": o["rec"], "reason": o.get("reason", ""), "feature": None,
                      "unverified": bool(o.get("unverified", False))}
            if o.get("unless"):
                out[e]["unless"] = o["unless"]
    return out


def lookup_hints(appid=None, exe: str | None = None, install_dir: str | None = None,
                 engine: str | None = None, name: str | None = None, db: dict | None = None) -> dict | None:
    """Hints for one game: by Steam AppID, else executable name, else the engine
    (given, from an engine exe name, or detected in the install folder). None when
    nothing is known."""
    db = load_hints() if db is None else db
    if not db:
        return None
    key, entry, how = _game_entry(db, appid, exe)
    engines = db.get("engines", {})
    if entry is not None:
        ekey = entry.get("engine")
        if ekey is None and not entry.get("engine_name"):  # listed, engine unknown: look on disk
            ekey = detect_engine(install_dir, exe)
            if ekey:
                entry = {**entry, "engine": ekey, "engine_unverified": True}
    else:
        k = _exe_key(exe)
        ekey = (engine or next((ek for ek, ev in engines.items() if k and k in (ev.get("exe") or [])), None)
                or detect_engine(install_dir, exe))
        if ekey not in engines:
            return None
    eng = engines.get(ekey) if ekey else None
    who = (entry or {}).get("name") or name or (f"{eng['name']} games" if eng else "This game")
    features = merge_features(eng, entry)
    return {
        "matched": how or "engine",
        "key": key,
        "name": (entry or {}).get("name") or name,
        "engine": ekey,
        "engine_name": (entry or {}).get("engine_name") or (eng or {}).get("name") or "unknown",
        "engine_unverified": bool(entry is None or entry.get("engine_unverified")),
        "config": (eng or {}).get("config"),
        "unverified": entry is None or bool(entry.get("unverified")),
        "features": features,
        "effects": recommend(db, features, who, (entry or {}).get("recommend")),
        # post-mode upscaling hint {filter, render_scale, reason} (refrakt run; docs/upscale.md)
        "upscale": (entry or {}).get("upscale") or (eng or {}).get("upscale"),
    }


def hints_for_game(g: dict) -> dict | None:
    """Hints for an analysed game (never raises)."""
    try:
        return lookup_hints(g.get("steam_appid"), g.get("exe") or g.get("id"), g.get("install_dir"),
                            "source1" if g.get("engine") == "source" else None, g.get("name"))
    except Exception:  # noqa: BLE001 - hints never break the game list
        return None


def hints_for_id(gid: str | None) -> tuple[str | None, dict | None]:
    """(game name, hints) for a profile id (steam_<AppID> or an exe name); cheap."""
    if not gid:
        return None, None
    appid = gid[6:] if gid.startswith("steam_") and gid[6:].isdigit() else None
    name = game_name_for_id(gid)
    idir = None
    if appid:
        for root in steam_roots():
            for lib in steam_libraries(root):
                acf = lib / "steamapps" / f"appmanifest_{appid}.acf"
                inst = vdf_get(_read_vdf(acf), "AppState", "installdir") if acf.is_file() else None
                if inst:
                    idir = str(lib / "steamapps" / "common" / inst)
    return name, lookup_hints(appid, None if appid else gid, idir, name=name)


def hint_warnings(gid: str | None, chain: list[str], preset: str | None = None) -> list[str]:
    """Log lines for effects in `chain` that the hints mark off / off_unless."""
    name, h = hints_for_id(gid)
    if not h:
        return []
    src = f"preset '{preset}'" if preset else "the current look"
    out = []
    for e in chain:
        r = h["effects"].get(e)
        if not r or r["rec"] == "on":
            continue
        tail = f"; fine if you {r['unless']}" if r["rec"] == "off_unless" and r.get("unless") else ""
        unv = " (unverified hint)" if r.get("unverified") else ""
        out.append(f"hint: {src} enables {e}, not recommended for {name or h.get('name') or gid} "
                   f"({r['reason']}){tail}{unv}. Left as is; see `refrakt games info {gid}`")
    return out


def print_hints(h: dict | None) -> None:
    if not h:
        print("  hints:    none known for this game (data/game_hints.json)")
        return
    guess = h["matched"] == "engine"
    print(f"  engine:   {h['engine_name']}" + ("  (detected; engine defaults)" if guess else "")
          + ("  [engine unverified]" if h["engine_unverified"] and not guess else ""))
    titles = load_hints().get("feature_titles", {})
    feats = h["features"]
    if feats:
        print("  built-in effects:")
        for k in titles:
            f = feats.get(k)
            if not f:
                continue
            has = {True: "yes", False: "no", None: "?"}[f["has"]]
            off = ""
            if f["has"]:
                off = ("can't be turned off" if f.get("off") is False else
                       f"off: {f['off']}" if f.get("off") else "off: unknown")
            extra = "; ".join(x for x in (off, f.get("note") or "") if x)
            print(f"    {titles[k]:<50} {has:<4}{extra}" + ("  [unverified]" if f["unverified"] else ""))
    if h.get("config"):
        print(f"  engine config: {h['config']}")
    if h["effects"]:
        print("  refrakt effects for this game:")
        for e, r in sorted(h["effects"].items(), key=lambda x: (-REC_ORDER[x[1]["rec"]], x[0])):
            t = REC_TEXT[r["rec"]]
            if r["rec"] == "off_unless" and r.get("unless"):
                t += f" you {r['unless']}"
            print(f"    {e:<22} {t}. {r['reason']}" + ("  [unverified]" if r.get("unverified") else ""))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _fail(msg: str, code: int = 2) -> int:
    print(f"refrakt: {msg}", file=sys.stderr)
    return code


def _table(games: list[dict]) -> None:
    rows = [("NAME", "ID", "SOURCE", "API", "RUNTIME", "MODE", "INJECT")]
    for g in games:
        inj = "ok" if g["inject"]["allowed"] and g["inject_supported"] else (
            "blocked" if not g["inject"]["allowed"] else "unsupported")
        rows.append((g["name"][:40], g["id"], g["source"], g["api"], g["runtime"],
                     g["mode"] + ("*" if g["remembered"] else ""), inj))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())


def cmd_list(a) -> int:
    res = scan(check=not a.no_check)
    if a.json:
        _print_json(res)
        return 0
    if not res["games"]:
        print("No games found.")
    else:
        _table(res["games"])
        print("\n* = remembered setting (games.ini)")
    for e in res["errors"]:
        print(f"refrakt: {e}", file=sys.stderr)
    return 0


def _show_one(g: dict, as_json: bool) -> None:
    if as_json:
        _print_json(g)
        return
    print(f"{g['name']}  ({g['id']}, {g['source']})")
    print(f"  command:  {shlex.join(g['command'])}")
    if g.get("exe"):
        print(f"  exe:      {g['exe']}")
    print(f"  api:      {g['api']}   runtime: {g['runtime']}" +
          (f"   gl_backend: {g.get('gl_backend', 'auto')} -> {g.get('gl_backend_effective')}"
           if g['api'] == 'opengl' else ""))
    print(f"  mode:     {g['mode']}" + (" (inject is blocked)" if g["mode_forced"] else "")
          + (f"   preset: {g['preset']}" if g["preset"] else ""))
    print(f"  inject:   {'allowed' if g['inject']['allowed'] else 'not allowed: ' + g['inject']['reason']}")
    if g.get("launch_options"):
        print(f"  Steam launch options: {g['launch_options']}"
              + ("  (set)" if g["steam_ready"] else "  (not set yet)"))
    if g.get("setup_hint"):
        print(f"  {g['setup_hint']}")


def cmd_add(a) -> int:
    p = Path(os.path.expanduser(a.path)).resolve()
    cands: list[str] = []
    if p.is_dir():
        sd = scan_dir(p)
        has_elf = any(c[1] == "elf" for c in sd["candidates"])
        cands = rank_candidates(sd["candidates"], "elf" if has_elf else "pe", (p.name,))
        if a.exe:
            e = Path(os.path.expanduser(a.exe))
            e = e if e.is_absolute() else p / e
            if not e.is_file():
                return _fail(f"The executable {e} does not exist.")
            exe = str(e.resolve())
        elif not cands:
            return _fail("No game executable found in this folder.")
        else:
            exe = cands[0]
        default_name = p.name
    elif p.is_file():
        exe = str(a.exe and Path(os.path.expanduser(a.exe)).resolve() or p)
        default_name = Path(exe).stem
    else:
        return _fail(f"{a.path} does not exist.")
    is_pe = exe.lower().endswith(".exe")
    if not is_pe and not _is_elf(exe):
        return _fail(f"{exe} is not a Windows .exe or a Linux program.")
    if is_pe:
        cmd = ["umu-run", exe] if shutil.which("umu-run") else ["wine", exe]
    else:
        cmd = [exe]
    gid = sanitize_id(Path(exe).name[:-4] if is_pe else Path(exe).name)
    name = a.name or prettify(default_name)
    api = detect_api(exe)
    text = read_games_ini()
    sec = f"game.{gid}"
    for k, v in (("source", "custom"), ("name", name), ("command", shlex.join(cmd)),
                 ("exe", exe), ("api", api)):
        text = RF.ini_set(text, sec, k, v)
    write_games_ini(text)
    settings = games_settings()
    raw = discover_custom({gid: settings[gid]})
    g = analyse(raw, settings, True)[0]
    g["candidates"] = cands[:8]
    if a.json:
        _print_json(g)
    else:
        print(f"Added {name} ({gid}).")
        _show_one(g, False)
        if len(cands) > 1:
            print("  other executables found (use --exe to pick one):")
            for c in cands[1:8]:
                print(f"    {c}")
    return 0


def cmd_set(a) -> int:
    gid = sanitize_id(a.id)
    g = find_game(gid, check=True)
    text = read_games_ini()
    if g is None and f"game.{gid}" not in RF.ini_parse(text):
        return _fail(f"Unknown game '{a.id}' (see `refrakt games list`).")
    if a.mode == "inject" and g is not None and not g["inject"]["allowed"]:
        return _fail(f"Inject mode is not available for {g['name']}: {g['inject']['reason']}", 3)
    glb = getattr(a, "gl_backend", None)
    ups, rsc = getattr(a, "upscaler", None), getattr(a, "render_scale", None)
    if a.mode is None and a.preset is None and glb is None and ups is None and rsc is None:
        return _fail("Nothing to set: use --mode overlay|inject, --preset NAME, --gl-backend, "
                     "--upscaler and/or --render-scale.")
    if rsc not in (None, "") and RF.parse_render_scale(rsc) is None:
        return _fail(f"--render-scale: expected 1..{RF.RENDER_SCALE_MAX:g} or a percentage, got {rsc!r}")
    sec = f"game.{gid}"
    if a.mode:
        text = RF.ini_set(text, sec, "mode", a.mode)
    # Overlay-mode upscaling per game ('' / auto clears it back to refrakt.ini [upscale])
    for key, v in (("upscaler", ups), ("render_scale", rsc)):
        if v is None:
            continue
        if v in ("", "auto"):
            text = RF.ini_remove_key(text, sec, key)
            if sec not in RF.ini_parse(text):
                text = RF.ini_set(text, sec, "mode", g["mode"] if g else "overlay")
        else:
            text = RF.ini_set(text, sec, key, v)
    if glb == "auto":
        text = RF.ini_remove_key(text, sec, "gl_backend")
        if sec not in RF.ini_parse(text):
            text = RF.ini_set(text, sec, "mode", g["mode"] if g else "overlay")
    elif glb:
        text = RF.ini_set(text, sec, "gl_backend", glb)
    if a.preset is not None:
        if a.preset == "":
            text = RF.ini_remove_key(text, sec, "preset")
            if f"game.{gid}" not in RF.ini_parse(text):
                text = RF.ini_set(text, sec, "mode", g["mode"] if g else "overlay")
        else:
            if RF.find_preset(a.preset) is None:
                avail = ", ".join(RF.list_presets()) or "none"
                return _fail(f"Preset '{a.preset}' not found (available: {avail}).")
            text = RF.ini_set(text, sec, "preset", a.preset)
    write_games_ini(text)
    g = find_game(gid, check=True) if g is not None else None
    if a.json and g is not None:
        _print_json(g)
    elif g is not None:
        print(f"{g['name']}: mode {g['mode']}" + (f", preset {g['preset']}" if g["preset"] else "") +
              (f", gl_backend {g['gl_backend']} (-> {g['gl_backend_effective']})" if g["api"] == "opengl" else ""))
    else:
        print(f"{gid}: saved")
    return 0


def cmd_remove(a) -> int:
    gid = sanitize_id(a.id)
    text = read_games_ini()
    sec = f"game.{gid}"
    secs = RF.ini_parse(text)
    if sec not in secs:
        return _fail(f"No saved settings for '{a.id}'.")
    custom = secs[sec].get("source") == "custom"
    write_games_ini(RF.ini_remove_section(text, sec))
    print(f"Removed {secs[sec].get('name') or gid}." if custom else f"Forgot the settings for {gid}.")
    return 0


def cmd_show(a) -> int:
    g = find_game(a.id, check=not a.no_check)
    if g is None:
        return _fail(f"Unknown game '{a.id}' (see `refrakt games list`).")
    _show_one(g, a.json)
    return 0


def cmd_info(a) -> int:
    """`refrakt games info GAME`: the game plus its effect hints. GAME is an id or
    (part of) a name; a Steam AppID or exe name that is not installed still shows hints."""
    g = find_game(a.id, check=not a.no_check)
    if g is None:
        q = a.id.casefold()
        games = scan(check=not a.no_check)["games"]
        hits = [x for x in games if x["name"].casefold() == q] or [x for x in games if q in x["name"].casefold()]
        if len(hits) > 1:
            return _fail(f"'{a.id}' matches several games: " + ", ".join(f"{x['name']} ({x['id']})" for x in hits[:8]))
        g = hits[0] if hits else None
    if g is None:
        gid = f"steam_{a.id}" if a.id.isdigit() else sanitize_id(a.id)
        name, h = hints_for_id(gid)
        if h is None:
            return _fail(f"Unknown game '{a.id}' (see `refrakt games list`).")
        if a.json:
            _print_json({"id": gid, "name": name or h.get("name"), "hints": h})
        else:
            print(f"{name or h.get('name') or gid}  ({gid}, not installed)")
            print_hints(h)
        return 0
    if a.json:
        _print_json(g)
        return 0
    _show_one(g, False)
    print_hints(g.get("hints"))
    return 0


def _detached(argv: list[str]) -> None:
    subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def cmd_launch(a) -> int:
    g = find_game(a.id, check=False)
    if g is None:
        return _fail(f"Unknown game '{a.id}' (see `refrakt games list`).")
    if g["launch_kind"] == "steam":
        if not g["steam_ready"]:
            print(f"{g['name']} needs a one-time setup in Steam:\n"
                  f"  Steam > right-click {g['name']} > Properties > Launch options:\n"
                  f"    {STEAM_LAUNCH_OPTIONS}\n"
                  "Then start it from here (or from Steam) again.")
            return 4
        if a.dry_run:
            print(shlex.join(g["play_command"]))
            return 0
        _detached(g["play_command"])
        print(f"Starting {g['name']} through Steam.")
        return 0
    if g["launch_kind"] in ("lutris", "heroic"):
        print(g.get("setup_hint", ""))
        if a.dry_run:
            print(shlex.join(g["play_command"]))
            return 0
        _detached(g["play_command"])
        return 0
    return play(g["command"], mode=None, preset=None, dry_run=a.dry_run)


def play(cmd: list[str], *, mode: str | None, preset: str | None, dry_run: bool,
         gl_backend: str | None = None, with_: list[str] | None = None,
         without: list[str] | None = None) -> int:
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        return _fail("usage: refrakt play [--mode overlay|inject] [--preset NAME] -- <command ...>")
    gid = RF.profile_id_for_command(cmd)
    s = games_settings().get(sanitize_id(gid), {}) if gid else {}
    mode = mode or s.get("mode") or "overlay"
    if mode not in ("overlay", "inject"):
        mode = "overlay"
    preset = s.get("preset", "") if preset is None else preset
    if mode == "inject":
        why = RF.inject_blocked(cmd)
        if why is not None:
            name = s.get("name") or gid or cmd[0]
            print(f"refrakt: {name} can't use Inject mode ({why}). "
                  "Starting it in Overlay mode instead.", file=sys.stderr)
            mode = "overlay"
    sub = ["run" if mode == "overlay" else "inject"]
    if preset:
        sub += ["--preset", preset]
        for w in with_ or []:
            sub += ["--with", w]
        for w in without or []:
            sub += ["--without", w]
    if mode == "overlay":  # games.ini per-game post-mode upscaling (docs/upscale.md)
        if s.get("upscaler") in RF.UPSCALE_CHOICES:
            sub += ["--upscaler", s["upscaler"]]
        if RF.parse_render_scale(s.get("render_scale")) is not None:
            sub += ["--render-scale", str(RF.parse_render_scale(s["render_scale"]))]
    if gl_backend and mode == "inject":
        sub += ["--gl-backend", gl_backend]
    if dry_run:
        sub.append("--dry-run")
        print(f"# refrakt play: id={gid or '-'} mode={mode} preset={preset or '-'}")
    sub += ["--", *cmd]
    a = RF.make_parser().parse_args(RF.normalize_run_argv(sub))
    return RF.cmd_run(a) if mode == "overlay" else RF.cmd_inject(a)


def cmd_play(a) -> int:
    return play(list(a.cmd), mode=a.mode, preset=a.preset, dry_run=a.dry_run,
                gl_backend=getattr(a, "gl_backend", None),
                with_=getattr(a, "with_", None), without=getattr(a, "without", None))


# --------------------------------------------------------------------------
# dlss5 status (read-only view of the dlssnr-helper shared memory header)
# --------------------------------------------------------------------------

DLSS5_MAGIC = 0x32524E47  # 'GNR2'
DLSS5_VERSION = 19
DLSS5_OFF_HEARTBEAT = 32
DLSS5_OFF_STATE = 176
DLSS5_OFF_REASON = 260
DLSS5_REASON_BYTES = 192
DLSS5_STATES = {0: "starting", 1: "no_vulkan", 2: "no_binaries", 3: "model_failed",
                4: "running", 5: "stopped"}


def dlss5_channel() -> str:
    for v in ("REFRAKT_DLSS5_SHM", "DLSSNR_SHM"):
        if os.environ.get(v):
            return os.environ[v]
    uid = os.environ.get("DLSSNR_UID") or str(os.getuid())
    return f"/tmp/dlssnr-{uid}/shm.bin"


def _read_header(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read(DLSS5_OFF_REASON + DLSS5_REASON_BYTES)
    except OSError:
        return None


def dlss5_agent_dir() -> str:
    """refraktd's DLSS5 auto-start directory (daemon/include/dlss5_agent_proto.h)."""
    return os.environ.get("REFRAKT_DLSS5_AGENT_DIR") or f"/tmp/refrakt-{os.getuid()}/dlss5"


def dlss5_agent_status(now=None) -> dict:
    """refraktd's auto-start state: alive = refraktd wrote agent.status in the last 10 s."""
    out = {"alive": False, "state": "", "message": "", "owned": False, "auto_start": True}
    try:
        with open(os.path.join(dlss5_agent_dir(), "agent.status"), encoding="utf-8") as f:
            kv = dict(l.rstrip("\n").split("=", 1) for l in f if "=" in l)
    except OSError:
        return out
    try:
        age = (time.time() if now is None else now) - float(kv.get("time", "0"))
    except ValueError:
        age = 1e9
    out.update(alive=age < 10, state=kv.get("state", ""), message=kv.get("message", ""),
               owned=kv.get("owned", "0") not in ("", "0"), auto_start=kv.get("auto_start", "1") != "0")
    if not out["alive"]:
        out["state"] = ""
    return out


def dlss5_status(sleep=time.sleep) -> dict:
    helper = shutil.which("dlssnr-helper")
    if not helper:
        loc = _home() / ".local/bin/dlssnr-helper"
        helper = str(loc) if loc.is_file() and os.access(loc, os.X_OK) else None
    ch = dlss5_channel()
    out = {"installed": helper is not None, "helper": helper, "channel": ch,
           "channel_present": os.path.isfile(ch), "state": "absent", "alive": False,
           "reason": "", "message": ""}
    h = _read_header(ch) if out["channel_present"] else None
    if h is not None and len(h) >= DLSS5_OFF_STATE + 4:
        magic, ver = struct.unpack_from("<II", h, 0)
        if magic != DLSS5_MAGIC or ver != DLSS5_VERSION:
            out["state"] = "bad_version"
            out["channel_version"] = ver if magic == DLSS5_MAGIC else None
        else:
            out["state"] = DLSS5_STATES.get(struct.unpack_from("<I", h, DLSS5_OFF_STATE)[0], "starting")
            if len(h) >= DLSS5_OFF_REASON:
                out["reason"] = h[DLSS5_OFF_REASON:DLSS5_OFF_REASON + DLSS5_REASON_BYTES] \
                    .split(b"\0", 1)[0].decode("utf-8", "replace").strip()
            hb1 = struct.unpack_from("<I", h, DLSS5_OFF_HEARTBEAT)[0]
            sleep(0.3)
            h2 = _read_header(ch)
            out["alive"] = bool(h2 and len(h2) >= 36 and
                                struct.unpack_from("<I", h2, DLSS5_OFF_HEARTBEAT)[0] != hb1)
    ag = out["auto"] = dlss5_agent_status()
    st, why = out["state"], out["reason"]
    tail = f": {why}" if why else ""
    if st == "running" and out["alive"]:
        msg = "DLSS5 helper is running"
    elif st == "bad_version":
        msg = ("DLSS5 helper version does not match this refrakt "
               f"(channel version {out.get('channel_version')}, need {DLSS5_VERSION}): update dlssnr-helper")
    elif st == "no_vulkan" and out["alive"]:
        msg = f"DLSS5 helper found no usable Vulkan GPU{tail}"
    elif st == "no_binaries" and out["alive"]:
        msg = f"DLSS5 helper is missing NVIDIA's DLSS binaries{tail}"
    elif st == "model_failed" and out["alive"]:
        msg = f"DLSS5 helper could not load its model{tail}"
    elif st == "starting" and out["alive"]:
        msg = "DLSS5 helper is starting"
    elif ag["state"] == "starting":
        msg = "DLSS5 helper is starting (refrakt starts it while dlss5 is in the chain)"
    elif ag["state"] in ("failed", "missing"):
        msg = f"DLSS5 helper failed: {ag['message']}"
    elif (out["installed"] or out["channel_present"]) and ag["alive"] and ag["auto_start"]:
        msg = "DLSS5 helper is installed; refrakt starts it automatically when dlss5 is in the chain"
    elif out["installed"] or out["channel_present"]:
        msg = "DLSS5 helper is installed but not running: start it with `dlssnr-helper start`"
    else:
        msg = "DLSS5 helper not installed (optional, see docs/dlss5.md)"
    out["message"] = msg
    return out


def cmd_dlss5(a) -> int:
    st = dlss5_status()
    if a.json:
        _print_json(st)
    else:
        print(st["message"])
        print(f"  helper:  {st['helper'] or '-'}\n  channel: {st['channel']}"
              f" ({'present' if st['channel_present'] else 'absent'})\n"
              f"  state:   {st['state']}{' (heartbeat alive)' if st['alive'] else ''}")
        print(f"  auto:    {dlss5_auto_line(st['auto'])}")
    return 0


def dlss5_auto_line(ag: dict) -> str:
    """refraktd's auto-start agent in one line (`refrakt dlss5 status`)."""
    if not ag.get("alive"):
        return "refraktd not running (nothing starts the helper automatically)"
    if not ag.get("auto_start", True):
        return "off ([dlss5] auto_start = false)"
    line = ag.get("state") or "?"
    if ag.get("message"):
        line += f": {ag['message']}"
    if ag.get("owned"):
        line += " (started by refraktd)"
    return line


# --------------------------------------------------------------------------
# argparse
# --------------------------------------------------------------------------

def add_parser(sub) -> None:
    g = sub.add_parser("games", help="installed games (Steam, Lutris, Heroic, Flatpak, custom): "
                                     "list, add, per-game mode/preset, launch")
    gs = g.add_subparsers(dest="games_command", required=True)
    l = gs.add_parser("list", help="scan installed games")
    l.add_argument("--json", action="store_true")
    l.add_argument("--no-check", action="store_true", help="skip the injection blocklist check")
    ad = gs.add_parser("add", help="add a game from a folder or an executable")
    ad.add_argument("path")
    ad.add_argument("--name")
    ad.add_argument("--exe", help="the executable inside the folder (default: detected)")
    ad.add_argument("--json", action="store_true")
    st = gs.add_parser("set", help="remember overlay/inject mode and preset for a game")
    st.add_argument("id")
    st.add_argument("--mode", choices=("overlay", "inject"))
    st.add_argument("--preset", metavar="NAME", help="preset name ('' clears it)")
    st.add_argument("--gl-backend", choices=("auto", "native", "zink"),
                    help="OpenGL games in Inject mode: Mesa Zink (OpenGL on Vulkan) or the native "
                         "driver; auto = Zink only for verified games (docs/zink.md)")
    st.add_argument("--upscaler", choices=("",) + RF.UPSCALE_CHOICES,
                    help="Overlay mode: gamescope upscaler for this game ('' or auto = refrakt.ini "
                         "[upscale], docs/upscale.md)")
    st.add_argument("--render-scale", metavar="S",
                    help="Overlay mode: render at output / S (1, 1.5, 2 or '67%%'; '' clears)")
    st.add_argument("--json", action="store_true")
    rm = gs.add_parser("remove", help="remove a custom game / forget a game's settings")
    rm.add_argument("id")
    sh = gs.add_parser("show", help="one game")
    sh.add_argument("id")
    sh.add_argument("--json", action="store_true")
    sh.add_argument("--no-check", action="store_true")
    inf = gs.add_parser("info", help="one game with its effect hints (built-in effects, what to turn off)")
    inf.add_argument("id", help="game id, AppID or (part of) the name")
    inf.add_argument("--json", action="store_true")
    inf.add_argument("--no-check", action="store_true")
    la = gs.add_parser("launch", help="start a game with its remembered mode/preset")
    la.add_argument("id")
    la.add_argument("-n", "--dry-run", action="store_true")

    p = sub.add_parser("play", help="launcher wrapper: run a game with its remembered mode/preset "
                                    "(Steam launch options: refrakt play -- %%command%%)")
    p.add_argument("--mode", choices=("overlay", "inject"))
    p.add_argument("--preset", metavar="NAME")
    p.add_argument("--with", dest="with_", action="append", metavar="PARTS",
                   help="with --preset: switch on optional parts (e.g. ssgi,dlss5)")
    p.add_argument("--without", action="append", metavar="PARTS",
                   help="with --preset: leave optional parts out")
    p.add_argument("--gl-backend", choices=("auto", "native", "zink"),
                   help="Inject mode, OpenGL games: Mesa Zink or the native driver (default: games.ini)")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.add_argument("cmd", nargs=argparse.REMAINDER)

    d = sub.add_parser("dlss5", help="optional DLSS5 helper (dlssnr-helper) status")
    d.add_argument("action", choices=("status",), nargs="?", default="status")
    d.add_argument("--json", action="store_true")


def main(a: argparse.Namespace, rf) -> int:
    bind(rf)
    if a.command == "play":
        return cmd_play(a)
    if a.command == "dlss5":
        return cmd_dlss5(a)
    return {"list": cmd_list, "add": cmd_add, "set": cmd_set, "remove": cmd_remove,
            "show": cmd_show, "info": cmd_info, "launch": cmd_launch}[a.games_command](a)

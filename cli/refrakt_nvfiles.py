# SPDX-License-Identifier: MIT-0
"""`refrakt nvidia-files`: find NVIDIA's runtime DLLs in the user's installed games and keep a
local copy for refrakt features that need them.

refrakt never ships or downloads NVIDIA files. This module only reads the user's own game
folders (read-only: nothing in a game folder is ever written, renamed or deleted) and copies
the newest copy of each file into refrakt's store:

    ~/.local/share/refrakt/nvidia/<component>/<version>/<file> + manifest.json (sha256)

  refrakt nvidia-files scan [--all] [--json]   newest copy of each component and its game
  refrakt nvidia-files get <component|all>     copy the newest copy into the store
  refrakt nvidia-files status [--json]         store contents and what each file unlocks

Versions come from the DLL's PE version resource (pure Python, no wine). Which games are known
to ship a file, and the minimum recommended version per component, are in
data/nvidia_sources.json. Docs: docs/nvidia-files.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

RF = None  # the refrakt CLI module (bound by bind(); optional)


def bind(rf):
    global RF
    RF = rf
    return sys.modules[__name__]


def _data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")


def store_dir() -> Path:
    return Path(os.environ.get("REFRAKT_NVIDIA_STORE") or _data_home() / "refrakt/nvidia")


def inbox_dir() -> Path:
    """Where the user can drop files by hand (scanned like a game folder)."""
    return store_dir() / "inbox"


def framewarp_files_dir() -> Path:
    return _data_home() / "refrakt/framewarp/files"


SOURCES_FILE = "nvidia_sources.json"
MANIFEST = "manifest.json"

# component -> (file name, label, aliases)
COMPONENTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "dlss": ("nvngx_dlss.dll", "DLSS Super Resolution", ("sr",)),
    "dlssd": ("nvngx_dlssd.dll", "DLSS Ray Reconstruction", ("rr",)),
    "dlssg": ("nvngx_dlssg.dll", "DLSS Frame Generation", ("fg",)),
    "latewarp": ("nvngx_latewarp.dll", "Reflex 2 Frame Warp", ("framewarp", "reflex2")),
    "dlssnr": ("nvngx_dlssnr.dll", "DLSS 5 Neural Rendering", ("dlss5", "nr")),
}
STREAMLINE = "streamline"  # sl.*.dll set (Streamline plugins), kept as one set per game folder
STREAMLINE_LABEL = "Streamline plugins"
FILE_TO_COMPONENT = {f: c for c, (f, _, _) in COMPONENTS.items()}
ALL_COMPONENTS = list(COMPONENTS) + [STREAMLINE]

# What each stored file unlocks in refrakt (status / panel).
UNLOCKS = {
    "dlss": "reference copy: Proton games already get the driver's newest DLSS through "
            "PROTON_ENABLE_NGX_UPDATER and the DLSS overrides refrakt sets",
    "dlssd": "reference copy (same as DLSS Super Resolution); refrakt's own dlss_dlaa effect uses the "
             "Linux driver's built-in Ray Reconstruction",
    "dlssg": "reference copy (same as DLSS Super Resolution)",
    "latewarp": "`refrakt framewarp install`: Reflex 2 Frame Warp in Proton DX12 games",
    "dlssnr": "DLSS 5: stored for your own DLSS5 helper setup (docs/dlss5.md); refrakt does not run "
              "it by itself yet",
    STREAMLINE: "reference copy (the Frame Warp add-on uses the game's own Streamline)",
}

WALK_CAP = 400_000  # directory entries per game folder
SKIP_DIRS = {"__pycache__", ".git", "shadercache", "compatdata", "steamapps"}


def label(comp: str) -> str:
    return STREAMLINE_LABEL if comp == STREAMLINE else COMPONENTS[comp][1]


def file_of(comp: str) -> str:
    return "sl.*.dll" if comp == STREAMLINE else COMPONENTS[comp][0]


def resolve_component(name: str) -> str | None:
    n = name.lower().strip()
    if n in COMPONENTS or n == STREAMLINE:
        return n
    if n in ("sl", "streamline"):
        return STREAMLINE
    if n in FILE_TO_COMPONENT:
        return FILE_TO_COMPONENT[n]
    for c, (_, _, al) in COMPONENTS.items():
        if n in al:
            return c
    return None


# --------------------------------------------------------------------------
# PE version resource
# --------------------------------------------------------------------------

RT_VERSION = 16
_FIXED_SIG = b"\xbd\x04\xef\xfe"


class _PE:
    def __init__(self, f):
        self.f = f
        f.seek(0)
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            raise ValueError("not an MZ file")
        (lfanew,) = struct.unpack_from("<I", dos, 0x3C)
        f.seek(lfanew)
        hdr = f.read(24)
        if len(hdr) < 24 or hdr[:4] != b"PE\0\0":
            raise ValueError("not a PE file")
        self.machine, nsec, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", hdr, 4)
        opt = f.read(opt_size)
        if len(opt) < 2:
            raise ValueError("no optional header")
        (magic,) = struct.unpack_from("<H", opt, 0)
        if magic == 0x10B:
            nrva_off, dd_off = 92, 96
        elif magic == 0x20B:
            nrva_off, dd_off = 108, 112
        else:
            raise ValueError("unknown optional header")
        (nrva,) = struct.unpack_from("<I", opt, nrva_off)
        self.res_rva = self.res_size = 0
        if nrva > 2 and len(opt) >= dd_off + 24:
            self.res_rva, self.res_size = struct.unpack_from("<II", opt, dd_off + 16)
        secs = f.read(40 * nsec)
        self.sections = []
        for i in range(nsec):
            if len(secs) < 40 * (i + 1):
                break
            vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", secs, 40 * i + 8)
            self.sections.append((va, max(vsize, rawsize), rawptr, rawsize))

    def read(self, rva: int, n: int) -> bytes:
        for va, vs, rawptr, rawsize in self.sections:
            if va <= rva < va + vs:
                off = rva - va
                if off >= rawsize:
                    return b""
                self.f.seek(rawptr + off)
                return self.f.read(min(n, rawsize - off))
        return b""


def _res_entries(pe: _PE, off: int) -> list[tuple[int, int, bool]]:
    hdr = pe.read(pe.res_rva + off, 16)
    if len(hdr) < 16:
        return []
    nnamed, nid = struct.unpack_from("<HH", hdr, 12)
    n = min(nnamed + nid, 4096)
    raw = pe.read(pe.res_rva + off + 16, 8 * n)
    out = []
    for i in range(len(raw) // 8):
        name, ptr = struct.unpack_from("<II", raw, 8 * i)
        out.append((name, ptr & 0x7FFFFFFF, bool(ptr & 0x80000000)))
    return out


def _version_blob(pe: _PE) -> bytes | None:
    if not pe.res_rva:
        return None
    top = [e for e in _res_entries(pe, 0) if e[0] == RT_VERSION and e[2]]
    if not top:
        return None
    lvl2 = [e for e in _res_entries(pe, top[0][1]) if e[2]]
    if not lvl2:
        return None
    lang = _res_entries(pe, lvl2[0][1])
    if not lang or lang[0][2]:
        return None
    data = pe.read(pe.res_rva + lang[0][1], 16)
    if len(data) < 8:
        return None
    rva, size = struct.unpack_from("<II", data, 0)
    return pe.read(rva, min(size, 1 << 20))


def _string_value(blob: bytes, key: str) -> str | None:
    k = key.encode("utf-16-le") + b"\0\0"
    pos = blob.find(k)
    while pos >= 6:
        start = pos - 6
        if start % 2 == 0:
            wlen, wval, wtype = struct.unpack_from("<HHH", blob, start)
            vstart = (pos + len(k) + 3) & ~3
            if wtype == 1 and wlen and vstart <= start + wlen:
                raw = blob[vstart:min(vstart + 2 * wval, start + wlen)]
                return raw.decode("utf-16-le", "replace").split("\0", 1)[0].strip() or None
        pos = blob.find(k, pos + 2)
    return None


def pe_version(path: str | Path) -> dict | None:
    """{'version': 'a.b.c.d', 'tuple': (a, b, c, d), 'product_version', 'description', 'product',
    'machine'} from the PE version resource, or None if the file has none / is not a PE."""
    try:
        with open(path, "rb") as f:
            pe = _PE(f)
            blob = _version_blob(pe)
    except (OSError, ValueError, struct.error):
        return None
    if not blob:
        return None
    i = blob.find(_FIXED_SIG)
    if i < 0 or len(blob) < i + 24:
        return None
    fms, fls, pms, pls = struct.unpack_from("<IIII", blob, i + 8)
    t = (fms >> 16, fms & 0xFFFF, fls >> 16, fls & 0xFFFF)
    return {"version": ".".join(map(str, t)), "tuple": t,
            "product_version": ".".join(map(str, (pms >> 16, pms & 0xFFFF, pls >> 16, pls & 0xFFFF))),
            "description": _string_value(blob, "FileDescription"),
            "product": _string_value(blob, "ProductName"),
            "machine": {0x8664: "x64", 0x14C: "x86", 0xAA64: "arm64"}.get(pe.machine, hex(pe.machine))}


def vtuple(v: str | None) -> tuple[int, ...]:
    out = []
    for p in (v or "").split("."):
        try:
            out.append(int(p))
        except ValueError:
            break
    return tuple(out + [0] * (4 - len(out)))[:4] if out else ()


# --------------------------------------------------------------------------
# data/nvidia_sources.json
# --------------------------------------------------------------------------

def sources_path() -> Path | None:
    env = os.environ.get("REFRAKT_NVIDIA_SOURCES")
    if env:
        return Path(env)
    dirs = [Path(__file__).resolve().parent.parent / "data", _data_home() / "refrakt",
            Path("/usr/local/share/refrakt"), Path("/usr/share/refrakt")]
    for d in dirs:
        if (d / SOURCES_FILE).is_file():
            return d / SOURCES_FILE
    return None


def load_sources(path: str | Path | None = None) -> dict:
    p = Path(path) if path else sources_path()
    try:
        return json.loads(p.read_text()) if p else {}
    except (OSError, ValueError):
        return {}


def min_recommended(comp: str, db: dict | None = None) -> dict | None:
    db = load_sources() if db is None else db
    m = ((db.get("min_recommended") or {}).get(comp))
    return m if isinstance(m, dict) and m.get("version") else None


def examples(comp: str, db: dict | None = None) -> list[dict]:
    """Games known to ship the file, the ones without anti-cheat first. Anti-cheat games are only
    suggested when no game without anti-cheat is known."""
    db = load_sources() if db is None else db
    games = [g for g in ((db.get("components") or {}).get(comp) or []) if isinstance(g, dict)]
    clean = [g for g in games if g.get("anti_cheat") is None]
    if clean:
        return sorted(clean, key=lambda g: (not g.get("single_player"), g.get("name", "")))
    return games


def _game_text(g: dict) -> str:
    bits = []
    if g.get("steam_appid"):
        bits.append(f"Steam {g['steam_appid']}")
    if g.get("free"):
        bits.append("free")
    if g.get("single_player"):
        bits.append("single-player")
    ac = g.get("anti_cheat")
    if ac:
        bits.append("anti-cheat: " + ("not verified" if ac == "unverified" else ac)
                    + "; refrakt only copies the file and never launches it")
    elif "anti_cheat" in g:
        bits.append("no anti-cheat")
    return f"{g.get('name')} ({', '.join(bits)})" if bits else str(g.get("name"))


def needs_message(comp: str, db: dict | None = None) -> str:
    ex = examples(comp, db)
    what = f"{label(comp)} needs {file_of(comp)}."
    where = f" Put it in {_tilde(inbox_dir())} and run `refrakt nvidia-files get {comp}`"
    if ex:
        return what + where + ", or install a game that ships it (examples: " \
            + "; ".join(_game_text(g) for g in ex) + ")."
    return what + where + ", or install a game that ships it."


def _tilde(p: Path | str) -> str:
    s, h = str(p), str(Path.home())
    return "~" + s[len(h):] if h != "/" and (s == h or s.startswith(h + "/")) else s


# --------------------------------------------------------------------------
# where to look
# --------------------------------------------------------------------------

def _games_mod():
    try:
        import refrakt_games  # noqa: E402
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import refrakt_games  # noqa: E402
    return refrakt_games


def steam_game_dirs() -> list[dict]:
    """Every folder under steamapps/common of every Steam library (libraryfolders.vdf), named and
    with its AppID when an appmanifest names it."""
    G = _games_mod()
    out, seen = [], set()
    for root in G.steam_roots():
        for lib in G.steam_libraries(root):
            sa = lib / "steamapps"
            names: dict[str, tuple[str, int | None]] = {}
            for acf in sa.glob("appmanifest_*.acf"):
                st = G.vdf_get(G._read_vdf(acf), "AppState") or {}
                inst = G.vdf_get(st, "installdir")
                appid = str(G.vdf_get(st, "appid") or acf.stem.split("_", 1)[-1])
                if inst:
                    names[str(inst).lower()] = (G.vdf_get(st, "name") or str(inst),
                                                int(appid) if appid.isdigit() else None)
            common = sa / "common"
            try:
                ents = sorted((e for e in os.scandir(common) if e.is_dir(follow_symlinks=False)),
                              key=lambda e: e.name)
            except OSError:
                continue
            for e in ents:
                rp = os.path.realpath(e.path)
                if rp in seen:
                    continue
                seen.add(rp)
                name, appid = names.get(e.name.lower(), (e.name, None))
                out.append({"name": name, "source": "steam", "steam_appid": appid, "dir": e.path})
    return out


def launcher_game_dirs() -> list[dict]:
    """Heroic and Lutris installs (best effort)."""
    G = _games_mod()
    out = []
    for fn in ("discover_heroic", "discover_lutris"):
        try:
            for g in getattr(G, fn)([]):
                d = g.get("install_dir")
                if d and os.path.isdir(d):
                    out.append({"name": g.get("name") or d, "source": g.get("source"),
                                "steam_appid": None, "dir": d})
        except Exception:  # noqa: BLE001 - launcher configs are optional and vary
            continue
    return out


def driver_dirs() -> list[dict]:
    out = []
    env = os.environ.get("REFRAKT_NVIDIA_DRIVER_DIRS")  # tests: "" = none
    dirs = [d for d in env.split(os.pathsep) if d] if env is not None else \
        ["/usr/lib/nvidia/wine", "/usr/lib64/nvidia/wine", "/usr/lib/x86_64-linux-gnu/nvidia/wine"]
    for d in dirs:
        if os.path.isdir(d) and os.path.realpath(d) not in {os.path.realpath(o["dir"]) for o in out}:
            out.append({"name": "NVIDIA driver (Wine files)", "source": "driver", "steam_appid": None, "dir": d})
    return out


def downloads_dir() -> Path:
    """The XDG download folder (XDG_DOWNLOAD_DIR in ~/.config/user-dirs.dirs), else ~/Downloads."""
    home = Path.home()
    cfg = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "user-dirs.dirs"
    try:
        for line in cfg.read_text().splitlines():
            if line.startswith("XDG_DOWNLOAD_DIR="):
                v = line.split("=", 1)[1].strip().strip('"').replace("$HOME", str(home))
                if v and os.path.isabs(v) and os.path.realpath(v) != os.path.realpath(home):
                    return Path(v)
    except OSError:
        pass
    return home / "Downloads"


# Loose DLLs people download (e.g. ~/Downloads/streamline/nvngx_dlssnr.dll): the folder itself
# and one level of subfolders, not the whole tree.
DOWNLOADS_DEPTH = 1


def user_dirs() -> list[dict]:
    out = []
    for name, d in (("your inbox folder", inbox_dir()), ("your Frame Warp files folder", framewarp_files_dir())):
        if d.is_dir():
            out.append({"name": name, "source": "user", "steam_appid": None, "dir": str(d)})
    dl = downloads_dir()
    if dl.is_dir():
        out.append({"name": "your Downloads folder", "source": "user", "steam_appid": None, "dir": str(dl),
                    "max_depth": DOWNLOADS_DEPTH})
    return out


def all_locations() -> list[dict]:
    extra = os.environ.get("REFRAKT_NVIDIA_SCAN_DIRS")
    locs = user_dirs() + driver_dirs() + steam_game_dirs() + launcher_game_dirs()
    if extra:
        locs += [{"name": d, "source": "extra", "steam_appid": None, "dir": d}
                 for d in extra.split(os.pathsep) if d]
    seen, out = set(), []
    for l in locs:
        rp = os.path.realpath(l["dir"])
        if rp not in seen:
            seen.add(rp)
            out.append(l)
    return out


def _walk(top: str, cap: int = WALK_CAP, max_depth: int | None = None):
    """(dir, file name) of NVIDIA runtime / Streamline DLLs under top. Never follows symlinked dirs.
    max_depth: subfolder levels to enter (0 = top only, None = all)."""
    stack, n = [(top, 0)], 0
    while stack:
        d, depth = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                n += 1
                if n > cap:
                    return
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name.lower() not in SKIP_DIRS and (max_depth is None or depth < max_depth):
                            stack.append((e.path, depth + 1))
                        continue
                    if not e.is_file(follow_symlinks=False):  # symlinks: the target is found itself
                        continue
                except OSError:
                    continue
                low = e.name.lower()
                if low in FILE_TO_COMPONENT or (low.startswith("sl.") and low.endswith(".dll")):
                    yield d, e.name


def scan_locations(locs: list[dict]) -> list[dict]:
    """Every copy found: {component, file, path, dir, version, tuple, size, game, source, steam_appid}."""
    found = []
    for loc in locs:
        for d, name in _walk(loc["dir"], max_depth=loc.get("max_depth")):
            low = name.lower()
            comp = FILE_TO_COMPONENT.get(low, STREAMLINE)
            p = os.path.join(d, name)
            v = pe_version(p)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            found.append({"component": comp, "file": name, "path": p, "dir": d,
                          "version": v["version"] if v else None, "tuple": list(v["tuple"]) if v else [],
                          "description": v.get("description") if v else None, "size": size,
                          "game": loc["name"], "source": loc["source"], "steam_appid": loc.get("steam_appid")})
    return found


def _rank(c: dict) -> tuple:
    # newest version; on a tie prefer the user's own folders, then the driver, then games
    pref = {"user": 3, "driver": 2}.get(c.get("source"), 1)
    return (tuple(c.get("tuple") or ()), pref, -len(c.get("dir") or ""))


def newest(found: list[dict]) -> dict[str, dict]:
    """Newest copy per component. Streamline: the folder whose sl.interposer.dll is newest (the set
    of that folder), else the newest single plugin."""
    best: dict[str, dict] = {}
    for c in found:
        comp = c["component"]
        if comp == STREAMLINE and c["file"].lower() != "sl.interposer.dll":
            continue
        if comp not in best or _rank(c) > _rank(best[comp]):
            best[comp] = c
    if STREAMLINE in best:
        d = best[STREAMLINE]["dir"]
        best[STREAMLINE] = dict(best[STREAMLINE], set=sorted(
            (c for c in found if c["component"] == STREAMLINE and c["dir"] == d), key=lambda c: c["file"].lower()))
    return best


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------

def sha256(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def store_entries(comp: str) -> list[dict]:
    """Manifests in the store for comp, newest first (only complete entries)."""
    base = store_dir() / comp
    out = []
    if not base.is_dir():
        return out
    for d in base.iterdir():
        mf = d / MANIFEST
        if not mf.is_file():
            continue
        try:
            m = json.loads(mf.read_text())
        except (OSError, ValueError):
            continue
        files = m.get("files") or {}
        if files and all((d / n).is_file() for n in files):
            m["dir"] = str(d)
            out.append(m)
    out.sort(key=lambda m: vtuple(m.get("version")), reverse=True)
    return out


def store_newest_file(comp: str) -> Path | None:
    """The stored file of the newest stored version of comp (None if nothing is stored)."""
    for m in store_entries(comp):
        name = m.get("file") or COMPONENTS.get(comp, ("",))[0]
        p = Path(m["dir"]) / name
        if p.is_file():
            return p
    return None


def _copy_hashed(src: str, dst: Path) -> str:
    """Copy src (opened read-only) to dst via a .part file; returns the sha256 of what was copied."""
    h = hashlib.sha256()
    part = dst.with_name(dst.name + ".part")
    with open(src, "rb") as fi, open(part, "wb") as fo:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            h.update(chunk)
            fo.write(chunk)
    part.replace(dst)
    return h.hexdigest()


def store_copy(copy: dict, now: str | None = None) -> tuple[dict, bool]:
    """Copy one found copy (or a Streamline set) into the store. Returns (manifest, newly_copied).
    The source is only read."""
    comp = copy["component"]
    version = copy.get("version") or "unknown"
    dest = store_dir() / comp / version
    items = copy.get("set") or [copy]
    existing = next((m for m in store_entries(comp) if m.get("version") == version), None)
    if existing is not None:
        return existing, False
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for it in items:
        before = os.stat(it["path"])
        files[it["file"]] = _copy_hashed(it["path"], dest / it["file"])
        after = os.stat(it["path"])
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            shutil.rmtree(dest, ignore_errors=True)
            raise OSError(f"{it['path']} changed while it was copied (a game update?); try again")
    m = {"component": comp, "file": copy["file"], "version": version, "files": files,
         "size": sum((dest / n).stat().st_size for n in files),
         "source": {"game": copy.get("game"), "steam_appid": copy.get("steam_appid"),
                    "source": copy.get("source"), "dir": copy.get("dir")},
         "copied_at": now or time.strftime("%Y-%m-%dT%H:%M:%S")}
    (dest / MANIFEST).write_text(json.dumps(m, indent=1))
    m["dir"] = str(dest)
    return m, True


def verify_entry(m: dict) -> list[str]:
    """Names whose sha256 no longer matches the manifest."""
    d = Path(m["dir"])
    return [n for n, h in (m.get("files") or {}).items() if not (d / n).is_file() or sha256(d / n) != h]


# --------------------------------------------------------------------------
# outdated warnings
# --------------------------------------------------------------------------

def outdated_warning(comp: str, version: str | None, where: str, newest_copy: dict | None,
                     db: dict | None = None) -> str | None:
    """Warning text when `version` (found in `where`) is outdated, else None.
    With a min_recommended entry: older than it. Without one: older than the newest copy found."""
    if not version:
        return None
    v = vtuple(version)
    mr = min_recommended(comp, db)
    newer = None
    if newest_copy and vtuple(newest_copy.get("version")) > v:
        newer = f"{newest_copy.get('game')} has {newest_copy.get('version')}"
    if mr and v < vtuple(mr["version"]):
        why = mr.get("reason") or "are recommended"
        tail = f" Newer copy: {newer}." if newer and vtuple(newest_copy.get("version")) >= vtuple(mr["version"]) \
            else " No newer copy found: update the game it came from, or install another game that ships it."
        return f"{label(comp)} {version} in {where} is outdated: versions >= {mr['version']} {why}.{tail}"
    if newer:
        return f"{label(comp)} {version} in {where} is older than the newest copy found ({newer})."
    return None


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def _row(c: dict | None) -> str:
    if not c:
        return "not found"
    src = c["game"] + (f" (Steam {c['steam_appid']})" if c.get("steam_appid") else "")
    return f"{c.get('version') or '?':<12} {src}"


def scan_report(found: list[dict], db: dict | None = None) -> dict:
    best = newest(found)
    comps = {}
    warnings = []
    for comp in ALL_COMPONENTS:
        b = best.get(comp)
        stored = store_entries(comp)
        e = {"label": label(comp), "file": file_of(comp), "newest": b, "store": [
            {"version": m.get("version"), "dir": m["dir"]} for m in stored]}
        if b is None and not stored and comp != STREAMLINE:
            e["needs"] = needs_message(comp, db)
        w = outdated_warning(comp, b.get("version"), b["game"], b, db) if b else None
        if w:
            warnings.append(w)
        if stored:
            w2 = outdated_warning(comp, stored[0].get("version"), "refrakt's store", b, db)
            if w2:
                warnings.append(w2 + (f" Run `refrakt nvidia-files get {comp}`." if b and
                                      vtuple(b.get("version")) > vtuple(stored[0].get("version")) else ""))
        comps[comp] = e
    return {"components": comps, "warnings": warnings, "copies": found}


def cmd_scan(a) -> int:
    found = scan_locations(all_locations())
    rep = scan_report(found)
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
        return 0
    print("NVIDIA runtime files in your games (newest copy of each):")
    for comp, e in rep["components"].items():
        print(f"  {e['label']:<26} {e['file']:<20} {_row(e['newest'])}")
        if comp == STREAMLINE and e["newest"]:
            print(f"  {'':<26} {'':<20} set: " + ", ".join(
                f"{c['file']} {c.get('version') or '?'}" for c in e["newest"].get("set", [])))
    if a.all:
        print("\nevery copy:")
        for c in sorted(found, key=lambda c: (c["component"], tuple(c.get("tuple") or ()))):
            print(f"  {c['file']:<26} {c.get('version') or '?':<12} {c['game']}: {_tilde(c['dir'])}")
    print(f"\nrefrakt store ({_tilde(store_dir())}):")
    any_store = False
    for comp, e in rep["components"].items():
        if e["store"]:
            any_store = True
            print(f"  {e['label']:<26} " + ", ".join(s["version"] for s in e["store"]))
    if not any_store:
        print("  empty (`refrakt nvidia-files get all` copies the newest copies here)")
    for w in rep["warnings"]:
        print(f"warning: {w}")
    needs = [e["needs"] for e in rep["components"].values() if e.get("needs")]
    if needs:
        print()
        for n in needs:
            print(n)
    return 0


def cmd_get(a) -> int:
    db = load_sources()
    if a.component == "all":
        comps = ALL_COMPONENTS
    else:
        c = resolve_component(a.component)
        if c is None:
            print(f"refrakt nvidia-files: unknown component '{a.component}' "
                  f"(one of {', '.join(ALL_COMPONENTS)}, or all)", file=sys.stderr)
            return 2
        comps = [c]
    if a.source:
        p = Path(a.source).expanduser()
        if len(comps) != 1 or comps[0] == STREAMLINE or not p.is_file():
            print("refrakt nvidia-files: --from takes one DLL file and one component", file=sys.stderr)
            return 2
        v = pe_version(p)
        found = [{"component": comps[0], "file": COMPONENTS[comps[0]][0], "path": str(p), "dir": str(p.parent),
                  "version": v["version"] if v else None, "tuple": list(v["tuple"]) if v else [],
                  "size": p.stat().st_size, "game": "your file", "source": "user", "steam_appid": None}]
    else:
        found = scan_locations(all_locations())
    best = newest(found)
    rc = 0
    for comp in comps:
        b = best.get(comp)
        if b is None:
            if comp != STREAMLINE and (a.component != "all" or not store_entries(comp)):
                print(needs_message(comp, db))
                rc = rc or (1 if a.component != "all" else 0)
            continue
        if not b.get("version"):
            print(f"{label(comp)}: {b['path']} has no version resource; skipped")
            continue
        try:
            m, new = store_copy(b)
        except OSError as e:
            print(f"refrakt nvidia-files: {label(comp)}: {e}", file=sys.stderr)
            rc = 1
            continue
        verb = "copied" if new else "already in the store:"
        print(f"{label(comp)} {m['version']} {verb} {_tilde(m['dir'])} (from {b['game']})")
        w = outdated_warning(comp, b.get("version"), b["game"], b, db)
        if w:
            print(f"warning: {w}")
    return rc


def status_report(db: dict | None = None, verify: bool = False) -> dict:
    db = load_sources() if db is None else db
    out = {"store": str(store_dir()), "components": {}, "hints": []}
    for comp in ALL_COMPONENTS:
        st = store_entries(comp)
        e = {"label": label(comp), "file": file_of(comp), "unlocks": UNLOCKS[comp],
             "versions": [m.get("version") for m in st], "present": bool(st)}
        if comp == "latewarp" and not st and (framewarp_files_dir() / "nvngx_latewarp.dll").is_file():
            v = pe_version(framewarp_files_dir() / "nvngx_latewarp.dll")
            e["present"] = True
            e["user_folder"] = {"dir": str(framewarp_files_dir()), "version": v["version"] if v else None}
        if st:
            e["newest"] = {"version": st[0].get("version"), "dir": st[0]["dir"], "source": st[0].get("source")}
            if verify:
                e["corrupt"] = verify_entry(st[0])
            w = outdated_warning(comp, st[0].get("version"), "refrakt's store", None, db)
            if w:
                e["warning"] = w
                out["hints"].append(w)
        elif comp in ("latewarp", "dlssnr") and not e["present"]:
            e["needs"] = needs_message(comp, db)
            out["hints"].append(e["needs"])
        out["components"][comp] = e
    # No NVIDIA GPU: nothing these files unlock can run here, so no "needs files" hints.
    caps = RF.gpu_capabilities() if RF is not None and hasattr(RF, "gpu_capabilities") else {"nvidia": True}
    out["nvidia"] = bool(caps.get("nvidia"))
    if not out["nvidia"]:
        out["hints"] = [f"NVIDIA files are only used on an NVIDIA GPU ({caps.get('nvidia_reason')})."]
    return out


def cmd_status(a) -> int:
    rep = status_report(verify=a.verify)
    if a.json:
        print(json.dumps(rep, indent=1))
        return 0
    print(f"refrakt store: {_tilde(rep['store'])}")
    for comp, e in rep["components"].items():
        if e.get("newest"):
            have = ", ".join(e["versions"])
        elif e.get("user_folder"):
            have = f"{e['user_folder']['version'] or '?'} (Frame Warp files folder)"
        else:
            have = "-"
        print(f"  {e['label']:<26} {have}")
        print(f"  {'':<26} {e['unlocks']}")
        if e.get("corrupt"):
            print(f"  {'':<26} sha256 mismatch: {', '.join(e['corrupt'])} (run get again)")
    for h in rep["hints"]:
        print(f"note: {h}")
    return 0


def add_parser(sub) -> None:
    n = sub.add_parser("nvidia-files", help="find NVIDIA runtime DLLs (DLSS, Frame Warp, DLSS 5) in your "
                                            "installed games and keep a local copy: scan/get/status")
    ns = n.add_subparsers(dest="nvfiles_command", required=True)
    s = ns.add_parser("scan", help="newest copy of each file in your games (read-only)")
    s.add_argument("--all", action="store_true", help="list every copy found")
    s.add_argument("--json", action="store_true")
    g = ns.add_parser("get", help="copy the newest copy into refrakt's store (games are only read)")
    g.add_argument("component", help=f"{', '.join(ALL_COMPONENTS)} (or dlss5, framewarp, sr, rr, fg) or all")
    g.add_argument("--from", dest="source", help="import this DLL file instead of scanning")
    st = ns.add_parser("status", help="what is in the store and what it unlocks")
    st.add_argument("--json", action="store_true")
    st.add_argument("--verify", action="store_true", help="re-check the sha256 of stored files")


def run(a: argparse.Namespace) -> int:
    c = a.nvfiles_command
    if c == "scan":
        return cmd_scan(a)
    if c == "get":
        return cmd_get(a)
    return cmd_status(a)

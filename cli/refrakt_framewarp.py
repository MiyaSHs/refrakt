# SPDX-License-Identifier: MIT-0
"""`refrakt framewarp`: NVIDIA Reflex 2 Frame Warp in a Proton game, from files the user supplies.

Installs ReShade (as dxgi.dll), the Frame Warp add-on (the refrakt-framewarp fork of
chasmlol/reflex2-framewarp-reshade, MIT) and NVIDIA's nvngx_latewarp.dll next to the game's
executable. refrakt ships none of these binaries; they come from a folder the user fills
(default ~/.local/share/refrakt/framewarp/files). nvngx_latewarp.dll may instead come from
refrakt's NVIDIA store (`refrakt nvidia-files get latewarp`, cli/refrakt_nvfiles.py).

Rules:
- the game must pass refrakt's injection blocklist (anti-cheat games are refused, no override);
- nothing in the game folder is ever overwritten: install refuses if a file is already there;
- every file written is recorded with its sha256 in a restore manifest
  (~/.local/share/refrakt/framewarp/installed/<game id>.json), and `remove` deletes exactly
  those files plus what ReShade/the add-on wrote next to them, then checks that the folder
  holds only what it held before;
- `off`/`on` is the quick switch: dxgi.dll is renamed aside, and the game starts without ReShade.

Steam launch options while installed: WINEDLLOVERRIDES="dxgi=n,b" %command%
(or with refrakt: WINEDLLOVERRIDES="dxgi=n,b" refrakt play -- %command%).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

RF = None  # the refrakt module (bound by bind())

DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "refrakt/framewarp"
FILES = DATA / "files"
INSTALLED = DATA / "installed"
OFF_SUFFIX = ".refrakt-off"

# name in the game folder <- names accepted in the files folder
SOURCES = {
    "dxgi.dll": ("ReShade64.dll", "dxgi.dll"),
    "FrameWarp.addon64": ("FrameWarp.addon64",),
    "nvngx_latewarp.dll": ("nvngx_latewarp.dll",),
}
# what ReShade and the add-on write beside themselves while the game runs (removed with them)
GENERATED_PREFIXES = ("ReShade", "framewarp-", "FrameWarp")
GENERATED_FILES = ("vkd3d-proton.cache.write",)

RESHADE_INI = """[GENERAL]
EffectSearchPaths=
TextureSearchPaths=
PerformanceMode=1
[OVERLAY]
TutorialProgress=4
ShowFPS=0
ShowClock=0
[ADDON]
DisabledAddons=
[FrameWarp]
FrameGen=0
"""
LAUNCH_OPTIONS = 'WINEDLLOVERRIDES="dxgi=n,b" %command%'


def bind(rf):
    global RF
    RF = rf
    return sys.modules[__name__]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(d: Path) -> dict[str, str]:
    """Every regular file directly in d (the folder the files go into), with its sha256."""
    return {p.name: sha256(p) for p in sorted(d.iterdir()) if p.is_file() and not p.is_symlink()}


def manifest_path(gid: str) -> Path:
    return INSTALLED / f"{gid}.json"


def load_manifest(gid: str) -> dict | None:
    p = manifest_path(gid)
    return json.loads(p.read_text()) if p.is_file() else None


def _nvfiles():
    try:
        import refrakt_nvfiles  # noqa: E402
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import refrakt_nvfiles  # noqa: E402
    return refrakt_nvfiles


def find_sources(files: Path) -> tuple[dict[str, Path], list[str]]:
    """The files folder first; nvngx_latewarp.dll falls back to refrakt's NVIDIA store
    (`refrakt nvidia-files get latewarp`)."""
    found, missing = {}, []
    for target, names in SOURCES.items():
        p = next((files / n for n in names if (files / n).is_file()), None)
        if p is None and target == "nvngx_latewarp.dll":
            p = _nvfiles().store_newest_file("latewarp")
        if p is None:
            missing.append(f"{target} (as {' or '.join(names)})")
        else:
            found[target] = p
    return found, missing


def addon_warnings(addon: Path) -> list[str]:
    data = addon.read_bytes()
    out = []
    # The upstream release locks a constexpr-constructed std::mutex; Proton prefixes with an older
    # msvcp140.dll (14.28 in Cyberpunk's) crash on it. The fork builds with
    # _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR, which makes the add-on import _Mtx_init_in_situ.
    if b"_Mtx_init_in_situ" not in data:
        out.append("this FrameWarp.addon64 looks like the upstream release build: it crashes in Proton "
                   "prefixes with an older msvcp140.dll. Use the refrakt-framewarp fork build "
                   "(build-linux.sh), or put a current msvcp140.dll in the prefix.")
    return out


def game_dir(g: dict, override: str | None) -> Path | None:
    if override:
        return Path(override)
    exe = g.get("exe")
    if exe and Path(exe).is_file():
        return Path(exe).parent
    idir = g.get("install_dir")
    if not idir:
        return None
    # The folder of the game's main Windows exe (e.g. Cyberpunk 2077/bin/x64).
    exes = [p for p in Path(idir).rglob("*.exe")
            if not any(s in p.name.lower() for s in ("crash", "redprelauncher", "unins", "setup", "launcher", "vc_redist"))]
    exes.sort(key=lambda p: p.stat().st_size, reverse=True)
    return exes[0].parent if exes else None


def resolve(gid: str, check: bool = True) -> dict:
    g = RF._games_module().find_game(gid, check=check)
    if g is None:
        raise SystemExit(f"refrakt framewarp: no game '{gid}' (see `refrakt games list`)")
    return g


def cmd_install(a: argparse.Namespace) -> int:
    caps = RF.gpu_capabilities() if RF is not None and hasattr(RF, "gpu_capabilities") else {"nvidia": True}
    if not caps.get("nvidia"):  # Reflex 2 Frame Warp is NVIDIA's (NGX): it would do nothing here
        print(f"refrakt framewarp: Frame Warp needs an NVIDIA GPU ({caps.get('nvidia_reason')})", file=sys.stderr)
        return 3
    g = resolve(a.game)
    if not g["inject"]["allowed"]:
        print(f"refrakt framewarp: refused for {g['name']}: {g['inject']['reason']}", file=sys.stderr)
        return 3
    if load_manifest(g["id"]):
        print(f"refrakt framewarp: already installed for {g['name']} (refrakt framewarp status {g['id']})",
              file=sys.stderr)
        return 1
    d = game_dir(g, a.dir)
    if d is None or not d.is_dir():
        print("refrakt framewarp: could not find the folder of the game's exe; pass --dir", file=sys.stderr)
        return 1
    files = Path(a.files).expanduser() if a.files else FILES
    src, missing = find_sources(files)
    if missing:
        print(f"refrakt framewarp: missing in {files}: " + "; ".join(missing), file=sys.stderr)
        print("  ReShade 6.x with add-on support, the fork's FrameWarp.addon64, and nvngx_latewarp.dll "
              "from your own copy of a game that ships it. refrakt never downloads them.", file=sys.stderr)
        if "nvngx_latewarp.dll" not in src:
            print("  " + _nvfiles().needs_message("latewarp"), file=sys.stderr)
        return 1
    for w in addon_warnings(src["FrameWarp.addon64"]):
        print(f"warning: {w}", file=sys.stderr)
    writes = list(SOURCES) + ["ReShade.ini"] + (["framewarp-nogamecode.on"] if a.no_game_code else [])
    clash = [n for n in writes if (d / n).exists() or (d / (n + OFF_SUFFIX)).exists()]
    if clash:
        print(f"refrakt framewarp: refusing, already in {d}: {', '.join(clash)} (nothing was changed)",
              file=sys.stderr)
        return 1
    before = snapshot(d)
    INSTALLED.mkdir(parents=True, exist_ok=True)
    m = {"game": g["id"], "name": g["name"], "dir": str(d), "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "before": before, "files": {}, "off": False}
    manifest_path(g["id"]).write_text(json.dumps(m, indent=1))  # first, so a failure half-way can be removed
    import shutil
    for target, p in src.items():
        shutil.copyfile(p, d / target)
        m["files"][target] = sha256(d / target)
    (d / "ReShade.ini").write_text(RESHADE_INI)
    m["files"]["ReShade.ini"] = sha256(d / "ReShade.ini")
    if a.no_game_code:
        (d / "framewarp-nogamecode.on").touch()
        m["files"]["framewarp-nogamecode.on"] = sha256(d / "framewarp-nogamecode.on")
    manifest_path(g["id"]).write_text(json.dumps(m, indent=1))
    print(f"installed Frame Warp for {g['name']} in {d}")
    print(f"restore manifest: {manifest_path(g['id'])}")
    if g.get("source") == "steam":
        print(f"Steam launch options: {LAUNCH_OPTIONS}")
        print(f"  (with refrakt: WINEDLLOVERRIDES=\"dxgi=n,b\" refrakt play -- %command%)")
    print("In game: F10 toggles the warp; `refrakt framewarp off <game>` disables it without removing; "
          "`refrakt framewarp remove <game>` restores the folder.")
    return 0


def _generated(name: str) -> bool:
    return name.startswith(GENERATED_PREFIXES) or name in GENERATED_FILES


def cmd_remove(a: argparse.Namespace) -> int:
    gid = RF._games_module().sanitize_id(a.game)
    m = load_manifest(gid)
    if m is None:
        print(f"refrakt framewarp: nothing installed for {gid}", file=sys.stderr)
        return 1
    d = Path(m["dir"])
    removed, kept = [], []
    for name in m["files"]:
        for p in (d / name, d / (name + OFF_SUFFIX)):
            if p.exists():
                p.unlink()
                removed.append(p.name)
    # What ReShade and the add-on wrote while the game ran: only names that were not there before.
    if d.is_dir():
        for p in sorted(d.iterdir()):
            if p.name in m["before"] or not _generated(p.name):
                continue
            if p.is_dir() and not p.is_symlink():
                import shutil
                shutil.rmtree(p)
            else:
                p.unlink()
            removed.append(p.name)
    now = snapshot(d) if d.is_dir() else {}
    changed = sorted(n for n in m["before"] if now.get(n) != m["before"][n])
    extra = sorted(n for n in now if n not in m["before"])
    for n in removed:
        print(f"removed {n}")
    if changed or extra:
        # Not touched by refrakt (e.g. a game update); reported, never deleted.
        if changed:
            print(f"note: changed since install (not by refrakt, left alone): {', '.join(changed)}")
        if extra:
            print(f"note: new since install (not refrakt's, left alone): {', '.join(extra)}")
    else:
        print(f"{d} holds exactly what it held before install")
    manifest_path(gid).rename(manifest_path(gid).with_suffix(f".removed-{time.strftime('%Y%m%d-%H%M%S')}.json"))
    return 0


def cmd_switch(a: argparse.Namespace, on: bool) -> int:
    gid = RF._games_module().sanitize_id(a.game)
    m = load_manifest(gid)
    if m is None:
        print(f"refrakt framewarp: nothing installed for {gid}", file=sys.stderr)
        return 1
    live, aside = Path(m["dir"]) / "dxgi.dll", Path(m["dir"]) / ("dxgi.dll" + OFF_SUFFIX)
    src, dst = (aside, live) if on else (live, aside)
    if src.exists() and not dst.exists():
        src.rename(dst)
    m["off"] = not on
    manifest_path(gid).write_text(json.dumps(m, indent=1))
    print(f"Frame Warp {'on' if on else 'off'} for {m['name']}")
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    ms = []
    if a.game:
        m = load_manifest(RF._games_module().sanitize_id(a.game))
        ms = [m] if m else []
    elif INSTALLED.is_dir():
        ms = [json.loads(p.read_text()) for p in sorted(INSTALLED.glob("*.json")) if ".removed-" not in p.name]
    if a.json:
        print(json.dumps(ms, indent=1))
        return 0
    if not ms:
        print("Frame Warp is not installed in any game" + (f" (files folder: {FILES})" if not a.game else ""))
        if "nvngx_latewarp.dll" not in find_sources(FILES)[0]:
            print("needs files: " + _nvfiles().needs_message("latewarp"))
        return 0 if not a.game else 1
    for m in ms:
        d = Path(m["dir"])
        missing = [n for n in m["files"] if not (d / n).exists() and not (d / (n + OFF_SUFFIX)).exists()]
        state = "off" if m.get("off") else "on"
        print(f"{m['name']} ({m['game']}): {state}, installed {m['installed_at']} in {d}")
        if missing:
            print(f"  missing (a game update or verify may have removed them): {', '.join(missing)}")
        log = d / "ReShade.log"
        if log.is_file():
            lines = [l for l in log.read_text(errors="replace").splitlines()
                     if "NGX 15) created" in l or "create feature failed" in l or "NGX init" in l]
            if lines:
                print(f"  last NGX result: {lines[-1].split('|')[-1].strip()}")
    return 0


def add_parser(sub) -> None:
    f = sub.add_parser("framewarp", help="NVIDIA Reflex 2 Frame Warp in a Proton game (ReShade add-on, "
                                         "user-supplied files): install/remove/status/on/off")
    fs = f.add_subparsers(dest="framewarp_command", required=True)
    i = fs.add_parser("install", help="copy ReShade, the add-on and nvngx_latewarp.dll next to the game's exe")
    i.add_argument("game", help="game id (refrakt games list), e.g. steam_1091500")
    i.add_argument("--files", help=f"folder with the user-supplied files (default {FILES})")
    i.add_argument("--dir", help="folder of the game's exe (default: detected)")
    i.add_argument("--no-game-code", action="store_true",
                   help="leave the game's own code alone (no Cyberpunk camera/look hooks)")
    r = fs.add_parser("remove", help="delete what install wrote (restore manifest) and what ReShade wrote")
    r.add_argument("game")
    for name, helptext in (("on", "turn a disabled install back on"),
                           ("off", "off switch: the game starts without ReShade (files stay)")):
        s = fs.add_parser(name, help=helptext)
        s.add_argument("game")
    st = fs.add_parser("status", help="installs, their state and the last NGX result")
    st.add_argument("game", nargs="?")
    st.add_argument("--json", action="store_true")


def run(a: argparse.Namespace) -> int:
    c = a.framewarp_command
    if c == "install":
        return cmd_install(a)
    if c == "remove":
        return cmd_remove(a)
    if c in ("on", "off"):
        return cmd_switch(a, c == "on")
    return cmd_status(a)

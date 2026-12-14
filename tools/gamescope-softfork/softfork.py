#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""gamescope "soft fork": newest upstream release + refrakt's small patch set.

  softfork.py update [--tag T] [--max-tags N] [--jobs N]
  softfork.py status [--offline]
  softfork.py use-stock | use-patched
  softfork.py setcap [--remove] [--yes] [-n]  (sudo setcap cap_sys_nice=eip, asks first)
  softfork.py check-patches --ref REF     (CI: do the patches apply to REF?)

update: git ls-remote the upstream release tags, newest first; clone each into
~/.cache/refrakt/gamescope-src and `git am --3way` patches/gamescope/*.patch.
The first tag where every patch applies is built with meson and installed into
~/.local/lib/refrakt/gamescope. If no tag works (or build deps are missing) the
stock /usr/bin/gamescope stays in use. Never installs system packages.
`refrakt run` uses resolve_gamescope() below.
Stdlib only.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

UPSTREAM = "https://github.com/ValveSoftware/gamescope.git"
HOME = Path.home()
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or HOME / ".cache") / "refrakt"
SRC = CACHE / "gamescope-src"
BUILD = CACHE / "gamescope-build"
PREFIX = HOME / ".local/lib/refrakt/gamescope"
STATE = PREFIX / "refrakt-softfork.json"
STOCK = "/usr/bin/gamescope"
HERE = Path(__file__).resolve().parent
# wlroots (gamescope submodule) needs newer wayland-protocols than many distros
# ship / have installed; it is data only (MIT), fetched as a meson wrap.
WP_VERSION, WP_MIN = "1.50", "1.47"
WP_SHA256 = "4460c20cfcf68b994a5ee206ed15fc19ad312f16c96075186e83b0e3f4aa48a5"
# pkg-config names gamescope needs that have no meson fallback (vulkan, wayland,
# X11, input, ...). Missing ones are reported, never installed.
REQUIRED_PKGS = [
    "vulkan", "wayland-client", "wayland-server", "wayland-scanner", "x11", "xcb",
    "x11-xcb", "xdamage", "xcomposite", "xcursor", "xrender", "xext", "xfixes",
    "xxf86vm", "xtst", "xres", "xmu", "xi", "xkbcommon", "libdrm", "libcap", "sdl2",
    "pixman-1", "libudev", "libinput", "libseat", "hwdata", "libeis-1.0",
    "libdisplay-info", "libliftoff", "gbm", "xwayland",
]
REQUIRED_TOOLS = ["git", "ninja", "glslangValidator", "pkg-config", "cc", "c++"]
MESON_OPTS = ["--buildtype=release", "-Denable_openvr_support=false",
              "-Denable_tests=false", "-Denable_gamescope_wsi_layer=false",
              "-Dbenchmark=disabled"]


def log(msg: str) -> None:
    print(f"refrakt gamescope: {msg}", file=sys.stderr)


def patch_dirs() -> list[Path]:
    data = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share")
    env = os.environ.get("REFRAKT_GAMESCOPE_PATCHES")  # tests: another patch set
    return ([Path(env)] if env else []) + [
        HERE.parent.parent / "patches/gamescope",            # source tree
        data / "refrakt/patches/gamescope",                   # refrakt install (cli install_paths)
        HOME / ".local/share/refrakt/patches/gamescope",
        HERE.parent.parent / "share/refrakt/patches/gamescope",
        HERE.parents[2] / "share/refrakt/patches/gamescope"]  # system: <prefix>/lib/refrakt/python


def patches() -> list[Path]:
    for d in patch_dirs():
        ps = sorted(d.glob("*.patch"))
        if ps:
            return ps
    return []


def run(cmd: list[str], cwd: Path | None = None, check: bool = True,
        quiet: bool = False) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=cwd, text=True,
                       stdout=subprocess.PIPE if quiet else None,
                       stderr=subprocess.STDOUT if quiet else None)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed ({r.returncode})"
                           + (f":\n{r.stdout[-2000:]}" if quiet and r.stdout else ""))
    return r


def git(*args: str, cwd: Path | None = None, check: bool = True, quiet: bool = True):
    return run(["git", "-c", "advice.detachedHead=false", "-c", "user.name=refrakt",
                "-c", "user.email=refrakt@localhost", *args], cwd=cwd or SRC, check=check,
               quiet=quiet)


# ---------------------------------------------------------------- pure helpers

_TAG_RE = re.compile(r"^\d+(\.\d+)+$")


def parse_tags(ls_remote: str) -> list[str]:
    """Release tags (dotted numbers only) from `git ls-remote --tags`, newest first."""
    tags = set()
    for line in ls_remote.splitlines():
        ref = line.split("\t")[-1].strip()
        if ref.startswith("refs/tags/"):
            t = ref[len("refs/tags/"):].removesuffix("^{}")
            if _TAG_RE.match(t):
                tags.add(t)
    return sorted(tags, key=lambda t: tuple(int(x) for x in t.split(".")), reverse=True)


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2) + "\n")


def patched_binary() -> Path:
    return PREFIX / "bin/gamescope"


def resolve_gamescope(state: dict | None = None) -> str:
    """The gamescope `refrakt run` should exec: the patched build when installed
    and selected, else "gamescope" from PATH (stock). $REFRAKT_GAMESCOPE (a binary)
    overrides both (development builds, tests)."""
    if state is None and os.environ.get("REFRAKT_GAMESCOPE"):
        return os.environ["REFRAKT_GAMESCOPE"]
    st = load_state() if state is None else state
    b = patched_binary()
    if st.get("use", "patched") == "patched" and st.get("tag") and b.exists() \
            and os.access(b, os.X_OK):
        return str(b)
    return "gamescope"


# ---------------------------------------------------------------- steps

def remote_tags() -> list[str]:
    r = run(["git", "ls-remote", "--tags", "--refs", UPSTREAM], quiet=True)
    return parse_tags(r.stdout)


def checkout(ref: str, submodules: bool = True) -> str:
    """Shallow-fetch REF (tag or branch) into SRC with submodules; returns commit."""
    if not (SRC / ".git").exists():
        SRC.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", UPSTREAM)
    git("am", "--abort", check=False)
    git("fetch", "-q", "--depth", "1", "origin", ref)
    git("checkout", "-q", "-f", "FETCH_HEAD")
    git("clean", "-q", "-fdx", "-e", "subprojects/packagecache")
    if submodules:
        git("submodule", "update", "-q", "--init", "--depth", "1", "--force")
    return git("rev-parse", "HEAD").stdout.strip()


def apply_patches(ps: list[Path]) -> tuple[bool, str]:
    if not ps:
        return True, ""
    r = git("am", "-q", "--3way", *map(str, ps), check=False)
    if r.returncode:
        git("am", "--abort", check=False)
        return False, (r.stdout or "").strip()[-1500:]
    return True, ""


def missing_deps() -> list[str]:
    miss = [t for t in REQUIRED_TOOLS if not shutil.which(t)]
    if not meson_cmd():
        miss.append("meson (>= 1.3)")
    if shutil.which("pkg-config"):
        for p in REQUIRED_PKGS:
            if p in ("libdisplay-info", "libliftoff"):
                continue  # gamescope builds these from submodules
            if subprocess.run(["pkg-config", "--exists", p]).returncode:
                miss.append(f"{p} (pkg-config)")
    return miss


def meson_cmd() -> list[str] | None:
    for venv in (CACHE / "venv/bin/meson", HOME / ".cache/refrakt/venv/bin/meson"):
        if venv.exists():
            return [str(venv)]
    m = shutil.which("meson")
    return [m] if m else None


def ensure_wayland_protocols_wrap() -> None:
    ok = subprocess.run(["pkg-config", f"--atleast-version={WP_MIN}",
                         "wayland-protocols"]).returncode == 0
    if ok:
        return
    log(f"wayland-protocols >= {WP_MIN} not installed; using a meson wrap ({WP_VERSION})")
    url = ("https://gitlab.freedesktop.org/wayland/wayland-protocols/-/releases/"
           f"{WP_VERSION}/downloads/wayland-protocols-{WP_VERSION}.tar.xz")
    (SRC / "subprojects/wayland-protocols.wrap").write_text(
        "[wrap-file]\n"
        f"directory = wayland-protocols-{WP_VERSION}\n"
        f"source_url = {url}\n"
        f"source_filename = wayland-protocols-{WP_VERSION}.tar.xz\n"
        f"source_hash = {WP_SHA256}\n\n"
        "[provide]\nwayland-protocols = wayland_protocols\n")


def build_install(jobs: int | None) -> None:
    meson = meson_cmd()
    ensure_wayland_protocols_wrap()
    again = ["--reconfigure"] if (BUILD / "build.ninja").exists() else []
    run([*meson, "setup", *again, str(BUILD), str(SRC), f"--prefix={PREFIX}", *MESON_OPTS])
    run(["ninja", "-C", str(BUILD), *([f"-j{jobs}"] if jobs else [])])
    # replace the previous install only after a successful build
    if PREFIX.exists():
        keep = load_state()
        shutil.rmtree(PREFIX)
        if keep:
            save_state(keep)
    run([*meson, "install", "-C", str(BUILD), "--quiet", "--skip-subprojects"])


def cmd_update(a: argparse.Namespace) -> int:
    miss = [] if a.dry_run else missing_deps()
    if miss:
        log("missing build dependencies (install them yourself; nothing was changed):")
        for m in miss:
            log(f"  - {m}")
        log(f"keeping {resolve_gamescope()}")
        return 3
    ps = patches()
    if not ps:
        log("no patches found (patches/gamescope/*.patch)")
    tags = [a.tag] if a.tag else remote_tags()[: a.max_tags]
    if not tags:
        log("no upstream release tags found")
        return 4
    log(f"upstream tags (newest first): {', '.join(tags)}")
    for tag in tags:
        try:
            commit = checkout(tag, submodules=not a.dry_run)
        except RuntimeError as e:
            log(f"{tag}: fetch failed: {e}")
            continue
        ok, why = apply_patches(ps)
        if not ok:
            log(f"{tag}: patches do not apply, trying an older tag\n{why}")
            continue
        if a.dry_run:
            log(f"{tag}: {len(ps)} patch(es) apply; would build {tag} (dry run: nothing built or changed)")
            return 0
        log(f"{tag}: {len(ps)} patch(es) applied; building into {PREFIX}")
        try:
            build_install(a.jobs)
        except RuntimeError as e:
            log(f"{tag}: build failed: {e}")
            log(f"keeping {resolve_gamescope()}")
            return 5
        save_state({"use": "patched", "tag": tag, "commit": commit,
                    "patches": [p.name for p in ps],
                    "built": datetime.datetime.now().isoformat(timespec="seconds")})
        log(f"installed patched gamescope {tag} -> {patched_binary()}")
        return 0
    log(f"no recent tag takes all patches; falling back to stock {STOCK}")
    if a.dry_run:
        return 6
    st = load_state()
    st["use"] = "stock"
    save_state(st)
    return 6


def cmd_status(a: argparse.Namespace) -> int:
    st = load_state()
    print(f"in use:     {resolve_gamescope(st)}")
    print(f"selected:   {st.get('use', 'patched' if st.get('tag') else 'stock')}")
    if st.get("tag"):
        print(f"patched:    {st['tag']} ({st.get('commit', '')[:12]}), built {st.get('built')}, "
              f"patches: {', '.join(st.get('patches', [])) or '-'}"
              + ("" if patched_binary().exists() else "  [binary missing]"))
    else:
        print("patched:    not installed (refrakt gamescope update)")
    stock = shutil.which("gamescope") or STOCK
    print(f"stock:      {stock}" + ("" if Path(stock).exists() else "  [not found]"))
    print(f"patch set:  {', '.join(p.name for p in patches()) or '-'}")
    if not a.offline:
        try:
            latest = remote_tags()[0]
            note = "" if latest == st.get("tag") else "  (update available)" if st.get("tag") else ""
            print(f"upstream:   {latest}{note}")
        except (RuntimeError, IndexError, OSError):
            print("upstream:   unknown (offline?)")
    return 0


def cmd_use(which: str) -> int:
    st = load_state()
    if which == "patched" and not (st.get("tag") and patched_binary().exists()):
        log("no patched build installed; run `refrakt gamescope update`")
        return 2
    st["use"] = which
    save_state(st)
    print(f"refrakt run will use: {resolve_gamescope(st)}")
    return 0


SETCAP_CAVEAT = """\
cap_sys_nice lets gamescope use realtime/high-priority scheduling (removes the
"No CAP_SYS_NICE" warning). Caveat: a binary with file capabilities runs in
glibc secure mode, so the Vulkan loader ignores HOME, XDG_DATA_HOME and
VK_ADD_IMPLICIT_LAYER_PATH inside gamescope. A refrakt layer installed under
~/.local/share/vulkan is then NOT loaded (only /usr/share or /etc manifests
are). LD_PRELOAD (e.g. some overlays) is ignored too. Rebuilding with
`refrakt gamescope update` drops the capability again.
Undo: refrakt gamescope setcap --remove"""


def setcap_argv(binary: Path, remove: bool = False) -> list[str]:
    if remove:
        return ["sudo", "setcap", "-r", str(binary)]
    return ["sudo", "setcap", "cap_sys_nice=eip", str(binary)]


def cmd_setcap(a: argparse.Namespace) -> int:
    """Only ever run on the user's explicit request: sudo setcap on OUR build."""
    b = patched_binary()
    if not b.exists():
        log("no patched build installed (refrakt gamescope update); "
            f"for the system one run: sudo setcap cap_sys_nice=eip {STOCK}")
        return 2
    argv = setcap_argv(b, a.remove)
    if not a.remove:
        print(SETCAP_CAVEAT, file=sys.stderr)
    print("+ " + " ".join(argv), file=sys.stderr)
    if a.dry_run:
        return 0
    if not a.remove and not a.yes:
        if not sys.stdin.isatty():
            log("not a terminal: pass --yes to confirm")
            return 2
        if input("continue? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    return subprocess.run(argv).returncode


def cmd_check(a: argparse.Namespace) -> int:
    """CI: shallow-checkout REF (no build) and test that the patch set applies."""
    global SRC
    if a.src:
        SRC = Path(a.src)
    ps = patches()
    commit = checkout(a.ref)
    ok, why = apply_patches(ps)
    print(f"{a.ref} ({commit[:12]}): {len(ps)} patch(es) "
          + ("apply" if ok else f"DO NOT apply\n{why}"))
    return 0 if ok else 1


def add_parser(sub) -> None:
    g = sub.add_parser("gamescope", help="patched gamescope (soft fork): update|status|use-stock|use-patched|setcap")
    gs = g.add_subparsers(dest="gs_action", required=True)
    u = gs.add_parser("update", help="fetch newest upstream tag, apply patches, build, install")
    u.add_argument("--tag", help="this tag only (default: newest that takes the patches)")
    u.add_argument("--max-tags", type=int, default=5, help="how many recent tags to try")
    u.add_argument("-j", "--jobs", type=int)
    u.add_argument("--dry-run", action="store_true",
                   help="only find the tag the patches apply to (no submodules, build or state change)")
    s = gs.add_parser("status", help="installed / stock / upstream versions")
    s.add_argument("--offline", action="store_true")
    gs.add_parser("use-stock", help="refrakt run uses the system gamescope")
    gs.add_parser("use-patched", help="refrakt run uses the patched build again")
    sc = gs.add_parser("setcap", help="sudo setcap cap_sys_nice=eip on the patched build "
                                      "(asks first; see README caveats)")
    sc.add_argument("--remove", action="store_true", help="drop the capability (setcap -r)")
    sc.add_argument("-y", "--yes", action="store_true", help="don't ask")
    sc.add_argument("-n", "--dry-run", action="store_true", help="print the command only")
    c = gs.add_parser("check-patches", help="(CI) test the patches against a ref, no build")
    c.add_argument("--ref", default="master")
    c.add_argument("--src", help="scratch checkout dir")


def main(a: argparse.Namespace) -> int:
    act = a.gs_action
    try:
        if act == "update":
            return cmd_update(a)
        if act == "status":
            return cmd_status(a)
        if act in ("use-stock", "use-patched"):
            return cmd_use(act.split("-")[1])
        if act == "check-patches":
            return cmd_check(a)
        if act == "setcap":
            return cmd_setcap(a)
    except RuntimeError as e:
        log(str(e))
        return 1
    return 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="softfork.py")
    add_parser(p.add_subparsers(dest="command", required=True))
    sys.exit(main(p.parse_args()))

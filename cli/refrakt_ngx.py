# SPDX-License-Identifier: MIT-0
"""`refrakt ngx-helper`: refrakt's own NVIDIA NGX helper (refrakt-ngx-helper.exe) under Wine.

One Windows program serves the NGX features the Linux NGX core can't run (docs/ngx-helper.md):
DLSS 5 / DLSS Neural Rendering ("dlssnr", for the `dlss5` effect) and Reflex 2 Frame Warp
("latewarp"). This module sets up its private Wine prefix and starts / stops / inspects the
DLSS 5 server. refrakt ships no NVIDIA or Microsoft binary: the NVIDIA DLLs come from
refrakt's store (`refrakt nvidia-files get dlss5`), the NGX core from the NVIDIA driver's Wine
files, dxvk-nvapi + DXVK from an installed Proton.

  refrakt ngx-helper setup [--force]     create / refresh the prefix (~/.cache/refrakt/ngx-pfx)
  refrakt ngx-helper start               start the DLSS 5 server (prints "helper started (pid N)")
  refrakt ngx-helper stop
  refrakt ngx-helper status [--json]
  refrakt ngx-helper config              key=value lines (log_file=, prefix=, wine=, ...)
  refrakt ngx-helper exec -- ARGS...     run the helper exe in the prefix in the foreground
                                         (Linux paths in ARGS become Z:\\ paths)

refraktd's DLSS5 agent calls `start` / `stop` / `config` (daemon/src/dlss5_agent.cpp), exactly
like it does for the external dlssnr-helper. Environment overrides: REFRAKT_NGX_PREFIX,
REFRAKT_NGX_DIR (channel dir, default /tmp/refrakt-<uid>/ngx), REFRAKT_NGX_WINE,
REFRAKT_NGX_HELPER_EXE, REFRAKT_NGX_PROTON (a Proton dir with files/lib/wine/{dxvk,nvapi}),
REFRAKT_NGX_CORE_DIR (driver Wine NGX dir), REFRAKT_NGX_LOG.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

RF = None

# nx_protocol.h (effects/ngxhelper/include/nx_protocol.h)
NX_MAGIC = 0x31584E52
NX_VERSION = 1
NX_HEADER = 65536
NX_MAX_W, NX_MAX_H = 3840, 2160
NX_REGIONS = (NX_MAX_W * NX_MAX_H * 8, NX_MAX_W * NX_MAX_H * 8, NX_MAX_W * NX_MAX_H * 4, NX_MAX_W * NX_MAX_H * 8)
NX_FILE = NX_HEADER + sum(NX_REGIONS)
STATES = {0: "starting", 1: "ready", 2: "failed", 3: "stopped"}
EXE = "refrakt-ngx-helper.exe"
# NGX snippets the helper can serve: component in the nvidia-files store -> DLL name
SNIPPETS = {"dlssnr": "nvngx_dlssnr.dll", "latewarp": "nvngx_latewarp.dll"}
DLL_OVERRIDES = "nvapi64,dxgi,d3d11,d3d10core,d3d12,d3d12core=n;winemenubuilder.exe,mscoree,mshtml=d;" \
                "winepulse.drv,winealsa.drv,wineoss.drv=d"


def bind(rf):
    global RF
    RF = rf
    return sys.modules[__name__]


def _home() -> Path:
    return Path.home()


def prefix_dir() -> Path:
    return Path(os.environ.get("REFRAKT_NGX_PREFIX") or
                Path(os.environ.get("XDG_CACHE_HOME") or _home() / ".cache") / "refrakt/ngx-pfx")


def channel_dir() -> Path:
    return Path(os.environ.get("REFRAKT_NGX_DIR") or f"/tmp/refrakt-{os.getuid()}/ngx")


def log_file() -> Path:
    return Path(os.environ.get("REFRAKT_NGX_LOG") or
                Path(os.environ.get("XDG_STATE_HOME") or _home() / ".local/state") / "refrakt/ngx-helper.log")


def _exe(p) -> bool:
    return bool(p) and os.path.isfile(p) and os.access(p, os.X_OK)


def find_wine() -> str | None:
    e = os.environ.get("REFRAKT_NGX_WINE")
    if e:
        return e if _exe(e) else None
    w = shutil.which("wine")
    if w:
        return w
    for p in proton_dirs():
        if _exe(str(p / "files/bin/wine")):
            return str(p / "files/bin/wine")
    return None


def proton_dirs() -> list[Path]:
    """Installed Protons that carry dxvk-nvapi, newest name first (GE-Proton, Proton - Experimental, ...)."""
    out = []
    e = os.environ.get("REFRAKT_NGX_PROTON")
    if e:
        out.append(Path(e))
    roots = [_home() / ".local/share/Steam", _home() / ".steam/root", _home() / ".steam/steam",
             _home() / ".var/app/com.valvesoftware.Steam/data/Steam"]
    seen = set()
    for r in roots:
        for sub in ("compatibilitytools.d", "steamapps/common"):
            d = r / sub
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir(), key=lambda x: x.name, reverse=True):
                rp = p.resolve()
                if rp in seen or not (p / "files/lib/wine/nvapi").is_dir():
                    continue
                seen.add(rp)
                out.append(p)
    return out


def find_dxvk_nvapi() -> tuple[Path | None, Path | None, Path | None]:
    """(dxvk-nvapi dir, DXVK dir, vkd3d-proton dir) of the first Proton that has all three."""
    for p in proton_dirs():
        nv = p / "files/lib/wine/nvapi/x86_64-windows/nvapi64.dll"
        dx = p / "files/lib/wine/dxvk/x86_64-windows/dxgi.dll"
        vk = p / "files/lib/wine/vkd3d-proton/x86_64-windows/d3d12.dll"
        if nv.is_file() and dx.is_file() and vk.is_file():
            return nv.parent, dx.parent, vk.parent
    return None, None, None


def find_core_dir() -> Path | None:
    e = os.environ.get("REFRAKT_NGX_CORE_DIR")
    cands = [Path(e)] if e else []
    cands += [Path("/usr/lib/nvidia/wine"), Path("/usr/lib64/nvidia/wine"),
              Path("/usr/lib/x86_64-linux-gnu/nvidia/wine"), Path("/usr/lib/x86_64-linux-gnu/nvidia/xorg/wine")]
    for c in cands:
        if (c / "_nvngx.dll").is_file():
            return c
    return None


def find_helper_exe() -> Path | None:
    e = os.environ.get("REFRAKT_NGX_HELPER_EXE")
    if e:
        return Path(e) if Path(e).is_file() else None
    here = Path(__file__).resolve().parent
    for c in (here.parent / "build/ngx-helper" / EXE,                    # source tree
              here.parent.parent / "lib/refrakt" / EXE,                 # <prefix>/lib/refrakt/python/..
              here.parent / EXE,
              _home() / ".local/lib/refrakt" / EXE):
        if c.is_file():
            return c
    return None


def store_snippet(comp: str) -> Path | None:
    """Newest stored NVIDIA DLL for comp (refrakt nvidia-files)."""
    try:
        if RF is not None:
            nv = RF._nvfiles_module()
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import refrakt_nvfiles as nv  # noqa: E402
        p = nv.store_newest_file(comp)
        if not p and comp == "latewarp":  # refrakt framewarp's own files folder (docs/framewarp.md)
            f = nv.framewarp_files_dir() / SNIPPETS[comp]
            p = f if f.is_file() else None
        return p
    except Exception:  # noqa: BLE001 (store missing / unreadable: same as no file)
        return None


def winpath(p: str | Path) -> str:
    return "Z:" + str(p).replace("/", "\\")


def wine_env(display: bool = True) -> dict:
    env = dict(os.environ)
    env["WINEPREFIX"] = str(prefix_dir() / "pfx")
    env["WINEDEBUG"] = env.get("REFRAKT_NGX_WINEDEBUG", "-all")
    env["WINEDLLOVERRIDES"] = DLL_OVERRIDES
    env["DXVK_ENABLE_NVAPI"] = "1"
    env["DXVK_LOG_LEVEL"] = "none"
    env["DXVK_NVAPI_LOG_LEVEL"] = env.get("REFRAKT_NGX_NVAPI_LOG", "none")
    # The helper never plays sound and never opens a window.
    env["PULSE_SERVER"] = "unix:/nonexistent"
    env["PIPEWIRE_REMOTE"] = "none"
    env["SDL_AUDIODRIVER"] = "dummy"
    env.pop("WINEARCH", None)
    if not display:
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
    return env


def _copy_if_changed(src: Path, dst: Path) -> bool:
    try:
        s, d = src.stat(), dst.stat()
        if s.st_size == d.st_size and int(s.st_mtime) == int(d.st_mtime):
            return False
    except OSError:
        pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return True


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and os.readlink(dst) == str(src):
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def setup(force: bool = False, quiet: bool = False) -> tuple[bool, str]:
    """Create / refresh the prefix. Returns (ok, message)."""
    say = (lambda *a: None) if quiet else (lambda *a: print(*a))
    wine = find_wine()
    if not wine:
        return False, "no Wine found (install wine, or a Proton in Steam; or set REFRAKT_NGX_WINE)"
    core = find_core_dir()
    if not core:
        return False, "NVIDIA driver Wine NGX files not found (/usr/lib/nvidia/wine/_nvngx.dll)"
    nvapi, dxvk, vkd3d = find_dxvk_nvapi()
    if not nvapi:
        return False, ("dxvk-nvapi / DXVK / vkd3d-proton not found: install GE-Proton or Proton in Steam "
                       "(or set REFRAKT_NGX_PROTON)")
    exe = find_helper_exe()
    if not exe:
        return False, f"{EXE} not found (build it: effects/ngxhelper/helper/build.sh)"
    root = prefix_dir()
    pfx = root / "pfx"
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    env = wine_env(display=False)
    sys32 = pfx / "drive_c/windows/system32"
    if force or not (sys32 / "kernel32.dll").exists():
        say(f"ngx-helper: creating the Wine prefix {pfx} (first time: ~30 s)")
        r = subprocess.run([wine, "wineboot", "-u"], env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        _wineserver_wait(wine, env)
        if not (sys32 / "kernel32.dll").exists():
            return False, "wineboot failed: " + r.stdout.decode(errors="replace")[-300:]
    changed = []
    for f in ("_nvngx.dll", "nvngx.dll"):
        if (core / f).is_file() and _copy_if_changed(core / f, sys32 / f):
            changed.append(f)
    if _copy_if_changed(nvapi / "nvapi64.dll", sys32 / "nvapi64.dll"):
        changed.append("nvapi64.dll")
    for f in ("dxgi.dll", "d3d11.dll", "d3d10core.dll"):
        if (dxvk / f).is_file() and _copy_if_changed(dxvk / f, sys32 / f):
            changed.append(f)
    for f in ("d3d12.dll", "d3d12core.dll"):  # DLSSNR runs on D3D12 (docs/ngx-helper.md)
        if (vkd3d / f).is_file() and _copy_if_changed(vkd3d / f, sys32 / f):
            changed.append(f)
    app = pfx / "drive_c/refrakt"
    if _copy_if_changed(exe, app / EXE):
        changed.append(EXE)
    missing = []
    for comp, dll in SNIPPETS.items():
        src = store_snippet(comp)
        if src:
            _link(src, app / dll)
        else:
            missing.append(dll)
            if (app / dll).is_symlink():
                (app / dll).unlink()
    stamp = root / "registry.done"
    if force or not stamp.exists():
        # The NGX core looks itself up here (as Proton sets it); logging off by default.
        reg = ("Windows Registry Editor Version 5.00\r\n\r\n"
               "[HKEY_LOCAL_MACHINE\\SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore]\r\n"
               "\"FullPath\"=\"C:\\\\Windows\\\\System32\"\r\n\r\n")
        rf = root / "ngx.reg"
        rf.write_text(reg, encoding="utf-16")
        subprocess.run([wine, "regedit", "/S", winpath(rf)], env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        _wineserver_wait(wine, env)
        stamp.write_text("1\n")
    info = {"wine": wine, "core": str(core), "nvapi": str(nvapi), "dxvk": str(dxvk), "vkd3d": str(vkd3d),
            "exe": str(exe),
            "changed": changed, "missing": missing}
    (root / "setup.json").write_text(json.dumps(info, indent=1) + "\n")
    say(f"ngx-helper: prefix ready ({pfx}); updated: {', '.join(changed) or 'nothing'}")
    if "nvngx_dlssnr.dll" in missing:
        return False, "nvngx_dlssnr.dll is not in refrakt's store (refrakt nvidia-files get dlss5)"
    return True, "ok"


def _wineserver_wait(wine: str, env: dict) -> None:
    ws = str(Path(wine).with_name("wineserver"))
    if not _exe(ws):
        ws = shutil.which("wineserver") or ""
    if ws:
        try:
            subprocess.run([ws, "-w"], env=env, timeout=120, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            pass


# ---- channel + server ------------------------------------------------------------------

def ensure_channel() -> Path:
    d = channel_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = d.lstat()
    if st.st_uid != os.getuid() or (st.st_mode & 0o022) or not d.is_dir() or d.is_symlink():
        raise SystemExit(f"ngx-helper: {d} is not a private directory of this user")
    shm = d / "nr.shm"
    fd = os.open(shm, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_size != NX_FILE:
            os.ftruncate(fd, NX_FILE)
        # Fresh header: magic/version written by us; the helper fills the rest.
        hdr = bytearray(NX_HEADER)
        struct.pack_into("<IIII", hdr, 0, NX_MAGIC, NX_VERSION, NX_HEADER, NX_FILE >> 12)
        os.pwrite(fd, bytes(hdr), 0)
    finally:
        os.close(fd)
    for f in ("nr.req", "nr.done"):
        p = d / f
        if p.exists() and not _is_fifo(p):
            p.unlink()
        if not p.exists():
            os.mkfifo(p, 0o600)
    (d / "nr.lock").touch(mode=0o600)
    return d


def _is_fifo(p: Path) -> bool:
    import stat as st
    try:
        return st.S_ISFIFO(p.lstat().st_mode)
    except OSError:
        return False


def read_header(d: Path | None = None) -> dict | None:
    p = (d or channel_dir()) / "nr.shm"
    try:
        with open(p, "rb") as f:
            b = f.read(1024)
    except OSError:
        return None
    if len(b) < 600:
        return None
    magic, ver, _, _, pid, state, hb, seq = struct.unpack_from("<IIIIiIII", b, 0)
    if magic != NX_MAGIC or ver != NX_VERSION:
        return None
    status = b[32:288].split(b"\0", 1)[0].decode(errors="replace")
    nr_av, nr_feat, lw_av = struct.unpack_from("<III", b, 288)
    gpu = b[300 + 128:300 + 256].split(b"\0", 1)[0].decode(errors="replace")
    return {"helper_pid": pid, "state": STATES.get(state, str(state)), "heartbeat": hb, "requests": seq,
            "status": status, "dlssnr_available": nr_av, "feature": nr_feat, "latewarp_available": lw_av,
            "gpu": gpu}


def pid_file() -> Path:
    return channel_dir() / "helper.pid"


def running_pid() -> int:
    try:
        pid = int(pid_file().read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0
    try:
        os.kill(pid, 0)
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, PermissionError):
        return 0
    return pid if EXE.encode() in cmd else 0


def start(timeout: float = 90.0, quiet: bool = False) -> int:
    pid = running_pid()
    if pid:
        print(f"already running (pid {pid})")
        return 0
    ok, msg = setup(quiet=True)
    if not ok:
        print(f"ngx-helper: error: {msg}", file=sys.stderr)
        return 2
    wine = find_wine()
    d = ensure_channel()
    lf = log_file()
    lf.parent.mkdir(parents=True, exist_ok=True)
    log = open(lf, "ab", buffering=0)
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} refrakt ngx-helper start\n".encode())
    exe = prefix_dir() / "pfx/drive_c/refrakt" / EXE
    # NGX init needs a display under Wine (PlatformError without one); the helper
    # opens no window. REFRAKT_NGX_DISPLAY=0 drops it (diagnostics only).
    env = wine_env(display=os.environ.get("REFRAKT_NGX_DISPLAY", "1") != "0")
    p = subprocess.Popen([wine, str(exe), "--nr-serve", winpath(d)], env=env, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True, cwd=str(exe.parent))
    pid_file().write_text(f"{p.pid}\n")
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        h = read_header(d)
        if p.poll() is not None:
            print(f"ngx-helper: error: helper exited ({p.returncode}): "
                  f"{(h or {}).get('status') or _log_tail()}", file=sys.stderr)
            pid_file().unlink(missing_ok=True)
            return 3
        if h and h["state"] == "ready":
            if not quiet:
                print(f"helper started (pid {p.pid}): {h['status']}")
            else:
                print(f"helper started (pid {p.pid})")
            return 0
        if h and h["state"] == "failed":
            print(f"ngx-helper: error: {h['status']}", file=sys.stderr)
            _kill(p.pid)
            pid_file().unlink(missing_ok=True)
            return 3
        time.sleep(0.2)
    print(f"ngx-helper: error: no answer from the helper within {timeout:.0f} s ({_log_tail()})", file=sys.stderr)
    _kill(p.pid)
    pid_file().unlink(missing_ok=True)
    return 3


def _log_tail() -> str:
    try:
        lines = [l for l in log_file().read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return "no log"
    for l in reversed(lines[-40:]):
        if any(k in l.lower() for k in ("error", "fail", "cannot", "not found", "missing")):
            return l.strip()
    return lines[-1].strip() if lines else "empty log"


def _kill(pid: int, grace: float = 5.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    t0 = time.monotonic()
    while time.monotonic() - t0 < grace:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def stop() -> int:
    pid = running_pid()
    if not pid:
        print("not running")
        pid_file().unlink(missing_ok=True)
        return 0
    d = channel_dir()
    # Polite: a kQuit message (NxMsg 24 bytes), then signals.
    try:
        fd = os.open(d / "nr.req", os.O_RDWR | os.O_NONBLOCK)
        os.write(fd, struct.pack("<IIQII", 4, 0, 0, 0, 0))
        os.close(fd)
    except OSError:
        pass
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5 and running_pid():
        time.sleep(0.1)
    if running_pid():
        _kill(pid)
    wine = find_wine()
    if wine:
        _wineserver_wait(wine, wine_env(display=False))
    pid_file().unlink(missing_ok=True)
    print(f"stopped (pid {pid})")
    return 0


def status() -> dict:
    pid = running_pid()
    h = read_header() if pid else None
    root = prefix_dir()
    try:
        info = json.loads((root / "setup.json").read_text())
    except (OSError, ValueError):
        info = {}
    return {"running": bool(pid), "pid": pid, "channel": str(channel_dir()), "prefix": str(root / "pfx"),
            "exe": str(find_helper_exe() or ""), "dlssnr_dll": str(store_snippet("dlssnr") or ""),
            "wine": find_wine() or "", "setup": info, "header": h, "log_file": str(log_file())}


def exec_helper(args: list[str], display: bool = True) -> int:
    ok, msg = setup(quiet=True)
    if not ok and "nvngx_dlssnr.dll" not in msg:
        print(f"ngx-helper: error: {msg}", file=sys.stderr)
        return 2
    wine = find_wine()
    exe = prefix_dir() / "pfx/drive_c/refrakt" / EXE
    conv = [winpath(a) if a.startswith("/") else a for a in args]
    r = subprocess.run([wine, str(exe)] + conv, env=wine_env(display=display), stdin=subprocess.DEVNULL,
                       cwd=str(exe.parent))
    return r.returncode


def add_parser(sub) -> None:
    n = sub.add_parser("ngx-helper", help="refrakt's own NVIDIA NGX helper under Wine (DLSS 5, Frame Warp): "
                                          "setup/start/stop/status")
    ns = n.add_subparsers(dest="ngx_command", required=True)
    s = ns.add_parser("setup", help="create / refresh the private Wine prefix")
    s.add_argument("--force", action="store_true")
    ns.add_parser("start", help="start the DLSS 5 server")
    ns.add_parser("stop")
    st = ns.add_parser("status")
    st.add_argument("--json", action="store_true")
    ns.add_parser("config", help="key=value lines (for refraktd)")
    e = ns.add_parser("exec", help="run the helper exe in the prefix with ARGS")
    e.add_argument("--no-display", action="store_true", help="unset DISPLAY / WAYLAND_DISPLAY")
    e.add_argument("args", nargs=argparse.REMAINDER)


def run(a: argparse.Namespace) -> int:
    c = a.ngx_command
    if c == "setup":
        ok, msg = setup(force=a.force)
        if not ok:
            print(f"ngx-helper: error: {msg}", file=sys.stderr)
        return 0 if ok else 2
    if c == "start":
        return start()
    if c == "stop":
        return stop()
    if c == "config":
        s = status()
        for k in ("log_file", "prefix", "channel", "exe", "dlssnr_dll", "wine"):
            print(f"{k}={s[k]}")
        return 0
    if c == "exec":
        args = [x for x in a.args if x != "--"]
        return exec_helper(args, display=not a.no_display)
    s = status()
    if a.json:
        print(json.dumps(s, indent=1))
        return 0
    h = s["header"] or {}
    print(f"refrakt NGX helper: {'running (pid %d)' % s['pid'] if s['running'] else 'not running'}")
    if h:
        print(f"  state:   {h['state']}: {h['status']}")
        print(f"  DLSSNR:  available={h['dlssnr_available']} feature={h['feature']}  GPU: {h['gpu']}")
    print(f"  DLL:     {s['dlssnr_dll'] or 'nvngx_dlssnr.dll missing (refrakt nvidia-files get dlss5)'}")
    print(f"  prefix:  {s['prefix']}")
    print(f"  wine:    {s['wine'] or 'not found'}")
    print(f"  log:     {s['log_file']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="refrakt-ngx")
    sub = p.add_subparsers(dest="command", required=True)
    add_parser(sub)
    return run(p.parse_args(["ngx-helper"] + list(sys.argv[1:] if argv is None else argv)))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Hidden, muted leak soak of the refrakt Vulkan side (layer or gamescope hook).

  vk_soak.py --mode layer|hook --build BUILD --out DIR --dur SECONDS
             [--depth-sock SOCK] [--objcount OBJCOUNT_DIR] [--fault-at N]
             [--cfg-every 15] [--fs-every 60] [--restart-every 600]

Starts its own kwin_wayland --virtual (1280x720), then
  layer: mpv (no audio) with BUILD's post layer (REFRAKT_MODE=post),
  hook:  the patched gamescope --backend wayland with BUILD's
         librefrakt_gamescope.so, running a restart loop of mpv inside.
Every --cfg-every s it rewrites the private refrakt.ini (presets from
data/presets, hand-made chains with depth/motion, effects off/on), every
--fs-every s toggles mpv fullscreen (game resolution change / swapchain
recreation), every --restart-every s kills mpv (game restart; in hook mode
gamescope stays). Samples every 10 s: RSS, open fds, threads, VRAM per PID
(nvidia-smi process table) of the processes under test -> DIR/samples.csv;
VK_LAYER_REFRAKT_objcount (when --objcount) writes DIR/oc-<pid>.csv.
Stops at the first new 'NVRM: Xid' in the kernel log. Kills only its own PIDs.
"""
import argparse
import glob
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "lib"))
import hidden_display  # noqa: E402
GS = os.path.expanduser("~/.local/lib/refrakt/gamescope/bin/gamescope")
PAN = os.path.expanduser("~/.cache/refrakt/dlss5ghost-test/pan.mkv")
MUTE = {"PULSE_SERVER": "unix:/nonexistent", "SDL_AUDIODRIVER": "dummy", "PIPEWIRE_REMOTE": "none",
        "ALSA_CONFIG_PATH": "/nonexistent"}

CHAINS = [
    "[general]\nenabled = true\norder = auto\nchain = taa, sharpen, vignette\n",
    "[general]\nenabled = true\norder = auto\nchain = ssao, fog_depth, dof, sharpen\n",
    "[general]\nenabled = true\norder = auto\nchain = refrakt_gtao, refrakt_ssgi, tonemap, color_grade\n",
    "[general]\nenabled = true\norder = auto\nchain = accumulate, stabilize, bloom, film_grain\n"
    "[provider.motion]\nbackend = auto\n",
    "[general]\nenabled = true\norder = auto\nchain = debug_motion, debug_depth, clarity\n",
    "[general]\nenabled = false\norder = auto\nchain = taa, sharpen\n",
    "[general]\nenabled = true\norder = auto\nchain = bloom_lite, chromatic_aberration, lens_distortion\n"
    "[depth]\ntemporal = off\n",
]


def xids():
    r = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True)
    return len(re.findall(r"NVRM: Xid", r.stdout))


def vram_table():
    """pid -> MiB from nvidia-smi's process table (graphics and compute)."""
    out = {}
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20)
        for line in r.stdout.splitlines():
            m = re.match(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+.*?(\d+)MiB\s*\|", line)
            if m:
                out[int(m.group(1))] = float(m.group(3))
    except Exception:
        pass
    return out


def proc_stat(pid):
    try:
        rss = thr = 0
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024
                elif line.startswith("Threads:"):
                    thr = int(line.split()[1])
        fds = len(os.listdir(f"/proc/{pid}/fd"))
        with open(f"/proc/{pid}/comm") as f:
            comm = f.read().strip()
        return rss, fds, thr, comm
    except OSError:
        return None


def fd_kinds(pid):
    """open fds by kind (sockets/pipes/memfds by name, device nodes, dmabufs, files)."""
    out = {}
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                t = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            t = re.sub(r"\[\d+\]", "", t)
            t = re.sub(r"^/dev/shm/wlroots-.*", "/dev/shm/wlroots", t)
            t = re.sub(r"^/(tmp|home)/.*", "file", t)
            out[t] = out.get(t, 0) + 1
    except OSError:
        pass
    return out


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return out


def ipc(sock, cmd):
    try:
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(2)
        s.connect(sock)
        s.sendall((json.dumps({"command": cmd}) + "\n").encode())
        s.close()
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["layer", "hook"], required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dur", type=float, default=1800)
    ap.add_argument("--depth-sock", default="")
    ap.add_argument("--objcount", default="")
    ap.add_argument("--fault-at", type=int, default=0, help="REFRAKT_FAULT_DEVICE_LOST (mocked device loss)")
    ap.add_argument("--cfg-every", type=float, default=15)
    ap.add_argument("--fs-every", type=float, default=60)
    ap.add_argument("--restart-every", type=float, default=600)
    ap.add_argument("--fixed-chain", default="", help="config text; no config cycling")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-hook", action="store_true", help="hook mode without loading the hook (control)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL for the processes under test "
                    "(e.g. LD_PRELOAD=libasan.so ASAN_OPTIONS=...; '{out}' = the output dir)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # SIGTERM: clean up our children (finally)
    random.seed(a.seed)
    O = os.path.abspath(a.out)
    os.makedirs(O, exist_ok=True)
    rt = os.path.join(O, "rt")
    os.makedirs(os.path.join(rt, "refrakt"), exist_ok=True)
    os.chmod(rt, 0o700)
    cfgdir = os.path.join(O, "cfg", "refrakt")
    os.makedirs(cfgdir, exist_ok=True)
    ini = os.path.join(cfgdir, "refrakt.ini")
    log = open(os.path.join(O, "timeline.log"), "a", buffering=1)

    def ts(msg):
        log.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    presets = sorted(glob.glob(os.path.join(ROOT, "data", "presets", "*.ini")))
    configs = [open(p).read() for p in presets if "Debug" not in p] + CHAINS
    def write_cfg(text):
        tmp = ini + ".tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, ini)
    write_cfg(a.fixed_chain.replace("\\n", "\n") if a.fixed_chain else CHAINS[1])

    mine = []
    x0 = xids()
    sock = f"rfx-vksoak-{os.getpid()}"
    env0 = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "VK_INSTANCE_LAYERS",
                                                             "VK_LOADER_LAYERS_ENABLE", "REFRAKT_GS_HOOK")}
    try:  # verified hidden kwin (tools/lib/hidden_display.py): never the user's session
        hd = hidden_display.start(width=1280, height=720, xwayland=False, socket=sock, runtime_dir=rt,
                                  log=os.path.join(O, "kwin.log"), nice=10, dbus=False)
    except hidden_display.HiddenDisplayRefused as e:
        ts(f"no hidden display: {e}")
        return 3
    kw = hd.proc
    mine.append(kw)
    mpvsock = os.path.join(O, "mpv.sock")
    env = {**env0, **MUTE, "XDG_RUNTIME_DIR": rt, "WAYLAND_DISPLAY": sock, "XDG_CONFIG_HOME": os.path.join(O, "cfg"),
           "REFRAKT_CONFIG": ini, "REFRAKT_EFFECTS_DIR": os.path.join(a.build, "shaders", "effects"),
           "REFRAKT_BACKGROUND": "1", "REFRAKT_STATS_DIR": os.path.join(rt, "refrakt"),
           "REFRAKT_DLSS5_AGENT_DIR": os.path.join(O, "agent"), "DLSSNR_DISABLE": "1"}
    if a.depth_sock:
        env["REFRAKT_DEPTH_SOCKET"] = a.depth_sock
    if a.fault_at:
        env["REFRAKT_FAULT_DEVICE_LOST"] = str(a.fault_at)
    if a.objcount:
        env["VK_LAYER_PATH"] = a.objcount
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_REFRAKT_objcount"
        env["REFRAKT_OBJCOUNT_FILE"] = os.path.join(O, "oc-%p.csv")
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v.replace("{out}", O)
    mpv = ["mpv", "--no-config", "--no-audio", "--vo=gpu-next", "--gpu-api=vulkan", "--loop-file=inf",
           "--hwdec=no", f"--input-ipc-server={mpvsock}", "--no-osc", "--no-input-default-bindings"]
    if a.mode == "layer":
        lay = os.path.join(O, "layer")
        os.makedirs(lay, exist_ok=True)
        subprocess.run(["cp", os.path.join(a.build, "layer", "VkLayer_refrakt_dev.json"), lay])
        env.update({"REFRAKT": "1", "REFRAKT_MODE": "post", "REFRAKT_LOG_FILE": os.path.join(O, "layer.log"),
                    "VK_ADD_IMPLICIT_LAYER_PATH": lay})
        mpv += ["--gpu-context=waylandvk", "--fullscreen", "--video-unscaled=yes"]
    else:
        env.update({"REFRAKT_LOG_FILE": os.path.join(O, "hook.log"),
                    "REFRAKT_GS_HOOK": os.path.join(a.build, "gshook", "librefrakt_gamescope.so")})
        mpv += ["--fs"]
        if a.no_hook:  # control run: plain gamescope, to attribute growth to gamescope/Xwayland vs the hook
            env.pop("REFRAKT_GS_HOOK")
    mpv.append(PAN)
    env = hidden_display.guarded_env(env)  # exits 3 unless WAYLAND_DISPLAY is our hidden kwin

    # The "game": a restart loop, so killing mpv is a game restart (gamescope stays in hook mode).
    loop = ["sh", "-c", 'trap "exit 0" TERM; while :; do "$@"; sleep 1; done', "loop"] + mpv
    if a.mode == "hook" and "LD_PRELOAD" in env:
        # ASan is for gamescope + the hook only: mpv crashes under ASan in gamescope's WSI layer
        loop = ["env", "-u", "LD_PRELOAD", "-u", "ASAN_OPTIONS"] + loop
    if a.mode == "layer":
        top = subprocess.Popen(["nice", "-n", "10"] + loop, env=env, stdout=open(os.path.join(O, "app.log"), "w"),
                               stderr=subprocess.STDOUT)
    else:
        top = subprocess.Popen(["nice", "-n", "10", GS, "--backend", "wayland", "-W", "1280", "-H", "720", "-w", "1280",
                                "-h", "720", "--"] + loop, env=env, stdout=open(os.path.join(O, "app.log"), "w"),
                               stderr=subprocess.STDOUT)
    mine.append(top)
    ts(f"mode {a.mode} top pid {top.pid}, kwin {kw.pid}")

    def under_test():
        ps = descendants(top.pid)
        out = []
        for p in ps:
            st = proc_stat(p)
            if st and st[3] in ("mpv", "gamescope", "gamescope-wl", "gamescope-wayl"):
                out.append((p, st))
        return out

    def kill_mpv():
        for p, st in under_test():
            if st[3] == "mpv":
                os.kill(p, signal.SIGTERM)
                return p
        return 0

    samples = open(os.path.join(O, "samples.csv"), "a", buffering=1)
    if samples.tell() == 0:
        samples.write("t,pid,comm,rss_mb,fds,threads,vram_mb\n")
    fdlog = open(os.path.join(O, "fdkinds.csv"), "a", buffering=1)
    t0 = time.time()
    nxt = {"cfg": a.cfg_every, "fs": a.fs_every, "restart": a.restart_every, "sample": 0, "xid": 60}
    ci = 0
    fs = True
    rc = 0
    try:
        while True:
            t = time.time() - t0
            if t > a.dur:
                break
            if top.poll() is not None:
                ts(f"process under test exited ({top.returncode})")
                rc = 2
                break
            if t >= nxt["sample"]:
                vt = vram_table()
                for p, st in under_test():
                    samples.write(f"{t:.1f},{p},{st[3]},{st[0]:.1f},{st[1]},{st[2]},{vt.get(p, -1)}\n")
                    if int(t) % 60 < 10:
                        for k, n in sorted(fd_kinds(p).items()):
                            fdlog.write(f"{t:.1f},{p},{k},{n}\n")
                nxt["sample"] = t + 10
            if t >= nxt["xid"]:
                if xids() != x0:
                    ts("NEW Xid in the kernel log: stopping")
                    rc = 3
                    break
                nxt["xid"] = t + 60
            if not a.fixed_chain and t >= nxt["cfg"]:
                ci = (ci + 1) % len(configs)
                write_cfg(configs[ci])
                nxt["cfg"] = t + a.cfg_every
            if a.fs_every and t >= nxt["fs"]:
                fs = not fs
                ipc(mpvsock, ["set_property", "fullscreen", fs])
                nxt["fs"] = t + a.fs_every
            if a.restart_every and t >= nxt["restart"]:
                ts(f"game restart (mpv pid {kill_mpv()})")
                nxt["restart"] = t + a.restart_every
            time.sleep(1)
    finally:
        kids = [p for p in descendants(top.pid) if p != top.pid]
        for p in reversed(mine):
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        time.sleep(3)
        for p in reversed(mine):
            if p.poll() is None:
                p.kill()
        for p in mine:
            try:
                p.wait(5)
            except Exception:
                pass
        for k in kids:  # the game loop and mpv (ours: children of our gamescope / loop)
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
        if xids() != x0:
            ts("Xid seen during the test")
            rc = 3
        ts(f"done rc {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

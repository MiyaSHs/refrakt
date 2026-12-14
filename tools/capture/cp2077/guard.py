# SPDX-License-Identifier: MIT-0
"""Safety guard for a Cyberpunk 2077 capture session (run in the background next to the game).

    guard.py [--min-free-gb 100] [--min-vram-mb 2500]

Every 10 s:
  * NVIDIA Xid in the kernel log since the guard started -> $R/STOP, kill our game (session.sh kill);
  * a user game: any process with SteamGameId/SteamAppId in its environment and no REFRAKT_* variable
    (games started by Steam for the user; agent-launched games all carry REFRAKT_*) -> $R/STOP, kill our game;
  * free disk on ~/.cache below --min-free-gb -> $R/PAUSE (no new scenes) until it recovers;
  * free VRAM below --min-vram-mb for 3 checks in a row -> $R/PAUSE until it recovers;
  * anything audible: a sink input on a real sink from our processes, or an ALSA playback substream in
    RUNNING state while our game runs -> $R/STOP, kill our game.
Only processes whose environment has REFRAKT_CONFIG=$R/refrakt.ini are ever killed (session.sh kill).
"""
import argparse
import glob
import os
import shutil
import subprocess
import time

R = os.environ.get("R", os.path.expanduser("~/.cache/refrakt/cp2077-run"))
HERE = os.path.dirname(os.path.abspath(__file__))
OURS = f"REFRAKT_CONFIG={R}/refrakt.ini"


def log(msg):
    with open(os.path.join(R, "logs", "guard.log"), "a") as f:
        f.write(time.strftime("%F %T ") + msg + "\n")


def environ(pid):
    try:
        return open(f"/proc/{pid}/environ", "rb").read().decode(errors="replace").split("\0")
    except OSError:
        return None


def our_pids():
    out = []
    for p in glob.glob("/proc/[0-9]*"):
        e = environ(p[6:])
        if e and OURS in e:
            out.append(int(p[6:]))
    return out


def user_game():
    for p in glob.glob("/proc/[0-9]*"):
        e = environ(p[6:])
        if not e:
            continue
        if any(x.startswith(("SteamGameId=", "SteamAppId=")) and not x.endswith("=0") for x in e) \
                and not any(x.startswith("REFRAKT") for x in e):
            try:
                cmd = open(f"{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:160]
            except OSError:
                continue
            if "steamwebhelper" in cmd or not cmd.strip():
                continue
            return f"{p[6:]} {cmd}"
    return None


def xid(since):
    r = subprocess.run(["journalctl", "-k", "--since", since, "--no-pager", "-q"], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if "Xid" in l]


def vram_free_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        u, t = map(int, r.stdout.split(","))
        return t - u
    except ValueError:
        return None


def audible(pids):
    """Sink inputs owned by our pids, or a RUNNING ALSA playback substream."""
    hits = []
    r = subprocess.run(["pactl", "list", "sink-inputs"], capture_output=True, text=True)
    cur = None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("Sink Input #"):
            cur = line
        if "application.process.id" in line:
            try:
                if int(line.split('"')[1]) in pids:
                    hits.append(cur)
            except (IndexError, ValueError):
                pass
    for st in glob.glob("/proc/asound/card*/pcm*p/sub*/status"):
        try:
            s = open(st).read()
        except OSError:
            continue
        if "RUNNING" in s:
            owner = [l for l in s.splitlines() if "owner_pid" in l]
            pid = int(owner[0].split(":")[1]) if owner else -1
            if pid in pids:
                hits.append(f"{st} owner {pid}")
    return hits


def flag(name, why):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        log(f"{name}: {why}")
    with open(p, "w") as f:
        f.write(why + "\n")


def unflag(name):
    p = os.path.join(R, name)
    if os.path.exists(p):
        os.remove(p)
        log(f"{name} cleared")


def kill_game(why):
    log(f"killing our game: {why}")
    subprocess.run(["bash", os.path.join(HERE, "session.sh"), "kill"], env=dict(os.environ, R=R))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-free-gb", type=float, default=100)
    ap.add_argument("--min-vram-mb", type=int, default=2500)
    a = ap.parse_args()
    os.makedirs(os.path.join(R, "logs"), exist_ok=True)
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    log(f"guard start (since {since}, pid {os.getpid()})")
    low_vram = 0
    while True:
        pids = our_pids()
        x = xid(since)
        if x:
            flag("STOP", "Xid: " + x[0])
            if pids:
                kill_game("Xid")
        g = user_game()
        if g:
            flag("STOP", "user game: " + g)
            if pids:
                kill_game("user game " + g)
        free = shutil.disk_usage(os.path.expanduser("~/.cache")).free / 1e9
        vf = vram_free_mb()
        low_vram = low_vram + 1 if (vf is not None and vf < a.min_vram_mb) else 0
        why = []
        if free < a.min_free_gb:
            why.append(f"disk {free:.0f} GB free")
        if low_vram >= 3:
            why.append(f"VRAM {vf} MB free")
        if why:
            flag("PAUSE", ", ".join(why))
        else:
            unflag("PAUSE")
        if pids:
            h = audible(set(pids))
            if h:
                flag("STOP", "audio: " + h[0])
                kill_game("audio")
        with open(os.path.join(R, "guard.status"), "w") as f:
            f.write(f"{time.strftime('%T')} disk {free:.0f}GB vram_free {vf}MB ours {len(pids)} "
                    f"user_game {bool(g)} xid {len(x)}\n")
        time.sleep(10)


if __name__ == "__main__":
    main()

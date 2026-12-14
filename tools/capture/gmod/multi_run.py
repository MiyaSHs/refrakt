# SPDX-License-Identifier: MIT-0
"""Run several GMod capture instances at once (different maps from a shared claim queue).

Instance n: its own game tree (hardlink copy of the scratch tree with private written files, see
make_instance.sh), Wine prefix, hidden kwin (systemd unit refrakt-gmod-kwin<n>), recorder root and log dir;
each runs plan_and_run.py in its own systemd unit refrakt-gmod-i<n> with MemoryMax=8G.
Instance 1 uses the original scratch tree, prefix, recorder root and kwin unit refrakt-gmod-kwin.

The supervisor holds capture-slot-1.lock the whole time. When ~/.cache/refrakt/locks/slot-request appears
(new mtime), it pauses all instances between sessions, releases the slot for --lend-min minutes, then takes it
back (blocking until the borrower lets go).

Guards: a new instance starts only with MemAvailable > 8 GB and free VRAM > 3 GB, at most one per --ramp-min;
the newest is stopped when MemAvailable < 4 GB; everything stops on an Xid in the kernel log, on XID_STOP in
any recorder root, or when the user starts a game.
"""
import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plan_and_run import user_gaming  # noqa: E402
from gmod_drive import free_vram, xid_since  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "lib"))
import hidden_display  # noqa: E402

H = os.path.expanduser("~")
R = f"{H}/.cache/refrakt/train-gmod"
SCR = f"{H}/.cache/refrakt/gmod-scratch"
LOCKS = f"{H}/.cache/refrakt/locks"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) / 1048576
    return 0.0


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def active(unit):
    return sh("systemctl", "--user", "is-active", unit).stdout.strip() in ("active", "activating")


def inst(n):
    if n == 1:
        return {"n": 1, "root": f"{SCR}/GarrysMod", "pfx": f"{SCR}/compatdata", "rec": f"{R}/rec",
                "log": f"{R}/logs", "kwin": "refrakt-gmod-kwin", "sock": "rfx-gmod-b1", "unit": "refrakt-gmod-i1"}
    return {"n": n, "root": f"{SCR}/inst{n}/GarrysMod", "pfx": f"{SCR}/inst{n}/compatdata", "rec": f"{R}/rec-i{n}",
            "log": f"{R}/logs/i{n}", "kwin": f"refrakt-gmod-kwin{n}", "sock": f"rfx-gmod-b{n}",
            "unit": f"refrakt-gmod-i{n}"}


def kwin_display(it):
    """Start (if needed) the instance's hidden kwin unit; return its Xwayland display."""
    if not active(it["kwin"]):
        sh("systemd-run", "--user", f"--unit={it['kwin']}", "-p", "MemoryMax=3G", "--setenv=KWIN_COMPOSE=O2",
           "env", "-u", "DISPLAY", "-u", "WAYLAND_DISPLAY", "dbus-run-session", "--", "kwin_wayland", "--virtual",
           "--xwayland", "--no-lockscreen", "--no-global-shortcuts", "--width", "1920", "--height", "1080",
           "--socket", it["sock"])

    def tree():  # every process of the kwin unit (dbus-run-session, kwin, Xwayland)
        cg = sh("systemctl", "--user", "show", "-p", "ControlGroup", "--value", it["kwin"]).stdout.strip()
        try:
            with open(f"/sys/fs/cgroup{cg}/cgroup.procs") as f:
                return hidden_display.descendants({int(p) for p in f.read().split()})
        except (OSError, ValueError):
            return set()
    # Proven ownership (tools/lib/hidden_display.py): the Wayland socket's lock and the X lock file
    # belong to this unit's processes; never an inode-order guess (2026-12-14: that picked the user's :0).
    try:
        return hidden_display.wait_owned(tree, wayland=it["sock"], want_x=True, timeout=60)[1]
    except hidden_display.HiddenDisplayRefused as e:
        log("instance", it["n"], "hidden display refused:", e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-inst", type=int, default=2)
    ap.add_argument("--ramp-min", type=float, default=8, help="minutes between instance starts")
    ap.add_argument("--lend-min", type=float, default=30)
    ap.add_argument("--stop-at", default="24:00")
    ap.add_argument("--shots", type=int, default=600, help="max shots per map load (map size scales it down)")
    ap.add_argument("--round-shots", type=int, default=120)
    ap.add_argument("--max-s", type=int, default=2400)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--allow-user-game", action="store_true",
                    help="keep running while the user plays a game (lighter: see --vram-keep, --mem-pause-gb)")
    ap.add_argument("--vram-keep", type=int, default=2500, help="MiB of VRAM that must stay free (user's game)")
    ap.add_argument("--mem-pause-gb", type=float, default=0, help="pause between sessions below this MemAvailable")
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--light-on-user-game", action="store_true",
                    help="while the user plays: 1 instance, --light-vram-keep; full --max-inst again after "
                         "--user-quiet-min minutes without a user game (instead of stopping everything)")
    ap.add_argument("--light-vram-keep", type=int, default=4000)
    ap.add_argument("--user-quiet-min", type=float, default=10)
    ap.add_argument("--clip-frac", type=float, default=0.0, help="share of maps that also get a clip session (flow GT)")
    ap.add_argument("--clips", type=int, default=24, help="clips per clip session")
    ap.add_argument("--clip-stride", type=int, default=3, help="gmod_flow_gt --stride")
    ap.add_argument("--per-map", type=int, default=24,
                    help="models per round set (every set's items are mounted at load: more = slower map load)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run stop_all in `finally`
    handover = []  # SIGHUP: exit but leave the instances running (a new supervisor adopts them)
    signal.signal(signal.SIGHUP, lambda *_: (handover.append(1), sys.exit(0)))
    T = HERE
    roots = ",".join(inst(n)["rec"] for n in range(1, 4))
    claims = f"{R}/claims"
    pause = f"{LOCKS}/gmod-pause"
    mpause = f"{LOCKS}/gmod-pause-mem"
    for f in (pause, mpause):  # left over from a previous run (power-off)
        if os.path.exists(f):
            os.unlink(f)
    os.makedirs(LOCKS, exist_ok=True)
    # claims of dead instances are taken over by plan_and_run (pid check)
    # own transient unit: a build must survive the instance unit being stopped by a guard
    build = (f"systemd-run --user --collect -q -p MemoryMax=4G -p Nice={max(a.nice, 10)} -p StandardOutput=append:{R}/logs/build.log "
             f"-p StandardError=append:{R}/logs/build.log "
             f"{H}/.cache/refrakt/capture-venv/bin/python -u {T}/build_dataset.py --rec {roots} --split {R}/split_plan.json "
             f"--out {H}/.cache/refrakt/datasets/gmod-anime --work {R}/ingest-work --ml {os.path.normpath(T + '/../../../ml')}")
    slot = open(f"{LOCKS}/capture-slot-1.lock", "a")
    log("waiting for capture slot")
    fcntl.flock(slot, fcntl.LOCK_EX)
    log("got capture slot (held until a slot-request)")
    t_start = time.time()
    req_seen = os.path.getmtime(f"{LOCKS}/slot-request") if os.path.exists(f"{LOCKS}/slot-request") else None
    running, t_last, blocked_until = [], 0.0, 0.0
    light, t_game = False, 0.0
    for n in range(1, 4):  # adopt instances a previous supervisor left running
        it = inst(n)
        if active(it["unit"]):
            it["t"] = time.time()
            running.append(it)
            t_last = time.time()
            log("adopted running instance", n)
    hh, mm = map(int, a.stop_at.split(":"))

    def stop(it, why):
        log("stopping instance", it["n"], why)
        # end the game first: the driver then saves the shots of the running session, then stop the unit
        logf = f"{it['log']}/run-i{it['n']}.log"
        n0 = open(logf).read().count("done=") if os.path.exists(logf) else 0
        sh("env", f"GM_PFX={it['pfx']}", "bash", f"{T}/gmod_kill.sh")
        t_k = time.time()
        while time.time() - t_k < 25 and os.path.exists(logf) and open(logf).read().count("done=") == n0:
            time.sleep(0.5)
        sh("systemctl", "--user", "stop", it["unit"])
        sh("env", f"GM_PFX={it['pfx']}", "bash", f"{T}/gmod_kill.sh")
        if it in running:
            running.remove(it)

    def stop_all(why):
        for it in list(running):
            stop(it, why)

    def launch(n):
        it = inst(n)
        for d in (it["rec"], it["log"]):
            os.makedirs(d, exist_ok=True)
        if not os.path.isdir(it["root"]):
            log("instance", n, "has no game tree (make_instance.sh)", it["root"])
            return None
        disp = kwin_display(it)
        if not disp:
            log("instance", n, "kwin display not found")
            return None
        sh("systemctl", "--user", "reset-failed", it["unit"])
        cmd = ["systemd-run", "--user", f"--unit={it['unit']}", "-p", "MemoryMax=8G", "-p", "OOMPolicy=continue",
               "-p", f"Nice={a.nice}",
               "-p", "KillMode=control-group", "-p", f"StandardOutput=append:{it['log']}/run-i{n}.log",
               "-p", f"StandardError=append:{it['log']}/run-i{n}.log",
               f"--setenv=KDISP={disp}", f"--setenv=GM_PFX={it['pfx']}", f"--setenv=GM_LOG={it['log']}",
               f"--setenv=GM_VRAM_NEED={(a.light_vram_keep if light else a.vram_keep) + 1500}",
               f"--setenv=GM_VRAM_MIN={a.light_vram_keep if light else a.vram_keep}", f"--setenv=PATH={os.environ.get('PATH', '/usr/bin:/bin')}",
               sys.executable, "-u", f"{T}/plan_and_run.py", "--index", f"{R}/index.json", "--maps", f"{R}/maps.txt",
               "--test-maps", "gm_boreas,freddysnoevent,ttt_minecraft_b5,cinema_theatron,ph_islandhouse",
               "--rec", it["rec"], "--rec-all", roots, "--claims", claims, "--no-slot", "--pause-file", f"{pause},{mpause}",
               "--gm-root", it["root"], "--tag", f"i{n}", "--split-out", f"{R}/split_plan.json", "--per-map", str(a.per_map),
               "--shots", str(a.shots), "--round-shots", str(a.round_shots), "--rounds", str(a.rounds),
               "--max-s", str(a.max_s), "--stylized-items", f"{R}/ids_stylized.txt",
               "--priority-items", f"{R}/ids_priority.txt", "--stop-at", a.stop_at,
               "--dark-file", f"{H}/.cache/refrakt/datasets/gmod-anime/dark_dropped.json", "--after", build,
               "--hero", f"{H}/.cache/refrakt/train-gmod/hero.json"]
        if a.allow_user_game or a.light_on_user_game:  # the supervisor decides about user games
            cmd.insert(cmd.index("--after"), "--allow-user-game")
        if a.clip_frac > 0:  # clip sessions + their flow GT build (own transient unit, like the dataset build)
            clip_build = (f"systemd-run --user --collect -q -p MemoryMax=6G -p Nice={max(a.nice, 10)} "
                          f"-p StandardOutput=append:{R}/logs/clips.log -p StandardError=append:{R}/logs/clips.log "
                          f"{H}/.cache/refrakt/capture-venv/bin/python -u {os.path.normpath(T + '/../flow/gmod_flow_gt.py')} "
                          f"--rec {it['rec']} --out {H}/.cache/refrakt/datasets/gmod-clips --split {R}/split_plan.json "
                          f"--stride {a.clip_stride} --delete-raw")
            cmd[cmd.index("--after"):cmd.index("--after")] = [
                "--clip-frac", str(a.clip_frac), "--clips", str(a.clips), "--after-clip", clip_build]
        r = sh(*cmd)
        log("started instance", n, "display", disp, r.stderr.strip())
        it["t"] = time.time()
        return it

    try:
        while True:
            lt = time.localtime()
            # Xid / user game: stop everything
            xid = xid_since(t_start) or [r for r in roots.split(",") if os.path.exists(os.path.join(r, "XID_STOP"))]
            if xid:
                stop_all("Xid")
                for r in roots.split(","):
                    if os.path.isdir(r):
                        open(os.path.join(r, "XID_STOP"), "a").write("\n".join(map(str, xid)) + "\n")
                log("Xid: all GPU work stopped", xid[:2])
                return 3
            g = None if a.allow_user_game else user_gaming()
            if a.light_on_user_game:
                if g:
                    if not light:
                        log("user game running: light mode (1 instance, keep", a.light_vram_keep, "MiB VRAM):", g[:120])
                    light, t_game = True, time.time()
                    while len(running) > 1:
                        stop(max(running, key=lambda i: i["t"]), "user game: light mode")
                    if free_vram() < a.light_vram_keep and running:
                        stop(max(running, key=lambda i: i["t"]), f"user game: free VRAM {free_vram()} MiB")
                        blocked_until = time.time() + 10 * 60
                elif light and time.time() - t_game > a.user_quiet_min * 60:
                    light = False
                    log(f"no user game for {a.user_quiet_min:.0f} min: full mode ({a.max_inst} instances)")
                g = None
            if g:
                stop_all("user game")
                log("USER GAME RUNNING:", g)
                return 2
            # instances that ended by themselves
            for it in list(running):
                if not active(it["unit"]):
                    log("instance", it["n"], "ended:",
                        sh("systemctl", "--user", "show", "-p", "Result", "--value", it["unit"]).stdout.strip())
                    running.remove(it)
            ma = mem_avail_gb()
            if ma < 4 and running:
                newest = max(running, key=lambda i: i["t"])
                stop(newest, f"MemAvailable {ma:.1f} GB < 4")
                blocked_until = time.time() + 20 * 60
            if a.mem_pause_gb:  # RAM low: instances finish their session, then wait (hysteresis +1 GB)
                if ma < a.mem_pause_gb and not os.path.exists(mpause):
                    open(mpause, "w").write(f"{ma:.1f}")
                    log(f"MemAvailable {ma:.1f} GB < {a.mem_pause_gb}: pausing between sessions")
                elif ma > a.mem_pause_gb + 1 and os.path.exists(mpause):
                    os.unlink(mpause)
                    log(f"MemAvailable {ma:.1f} GB: resuming")
            past = lt.tm_hour * 60 + lt.tm_min >= hh * 60 + mm
            if past and not running:
                log("stop time reached, all instances done")
                return 0
            # slot request from another agent: pause between sessions, lend the slot
            rq = f"{LOCKS}/slot-request"
            if os.path.exists(rq) and os.path.getmtime(rq) != req_seen:
                req_seen = os.path.getmtime(rq)
                log("slot-request seen: pausing instances between sessions")
                open(pause, "w").write(str(os.getpid()))
                t_p = time.time()
                while time.time() - t_p < 40 * 60:
                    if not os.path.exists(rq):
                        break
                    live = [it for it in running if active(it["unit"])]
                    if all(os.path.exists(f"{pause}.i{it['n']}.ack") for it in live):
                        break
                    if xid_since(t_start):
                        break
                    time.sleep(10)
                if not os.path.exists(rq):
                    log("slot-request withdrawn: resuming")
                    os.unlink(pause)
                    continue
                for it in list(running):  # nothing of ours may hold the GPU while lent
                    sh("env", f"GM_PFX={it['pfx']}", "bash", f"{T}/gmod_kill.sh")
                fcntl.flock(slot, fcntl.LOCK_UN)
                log(f"released capture slot for {a.lend_min:.0f} min")
                t_l = time.time()
                while time.time() - t_l < a.lend_min * 60 and (os.path.exists(rq) or time.time() - t_l < 120):
                    time.sleep(10)
                log("waiting for capture slot")
                fcntl.flock(slot, fcntl.LOCK_EX)
                log("got capture slot back")
                os.unlink(pause)
                continue
            # ramp up
            free = free_vram()
            max_inst = 1 if light else a.max_inst
            keep = a.light_vram_keep if light else a.vram_keep
            if (not past and len(running) < max_inst and time.time() - t_last > a.ramp_min * 60
                    and time.time() > blocked_until and ma > 8 and free > max(3000, keep + 1500)):
                used = {it["n"] for it in running}
                n = min(set(range(1, max_inst + 1)) - used)
                it = launch(n)
                t_last = time.time()
                if it:
                    running.append(it)
            elif not running and not past and len(running) < a.max_inst and int(time.time()) % 300 < 15:
                log(f"waiting to start: MemAvailable {ma:.1f} GB, free VRAM {free} MiB")
            time.sleep(15)
    finally:
        if not handover:
            stop_all("supervisor exit")
        slot.close()


if __name__ == "__main__":
    sys.exit(main())

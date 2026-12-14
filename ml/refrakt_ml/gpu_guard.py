# SPDX-License-Identifier: MIT-0
"""GPU guard for long training jobs on a shared card (docs/depth-capture-rules.md, GPU sharing).

    python -m refrakt_ml.gpu_guard --pidfile ~/.cache/refrakt/train-multi/main.pid [--min-free-mb 2500]

Every few seconds:
  * free VRAM < --min-free-mb -> SIGSTOP the guarded processes (pidfile: one pid per line, re-read each
    poll); SIGCONT once free VRAM > min + --hysteresis-mb (a stopped process keeps its VRAM, so the
    jobs must also cap themselves, see train_multi --vram-cap-gb);
  * an Xid in the kernel log (since the guard started) -> SIGKILL the guarded processes and exit;
  * file PAUSE next to the pidfile -> SIGSTOP (manual pause, e.g. the user is playing); removed -> SIGCONT.
Every state change is appended to guard.log next to the pidfile.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

from .promote import slot_held


def free_mb():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    return int(o[0]) if o else -1


def xid_since(since):
    o = subprocess.run(["journalctl", "-k", "--since", since, "--no-pager", "-q"], capture_output=True, text=True,
                       timeout=20).stdout
    return [l for l in o.splitlines() if "Xid" in l]


def pids(pidfile):
    try:
        return [int(x) for x in open(pidfile).read().split() if x.strip().isdigit()]
    except OSError:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pidfile", required=True)
    ap.add_argument("--min-free-mb", type=int, default=2500)
    ap.add_argument("--full-free-mb", type=int, default=1000, help="floor while no game holds capture-slot-1")
    ap.add_argument("--hysteresis-mb", type=int, default=700)
    ap.add_argument("--interval", type=float, default=3.0)
    a = ap.parse_args(argv)
    d = os.path.dirname(os.path.abspath(a.pidfile))
    logf = open(os.path.join(d, "guard.log"), "a")
    since = time.strftime("%Y-%m-%d %H:%M:%S")

    def log(msg):
        logf.write(f"{time.strftime('%F %T')} {msg}\n")
        logf.flush()
    log(f"guard start, min free {a.min_free_mb} MB")
    stopped, reason = False, ""
    n = 0
    while True:
        n += 1
        try:
            fm = free_mb()
        except (OSError, subprocess.SubprocessError):
            fm = -1
        ps = pids(a.pidfile)
        if n % 10 == 1:
            x = xid_since(since)
            if x:
                for p in ps:
                    try:
                        os.kill(p, signal.SIGKILL)
                    except OSError:
                        pass
                log(f"XID -> killed {ps}: {x[-1]}")
                open(os.path.join(d, "XID-STOPPED"), "w").write("\n".join(x) + "\n")
                return 2
        manual = os.path.exists(os.path.join(d, "PAUSE"))
        floor = a.min_free_mb if slot_held() else a.full_free_mb  # a game is capturing -> 2.5 GB, else 1 GB
        want_stop = manual or (0 <= fm < floor) or (stopped and reason == "vram" and fm < floor + a.hysteresis_mb)
        if want_stop and not stopped:
            reason = "manual" if manual else "vram"
            for p in ps:
                try:
                    os.kill(p, signal.SIGSTOP)
                except OSError:
                    pass
            stopped = True
            log(f"SIGSTOP {ps} ({reason}, free {fm} MB)")
        elif stopped and not want_stop:
            for p in ps:
                try:
                    os.kill(p, signal.SIGCONT)
                except OSError:
                    pass
            stopped = False
            log(f"SIGCONT {ps} (free {fm} MB)")
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())

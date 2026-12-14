#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Sample per-process RSS, open fds, threads and VRAM (nvidia-smi compute apps)
of every process whose command line contains MATCH, every INTERVAL seconds,
into a CSV (t,pid,rss_mb,fds,threads,vram_mb,gpu_used_mb). Runs until
--stop-file exists or --duration elapses. Read-only: never signals anything.

  sample.py --match 'refraktd --socket /tmp/x' --out soak.csv [--interval 10]
"""
import argparse
import os
import subprocess
import sys
import time


def procs(match):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if match in cmd and "sample.py" not in cmd:
            out.append(int(p))
    return out


def stat(pid):
    rss = thr = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024
                elif line.startswith("Threads:"):
                    thr = int(line.split()[1])
        fds = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return None
    return rss, fds, thr


def vram():
    per, used = {}, 0.0
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        for line in r.stdout.splitlines():
            a = [x.strip() for x in line.split(",")]
            if len(a) == 2 and a[0].isdigit():
                try:
                    per[int(a[0])] = float(a[1])
                except ValueError:
                    per[int(a[0])] = 0.0
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        used = float(r.stdout.split()[0])
    except Exception:
        pass
    return per, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--stop-file", default="")
    a = ap.parse_args()
    t0 = time.time()
    new = not os.path.exists(a.out)
    with open(a.out, "a", buffering=1) as f:
        if new:
            f.write("t,pid,rss_mb,fds,threads,vram_mb,gpu_used_mb\n")
        while True:
            per, used = vram()
            t = time.time() - t0
            for pid in procs(a.match):
                s = stat(pid)
                if s:
                    f.write(f"{t:.1f},{pid},{s[0]:.1f},{s[1]},{s[2]},{per.get(pid, -1)},{used}\n")
            if a.duration and t > a.duration:
                break
            if a.stop_file and os.path.exists(a.stop_file):
                break
            time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: MIT-0
"""Pulse the injector's record trigger: short consecutive-frame bursts at a fixed interval, so a
long game session yields many independent frame pairs without filling the disk.

    clip_pulse.py TRIGGER_FILE REC_DIR [--on 0.15] [--every 3] [--max-gb 60] [--secs 1800]

Writes "1" to TRIGGER_FILE for --on seconds every --every seconds (the recorder starts a new clip on
every off->on edge, REFRAKT_RECORD_BURST frames at a time), stops when REC_DIR exceeds --max-gb or
after --secs, and always leaves "0" in the file.
"""
import argparse
import os
import time


def du_gb(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trigger")
    ap.add_argument("rec")
    ap.add_argument("--on", type=float, default=0.15)
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--max-gb", type=float, default=60.0)
    ap.add_argument("--secs", type=float, default=1800.0)
    a = ap.parse_args()
    t0 = time.time()
    n = 0
    try:
        while time.time() - t0 < a.secs:
            if n % 10 == 0 and du_gb(a.rec) > a.max_gb:
                print("rec dir over", a.max_gb, "GB: stopping", flush=True)
                break
            open(a.trigger, "w").write("1")
            time.sleep(a.on)
            open(a.trigger, "w").write("0")
            n += 1
            time.sleep(max(0.0, a.every - a.on))
    finally:
        open(a.trigger, "w").write("0")
    print("pulses", n, flush=True)


if __name__ == "__main__":
    main()

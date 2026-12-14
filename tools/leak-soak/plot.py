#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Plot sample.py CSVs: RSS, open fds, threads and VRAM over time, one line per
run (label=path pairs), PIDs of one run concatenated (daemon restarts show as
gaps). Prints the per-run slope of a linear fit over the second half (MB/h,
fds/h), the numbers a leak shows up in.

  plot.py OUT.png "title" before=a.csv after=b.csv@pids.txt ...
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = [("rss_mb", "RSS (MiB)"), ("fds", "open fds"), ("threads", "threads"), ("vram_mb", "VRAM, nvidia-smi (MiB)")]
COLORS = ["#c0392b", "#2471a3", "#239b56", "#7d3c98", "#b9770e"]


def load(spec):
    """CSV path, optionally CSV@PIDFILE: keep only the PIDs listed (one per line)."""
    path, _, pidfile = spec.partition("@")
    keep = None
    if pidfile:
        with open(pidfile) as f:
            keep = {float(x) for x in f.read().split() if x.strip().isdigit()}
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            row = {k: float(v) for k, v in r.items()}
            if keep is None or row["pid"] in keep:
                rows.append(row)
    return rows


def slope(xs, ys):
    n = len(xs)
    if n < 4:
        return 0.0
    xs, ys = xs[n // 2:], ys[n // 2:]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    d = sum((x - mx) ** 2 for x in xs)
    return 0.0 if d == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / d * 3600.0


def main():
    out, title, runs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(10, 2.4 * len(METRICS)), sharex=True)
    for i, (label, path) in enumerate(runs):
        rows = load(path)
        c = COLORS[i % len(COLORS)]
        for ax, (key, name) in zip(axes, METRICS):
            first = True
            for pid in sorted({r["pid"] for r in rows}, key=lambda p: min(r["t"] for r in rows if r["pid"] == p)):
                pts = [(r["t"] / 60, r[key]) for r in rows if r["pid"] == pid and r[key] >= 0]
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=1.2, label=label if first else None)
                first = False
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)
        # Slopes over the longest-lived PID (one process, no restart steps).
        pid = max({r["pid"] for r in rows}, key=lambda p: sum(1 for r in rows if r["pid"] == p))
        pr = [r for r in rows if r["pid"] == pid]
        ts = [r["t"] for r in pr]
        print(f"{label}: {len(rows)} samples, {len({r['pid'] for r in rows})} pids, "
              f"{(max(ts) - min(ts)) / 60:.0f} min on pid {int(pid)}; second-half slope: "
              + ", ".join(f"{k} {slope(ts, [r[k] for r in pr]):+.1f}/h" for k, _ in METRICS))
    axes[0].set_title(title)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("minutes")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()

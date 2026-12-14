#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Summarise refrakt-latency-app CSVs: present->displayed latency (present
wait) and frame interval, plus the delta of each run vs the first (direct)."""
import csv
import sys


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(path, skip=60):
    rows = list(csv.DictReader(open(path)))[skip:]  # drop warm-up frames
    lat = [(int(r["t_done_ns"]) - int(r["t_present_ns"])) / 1e6
           for r in rows if int(r["t_done_ns"]) > 0]
    pres = [int(r["t_present_ns"]) for r in rows]
    iv = [(b - a) / 1e6 for a, b in zip(pres, pres[1:])]
    return lat, iv


def summarise(paths, refresh_hz=60.0):
    out, base = [], None
    for p in paths:
        lat, iv = load(p)
        name = p.rsplit("/", 1)[-1].removesuffix(".csv")
        s = {"name": name, "n": len(lat), "lat_p50": pct(lat, 50), "lat_p99": pct(lat, 99),
             "iv_p50": pct(iv, 50), "iv_p99": pct(iv, 99)}
        if base is None:
            base = s
        s["delta_p50"] = s["lat_p50"] - base["lat_p50"]
        s["delta_refreshes"] = s["delta_p50"] * refresh_hz / 1000.0
        out.append(s)
    return out


def main(argv):
    if not argv:
        print("usage: analyze.py direct.csv nested.csv [refrakt.csv]")
        return 2
    print(f"{'run':<10}{'n':>6}{'lat p50':>10}{'lat p99':>10}{'int p50':>10}"
          f"{'int p99':>10}{'Δp50 ms':>10}{'Δ refr.':>9}")
    for s in summarise(argv):
        print(f"{s['name']:<10}{s['n']:>6}{s['lat_p50']:>10.2f}{s['lat_p99']:>10.2f}"
              f"{s['iv_p50']:>10.2f}{s['iv_p99']:>10.2f}{s['delta_p50']:>10.2f}"
              f"{s['delta_refreshes']:>9.2f}")
    print("lat = vkQueuePresentKHR -> vkWaitForPresentKHR return (ms); "
          "n = frames with present-wait data")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

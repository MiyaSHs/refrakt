#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Join refrakt-latency-app CSVs with the layer probe CSV (REFRAKT_PROBE_OUT).

Per app frame f (CLOCK_MONOTONIC everywhere):
  A  = app vkQueuePresentKHR
  G  = first gamescope vkQueuePresentKHR whose image shows frame id f (probe P line)
  D  = first return of gamescope's vkWaitForPresentKHR for an id >= that
       present (probe W line) = "displayed" by the parent compositor
  Wa = app vkWaitForPresentKHR return (what gamescope reports to the app)
Usage: analyze_probe.py NAME=app.csv[,probe.csv] ...   (first = baseline)
"""
import bisect
import csv
import sys


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load_app(path):
    return [(int(r["frame"]), int(r["t_present_ns"]), int(r["t_done_ns"]))
            for r in csv.DictReader(open(path))]


def load_probe(path):
    first_seen, waits = {}, []
    for r in csv.reader(open(path)):
        if not r or r[0] == "kind":
            continue
        if r[0] == "P":
            t, pid, fid = int(r[2]), int(r[3]), int(r[4])
            if fid >= 0 and fid not in first_seen:
                first_seen[fid] = (t, pid)
        elif r[0] == "W" and r[3] == "0":
            waits.append((int(r[2]), int(r[1])))
    waits.sort()
    return first_seen, waits


def analyse(app_csv, probe_csv=None, skip=60, tail=30, hz=60.0):
    rows = load_app(app_csv)
    rows = rows[skip:len(rows) - tail]
    res = {"A>Wa": [], "A>G": [], "G>D": [], "A>D": [], "D-Wa": []}
    pres = [a for _, a, _ in rows]
    res["interval"] = [(b - a) / 1e6 for a, b in zip(pres, pres[1:])]
    missing = 0
    fs, waits = load_probe(probe_csv) if probe_csv else ({}, [])
    wt = [t for t, _ in waits]
    for f, a, wa in rows:
        if wa:
            res["A>Wa"].append((wa - a) / 1e6)
        if not probe_csv:
            continue
        if f not in fs:
            missing += 1
            continue
        g, pid = fs[f]
        res["A>G"].append((g - a) / 1e6)
        i = bisect.bisect_left(wt, g)
        while i < len(waits) and waits[i][1] < pid:
            i += 1
        if i < len(waits):
            d = waits[i][0]
            res["G>D"].append((d - g) / 1e6)
            res["A>D"].append((d - a) / 1e6)
            if wa:
                res["D-Wa"].append((wa - d) / 1e6)
    res["missing"] = missing
    res["n"] = len(rows)
    return res


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    keys = ["A>G", "G>D", "A>D", "A>Wa", "D-Wa", "interval"]
    print(f"{'config':<22}{'n':>5}{'miss':>5}" + "".join(f"{k + ' p50/p95':>18}" for k in keys))
    base = None
    for arg in argv:
        name, files = arg.split("=", 1)
        parts = files.split(",")
        r = analyse(parts[0], parts[1] if len(parts) > 1 and parts[1] else None)
        cells = "".join(f"{pct(r[k], 50):>9.2f}/{pct(r[k], 95):<8.2f}" for k in keys)
        e2e = pct(r["A>D"], 50) if r["A>D"] else pct(r["A>Wa"], 50)
        if base is None:
            base = e2e
        print(f"{name:<22}{r['n']:>5}{r['missing']:>5}{cells}  e2e p50 {e2e:6.2f} ms"
              f" (+{(e2e - base) * 60 / 1000:4.2f} refr)")
    print("ms; A=app present, G=gamescope present showing that frame, D=gamescope present-wait "
          "return, Wa=app present-wait return. e2e = A>D if probed else A>Wa; miss = frames never "
          "composited by gamescope")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

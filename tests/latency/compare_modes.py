# SPDX-License-Identifier: MIT-0
"""Summarise compare-modes.sh output.

    python3 compare_modes.py OUT [--md]

Per scenario and config (all rounds pooled, first 60 frames dropped):
  e2e    t_done - t_acquire: input sample -> shown (present wait). Direct/injector:
         KWin's presentation time. Post mode: gamescope's own present-wait, i.e.
         when gamescope consumed the frame, so gamescope's commit -> KWin shown
         (gs>D, from refrakt_present_log) is added (p50 of the run) to give e2e+.
  fps    frames / time; p99 ft = 99th percentile present-to-present interval.
Medians of per-round p50s are also printed (spread = min..max over rounds).
"""
import csv, glob, os, re, statistics, sys

SKIP = 60


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def app_stats(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["t_acquire_ns"]), int(r["t_present_ns"]), int(r["t_done_ns"])))
    rows = rows[SKIP:]
    e2e = [(d - a) / 1e6 for a, p, d in rows if d > a]
    pres = [p for a, p, d in rows]
    ft = [(b - a) / 1e6 for a, b in zip(pres, pres[1:])]
    fps = (len(pres) - 1) / ((pres[-1] - pres[0]) / 1e9) if len(pres) > 1 else float("nan")
    return e2e, ft, fps


def gs_stats(path):
    gd = []
    if not os.path.exists(path):
        return gd, 0
    comp = 0
    for line in open(path, errors="replace"):
        m = re.search(r"refrakt-present composite=(\d) commit=(\d+) presented=(\d+)", line)
        if m and int(m.group(3)) > 0:
            gd.append((int(m.group(3)) - int(m.group(2))) / 1e6)
            comp += int(m.group(1))
    return gd[SKIP:], comp


def main():
    out = sys.argv[1]
    md = "--md" in sys.argv
    runs = {}
    for p in sorted(glob.glob(os.path.join(out, "*.app.csv"))):
        name = os.path.basename(p)[:-len(".app.csv")]
        scen, cfg, rd = name.rsplit(".", 2)
        runs.setdefault((scen, cfg), []).append(p)
    order = ["stock", "inj-off", "inj-auto", "inj-nvnomarkers", "inj-limiter", "post-old-off", "post-off-before",
             "post-off", "post-preset"]
    order += sorted({k[1] for k in runs} - set(order))
    if md:
        print("| scenario | config | e2e p50 ms | e2e p95 | gs>D p50 | fps | frametime p99 ms | rounds (e2e p50 min..max) |")
        print("|---|---|---|---|---|---|---|---|")
    for scen in sorted({k[0] for k in runs}):
        for cfg in order:
            ps = runs.get((scen, cfg))
            if not ps:
                continue
            E, F, FPS, G, per = [], [], [], [], []
            for p in ps:
                e2e, ft, fps = app_stats(p)
                gd, _ = gs_stats(p.replace(".app.csv", ".gs.log"))
                add = statistics.median(gd) if gd else 0.0
                e = [x + add for x in e2e]
                E += e; F += ft; FPS.append(fps); G += gd
                if e:
                    per.append(statistics.median(e))
            row = (scen, cfg, pct(E, .5), pct(E, .95), pct(G, .5) if G else float("nan"),
                   statistics.mean(FPS), pct(F, .99), f"{min(per):.1f}..{max(per):.1f}" if per else "-")
            if md:
                print("| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %s |" % row)
            else:
                print("%-6s %-13s e2e p50 %6.1f p95 %6.1f  gs>D %5.1f  fps %6.1f  ft p99 %6.1f  rounds %s" % row)


if __name__ == "__main__":
    main()

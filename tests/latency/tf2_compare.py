# SPDX-License-Identifier: MIT-0
"""Summarise tf2-compare.sh output.

    python3 tf2_compare.py OUT [--md]

Per config (rounds pooled):
  fps, frametime p99   MangoHud per-frame log if present, else the present times
                       of refrakt's REFRAKT_LL_LOG (all configs)
  render p50/p95       refrakt REFRAKT_LL_LOG: the game's
                       input sample (previous present returned) -> its frame done on the GPU
  gs>D p50             post mode: gamescope commit -> KWin presented (refrakt_present_log)
"""
import csv, glob, os, re, statistics, sys


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def mangohud(d):
    ft = []
    for f in glob.glob(os.path.join(d, "*.csv")):
        if f.endswith("_summary.csv"):
            continue
        lines = open(f, errors="replace").read().splitlines()
        hdr = next((i for i, l in enumerate(lines) if l.startswith("fps,")), None)
        if hdr is None:
            continue
        for r in csv.DictReader(lines[hdr:]):
            try:
                ft.append(float(r["frametime"]))
            except (KeyError, ValueError):
                pass
    return ft


def window(base):
    try:
        return int(open(base + ".window.start").read()), int(open(base + ".window.end").read())
    except (OSError, ValueError):
        return None


def frames(base):
    p = base + ".frames.csv"
    if not os.path.exists(p):
        return [], []
    w = window(base)
    lat, pres = [], []
    # the log uses CLOCK_MONOTONIC, the window wall clock: use the last SECS of frames instead
    rows = [tuple(map(int, r)) for r in csv.reader(open(p)) if len(r) == 3 and all(x.isdigit() for x in r)]
    rows = rows[:-1]  # the last line may be cut off (game killed)
    if w and rows:
        span = w[1] - w[0]
        end = rows[-1][1] - 4_000_000_000  # killed ~4 s after the window
        rows = [r for r in rows if end - span <= r[1] <= end]
    for s, pr, d in rows:
        lat.append((d - s) / 1e6)
        pres.append(pr)
    return lat, pres


def gsd(base):
    out = []
    p = base + ".gs.log"
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            m = re.search(r"refrakt-present composite=(\d) commit=(\d+) presented=(\d+)", line)
            if m and int(m.group(3)) > 0:
                out.append((int(m.group(3)) - int(m.group(2))) / 1e6)
    return out[len(out) // 3:]


def main():
    out = sys.argv[1]
    md = "--md" in sys.argv
    cfgs = {}
    for d in sorted(glob.glob(os.path.join(out, "*.r*.mh"))):
        base = d[:-3]
        cfg = os.path.basename(base).rsplit(".", 1)[0]
        cfgs.setdefault(cfg, []).append(base)
    order = ["stock", "inj-off", "inj-auto", "inj-limiter", "post-off", "post-preset"]
    if md:
        print("| config | fps | frametime p99 ms | render latency p50 ms | p95 | gs>D p50 ms | rounds |")
        print("|---|---|---|---|---|---|---|")
    for cfg in order + sorted(set(cfgs) - set(order)):
        if cfg not in cfgs:
            continue
        FT, L, G, n = [], [], [], 0
        for b in cfgs[cfg]:
            lat, pres = frames(b)
            ft = mangohud(b + ".mh") or [(b2 - a) / 1e6 for a, b2 in zip(pres, pres[1:])]
            if ft:
                n += 1
            FT += ft
            L += lat
            G += gsd(b)
        fps = 1000.0 / statistics.mean(FT) if FT else float("nan")
        row = (cfg, fps, pct(FT, .99), pct(L, .5), pct(L, .95), pct(G, .5) if G else float("nan"), n)
        if md:
            print("| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %d |" % row)
        else:
            print("%-12s fps %6.1f  ft p99 %6.1f  render p50 %6.1f p95 %6.1f  gs>D %5.1f  rounds %d" % row)


if __name__ == "__main__":
    main()

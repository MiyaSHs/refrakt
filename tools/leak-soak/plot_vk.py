#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Plot vk_soak.py runs as small multiples (one metric per panel, shared time axis).

  plot_vk.py --out vk-x.png --title "..." --comm mpv  LABEL=SOAK_DIR [LABEL=SOAK_DIR]

Panels: RSS, open fds, VRAM (nvidia-smi, per PID), Vulkan device memory and live
Vulkan objects (VK_LAYER_REFRAKT_objcount; images+buffers+views+memory+semaphores+
fences+events+pools+pipelines+layouts+samplers+query pools+OF sessions). A process
that restarts (game restart in layer mode) is drawn as separate segments in the
same colour. Vertical marks: mocked device loss (fault injection) and game restarts.
"""
import argparse
import csv
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4 (fixed order)
TEXT, TEXT2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
OBJ = ["images", "buffers", "image_views", "buffer_views", "memory", "semaphores", "fences", "events",
       "cmd_pools", "desc_pools", "pipelines", "pipe_layouts", "set_layouts", "samplers", "query_pools",
       "of_sessions"]


def hms(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


def load(d, comm):
    rows = list(csv.DictReader(open(os.path.join(d, "samples.csv"))))
    rows = [r for r in rows if r["comm"].startswith(comm)]
    by = {}
    for r in rows:
        by.setdefault(int(r["pid"]), []).append(r)
    tl = open(os.path.join(d, "timeline.log")).read().splitlines()
    t0 = hms(tl[0].split()[0])
    marks = []
    for line in tl:
        if "game restart" in line:
            marks.append(("restart", (hms(line.split()[0]) - t0) / 60))
    for lg in ("layer.log", "hook.log"):
        p = os.path.join(d, lg)
        if os.path.exists(p):
            for line in open(p, errors="replace"):
                if "fault injection" in line:
                    marks.append(("fault", (hms(line.split()[0]) - t0) / 60))
                    break
    oc = {}
    for pid, rs in by.items():
        f = os.path.join(d, f"oc-{pid}.csv")
        if not os.path.exists(f):
            continue
        rows_oc = [r for r in csv.DictReader(open(f)) if r["t"] != "t"]
        if not rows_oc:
            continue
        # objcount t counts from vkCreateInstance: its start = file mtime - last t
        mt = os.stat(f).st_mtime
        lt = time.localtime(mt)
        day0 = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
        off = (mt - float(rows_oc[-1]["t"])) - (day0 + t0)
        pts = [((float(r["t"]) + off) / 60, float(r["mem_mb"]), sum(int(r[k]) for k in OBJ if k in r)) for r in rows_oc]
        oc[pid] = pts
    return by, oc, marks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--comm", default="mpv")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    panels = [("RSS (MiB)", "rss"), ("open fds", "fds"), ("VRAM, nvidia-smi (MiB)", "vram"),
              ("Vulkan device memory (MiB)", "ocmem"), ("live Vulkan objects", "ocobj")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.1 * len(panels) + 0.8), sharex=True)
    for i, (label, d) in enumerate(runs):
        by, oc, marks = load(d, a.comm)
        c = COLORS[i % len(COLORS)]
        for ax, (_, key) in zip(axes, panels):
            first = True
            if key.startswith("oc"):
                for pid, pts in oc.items():
                    xs = [p[0] for p in pts]
                    ys = [p[1] if key == "ocmem" else p[2] for p in pts]
                    ax.plot(xs, ys, color=c, lw=2, label=label if first else None)
                    first = False
            else:
                col = {"rss": "rss_mb", "fds": "fds", "vram": "vram_mb"}[key]
                for pid, rs in by.items():
                    pts = [(float(r["t"]) / 60, float(r[col])) for r in rs if float(r[col]) >= 0]
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2, label=label if first else None)
                    first = False
            for kind, x in marks:
                ax.axvline(x, color=c if kind == "fault" else TEXT2, lw=1, ls="--" if kind == "fault" else ":")
    for ax, (label, _) in zip(axes, panels):
        ax.set_ylabel(label, color=TEXT2, fontsize=9)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("minutes since start (dotted: game restart, dashed: mocked device loss)", color=TEXT2,
                        fontsize=9)
    if len(runs) > 1:
        axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(a.title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

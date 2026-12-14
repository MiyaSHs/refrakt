# SPDX-License-Identifier: MIT-0
"""Silhouette contrast of synthetic characters: can the RGB show where the mask says a character is?

A white character on a white plate is present in depth and mask but invisible in RGB; training on it teaches the
model to invent shapes. Per character instance we walk its mask boundary and compare the mean CIE Lab colour of
a thin band just inside (BAND px) with a band just outside (local means over a small window, so JPEG noise,
grain and fine texture do not count). Per character:

    nb      boundary pixels with both bands present (frame edges are not boundary)
    de50    median Delta E (CIE76) along the boundary
    low     fraction of the boundary with Delta E < the adaptive threshold (LOW_DE, lowered in dark areas so
            dim scenes are not flagged for being dim)

    lows    the same share at the calibration thresholds CAL_DE

Score per character = max(share below LOW_DE, 2 x share below EXACT_DE = 2). A frame is rejected when a character
with at least MIN_NB boundary pixels scores >= REJECT_LOW: >= 25 % of its silhouette below Delta E 4, or >= 12.5 %
practically identical to the backdrop (white on white). Calibrated on synth-studio / synth-posed / synth-maps
(2026-12-14): soft but visible edges (grey suit on a grey plate) have ~0 share below 2 and stay; dim scenes get
the threshold scaled down to half below L 40.

    PY=~/.cache/refrakt/ml-venv/bin/python; cd ml
    nice -n 19 $PY -m refrakt_ml.synth.contrast scan --names synth-studio,synth-posed,synth-maps
    $PY -m refrakt_ml.synth.contrast reject            # -> ~/.cache/refrakt/train-multi/contrast/<name>.reject.json
    $PY -m refrakt_ml.synth.contrast sheet OUT_DIR     # worst 32 + 32 around the threshold per dataset

Training (multidata.load_dataset) skips the ids in `<name>.reject.json` (REFRAKT_CONTRAST_REJECT=0 turns it off).
The studio generator calls `frame_ok()` on every rendered frame and re-renders failures.
"""
import argparse
import json
import os

import numpy as np

CDIR = os.path.expanduser(os.environ.get("REFRAKT_CONTRAST_DIR", "~/.cache/refrakt/train-multi/contrast"))
BAND = 3          # px inside / outside the boundary (at 1024x576)
LOW_DE = 4        # Delta E below this is "low contrast" at normal brightness (one of CAL_DE)
DARK_L = 40.0     # below this mean L (of both sides) the threshold scales down ...
DARK_MIN = 0.5    # ... to at most half
MIN_NB = 150      # characters with shorter visible boundaries (far, tiny) are not judged
EXACT_DE, EXACT_W = 2, 2.0  # near-identical colour (white on white): its share counts double
CAL_DE = (2, 3, 4, 5, 7)  # extra thresholds kept in the scan stats (calibration)
REJECT_LOW = 0.25  # frame rejected when a judged character has >= this share of low-contrast boundary


def _lab(rgb):
    import cv2
    return cv2.cvtColor(np.ascontiguousarray(rgb, np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def char_contrast(rgb, mask, band=BAND, lab=None):
    """rgb uint8 (H, W, 3), mask uint8 (H, W) 0 = backdrop, 1..n = instance. -> {iid: stats dict}."""
    import cv2
    lab = _lab(rgb) if lab is None else lab
    H, W = mask.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    k3 = np.ones((3, 3), np.uint8)
    win = (4 * band + 1, 4 * band + 1)
    out = {}
    for i in np.unique(mask):
        if i == 0:
            continue
        ys, xs = np.nonzero(mask == i)
        pad = 3 * band + 3
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        m = (mask[y0:y1, x0:x1] == i).astype(np.uint8)
        L = lab[y0:y1, x0:x1]
        # replicate border: the frame edge is not a silhouette edge (crop edges inside the frame have margin)
        er = cv2.erode(m, k, borderType=cv2.BORDER_REPLICATE)
        di = cv2.dilate(m, k, borderType=cv2.BORDER_REPLICATE)
        b_in = (m & (1 - er)).astype(np.float32)
        b_out = (di & (1 - m)).astype(np.float32)
        edge = (m > 0) & (cv2.erode(m, k3, borderType=cv2.BORDER_REPLICATE) == 0)
        c_in = cv2.boxFilter(b_in, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
        c_out = cv2.boxFilter(b_out, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
        sel = edge & (c_in > 0) & (c_out > 0)
        nb = int(sel.sum())
        if nb == 0:
            out[int(i)] = {"nb": 0, "area": int(m.sum()), "de50": None, "low": None, "l_in": None, "l_out": None}
            continue
        s_in = cv2.boxFilter(L * b_in[..., None], -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)[sel]
        s_out = cv2.boxFilter(L * b_out[..., None], -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)[sel]
        a = s_in / c_in[sel][:, None]
        b = s_out / c_out[sel][:, None]
        de = np.linalg.norm(a - b, axis=1)
        dark = np.clip(np.maximum(a[:, 0], b[:, 0]) / DARK_L, DARK_MIN, 1.0)
        out[int(i)] = {"nb": nb, "area": int(m.sum()), "de50": round(float(np.median(de)), 2),
                       "low": round(float((de < LOW_DE * dark).mean()), 4),
                       "lows": {str(t): round(float((de < t * dark).mean()), 4) for t in CAL_DE},
                       "l_in": round(float(a[:, 0].mean()), 1), "l_out": round(float(b[:, 0].mean()), 1)}
    return out


def _low(s, de=None):
    """Low-contrast share of one character at Delta E `de` (default LOW_DE; scan stats keep CAL_DE)."""
    de = LOW_DE if de is None else de
    return s.get("lows", {}).get(str(de), s["low"])


def score(stats, min_nb=MIN_NB):
    """Worst low-contrast score over judged characters of one frame (0 when none is judged): per character
    max(share below LOW_DE, EXACT_W x share below EXACT_DE). Soft but visible edges (grey suit on a grey plate)
    rise only at LOW_DE; lost ones (white on white) are already low at EXACT_DE."""
    v = [max(_low(s), EXACT_W * _low(s, EXACT_DE)) for s in stats.values() if s["nb"] >= min_nb and s["low"] is not None]
    return max(v) if v else 0.0


def bad(stats, reject_low=REJECT_LOW, min_nb=MIN_NB):
    return score(stats, min_nb) >= reject_low


def frame_ok(rgb, mask):
    """Generator check: -> (ok, worst low share)."""
    s = char_contrast(rgb, mask)
    w = score(s)
    return w < REJECT_LOW, w


def dominant_lab(rgb, mask, k=3):
    """Dominant character colours (Lab, up to k cluster centres with >= 10 % of character pixels)."""
    import cv2
    px = _lab(rgb)[mask > 0]
    if len(px) < 50:
        return np.zeros((0, 3), np.float32)
    px = px[:: max(1, len(px) // 4000)].astype(np.float32)
    k = min(k, len(px))
    _, lab_, cen = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 20, 0.5), 2,
                              cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab_.ravel(), minlength=k) / len(lab_)
    return cen[share >= 0.1]


def rgb_lab(c):
    """RGB float 0..1 (3,) -> Lab (3,)."""
    return _lab(np.asarray(c, np.float32).reshape(1, 1, 3) * 255)[0, 0]


# ---------------------------------------------------------------------- dataset scan / reject / sheet

def _one(args):
    root, fid = args
    import cv2
    from ..sample_io import read_rgb
    st = os.path.join(root, fid)
    try:
        rgb = read_rgb(st)
        m = cv2.imread(st + "_mask.png", cv2.IMREAD_UNCHANGED)
        if rgb is None or m is None:
            return fid, None
        if m.ndim == 3:
            m = m[..., 0]
        return fid, char_contrast(np.asarray(rgb), m)
    except Exception as e:  # noqa: BLE001
        return fid, {"error": repr(e)}


def _nice():
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass


def scan(a):
    from concurrent.futures import ProcessPoolExecutor
    _nice()
    os.makedirs(CDIR, exist_ok=True)
    for name in a.names.split(","):
        root = os.path.join(a.datasets, name)
        path = os.path.join(CDIR, name + ".stats.json")
        try:
            done = json.load(open(path))["frames"]
        except (OSError, ValueError, KeyError):
            done = {}
        ids = [json.loads(l)["id"] for l in open(os.path.join(root, "meta.jsonl"))]
        todo = [i for i in ids if i not in done and os.path.exists(os.path.join(root, i + "_mask.png"))]
        print(f"{name}: {len(ids)} frames, {len(todo)} to scan", flush=True)
        with ProcessPoolExecutor(a.workers, initializer=_nice) as ex:
            for n, (fid, s) in enumerate(ex.map(_one, [(root, i) for i in todo], chunksize=16)):
                if s is not None:
                    done[fid] = {str(k): v for k, v in s.items()} if "error" not in s else s
                if n % 2000 == 1999:
                    print(f"  {n + 1}/{len(todo)}", flush=True)
        tmp = path + ".tmp"
        json.dump({"band": BAND, "low_de": LOW_DE, "dark_l": DARK_L, "frames": done}, open(tmp, "w"))
        os.replace(tmp, path)


def load_stats(name):
    return json.load(open(os.path.join(CDIR, name + ".stats.json")))["frames"]


def reject(a):
    for name in a.names.split(","):
        fr = load_stats(name)
        sc = {f: score(s) for f, s in fr.items() if "error" not in s}
        rej = sorted(f for f, v in sc.items() if v >= a.reject_low)
        out = {"rule": f"a character with >= {MIN_NB} boundary px has >= {a.reject_low:.0%} of its boundary below "
                       f"Delta E {LOW_DE} or >= {a.reject_low / EXACT_W:.0%} below Delta E {EXACT_DE} (thresholds "
                       f"x{DARK_MIN}-1 in dark areas, L < {DARK_L}), band {BAND} px",
               "scanned": len(sc), "reject": {f: round(sc[f], 3) for f in rej}}
        p = os.path.join(CDIR, name + ".reject.json")
        tmp = p + ".tmp"
        json.dump(out, open(tmp, "w"), indent=0)
        os.replace(tmp, p)
        v = np.array(list(sc.values()))
        print(f"{name}: reject {len(rej)}/{len(sc)} ({100 * len(rej) / max(1, len(sc)):.2f} %)  "
              f"score p50 {np.percentile(v, 50):.3f} p90 {np.percentile(v, 90):.3f} p99 {np.percentile(v, 99):.3f}",
              flush=True)


def reject_ids(name):
    """Ids rejected for low silhouette contrast (empty when no list or REFRAKT_CONTRAST_REJECT=0)."""
    if os.environ.get("REFRAKT_CONTRAST_REJECT", "1") == "0":
        return set()
    try:
        with open(os.path.join(CDIR, name + ".reject.json")) as f:
            return set(json.load(f)["reject"])
    except (OSError, ValueError, KeyError):
        return set()


def _tile(root, fid, s, tw=384, th=216):
    import cv2
    from ..sample_io import read_rgb
    st = os.path.join(root, fid)
    rgb = np.asarray(read_rgb(st))
    m = cv2.imread(st + "_mask.png", cv2.IMREAD_UNCHANGED)
    if m.ndim == 3:
        m = m[..., 0]
    a = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    # mask outline drawn on a copy: the left tile is the raw RGB, the right one shows where the mask is
    b = a.copy()
    ms = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
    edge = (ms != cv2.erode(ms, np.ones((3, 3), np.uint8))) | (ms != cv2.dilate(ms, np.ones((3, 3), np.uint8)))
    b[edge & (ms > 0)] = (255, 0, 255)
    t = np.concatenate([a, b], 1)
    w = max((v for v in s.values() if v["nb"] >= MIN_NB and v["low"] is not None), key=lambda v: score({0: v}),
            default=None)
    lab = f"{fid} low {score(s):.2f}" + (f" dE50 {w['de50']} L {w['l_in']}/{w['l_out']}" if w else "")
    cv2.putText(t, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(t, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return t


def _grid(tiles, cols=4):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    return np.concatenate(rows, 0)


def sheet(a):
    import cv2
    os.makedirs(a.out_dir, exist_ok=True)
    for name in a.names.split(","):
        root = os.path.join(a.datasets, name)
        fr = {f: s for f, s in load_stats(name).items() if "error" not in s}
        order = sorted(fr, key=lambda f: -score(fr[f]))
        worst = order[:32]
        # around the threshold: 16 just above (rejected) and 16 just below (kept)
        k = next((j for j, f in enumerate(order) if score(fr[f]) < a.reject_low), len(order))
        near = order[max(0, k - 16):k] + order[k:k + 16]
        for tag, ids in (("worst", worst), ("threshold", near)):
            if not ids:
                continue
            img = _grid([_tile(root, f, fr[f]) for f in ids])
            p = os.path.join(a.out_dir, f"{name}_{tag}.jpg")
            cv2.imwrite(p, img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(p, img.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    names = "synth-studio,synth-posed,synth-maps"
    ds = os.path.expanduser("~/.cache/refrakt/datasets")
    s = sub.add_parser("scan")
    s.add_argument("--names", default=names)
    s.add_argument("--datasets", default=ds)
    s.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("reject")
    r.add_argument("--names", default=names)
    r.add_argument("--reject-low", type=float, default=REJECT_LOW)
    h = sub.add_parser("sheet")
    h.add_argument("out_dir")
    h.add_argument("--names", default=names)
    h.add_argument("--datasets", default=ds)
    h.add_argument("--reject-low", type=float, default=REJECT_LOW)
    a = ap.parse_args()
    {"scan": scan, "reject": reject, "sheet": sheet}[a.cmd](a)


if __name__ == "__main__":
    main()

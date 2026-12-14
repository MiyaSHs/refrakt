# SPDX-License-Identifier: MIT-0
"""Motion-vector metrics against engine ground truth.

Dataset layout (per frame <id>): <id>.png (current colour), <id>_prev.png,
<id>_flow.npy (f16 HxWx2, px, current -> previous: prev = p + flow(p)),
<id>_valid.png (0/255), <id>_invdepth.npy, optional <id>_occ.png (255 =
occluded), meta.jsonl (id, src_frame, prev_frame, session/clip).
Prediction dir: <id>_mv.npy (HxWx2, same convention; resampled if its size
differs) + optional <id>_conf.npy (HxW) + optional timing.json. The special
prediction "@zero" is the zero-motion baseline.

usage:
  metrics.py --dataset DIR PRED_DIR [PRED_DIR ...] [--names a,b,..] [--json out.json]
  metrics.py --table results.json [results2.json ...]     (just print)
Run with ~/.cache/refrakt/ml-venv/bin/python (numpy, scipy, PIL).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

MAG_BINS = [(0, 2), (2, 8), (8, 32), (32, np.inf)]
SPARSE_STEPS = np.linspace(0.0, 0.95, 20)
MAX_LAG = 2


SAMPLE = 4096  # per-frame sample size for the median and the confidence curves


def load_meta(ds):
    path = os.path.join(ds, "meta.jsonl")
    out = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if os.path.exists(os.path.join(ds, m["id"] + "_flow.npy")):
                out.append(m)
    else:
        for f in sorted(glob.glob(os.path.join(ds, "*_flow.npy"))):
            out.append({"id": os.path.basename(f)[:-9]})
    for i, m in enumerate(out):
        m.setdefault("src_frame", i)
        m.setdefault("clip", m.get("session", ""))
    return out


def load_png(path, gray=False):
    im = Image.open(path)
    im = im.convert("L" if gray else "RGB")
    return np.asarray(im)


def resize_field(a, H, W, vector=False):
    """Bilinear resize of an HxW(xC) field; vectors are scaled by the size ratio."""
    h, w = a.shape[:2]
    if (h, w) == (H, W):
        return a
    zy, zx = H / h, W / w
    if a.ndim == 2:
        return ndimage.zoom(a, (zy, zx), order=1)
    o = np.stack([ndimage.zoom(a[..., c], (zy, zx), order=1) for c in range(a.shape[2])], -1)
    if vector:
        o[..., 0] *= zx
        o[..., 1] *= zy
    return o


class Frame:
    """Ground truth + derived masks for one dataset frame (computed once)."""

    def __init__(self, ds, m):
        i = m["id"]
        self.id = i
        self.flow = np.load(os.path.join(ds, i + "_flow.npy")).astype(np.float32)
        H, W = self.flow.shape[:2]
        self.H, self.W = H, W
        v = os.path.join(ds, i + "_valid.png")
        valid = load_png(v, True) > 127 if os.path.exists(v) else np.ones((H, W), bool)
        self.valid = resize_nearest(valid, H, W) & np.isfinite(self.flow).all(-1)
        self.cur = load_png(os.path.join(ds, i + ".png")).astype(np.float32) / 255.0
        p = os.path.join(ds, i + "_prev.png")
        self.prev = load_png(p).astype(np.float32) / 255.0 if os.path.exists(p) else None
        o = os.path.join(ds, i + "_occ.png")
        self.occ = resize_nearest(load_png(o, True) > 127, H, W) if os.path.exists(o) else None
        d = os.path.join(ds, i + "_invdepth.npy")
        self.edges = self.thin = None
        if os.path.exists(d):
            inv = np.load(d).astype(np.float32)
            inv = np.squeeze(inv)
            inv = resize_field(inv, H, W)
            self.edges, self.thin = depth_masks(inv)
        luma = self.cur @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        mu = ndimage.uniform_filter(luma, 7)
        sd = np.sqrt(np.maximum(ndimage.uniform_filter(luma * luma, 7) - mu * mu, 0))
        self.flat = sd < 0.01
        self.textured = sd > 0.04
        self.mag = np.linalg.norm(self.flow, axis=-1)
        self.gt_warp = warp_error(self.cur, self.prev, self.flow, self.valid) if self.prev is not None else None


def resize_nearest(m, H, W):
    h, w = m.shape[:2]
    if (h, w) == (H, W):
        return m
    yi = (np.arange(H) * h // H).clip(0, h - 1)
    xi = (np.arange(W) * w // W).clip(0, w - 1)
    return m[yi][:, xi]


def depth_masks(inv):
    """(edges, thin): pixels within 2 px of an inverse-depth discontinuity
    (neighbour ratio > 1.15), and near-layer structures <= ~6 px wide."""
    d = np.maximum(inv, 1e-6)
    ratio = np.ones_like(d)
    for ax in (0, 1):
        a, b = d, np.roll(d, 1, axis=ax)
        r = np.maximum(a, b) / np.minimum(a, b)
        ratio = np.maximum(ratio, r)
    edge = ratio > 1.15
    edge[0, :] = edge[:, 0] = False
    edges = ndimage.binary_dilation(edge, iterations=2)
    # near layer: clearly in front of the farthest point of its 31x31 neighbourhood
    near = d > ndimage.minimum_filter(d, size=31) * 1.15
    opened = ndimage.binary_opening(near, structure=np.ones((7, 7), bool))
    thin = near & ~opened
    return edges, thin


def warp_error(cur, prev, mv, valid):
    """Mean |cur(p) - prev(p + mv(p))| (RGB, 0..1) over valid in-bounds pixels."""
    H, W = mv.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    qx, qy = xs + mv[..., 0], ys + mv[..., 1]
    inb = valid & (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
    if not inb.any():
        return None
    err = np.zeros((H, W), np.float32)
    for c in range(3):
        w = ndimage.map_coordinates(prev[..., c], [qy, qx], order=1, mode="nearest")
        err += np.abs(cur[..., c] - w)
    return float((err / 3)[inb].mean())


class Acc:
    def __init__(self):
        self.s = {}

    def add(self, key, epe, mask):
        if mask is None:
            return
        e = epe[mask]
        if e.size == 0:
            return
        t = self.s.setdefault(key, [0.0, 0])
        t[0] += float(e.sum())
        t[1] += int(e.size)

    def get(self, key):
        t = self.s.get(key)
        return None if not t or not t[1] else t[0] / t[1]


def load_pred(pred, fid, H, W):
    if pred == "@zero":
        return np.zeros((H, W, 2), np.float32), None
    p = os.path.join(pred, fid + "_mv.npy")
    if not os.path.exists(p):
        return None, None
    mv = resize_field(np.load(p).astype(np.float32), H, W, vector=True)
    c = os.path.join(pred, fid + "_conf.npy")
    conf = resize_field(np.squeeze(np.load(c).astype(np.float32)), H, W) if os.path.exists(c) else None
    return mv, conf


class Evaluator:
    """Accumulates one prediction's metrics frame by frame (frames are streamed:
    only the GT of N, N-1, N-2 is kept in memory)."""

    def __init__(self, pred):
        self.pred = pred
        self.acc = Acc()
        self.med, self.conf_e, self.conf_c = [], [], []
        self.warp, self.gtwarp = [], []
        self.lag = {k: [0.0, 0] for k in range(MAX_LAG + 1)}
        self.lag_frames = 0
        self.n = 0

    def step(self, f, olds):
        mv, conf = load_pred(self.pred, f.id, f.H, f.W)
        if mv is None:
            return
        self.n += 1
        if not np.isfinite(mv).all():
            mv = np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)
        acc = self.acc
        epe = np.linalg.norm(mv - f.flow, axis=-1)
        v = f.valid
        acc.add("epe", epe, v)
        out = (epe > 3.0) & (epe > 0.05 * f.mag)
        acc.add("fl", out.astype(np.float32), v)
        # bounded per-frame samples (~SAMPLE values): memory stays flat over hundreds of 1080p frames
        ev = epe[v]
        self.med.append(ev[::max(1, ev.size // SAMPLE)].astype(np.float32))
        acc.add("edges", epe, v & f.edges if f.edges is not None else None)
        acc.add("thin", epe, v & f.thin if f.thin is not None else None)
        if f.occ is not None:
            acc.add("occ", epe, v & f.occ)
            acc.add("nonocc", epe, v & ~f.occ)
        acc.add("flat", epe, v & f.flat)
        acc.add("textured", epe, v & f.textured)
        for lo, hi in MAG_BINS:
            acc.add(f"mag_{lo}_{hi}", epe, v & (f.mag >= lo) & (f.mag < hi))
        if conf is not None:
            sel = v & np.isfinite(conf)
            st = max(1, int(sel.sum()) // SAMPLE)
            self.conf_e.append(epe[sel][::st].astype(np.float32))
            self.conf_c.append(conf[sel][::st].astype(np.float32))
        if f.prev is not None:
            w = warp_error(f.cur, f.prev, mv, f.valid)
            if w is not None:
                self.warp.append(w)
                if f.gt_warp is not None:
                    self.gtwarp.append(f.gt_warp)
        # latency: prediction at N vs GT at N-k (same clip, consecutive src frames)
        if olds is not None:
            self.lag_frames += 1
            for k, o in enumerate(olds):
                e = np.linalg.norm(mv - o.flow, axis=-1)[o.valid]
                self.lag[k][0] += float(e.sum())
                self.lag[k][1] += int(e.size)

    def result(self):
        if self.n == 0:
            return None
        acc = self.acc
        r = {"frames": self.n}
        allm = np.concatenate(self.med) if self.med else np.zeros(0)
        r["epe"] = acc.get("epe")
        r["epe_median"] = float(np.median(allm)) if allm.size else None
        r["fl_pct"] = None if acc.get("fl") is None else 100.0 * acc.get("fl")
        for k in ("edges", "thin", "occ", "nonocc", "flat", "textured"):
            r["epe_" + k] = acc.get(k)
        r["epe_by_mag"] = {f"{lo}-{hi if np.isfinite(hi) else 'inf'}": acc.get(f"mag_{lo}_{hi}")
                           for lo, hi in MAG_BINS}
        if self.conf_e:
            e = np.concatenate(self.conf_e)
            c = np.concatenate(self.conf_c)
            order = np.argsort(-c, kind="stable")  # most confident first
            q = max(1, e.size // 5)
            r["conf_top20_epe"] = float(e[order[:q]].mean())
            r["conf_bottom20_epe"] = float(e[order[-q:]].mean())
            es, eo = e[order], np.sort(e)
            cs_es, cs_eo = np.cumsum(es, dtype=np.float64), np.cumsum(eo, dtype=np.float64)
            curve, oracle = [], []
            for fr in SPARSE_STEPS:  # remove the fraction fr least confident
                k = max(1, int(round(e.size * (1 - fr))))
                curve.append(cs_es[k - 1] / k)
                oracle.append(cs_eo[k - 1] / k)
            trap = getattr(np, "trapezoid", None) or np.trapz
            r["sparsification_auc"] = float(trap(curve, SPARSE_STEPS) / SPARSE_STEPS[-1])
            r["sparsification_ause"] = float(trap(np.subtract(curve, oracle), SPARSE_STEPS) / SPARSE_STEPS[-1])
            r["conf_mean"] = float(c.mean())
        r["warp_err"] = float(np.mean(self.warp)) if self.warp else None
        r["warp_err_gt"] = float(np.mean(self.gtwarp)) if self.gtwarp else None
        lag = self.lag
        if self.lag_frames:
            r["lag_epe"] = {str(k): lag[k][0] / max(1, lag[k][1]) for k in lag}
            r["lag_best"] = int(min(lag, key=lambda k: lag[k][0] / max(1, lag[k][1])))
            r["lag_frames"] = self.lag_frames
        t = os.path.join(self.pred, "timing.json") if self.pred != "@zero" else None
        if t and os.path.exists(t):
            tj = json.load(open(t))
            r["gpu_ms_median"] = tj.get("gpu_record", {}).get("median_ms")
            ofx = tj.get("of_exec", {})
            r["of_ms_median"] = ofx.get("median_ms") if ofx.get("n") else None
        return r
def fmt(v, p=2):
    if v is None:
        return "-"
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{p}f}"


def table(results):
    cols = [("frames", "n", 0), ("epe", "EPE", 2), ("epe_median", "med", 2), ("fl_pct", "Fl%", 1),
            ("epe_edges", "edge", 2), ("epe_thin", "thin", 2), ("epe_occ", "occ", 2),
            ("epe_nonocc", "noc", 2), ("epe_flat", "flat", 2), ("epe_textured", "tex", 2)]
    mags = ["0-2", "2-8", "8-32", "32-inf"]
    hdr = [c[1] for c in cols] + ["|gt|" + m for m in mags] + \
        ["conf top/bot", "AUSE", "warp", "lag0/1/2", "lag", "gpu ms", "OF ms"]
    lines = ["| pred | " + " | ".join(hdr) + " |", "|" + "---|" * (len(hdr) + 1)]
    for name, r in results.items():
        if r is None:
            lines.append(f"| {name} | (no predictions) |")
            continue
        row = [fmt(r.get(k), p) for k, _, p in cols]
        row += [fmt(r.get("epe_by_mag", {}).get(m)) for m in mags]
        if "conf_top20_epe" in r:
            row.append(f"{r['conf_top20_epe']:.2f}/{r['conf_bottom20_epe']:.2f}")
            row.append(fmt(r["sparsification_ause"]))
        else:
            row += ["-", "-"]
        w = fmt(r.get("warp_err"), 4)
        if r.get("warp_err_gt") is not None:
            w += f" (gt {r['warp_err_gt']:.4f})"
        row.append(w)
        if "lag_epe" in r:
            row.append("/".join(fmt(r["lag_epe"][k], 1) for k in sorted(r["lag_epe"])))
            row.append(str(r["lag_best"]))
        else:
            row += ["-", "-"]
        row += [fmt(r.get("gpu_ms_median"), 3), fmt(r.get("of_ms_median"), 2)]
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset")
    ap.add_argument("preds", nargs="*")
    ap.add_argument("--names", help="comma-separated display names (default: dir names)")
    ap.add_argument("--json", help="write all results to this file")
    ap.add_argument("--table", nargs="*", help="print the table of existing results json files")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--clip", default="")
    a = ap.parse_args()
    if a.table:
        res = {}
        for p in a.table:
            res.update(json.load(open(p)))
        print(table(res))
        return
    if not a.dataset or not a.preds:
        ap.error("--dataset and at least one PRED_DIR are required")
    meta = load_meta(a.dataset)
    if a.clip:
        meta = [m for m in meta if m.get("clip") == a.clip or m.get("session") == a.clip]
    if a.max_frames:
        meta = meta[: a.max_frames]
    # only frames some prediction covers; the lag fit also needs the GT of N-1, N-2
    ids = {m["id"] for m in meta}
    # (@zero covers every frame: alone it scores all, next to real predictions only theirs,
    #  so its row stays comparable)
    want = set()
    for p in a.preds:
        if p != "@zero":
            for f in glob.glob(os.path.join(p, "*_mv.npy")):
                want.add(os.path.basename(f)[:-7])
    if not want:
        want = set(ids)
    # clip numbers repeat across sessions (GMod): key consecutive frames by session + clip
    src_of = {m["id"]: (f'{m.get("session", "")}/{m.get("clip", "")}', int(m["src_frame"])) for m in meta}
    by_src = {src_of[m["id"]]: m for m in meta}
    order = sorted((i for i in ids if i in want), key=lambda i: src_of[i])
    names = a.names.split(",") if a.names else [os.path.basename(os.path.normpath(p)) for p in a.preds]
    evs = [Evaluator(p) for p in a.preds]
    # Streamed in (clip, src_frame) order; a small cache keeps N-1, N-2 around.
    cache = {}
    print(f"evaluating {len(order)} frames x {len(evs)} predictions ...", file=sys.stderr)
    for idx, i in enumerate(order):
        c, s = src_of[i]
        keys = [(c, s - k) for k in range(MAX_LAG + 1)]
        for k in keys:
            if k not in cache and k in by_src:
                cache[k] = Frame(a.dataset, by_src[k])
        for k in [k for k in cache if k not in keys]:
            del cache[k]
        f = cache[keys[0]]
        olds = [cache.get(k) for k in keys]
        olds = olds if all(o is not None for o in olds) else None
        for ev in evs:
            ev.step(f, olds)
        if (idx + 1) % 50 == 0:
            print(f"  {idx + 1}/{len(order)}", file=sys.stderr)
    results = {}
    for name, p, ev in zip(names, a.preds, evs):
        r = ev.result()
        results[name] = r
        if r is not None and p != "@zero":
            json.dump(r, open(os.path.join(p, "metrics.json"), "w"), indent=1)
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
    print(table(results))


if __name__ == "__main__":
    main()

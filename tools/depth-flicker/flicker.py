# SPDX-License-Identifier: MIT-0
"""Temporal flicker of refrakt's estimated depth on real-depth sequences.

Sequences (all with real engine depth as ground truth):
  pan:<dataset>/<id>     synthetic camera pan over one still frame (sub-pixel crop window
                         moving ~3.3 px/frame at 1080p, 24 frames): the true depth only shifts,
                         so every change of the prediction beyond the shift is flicker
  jitter:<dataset>/<id>  static camera with +-0.5 px TAA-like jitter (24 frames)
  chain:<dataset>/<id>/N N consecutive captured frames from a dataset "prev" chain (ggst:
                         0.4 s apart, mostly static camera); flicker measured on pixels whose
                         real depth and colour did not change
  clip:<dir>             gmod-clips style directory (frames + depth + flow), when it exists

Per frame t >= 1 the previous output is reprojected with the true motion (pan/jitter) or
DIS optical flow (chain) and compared with the current output on valid, unchanged pixels:
  wobble     mean |d_t - warp(d_t-1)|, in % of the 0..1 depth range the effects see
  wobble p95 95th percentile of the same per-pixel difference
  local      wobble left after the best per-frame affine fit (i.e. excluding global
             scale/shift drift)
  error      mean |aligned prediction - real depth| (both inverse depth, real depth
             normalised to its 2..98 % range, prediction least-squares aligned per frame),
             % of the depth range: accuracy = 100 % - error. Guards against filters that
             trade accuracy (lag, ghosting) for stability.

usage: flicker.py [--models v6,fast-v3] [--variants raw,smooth,smooth-mv,temporal-mv,...]
                  [--seqs default|SPEC,...] [--json out.json] [--work 640]
Runs the ONNX models on the CPU (no GPU use); model outputs cached in
~/.cache/refrakt/flicker/.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402
import temporal_ref as tr  # noqa: E402

DATA = os.path.expanduser("~/.cache/refrakt/datasets")
CACHE = os.path.expanduser("~/.cache/refrakt/flicker")
MODEL_NAMES = {"v6": "refrakt-depth-v6", "fast-v3": "refrakt-depth-fast-v3", "da2s": "depth-anything-v2-small"}

DEFAULT_SEQS = [
    "pan:tf2/tf_linux64-cp_badlands-000229",
    "pan:tf2/tf_linux64-ctf_2fort-000001",
    "pan:cp2077/cp2077-citycenter-downtown-00-000711",
    "pan:palworld/palworld-seg01-000002",
    "pan:gmod-anime/gmod-gm_atomic__r0__191223__train-005298",
    "jitter:tf2/tf_linux64-cp_badlands-000229",
    "jitter:cp2077/cp2077-citycenter-downtown-00-000711",
    "chain:ggst/ggst-sc01-000000/16",
    "chain:ggst/ggst-sd07-000731/16",
    "chain:ggst/ggst-sc05-000963/16",
]


def load_frame(ds, fid):
    c = cv2.imread(os.path.join(DATA, ds, fid + ".png"), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    d = np.load(os.path.join(DATA, ds, fid + "_invdepth.npy")).astype(np.float32)
    vp = os.path.join(DATA, ds, fid + "_valid.png")
    v = cv2.imread(vp, cv2.IMREAD_GRAYSCALE) > 127 if os.path.exists(vp) else np.ones(d.shape, bool)
    if d.shape != c.shape[:2]:
        d = cv2.resize(d, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST)
        v = cv2.resize(v.astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return c, d, v & np.isfinite(d) & (d > 0)


def crop(img, ox, oy, w, h, interp):
    M = np.float32([[1, 0, -ox], [0, 1, -oy]])
    return cv2.warpAffine(img, M, (w, h), flags=interp | cv2.WARP_INVERSE_MAP * 0, borderMode=cv2.BORDER_REFLECT)


def build_seq(spec, n=24, seed=1):
    """-> dict(frames=[(game_color, gt_inv, valid)], mv=[None|exact game-px motion], kind)"""
    kind, rest = spec.split(":", 1)
    if kind in ("pan", "jitter"):
        ds, fid = rest.split("/", 1)
        c, d, v = load_frame(ds, fid)
        H, W = d.shape
        cw, ch = int(W * 0.9) // 2 * 2, int(H * 0.9) // 2 * 2
        rng = np.random.default_rng(seed)
        if kind == "pan":
            s = W / 1920
            offs = [(4 + t * 3.3 * s, 4 + t * 0.7 * s) for t in range(n)]
        else:
            offs = [((W - cw) / 2 + rng.uniform(-0.5, 0.5), (H - ch) / 2 + rng.uniform(-0.5, 0.5)) for _ in range(n)]
        frames = []
        for ox, oy in offs:
            frames.append((crop(c, ox, oy, cw, ch, cv2.INTER_LINEAR), crop(d, ox, oy, cw, ch, cv2.INTER_LINEAR),
                           crop(v.astype(np.uint8), round(ox), round(oy), cw, ch, cv2.INTER_NEAREST) > 0))
        mv = [None] + [(offs[t][0] - offs[t - 1][0], offs[t][1] - offs[t - 1][1]) for t in range(1, n)]
        return dict(frames=frames, mv=mv, kind=kind)
    if kind == "chain":
        ds, fid, cnt = rest.split("/")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from list_chains import chains

        for ch in chains(os.path.join(DATA, ds)):
            ids = [r["id"] for r in ch]
            if fid in ids:
                k = ids.index(fid)
                return dict(frames=[load_frame(ds, i) for i in ids[k:k + int(cnt)]], mv=None, kind=kind)
        raise SystemExit("chain not found: " + spec)
    raise SystemExit("unknown sequence kind: " + spec)


def work_size(W, H, work):
    return work, int(round(work * H / W / 2) * 2)


def dis_flow(cur, prev):
    """Optical flow cur -> prev (px offset to the previous frame), NVOF stand-in."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = (cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
    b = (cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
    return dis.calc(a, b, None)


def prepare(spec, model, work):
    """Per frame: working colour, low RGBA8 guide, raw model output, GT, valid, motion."""
    seq = build_seq(spec)
    os.makedirs(CACHE, exist_ok=True)
    tag = spec.replace("/", "_").replace(":", "_")
    mkey = model if not model.endswith(".onnx") else \
        f"{os.path.basename(model)[:-5]}-{int(os.path.getmtime(model))}"  # an ONNX file: name + mtime
    cache = os.path.join(CACHE, f"{tag}_{mkey}.npz")
    gh, gw = seq["frames"][0][1].shape
    W, H = work_size(gw, gh, work)
    mw, mh = pl.model_size_for(gw, gh)
    cols, guides, gts, vals = [], [], [], []
    for c, d, v in seq["frames"]:
        guides.append(pl.downscale(c, mw, mh))
        cols.append(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
        gts.append(cv2.resize(d, (W, H), interpolation=cv2.INTER_AREA))
        vals.append(cv2.resize(v.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0)
    if os.path.exists(cache):
        raws = list(np.load(cache)["raw"])
    else:
        dm = pl.Daemon(MODEL_NAMES.get(model, model))
        raws = [dm.raw(g) for g in guides]
        np.savez_compressed(cache, raw=np.stack(raws))
    sx, sy = W / gw, H / gh
    if seq["mv"] is not None:
        mvs = [None] + [np.broadcast_to(np.float32([m[0] * sx, m[1] * sy]), (H, W, 2)).copy() for m in seq["mv"][1:]]
    else:
        mvs = [None] + [dis_flow(cols[t], cols[t - 1]) for t in range(1, len(cols))]
    return dict(cols=cols, guides=guides, raws=raws, gts=gts, vals=vals, mvs=mvs, kind=seq["kind"])


def make_filter(variant):
    if variant == "raw":
        return None, False
    if variant.startswith("smooth"):
        return pl.LegacySmooth(0.6, 0.1), variant.endswith("-mv")
    if variant.startswith("temporal"):
        prm = tr.Params()
        for kv in filter(None, os.environ.get("FLICKER_TPARAMS", "").split(",")):
            k, v = kv.split("=")
            setattr(prm, k, float(v))
        return tr.TemporalFilter(prm), variant.endswith("-mv")
    raise SystemExit("unknown variant " + variant)


def run_variant(P, variant, refine=None):
    """-> list of working-res depth outputs (what effects would see)."""
    filt, use_mv = make_filter(variant)
    dm = pl.Daemon.__new__(pl.Daemon)
    dm.reset()
    outs = []
    for t, raw in enumerate(P["raws"]):
        low = dm.normalise(raw)
        mv = P["mvs"][t] if use_mv else None
        if isinstance(filt, tr.TemporalFilter):
            low = filt(low, P["guides"][t], mv_full=mv, full_size=P["cols"][t].shape[:2])
            up = pl.jb_upsample(P["cols"][t], low, P["guides"][t]) if refine is None else refine(P["cols"][t], low, P["guides"][t])
        else:
            up = pl.jb_upsample(P["cols"][t], low, P["guides"][t]) if refine is None else refine(P["cols"][t], low, P["guides"][t])
            if filt is not None:
                up = filt(up, mv=mv)
        outs.append(up)
    return outs


def norm_gt(gt, valid):
    lo, hi = np.percentile(gt[valid], [2, 98])
    return np.clip((gt - lo) / max(hi - lo, 1e-9), 0, 1)


def metrics(P, outs):
    wob, wob95, loc, err = [], [], [], []
    for t in range(len(outs)):
        gt, valid = P["gts"][t], P["vals"][t]
        g = norm_gt(gt, valid)
        x, y = outs[t][valid], g[valid]
        A = np.stack([x, np.ones_like(x)], 1)
        ab = np.linalg.lstsq(A, y, rcond=None)[0]
        err.append(np.mean(np.abs(A @ ab - y)))
        if t == 0:
            continue
        mv = P["mvs"][t]
        prev, inside = pl.warp(outs[t - 1], mv)
        m = inside & valid & np.isfinite(prev)
        if P["kind"] == "chain":
            gprev, _ = pl.warp(P["gts"][t - 1], mv)
            cprev, _ = pl.warp(P["cols"][t - 1], mv)
            m &= np.abs(gprev - gt) < 0.02 * np.abs(gt) + 1e-9
            m &= np.abs(cprev - P["cols"][t]).max(-1) < 0.04
        # stay clear of the frame border (the pan's revealed strip)
        m[:4], m[-4:], m[:, :4], m[:, -4:] = False, False, False, False
        if m.sum() < 1000:
            continue
        d = np.abs(outs[t][m] - prev[m])
        wob.append(d.mean())
        wob95.append(np.percentile(d, 95))
        A = np.stack([prev[m], np.ones(m.sum(), np.float32)], 1)
        ab = np.linalg.lstsq(A, outs[t][m], rcond=None)[0]
        loc.append(np.mean(np.abs(A @ ab - outs[t][m])))
    pct = lambda v: 100 * float(np.mean(v)) if v else float("nan")  # noqa: E731
    return dict(wobble=pct(wob), wobble_p95=pct(wob95), local=pct(loc), error=pct(err), frames=len(wob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="v6,fast-v3")
    ap.add_argument("--variants", default="raw,smooth,smooth-mv")
    ap.add_argument("--seqs", default="default")
    ap.add_argument("--work", type=int, default=640)
    ap.add_argument("--json")
    a = ap.parse_args()
    seqs = DEFAULT_SEQS if a.seqs == "default" else a.seqs.split(",")
    res = {}
    for model in a.models.split(","):
        for spec in seqs:
            P = prepare(spec, model, a.work)
            for v in a.variants.split(","):
                r = metrics(P, run_variant(P, v))
                res.setdefault(model, {}).setdefault(v, {})[spec] = r
                print(f"{model:8s} {v:12s} {spec:60s} wobble {r['wobble']:5.2f}% p95 {r['wobble_p95']:5.2f}% "
                      f"local {r['local']:5.2f}% error {r['error']:5.2f}%", flush=True)
    print("\nsummary (mean over sequences; % of depth range)")
    print(f"{'model':8s} {'variant':12s} {'wobble':>7s} {'p95':>7s} {'local':>7s} {'error':>7s}   pan/jitter/chain wobble")
    for model, vs in res.items():
        for v, ss in vs.items():
            k = lambda key, kind=None: np.nanmean([r[key] for s, r in ss.items() if kind is None or s.startswith(kind)])  # noqa
            print(f"{model:8s} {v:12s} {k('wobble'):6.2f}% {k('wobble_p95'):6.2f}% {k('local'):6.2f}% {k('error'):6.2f}%"
                  f"   {k('wobble', 'pan'):.2f} / {k('wobble', 'jitter'):.2f} / {k('wobble', 'chain'):.2f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

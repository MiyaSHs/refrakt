# SPDX-License-Identifier: MIT-0
"""Depth edge quality of the upsampled estimated depth vs real engine depth.

For each frame: model (CPU ONNX) -> refraktd normalisation -> upsample to the frame's
resolution with (a) the joint-bilateral upsample (before) and (b) upsample + refine
(after). Errors are measured on the real-depth edge band (pixels within 4 px of a real
depth discontinuity) and elsewhere, after a per-frame least-squares alignment of the
prediction to the real inverse depth (normalised to its 2..98 % range):
  edge error  mean |error| in the band, % of the depth range
  flat error  mean |error| away from edges
  bleed       % of band pixels whose error > 10 % of the range (halo/smear pixels)
Writes per-frame PNG strips (colour | real | before | after | confidence) to --out.

usage: edges.py [--model v6] [--out DIR] dataset/id ...
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flicker as fl  # noqa: E402
import pipeline as pl  # noqa: E402
import refine_ref as rr  # noqa: E402

DEFAULT = ["tf2/tf_linux64-cp_badlands-000229", "tf2/tf_linux64-ctf_2fort-000001",
           "gmod-anime/gmod-gm_atomic__r0__191223__train-005298", "cp2077/cp2077-citycenter-downtown-00-000711",
           "palworld/palworld-seg01-000002"]


def colorize(d):
    return cv2.applyColorMap((np.clip(d, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def evaluate(pred, gt, valid, band):
    g = fl.norm_gt(gt, valid)
    x, y = pred[valid], g[valid]
    A = np.stack([x, np.ones_like(x)], 1)
    ab = np.linalg.lstsq(A, y, rcond=None)[0]
    e = np.abs(pred * ab[0] + ab[1] - g)
    b, f = band & valid, ~band & valid
    return dict(edge=100 * e[b].mean(), flat=100 * e[f].mean(), bleed=100 * (e[b] > 0.1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v6")
    ap.add_argument("--out", default=os.path.join(os.environ.get("REFRAKT_QA_DIR") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "refrakt", "qa"), "post-quality", "edges"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--edge-tol", type=float, default=0.02)
    ap.add_argument("frames", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dm = pl.Daemon(fl.MODEL_NAMES[a.model])
    tot = {"before": [], "after": []}
    for spec in a.frames or DEFAULT:
        ds, fid = spec.split("/", 1)
        c, d, v = fl.load_frame(ds, fid)
        H, W = d.shape
        if W != a.width:
            s = a.width / W
            W, H = a.width, int(round(H * s))
            c = cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA)
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            v = cv2.resize(v.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        mw, mh = pl.model_size_for(W, H)
        guide = pl.downscale(c, mw, mh)
        dm.reset()
        low = dm.normalise(dm.raw(guide))
        before = pl.jb_upsample(c, low, guide)
        after, conf = rr.refine_upsample(c, low, guide, edge_tol=a.edge_tol)
        # real depth edges: relative jump in inverse depth > 10 % between neighbours
        g = np.where(v, d, 0)
        lg = np.log(np.maximum(g, 1e-9))
        jump = np.zeros_like(g, bool)
        jump[:, 1:] |= np.abs(lg[:, 1:] - lg[:, :-1]) > 0.1
        jump[1:, :] |= np.abs(lg[1:, :] - lg[:-1, :]) > 0.1
        band = cv2.dilate(jump.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        rb, ra = evaluate(before, d, v, band), evaluate(after, d, v, band)
        tot["before"].append(rb)
        tot["after"].append(ra)
        print(f"{spec:60s} edge {rb['edge']:5.2f}% -> {ra['edge']:5.2f}%  bleed {rb['bleed']:5.2f}% -> "
              f"{ra['bleed']:5.2f}%  flat {rb['flat']:5.2f}% -> {ra['flat']:5.2f}%", flush=True)
        gn = fl.norm_gt(d, v)
        strip = np.concatenate([(c[..., ::-1] * 255).astype(np.uint8), colorize(gn), colorize(before), colorize(after),
                                cv2.cvtColor((conf * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)], 1)
        cv2.imwrite(os.path.join(a.out, fid + ".jpg"), cv2.resize(strip, (strip.shape[1] // 2, strip.shape[0] // 2),
                                                               interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
        np.save(os.path.join(a.out, fid + "_after.npy"), after.astype(np.float16))
        np.save(os.path.join(a.out, fid + "_before.npy"), before.astype(np.float16))
    m = lambda k, key: np.mean([r[key] for r in tot[k]])  # noqa: E731
    print(f"mean: edge error {m('before', 'edge'):.2f}% -> {m('after', 'edge'):.2f}%, bleed {m('before', 'bleed'):.2f}% -> "
          f"{m('after', 'bleed'):.2f}%, flat {m('before', 'flat'):.2f}% -> {m('after', 'flat'):.2f}%")


if __name__ == "__main__":
    main()

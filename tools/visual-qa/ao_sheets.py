# SPDX-License-Identifier: MIT-0
"""Before/after sheets for the AO quality pass (docs/screenspace.md "AO quality").

usage: ao_sheets.py OUTDIR BEFORE_TAG AFTER_TAG [REF_TAG] [--res 1080] [--prefix gtao]
Reads AO_QA_ROOT/runs/<tag>/<res>/<scene>/<v6|real>/{ao,final}/*.npy (refrakt-ss-eval,
last record) and frames/<scene>/color_<res>.png. Per scene and depth one JPEG:
  row 1: colour | AO only BEFORE | AO only AFTER | final AFTER
  row 2: 1:1 crops at the busiest AO window: AO before | AO after | [reference] | final before | final after
"""
import glob
import os
import sys

import cv2
import numpy as np

Q = os.environ.get("AO_QA_ROOT", os.path.expanduser("~/.cache/refrakt/ao-quality"))


def last(tag, res, sc, dep, kind):
    fs = sorted(glob.glob(f"{Q}/runs/{tag}/{res}/{sc}/{dep}/{kind}/*.npy"))
    return np.load(fs[-1]).astype(np.float32) if fs else None


def to8(a):
    a = np.clip(a, 0, 1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    else:
        a = a[..., ::-1]  # RGB -> BGR
    return (a * 255 + 0.5).astype(np.uint8)


def label(im, t, scale=1.0):
    im = im.copy()
    cv2.putText(im, t, (10, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(im, t, (10, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    a = sys.argv[1:]
    res, prefix = "1080", "gtao"
    if "--res" in a:
        i = a.index("--res"); res = a[i + 1]; del a[i:i + 2]
    if "--prefix" in a:
        i = a.index("--prefix"); prefix = a[i + 1]; del a[i:i + 2]
    out, before, after = a[0], a[1], a[2]
    ref = a[3] if len(a) > 3 else None
    os.makedirs(out, exist_ok=True)
    for sc in sorted(os.listdir(f"{Q}/runs/{after}/{res}")):
        col = cv2.imread(f"{Q}/frames/{sc}/color_{res}.png")
        for dep in ("v6", "real"):
            ab, aa = last(before, res, sc, dep, "ao"), last(after, res, sc, dep, "ao")
            if ab is None or aa is None:
                continue
            fb, fa = last(before, res, sc, dep, "final"), last(after, res, sc, dep, "final")
            ar = last(ref, res, sc, dep, "ao") if ref else None
            H, W = aa.shape
            col = cv2.resize(col, (W, H)) if col.shape[:2] != (H, W) else col
            fa8 = to8(fa) if fa is not None else np.zeros_like(col)
            fb8 = to8(fb) if fb is not None else np.zeros_like(col)
            dn = "AI depth (v6)" if dep == "v6" else "engine depth"
            tw, th = 480, 270
            row = [(col, f"{sc}, {dn}"), (to8(ab), "AO only BEFORE"), (to8(aa), "AO only AFTER"), (fa8, "final AFTER")]
            row = np.hstack([label(cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA), n, 0.6) for t, n in row])
            # 1:1 crop where the AO changes most between before and after (busy AO)
            s = H // 1080
            cw, ch = 384 * s, 216 * s
            busy = cv2.boxFilter(np.abs(cv2.Laplacian(ab, cv2.CV_32F)) + (1 - aa), -1, (cw // 2, ch // 2))
            cy, cx = np.unravel_index(np.argmax(busy), busy.shape)
            y0, x0 = int(np.clip(cy - ch // 2, 0, H - ch)), int(np.clip(cx - cw // 2, 0, W - cw))
            crops = [(to8(ab), "AO before 1:1"), (to8(aa), "AO after 1:1")]
            if ar is not None:
                crops.append((to8(ar), "reference 1:1"))
            crops += [(fb8, "final before 1:1"), (fa8, "final after 1:1")]
            cr = [label(c[y0:y0 + ch, x0:x0 + cw], t, 0.7 * s) for c, t in crops]
            cr = np.hstack(cr)
            cr = cv2.resize(cr, (row.shape[1], int(row.shape[1] * cr.shape[0] / cr.shape[1])),
                            interpolation=cv2.INTER_NEAREST if s == 1 else cv2.INTER_AREA)
            cv2.imwrite(f"{out}/{prefix}_{sc}_{dep}_{res}p.jpg", np.vstack([row, cr]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"{out}/{prefix}_{sc}_{dep}_{res}p.jpg")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT-0
"""AO halo metric + sheets (docs/screenspace.md "AO halos").

Silhouettes come from the REAL depth (engine, 1080p): a pixel pair is a
silhouette when log inverse depth jumps by more than `JUMP` (ratio ~1.35).
  near side = the pixel with the larger inverse depth (foreground)
  far side  = the background pixel.
Bands (distance transform from the silhouette, on the far / near side only):
  halo  = BACKGROUND pixels 2..12 px from a FG silhouette (should NOT darken)
  inner = FOREGROUND pixels 2..12 px inside the silhouette
  crease = pixels where real depth is continuous but the depth Laplacian in
           log space is concave (corners, contact): 'should darken' reference
Darkening = 1 - AO (AO-only debug view, 1 = unoccluded), mean in points.
halo_ratio = halo darkening / crease darkening (lower = better).

usage: AO_QA_ROOT=DIR ao_halo.py RUNS_TAG [RUNS_TAG2 ...]
  prints a table, writes DIR/sheets/<tag>/ and DIR/metrics_<tags>.json.
  aoonly runs: [effect.refrakt_gtao] debug = 1 (refrakt_ssgi: debug = 1); final runs give the
  A/B column (% of pixels whose grey value changes by > 1/255 against the unprocessed source).
"""
import json
import os
import sys

import cv2
import numpy as np

S = os.environ.get("AO_QA_ROOT", ".")  # frames/<scene>/ (ssgi_frames.py), runs/<tag>/<scene>/<depth>/{aoonly,final}/ (static.sh)
JUMP = 0.3


def grey(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    return im[..., :3].astype(np.float32).mean(-1) / (65535.0 if im.dtype == np.uint16 else 255.0)


def masks(sc):
    d = np.load(f"{S}/frames/{sc}/real.npy").astype(np.float32)
    valid = cv2.imread(f"{S}/frames/{sc}/valid.png", 0) > 127
    valid &= d > 0.02
    lg = np.log(np.maximum(d, 1e-4))
    H, W = d.shape
    fg_edge = np.zeros((H, W), bool)  # FG pixel at a silhouette
    bg_edge = np.zeros((H, W), bool)  # BG pixel at a silhouette
    for ax in (0, 1):
        a = lg
        b = np.roll(lg, -1, axis=ax)
        dd = b - a  # >0: neighbour is nearer
        m = np.abs(dd) > JUMP
        if ax == 0:
            m[-1, :] = False
        else:
            m[:, -1] = False
        nb_near = m & (dd > 0)
        me_near = m & (dd < 0)
        bg_edge |= nb_near
        fg_edge |= me_near
        fg_edge |= np.roll(nb_near, 1, axis=ax)
        bg_edge |= np.roll(me_near, 1, axis=ax)
    dist_fg = cv2.distanceTransform((~fg_edge).astype(np.uint8), cv2.DIST_L2, 5)
    dist_bg = cv2.distanceTransform((~bg_edge).astype(np.uint8), cv2.DIST_L2, 5)
    # side: background = closer to a bg-edge pixel than to a fg-edge pixel
    is_bg = dist_bg < dist_fg
    near_any = np.minimum(dist_fg, dist_bg)
    halo = valid & is_bg & (dist_bg >= 2) & (dist_bg <= 12)
    halo2 = valid & is_bg & (dist_bg > 12) & (dist_bg <= 32)
    inner = valid & ~is_bg & (dist_fg >= 2) & (dist_fg <= 12)
    # crease: concave in log inverse depth away from silhouettes (> 16 px)
    sm = cv2.GaussianBlur(lg, (0, 0), 3)
    lap = cv2.Laplacian(sm, cv2.CV_32F, ksize=5)
    crease = valid & (near_any > 16) & (lap < -np.percentile(-lap[valid & (near_any > 16)], 90) if (valid & (near_any > 16)).any() else False)
    flat = valid & (near_any > 16) & ~crease
    return dict(halo=halo, halo2=halo2, inner=inner, crease=crease, flat=flat, valid=valid, depth=d)


def metrics(ao, m):
    D = 1.0 - ao
    r = {k: 100 * float(D[m[k]].mean()) if m[k].any() else float("nan") for k in ("halo", "halo2", "inner", "crease", "flat")}
    r["ratio"] = r["halo"] / max(r["crease"], 1e-3)
    r["halo_px"] = int(m["halo"].sum())
    return r


def depth_vis(npy, shape):
    d = np.load(npy).astype(np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    d = cv2.resize(d, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap((np.clip(d, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def label(im, t):
    im = im.copy()
    cv2.putText(im, t, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(im, t, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    tags = sys.argv[1:]
    out = {}
    scenes = sorted(os.listdir(f"{S}/runs/{tags[0]}"))
    for sc in scenes:
        m = masks(sc)
        for dep in ("v6", "real"):
            for tag in tags:
                base = f"{S}/runs/{tag}/{sc}/{dep}"
                ao = grey(f"{base}/aoonly/processed.png")
                if ao is None:
                    continue
                r = metrics(ao, m)
                fin, off = grey(f"{base}/final/processed.png"), grey(f"{base}/final/source.png")
                if fin is not None and off is not None:
                    df = np.abs(fin - off)
                    r["ab_changed_pct"] = 100 * float((df > 1 / 255).mean())
                    r["ab_mean"] = 255 * float(df.mean())
                out[f"{tag}/{sc}/{dep}"] = r
                # sheet: colour | depth | AO-only | final (+ halo band overlay on AO)
                col = cv2.imread(f"{S}/frames/{sc}/color_1080.png")
                dv = depth_vis(f"{base}/aoonly/depth.npy", col.shape)
                aoim = cv2.cvtColor((np.clip(ao, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                ov = aoim.copy()
                ov[m["halo"]] = (0.6 * ov[m["halo"]] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
                fim = cv2.imread(f"{base}/final/processed.png") if fin is not None else np.zeros_like(col)
                tiles = [label(col, f"{sc} colour"), label(dv, f"{dep} depth (as fed)"),
                         label(aoim, f"AO only [{tag}] halo {r['halo']:.1f} crease {r['crease']:.1f}"),
                         label(fim, "final"), label(ov, "AO + halo band (red)")]
                # 1:1 crop around the densest halo region
                hs = cv2.boxFilter(m["halo"].astype(np.float32), -1, (240, 240))
                cy, cx = np.unravel_index(np.argmax(hs), hs.shape)
                y0, x0 = int(np.clip(cy - 135, 0, 1080 - 270)), int(np.clip(cx - 240, 0, 1920 - 480))
                crop = np.hstack([col[y0:y0 + 270, x0:x0 + 480], aoim[y0:y0 + 270, x0:x0 + 480],
                                  fim[y0:y0 + 270, x0:x0 + 480]])
                crop = cv2.resize(crop, (1920, 360))
                row = np.hstack([cv2.resize(t, (480, 270)) for t in tiles[:4]])
                sheet = np.vstack([row, crop])
                os.makedirs(f"{S}/sheets/{tag}", exist_ok=True)
                cv2.imwrite(f"{S}/sheets/{tag}/{sc}_{dep}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{'case':42s} {'halo':>6s} {'h12-32':>6s} {'inner':>6s} {'crease':>6s} {'flat':>6s} {'ratio':>6s} {'A/B%':>6s}")
    for k, r in out.items():
        print(f"{k:42s} {r['halo']:6.1f} {r['halo2']:6.1f} {r['inner']:6.1f} {r['crease']:6.1f} {r['flat']:6.1f} {r['ratio']:6.2f} "
              f"{r.get('ab_changed_pct', float('nan')):6.1f}")
    json.dump(out, open(f"{S}/metrics_{'_'.join(tags)}.json", "w"), indent=1)


if __name__ == "__main__":
    main()

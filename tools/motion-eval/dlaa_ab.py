# SPDX-License-Identifier: MIT-0
"""Score the dlss_dlaa A/B session (GMod, one Lua clip replayed once per config, REFRAKT_DUMP bursts
"<config>@N", see docs/motion-results.md "DLAA in Source"). Frames are aligned across configs by the
clip frame index i, decoded from the Lua barcode (FrameNumber % 65536) + the Lua pose log.

    dlaa_ab.py RUN_DIR POSES.jsonl [--ref4k RUN4K_DIR POSES4K.jsonl] [--json OUT] [--sheet OUT.png]

Each dump dir: <seq>_<config>_<nnn>/{source,processed}.png [+ motion.npy, motion.2.npy, depth.npy].
Static = the clip's warm-up (camera still, i in [-STATIC, -1]); motion = i in [1, N].
References: `jit` = mean of the jittered source frames of the static part (supersampled, 8 Halton phases);
`ssaa` = the same clip rendered at 3840x2160 (no AA), 2x2 box-downsampled (static and motion).
Metrics (8-bit levels; masks from the taa run's engine motion / confidence / depth):
  static:  err_jit, err_ssaa (edge pixels: top 10 % gradient of the reference), detail (|laplacian| / ref's),
           shimmer (mean |P_i - P_i+1| on edges), wobble (global phase-correlation shift, px)
  motion:  err_ssaa (all / edges), ghost_disocc / ghost_dedge / ghost_char (|P - ssaa| on disocclusions,
           depth edges, characters = engine-reproject dynamic pixels), shimmer_ratio (|P_t - warp(P_t-1)| /
           the unjittered source's, on static textured pixels, warp = engine motion), detail (vs ssaa)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from PIL import Image
from scipy import ndimage

BC = dict(x=2, y=2, cell=6, n=21)
STATIC = 24


def img(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32)


def barcode(src):
    """FrameNumber % 65536 from the Lua barcode (cells: 1 0 | 16 bits MSB first | even parity | 0 1)."""
    y = BC["y"] + BC["cell"] // 2
    b = [int(src[y, BC["x"] + j * BC["cell"] + BC["cell"] // 2].mean() > 127) for j in range(BC["n"])]
    if b[:2] != [1, 0] or b[-2:] != [0, 1] or sum(b[2:19]) % 2:
        return None
    v = 0
    for x in b[2:18]:
        v = v * 2 + x
    return v


POSE = {}  # (clip, i) -> Lua pose record
KOF = {}  # config -> its Lua clip number


def load_poses(p):
    m = {}
    for l in open(p):
        l = l.strip()
        if l:
            r = json.loads(l)
            m.setdefault(r["frame"] % 65536, []).append((r["clip"], r["i"]))
            POSE[(r["clip"], r["i"])] = r
    return m


def char_mask(r, h, w):
    """Screen rectangles of the characters' AABBs (Source AngleVectors, hfov, square pixels)."""
    p, y, ro = (np.radians(a) for a in r["angles"])
    sp, cp, sy, cy, sr, cr = np.sin(p), np.cos(p), np.sin(y), np.cos(y), np.sin(ro), np.cos(ro)
    fwd = np.array([cp * cy, cp * sy, -sp])
    right = np.array([-sr * sp * cy + cr * sy, -sr * sp * sy - cr * cy, -sr * cp])
    up = np.array([cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp])
    o = np.array(r["origin"])
    t = np.tan(np.radians(r["hfov"]) / 2)
    m = np.zeros((h, w), bool)
    for c in r.get("chars", []):
        lo, hi = np.array(c["aabb"][0]), np.array(c["aabb"][1])
        pts = []
        for k in range(8):
            q = np.where([k & 1, k & 2, k & 4], hi, lo) - o
            z = q @ fwd
            if z > 1:
                pts.append((w / 2 + (q @ right) / z / t * w / 2, h / 2 - (q @ up) / z / t * w / 2))
        if len(pts) == 8:
            xs, ys = zip(*pts)
            x0, x1 = int(max(min(xs), 0)), int(min(max(xs), w))
            y0, y1 = int(max(min(ys), 0)), int(min(max(ys), h))
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = True
    return m


def index_run(run, poses):
    """-> {config: {i: dumpdir}}"""
    out = {}
    pm = load_poses(poses)
    for d in sorted(glob.glob(os.path.join(run, "dump", "*_*"))):
        m = re.match(r"\d+_(.+)_(\d{3})$", os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "source.png")):
            continue
        fn = barcode(img(os.path.join(d, "source.png")))
        if fn is None or fn not in pm:
            continue
        k, i = pm[fn][-1]
        out.setdefault(m.group(1), {})[i] = d
        KOF.setdefault(m.group(1), k)
    return out


def down2(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3))


def shift(a, b):
    A, B = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = A.conj() * B
    r /= np.abs(r) + 1e-9
    c = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape

    def fit(m, p, z):
        d = m - 2 * z + p
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m - p) / d

    y = iy + fit(c[(iy - 1) % h, ix], c[(iy + 1) % h, ix], c[iy, ix])
    x = ix + fit(c[iy, (ix - 1) % w], c[iy, (ix + 1) % w], c[iy, ix])
    return (x - w if x > w / 2 else x), (y - h if y > h / 2 else y)


def warp(prev, mv):
    """prev sampled at p + mv (mv: current -> previous px), bilinear."""
    h, w = mv.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = yy + mv[..., 1], xx + mv[..., 0]
    return np.stack([ndimage.map_coordinates(prev[..., c], [cy, cx], order=1, mode="nearest") for c in range(3)], -1)


def lap(x):
    return np.abs(ndimage.laplace(x.mean(-1)))


def edges_of(ref, q=90):
    g = ref.mean(-1)
    gr = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
    e = gr > np.percentile(gr, q)
    e[:BC["y"] + BC["cell"] + 4, :BC["x"] + BC["n"] * BC["cell"] + 4] = False  # barcode
    return e


def npy(d, n):
    p = os.path.join(d, n + ".npy")
    return np.load(p).astype(np.float32) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("poses")
    ap.add_argument("--ref4k", nargs=2, default=None)
    ap.add_argument("--add", nargs=2, action="append", default=[], metavar=("RUN", "POSES"),
                    help="configs from another session of the same clip (they replace same-named ones)")
    ap.add_argument("--base", default="dlaa", help="unjittered engine-motion config: no-AA source, motion, masks")
    ap.add_argument("--json", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--crops", default="", help="static x,y,w,h;motion i,x,y,w,h")
    a = ap.parse_args()
    runs = index_run(a.run, a.poses)
    for r, p in a.add:
        kof = dict(KOF)
        KOF.clear()
        extra = index_run(r, p)
        runs.update({k: v for k, v in extra.items() if not k.endswith("_warm")})
        KOF.update(kof)
    runs.pop("taa_warm", None)
    print({k: (len(v), min(v), max(v)) for k, v in runs.items()})
    ssaa = {}
    if a.ref4k:
        r4 = index_run(*a.ref4k)
        for cfg, m in r4.items():
            for i, d in m.items():
                ssaa.setdefault(i, d)
        print("ssaa frames", len(ssaa))
    base = runs[a.base]  # unjittered source + engine motion / depth masks
    # no jittered config in the session: the static reference is the base source (no supersampling)
    jsrc = runs.get("accumulate_j") or runs.get("dlaa_jp") or base
    st_is = [i for i in range(-STATIC, 0) if all(i in m for m in runs.values())]
    mo_is = [i for i in range(1, 200) if all(i in m for m in runs.values()) and (i - 1) in base]
    print(f"static frames {len(st_is)}, motion frames {len(mo_is)}")
    ref_jit = np.mean([img(os.path.join(jsrc[i], "source.png")) for i in st_is], 0)
    ref_ss_static = None
    if ssaa and all(i in ssaa for i in st_is[-4:]):
        ref_ss_static = np.mean([down2(img(os.path.join(ssaa[i], "source.png"))) for i in st_is[-4:]], 0)
    e_st = edges_of(ref_jit)
    # walking characters keep moving during the warm-up: keep them out of the static metrics
    for i in st_is:
        conf = npy(base[i], "motion.2")
        if conf is not None and (conf[..., 0] < 0.5).mean() < 0.05:
            e_st &= ~ndimage.binary_dilation(conf[..., 0] < 0.5, iterations=4)
    lref = lap(ref_jit)[e_st].mean()
    dsrc = runs.get("dlaa") or base  # the depth provider is live in the dlss_dlaa chains only
    # masks per motion frame from the taa run
    masks = {}
    for i in mo_is:
        d, dp = base[i], base[i - 1]
        mv = npy(d, "motion")[..., :2]
        conf = npy(d, "motion.2")
        dep = npy(dsrc[i], "depth") if i in dsrc else None
        depp = npy(dsrc[i - 1], "depth") if (i - 1) in dsrc else None
        m = {"mv": mv}
        # characters: their projected AABBs (frozen poses) plus engine-reproject's dynamic pixels
        h, w = mv.shape[:2]
        cm = char_mask(POSE[(KOF[a.base], i)], h, w) if (KOF.get(a.base), i) in POSE else np.zeros((h, w), bool)
        if conf is not None:
            cm |= ndimage.binary_dilation(conf[..., 0] < 0.5, iterations=2)
        m["char"] = cm
        if dep is not None and depp is not None:
            z, zp = dep[..., 0], depp[..., 0]
            h, w = z.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            zpw = ndimage.map_coordinates(zp, [yy + mv[..., 1], xx + mv[..., 0]], order=0, mode="nearest")
            m["disocc"] = ndimage.binary_dilation(zpw > z * 1.1 + 1e-3, iterations=2)
            zmax, zmin = ndimage.maximum_filter(z, 5), ndimage.minimum_filter(z, 5)
            m["dedge"] = zmax > zmin * 1.15 + 1e-3
        src = img(os.path.join(d, "source.png"))
        srcp = img(os.path.join(dp, "source.png"))
        g = src.mean(-1)
        gr = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
        stat = gr > np.percentile(gr, 80)
        for k in ("char", "disocc"):
            if m.get(k) is not None:
                stat &= ~m[k]
        stat[:BC["y"] + BC["cell"] + 4, :BC["x"] + BC["n"] * BC["cell"] + 4] = False
        m["static"] = stat
        m["src_shim"] = np.abs(src - warp(srcp, mv)).mean(-1)[stat].mean()
        masks[i] = m

    res = {}
    cols = [("a_noaa", base, "source")] + [(c, runs[c], "processed") for c in runs]
    for name, m, which in cols:
        o = {}
        P = {i: img(os.path.join(m[i], which + ".png")) for i in st_is}
        o["static_err_jit"] = float(np.mean([np.abs(P[i] - ref_jit).mean(-1)[e_st].mean() for i in st_is]))
        if ref_ss_static is not None:
            o["static_err_ssaa"] = float(np.mean([np.abs(P[i] - ref_ss_static).mean(-1)[e_st].mean() for i in st_is]))
        o["static_detail"] = float(np.mean([lap(P[i])[e_st].mean() for i in st_is]) / lref)
        o["static_shimmer"] = float(np.mean([np.abs(P[a_] - P[b_]).mean(-1)[e_st].mean()
                                             for a_, b_ in zip(st_is, st_is[1:])]))
        cy, cx = ref_jit.shape[0] // 2, ref_jit.shape[1] // 2
        win = (slice(cy - 256, cy + 256), slice(cx - 256, cx + 256))
        sh = [shift(P[st_is[0]].mean(-1)[win], P[i].mean(-1)[win]) for i in st_is[1:]]
        o["static_wobble"] = float(np.mean([np.hypot(*s) for s in sh]))
        del P
        acc = {k: [] for k in ("err_ssaa", "err_ssaa_edge", "ghost_disocc", "ghost_dedge", "ghost_char",
                               "ghost_in_disocc", "ghost_in_char", "instab", "shimmer_ratio", "detail", "detail_src", "edge_in")}
        prev = None
        for i in mo_is:
            p = img(os.path.join(m[i], which + ".png"))
            mk = masks[i]
            if prev is None or (i - 1) not in m:
                prev = img(os.path.join(m[i - 1], which + ".png")) if (i - 1) in m else None
            if prev is not None:
                sh_ = np.abs(p - warp(prev, mk["mv"])).mean(-1)[mk["static"]].mean()
                acc["instab"].append(sh_)  # temporal instability after exact motion compensation
                acc["shimmer_ratio"].append(sh_ / max(mk["src_shim"], 1e-6))
            src = img(os.path.join(base[i], "source.png"))
            din = np.abs(p - src).mean(-1)
            es = edges_of(src)
            acc["detail_src"].append(lap(p)[es].mean() / max(lap(src)[es].mean(), 1e-6))
            acc["edge_in"].append(din[es].mean())
            if mk.get("disocc") is not None and mk["disocc"].any():
                acc["ghost_in_disocc"].append(din[mk["disocc"]].mean())
            if mk.get("char") is not None and mk["char"].any():
                acc["ghost_in_char"].append(din[mk["char"]].mean())
            if i in ssaa:
                ref = down2(img(os.path.join(ssaa[i], "source.png")))
                d = np.abs(p - ref).mean(-1)
                e = edges_of(ref)
                acc["err_ssaa"].append(d.mean())
                acc["err_ssaa_edge"].append(d[e].mean())
                for k in ("disocc", "dedge", "char"):
                    if mk.get(k) is not None and mk[k].any():
                        acc["ghost_" + k].append(d[mk[k]].mean())
                acc["detail"].append(lap(p)[e].mean() / max(lap(ref)[e].mean(), 1e-6))
            prev = p
        for k, v in acc.items():
            if v:
                o["motion_" + k] = float(np.mean(v))
        res[name] = {k: round(v, 4) for k, v in o.items()}
        print(name, json.dumps(res[name]), flush=True)
    if a.json:
        json.dump({"static_frames": st_is, "motion_frames": mo_is, "results": res}, open(a.json, "w"), indent=1)
    if a.sheet:
        sheet(a, runs, base, ref_jit, ref_ss_static, ssaa, st_is, mo_is)


def sheet(a, runs, base, ref_jit, ref_ss_static, ssaa, st_is, mo_is):
    from PIL import ImageDraw
    h, w = ref_jit.shape[:2]
    if a.crops:
        s_, m_ = a.crops.split(";")
        sc = [int(v) for v in s_.split(",")]
        mi, *mc = [int(v) for v in m_.split(",")]
    else:  # the 240x136 window with the most edge energy of the static reference (away from the barcode)
        g = ref_jit.mean(-1)
        gr = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
        gr[:40, :200] = 0
        box = ndimage.uniform_filter(gr, (136, 240))
        cy, cx = np.unravel_index(np.argmax(box[68:h - 68, 120:w - 120]), (h - 136, w - 240))
        sc = [int(cx), int(cy), 240, 136]
        mi, mc = mo_is[len(mo_is) // 2], sc
    order = [("a no AA", base, "source"), ("b taa", runs.get("taa"), "processed"),
             ("c accumulate+jit", runs.get("accumulate_j"), "processed"), ("d dlaa", runs.get("dlaa"), "processed"),
             ("e dlaa+jit (+1)", runs.get("dlaa_jp"), "processed"), ("e' dlaa+jit (-1)", runs.get("dlaa_jn"), "processed"),
             ("f dlaa compute", runs.get("dlaa_compute"), "processed"),
             ("dlaa mv inverted", runs.get("dlaa_mvinv"), "processed")]
    z = 3
    rows = []
    for label, (i, (x, y, cw, ch)) in (("static", (st_is[-1], sc)), ("motion i=%d" % mi, (mi, mc))):
        tiles = []
        for n, m, which in order:
            if m and i in m:
                tiles.append((n, img(os.path.join(m[i], which + ".png"))))
        if label == "static":
            tiles.append(("ref: jitter mean", ref_jit))
            if ref_ss_static is not None:
                tiles.append(("ref: 4K SSAA", ref_ss_static))
        elif i in ssaa:
            tiles.append(("ref: 4K SSAA", down2(img(os.path.join(ssaa[i], "source.png")))))
        rows.append([(n, t[y:y + ch, x:x + cw]) for n, t in tiles])
    cw, ch = sc[2], sc[3]
    ncol = max(len(r) for r in rows)
    out = Image.new("RGB", (ncol * (cw * z + 6), len(rows) * (ch * z + 22)), (30, 30, 30))
    dr = ImageDraw.Draw(out)
    for ri, r in enumerate(rows):
        for ci, (n, t) in enumerate(r):
            t = Image.fromarray(np.clip(t, 0, 255).astype(np.uint8)).resize((t.shape[1] * z, t.shape[0] * z), Image.NEAREST)
            X, Y = ci * (cw * z + 6), ri * (ch * z + 22)
            out.paste(t, (X, Y + 20))
            dr.text((X + 4, Y + 4), n, fill=(255, 255, 255))
    out.save(a.sheet)
    print("sheet", a.sheet)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT-0
"""QA contact sheets for the GMod datasets.

    python contact_sheets.py studio DATASET OUT              studio frames: image | depth
    python contact_sheets.py mixed DATASET OUT HHMMSS        9 map + 3 enclosure-studio frames of sessions from HHMMSS on,
                                                             labelled with shot, pitch, group_h, char_luma
    python contact_sheets.py lineup DATASET OUT HHMMSS       views of the same lineups (most views first) + other new frames
    python contact_sheets.py studioqc DATASET OUT HHMMSS     studio frames with logged plates: image | depth |
                                                             |depth - analytic plate depth| (black 0, white >= 10 %,
                                                             red > 3 % = QC fail; characters are nearer by design)
    python contact_sheets.py clips CLIP_DATASET OUT          clip pairs: previous | current | flow (HSV) | valid/occluded | depth

Run with ~/.cache/refrakt/capture-venv/bin/python (numpy, pillow). Frames listed in
~/.cache/refrakt/train-multi/bad_frames/gmod-anime.json (depth QC) are skipped when that file exists.
"""
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

W = 480  # tile width


def depth_vis(inv, valid=None):
    v = inv[inv > 0]
    if v.size == 0:
        return Image.new("RGB", (inv.shape[1], inv.shape[0]))
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    t = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = np.stack([t ** 0.8, t ** 1.5 * 0.9, 0.35 + 0.4 * (1 - t)], -1)
    rgb[inv <= 0] = 0
    if valid is not None:
        rgb[valid == 0] = [0.5, 0, 0.5]
    return Image.fromarray((rgb * 255).astype(np.uint8))


def flow_vis(fl, valid):
    import colorsys
    u, v = fl[..., 0].astype(np.float32), fl[..., 1].astype(np.float32)
    mag = np.hypot(u, v)
    ang = (np.arctan2(v, u) / (2 * np.pi)) % 1.0
    mmax = max(np.percentile(mag[valid > 0], 99) if (valid > 0).any() else 1, 1e-3)
    s = np.clip(mag / mmax, 0, 1)
    h6 = ang * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = 1 - s, 1 - s * f, 1 - s * (1 - f)
    vv = np.ones_like(s)
    r = np.choose(i, [vv, q, p, p, t, vv]); g = np.choose(i, [t, vv, vv, q, p, p]); b = np.choose(i, [p, p, t, vv, vv, q])
    rgb = np.stack([r, g, b], -1)
    rgb[valid == 0] = 0.15
    return Image.fromarray((rgb * 255).astype(np.uint8)), float(mmax)


def tile(im):
    return im.resize((W, int(W * im.height / im.width)))


def studio(ds, out, n=12):
    recs = [json.loads(l) for l in open(os.path.join(ds, "meta.jsonl"))]
    bp = os.path.expanduser("~/.cache/refrakt/train-multi/bad_frames/gmod-anime.json")
    bad = set(json.load(open(bp))["bad"]) if os.path.exists(bp) else set()
    st = [r for r in recs if r.get("scene") == "studio" and r["id"] not in bad
          and os.path.exists(os.path.join(ds, r["id"] + ".png"))]
    random.Random(1).shuffle(st)
    st = st[:n]
    rows = []
    for r in st:
        im = tile(Image.open(os.path.join(ds, r["id"] + ".png")).convert("RGB"))
        inv = np.load(os.path.join(ds, r["id"] + "_invdepth.npy"))
        vp = os.path.join(ds, r["id"] + "_valid.png")
        val = np.asarray(Image.open(vp)) if os.path.exists(vp) else None
        d = tile(depth_vis(inv, val))
        row = Image.new("RGB", (2 * W, im.height))
        row.paste(im, (0, 0)); row.paste(d, (W, 0))
        s = r.get("studio") or {}
        ImageDraw.Draw(row).text((6, 6), f"{r.get('map')} {r.get('shot')} {s.get('colour')} "
                                 f"{'unlit' if s.get('unlit') else 'lit'}{' +floor' if s.get('floor') else ''}",
                                 fill=(255, 255, 0))
        rows.append(row)
    cols = 2
    h = max(r.height for r in rows)
    sheet = Image.new("RGB", (cols * 2 * W + (cols - 1) * 8, ((len(rows) + 1) // cols) * (h + 8)), (30, 30, 30))
    for i, r in enumerate(rows):
        sheet.paste(r, ((i % cols) * (2 * W + 8), (i // cols) * (h + 8)))
    sheet.save(out)
    print(out, len(rows), "of", len(st), "studio frames")


def _load_new(ds, since):
    recs = [json.loads(l) for l in open(os.path.join(ds, "meta.jsonl"))]
    bp = os.path.expanduser("~/.cache/refrakt/train-multi/bad_frames/gmod-anime.json")
    bad = set(json.load(open(bp))["bad"]) if os.path.exists(bp) else set()

    def when(r):
        p = r["id"].split("__")
        return p[2] if len(p) > 3 else "000000"
    # since: "HHMMSS" (sessions started at or after) or "=TAG" (session name contains TAG)
    sel = (lambda r: since[1:] in r.get("session", "")) if since.startswith("=") else (lambda r: when(r) >= since)
    return [r for r in recs if sel(r) and r["id"] not in bad and os.path.exists(os.path.join(ds, r["id"] + ".png"))]


def _row(ds, r):
    im = tile(Image.open(os.path.join(ds, r["id"] + ".png")).convert("RGB"))
    inv = np.load(os.path.join(ds, r["id"] + "_invdepth.npy"))
    vp = os.path.join(ds, r["id"] + "_valid.png")
    val = np.asarray(Image.open(vp)) if os.path.exists(vp) else None
    d = tile(depth_vis(inv, val))
    row = Image.new("RGB", (2 * W, im.height))
    row.paste(im, (0, 0)); row.paste(d, (W, 0))
    s = r.get("studio") or {}
    lab = f"{r.get('map')} {r.get('scene')} {r.get('shot')} pitch {r.get('pitch', '?')}"
    if r.get("scene") == "lineup":
        lu = r.get("lineup") or {}
        lab = f"{r.get('map')} LINEUP #{lu.get('id')} view={r.get('view')} n={lu.get('n')} {lu.get('layout')} pitch {r.get('pitch', '?')}"
    if r.get("group_h") is not None:
        lab += f" group_h {float(r['group_h']):.2f}"
    if r.get("char_luma") is not None:
        lab += f" char_luma {float(r['char_luma']):.0f}"
    if s:
        lab += f" | STUDIO {s.get('colour')}"
    ImageDraw.Draw(row).text((6, 6), lab, fill=(255, 255, 0))
    return row


def _sheet(rows, out):
    cols = 2
    h = max(r.height for r in rows)
    sheet = Image.new("RGB", (cols * 2 * W + (cols - 1) * 8, ((len(rows) + 1) // cols) * (h + 8)), (30, 30, 30))
    for i, r in enumerate(rows):
        sheet.paste(r, ((i % cols) * (2 * W + 8), (i // cols) * (h + 8)))
    sheet.save(out)


def mixed(ds, out, since, n_map=9, n_studio=3):
    new = _load_new(ds, since)
    rng = random.Random(2)
    st = [r for r in new if r.get("scene") == "studio" and (r.get("studio") or {}).get("kind") == "enclosure"]
    mp = [r for r in new if r.get("scene") not in ("studio", "lineup")]
    rng.shuffle(st); rng.shuffle(mp)
    _sheet([_row(ds, r) for r in mp[:n_map] + st[:n_studio]], out)
    print(out, len(new), "new frames,", len(st), "enclosure studio")


def lineup(ds, out, since, n_lineups=2, per=5, n_other=2):
    """Several views of the same lineups (the lineups with the most views first) plus other new frames."""
    new = _load_new(ds, since)
    by = {}
    for r in new:
        if r.get("scene") == "lineup":
            by.setdefault((r.get("lineup") or {}).get("id"), []).append(r)
    order = {"front": 0, "top": 1, "34": 2, "left": 3, "right": 4}
    groups = sorted(by.values(), key=lambda g: -len({x.get("view") for x in g}))[:n_lineups]
    rows = []
    for g in groups:
        g = sorted(g, key=lambda x: order.get(x.get("view"), 9))
        seen, pickv = set(), []
        for x in g:  # distinct views first
            if x.get("view") not in seen:
                seen.add(x.get("view")); pickv.append(x)
        pickv += [x for x in g if x not in pickv]
        rows += [_row(ds, x) for x in pickv[:per]]
    rng = random.Random(3)
    oth = [r for r in new if r.get("scene") != "lineup"]
    st = [r for r in oth if r.get("scene") == "studio"]
    mp = [r for r in oth if r.get("scene") != "studio"]
    rng.shuffle(st); rng.shuffle(mp)
    rows += [_row(ds, r) for r in (st[:1] + mp)[:n_other]]
    _sheet(rows, out)
    nl = sum(len(g) for g in by.values())
    print(out, len(rows), "rows;", len(new), "new frames,", nl, "lineup frames in", len(by), "lineups,",
          len(st), "studio")


def studioqc(ds, out, since, n=6, keep_bad="0"):
    """RGB | depth | |depth - analytic plate depth| / plate depth for studio frames that logged their plates."""
    import studio_qc
    recs = _load_new(ds, since) if keep_bad == "0" else [
        json.loads(l) for l in open(os.path.join(ds, "meta.jsonl"))]
    st = [r for r in recs if (r.get("studio") or {}).get("planes") and os.path.exists(os.path.join(ds, r["id"] + ".png"))]
    random.Random(2).shuffle(st)
    rows = []
    for r in st[:int(n)]:
        inv = np.load(os.path.join(ds, r["id"] + "_invdepth.npy"))
        z = studio_qc.analytic_depth(r["studio"], *inv.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.abs(np.where(inv > 0, 1 / inv, np.nan) / z - 1)
        g = np.clip(np.nan_to_num(err, nan=0.0) / 0.10, 0, 1)
        e = np.stack([g, g, g], -1)
        e[np.isfinite(z) & ~(err < studio_qc.TOL)] = [1, 0, 0]
        e[~np.isfinite(z)] = [0, 0, 0.35]  # no plate on this pixel
        ev = tile(Image.fromarray((e * 255).astype(np.uint8)))
        base = _row(ds, r)
        row = Image.new("RGB", (3 * W, base.height))
        row.paste(base, (0, 0)); row.paste(ev, (2 * W, 0))
        q = (r.get("depth_qc") or {}).get("studio_err")
        ok = np.isfinite(z) & (err < studio_qc.TOL)
        ImageDraw.Draw(row).text((2 * W + 6, 6), "plate px within 3 %%: %.1f %% (all) | QC excl. chars: %s" % (
            100 * ok.sum() / max(1, np.isfinite(z).sum()), "n/a" if q is None else "%.2f %% off" % (100 * q)),
            fill=(255, 255, 0))
        rows.append(row)
    if not rows:
        print("no studio frames with logged plates"); return
    h = max(r.height for r in rows)
    sheet = Image.new("RGB", (3 * W, len(rows) * (h + 8)), (30, 30, 30))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * (h + 8)))
    sheet.save(out)
    print(out, len(rows), "studio frames")


def clips(ds, out, n=8):
    recs = [json.loads(l) for l in open(os.path.join(ds, "meta.jsonl"))]
    by = {}
    for r in recs:
        by.setdefault((r.get("session"), r.get("clip")), []).append(r)
    keys = list(by)
    random.Random(2).shuffle(keys)
    rows = []
    for k in keys[:n]:
        rs = by[k]
        r = rs[len(rs) // 2]
        p = lambda suf: os.path.join(ds, r["id"] + suf)
        im = tile(Image.open(p(".png")).convert("RGB"))
        prev = tile(Image.open(p("_prev.png")).convert("RGB"))
        fl = np.load(p("_flow.npy"))
        val = np.asarray(Image.open(p("_valid.png")))
        fv, mmax = flow_vis(fl, val)
        occ = np.asarray(Image.open(p("_occ.png")))
        ov = np.zeros(occ.shape + (3,), np.uint8)
        ov[val > 0] = [40, 90, 40]; ov[occ > 0] = [255, 60, 60]
        inv = np.load(p("_invdepth.npy"))
        tiles = [prev, im, tile(fv), tile(Image.fromarray(ov)), tile(depth_vis(inv))]
        row = Image.new("RGB", (len(tiles) * W, im.height))
        for i, t in enumerate(tiles):
            row.paste(t, (i * W, 0))
        ImageDraw.Draw(row).text((6, 6), f"{r.get('map')} clip {r.get('clip')} {r.get('path', '')} "
                                 f"flow max {mmax:.1f}px valid {float((val > 0).mean()):.2f} "
                                 f"photo gt/zero {r.get('photo_err_gt')}/{r.get('photo_err_zero')}",
                                 fill=(255, 255, 0))
        rows.append(row)
    h = rows[0].height
    sheet = Image.new("RGB", (rows[0].width, len(rows) * (h + 6)), (30, 30, 30))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * (h + 6)))
    ImageDraw.Draw(sheet).text((6, sheet.height - 14), "previous | current | flow current->previous (HSV) | "
                               "valid (green) / occluded (red) | depth", fill=(255, 255, 255))
    sheet.save(out)
    print(out, len(rows), "clips")


if __name__ == "__main__":
    {"studio": studio, "clips": clips, "mixed": mixed, "lineup": lineup, "studioqc": studioqc}[sys.argv[1]](*sys.argv[2:])

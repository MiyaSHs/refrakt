# SPDX-License-Identifier: MIT-0
"""Capture session (parallax-cap style raw dumps) -> refrakt dataset directory.

    python -m refrakt_ml.ingest SESSION_DIR --out DATASET_DIR [--near 7 --far 28378] [--map NAME]

Session layout read: session.json (optional: name, appid, slug, style, reversed_z, near, far, map),
frames.jsonl (one capture per line: t, frame, color{file,w,h,format}, depth{file,w,h,format,draws},
optional scene{...} (the 8-bit scene target copied in the same pass as the depth), colorspace), layer.log.

Fixes over the original post-processor are folded in:
  * draws are the whole capture window's sum (new layers); sessions from older layers that recorded the
    last pass's draws (often 1) get --min-draws disabled with a message instead of dropping every frame;
  * MSAA scene depth: the layer can't copy it; its log message is surfaced, and a session whose captures
    are all flat/zero is reported as "main depth is probably MSAA, turn MSAA off";
  * reversed-Z: vote on the far/sky clear value, falling back to the median z (> 0.5 = standard) when no
    frame has a far region (indoor sessions); flat buffers are excluded from the vote;
  * --delete-raw never deletes when 0 frames were kept;
  * colour: the scene target copied in the same pass as the depth (aligned under motion) when it is
    display-referred 8-bit and depth-sized (--colour auto), otherwise the presented image;
  * flat and duplicate tests are scale-free (p1-p99 range / unique count; median-normalised block diff).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

from . import vkformats as vk


# ---------------------------------------------------------------- pure helpers (unit tested)

def is_flat(disp):
    s = disp[::4, ::4]
    lo, hi = np.percentile(s, 1), np.percentile(s, 99)
    return bool(hi - lo <= 1e-6 or np.unique(s).size < 64)


def block_mean(a, n=48):
    h, w = a.shape[:2]
    bh, bw = max(h // n, 1), max(w // n, 1)
    hh, ww = (h // bh) * bh, (w // bw) * bw
    return a[:hh, :ww].reshape((hh // bh, bh, ww // bw, bw) + a.shape[2:]).mean(axis=(1, 3))


def norm_small(disp):
    small = block_mean(disp)
    pos = small[small > 0]
    med = float(np.median(pos)) if pos.size else 1.0
    return small / max(med, 1e-9)


def vote_reversed_z(zs):
    """zs: iterable of raw z buffers in [0,1]. Returns (reversed, info dict)."""
    votes, medians = [], []
    for z in zs:
        if is_flat(z):
            continue
        n0, n1 = int(np.count_nonzero(z <= 0.0)), int(np.count_nonzero(z >= 1.0))
        if n0 + n1 > z.size * 0.002:
            votes.append(n0 > n1)
        inner = z[(z > 0) & (z < 1)]
        medians.append(float(np.median(inner)) if inner.size else 0.5)
    if votes:
        rev = sum(votes) * 2 > len(votes)
    else:  # no far region anywhere (indoor): perspective z crowds to the far value -> median > 0.5 = standard
        rev = bool(medians) and float(np.median(medians)) < 0.5
    return bool(rev), {"votes": len(votes), "for_reversed": int(sum(votes)),
                       "median_z": float(np.median(medians)) if medians else float("nan")}


def z_to_inv(z, reversed_z, near=None, far=None):
    """Raw [0,1] z -> (inverse depth or affine-of-inverse disparity, kind). D3D-style [0,1] projection.
    Standard: 1/d = (1-z)/near + z/far.  Reversed: 1/d = z/near + (1-z)/far (far=inf -> z/near)."""
    disp = z if reversed_z else 1.0 - z
    if near:
        inv_far = 0.0 if not far else 1.0 / far
        return (disp / near + (1.0 - disp) * inv_far).astype(np.float32), "inv"
    return disp.astype(np.float32), "affine_inv"


def valid_mask(z, reversed_z, near_clip=0.05):
    """Real-geometry pixels: not the far clear (sky / skybox) and not clipped against the near plane."""
    disp = z if reversed_z else 1.0 - z  # far = 0, near = 1
    return (disp > 0.0) & (disp < 1.0 - near_clip)


def effective_min_draws(frames, min_draws):
    if frames and min_draws > 0 and max(int(f["depth"].get("draws", 0)) for f in frames) < min_draws:
        return 0, (f"--min-draws {min_draws} ignored: no frame reports that many draws "
                   "(session from an old layer that stored the last pass's draws, not the frame's)")
    return min_draws, None


def pick_colour(fr, mode):
    """-> (colour record, source) or (None, reason) when mode == 'scene' and none qualifies."""
    d = fr["depth"]
    s = fr.get("scene")
    if mode != "present" and s and (s["w"], s["h"]) == (d["w"], d["h"]) and s["format"] in vk.EIGHT_BIT:
        return s, "scene"
    if mode == "scene":
        return None, "no depth-sized 8-bit scene target"
    return fr["color"], "present"


# ---------------------------------------------------------------- main

def msaa_hint(sess):
    p = os.path.join(sess, "layer.log")
    if not os.path.isfile(p):
        return None
    with open(p, errors="replace") as f:
        for line in f:
            if "MSAA" in line:
                return line.strip()
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-draws", type=int, default=30)
    ap.add_argument("--keep-all", action="store_true", help="no flat/duplicate/draws filtering")
    ap.add_argument("--colour", choices=("auto", "present", "scene"), default="auto")
    ap.add_argument("--near", type=float, help="near plane (world units) -> store true inverse depth")
    ap.add_argument("--far", type=float, help="far plane (omit/0 = infinite)")
    ap.add_argument("--reversed-z", choices=("auto", "yes", "no"), default="auto")
    ap.add_argument("--map", help="map / level label (dataset split key)")
    ap.add_argument("--max-sky", type=float, default=0.85, help="drop frames with more invalid (sky) than this")
    ap.add_argument("--max-clip", type=float, default=0.005, help="drop frames with more near-clipped pixels than this")
    ap.add_argument("--pair-dt", type=float, default=0.5, help="link consecutive kept frames closer than this (s)")
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--depth-dtype", choices=("float32", "float16"), default="float32",
                    help="_invdepth.npy dtype (float16 halves the disk; readers cast to float32)")
    ap.add_argument("--dup-window", type=int, default=1,
                    help="compare against this many last kept frames (a view swinging back counts as a duplicate)")
    ap.add_argument("--min-dt", type=float, default=0.0, help="min seconds between kept frames")
    ap.add_argument("--dup-thresh", type=float, default=0.01,
                    help="drop a frame whose median-normalised depth blocks differ less than this from the last kept")
    ap.add_argument("--tag", action="append", default=[], metavar="K=V", help="extra meta field on every record")
    a = ap.parse_args(argv)

    sess = os.path.abspath(a.session.rstrip("/"))
    info = {}
    if os.path.isfile(os.path.join(sess, "session.json")):
        info = json.load(open(os.path.join(sess, "session.json")))
    frames = [json.loads(l) for l in open(os.path.join(sess, "frames.jsonl")) if l.strip()]
    near = a.near or info.get("near")
    far = a.far if a.far is not None else info.get("far")
    game = info.get("slug") or info.get("name") or os.path.basename(os.path.dirname(sess))
    sname = os.path.basename(sess)
    print(f"{sname}: {len(frames)} captures, game {info.get('name', '?')}")
    n_all = len(frames)
    frames = [f for f in frames if os.path.exists(os.path.join(sess, f["depth"]["file"]))
              and (os.path.exists(os.path.join(sess, f["color"]["file"])) or "scene" in f)]
    if len(frames) < n_all:
        print(f"  {n_all - len(frames)} captures have no raw dumps on disk (deleted?): skipped")
    hint = msaa_hint(sess)
    if hint:
        print("  layer.log:", hint)

    def load_z(fr):
        d = fr["depth"]
        return vk.decode_depth(os.path.join(sess, d["file"]), d["w"], d["h"], d["format"])

    if a.reversed_z != "auto":
        rev = a.reversed_z == "yes"
    elif info.get("reversed_z") is not None:
        rev = bool(info["reversed_z"])
    else:
        rev, vi = vote_reversed_z(load_z(f) for f in frames[:60])
        print(f"  reversed-Z: {rev} ({vi['votes']} far-region votes, {vi['for_reversed']} reversed; median z {vi['median_z']:.4f})")

    min_draws, msg = effective_min_draws(frames, 0 if a.keep_all else a.min_draws)
    if msg:
        print("  " + msg)

    os.makedirs(a.out, exist_ok=True)
    meta = open(os.path.join(a.out, "meta.jsonl"), "a")
    existing = sum(1 for _ in open(os.path.join(a.out, "meta.jsonl")))
    kept, flat_n, prev_small, prev_id, prev_t = 0, 0, None, None, None
    recent = []  # depth thumbnails of the last --dup-window kept frames
    hud_acc = hud_sq = None
    hud_n = 0
    for fr in frames:
        d = fr["depth"]
        if int(d.get("draws", 0)) < min_draws:
            continue
        z = load_z(fr)
        disp = z if rev else 1.0 - z
        if is_flat(disp):
            flat_n += 1
            if not a.keep_all:
                continue
        valid = valid_mask(z, rev)
        if not a.keep_all:
            clipped = disp >= 0.95
            if clipped.mean() > a.max_clip or (1 - valid.mean()) > a.max_sky:
                continue
            small = norm_small(disp)
            if any(ps.shape == small.shape and np.abs(small - ps).mean() < a.dup_thresh for ps in recent):
                continue
            if a.min_dt > 0 and prev_t is not None and 0 <= float(fr.get("t", 0.0)) - prev_t < a.min_dt:
                continue
            prev_small = small
            recent = (recent + [small])[-a.dup_window:]
        c, src = pick_colour(fr, a.colour)
        if c is None or not os.path.exists(os.path.join(sess, c["file"])):
            continue
        rgb, kind = vk.decode_color(os.path.join(sess, c["file"]), c["w"], c["h"], c["format"])
        rgb8, enc = vk.to_srgb8(rgb, kind, fr.get("colorspace", 0))
        if (c["w"], c["h"]) != (d["w"], d["h"]):
            rgb8 = np.asarray(Image.fromarray(rgb8).resize((d["w"], d["h"]), Image.LANCZOS))
        inv, dkind = z_to_inv(z, rev, near, far)
        inv[~valid] = 0.0
        sid = f"{game}-{sname}-{existing + kept:06d}"
        Image.fromarray(rgb8).save(os.path.join(a.out, sid + ".png"), compress_level=6)
        np.save(os.path.join(a.out, sid + "_invdepth.npy"), inv.astype(a.depth_dtype))
        Image.fromarray(valid.astype(np.uint8) * 255).save(os.path.join(a.out, sid + "_valid.png"))
        t = float(fr.get("t", 0.0))
        linked = prev_id if (prev_t is not None and 0 < t - prev_t <= a.pair_dt) else None
        rec = {"id": sid, "game": game, "map": a.map or info.get("map"), "session": sname, "t": t, "src_frame": fr.get("frame"),
               "prev": linked, "w": d["w"], "h": d["h"], "reversed_z": rev, "depth_kind": dkind, "near": near, "far": far,
               "depth_format": d["format"], "draws": d.get("draws"), "color_format": c["format"], "color_encoding": enc,
               "color_source": src, "valid_frac": round(float(valid.mean()), 4)}
        for kv in a.tag:
            k, _, v = kv.partition("=")
            rec[k] = v
        meta.write(json.dumps(rec) + "\n")
        prev_id, prev_t = sid, t
        small8 = block_mean(rgb8.astype(np.float32), 160)
        if hud_acc is None or hud_acc.shape != small8.shape:
            hud_acc, hud_sq, hud_n = np.zeros_like(small8), np.zeros_like(small8), 0
        hud_acc += small8
        hud_sq += small8 * small8
        hud_n += 1
        kept += 1
    meta.close()
    print(f"  kept {kept} of {len(frames)} -> {a.out}")
    if frames and flat_n == len(frames):
        print("  every capture is flat: the main depth is probably MSAA (can't be copied) -- turn MSAA off in the game")
    if hud_n >= 20:
        std = np.sqrt(np.maximum(hud_sq / hud_n - (hud_acc / hud_n) ** 2, 0)).mean(-1)
        m = Image.fromarray((std < 2.0).astype(np.uint8) * 255).resize((frames[0]["depth"]["w"], frames[0]["depth"]["h"]), Image.NEAREST)
        m.save(os.path.join(a.out, "hud.png"))
    if a.delete_raw and kept == 0:
        print("  --delete-raw skipped: nothing was kept, the raw dumps are all there is")
    elif a.delete_raw:
        for fr in frames:
            for k in ("color", "depth", "scene", "depth1", "depth2", "depth3"):
                if k in fr:
                    try:
                        os.remove(os.path.join(sess, fr[k]["file"]))
                    except OSError:
                        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

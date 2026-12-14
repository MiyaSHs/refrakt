# SPDX-License-Identifier: MIT-0
"""Consecutive-frame pairs with engine motion for the temporal-consistency regulariser (train_multi --clip-sets).

A clip set holds <id>.png (frame t), <id>_prev.png (frame t-1), <id>_flow.npy (HxWx2 float, current -> previous
in pixels: prev_pos = p + flow(p)), <id>_valid.png and, for GMod, <id>_occ.png (non-zero = occluded / disoccluded).
Only the images and the motion are used - never the depth (GMod / Palworld are eval-only for labels). HUD pixels
are masked out: the game's fixed HUD mask (HUD_FROM) plus a per-pair screen-fixed overlay detector.

Held out of the regulariser so the metrics stay honest: the capture's own test split (the motion-eval clips),
frames flagged `suspect` (flow / photometric mismatch) and every clip from a scene (map, or session when there is
no map) that one of the wobble-metric sequences (tools/depth-flicker DEFAULT_SEQS) is built from.
"""
import json
import os
import random
import sys

import numpy as np
import torch

from .data import jitter
from .sample_io import read_rgb

# clip set -> the game dataset whose HUD mask (qa_masks.hud_mask: hud_build.py's data-built mask, else hud.png)
# covers its frames: HUD pixels do not follow the scene motion and are never part of the regulariser
HUD_FROM = {"palworld-flow": "palworld"}
FLICKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "depth-flicker")


def _meta(root):
    for f in ("meta.jsonl", "meta.full-20261214.jsonl"):
        p = os.path.join(root, f)
        if os.path.exists(p):
            yield from (json.loads(l) for l in open(p) if l.strip())


def wobble_scenes(datasets):
    """(game, map or session) of every frame the wobble metric's pans / jitters / chains are built from."""
    sys.path.insert(0, os.path.abspath(FLICKER))
    try:
        from flicker import DEFAULT_SEQS
    except ImportError:
        return set()
    want = {}
    for sp in DEFAULT_SEQS:
        ds, fid = sp.split(":", 1)[1].split("/")[:2]
        want.setdefault(ds, set()).add(fid)
    out = set()
    for ds, ids in want.items():
        for r in _meta(os.path.join(datasets, ds)):
            if r["id"] in ids:
                out.add(scene_key(r))
    return out


def scene_key(r):
    return (str(r.get("game", "")).lower(), r.get("map") or r.get("session"))


def clip_records(datasets, names):
    """-> (records, notes). Train-usable pairs of the named clip sets."""
    excl = wobble_scenes(datasets)
    recs, notes = [], []
    for n in names:
        root = os.path.join(datasets, n)
        k = {"total": 0, "test": 0, "suspect": 0, "wobble_scene": 0, "missing": 0}
        for r in _meta(root):
            k["total"] += 1
            if r.get("split") in ("test", "holdout", "eval", "val"):
                k["test"] += 1
            elif r.get("suspect"):
                k["suspect"] += 1
            elif scene_key(r) in excl:
                k["wobble_scene"] += 1
            elif not all(os.path.exists(os.path.join(root, r["id"] + s)) for s in ("_prev.png", "_flow.npy", "_valid.png")):
                k["missing"] += 1
            else:
                recs.append(dict(r, _root=root))
        notes.append(f"clip set {n}: {sum(1 for x in recs if x['_root'] == root)} pairs used "
                     f"of {k['total']} (test {k['test']}, suspect {k['suspect']}, wobble-metric scene {k['wobble_scene']}, "
                     f"missing files {k['missing']})")
    return recs, notes


def fixed_hud(root, H, W):
    """(H, W) bool HUD mask for a clip set (HUD_FROM), or None."""
    src = HUD_FROM.get(os.path.basename(os.path.normpath(root)))
    if not src:
        return None
    from .qa_masks import hud_mask
    return hud_mask(os.path.join(os.path.dirname(os.path.normpath(root)), src), H, W)


def screen_fixed(cur, prev, flow, still=0.012, moved=0.05, min_flow=1.0, block=8, frac=0.5):
    """Per-pair screen-fixed overlay detector (HUD / markers / popups the fixed mask misses): pixels that did not
    change between the frames although the scene under them moved (|flow| >= min_flow px and the motion-warped
    previous frame differs there), voted per block x block cell and grown by one cell. -> (h, w) bool."""
    from .losses import warp_prev
    d_still = (cur - prev).abs().mean(0)
    wpc, inb = warp_prev(prev, flow[None].expand(3, *flow.shape).contiguous())  # colour channels as the batch
    d_warp = (cur - wpc).abs().mean(0)
    px = ((d_still < still) & (d_warp > moved) & (flow.norm(dim=0) >= min_flow) & inb[0]).float()
    h, w = px.shape
    hb, wb = -(-h // block), -(-w // block)
    pad = torch.nn.functional.pad(px[None, None], (0, wb * block - w, 0, hb * block - h))
    cell = (torch.nn.functional.avg_pool2d(pad, block) > frac).float()
    cell = torch.nn.functional.max_pool2d(cell, 3, 1, 1)
    return torch.nn.functional.interpolate(cell, scale_factor=block, mode="nearest")[0, 0, :h, :w] > 0


def _resize(x, h, w, mode):
    return torch.nn.functional.interpolate(x[None], (h, w), mode=mode,
                                           **({"align_corners": False} if mode == "bilinear" else {}))[0]


def load_pair(r, h, w):
    """-> cur (3,h,w), prev (3,h,w) in [0,1]; flow (2,h,w) in pixels of the (h,w) frame; mask (h,w) float."""
    from PIL import Image
    stem = os.path.join(r["_root"], r["id"])
    cur = torch.from_numpy(read_rgb(stem).copy()).permute(2, 0, 1).float() / 255
    prev = torch.from_numpy(np.asarray(Image.open(stem + "_prev.png").convert("RGB")).copy()).permute(2, 0, 1).float() / 255
    fl = np.load(stem + "_flow.npy").astype(np.float32)
    H, W = cur.shape[1:]
    fl = torch.from_numpy(fl).permute(2, 0, 1) if fl.shape[-1] == 2 else torch.from_numpy(fl)
    if tuple(fl.shape[1:]) != (H, W):  # motion stored at another resolution (e.g. upscaler input): to colour px
        fh, fw = fl.shape[1:]
        fl = _resize(fl, H, W, "bilinear") * torch.tensor([W / fw, H / fh]).view(2, 1, 1)
    m = np.asarray(Image.open(stem + "_valid.png")) > 0
    if os.path.exists(stem + "_occ.png"):
        m = m & ~(np.asarray(Image.open(stem + "_occ.png")) > 0)
    hud = fixed_hud(r["_root"], H, W)
    if hud is not None:
        m = m & ~hud
    m = torch.from_numpy(m.astype(np.float32))
    cur, prev = _resize(cur, h, w, "bilinear"), _resize(prev, h, w, "bilinear")
    fl = _resize(fl, h, w, "bilinear") * torch.tensor([w / W, h / H]).view(2, 1, 1)
    m = (_resize(m[None], h, w, "nearest")[0] > 0.5).float()
    m = m * (~screen_fixed(cur, prev, fl)).float()
    return cur, prev, fl, m


class ClipPairs(torch.utils.data.Dataset):
    def __init__(self, recs, h, w):
        self.recs, self.h, self.w = recs, h, w

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        g = random.Random()
        for _ in range(20):
            r = self.recs[i % len(self.recs)]
            try:
                cur, prev, fl, m = load_pair(r, self.h, self.w)
                break
            except (OSError, ValueError) as e:
                print(f"clip skip {r['id']}: {e}", flush=True)
                i = g.randrange(len(self.recs))
        else:
            raise RuntimeError("20 unreadable clip pairs in a row")
        if g.random() < 0.5:  # mirror both frames and the motion
            cur, prev, m = cur.flip(-1), prev.flip(-1), m.flip(-1)
            fl = fl.flip(-1) * torch.tensor([-1.0, 1.0]).view(2, 1, 1)
        seed = g.randint(0, 1 << 30)  # the same photometric change on both frames
        cur = jitter(cur, torch.Generator().manual_seed(seed))
        prev = jitter(prev, torch.Generator().manual_seed(seed))
        return {"cur": cur, "prev": prev, "flow": fl, "mask": m}

# SPDX-License-Identifier: MIT-0
"""Cheap per-frame sanity scan of the captured datasets, streaming one frame at a time (low RAM).

A frame is bad when its RGB is near-black (mean luma < 6 / 255: loading screens, fades, a game that has not
drawn yet), featureless (< 3 % textured pixels) with less than half its pixels carrying depth (camera in a wall), its depth file is missing or unreadable or has non-finite values, or fewer than 2 % of its pixels
carry valid depth. Results go to ~/.cache/refrakt/train-multi/bad_frames/<dataset>.json; load_dataset() skips
those ids in training and evaluation. Rescanning only reads frames not yet checked (a dataset grows while
captures run).

    python -m refrakt_ml.badframes [--datasets DIR] [--names a,b]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from .sample_io import has_invdepth, has_rgb, read_invdepth, rgb_path

BAD_DIR = os.path.expanduser(os.environ.get("REFRAKT_BAD_FRAMES", "~/.cache/refrakt/train-multi/bad_frames"))


def bad_ids(name):
    try:
        return set(json.load(open(os.path.join(BAD_DIR, name + ".json")))["bad"])
    except (OSError, ValueError, KeyError):
        return set()


def check(stem, luma_min=6.0, valid_min=0.02):
    """-> reason string or None."""
    try:
        im = Image.open(rgb_path(stem) or stem + ".png")
        im.draft("RGB", (im.width // 8, im.height // 8))
        im = im.convert("L").reduce(4)
        y = np.asarray(im, np.float32)
        if float(y.mean()) < luma_min:
            return "black"
        # featureless: < 3 % textured pixels (camera inside geometry, flat fill). Only dropped together with
        # mostly missing depth below: flat-shaded stylized close-ups have full real depth and stay.
        gx, gy = np.abs(np.diff(y, axis=1))[:-1], np.abs(np.diff(y, axis=0))[:, :-1]
        featureless = float(((gx + gy) > 2.0).mean()) < 0.03
    except (OSError, ValueError) as e:
        return f"rgb unreadable ({e.__class__.__name__})"
    if not has_invdepth(stem):
        return "depth missing"
    try:
        inv = np.asarray(read_invdepth(stem)[::4, ::4], np.float32)
        if not np.isfinite(inv).all():
            return "depth non-finite"
        v = inv > 0
        if os.path.exists(stem + "_valid.png"):
            vm = np.asarray(Image.open(stem + "_valid.png"))[::4, ::4] > 0
            if vm.shape == v.shape:
                v &= vm
        if v.mean() < valid_min:
            return "depth invalid"
        if featureless and v.mean() < 0.5:
            return "featureless, depth < 50 %"
        # void: camera outside the map (TF2 pl_upward-000676): > 40 % pure-black pixels, none with depth
        yb = np.asarray(Image.fromarray(y.astype(np.uint8)).resize((v.shape[1], v.shape[0]), Image.NEAREST)) < 4
        if yb.mean() > 0.4 and v[yb].mean() < 0.02:
            return "void (black, no depth)"
    except (OSError, ValueError) as e:
        return f"depth unreadable ({e.__class__.__name__})"
    return None


def scan(root):
    from .multidata import load_meta
    name = os.path.basename(os.path.normpath(root))
    os.makedirs(BAD_DIR, exist_ok=True)
    path = os.path.join(BAD_DIR, name + ".json")
    try:
        st = json.load(open(path))
    except (OSError, ValueError):
        st = {"bad": {}, "checked": []}
    checked = set(st["checked"])
    for r in load_meta(root):
        i = r["id"]
        if i in checked or not has_rgb(os.path.join(root, i)):
            continue
        why = check(os.path.join(root, i))
        if not why:
            from .vfx_mask import HOT_FRAME, VFX_SETS, frame_hot_share
            if name in VFX_SETS and frame_hot_share(os.path.join(root, i)) > HOT_FRAME:
                why = "heavy VFX (not in depth)"
        if why:
            st["bad"][i] = why
        checked.add(i)
    st["checked"] = sorted(checked)
    tmp = path + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, path)
    reasons = {}
    for w in st["bad"].values():
        k = w.split(" (")[0]
        reasons[k] = reasons.get(k, 0) + 1
    return name, len(checked), len(st["bad"]), reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names")
    a = ap.parse_args()
    from .multidata import discover
    for root in discover(a.datasets, a.names.split(",") if a.names else None):
        name, n, nb, why = scan(root)
        print(f"{name}: {nb}/{n} bad ({100 * nb / max(n, 1):.1f} %) {why}", flush=True)


if __name__ == "__main__":
    main()

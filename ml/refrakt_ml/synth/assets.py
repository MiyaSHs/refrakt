# SPDX-License-Identifier: MIT-0
"""Assets for the synthetic studio.

- Models: ~/.cache/refrakt/synth-models/index.json (posed static GLBs from the private converter). Any other
  glTF/GLB/VRM can be listed with `index_dir()`.
- Backdrops: CC0 HDRIs and textures from Poly Haven, downloaded at runtime into ~/.cache/refrakt/synth-assets
  (never committed), plus procedural plates (solid, gradient, stripes, checker, dots, noise).
"""
import json
import math
import os
import random
import time
import urllib.request

import numpy as np

CACHE = os.path.expanduser("~/.cache/refrakt")
MODELS = os.path.join(CACHE, "synth-models")
ASSETS = os.path.join(CACHE, "synth-assets")
UA = {"User-Agent": "refrakt-synth-studio/1.0"}


def load_index(path=os.path.join(MODELS, "index.json")):
    return json.load(open(path))["models"]


def index_dir(root, split_frac=0.15):
    """Plain glTF/GLB/VRM files under root (no converter sidecar): one entry each, hash split."""
    import hashlib
    out = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            if os.path.splitext(f)[1].lower() in (".glb", ".gltf", ".vrm") and not f.endswith(".flat.glb"):
                mid = os.path.splitext(f)[0]
                h = int(hashlib.sha1(mid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out.append({"id": mid, "glb": os.path.join(dp, f), "source": "import", "author": "import",
                            "split": "test" if h < split_frac else "train"})
    return out


# ---------------------------------------------------------------------- Poly Haven (CC0)

def _get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_polyhaven(n_hdri=40, n_tex=60, res="1k", seed=0):
    """Download CC0 HDRIs (tonemapped to 8-bit equirect PNG) and diffuse textures. Idempotent."""
    import cv2
    os.makedirs(os.path.join(ASSETS, "hdri"), exist_ok=True)
    os.makedirs(os.path.join(ASSETS, "tex"), exist_ok=True)
    man_p = os.path.join(ASSETS, "manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {"licence": "CC0 (Poly Haven)", "hdri": {}, "tex": {}}
    rng = random.Random(seed)
    for kind, n in (("hdris", n_hdri), ("textures", n_tex)):
        key = "hdri" if kind == "hdris" else "tex"
        have = len(man[key])
        if have >= n:
            continue
        lst = json.loads(_get(f"https://api.polyhaven.com/assets?t={kind}"))
        ids = sorted(lst)
        if kind == "textures":  # floors / walls / fabrics read best as backdrops
            pref = [i for i in ids if set(lst[i].get("categories", [])) & {"floor", "wall", "brick", "wood", "fabric",
                                                                             "plaster-concrete", "tiles", "terrain"}]
            ids = pref or ids
        rng.shuffle(ids)
        for aid in ids:
            if len(man[key]) >= n:
                break
            if aid in man[key]:
                continue
            try:
                files = json.loads(_get(f"https://api.polyhaven.com/files/{aid}"))
                if kind == "hdris":
                    url = files["hdri"]["2k"]["hdr"]["url"]
                    raw = _get(url, 180)
                    tmp = os.path.join(ASSETS, "hdri", aid + ".hdr")
                    open(tmp, "wb").write(raw)
                    hdr = cv2.imread(tmp, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
                    os.remove(tmp)
                    lum = (hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32))
                    x = hdr * (0.25 / max(1e-4, float(np.median(lum))))
                    x = x / (1 + x) * 1.6
                    ldr = (np.clip(x, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
                    cv2.imwrite(os.path.join(ASSETS, "hdri", aid + ".png"), ldr[..., ::-1])
                else:
                    d = files.get("Diffuse") or files.get("diffuse") or files.get("Color")
                    url = d[res]["jpg"]["url"]
                    open(os.path.join(ASSETS, "tex", aid + ".jpg"), "wb").write(_get(url, 120))
                man[key][aid] = {"url": url, "name": lst[aid].get("name"), "categories": lst[aid].get("categories")}
                json.dump(man, open(man_p, "w"), indent=0)
                time.sleep(0.2)
            except Exception as e:  # noqa: BLE001
                print("polyhaven skip", aid, e)
    return man


def list_assets():
    hd = os.path.join(ASSETS, "hdri")
    tx = os.path.join(ASSETS, "tex")
    h = sorted(os.path.join(hd, f) for f in os.listdir(hd) if f.endswith(".png")) if os.path.isdir(hd) else []
    t = sorted(os.path.join(tx, f) for f in os.listdir(tx) if f.endswith(".jpg")) if os.path.isdir(tx) else []
    return h, t


# ---------------------------------------------------------------------- procedural plates

def _col(rng, sat=None):
    import colorsys
    hh = rng.random()
    s = rng.uniform(0.0, 0.8) if sat is None else sat
    v = rng.uniform(0.15, 0.98)
    return np.array(colorsys.hsv_to_rgb(hh, s, v), np.float32)


def _col_away(rng, avoid, min_de=25.0, tries=30):
    """A random colour at least min_de (CIE76 Delta E) from every Lab colour in avoid (best of `tries`)."""
    if avoid is None or not len(avoid):
        return _col(rng)
    from .contrast import rgb_lab
    best, best_d = None, -1.0
    for _ in range(tries):
        c = _col(rng)
        d = float(np.linalg.norm(np.asarray(avoid, np.float32) - rgb_lab(c), axis=1).min())
        if d >= min_de:
            return c
        if d > best_d:
            best, best_d = c, d
    return best


def plate_image(rng, size=512, avoid=None):
    """-> (uint8 RGB image, kind). Solid colours dominate (the flat-background case matters most).
    avoid: Lab colours of the characters in front (both plate colours keep their distance from them)."""
    kind = rng.choices(["solid", "gradient", "radial", "stripes", "checker", "dots", "noise"],
                       [0.34, 0.24, 0.1, 0.08, 0.08, 0.08, 0.08])[0]
    a, b = _col_away(rng, avoid), _col_away(rng, avoid)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    if kind == "solid":
        img = np.broadcast_to(a, (size, size, 3)).copy()
    elif kind == "gradient":
        ang = rng.uniform(0, 2 * math.pi)
        t = (np.cos(ang) * (x - .5) + np.sin(ang) * (y - .5)) + .5
        img = a * (1 - t[..., None]) + b * t[..., None]
    elif kind == "radial":
        t = np.clip(np.hypot(x - .5, y - .5) * 1.6, 0, 1)
        img = a * (1 - t[..., None]) + b * t[..., None]
    elif kind == "stripes":
        f = rng.choice([4, 6, 8, 12, 16])
        ang = rng.choice([0, math.pi / 4, math.pi / 2, -math.pi / 4])
        t = (np.sin((np.cos(ang) * x + np.sin(ang) * y) * f * 2 * math.pi) > 0).astype(np.float32)
        img = a * (1 - t[..., None]) + b * t[..., None]
    elif kind == "checker":
        f = rng.choice([4, 8, 12, 16])
        t = ((np.floor(x * f) + np.floor(y * f)) % 2).astype(np.float32)
        img = a * (1 - t[..., None]) + b * t[..., None]
    elif kind == "dots":
        f = rng.choice([6, 10, 16])
        t = (np.hypot((x * f) % 1 - .5, (y * f) % 1 - .5) < rng.uniform(.15, .35)).astype(np.float32)
        img = a * (1 - t[..., None]) + b * t[..., None]
    else:
        import cv2
        n = np.random.default_rng(rng.randrange(1 << 30)).random((size // 16, size // 16)).astype(np.float32)
        t = cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        img = a * (1 - t[..., None]) + b * t[..., None]
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8), kind


def load_rgb(path, max_side=2048):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)))
    return np.asarray(im)

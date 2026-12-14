# SPDX-License-Identifier: MIT-0
"""Lighting styles for the synthetic studio (RGB only: depth, mask and normals never depend on them).

`style_light(rng, eye, target, pts, legacy)` draws one style per frame from STYLE_W and returns the light dict for
gl.Renderer.render (styled lighting, mode 1) plus a compact summary for the record (`light_style`, `light`):

  classic      the old single-light setup (legacy dict, as in the flat set)
  three_point  key / fill / rim, random directions around the camera (25 % fully random), neutral-warm colours
  coloured     three-point with saturated, often complementary key / rim colours (club / neon / stage looks)
  hard_shadow  one hard directional sun with a shadow map (self-shadowing, contact shadows on floor / plate)
  cel          strong toon: 2-3 band cel ramp, hard rim highlight, toon specular, often shadow-mapped
  night        low-key: dark hemispherical ambient, one coloured point / spot light with shadows, dim sky / plate
  backlit      key behind the characters (silhouette), strong rim, little fill, bright background (rare)
  soft_ao      overcast / studio box: bright ambient, soft key, strong AO

Every styled frame also varies specular (none / glossy / toon highlight) and screen-space AO (gl.Renderer._ssao).
Shadow maps: characters and seats cast (gl obj "cast"); directional lights use an orthographic light camera fit
to the casters, point / spot lights a perspective one aimed at the characters.

    $SPY -m refrakt_ml.synth.lighting sheet OUT.jpg [--lit DIR --flat DIR]   # per style: lit | flat twin | depth
"""
import colorsys
import math

import numpy as np

STYLE_W = {"classic": 0.12, "three_point": 0.20, "coloured": 0.12, "hard_shadow": 0.18, "cel": 0.16,
           "night": 0.10, "backlit": 0.04, "soft_ao": 0.08}


def _dir(az, el):
    return np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])


def _ortho(l, r, b, t, n, f):
    return np.array([[2 / (r - l), 0, 0, -(r + l) / (r - l)], [0, 2 / (t - b), 0, -(t + b) / (t - b)],
                     [0, 0, -2 / (f - n), -(f + n) / (f - n)], [0, 0, 0, 1]], np.float64)


def _look_at(eye, target):
    from .gl import look_at
    up = (0, 1, 0) if abs(_unit(np.subtract(target, eye))[1]) < 0.98 else (0, 0, 1)
    return look_at(eye, target, up).astype(np.float64)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / max(1e-9, float(np.linalg.norm(v)))


def dir_shadow(L, pts, margin=0.05):
    """Orthographic light camera (towards -L) fit to the caster points -> SVP (4, 4), texel size (m)."""
    c = (pts.min(0) + pts.max(0)) / 2
    ext = float(np.ptp(pts, 0).max()) + 1.0
    V = _look_at(c + _unit(L) * (ext * 2 + 2), c)
    q = pts @ V[:3, :3].T + V[:3, 3]
    lo, hi = q.min(0), q.max(0)
    pad = margin * max(hi[0] - lo[0], hi[1] - lo[1]) + 0.05
    n, f = max(0.01, -hi[2] - 0.5), -lo[2] + ext * 6 + 50  # far: receivers far behind (floor, plate) clamp
    P = _ortho(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, n, f)
    return P @ V, max(hi[0] - lo[0], hi[1] - lo[1]) / 2048, f - n


def spot_shadow(pos, aim, pts):
    """Perspective light camera at pos aimed at aim covering the caster points -> SVP, cos of the half cone."""
    from .gl import perspective
    V = _look_at(pos, aim)
    q = pts @ V[:3, :3].T + V[:3, 3]
    zf = np.maximum(-q[:, 2], 0.05)
    half = float(np.max(np.arctan(np.maximum(np.abs(q[:, 0]), np.abs(q[:, 1])) / zf)))
    fov = min(150.0, max(30.0, math.degrees(2 * half) * 1.25))
    P = perspective(fov, 1.0, max(0.05, 0.3 * float(zf.min())), float(zf.max()) * 8 + 30).astype(np.float64)
    return P @ V, math.cos(math.radians(min(85.0, fov / 2 * 1.15)))


def _hue(rng, s_lo=0.5, s_hi=1.0, h=None):
    h = rng.random() if h is None else h % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, rng.uniform(s_lo, s_hi), 1.0)
    c = np.array([r, g, b])
    return c / max(1e-6, 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) ** 0.5 / 1.6  # keep brightness sane


def _warm(rng, k=0.15):
    t = rng.uniform(-1, 1)
    return np.array([1 + k * t, 1.0, 1 - k * 1.2 * t])


def _spec(rng, light, p=0.55, toon=False):
    if rng.random() < p:
        light["spec"] = round(rng.uniform(0.08, 0.6), 3)
        light["shin"] = round(math.exp(rng.uniform(math.log(8), math.log(160))), 1)
        light["spec_toon"] = int(toon or rng.random() < 0.15)


def _ao(rng, light, scale, p=0.55, strong=False):
    if strong or rng.random() < p:
        light["ao"] = {"radius": round(scale * rng.uniform(0.05, 0.2), 4),
                       "strength": round(rng.uniform(0.6, 1.0) if strong else rng.uniform(0.3, 0.85), 3),
                       "bias": round(0.005 * scale, 4)}


def _shadow_dir(rng, light, i, pts, hard=True):
    L = light["lights"][i]["dir"]
    SVP, texel, depth = dir_shadow(np.asarray(L), pts)
    light["shadow"] = {"light": i, "SVP": SVP, "bias": max(2e-4, 3 * texel / depth),
                       "normal_offset": 2.5 * texel + 0.004, "soft": 1.0 if hard else rng.uniform(1.5, 3.5),
                       "dark": rng.uniform(0.75, 1.0) if hard else rng.uniform(0.5, 0.85), "kind": "dir"}


def style_light(rng, eye, target, pts, legacy, style=None, scale=1.6):
    """-> (light dict for Renderer.render, summary dict). rng: random.Random (its own stream: the scene stream is
    not touched). pts: world points of the shadow casters (characters + seats). scale: character height (m)."""
    eye, target = np.asarray(eye, np.float64), np.asarray(target, np.float64)
    style = style or rng.choices(list(STYLE_W), list(STYLE_W.values()))[0]
    cam = _unit(eye - target)
    az_c = math.atan2(cam[0], cam[2])
    centre = (pts.min(0) + pts.max(0)) / 2
    side = rng.choice((-1, 1))

    def around(lo, hi, el_lo, el_hi, rand_p=0.25, back=False):
        if rng.random() < rand_p:
            return _dir(rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(el_lo, el_hi)))
        a = az_c + (math.pi if back else 0) + side * math.radians(rng.uniform(lo, hi))
        return _dir(a, math.radians(rng.uniform(el_lo, el_hi)))

    if style == "classic":
        light = dict(legacy)
        light["mode"] = 0
        summ = {"style": style, "shading": ["unlit", "toon", "lambert", "half_lambert"][legacy["shading"]]}
        return light, summ

    light = {"mode": 1, "eye": tuple(eye), "lights": [], "rim_pow": 0.0, "unlit_gain": 1.0,
             "model": rng.choices(["lambert", "half_lambert", "cel"], [0.35, 0.35, 0.3])[0]}
    amb = rng.uniform(0.15, 0.35)
    tint = _warm(rng, 0.1)
    light["sky_amb"] = tuple(amb * tint * rng.uniform(1.0, 1.25))
    light["gnd_amb"] = tuple(amb * tint * rng.uniform(0.55, 0.9))
    L = light["lights"]

    if style in ("three_point", "coloured"):
        if style == "coloured":
            h = rng.random()
            kc = _hue(rng, 0.35, 0.9, h)
            rc = _hue(rng, 0.6, 1.0, h + rng.choice((0.5, 0.33, -0.33, 0.15)))
            fc = _hue(rng, 0.2, 0.7, h + rng.uniform(0.3, 0.7))
            light["sky_amb"] = tuple(np.array(light["sky_amb"]) * _hue(rng, 0.1, 0.4) * 1.3)
        else:
            kc, fc, rc = _warm(rng), _warm(rng, 0.1), _warm(rng, 0.2)
        k = rng.uniform(0.75, 1.1)
        L.append({"type": "dir", "dir": tuple(around(20, 70, 15, 60)), "col": tuple(kc * k), "role": "key"})
        L.append({"type": "dir", "dir": tuple(_unit(around(-80, -30, 0, 30, rand_p=0.0))),
                  "col": tuple(fc * k * rng.uniform(0.15, 0.5)), "role": "fill"})
        L.append({"type": "dir", "dir": tuple(around(-50, 50, 10, 50, back=True)), "col": tuple(rc * rng.uniform(0.4, 1.4)),
                  "role": "rim"})
        if rng.random() < 0.4:
            light["rim_pow"] = rng.uniform(2.0, 5.0)
            light["rim_col"] = tuple(rc * rng.uniform(0.15, 0.5))
        if rng.random() < (0.5 if style == "three_point" else 0.35):
            _shadow_dir(rng, light, 0, pts, hard=rng.random() < 0.5)
        _spec(rng, light)
        _ao(rng, light, scale)
    elif style == "hard_shadow":
        light["model"] = rng.choices(["lambert", "half_lambert", "cel"], [0.45, 0.25, 0.3])[0]
        L.append({"type": "dir", "dir": tuple(around(10, 110, 20, 75, rand_p=0.35)),
                  "col": tuple(_warm(rng, 0.2) * rng.uniform(0.85, 1.25)), "role": "sun"})
        amb = rng.uniform(0.2, 0.4)
        sky = _warm(rng, 0.25) * np.array([0.9, 0.97, 1.1])
        light["sky_amb"], light["gnd_amb"] = tuple(amb * sky), tuple(amb * sky * rng.uniform(0.4, 0.8))
        _shadow_dir(rng, light, 0, pts, hard=True)
        _spec(rng, light, 0.4)
        _ao(rng, light, scale, 0.6)
    elif style == "cel":
        light["model"] = "cel"
        light["bands"] = rng.choices([2, 3], [0.65, 0.35])[0]
        light["band_soft"] = rng.uniform(0.004, 0.03)
        light["band_floor"] = rng.uniform(0.15, 0.55)
        L.append({"type": "dir", "dir": tuple(around(20, 90, 15, 65, rand_p=0.3)),
                  "col": tuple(_warm(rng, 0.15) * rng.uniform(0.8, 1.05)), "role": "key"})
        amb = rng.uniform(0.2, 0.45)
        light["sky_amb"] = light["gnd_amb"] = tuple(amb * (_hue(rng, 0.05, 0.35) if rng.random() < 0.5 else _warm(rng)))
        light["rim_pow"] = 1.0
        light["rim_hard"] = rng.uniform(0.55, 0.8)
        light["rim_col"] = tuple((_hue(rng, 0.0, 0.5)) * rng.uniform(0.15, 0.5))
        if rng.random() < 0.6:
            _shadow_dir(rng, light, 0, pts, hard=True)
        _spec(rng, light, 0.5, toon=True)
        _ao(rng, light, scale, 0.3)
    elif style == "night":
        amb = rng.uniform(0.04, 0.12)
        moon = np.array([0.6, 0.75, 1.15])
        light["sky_amb"], light["gnd_amb"] = tuple(amb * moon), tuple(amb * moon * 0.5)
        d = scale * rng.uniform(0.8, 2.0)
        pdir = _unit(around(0, 90, -10, 60, rand_p=0.15))  # mostly from the camera side: the character is seen
        pos = centre + pdir * d
        col = _hue(rng, 0.2, 0.8) * rng.uniform(1.8, 3.0)
        SVP, cos_c = spot_shadow(pos, centre, pts)
        spot = rng.random() < 0.6
        L.append({"type": "point", "pos": tuple(pos), "col": tuple(col), "range": d * rng.uniform(0.9, 1.5),
                  "axis": tuple(_unit(centre - pos)), "spot_cos": cos_c if spot else None, "role": "spot" if spot else "point"})
        light["shadow"] = {"light": 0, "SVP": SVP, "bias": 4e-4, "normal_offset": 0.01, "soft": rng.uniform(1.0, 2.5),
                           "dark": rng.uniform(0.85, 1.0), "kind": "spot"}
        if rng.random() < 0.4:  # faint moonlight rim
            L.append({"type": "dir", "dir": tuple(around(-60, 60, 20, 60, back=True)),
                      "col": tuple(moon * rng.uniform(0.1, 0.35)), "role": "moon"})
        light["unlit_gain"] = rng.uniform(0.12, 0.5)
        _spec(rng, light, 0.6)
        _ao(rng, light, scale, 0.5)
    elif style == "backlit":
        light["model"] = rng.choice(["lambert", "half_lambert"])
        L.append({"type": "dir", "dir": tuple(around(-45, 45, 5, 40, rand_p=0.0, back=True)),
                  "col": tuple(_warm(rng, 0.3) * rng.uniform(1.2, 2.0)), "role": "back"})
        if rng.random() < 0.7:
            L.append({"type": "dir", "dir": tuple(around(-40, 40, 0, 20, rand_p=0.0)),
                      "col": tuple(_warm(rng) * rng.uniform(0.05, 0.25)), "role": "fill"})
        amb = rng.uniform(0.05, 0.18)
        light["sky_amb"], light["gnd_amb"] = (amb,) * 3, (amb * 0.6,) * 3
        light["rim_pow"] = rng.uniform(1.5, 3.5)
        light["rim_col"] = tuple(_warm(rng, 0.3) * rng.uniform(0.5, 1.1))
        light["unlit_gain"] = rng.uniform(1.0, 1.4)
        if rng.random() < 0.5:
            _shadow_dir(rng, light, 0, pts, hard=False)
        _ao(rng, light, scale, 0.4)
    elif style == "soft_ao":
        light["model"] = rng.choice(["lambert", "half_lambert"])
        amb = rng.uniform(0.5, 0.8)
        light["sky_amb"], light["gnd_amb"] = tuple(amb * _warm(rng, 0.08)), tuple(amb * rng.uniform(0.6, 0.85) * _warm(rng, 0.08))
        L.append({"type": "dir", "dir": tuple(around(0, 80, 30, 80, rand_p=0.4)),
                  "col": tuple(_warm(rng) * rng.uniform(0.2, 0.5)), "role": "key"})
        if rng.random() < 0.3:
            _shadow_dir(rng, light, 0, pts, hard=False)
        _spec(rng, light, 0.3)
        _ao(rng, light, scale, strong=True)
    else:
        raise ValueError(style)
    return light, summarise(style, light)


def summarise(style, light):
    r3 = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
    s = {"style": style, "model": light.get("model"),
         "lights": [{"role": l.get("role"), "type": l["type"], "col": r3(l["col"]),
                     **({"dir": r3(l["dir"])} if l["type"] == "dir" else {"pos": r3(l["pos"]),
                                                                           "spot": l.get("spot_cos") is not None})}
                    for l in light.get("lights", [])],
         "amb": r3(light.get("sky_amb", (0, 0, 0)))}
    if light.get("model") == "cel":
        s["bands"] = light.get("bands", 2)
    if light.get("shadow"):
        s["shadow"] = light["shadow"]["kind"] + ("_soft" if light["shadow"]["soft"] > 1.2 else "")
    if light.get("spec"):
        s["spec"] = [light["spec"], light["shin"], light.get("spec_toon", 0)]
    if light.get("rim_pow"):
        s["rim"] = "hard" if light.get("rim_hard") else "soft"
    if light.get("ao"):
        s["ao"] = [light["ao"]["radius"], light["ao"]["strength"]]
    if light.get("unlit_gain", 1.0) != 1.0:
        s["unlit_gain"] = round(light["unlit_gain"], 3)
    return s


# ---------------------------------------------------------------------- A/B sheets

def sheet(a):
    """Per style: lit RGB | flat twin RGB | depth, `--per` rows per style, from an A/B pair of datasets."""
    import json
    import os
    import random

    import cv2

    from ..sample_io import read_invdepth, read_rgb
    from .studio import colour_depth
    recs = [json.loads(l) for l in open(os.path.join(a.lit, "meta.jsonl"))]
    rng = random.Random(a.seed)
    tw, th = 400, 225
    rows = []
    for sty in STYLE_W:
        c = [r for r in recs if r.get("light_style") == sty and os.path.exists(os.path.join(a.lit, r["id"] + "_mask.png"))]
        for r in rng.sample(c, min(a.per, len(c))):
            s = os.path.join(a.lit, r["id"])
            f = os.path.join(a.flat, r["id"])
            inv = read_invdepth(s)
            val = cv2.imread(s + "_valid.png", 0) > 0
            tiles = [read_rgb(s), read_rgb(f) if a.flat else np.zeros_like(read_rgb(s)), colour_depth(inv, val)]
            tiles = [cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA) for t in tiles]
            li = r.get("light", {})
            lab = " ".join(str(x) for x in (sty, li.get("model") or li.get("shading", ""), li.get("shadow", ""),
                                            "ao" if li.get("ao") else "", "spec" if li.get("spec") else "",
                                            li.get("rim", ""), r["backdrop"]) if x)
            lk = ",".join(k for k in r.get("looks", {}) if k != "seed")
            for t, txt in ((tiles[0], lab), (tiles[1], "flat twin"), (tiles[2], "looks: " + (lk or "-"))):
                cv2.putText(t, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(t, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            rows.append(np.concatenate(tiles, 1))
    half = (len(rows) + 1) // 2
    pad = np.zeros_like(rows[0])
    left, right = rows[:half], rows[half:] + [pad] * (half - len(rows[half:]))
    grid = np.concatenate([np.concatenate(left, 0), np.full((half * th, 8, 3), 255, np.uint8),
                           np.concatenate(right, 0)], 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_img)), exist_ok=True)
    cv2.imwrite(a.out_img, grid[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("sheet", a.out_img, grid.shape)


def main():
    import argparse
    import os
    ap = argparse.ArgumentParser(description="lighting A/B sheet")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("out_img")
    s.add_argument("--lit", default=os.path.expanduser("~/.cache/refrakt/datasets/synth-studio-lit-ab"))
    s.add_argument("--flat", default=os.path.expanduser("~/.cache/refrakt/datasets/synth-studio-flat-ab"))
    s.add_argument("--per", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sheet(a)


if __name__ == "__main__":
    main()

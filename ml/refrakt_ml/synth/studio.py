# SPDX-License-Identifier: MIT-0
"""Synthetic studio: scene generator + dataset writer.

    PY=~/.cache/refrakt/synth-venv/bin/python; cd ml
    $PY -m refrakt_ml.synth.studio fetch                      # CC0 Poly Haven HDRIs + textures (runtime only)
    $PY -m refrakt_ml.synth.studio gen --frames 5000          # -> ~/.cache/refrakt/datasets/synth-studio
    $PY -m refrakt_ml.synth.studio bench --w 1920 --h 1080    # frames/s (render+readback, and end to end)
    $PY -m refrakt_ml.synth.studio sheet OUT.jpg              # 12 frames: RGB | depth | mask
    $PY -m refrakt_ml.synth.studio qc                         # dataset QC summary -> qc.json

Scenes: one model orbited about its centre (azimuth 0-360, elevation -20..+45, roll 0; close = head and
shoulders, medium = waist up, full = whole body; the framed part fills 0.5-0.95 of the frame height, centred;
horizontal FOV 30-90), or 2-5 models packed close (overlapping in view, no interpenetration). Backdrops: void
plate (solid / gradient / pattern / photo texture, slightly behind the characters, covering the whole frame,
no floor), simple room (floor, walls, ceiling with CC0 textures), or a CC0 HDRI sky dome far away over a textured
ground. Lighting, shading (toon / lambert / half-lambert / unlit), outlines and post (exposure, glow, grain) vary
per frame; post touches RGB only. `--lighting lit` adds lighting styles (lighting.py: three-point, coloured, hard
shadow maps, cel ramps, night spot, backlit, soft AO; specular and SSAO) and post looks (looks.py: grade, split tone,
bloom, chromatic aberration, blur / sharpen, vignette, grain, JPEG); `--lighting pair` renders the same frames both
ways (flat -> --out-flat, lit -> --out) for the lighting A/B.

Labels are the rendered geometry itself: inverse depth = 1 / view z (0 = nothing drawn), `<id>_valid.png`,
`<id>_mask.png` (0 = backdrop, 1..n = character instance), optional `<id>_normal.png` (view space, n * 0.5 + 0.5).
Default storage is compact, at training resolution 1024x576 (~0.3 MB/frame): `<id>.jpg` (q95) and
`<id>_invdepth.npz` (float32 'inv', deflate; float16 terraced smooth interiors); `--format full` writes `<id>.png` +
float32 `<id>_invdepth.npy`. The loaders read both (refrakt_ml/sample_io.py).
Split: model-disjoint, item-level, shared with gmod-anime (hero-test items + GMod split_plan test items);
~15 % hash split for imported models. `online` renders into a shared-memory ring instead of disk (ring.py).
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import OrderedDict

import numpy as np

from . import assets, contrast, lighting as lstyle, looks
from ..sample_io import has_invdepth, has_rgb, read_invdepth, read_rgb
from .gl import Renderer, box, look_at, perspective, quad, solid_mesh, uv_sphere
from .gl import load_gltf as _load_gltf_trimesh
from .glb import load_glb


def load_gltf(path, pose=None):
    """Fast direct GLB reader; trimesh for .gltf with external buffers. pose=i: posed model (skinned to pose i,
    -> parts, points, pose info)."""
    if pose is not None:
        return load_glb(path, pose=pose)
    return load_glb(path) if not path.lower().endswith(".gltf") else _load_gltf_trimesh(path)


def mesh_key(entry):
    return entry.get("_key", entry["id"])


def with_pose(entry, rng):
    """Entry copy bound to one pose of a posed model (uniform over the converter's poses), else as is."""
    n = int(entry.get("poses") or 0)
    if n <= 0:
        return entry
    i = rng.randrange(n)
    return dict(entry, _pose=i, _key=f"{entry['id']}#{i}")

OUT = os.path.expanduser("~/.cache/refrakt/datasets/synth-studio")
FRAMING = {"close": 0.70, "medium": 0.45, "full": 0.0}  # framed part = points above this height fraction


# ---------------------------------------------------------------------- math helpers

def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], np.float64)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], np.float64)


def trans(t):
    m = np.eye(4)
    m[:3, 3] = t
    return m


def scale(s):
    m = np.eye(4)
    m[0, 0] = m[1, 1] = m[2, 2] = s
    return m


def xform(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def project(V, P, p):
    h = np.concatenate([p, np.ones((len(p), 1))], 1) @ (P.astype(np.float64) @ V.astype(np.float64)).T
    w = h[:, 3:4]
    return h[:, :3] / np.where(np.abs(w) < 1e-9, 1e-9, w), w[:, 0]


# ---------------------------------------------------------------------- model cache

class ModelCache:
    def __init__(self, r, budget_mb=1400, flat=False):
        self.r, self.budget, self.flat = r, budget_mb * 2 ** 20, flat
        self.m = OrderedDict()
        self.pinned = set()  # models of the scene being built: never evicted while it loads

    def get(self, entry):
        k = mesh_key(entry)
        if k in self.m:
            self.m.move_to_end(k)
            return self.m[k]
        path = entry.get("flat_glb") if self.flat and entry.get("flat_glb") else entry["glb"]
        return self.put(entry, *load_gltf(path, entry.get("_pose")))

    def put(self, entry, parts, pts, pose=None):
        """Upload an already parsed model (parsed in a background process). pose: posed-model info."""
        k = mesh_key(entry)
        if k in self.m:
            self.m.move_to_end(k)
            return self.m[k]
        mesh = self.r.mesh(parts, pts, name=k)
        mesh.entry = entry
        mesh.pose = pose
        self.m[k] = mesh
        self._evict(k)
        return mesh

    def _evict(self, k):
        while sum(x.vram for x in self.m.values()) > self.budget:
            old_k = next((k_ for k_ in self.m if k_ not in self.pinned and k_ != k), None)
            if old_k is None:
                break
            self.r.release_mesh(self.m.pop(old_k))

    def resident(self, split):
        return [m for m in self.m.values() if m.entry.get("split") == split]


# ---------------------------------------------------------------------- scene generation

def model_scale(m, h):
    """Scale so the character's standing height is h: posed models use the rest-pose height (a sitting pose is
    not stretched to full height), static ones their bounding box."""
    pose = getattr(m, "pose", None)
    rest = (pose or {}).get("rest_height")
    return h / max(1e-6, float(rest if rest else m.hi[1] - m.lo[1]))


def prop_capsule(pr):
    """A seat box as a capsule (long horizontal axis, radius = smaller half extent) for group packing."""
    cx, cy, cz = pr["center"]
    hx, hy, hz = pr["half"]
    top = cy + hy
    c = np.array([cx, top / 2, cz], np.float64)
    if hx >= hz:
        r = min(top / 2, hz)
        ax = np.array([math.cos(pr["yaw"]), 0.0, -math.sin(pr["yaw"])]) * max(0.0, hx - r)
    else:
        r = min(top / 2, hx)
        ax = np.array([math.sin(pr["yaw"]), 0.0, math.cos(pr["yaw"])]) * max(0.0, hz - r)
    return np.concatenate([c - ax, c + ax, [r]])


def world_capsules(m, M, s):
    """Posed bone capsules (+ seat) of a placed posed model, (K, 7) = A, B, radius; None for static models."""
    pose = getattr(m, "pose", None)
    if not pose or not len(pose.get("capsules", [])):
        return None
    caps = np.array(pose["capsules"], np.float64)
    if pose.get("prop"):
        caps = np.concatenate([caps, prop_capsule(pose["prop"])[None]], 0)
    out = caps.copy()
    out[:, 0:3] = xform(M, caps[:, 0:3])
    out[:, 3:6] = xform(M, caps[:, 3:6])
    out[:, 6] = caps[:, 6] * s
    return out


def capsule_gap(a, b, n=8):
    """Smallest surface gap between two capsule sets (K, 7): segment distance minus radii (sampled)."""
    t = np.linspace(0, 1, n)[None, :, None]
    pa = a[:, None, 0:3] + t * (a[:, None, 3:6] - a[:, None, 0:3])  # (Ka, n, 3)
    b0, ab = b[:, 0:3], b[:, 3:6] - b[:, 0:3]
    p = pa.reshape(-1, 3)[:, None, :]  # (Ka*n, 1, 3)
    tt = np.clip(np.einsum("pkj,kj->pk", p - b0[None], ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    d = np.linalg.norm(p - (b0[None] + tt[..., None] * ab[None]), axis=2).reshape(len(a), n, len(b)).min(1)
    return float((d - a[:, 6:7] - b[None, :, 6]).min())


def place_group(rng, meshes, heights):
    """Pack 1-5 characters close together: random yaw, positions in a small disc, kept apart. Posed models: the
    posed bone capsules (and seat boxes) must not overlap; each new character slides in from outside towards a
    placed one until its capsules touch (+0-4 % of its height). Static models: footprints."""
    out = []
    n = len(meshes)
    for i, (m, h) in enumerate(zip(meshes, heights)):
        s = model_scale(m, h)
        foot = 0.5 * s * max(float(m.hi[0] - m.lo[0]), float(m.hi[2] - m.lo[2]))
        foot = min(foot, 0.45 * h)  # wide capes/wings: allow some overlap in view, not in space
        yaw = 0.0 if n == 1 else math.radians(rng.uniform(-60, 60))
        if i > 0 and getattr(m, "pose", None) and all(o["caps"] is not None for o in out):
            got = slide_in(rng, m, s, yaw, foot, h, out)
            if got is not None:
                out.append(got)
                continue
        for _ in range(200):
            if i == 0 or n == 1:
                x = z = 0.0
            else:  # next to a random placed character: touching distance x 0.85-1.15 -> tight, overlapping views
                o = rng.choice(out)
                ang = rng.uniform(0, 2 * math.pi)
                r_ = (foot + o["foot"]) * rng.uniform(0.85, 1.15)
                x, z = o["x"] + r_ * math.cos(ang), o["z"] + r_ * math.sin(ang) * 0.8
            if all(math.hypot(x - o["x"], z - o["z"]) >= 0.8 * (foot + o["foot"]) for o in out):
                break
        M = trans((x, 0, z)) @ rot_y(yaw) @ scale(s)
        out.append({"mesh": m, "M": M, "x": x, "z": z, "foot": foot, "h": h, "yaw": math.degrees(yaw),
                    "caps": world_capsules(m, M, s)})
    return out


def slide_in(rng, m, s, yaw, foot, h, out):
    """Move a posed character from outside towards a placed one until the capsules touch; keep the last free
    spot plus a small random gap. -> placement dict or None."""
    for _ in range(12):
        o = rng.choice(out)
        ang = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(ang), 0.8 * math.sin(ang)])
        d /= np.linalg.norm(d)
        r_, step, last = 3.0 * (foot + o["foot"]) + 0.5, 0.02 * h, None
        hit = False
        while r_ > 0:
            x, z = o["x"] + r_ * d[0], o["z"] + r_ * d[1]
            wc = world_capsules(m, trans((x, 0, z)) @ rot_y(yaw) @ scale(s), s)
            if min(capsule_gap(wc, q["caps"]) for q in out) < 0:
                hit = True
                break
            last = (x, z)
            r_ -= step
        if hit and last is not None:
            extra = rng.uniform(0.0, 0.04) * h  # touching distance, never inside
            x, z = last[0] + extra * d[0], last[1] + extra * d[1]
            M = trans((x, 0, z)) @ rot_y(yaw) @ scale(s)
            return {"mesh": m, "M": M, "x": x, "z": z, "foot": foot, "h": h, "yaw": math.degrees(yaw),
                    "caps": world_capsules(m, M, s)}
    return None


def frame_camera(rng, chars, framing, focus, f_target, hfov, aspect, az, el):
    """Orbit camera about the framed part's centre; distance and aim so the part spans f_target of the frame
    height (and at most 0.95 of the width), centred. -> eye, target, V, P(fovy), stats."""
    pts = []
    for c in (chars if focus is None else [chars[focus]]):
        m = c["mesh"]
        yf = (m.points[:, 1] - m.lo[1]) / max(1e-6, float(m.hi[1] - m.lo[1]))
        pts.append(xform(c["M"], m.points[yf >= FRAMING[framing]].astype(np.float64)))
    pts = np.concatenate(pts, 0)
    fovy = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) / aspect))
    ty, tx = math.tan(math.radians(fovy) / 2), math.tan(math.radians(hfov) / 2)
    u = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    target = (pts.min(0) + pts.max(0)) / 2
    ext = float(np.ptp(pts[:, 1])) if framing != "full" else float(np.ptp(pts, 0).max())
    d = max(0.3, ext / (2 * f_target * ty) + 0.5 * float(np.ptp(pts, 0).max()))
    P = None
    for _ in range(6):
        eye = target + u * d
        V = look_at(eye, target)
        P = perspective(fovy, aspect, 0.05, 1000.0)
        ndc, w = project(V, P, pts)
        if (w <= 0.05).any():
            d *= 1.5
            continue
        ey, ex = float(np.ptp(ndc[:, 1])), float(np.ptp(ndc[:, 0]))
        cy, cx = float(ndc[:, 1].max() + ndc[:, 1].min()) / 2, float(ndc[:, 0].max() + ndc[:, 0].min()) / 2
        ratio = max(ey / (2 * f_target), ex / 1.9)
        Vi = np.linalg.inv(V.astype(np.float64))
        right, up = Vi[:3, 0], Vi[:3, 1]
        dist = float(np.linalg.norm(eye - target))
        target = target + up * cy * dist * ty + right * cx * dist * tx
        d *= ratio
    eye = target + u * d
    V = look_at(eye, target)
    allp = np.concatenate([xform(c["M"], c["mesh"].points.astype(np.float64)) for c in chars], 0)
    zc = -(allp @ V[:3, :3].T.astype(np.float64) + V[:3, 3])[:, 2]
    ndc, _ = project(V, P, pts)
    part_h = float(np.ptp(ndc[:, 1])) / 2
    return eye, target, V, fovy, {"zmin": float(zc.min()), "zmax": float(zc.max()), "part_h": part_h,
                                  "pts_all": allp}


def char_heights(rng, n):
    base = rng.uniform(1.45, 1.8)
    return [base * rng.uniform(0.92, 1.08) if n > 1 else base for _ in range(n)]


class Studio:
    def __init__(self, w, h, seed=0, flat=False, budget_mb=600, normals=False, lighting="flat"):
        """lighting: flat (old single light) | lit (lighting.py styles) | pair (both RGBs of the same frame:
        out["rgb"] lit, out["rgb_flat"] flat). Styles draw from their own rng: the scene stream is unchanged."""
        self.r = Renderer(w, h)
        self.lighting_mode = lighting
        self.style_rng = random.Random(seed * 7919 + 17)
        self.normals = normals
        self.w, self.h = w, h
        self.rng = random.Random(seed)
        self.cache = ModelCache(self.r, budget_mb, flat)
        self.hdris, self.texs = assets.list_assets()
        self.unit_quad = None
        self._sphere = solid_mesh(self.r, uv_sphere(1.0), None, "sphere")
        self._quad = solid_mesh(self.r, quad(1.0, 1.0), None, "quad")
        self._box = solid_mesh(self.r, box(), None, "box", double=False)
        self._tex_keys = OrderedDict()

    def tex(self, path):
        """Backdrop textures stay resident (100 CC0 images, ~1 GB with mipmaps at <= 1024 / 2048 px)."""
        if path not in self._tex_keys:
            self._tex_keys[path] = self.r.texture(assets.load_rgb(path, 2048 if "/hdri/" in path else 1024))
        return self._tex_keys[path]

    def _obj(self, mesh, M, tex, uv_scale=(1, 1), lit=1, double=True):
        # backdrop objects share the unit quad/sphere meshes and swap the texture per object
        return {"mesh": _Retex(mesh, tex), "M": M, "iid": 0, "lit": lit, "uv_scale": uv_scale, "double": double}

    def preload(self):
        for p in self.hdris + self.texs:
            self.tex(p)

    # -------------------------------------------------------------- backdrops
    def backdrop(self, kind, V, eye, target, st, fovy, hfov, avoid=None):
        """avoid: Lab colours of the characters (void plates keep away from them: no white-on-white)."""
        rng = self.rng
        objs, info = [], {"backdrop": kind}
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        if kind == "void":
            gap = rng.uniform(0.1, 1.2) * (1.0 if rng.random() < 0.7 else 2.5)
            zb = st["zmax"] + gap
            tilt_x, tilt_y = math.radians(rng.uniform(-20, 20)), math.radians(rng.uniform(-25, 25))
            Vi = np.linalg.inv(V.astype(np.float64))
            # plate frame: camera-aligned, then tilted; pushed back until every character point is in front
            R = Vi.copy()
            R[:3, 3] = 0
            R = R @ rot_y(tilt_y) @ rot_x(tilt_x)
            n = R[:3, 2]  # plate normal (faces the camera side)
            p0 = eye + fwd * zb
            s = (st["pts_all"] - p0) @ n
            need = gap * 0.5
            if s.min() < need:
                p0 = p0 - n * (need - s.min())
            dist = float(np.linalg.norm(p0 - eye))
            size = 8 * dist * max(math.tan(math.radians(hfov) / 2), 0.3) + 4
            M = trans(p0) @ R @ scale(size)
            if self.texs and rng.random() < (0.2 if avoid is None or not len(avoid) else 0.1):
                path = rng.choice(self.texs)
                rep = size / rng.uniform(1.0, 4.0)
                objs.append(self._obj(self._quad, M, self.tex(path), (rep, rep)))
                info["plate"] = "texture:" + os.path.basename(path)
            else:
                img, pk = assets.plate_image(rng, 256, avoid=avoid)
                t = self.r.texture(img)
                rep = 1.0 if pk in ("solid", "gradient", "radial") else size / rng.uniform(1.5, 5.0)
                objs.append(self._obj(self._quad, M, t, (rep, rep), lit=int(rng.random() < 0.4)))
                objs[-1]["_release"] = t
                info["plate"] = pk
            info["plate_gap"] = round(gap, 3)
            info["plate_tilt"] = [round(math.degrees(tilt_x), 1), round(math.degrees(tilt_y), 1)]
        elif kind == "room":
            half = max(3.0, float(np.abs(eye[[0, 2]]).max()) + rng.uniform(0.8, 4.0), float(np.abs(st["pts_all"][:, [0, 2]]).max()) + 1.0)
            hx, hz = half * rng.uniform(1.0, 1.6), half * rng.uniform(1.0, 1.6)
            ht = max(eye[1] + 0.8, rng.uniform(2.8, 6.0), float(st["pts_all"][:, 1].max()) + 0.5)
            ox, oz = rng.uniform(-0.3, 0.3) * hx, rng.uniform(-0.3, 0.3) * hz
            pick = (lambda: self.tex(rng.choice(self.texs))) if self.texs else (lambda: self.r.texture(assets.plate_image(rng)[0]))
            floor, wall, ceil = pick(), pick(), pick()
            rep = 1 / rng.uniform(0.8, 2.5)
            # floor (y = 0), ceiling, 4 walls; quads face +Z in their own frame
            W, D = 2 * hx + 2 * abs(ox), 2 * hz + 2 * abs(oz)
            objs.append(self._obj(self._quad, trans((ox, 0, oz)) @ rot_x(-math.pi / 2) @ np.diag([W, D, 1, 1]), floor, (W * rep, W * rep)))
            objs.append(self._obj(self._quad, trans((ox, ht, oz)) @ rot_x(math.pi / 2) @ np.diag([W, D, 1, 1]), ceil, (W * rep, W * rep)))
            for ang, (px, pz), wd in ((0, (ox, oz - D / 2), W), (math.pi, (ox, oz + D / 2), W),
                                      (math.pi / 2, (ox - W / 2, oz), D), (-math.pi / 2, (ox + W / 2, oz), D)):
                objs.append(self._obj(self._quad, trans((px, ht / 2, pz)) @ rot_y(ang) @ np.diag([wd, ht, 1, 1]),
                                      wall, (wd * rep, wd * rep)))
            info["room"] = [round(W, 2), round(D, 2), round(ht, 2)]
        else:  # hdri dome + textured ground
            R = self.rng.uniform(40, 150)
            path = rng.choice(self.hdris)
            yaw = rng.uniform(0, 2 * math.pi)
            objs.append(self._obj(self._sphere, rot_y(yaw) @ scale(R), self.tex(path), lit=0))
            if self.texs:
                g = self.tex(rng.choice(self.texs))
                rep = 2 * R / rng.uniform(1.0, 3.0)
            else:
                g, rep = self.r.texture(assets.plate_image(rng)[0]), 1
            objs.append(self._obj(self._quad, rot_x(-math.pi / 2) @ np.diag([2.2 * R, 2.2 * R, 1, 1]), g, (rep, rep)))
            info["hdri"] = os.path.basename(path)
            info["dome_r"] = round(R, 1)
        return objs, info

    # -------------------------------------------------------------- seats under sitting poses
    def props(self, chars):
        """Box seats (scene geometry, instance 0: never in the character mask) from the posed models' meta."""
        objs, corners = [], []
        rng = self.rng
        for c in chars:
            pr = (getattr(c["mesh"], "pose", None) or {}).get("prop")
            if not pr:
                continue
            cx, cy, cz = pr["center"]
            hx, hy, hz = pr["half"]
            top = cy + hy
            if top <= 0.02:
                continue
            L = c["M"] @ trans((cx, top / 2, cz)) @ rot_y(pr["yaw"]) @ np.diag([2 * hx, top, 2 * hz, 1.0])
            tex = self.tex(rng.choice(self.texs)) if self.texs else self.r.texture(assets.plate_image(rng)[0])
            objs.append(self._obj(self._box, L, tex, (1.0, 1.0), double=False))
            objs[-1]["cast"] = True  # seats cast shadows in styled lighting
            u = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
            corners.append(xform(L, u))
        return objs, (np.concatenate(corners, 0) if corners else None)

    # -------------------------------------------------------------- one frame
    def lighting(self):
        rng = self.rng
        az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(10, 70))
        L = (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))
        temp = rng.uniform(-1, 1)
        lc = np.array([1 + 0.12 * temp, 1.0, 1 - 0.15 * temp]) * rng.uniform(0.85, 1.25)
        amb = np.array([1 - 0.1 * temp, 1.0, 1 + 0.1 * temp]) * rng.uniform(0.25, 0.6)
        shading = rng.choices([0, 1, 2, 3], [0.2, 0.45, 0.15, 0.2])[0]
        shadow = amb + lc * rng.uniform(0.25, 0.55)
        return {"shading": shading, "L": L, "light_col": tuple(lc), "amb_col": tuple(amb),
                "shadow_col": tuple(np.clip(shadow, 0, 1.2)), "toon_edge": rng.uniform(-0.15, 0.25),
                "toon_soft": rng.uniform(0.01, 0.08), "rim": rng.uniform(0.0, 0.5) if rng.random() < 0.4 else 0.0}

    def scene(self, entries):
        """entries: models of this scene (first = focus). -> render dict + meta, or None if rejected."""
        rng = self.rng
        self.cache.pinned = {mesh_key(e) for e in entries}
        meshes = [self.cache.get(e) for e in entries]
        self.cache.pinned = set()
        n = len(meshes)
        chars = place_group(rng, meshes, char_heights(rng, n))
        if n == 1:
            framing = rng.choices(["close", "medium", "full"], [0.35, 0.35, 0.30])[0]
            focus = None
        else:
            framing = rng.choices(["close", "medium", "full"], [0.15, 0.45, 0.40])[0]
            focus = rng.randrange(n) if framing == "close" else None
        kind = rng.choices(["void", "room", "hdri"], [0.45, 0.30, 0.25 if self.hdris else 0.0])[0]
        for _ in range(20):
            hfov = rng.uniform(30, 90)
            az = rng.uniform(0, 2 * math.pi)
            el = math.radians(rng.uniform(-20, 45))
            f = rng.uniform(0.5, 0.95)
            eye, target, V, fovy, st = frame_camera(rng, chars, framing, focus, f, hfov, self.w / self.h, az, el)
            if st["zmin"] < 0.12:
                continue  # camera inside / grazing another character
            if kind != "void" and eye[1] < 0.15:
                continue  # under the floor
            break
        else:
            return None
        props, corners = self.props(chars)
        if corners is not None:
            st["pts_all"] = np.concatenate([st["pts_all"], corners], 0)  # the void plate stays behind the seats
        near = max(0.02, 0.5 * st["zmin"])
        far = 400.0 if kind == "hdri" else 200.0
        P = perspective(fovy, self.w / self.h, near, far)
        dom = [m.dom_lab for m in meshes if getattr(m, "dom_lab", None) is not None]
        avoid = np.concatenate(dom, 0) if dom else None
        bg, binfo = self.backdrop(kind, V, eye, target, st, fovy, hfov, avoid=avoid)
        bg = bg + props
        light = self.lighting()
        outline = rng.random() < 0.55
        ow = rng.uniform(0.8, 2.5) * self.h / 1080 if outline else 0.0
        oc = tuple(np.array([rng.uniform(0.1, 0.4)] * 3) * np.array([1, rng.uniform(.8, 1), rng.uniform(.8, 1)]))
        objs = list(bg)
        for i, c in enumerate(chars):
            objs.append({"mesh": c["mesh"], "M": c["M"], "iid": i + 1, "outline": ow, "outline_col": oc, "lit": 1})
        lmeta = {"light_style": "flat"}
        if self.lighting_mode == "flat":
            out = self.r.render(objs, V, P, light, normals=self.normals)
        else:
            light2, summ = lstyle.style_light(self.style_rng, eye, target, st["pts_all"], light,
                                              scale=float(np.mean([c["h"] for c in chars])))
            lobjs = objs
            if light2.get("mode") == 1 and light2.get("shadow") and summ["style"] != "backlit":
                # unlit plates catch the contact shadows (backlit keeps its bright backdrop)
                lobjs = [dict(o, lit=1) if o.get("lit") == 0 and kind == "void" and self.style_rng.random() < 0.7
                         else o for o in objs]
            out = self.r.render(lobjs, V, P, light2, normals=self.normals)
            if self.lighting_mode == "pair":
                out["rgb_flat"] = self.r.render(objs, V, P, light, labels=False)["rgb"]
            lmeta = {"light_style": summ["style"], "light": summ}
        for o in bg:
            if "_release" in o:
                o["_release"].release()
        meta = {
            "n_chars": n, "framing": framing, "focus": focus, "fov": round(fovy, 2), "hfov": round(hfov, 2),
            "near": round(near, 4), "far": far, "char_h": round(st["part_h"], 3),
            "views": [{"model": c["mesh"].entry["id"], "azimuth": round(math.degrees(az) - c["yaw"], 1) % 360,
                       "elevation": round(math.degrees(el), 1), "yaw": round(c["yaw"], 1), "height_m": round(c["h"], 3),
                       **pose_tags(c["mesh"])}
                      for c in chars],
            "pose": pose_tags(chars[0]["mesh"])["pose"],
            "pose_clip": pose_tags(chars[0]["mesh"]).get("pose_clip"),
            "props": len(props),
            "camera": {"eye": [round(float(x), 4) for x in eye], "target": [round(float(x), 4) for x in target]},
            "shading": ["unlit", "toon", "lambert", "half_lambert"][light["shading"]], "outline_px": round(ow, 2),
            **binfo, **lmeta,
        }
        return out, meta


def pose_tags(m):
    """Pose tags of a placed mesh: pose = cmu | procedural | rest (posed models) or static (older GLBs)."""
    p = getattr(m, "pose", None)
    if not p:
        return {"pose": "static"}
    t = {"pose": p.get("kind", "rest"), "pose_index": p.get("index")}
    if p.get("clip"):
        t.update({"pose_clip": p["clip"], "pose_frame": p.get("frame"), "pose_category": p.get("category"),
                  "cross_arm": p.get("cross_arm"), "cross_leg": p.get("cross_leg")})
    if p.get("prop"):
        t["prop"] = "box"
    return t


class _Retex:
    """A shared backdrop mesh drawn with another texture."""

    def __init__(self, mesh, tex):
        self.parts = [_PartView(p, tex) for p in mesh.parts]


class _PartView:
    def __init__(self, p, tex):
        self._p, self.tex = p, tex

    def __getattr__(self, k):
        return getattr(self._p, k)


# ---------------------------------------------------------------------- post (RGB only)

def post_params(rng):
    """Random post for domain variety (decided in the main process, applied in the writer)."""
    info = {}
    if rng.random() < 0.7:
        info["exposure"] = round(rng.uniform(0.8, 1.25), 3)
    if rng.random() < 0.35:
        info["glow"] = [round(rng.uniform(0.6, 0.85), 2), round(rng.uniform(0.2, 0.6), 2), round(rng.uniform(0.006, 0.02), 4)]
    if rng.random() < 0.5:
        info["grain"] = round(rng.uniform(0.005, 0.03), 4)
    info["seed"] = rng.randrange(1 << 30)
    return info


def apply_post(info, rgb):
    import cv2
    if not any(k in info for k in ("exposure", "glow", "grain")):
        return rgb
    x = rgb.astype(np.float32) * (info.get("exposure", 1.0) / 255)
    if "glow" in info:
        thr, k, sig = info["glow"]
        hh, ww = x.shape[:2]
        sm = cv2.resize(np.clip(x - thr, 0, None), (ww // 4, hh // 4), interpolation=cv2.INTER_AREA)
        b = cv2.resize(cv2.GaussianBlur(sm, (0, 0), sig * ww / 4), (ww, hh), interpolation=cv2.INTER_LINEAR)
        x += k * b
    if "grain" in info:
        g = np.random.default_rng(info["seed"]).standard_normal(x.shape[:2], dtype=np.float32)
        x += (info["grain"] * g)[..., None]
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def post(rng, rgb):
    info = post_params(rng)
    return apply_post(info, rgb), info


# ---------------------------------------------------------------------- writing + QC

def write_frame(args):
    """Writer process: post (RGB only) + encode. Formats:
    compact (default): <id>.jpg (q95), <id>_invdepth.npz (float32 'inv', deflate), <id>_mask.png, <id>_valid.png
    full:              <id>.png, <id>_invdepth.npy (float32), <id>_mask.png, <id>_valid.png
    + <id>_normal.png when normals are given."""
    import cv2
    root, fid, rgb, z, iid, nrm, pinfo, fmt = args[:8]
    linfo = args[8] if len(args) > 8 else None  # post looks (lit / pair), after the old post
    flat = args[9] if len(args) > 9 else None   # pair: (flat root, flat rgb): flat RGB + hard links to the labels
    rgb = apply_post(pinfo, rgb)
    if linfo:
        rgb = looks.apply_looks(linfo, rgb)
    stem = os.path.join(root, fid)
    valid = z > 0
    inv = np.where(valid, 1.0 / np.where(valid, z, 1.0), 0.0).astype(np.float32)
    png = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    if fmt == "full":
        cv2.imwrite(stem + ".png", rgb[..., ::-1], png)
        np.save(stem + "_invdepth.npy", inv)
    else:
        cv2.imwrite(stem + ".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        np.savez_compressed(stem + "_invdepth.npz", inv=inv)
    cv2.imwrite(stem + "_valid.png", (valid * 255).astype(np.uint8), png)
    cv2.imwrite(stem + "_mask.png", iid, png)
    if nrm is not None:
        cv2.imwrite(stem + "_normal.png", nrm[..., ::-1], png)
    if flat is not None:
        froot, frgb = flat
        fst = os.path.join(froot, fid)
        frgb = apply_post(pinfo, frgb)
        if fmt == "full":
            cv2.imwrite(fst + ".png", frgb[..., ::-1], png)
        else:
            cv2.imwrite(fst + ".jpg", frgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        for suf in ("_invdepth.npz", "_invdepth.npy", "_valid.png", "_mask.png", "_normal.png"):
            if os.path.exists(stem + suf):  # labels are identical: one copy on disk
                if os.path.exists(fst + suf):
                    os.remove(fst + suf)
                os.link(stem + suf, fst + suf)
    return sum(os.path.getsize(p) for p in [stem + s for s in (".jpg", ".png", "_invdepth.npz", "_invdepth.npy",
                                                               "_valid.png", "_mask.png", "_normal.png")]
               if os.path.exists(p))


def frame_qc(z, iid, n):
    from scipy import ndimage
    valid = z > 0
    q = {"nan": int(np.isnan(z).sum()), "valid_frac": round(float(valid.mean()), 4),
         "char_frac": round(float((iid > 0).mean()), 4)}
    holes = []
    small = iid[::4, ::4]  # hole estimate at 1/4 resolution (cheap; holes smaller than ~4 px are ignored)
    for i in range(1, n + 1):
        m = small == i
        if m.sum() < 4:
            holes.append(None)
            continue
        f = ndimage.binary_fill_holes(m)
        holes.append(round(float((f & ~m).sum() / f.sum()), 4))
    q["holes"] = holes
    q["chars_visible"] = int(sum(h is not None for h in holes))
    return q


def qc_ok(q):
    return q["nan"] == 0 and q["valid_frac"] > 0.999 and q["char_frac"] > 0.02 and q["chars_visible"] >= 1


def disk_free_gb(path):
    return shutil.disk_usage(path).free / 2 ** 30


# ---------------------------------------------------------------------- frame producer (shared by gen/online/bench)

class Producer:
    """Model order + background GLB parsing (process pool) + scene rendering. Each model is shown for
    `views` consecutive frames (one parse + upload per model); every frame re-samples camera (azimuth,
    elevation, distance, FOV, framing), lighting, shading, outline, backdrop and post, so consecutive frames are
    never near-duplicates. A share of frames are groups with other resident models of the same split."""

    def __init__(self, st, models, rng, views, group_p, prefetch=6, author_share=None):
        from concurrent.futures import ProcessPoolExecutor
        self.st, self.models, self.rng, self.views, self.group_p = st, models, rng, views, group_p
        self.by_split = {s: [m for m in models if m.get("split") == s] for s in ("train", "test")}
        self.order, self.ahead = [], []
        self.author_share = parse_author_share(author_share, models)
        self.by_author = {}
        for m in models:
            self.by_author.setdefault(str(m.get("author")), []).append(m)
        self.by_author_order = {}
        self.loader = ProcessPoolExecutor(prefetch)  # GLB parse workers
        self.n_ahead = prefetch + 1
        self.cur, self.left = None, 0
        self.rejected = 0
        self.rej_contrast = 0

    def _next_entry(self):
        if self.author_share:  # pick the author by share, then that author's next model (shuffled cycle)
            r, acc = self.rng.random(), 0.0
            for au, w in self.author_share:
                acc += w
                if r < acc:
                    break
            q = self.by_author_order.setdefault(au, [])
            if not q:
                q += self.by_author[au]
                self.rng.shuffle(q)
            return q.pop()
        if not self.order:
            self.order = self.models[:]
            self.rng.shuffle(self.order)
        return self.order.pop()

    def _fill(self):
        while len(self.ahead) < self.n_ahead:
            e = with_pose(self._next_entry(), self.rng)
            path = e.get("flat_glb") if self.st.cache.flat and e.get("flat_glb") else e["glb"]
            self.ahead.append((e, self.loader.submit(load_gltf, path, e.get("_pose"))))

    def _advance(self):
        self.n_loads = getattr(self, "n_loads", 0) + 1
        if self.n_loads % 20 == 0:
            self.gpu_guard()
        self._fill()
        e, fut = self.ahead.pop(0)
        self._fill()
        try:
            self.st.cache.put(e, *fut.result())
        except Exception as ex:  # noqa: BLE001
            print("load failed", e["id"], repr(ex), flush=True)
            return False
        self.cur, self.left = e, self.views
        return True

    def gpu_guard(self, limit_mb=None):
        """Recreate the GL context when this process's VRAM passes limit_mb (driver-side pooling after many
        model loads/releases); keeps the renderer under the 3 GB budget on the shared GPU."""
        limit_mb = limit_mb or getattr(self, "vram_limit_mb", 2600)
        used = proc_vram_mb()
        if used is None or used < limit_mb:
            return False
        st = self.st
        w, h, flat, normals = st.w, st.h, st.cache.flat, st.normals
        st.r.release()
        new = Studio(w, h, flat=flat, normals=normals, lighting=getattr(st, "lighting_mode", "flat"),
                     budget_mb=st.cache.budget // 2 ** 20)
        new.rng = st.rng
        new.style_rng = getattr(st, "style_rng", new.style_rng)
        new.preload()
        self.st = new
        self.cur = None
        print(f"gpu guard: {used} MB -> context recreated ({proc_vram_mb()} MB)", flush=True)
        return True

    def next(self):
        """-> (entries, out, meta, qc) for one accepted frame."""
        while True:
            if self.left <= 0 or self.cur is None or mesh_key(self.cur) not in self.st.cache.m:
                if not self._advance():
                    continue
            self.left -= 1
            e, rng = self.cur, self.rng
            split = e.get("split", "train")
            ents = [e]
            if rng.random() < self.group_p:
                k = rng.randint(2, 5)
                pool_m = list({m.entry["id"]: m.entry for m in self.st.cache.resident(split)
                               if m.entry["id"] != e["id"]}.values())  # one pose per other model
                ents += rng.sample(pool_m, min(k - 1, len(pool_m)))
            try:
                res = self.st.scene(ents)
            except Exception as ex:  # noqa: BLE001
                print("scene error", e["id"], repr(ex), flush=True)
                res = None
            if res is None:
                self.rejected += 1
                continue
            out, meta = res
            q = frame_qc(out["z"], out["iid"], meta["n_chars"])
            if not qc_ok(q):
                self.rejected += 1
                continue
            self._learn_colours(ents, out, meta)
            c_ok, q["contrast_low"] = contrast.frame_ok(out["rgb"], out["iid"])
            if c_ok and "rgb_flat" in out:  # pair: both RGBs must show the characters
                c_ok, q["contrast_low_flat"] = contrast.frame_ok(out["rgb_flat"], out["iid"])
            if not c_ok:  # a character lost in the backdrop colour: re-render (the next plate avoids its colours)
                self.rejected += 1
                self.rej_contrast += 1
                continue
            return ents, out, meta, q

    def _learn_colours(self, ents, out, meta=None):
        """Remember each model's dominant rendered colours (first frame it is seen with >= 2 % of the frame) so
        later void plates keep away from them. Styled lighting: from the flat RGB (pair) or a plainly lit style."""
        rgb = out.get("rgb_flat", out["rgb"])
        if "rgb_flat" not in out and (meta or {}).get("light_style", "flat") not in COLOUR_STYLES:
            return
        for i, e in enumerate(ents):
            m = self.st.cache.m.get(mesh_key(e))
            if m is None or getattr(m, "dom_lab", None) is not None:
                continue
            sel = out["iid"] == i + 1
            if sel.mean() >= 0.02:
                m.dom_lab = contrast.dominant_lab(rgb, sel)

    def close(self):
        self.loader.shutdown(cancel_futures=True)


COLOUR_STYLES = ("flat", "classic", "three_point", "soft_ao", "hard_shadow")  # plain enough to learn colours from


def wait_if_paused(poll=30):
    """Hold rendering while the user plays (a game process, capture-slot-1 held) or the training work dir has a
    PAUSE file. -> seconds waited."""
    from ..driver import user_game
    from ..promote import SLOT, slot_held
    pause = os.path.expanduser("~/.cache/refrakt/train-multi/PAUSE")
    t0, said = time.time(), False
    while True:
        why = user_game() or ("capture slot held" if slot_held(SLOT) else None) or (
            "PAUSE file" if os.path.exists(pause) else None)
        if not why:
            if said:
                print(f"resumed after {time.time() - t0:.0f}s", flush=True)
            return time.time() - t0
        if not said:
            print(f"paused: {why}", flush=True)
            said = True
        time.sleep(poll)


def parse_author_share(spec, models):
    """'name=0.5' -> [(author, share)]: named authors get their share, the rest is split evenly over the
    other authors present (by author, not by model count). None/'' -> uniform over models."""
    if not spec:
        return None
    authors = sorted({str(m.get("author")) for m in models})
    named = {}
    for part in spec.split(","):
        k, v = part.split("=")
        if k in authors:
            named[k] = float(v)
    rest = [a for a in authors if a not in named]
    left = max(0.0, 1.0 - sum(named.values()))
    out = list(named.items()) + [(a, left / len(rest)) for a in rest] if rest else list(named.items())
    tot = sum(w for _, w in out)
    return [(a, w / tot) for a, w in out if w > 0]


def record(fid, split, ents, meta, q, pinfo, w, h, flat):
    e = ents[0]
    return {"id": fid, "game": "synth-studio", "map": meta["backdrop"], "scene": "synth-" + meta["backdrop"],
            "session": "synth", "t": 0.0, "prev": None, "w": w, "h": h, "depth_kind": "inv",
            "near": meta["near"], "far": meta["far"], "reversed_z": False, "split": split,
            "eval_set": "synth-test" if split == "test" else None,
            "source": "synth", "author": e.get("author"), "authors": sorted({str(m.get("author")) for m in ents}),
            "model_id": e["id"],
            "models": [{"id": m["id"], "item": m.get("item"), "mdl": m.get("mdl"), "name": m.get("name"),
                        "source": m.get("source"), "author": m.get("author")} for m in ents],
            "smoothing": "flat" if flat else "subd", "post": pinfo, "qc": q, "valid_frac": q["valid_frac"], **meta}


def load_models(a):
    models = list(assets.load_index(a.index))
    if getattr(a, "extra_dir", None):
        models += assets.index_dir(a.extra_dir)
    return [m for m in models if os.path.exists(m["glb"])]


# ---------------------------------------------------------------------- dataset generation

def gen(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(a.out, exist_ok=True)
    models = load_models(a)
    rng = random.Random(a.seed)
    lmode = getattr(a, "lighting", "flat")
    st = Studio(a.w, a.h, seed=a.seed, flat=a.flat, normals=a.normals, lighting=lmode,
                budget_mb=getattr(a, "model_budget_mb", 600))
    st.preload()
    pair = lmode == "pair"
    if pair:
        if not a.out_flat:
            raise SystemExit("--lighting pair needs --out-flat")
        os.makedirs(a.out_flat, exist_ok=True)
        write_split(a.out_flat, models)
        mf_flat = open(os.path.join(a.out_flat, "meta.jsonl"), "a")
    meta_p = os.path.join(a.out, "meta.jsonl")
    done = sum(1 for _ in open(meta_p)) if os.path.exists(meta_p) else 0
    counts = {"train": 0, "test": 0}
    write_split(a.out, models)
    nt = sum(m.get("split") == "test" for m in models)
    print(f"{len(models)} models ({len(models) - nt} train / {nt} test), {done} frames already, target {a.frames}, "
          f"{a.w}x{a.h} {a.format}", flush=True)
    prod = Producer(st, models, rng, a.views_per_model, a.group_p, author_share=a.author_share)
    prod.vram_limit_mb = getattr(a, "vram_limit_mb", 2600)
    pool = ProcessPoolExecutor(a.writers)
    pend = []
    t0 = time.time()
    n_new = 0
    nbytes = 0
    with open(meta_p, "a") as mf:
        while done < a.frames:
            if n_new % 200 == 0 and disk_free_gb(a.out) < a.min_free_gb:
                print(f"STOP: disk free {disk_free_gb(a.out):.0f} GB < {a.min_free_gb}", flush=True)
                break
            if getattr(a, "pause_for_games", False) and n_new % 100 == 0:
                t0 += wait_if_paused()
            ents, out, meta, q = prod.next()
            split = ents[0].get("split", "train")
            pinfo = post_params(rng)
            linfo = looks.look_params(prod.st.style_rng) if lmode != "flat" else None
            fid = f"synth-{split}-{done:06d}"
            job = (a.out, fid, out["rgb"], out["z"], out["iid"], out.get("normal"), pinfo, a.format, linfo,
                   (a.out_flat, out["rgb_flat"]) if pair else None)
            pend.append(pool.submit(write_frame, job))
            rec = record(fid, split, ents, meta, q, pinfo, a.w, a.h, a.flat)
            if linfo is not None:
                rec["looks"] = linfo
            if pair:
                fr = {k: v for k, v in rec.items() if k not in ("light", "looks")}
                fr["light_style"] = "flat"
                fr["ab_pair"] = rec["ab_pair"] = fid
                mf_flat.write(json.dumps(fr) + "\n")
            mf.write(json.dumps(rec) + "\n")
            counts[split] += 1
            done += 1
            n_new += 1
            while len(pend) > a.writers * 3:
                nbytes += pend.pop(0).result()
            if n_new % 500 == 0:
                mf.flush()
                if pair:
                    mf_flat.flush()
                el = time.time() - t0
                print(f"{done}/{a.frames}  {n_new / el:.1f} fps  rej {prod.rejected} "
                      f"(contrast {prod.rej_contrast})  {counts}  "
                      f"{nbytes / max(1, n_new - len(pend)) / 2 ** 20:.2f} MB/frame  "
                      f"free {disk_free_gb(a.out):.0f} GB  cached {len(st.cache.m)}", flush=True)
    for p in pend:
        nbytes += p.result()
    pool.shutdown()
    prod.close()
    if pair:
        mf_flat.close()
    el = time.time() - t0
    print(f"done: {n_new} new frames in {el:.0f}s ({n_new / max(el, 1e-6):.1f} fps), "
          f"{nbytes / max(1, n_new) / 2 ** 20:.2f} MB/frame, rejected {prod.rejected} "
          f"(low contrast {prod.rej_contrast})", flush=True)


def write_split(out, models):
    sp = {"by": "model (synthetic studio)", "rule": "per-frame 'split' field; test frames contain only test models "
          "(item-level hold-out shared with gmod-anime: hero-test items + GMod split_plan test items)",
          "test_models": sorted(m["id"] for m in models if m.get("split") == "test"), "done": True}
    json.dump(sp, open(os.path.join(out, "split.json"), "w"), indent=0)


# ---------------------------------------------------------------------- online mode (shared-memory ring)

def online(a):
    """Render forever into a shared-memory ring (no disk) for a trainer to consume (see ring.py)."""
    from .ring import Ring
    models = load_models(a)
    models = [m for m in models if m.get("split") == a.split]
    rng = random.Random(a.seed)
    st = Studio(a.w, a.h, seed=a.seed, lighting="lit" if a.lighting == "lit" else "flat")
    st.preload()
    ring = Ring.create(a.name, a.slots, a.w, a.h)
    prod = Producer(st, models, rng, a.views_per_model, a.group_p, author_share=a.author_share)
    print(f"online ring '{a.name}': {a.slots} slots {a.w}x{a.h}, {len(models)} {a.split} models", flush=True)
    n, t0 = 0, time.time()
    try:
        while True:
            ents, out, meta, q = prod.next()
            pinfo = post_params(rng)
            rgb = apply_post(pinfo, out["rgb"])  # ~2 ms at 1024x576; the trainer gets final pixels
            linfo = looks.look_params(prod.st.style_rng) if a.lighting == "lit" else None
            if linfo:
                rgb = looks.apply_looks(linfo, rgb)
            z = out["z"]
            inv = np.where(z > 0, 1.0 / np.where(z > 0, z, 1.0), 0.0).astype(np.float32)
            rec = record(f"online-{n:09d}", a.split, ents, meta, q, pinfo, a.w, a.h, False)
            ring.put(rgb, inv, out["iid"], rec, block=not a.overwrite)
            n += 1
            if n % 1000 == 0:
                print(f"{n} frames  {n / (time.time() - t0):.1f} fps  dropped {ring.dropped}", flush=True)
    finally:
        prod.close()
        ring.close(unlink=True)


# ---------------------------------------------------------------------- bench / sheet / qc

def bench(a):
    """Sustained throughput with model switching (views per model as in gen): render-only and render + write."""
    from concurrent.futures import ProcessPoolExecutor
    models = load_models(a)
    rng = random.Random(1)
    st = Studio(a.w, a.h, seed=1, normals=a.normals, lighting=a.lighting)
    st.preload()
    prod = Producer(st, models, rng, a.views_per_model, a.group_p, author_share=a.author_share)
    prod.vram_limit_mb = a.vram_limit_mb
    for _ in range(10):
        prod.next()  # warm-up
    t0 = time.time()
    for _ in range(a.n):
        prod.next()
    t_render = time.time() - t0
    tmp = os.path.join(os.path.expanduser("~/.cache/refrakt"), "synth-bench")
    os.makedirs(tmp, exist_ok=True)
    pool = ProcessPoolExecutor(a.writers)
    t0 = time.time()
    pend, nbytes = [], 0
    for i in range(a.n):
        ents, out, meta, q = prod.next()
        pair = (tmp + "-flat", out["rgb_flat"]) if "rgb_flat" in out else None
        if pair:
            os.makedirs(pair[0], exist_ok=True)
        pend.append(pool.submit(write_frame, (tmp, f"b{i:05d}", out["rgb"], out["z"], out["iid"], out.get("normal"),
                                              post_params(rng), a.format,
                                              looks.look_params(prod.st.style_rng) if a.lighting != "flat" else None,
                                              pair)))
        while len(pend) > a.writers * 3:
            nbytes += pend.pop(0).result()
    for p in pend:
        nbytes += p.result()
    t_e2e = time.time() - t0
    pool.shutdown()
    prod.close()
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(tmp + "-flat", ignore_errors=True)
    print(json.dumps({"w": a.w, "h": a.h, "format": a.format, "normals": a.normals, "frames": a.n,
                      "lighting": a.lighting,
                      "views_per_model": a.views_per_model, "render_fps": round(a.n / t_render, 1),
                      "write_fps": round(a.n / t_e2e, 1), "mb_per_frame": round(nbytes / a.n / 2 ** 20, 3),
                      "writers": a.writers, "vram_mb_this_process": proc_vram_mb(), "rejected": prod.rejected,
                      "rejected_low_contrast": prod.rej_contrast}))


def proc_vram_mb():
    """This process's GPU memory from the nvidia-smi process table (EGL contexts are 'G' type, not compute)."""
    import re
    import subprocess
    txt = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    for line in txt.splitlines():
        m = re.search(r"\s%d\s.*?(\d+)MiB" % os.getpid(), line)
        if m:
            return int(m.group(1))
    return None


def colour_depth(inv, valid):
    import cv2
    v = inv[valid]
    if v.size == 0:
        return np.zeros(inv.shape + (3,), np.uint8)
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
    t = np.clip((inv - lo) / max(hi - lo, 1e-9), 0, 1)
    c = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    c[~valid] = 0
    return c


def colour_mask(m):
    pal = np.array([[30, 30, 30], [230, 80, 80], [80, 200, 90], [80, 120, 230], [230, 200, 60], [200, 90, 220],
                    [80, 210, 220]] + [[255, 255, 255]] * 249, np.uint8)
    return pal[m]


def sheet(a):
    import cv2
    root = a.data
    recs = [json.loads(l) for l in open(os.path.join(root, "meta.jsonl"))]
    rng = random.Random(a.seed)
    recs = [r for r in recs if os.path.exists(os.path.join(root, r["id"] + "_mask.png"))]
    pick = []
    if any(r.get("pose") not in (None, "static") for r in recs):
        # posed sets: self-occlusion first (arm across the torso, crossed legs, seated), then groups / rest
        def occl(r):
            v = r["views"][0]
            return bool(v.get("cross_arm") or v.get("cross_leg"))
        keys = [lambda r: occl(r) and r["framing"] != "full", lambda r: occl(r) and r["framing"] == "full",
                lambda r: r.get("props", 0) > 0, lambda r: r["n_chars"] > 1 and r.get("pose") != "rest",
                lambda r: r["views"][0].get("pose_category") == "fight_dance",
                lambda r: r["views"][0].get("pose_category") == "sit_crouch", lambda r: occl(r),
                lambda r: r.get("pose") == "procedural", lambda r: r.get("pose") == "rest"]
        want = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 6, 6, 7, 5, 3, 8]
        for k in want[:a.n]:
            c = [r for r in recs if keys[k](r) and r not in pick and r["model_id"] not in
                 {x["model_id"] for x in pick[-3:]}] or [r for r in recs if r not in pick]
            if c:
                pick.append(rng.choice(c))
    else:  # spread over framing / groups / backdrops / splits
        for key in [("close", 1), ("medium", 1), ("full", 1), ("close", 2), ("medium", 2), ("full", 2)] * 3:
            c = [r for r in recs if r["framing"] == key[0] and (r["n_chars"] > 1) == (key[1] > 1) and r not in pick]
            bk = [r for r in c if r["backdrop"] == ["void", "room", "hdri"][len(pick) % 3]] or c
            if bk:
                pick.append(rng.choice(bk))
    tw, th = 480, 270
    rows = []
    for r in pick[:a.n]:
        s = os.path.join(root, r["id"])
        rgb = read_rgb(s)
        inv = read_invdepth(s)
        val = cv2.imread(s + "_valid.png", 0) > 0
        m = cv2.imread(s + "_mask.png", 0)
        tiles = [rgb, colour_depth(inv, val), colour_mask(m)]
        tiles = [cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA) for t in tiles]
        lab = (f"{r['framing']} n={r['n_chars']} {r['backdrop']} {r.get('light_style', r['shading'])} "
               f"fov{r['hfov']:.0f} {r['split']}")
        if r.get("pose") not in (None, "static"):
            v = r["views"][0]
            lab += f" | {r['pose']} {v.get('pose_category') or ''} {r.get('pose_clip') or ''}" + (
                " seat" if r.get("props") else "") + (" X-arm" if v.get("cross_arm") else "") + (
                " X-leg" if v.get("cross_leg") else "")
        cv2.putText(tiles[0], lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(tiles[0], lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.concatenate(tiles, 1))
    half = (len(rows) + 1) // 2
    pad = np.zeros_like(rows[0])
    left, right = rows[:half], rows[half:] + [pad] * (half - len(rows[half:]))
    grid = np.concatenate([np.concatenate(left, 0), np.full((half * th, 8, 3), 255, np.uint8),
                           np.concatenate(right, 0)], 1)
    os.makedirs(os.path.dirname(a.out_img), exist_ok=True)
    cv2.imwrite(a.out_img, grid[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheet", a.out_img, grid.shape)


def qc(a):
    root = a.data
    recs = [json.loads(l) for l in open(os.path.join(root, "meta.jsonl"))]
    from collections import Counter
    def have(st):
        return has_rgb(st) and has_invdepth(st) and os.path.exists(st + "_valid.png") and os.path.exists(st + "_mask.png")
    missing = [r["id"] for r in recs if not have(os.path.join(root, r["id"]))]
    holes = [h for r in recs for h in r["qc"]["holes"] if h is not None]
    char_frac = np.array([r["qc"]["char_frac"] for r in recs])
    char_h = np.array([r["char_h"] for r in recs])
    # NaN / range check on a sample of written depth files
    rng = random.Random(0)
    bad = 0
    for r in rng.sample(recs, min(300, len(recs))):
        d = read_invdepth(os.path.join(root, r["id"]), mmap=False)
        if d is not None:
            bad += int(not np.isfinite(d).all() or (d < 0).any() or (d > 0).mean() < 0.999)
    test_models = {m["id"] for r in recs if r["split"] == "test" for m in r["models"]}
    train_models = {m["id"] for r in recs if r["split"] == "train" for m in r["models"]}
    rep = {
        "frames": len(recs), "split": dict(Counter(r["split"] for r in recs)),
        "models_train": len(train_models), "models_test": len(test_models),
        "model_overlap_train_test": len(train_models & test_models),
        "by_author": dict(Counter(r["author"] for r in recs)), "n_chars": dict(Counter(r["n_chars"] for r in recs)),
        "framing": dict(Counter(r["framing"] for r in recs)), "backdrop": dict(Counter(r["backdrop"] for r in recs)),
        "shading": dict(Counter(r["shading"] for r in recs)),
        "light_style": dict(Counter(r.get("light_style", "flat") for r in recs)),
        "missing_files": len(missing), "depth_files_bad_of_300": bad,
        "nan_frames": sum(r["qc"]["nan"] > 0 for r in recs),
        "valid_frac_min": min(r["qc"]["valid_frac"] for r in recs),
        "char_frac_p5_p50_p95": [round(float(np.percentile(char_frac, p)), 3) for p in (5, 50, 95)],
        "char_h_p5_p50_p95": [round(float(np.percentile(char_h, p)), 3) for p in (5, 50, 95)],
        "hole_frac_p50_p95_max": [round(float(np.percentile(holes, p)), 4) for p in (50, 95)] + [max(holes)],
        "frames_hole_gt_15pct": sum(any(h is not None and h > 0.15 for h in r["qc"]["holes"]) for r in recs),
    }
    views = [v for r in recs for v in r.get("views", [])]
    if any(v.get("pose", "static") != "static" for v in views):
        rep.update({
            "pose_frames": dict(Counter(r.get("pose", "static") for r in recs)),
            "pose_characters": dict(Counter(v.get("pose", "static") for v in views)),
            "pose_category_characters": dict(Counter(v.get("pose_category") or v.get("pose") for v in views)),
            "pose_clips": len({v["pose_clip"] for v in views if v.get("pose_clip")}),
            "cross_arm_characters": sum(bool(v.get("cross_arm")) for v in views),
            "cross_leg_characters": sum(bool(v.get("cross_leg")) for v in views),
            "frames_with_seat": sum(r.get("props", 0) > 0 for r in recs),
        })
    json.dump(rep, open(os.path.join(root, "qc.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, w=1024, h=576):
        p.add_argument("--index", default=os.path.join(assets.MODELS, "index.json"))
        p.add_argument("--extra-dir", default=None, help="extra plain GLB/VRM folder (hash split)")
        p.add_argument("--w", type=int, default=w)
        p.add_argument("--h", type=int, default=h)
        p.add_argument("--views-per-model", type=int, default=8)
        p.add_argument("--group-p", type=float, default=0.3)
        p.add_argument("--author-share", default=None,
                       help="e.g. NAME=0.5: share of model loads (= frames) for named authors; the rest is "
                            "split evenly over the other authors")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--lighting", choices=["flat", "lit", "pair"], default="flat",
                       help="flat: old single light; lit: lighting styles + post looks; pair: both (A/B)")
        p.add_argument("--vram-limit-mb", type=int, default=2600, help="recreate the GL context above this")

    g = sub.add_parser("gen")
    common(g)
    g.add_argument("--out", default=OUT)
    g.add_argument("--frames", type=int, default=5000)
    g.add_argument("--format", choices=["compact", "full"], default="compact")
    g.add_argument("--normals", action="store_true", help="also write <id>_normal.png (view space)")
    g.add_argument("--writers", type=int, default=6)
    g.add_argument("--flat", action="store_true", help="render the unsmoothed meshes (comparison)")
    g.add_argument("--min-free-gb", type=float, default=110)
    g.add_argument("--out-flat", default=None, help="--lighting pair: the flat twin dataset dir")
    g.add_argument("--model-budget-mb", type=int, default=600)
    g.add_argument("--pause-for-games", action="store_true",
                   help="hold while a game runs / capture-slot-1 is held / train-multi/PAUSE exists")
    b = sub.add_parser("bench")
    common(b)
    b.add_argument("--n", type=int, default=600)
    b.add_argument("--format", choices=["compact", "full"], default="compact")
    b.add_argument("--normals", action="store_true")
    b.add_argument("--writers", type=int, default=6)
    o = sub.add_parser("online")
    common(o)
    o.add_argument("--name", default="refrakt-synth")
    o.add_argument("--slots", type=int, default=256)
    o.add_argument("--split", default="train")
    o.add_argument("--overwrite", action="store_true", help="drop the oldest unread frame instead of waiting")
    s_ = sub.add_parser("sheet")
    s_.add_argument("out_img")
    s_.add_argument("--data", default=OUT)
    s_.add_argument("--seed", type=int, default=3)
    s_.add_argument("--n", type=int, default=12)
    q = sub.add_parser("qc")
    q.add_argument("--data", default=OUT)
    sub.add_parser("fetch")
    a = ap.parse_args()
    try:
        cur = os.nice(0)
        if cur < 10:
            os.nice(10 - cur)
    except OSError:
        pass
    {"gen": gen, "bench": bench, "online": online, "sheet": sheet, "qc": qc,
     "fetch": lambda a: assets.fetch_polyhaven()}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

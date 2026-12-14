# SPDX-License-Identifier: MIT-0
"""Synthetic studio on real game maps: smoothed synth characters placed in converted Source maps.

    SPY=~/.cache/refrakt/synth-venv/bin/python; cd ml
    $SPY -m refrakt_ml.synth.props fetch                       # CC0 Poly Haven clutter props (runtime only)
    $SPY -m refrakt_ml.synth.scene_maps gen --frames 10000     # -> ~/.cache/refrakt/datasets/synth-maps
    $SPY -m refrakt_ml.synth.scene_maps sheet OUT.jpg           # 16 frames: RGB | depth | mask
    $SPY -m refrakt_ml.synth.scene_maps qc

Maps: ~/.cache/refrakt/synth-maps/index.json, written by the private converter (Blender + SourceIO, outside this
repo): one static GLB per map (world brushes, displacements, props; tool / skybox / translucent faces and the 3D
skybox removed, so every drawn surface is real, flat game geometry with correct depth) plus `<id>.walk.npz`:
walkable floor points (floor normal up, reachable from player / AI / item entities), their horizontal clearance
(min over 8 directions at 0.3 / 1.0 / 1.6 m) and headroom, and seat ledges.

Per frame:
- characters: 1-5 resident models of the frame's split stand on walkable points near an anchor. Capsule test:
  the point's wall clearance >= the character's radius, headroom >= its height; characters keep their radii apart;
  a body capsule must not touch any triangle of the final map mesh (`Collide`). ~10 % of characters float
  0.2-1.5 m above the floor (jump / fall look, `lift_m`). Frames are rejected when > 3 % of a character's
  silhouette is covered by map geometry (`sunk`) or a prop (`in_prop`) less than 0.4 m in front of it;
- clutter: 0-5 CC0 props (real scale) on free floor points near the characters, kept off the characters;
- camera: first person (eye 1.5-1.8 m above a walkable point, 1.5-12 m from the target), over the shoulder (2-4 m
  behind and above another character, looking past it), or close / medium / full orbit framings. The eye must be
  in free space: within a walkable point's clearance and under its headroom;
- occluders: ~30 % of frames partly hide a character behind a prop or another character placed on the line of
  sight (plus whatever the map itself puts in front). The hidden share per character is measured exactly
  (a second, characters-only label render) and recorded (`occlusion`, `occluded`);
- lighting: the map's light_environment (sun direction, light and ambient colours) or a random sun; shading,
  outlines and post as in the studio;
- sky: a CC0 outdoor HDRI dome around the eye. It is drawn in RGB but labelled invalid (inverse depth 0, valid 0),
  like the engine far plane / sky in the captured datasets. Far plane 600 m (the dome sits at 550 m).
Labels: inverse depth of the rendered geometry, `_valid` (0 = sky), `_mask` (0 = map / props / sky,
1..n = character instance). Records: source=synth, scene=map, map=<map id>, map_split, game_src (tf2 / gmod /
hl2 / css), split from the map (map-level hold-out; test maps only get test models).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

from . import assets
from .props import list_props
from .studio import (OUT as _STUDIO_OUT, Producer, Studio, colour_depth, colour_mask, disk_free_gb, frame_camera,
                     capsule_gap, load_gltf, load_models, mesh_key, model_scale, pose_tags, post_params, proc_vram_mb,
                     record, rot_y, scale, trans, with_pose, world_capsules, write_frame, xform)
from .gl import look_at, perspective
from ..sample_io import has_invdepth, has_rgb, read_invdepth, read_rgb

MAPS = os.path.join(assets.CACHE, "synth-maps")
OUT = os.path.join(os.path.dirname(_STUDIO_OUT), "synth-maps")
FAR = 600.0
DOME_R = 550.0
SKY_IID = 255
PROP_IID = 200  # clutter / occluder props during rendering (written as 0)
BIG_P = 0.65
SEAT_IID = 190  # temporary instance id of box seats under sitting poses (0 in the written mask)
# posed models, by design: ~20 % standing (rest), walking / running, idle, gestures, sitting (floor / seat)
POSE_W = {"rest": 0.20, "locomotion": 0.28, "idle": 0.08, "reach_gesture": 0.09, "fight_dance": 0.07,
          "sit_floor": 0.08, "sit_seat": 0.20}
LIFT_P = 0.10  # share of characters lifted 0.2-1.5 m off the floor (jump / fall look)


# ---------------------------------------------------------------------- maps + walkable points

def load_map_index(path=os.path.join(MAPS, "index.json")):
    return [m for m in json.load(open(path))["maps"] if os.path.exists(m["glb"]) and os.path.exists(m["walk"])]


class Walk:
    """Walkable floor points of one map (glTF frame, metres) with clearance / headroom; free-space queries."""

    def __init__(self, path):
        from scipy.spatial import cKDTree
        z = np.load(path)
        self.p = z["p"].astype(np.float64)
        self.clear = z["clear"].astype(np.float64)
        self.head = z["head"].astype(np.float64)
        self.seats = z["seats"].astype(np.float64)
        self.seat_dir = z["seat_dir"].astype(np.float64) if "seat_dir" in z.files else np.zeros_like(self.seats)
        self.kd = cKDTree(self.p[:, [0, 2]])

    def free(self, q, margin=0.12, below=0.0):
        """q (3,) in free space: above a walkable point, within its wall clearance and under its headroom."""
        for i in self.kd.query_ball_point([q[0], q[2]], 2.0):
            p = self.p[i]
            d = math.hypot(q[0] - p[0], q[2] - p[2])
            if d <= self.clear[i] - margin and p[1] + below <= q[1] <= p[1] + self.head[i] - margin:
                return True
        return False

    def around(self, c, rmin, rmax, min_clear=0.0, min_head=0.0, dy=3.0):
        """Indices of walkable points rmin..rmax (horizontal) from c, at most dy above / below it."""
        idx = np.array(self.kd.query_ball_point([c[0], c[2]], rmax), np.int64)
        if idx.size == 0:
            return idx
        p = self.p[idx]
        d = np.hypot(p[:, 0] - c[0], p[:, 2] - c[2])
        ok = (d >= rmin) & (self.clear[idx] >= min_clear) & (self.head[idx] >= min_head) & (np.abs(p[:, 1] - c[1]) <= dy)
        return idx[ok]


def _pt_seg_d2(p, a, b):
    """Squared distance (P, T) from points p (P, 3) to segments a -> b (T, 3)."""
    ab = b - a
    t = np.clip(np.einsum("ptk,tk->pt", p[:, None] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return ((p[:, None] - q) ** 2).sum(-1)


def pt_tri_dist(p, tri):
    """Distance (P, T) from points p (P, 3) to triangles tri (T, 3, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1)
    ok = nn > 1e-9
    n = n / np.maximum(nn, 1e-12)[:, None]
    d = p[:, None] - a[None]                                      # (P, T, 3)
    h = np.einsum("ptk,tk->pt", d, n)
    proj = p[:, None] - h[..., None] * n[None]
    inside = np.broadcast_to(ok[None], h.shape).copy()
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("ptk,tk->pt", np.cross((v - u)[None], proj - u[None]), n) >= 0
    e = np.minimum(np.minimum(_pt_seg_d2(p, a, b), _pt_seg_d2(p, b, c)), _pt_seg_d2(p, c, a))
    return np.where(inside, np.abs(h), np.sqrt(e))


class Collide:
    """The final map mesh as a triangle soup for capsule tests: small triangles hashed by centroid on a 1 m xz grid;
    big ones (walls, floors; bounding radius > BIG) listed in every 8 m cell their bounds touch (huge ones that
    span more than 64 cells are tested by bounding box)."""
    CELL, BIG, BCELL, MAXC = 1.0, 1.5, 8.0, 64

    def __init__(self, parts):
        tris = np.concatenate([d[0][:, :3][d[1].reshape(-1, 3).astype(np.int64)] for d, *_ in parts], 0)
        cen = tris.mean(1)
        br = np.sqrt(((tris - cen[:, None]) ** 2).sum(-1).max(1))
        big = br > self.BIG
        small, cs = tris[~big], cen[~big]
        key = self._key(np.floor(cs[:, 0] / self.CELL).astype(np.int64), np.floor(cs[:, 2] / self.CELL).astype(np.int64))
        o = np.argsort(key, kind="stable")
        self.small, self.keys = small[o], key[o]
        bt = tris[big]
        lo, hi = bt.min(1), bt.max(1)
        i0, i1 = np.floor(lo[:, 0] / self.BCELL).astype(np.int64), np.floor(hi[:, 0] / self.BCELL).astype(np.int64)
        k0, k1 = np.floor(lo[:, 2] / self.BCELL).astype(np.int64), np.floor(hi[:, 2] / self.BCELL).astype(np.int64)
        ni, nk = i1 - i0 + 1, k1 - k0 + 1
        huge = ni * nk > self.MAXC
        self.huge = bt[huge]
        self.huge_lo, self.huge_hi = lo[huge], hi[huge]
        sel = np.nonzero(~huge)[0]
        cnt = (ni * nk)[sel]
        tid = np.repeat(sel, cnt)                                     # one entry per (triangle, cell)
        j = np.arange(len(tid)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nks = np.repeat(nk[sel], cnt)
        bkey = self._key(np.repeat(i0[sel], cnt) + j // nks, np.repeat(k0[sel], cnt) + j % nks)
        o = np.argsort(bkey, kind="stable")
        self.bkeys, self.btid, self.big = bkey[o], tid[o], bt
        self.n_tris = len(tris)

    @staticmethod
    def _key(i, k):
        return (i + (1 << 20)) * (1 << 21) + (k + (1 << 20))

    def near(self, lo, hi):
        """Triangles whose bounds may reach the box lo..hi (3,)."""
        m = self.BIG
        out = []
        i0, i1 = int(math.floor((lo[0] - m) / self.CELL)), int(math.floor((hi[0] + m) / self.CELL))
        k0, k1 = int(math.floor((lo[2] - m) / self.CELL)), int(math.floor((hi[2] + m) / self.CELL))
        for i in range(i0, i1 + 1):
            a = np.searchsorted(self.keys, self._key(i, k0))
            b = np.searchsorted(self.keys, self._key(i, k1), side="right")
            if b > a:
                out.append(self.small[a:b])
        i0, i1 = int(math.floor(lo[0] / self.BCELL)), int(math.floor(hi[0] / self.BCELL))
        k0, k1 = int(math.floor(lo[2] / self.BCELL)), int(math.floor(hi[2] / self.BCELL))
        ids = []
        for i in range(i0, i1 + 1):
            a = np.searchsorted(self.bkeys, self._key(i, k0))
            b = np.searchsorted(self.bkeys, self._key(i, k1), side="right")
            if b > a:
                ids.append(self.btid[a:b])
        if ids:
            out.append(self.big[np.unique(np.concatenate(ids))])
        if len(self.huge):
            sel = (self.huge_lo <= hi).all(1) & (self.huge_hi >= lo).all(1)
            if sel.any():
                out.append(self.huge[sel])
        if not out:
            return np.zeros((0, 3, 3), np.float32)
        t = np.concatenate(out, 0)
        keep = (t.min(1) <= hi).all(1) & (t.max(1) >= lo).all(1)
        return t[keep]

    def capsules_hit(self, caps, shrink=0.8, spacing=0.04):
        """True when any capsule of caps (K, 7: A, B, radius) with its radius x shrink touches a map triangle."""
        caps = np.asarray(caps, np.float64)
        r = np.maximum(caps[:, 6] * shrink, 0.01)
        lo = np.minimum(caps[:, 0:3], caps[:, 3:6]).min(0) - r.max()
        hi = np.maximum(caps[:, 0:3], caps[:, 3:6]).max(0) + r.max()
        t = self.near(lo, hi)
        if not len(t):
            return False
        pts, rad = [], []
        for c, rr in zip(caps, r):
            n = max(2, int(math.ceil(np.linalg.norm(c[3:6] - c[0:3]) / min(spacing, max(rr, 0.02)))) + 1)
            pts.append(c[0:3][None] + np.linspace(0, 1, n)[:, None] * (c[3:6] - c[0:3])[None])
            rad.append(np.full(n, rr))
        p, rad = np.concatenate(pts, 0), np.concatenate(rad, 0)
        t = t.astype(np.float64)
        for k in range(0, len(t), 4096):
            if (pt_tri_dist(p, t[k:k + 4096]) < rad[:, None]).any():
                return True
        return False

    def ground_at(self, x, z, ytop, ybot):
        """Highest map surface height at (x, z) between ybot and ytop (vertical ray), or None."""
        t = self.near(np.array([x - 1e-3, ybot, z - 1e-3]), np.array([x + 1e-3, ytop, z + 1e-3]))
        if not len(t):
            return None
        t = t.astype(np.float64)
        a = t[:, 0]
        e1, e2 = t[:, 1] - a, t[:, 2] - a
        den = e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        px, pz = x - a[:, 0], z - a[:, 2]
        u = (px * e2[:, 2] - pz * e2[:, 0]) / den
        v = (e1[:, 0] * pz - e1[:, 2] * px) / den
        y = a[:, 1] + u * e1[:, 1] + v * e2[:, 1]
        sel = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (y >= ybot) & (y <= ytop)
        return float(y[sel].max()) if sel.any() else None

    def capsule_hits(self, a, b, r):
        """True when the capsule a -> b (radius r) touches any map triangle."""
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        t = self.near(np.minimum(a, b) - r, np.maximum(a, b) + r)
        if not len(t):
            return False
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / (0.5 * r))) + 1)
        p = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
        return bool((pt_tri_dist(p, t.astype(np.float64)) < r).any())


def char_capsule(c):
    """Body capsule of a placed (standing, possibly lifted) character: a slim core from just above the feet to
    the top of the head, so the floor under the feet is not a hit but any wall / ledge cutting into the body is."""
    r = float(np.clip(0.6 * c["rad"], 0.12, 0.22))
    y0 = c["y"] + r + 0.08
    y1 = max(y0, c["y"] + c["h"] - r)
    return (c["x"], y0, c["z"]), (c["x"], y1, c["z"]), r


def pose_cat(p):
    """Pose meta -> rest | locomotion | idle | reach_gesture | fight_dance | sit_floor | sit_seat."""
    if not p:
        return "static"
    if p.get("kind") == "rest":
        return "rest"
    c = p.get("category") or "idle"
    if c == "sit_crouch":
        return "sit_seat" if p.get("prop") else "sit_floor"
    return c


def light_from_map(env, rng):
    """light_environment -> (L toward the light, light colour, ambient colour) in the glTF frame, or None."""
    if not env:
        return None
    try:
        ang = [float(x) for x in str(env.get("angles") or "0 0 0").split()]
        pitch = float(env["pitch"]) if env.get("pitch") not in (None, "") else -ang[0]
        yaw = math.radians(ang[1])
        p = math.radians(pitch)  # light_environment pitch: negative = pointing down
        d = np.array([math.cos(p) * math.cos(yaw), math.cos(p) * math.sin(yaw), math.sin(p)])  # Source, Z up
        L = -np.array([d[0], d[2], -d[1]])  # -> glTF (x, z, -y), toward the light
        if L[1] < 0.05:
            L[1] = 0.3
        L /= np.linalg.norm(L)

        def col(s, default):
            v = [float(x) for x in str(s or default).split()]
            c = np.array(v[:3]) / 255.0
            b = v[3] if len(v) > 3 else 200.0
            return c, b
        lc, lb = col(env.get("_light"), "255 255 255 200")
        ac, ab = col(env.get("_ambient"), "128 128 140 100")
        lc = lc / max(lc.max(), 1e-3) * rng.uniform(0.9, 1.25)
        ac = ac / max(ac.max(), 1e-3) * float(np.clip(0.35 + 0.25 * ab / max(lb, 1.0), 0.3, 0.65))
        return L, lc, ac
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------------- map scene producer

class MapProducer(Producer):
    """Studio Producer (model order, background GLB parsing, VRAM guard) + one resident map per split, rotated every
    `frames_per_map` frames of that split (parsed ahead in a background process)."""

    def __init__(self, st, models, maps, props, rng, views, frames_per_map=90, occ_target=0.3,
                 author_share=None):
        super().__init__(st, models, rng, views, group_p=0.0, author_share=author_share)
        from concurrent.futures import ProcessPoolExecutor
        self.maps = {s: [m for m in maps if m["split"] == s] for s in ("train", "test")}
        self.map_order = {s: [] for s in self.maps}
        self.map_pool = ProcessPoolExecutor(1)
        self.map_next = {}
        self.cur_map = {}
        self.fpm = frames_per_map
        self.props_all = props
        self.props = []
        self.occ_target = occ_target
        self.n_occ = self.n_frames = 0
        self._want_big = False
        self.stats = {"modes": {}, "reject": {}, "capsule_tests": 0, "capsule_hits": 0, "lifted": 0, "chars": 0}
        self._ptab = {}
        self.skies = self._outdoor_hdris()
        for s in self.maps:
            if self.maps[s]:
                self._queue_map(s)
        self._load_props()

    # ---------------------------------------------------------------- resources
    def _pose_table(self, e):
        t = self._ptab.get(e["id"])
        if t is None:
            t = {}
            try:
                side = json.load(open(os.path.splitext(e["glb"])[0] + ".json"))
                for i, q in enumerate(side.get("poses") or []):
                    t.setdefault(pose_cat(q), []).append(i)
            except Exception:  # noqa: BLE001
                pass
            self._ptab[e["id"]] = t
        return t

    def _with_pose(self, e):
        """Posed model: draw the pose category by POSE_W, then one of the model's poses of that category."""
        n = int(e.get("poses") or 0)
        if n <= 0:
            return e
        t = self._pose_table(e)
        cats = [c for c in POSE_W if t.get(c)]
        if not cats:
            return with_pose(e, self.rng)
        i = min(self.rng.choice(t[self.rng.choices(cats, [POSE_W[c] for c in cats])[0]]), n - 1)
        return dict(e, _pose=i, _key=f"{e['id']}#{i}")

    def _fill(self):
        while len(self.ahead) < self.n_ahead:
            e = self._with_pose(self._next_entry())
            self.ahead.append((e, self.loader.submit(load_gltf, e["glb"], e.get("_pose"))))

    def _outdoor_hdris(self):
        man_p = os.path.join(assets.ASSETS, "manifest.json")
        if not os.path.exists(man_p):
            return self.st.hdris
        man = json.load(open(man_p))["hdri"]
        out = [p for p in self.st.hdris
               if set(man.get(os.path.basename(p)[:-4], {}).get("categories") or []) & {"outdoor", "skies"}
               and "indoor" not in (man.get(os.path.basename(p)[:-4], {}).get("categories") or [])]
        return out or self.st.hdris

    def _load_props(self, n=40, max_tris=80000):
        """Resident CC0 props (real scale; sizes from the parsed geometry)."""
        rng = random.Random(self.rng.randrange(1 << 30))
        pool = [p for p in self.props_all if (p.get("tris") or 0) <= max_tris]
        rng.shuffle(pool)
        self.props = []
        for p in pool[:n]:
            try:
                parts, pts = load_gltf(p["path"])
                m = self.st.r.mesh(parts, pts, name="prop:" + p["id"])
                m.entry = p
                self.props.append(m)
            except Exception as ex:  # noqa: BLE001
                print("prop load failed", p["id"], repr(ex), flush=True)

    def _queue_map(self, split):
        if not self.map_order[split]:
            self.map_order[split] = self.maps[split][:]
            self.rng.shuffle(self.map_order[split])
        e = self.map_order[split].pop()
        self.map_next[split] = (e, self.map_pool.submit(load_gltf, e["glb"]))

    def _map(self, split):
        cur = self.cur_map.get(split)
        if cur is not None and cur["left"] > 0:
            return cur
        if cur is not None:
            self.st.r.release_mesh(cur["mesh"])
            self.cur_map.pop(split)
        for _ in range(len(self.maps[split]) + 1):
            e, fut = self.map_next[split]
            self._queue_map(split)
            try:
                parts, pts = fut.result()
                mesh = self.st.r.mesh(parts, pts, name="map:" + e["id"])
                walk = Walk(e["walk"])
                t0 = time.time()
                col = Collide(parts)
                print(f"map {e['id']}: collision soup {col.n_tris} tris in {time.time() - t0:.1f}s",
                      flush=True)
            except Exception as ex:  # noqa: BLE001
                print("map load failed", e["id"], repr(ex), flush=True)
                continue
            mesh.entry = e
            self.cur_map[split] = {"entry": e, "mesh": mesh, "walk": walk, "col": col, "left": self.fpm}
            print(f"map {split}: {e['id']} ({e.get('tris')} tris, {len(walk.p)} walk pts)  vram {proc_vram_mb()} MB",
                  flush=True)
            return self.cur_map[split]
        raise RuntimeError("no loadable map for split " + split)

    def gpu_guard(self, limit_mb=2700):
        used = proc_vram_mb()
        if used is None or used < limit_mb:
            return False
        st = self.st
        st.r.release()
        new = Studio(st.w, st.h, flat=st.cache.flat, normals=st.normals, budget_mb=st.cache.budget // 2 ** 20)
        new.rng = st.rng
        self.st = new
        self.cur = None
        self.cur_map = {}
        self._load_props()
        print(f"gpu guard: {used} MB -> context recreated ({proc_vram_mb()} MB)", flush=True)
        return True

    def _rej(self, why):
        self.rejected += 1
        self.stats["reject"][why] = self.stats["reject"].get(why, 0) + 1

    # ---------------------------------------------------------------- one frame
    def next(self):
        while True:
            if self.left <= 0 or self.cur is None or mesh_key(self.cur) not in self.st.cache.m:
                if not self._advance():
                    continue
            e, rng = self.cur, self.rng
            split = e.get("split", "train")
            if not self.maps.get(split):
                split = "train"
            try:
                cm = self._map(split)
            except RuntimeError as ex:
                print(repr(ex), flush=True)
                self.left = 0
                continue
            n = rng.choices([1, 2, 3, 4, 5], [0.34, 0.26, 0.2, 0.12, 0.08])[0]
            pool_m = [m.entry for m in self.st.cache.resident(e.get("split", "train")) if m.entry["id"] != e["id"]]
            ents = [e] + rng.sample(pool_m, min(n - 1, len(pool_m)))
            try:
                res = self.scene(ents, cm, pool_m)
            except Exception as ex:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print("scene error", e["id"], cm["entry"]["id"], repr(ex), flush=True)
                res = None
            if res is None:
                cm["fails"] = cm.get("fails", 0) + 1
                if cm["fails"] > 60 and cm["fails"] > 3 * (self.fpm - cm["left"]):  # map too hard to stage: next
                    print(f"map {cm['entry']['id']}: {cm['fails']} rejects, skipped", flush=True)
                    cm["left"] = 0
                continue
            self.left -= 1
            cm["left"] -= 1
            out, meta, q = res
            self.n_frames += 1
            self.n_occ += int(meta["occluded"])
            return meta.pop("_ents"), out, meta, q

    def _capsule_free(self, c, col):
        """Never inside walls: static models -> a slim vertical body core; posed models -> their posed bone capsules
        (radius x 0.8, so limbs resting on the floor / a ledge are not hits) and, for box seats, the seat box."""
        self.stats["capsule_tests"] += 1
        if col is None:
            return True
        caps = world_capsules(c["mesh"], c["M"], c["s"]) if getattr(c["mesh"], "pose", None) else None
        if caps is None:
            hit = col.capsule_hits(*char_capsule(c))
        else:
            if (c["mesh"].pose or {}).get("prop") and c.get("seat") != "box":
                caps = caps[:-1]  # ledge seat: the pose's seat box is the ledge itself
            # bone capsules are fatter than the soles (most models' foot capsules reach below the mesh's lowest
            # point): keep every capsule's tested surface >= 2 cm above the character's own floor level
            caps = caps.copy()
            lo_y = c["y"] + 0.8 * caps[:, 6] + 0.02
            caps[:, 1] = np.maximum(caps[:, 1], lo_y)
            caps[:, 4] = np.maximum(caps[:, 4], lo_y)
            hit = col.capsules_hit(caps, shrink=0.8)
        if hit:
            self.stats["capsule_hits"] += 1
            if os.environ.get("DBG_CAPS") and self.stats["capsule_hits"] % 500 == 1:
                print("HIT", c["entry"]["id"], pose_cat(getattr(c["mesh"], "pose", None)), c.get("seat"),
                      None if caps is None else [k for k, q in enumerate(caps) if col.capsules_hit(q[None], 0.8)],
                      None if caps is None else caps.round(2).tolist()[:3], c["x"], c["y"], c["z"], flush=True)
        return not hit

    @staticmethod
    def _apart(c, chars):
        """Characters keep their footprints apart; posed pairs must also keep their bone capsules apart."""
        for o in chars:
            if math.hypot(c["x"] - o["x"], c["z"] - o["z"]) < 0.9 * (c["rad"] + o["rad"]):
                if c.get("caps") is None or o.get("caps") is None or capsule_gap(c["caps"], o["caps"]) < 0.02:
                    return False
        return True

    def _new_char(self, m, x, h, p, lift, yaw, seat=None):
        s = model_scale(m, h)
        foot = min(0.5 * s * max(float(m.hi[0] - m.lo[0]), float(m.hi[2] - m.lo[2])), 0.45 * h)
        c = {"mesh": m, "entry": x, "x": float(p[0]), "y": float(p[1]) + lift, "z": float(p[2]),
             "ground": float(p[1]), "lift": lift, "h": h, "ph": s * float(m.hi[1] - m.lo[1]), "s": s,
             "rad": max(0.18, min(foot, 0.42)), "foot": foot, "yaw": yaw, "seat": seat,
             "off": (0.0, 0.0) if seat == "ledge" else (0.5 * float(m.lo[0] + m.hi[0]) * s,
                                                         0.5 * float(m.lo[2] + m.hi[2]) * s)}
        self._char_M(c)
        return c

    def _ledge_seat(self, rng, m, x, h_nom, walk, col, near, chars):
        """Sit a posed character with a seat box on a map ledge (seat-height step found by the converter): the
        box top at the ledge top, its front at the ledge edge, facing away from the ledge; the height is chosen
        (1.3-1.95 m) so the pose's seat height is 0.01-0.3 m below the ledge height: feet on or above the floor."""
        if col is None or not len(walk.seats):
            return None
        pose = m.pose
        pr = pose["prop"]
        cx, cy, cz = pr["center"]
        hx, hy, hz = pr["half"]
        top = cy + hy
        rest = pose.get("rest_height") or float(m.hi[1] - m.lo[1])
        if top <= 0.05:
            return None
        ks = np.arange(len(walk.seats))
        if near is not None:
            d = np.hypot(walk.seats[:, 0] - near[0], walk.seats[:, 2] - near[2])
            ks = ks[(d <= 1.5 + 0.9 * max(1, len(chars))) & (np.abs(walk.seats[:, 1] - near[1]) <= 1.2)]
        ks = list(ks)
        rng.shuffle(ks)
        for k in ks[:25]:
            sp = walk.seats[k].astype(np.float64)
            d = walk.seat_dir[k].astype(np.float64)
            d[1] = 0
            if np.linalg.norm(d) < 1e-6:
                continue
            d /= np.linalg.norm(d)
            edge = None
            for t in np.arange(0.05, 1.5, 0.05):
                q = sp + d * t
                g = col.ground_at(q[0], q[2], sp[1] + 0.3, sp[1] - 1.0)
                if g is None or g < sp[1] - 0.25:
                    edge = sp + d * (t - 0.05)
                    break
            if edge is None:
                continue
            q = edge + d * 0.4
            floor = col.ground_at(q[0], q[2], sp[1] - 0.25, sp[1] - 1.0)
            if floor is None:
                continue
            ledge_h = sp[1] - floor
            if not 0.3 <= ledge_h <= 0.7:
                continue
            # seat height s * top between the ledge height and 0.3 m below it (feet resting or dangling)
            h_lo, h_hi = max(1.3, (ledge_h - 0.3) * rest / top), min(1.95, (ledge_h - 0.01) * rest / top)
            if h_lo > h_hi:
                continue
            h = rng.uniform(h_lo, h_hi)
            s = h / rest
            yaw = math.atan2(d[0], d[2])
            front = (cz + hz) * s  # the seat box front (model +Z = facing) flush with the ledge edge
            o = edge - d * front
            o[1] = sp[1] - s * top
            c = self._new_char(m, x, h, o, 0.0, yaw, seat="ledge")
            c["ground"] = float(floor)
            c["caps"] = world_capsules(m, c["M"], s)
            if c["caps"] is not None:
                c["caps"] = c["caps"][:-1]
            if not self._apart(c, chars) or not self._capsule_free(c, col):
                continue
            return c
        return None

    def place_chars(self, rng, ents, walk, col=None, lift_p=None):
        lift_p = LIFT_P if lift_p is None else lift_p
        meshes = [self.st.cache.get(x) for x in ents]
        base_h = rng.uniform(1.5, 1.8)
        hs = [base_h * rng.uniform(0.9, 1.1) for _ in meshes]
        good = np.nonzero((walk.clear >= 0.45) & (walk.head >= 2.3))[0]
        if good.size == 0:
            return None
        anchor = None
        chars = []
        for m, h, x in zip(meshes, hs, ents):
            pose = getattr(m, "pose", None) or {}
            if pose.get("prop"):  # sitting pose: a map ledge near the group, else its own box seat on the floor
                c = self._ledge_seat(rng, m, x, h, walk, col, anchor, chars)
                if c is not None:
                    chars.append(c)
                    if anchor is None:
                        near = walk.around((c["x"], c["ground"], c["z"]), 0.0, 2.5, dy=0.6)
                        if near.size == 0:
                            return None
                        anchor = walk.p[near[np.argmin(np.hypot(walk.p[near, 0] - c["x"], walk.p[near, 2] - c["z"]))]]
                    self.stats["seat_ledge"] = self.stats.get("seat_ledge", 0) + 1
                    continue
            if anchor is None:
                anchor = walk.p[rng.choice(good)]
            seat = "box" if pose.get("prop") else None
            s = model_scale(m, h)
            ph = s * float(m.hi[1] - m.lo[1])
            foot = min(0.5 * s * max(float(m.hi[0] - m.lo[0]), float(m.hi[2] - m.lo[2])), 0.45 * h)
            rad = max(0.18, min(foot, 0.42))
            # ~10 % of characters float 0.2-1.5 m above the floor (jump / fall look)
            lift = rng.uniform(0.2, 1.5) if (rng.random() < lift_p and not seat) else 0.0
            cand = walk.around(anchor, 0.0, 1.2 + 0.9 * len(ents), min_clear=rad, min_head=ph + lift + 0.15, dy=1.0)
            if lift and cand.size == 0:
                lift = 0.0
                cand = walk.around(anchor, 0.0, 1.2 + 0.9 * len(ents), min_clear=rad, min_head=ph + 0.15, dy=1.0)
            cand = list(cand)
            rng.shuffle(cand)
            yaw = rng.uniform(-math.pi, math.pi)
            new = None
            for i in cand[:120]:
                c = self._new_char(m, x, h, walk.p[i], lift, yaw, seat=seat)
                c["caps"] = world_capsules(m, c["M"], c["s"])
                if not self._apart(c, chars):
                    continue
                if self._capsule_free(c, col):  # never inside walls / ledges of the final map mesh
                    new = c
                    break
            if new is None:
                if not chars:
                    return None
                continue
            if seat:
                self.stats["seat_box"] = self.stats.get("seat_box", 0) + 1
            chars.append(new)
        if len(chars) > 1 and rng.random() < 0.5:  # conversation: everyone (not seated) faces the group centre
            gx, gz = np.mean([c["x"] for c in chars]), np.mean([c["z"] for c in chars])
            for k, c in enumerate(chars):
                if c.get("seat") == "ledge":
                    continue
                old = c["yaw"], c["M"], c.get("caps")
                c["yaw"] = math.atan2(gx - c["x"], gz - c["z"]) + rng.uniform(-0.5, 0.5)
                self._char_M(c)
                c["caps"] = world_capsules(c["mesh"], c["M"], c["s"])
                if not self._apart(c, chars[:k] + chars[k + 1:]) or not self._capsule_free(c, col):
                    c["yaw"], c["M"], c["caps"] = old
        return chars

    @staticmethod
    def _char_M(c):
        # model faces +Z with feet at y=0; centre its footprint on the spot, then turn
        c["M"] = trans((c["x"], c["y"], c["z"])) @ rot_y(c["yaw"]) @ trans((-c["off"][0], 0, -c["off"][1])) @ scale(c["s"])

    def place_props(self, rng, walk, chars, k):
        out = []
        if not self.props or k <= 0:
            return out
        cx, cy, cz = np.mean([c["x"] for c in chars]), chars[0]["ground"], np.mean([c["z"] for c in chars])
        for _ in range(k):
            m = rng.choice(self.props)
            ext = m.hi - m.lo
            r = 0.5 * float(max(ext[0], ext[2]))
            if r > 1.2:
                continue
            cand = list(walk.around((cx, cy, cz), 0.5, 5.0, min_clear=0.7 * r, min_head=float(ext[1]) + 0.05, dy=1.5))
            rng.shuffle(cand)
            for i in cand[:60]:
                p = walk.p[i]
                if all(math.hypot(p[0] - c["x"], p[2] - c["z"]) >= r + c["rad"] + 0.05 for c in chars) and \
                        all(math.hypot(p[0] - o["x"], p[2] - o["z"]) >= r + o["r"] for o in out):
                    out.append(self._prop_obj(rng, m, p, r))
                    break
        return out

    @staticmethod
    def _prop_obj(rng, m, p, r):
        yaw = rng.uniform(-math.pi, math.pi)
        cx, cz = 0.5 * float(m.lo[0] + m.hi[0]), 0.5 * float(m.lo[2] + m.hi[2])
        M = trans((p[0], p[1] - float(m.lo[1]), p[2])) @ rot_y(yaw) @ trans((-cx, 0, -cz))
        return {"mesh": m, "M": M, "iid": 0, "lit": 1, "x": float(p[0]), "z": float(p[2]), "r": r,
                "id": m.entry["id"]}

    # ---------------------------------------------------------------- cameras
    def camera(self, rng, mode, chars, walk, aspect):
        """-> (eye, target, hfov, info) or None. The eye is always in free space."""
        t = rng.randrange(len(chars))
        c = chars[t]
        head = np.array([c["x"], c["y"] + 0.92 * c["ph"], c["z"]])
        chest = np.array([c["x"], c["y"] + 0.7 * c["ph"], c["z"]])
        if mode == "fp":
            far = rng.choice([3.5, 5.0, 6.5]) if self._want_big else rng.choice([5.0, 8.0, 12.0])
            cand = list(walk.around(chest, 1.5, far, min_clear=0.25, min_head=1.9, dy=4.0))
            rng.shuffle(cand)
            for i in cand[:40]:
                p = walk.p[i]
                eye = p + np.array([0, rng.uniform(1.5, 1.8), 0])
                if not walk.free(eye, below=0.5):
                    continue
                aim = chest + np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.3), rng.uniform(-0.3, 0.3)])
                return eye, aim, rng.uniform(70, 100), {"target_char": t}
            return None
        if mode == "tp":
            if len(chars) < 2:
                return None
            pl = rng.choice([i for i in range(len(chars)) if i != t])
            P = chars[pl]
            fwd = np.array([c["x"] - P["x"], 0, c["z"] - P["z"]])
            if np.linalg.norm(fwd) < 0.3:
                return None
            fwd /= np.linalg.norm(fwd)
            if P.get("seat") != "ledge":  # the player looks toward the target (if still free of walls)
                old = P["yaw"], P["M"], P.get("caps")
                P["yaw"] = math.atan2(fwd[0], fwd[2]) + rng.uniform(-0.3, 0.3)
                self._char_M(P)
                P["caps"] = world_capsules(P["mesh"], P["M"], P["s"])
                others = [o for o in chars if o is not P]
                if not self._apart(P, others) or not self._capsule_free(P, getattr(self, "_col", None)):
                    P["yaw"], P["M"], P["caps"] = old
            right = np.array([fwd[2], 0, -fwd[0]])
            for _ in range(12):
                d = rng.uniform(2.0, 4.0)
                eye = np.array([P["x"], P["y"] + P["ph"] + rng.uniform(0.1, 0.6), P["z"]]) - fwd * d + \
                    right * rng.choice([-1, 1]) * rng.uniform(0.35, 0.8)
                if walk.free(eye, below=0.5):
                    return eye, chest + np.array([0, rng.uniform(-0.3, 0.2), 0]), rng.uniform(65, 95), \
                        {"target_char": t, "player": pl}
            return None
        # orbit framings around the target character (studio framing, height-limited elevations)
        framing = {"close": "close", "medium": "medium", "full": "full"}[mode]
        for _ in range(15):
            hfov = rng.uniform(40, 80)
            az = rng.uniform(0, 2 * math.pi)
            el = math.radians(rng.uniform(-10, 30))
            f = rng.uniform(0.45, 0.85)
            eye, target, V, fovy, st = frame_camera(rng, [{**c}], framing, None, f, hfov, aspect, az, el)
            if st["zmin"] < 0.15 or not walk.free(eye, margin=0.1, below=0.2):
                continue
            return eye, target, hfov, {"target_char": t, "framing": framing}
        return None

    def occluder(self, rng, eye, chars, t, walk, pool_m, col=None):
        """Put a prop or another character on the line of sight to character t (partly covering it)."""
        c = chars[t]
        tgt = np.array([c["x"], c["ground"], c["z"]])
        v = tgt - eye
        v[1] = 0
        dist = float(np.linalg.norm(v))
        if dist < 1.2:
            return None
        v /= dist
        side = np.array([v[2], 0, -v[0]])
        use_char = pool_m and rng.random() < 0.45
        eye_rel = float(eye[1] - c["ground"])
        for _ in range(16):
            fr = rng.uniform(0.45, 0.85)
            # the camera looks down on the floor: an occluder at fraction fr of the way reaches the target's height y
            # on screen only if it is eye_rel * (1 - fr) + y * fr tall -> cover the target up to 30-75 % of its height
            need = eye_rel * (1 - fr) + (c["y"] - c["ground"] + rng.uniform(0.3, 0.75) * c["ph"]) * fr
            # lateral offset chosen in the target's plane, then scaled to the occluder's distance (perspective):
            # the occluder's centre projects 0-0.9 target widths beside the target centre -> partial cover
            off = fr * rng.choice([-1, 1]) * rng.uniform(0.0, 0.9) * 2 * c["rad"]
            q = eye + v * dist * fr + side * off
            q[1] = c["ground"]
            # the exact spot q is usable when it lies inside a nearby walk point's free disc (walk points are
            # subsampled on big maps, so snapping to the nearest one would move the occluder off the sight line)
            near = walk.around(q, 0.0, 2.0, dy=1.5)
            if near.size == 0:
                continue
            dq = np.hypot(walk.p[near, 0] - q[0], walk.p[near, 2] - q[2])
            slack = walk.clear[near] - dq
            k = int(np.argmax(slack))
            if slack[k] < 0.2:
                continue
            i = int(near[k])
            p = np.array([q[0], walk.p[i, 1], q[2]])
            room = float(slack[k])  # free radius around q
            if use_char:
                x = rng.choice(pool_m)
                m = self.st.cache.get(x)
                if (getattr(m, "pose", None) or {}).get("prop"):  # seated poses need a seat: not as occluders
                    continue
                h = c["h"] * rng.uniform(0.92, 1.08)
                oc = self._new_char(m, x, h, p, 0.0, rng.uniform(-math.pi, math.pi))
                oc["caps"] = world_capsules(m, oc["M"], oc["s"])
                if room < oc["rad"] or walk.head[i] < oc["ph"] + 0.1 or \
                        math.hypot(p[0] - eye[0], p[2] - eye[2]) < oc["rad"] + 0.4:
                    continue
                if not self._apart(oc, chars) or not self._capsule_free(oc, col):
                    continue
                return "char", oc
            tall = [m for m in self.props if need <= float(m.hi[1] - m.lo[1]) <= need + 0.6
                    and 0.5 * float(max(m.hi[0] - m.lo[0], m.hi[2] - m.lo[2])) <= 1.0]
            if not tall:
                use_char = bool(pool_m)  # no prop of the right height: another character instead
                continue
            m = rng.choice(tall)
            r = 0.5 * float(max(m.hi[0] - m.lo[0], m.hi[2] - m.lo[2]))
            if room < 0.6 * r or walk.head[i] < float(m.hi[1] - m.lo[1]) + 0.05 or math.hypot(p[0] - eye[0], p[2] - eye[2]) < r + 0.4:
                continue
            if any(math.hypot(p[0] - o["x"], p[2] - o["z"]) < r + o["rad"] for o in chars):
                continue
            return "prop", self._prop_obj(rng, m, p, r)
        return None

    def scene(self, ents, cm, pool_m):
        rng, st, walk = self.rng, self.st, cm["walk"]
        aspect = st.w / st.h
        self.st.cache.pinned = {mesh_key(x) for x in ents} | {mesh_key(x) for x in pool_m}
        self._col = cm.get("col")
        chars = self.place_chars(rng, ents, walk, cm.get("col"))
        if chars is None:
            self._rej("place")
            return None
        mode = rng.choices(["fp", "tp", "close", "medium", "full"], [0.3, 0.25, 0.15, 0.15, 0.15])[0]
        if mode == "tp" and len(chars) < 2:
            mode = "fp"
        self._want_big = rng.random() < BIG_P
        cam = self.camera(rng, mode, chars, walk, aspect)
        if cam is None and mode != "fp":
            mode = "fp"
            cam = self.camera(rng, mode, chars, walk, aspect)
        if cam is None:
            self._rej("camera")
            return None
        eye, target, hfov, cinfo = cam
        cinfo["want_big"] = self._want_big
        t = cinfo["target_char"]
        clutter = self.place_props(rng, walk, chars, rng.choices([0, 1, 2, 3, 4, 5], [0.2, 0.2, 0.2, 0.15, 0.15, 0.1])[0])
        # occluders: adaptive probability so the share of partly hidden characters stays near the target
        p_occ = float(np.clip(self.occ_target + 2.0 * (self.occ_target - self.n_occ / max(1, self.n_frames)), 0.1, 0.8))
        occ_kind = None
        if mode not in ("close",) and rng.random() < p_occ:
            self.stats["occ_try"] = self.stats.get("occ_try", 0) + 1
            o = self.occluder(rng, eye, chars, t, walk, pool_m, cm.get("col"))
            if o is not None:
                self.stats["occ_placed"] = self.stats.get("occ_placed", 0) + 1
                occ_kind = o[0]
                if o[0] == "char":
                    chars.append(o[1])
                else:
                    clutter.append(o[1])
        self.st.cache.pinned = set()
        V = look_at(eye, target)
        fovy = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) / aspect))
        allp = np.concatenate([xform(c["M"], c["mesh"].points.astype(np.float64)) for c in chars], 0)
        if float(np.linalg.norm(allp - eye, axis=1).min()) < 0.15:  # eye inside / grazing a character
            self._rej("near_char")
            return None
        near = 0.05
        P = perspective(fovy, aspect, near, FAR)
        # lighting: the map's sun (60 %) or a random one
        light = st.lighting()
        light["shading"] = rng.choices([0, 1, 2, 3], [0.08, 0.3, 0.27, 0.35])[0]
        ml = light_from_map(cm["entry"].get("light_environment"), rng) if rng.random() < 0.6 else None
        if ml is not None:
            L, lc, ac = ml
            light.update({"L": tuple(L), "light_col": tuple(lc), "amb_col": tuple(ac),
                          "shadow_col": tuple(np.clip(ac + lc * rng.uniform(0.2, 0.45), 0, 1.2))})
        outline = rng.random() < 0.45
        ow = rng.uniform(0.8, 2.2) * st.h / 1080 if outline else 0.0
        oc = tuple(np.array([rng.uniform(0.1, 0.4)] * 3))
        objs = [{"mesh": cm["mesh"], "M": np.eye(4), "iid": 0, "lit": 1}]
        sky = None
        if self.skies:
            sky = rng.choice(self.skies)
            objs.append(st._obj(st._sphere, trans(eye) @ rot_y(rng.uniform(0, 2 * math.pi)) @ scale(DOME_R),
                                st.tex(sky), lit=0))
            objs[-1]["iid"] = SKY_IID
        # props get temporary ids PROP_IID.. (so hiding by props is not blamed on the map); 0 in the written mask
        objs += [{"mesh": o["mesh"], "M": o["M"], "iid": PROP_IID + min(k, 40), "lit": 1} for k, o in enumerate(clutter)]
        boxes = [c for c in chars if c.get("seat") == "box"]
        if boxes:  # box seats under sitting poses without a map ledge (scene geometry, 0 in the written mask)
            for o in st.props(boxes)[0]:
                o["iid"] = SEAT_IID
                objs.append(o)
        for i, c in enumerate(chars):
            objs.append({"mesh": c["mesh"], "M": c["M"], "iid": i + 1, "outline": ow, "outline_col": oc, "lit": 1})
        out = st.r.render(objs, V, P, light, normals=st.normals)
        raw_iid = out["iid"]
        skym = raw_iid == SKY_IID
        z = out["z"].copy()
        z[skym] = 0.0
        iid = raw_iid.copy()
        iid[iid >= SEAT_IID] = 0
        out["z"], out["iid"] = z, iid
        # exact per-character visibility: each character rendered alone (unhidden silhouette) vs the full frame
        cobj = [o for o in objs if 0 < o["iid"] < SEAT_IID]
        full = np.zeros(len(cobj), np.int64)
        sunk = np.zeros(len(cobj))
        sunk_prop = np.zeros(len(cobj))
        for k, o in enumerate(cobj):
            so = st.r.render([o], V, P, light, normals=False)
            S = so["iid"] == o["iid"]
            full[k] = int(S.sum())
            if full[k]:
                # sinking check: silhouette pixels covered by MAP geometry (not a prop / character) that lies less
                # than 0.4 m in front of the character = ground or a wall cutting into the body
                # (by design: never inside walls) -> the same test against the clutter / occluder props
                close = S & (out["z"] > 0) & (so["z"] - out["z"] < 0.4)
                sunk[k] = (close & (raw_iid == 0)).sum() / full[k]
                sunk_prop[k] = (close & (raw_iid >= PROP_IID) & (raw_iid != SKY_IID)).sum() / full[k]
        seen = np.bincount(iid.ravel(), minlength=len(chars) + 1)[1:len(chars) + 1]
        occl = [None if f == 0 else round(1.0 - s / f, 3) for s, f in zip(seen, full)]
        q = map_qc(z, iid, len(chars), near)
        q["sunk_max"] = round(float(sunk.max()), 4) if len(sunk) else 0.0
        q["sunk_prop_max"] = round(float(sunk_prop.max()), 4) if len(sunk) else 0.0
        if full[t] < 200 or seen[t] < 0.25 * full[t]:
            self._rej("target_hidden")
            return None
        if any(s > 0.03 and f >= 150 for s, f in zip(sunk, full)):
            self._rej("sunk")
            return None
        if any(s > 0.03 and f >= 150 for s, f in zip(sunk_prop, full)):
            self._rej("in_prop")
            return None
        if not map_qc_ok(q):
            self._rej("qc")
            return None
        from .contrast import frame_ok
        c_ok, q["contrast_low"] = frame_ok(out["rgb"], iid)
        if not c_ok:  # a character lost in the background colour (RGB cannot show what the mask says)
            self._rej("low_contrast")
            return None
        tgt_rows = np.nonzero((iid == t + 1).any(1))[0]
        tgt_h = float(tgt_rows.max() - tgt_rows.min() + 1) / st.h if tgt_rows.size else 0.0
        if cinfo.get("want_big") and tgt_h < 0.15:
            self._rej("small")
            return None
        occluded = any(o is not None and 0.1 <= o <= 0.9 and fv >= 300 for o, fv in zip(occl, full))
        self.stats["modes"][mode] = self.stats["modes"].get(mode, 0) + 1
        self.stats["chars"] += len(chars)
        self.stats["lifted"] += sum(c.get("lift", 0) > 0 for c in chars)
        e = cm["entry"]
        views = []
        for c in chars:
            d = np.array([c["x"], c["y"] + 0.6 * c["h"], c["z"]]) - eye
            az = (math.degrees(math.atan2(-d[0], -d[2]) - c["yaw"])) % 360  # camera azimuth in the model frame
            el = math.degrees(math.atan2(-d[1], math.hypot(d[0], d[2])))
            views.append({"model": c["entry"]["id"], "azimuth": round(az, 1), "elevation": round(el, 1),
                          "yaw": round(math.degrees(c["yaw"]), 1), "height_m": round(c["h"], 3),
                          "dist_m": round(float(np.linalg.norm(d)), 2),
                          "lift_m": round(float(c.get("lift", 0.0)), 2), "seat": c.get("seat"),
                          "pose_cat": pose_cat(getattr(c["mesh"], "pose", None)), **pose_tags(c["mesh"])})
        ndc_h = None
        if seen[t] > 0:
            ys = np.nonzero((iid == t + 1).any(1))[0]
            ndc_h = round(float(ys.max() - ys.min() + 1) / st.h, 3)
        meta = {"n_chars": len(chars), "framing": mode, "focus": t, "fov": round(fovy, 2), "hfov": round(hfov, 2),
                "near": near, "far": FAR, "char_h": ndc_h, "views": views,
                "camera": {"eye": [round(float(x), 3) for x in eye], "target": [round(float(x), 3) for x in target],
                           "mode": mode, **{k: v for k, v in cinfo.items() if k != "framing"}},
                "shading": ["unlit", "toon", "lambert", "half_lambert"][light["shading"]],
                "light": "map" if ml is not None else "random", "outline_px": round(ow, 2),
                "backdrop": "map", "map_id": e["id"], "map_name": e["map"], "map_split": e["split"],
                "game_src": e["game"], "sky": os.path.basename(sky) if sky else None,
                "pose": views[0].get("pose"), "pose_cat": views[0]["pose_cat"], "pose_clip": views[0].get("pose_clip"),
                "seats": sum(c.get("seat") is not None for c in chars),
                "props": [o["id"] for o in clutter], "occluder": occ_kind, "occlusion": occl, "occluded": occluded,
                "_ents": [c["entry"] for c in chars]}
        return out, meta, q


def map_qc(z, iid, n, near):
    from .studio import frame_qc
    q = frame_qc(z, iid, n)
    valid = z > 0
    q["sky_frac"] = round(float(1 - valid.mean()), 4)
    q["too_close_frac"] = round(float(((z > 0) & (z < 0.1) & (iid == 0)).mean()), 4)
    q["depth_p1_p99"] = [round(float(x), 3) for x in np.percentile(z[valid], [1, 99])] if valid.any() else None
    return q


def map_qc_ok(q):
    return (q["nan"] == 0 and q["sky_frac"] <= 0.85 and q["char_frac"] > 0.004 and q["chars_visible"] >= 1
            and q["too_close_frac"] < 0.05)


def map_record(fid, split, ents, meta, q, pinfo, w, h):
    r = record(fid, split, ents, meta, q, pinfo, w, h, False)
    r.update({"game": "synth-maps", "scene": "map", "map": meta["map_id"], "session": "synth-maps"})
    return r


# ---------------------------------------------------------------------- generation

def user_game_running():
    """A user game is up: a Steam-launched game (SteamLaunch / reaper), a Wine/Proton .exe, or Sober (Roblox)."""
    import glob
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            argv = open(p, "rb").read().split(b"\0")
        except OSError:
            continue
        if not argv or not argv[0]:
            continue
        exe = os.path.basename(argv[0].decode("utf8", "replace").replace("\\", "/")).lower()
        if b"SteamLaunch" in argv or exe == "reaper" or exe.startswith("sober") or \
                (exe.endswith(".exe") and exe not in ("steam.exe", "steamwebhelper.exe", "wineserver.exe",
                                                      "services.exe", "winedevice.exe", "explorer.exe",
                                                      "plugplay.exe", "svchost.exe", "rpcss.exe", "tabtip.exe")):
            return True
    return False


def gen(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(a.out, exist_ok=True)
    models = load_models(a)
    maps = load_map_index(a.maps)
    props = list_props()
    rng = random.Random(a.seed)
    st = Studio(a.w, a.h, seed=a.seed, normals=a.normals, budget_mb=a.model_budget_mb)
    meta_p = os.path.join(a.out, "meta.jsonl")
    done = sum(1 for _ in open(meta_p)) if os.path.exists(meta_p) else 0
    if done:
        rng.seed(a.seed + done)
        st.rng.seed(a.seed + 7 * done)
    write_split(a.out, models, maps)
    print(f"{len(models)} models, {len(maps)} maps ({sum(m['split'] == 'test' for m in maps)} test), {len(props)} "
          f"props; {done} frames already, target {a.frames}", flush=True)
    prod = MapProducer(st, models, maps, props, rng, a.views_per_model, a.frames_per_map, a.occ_target,
                        author_share=a.author_share)
    pool = ProcessPoolExecutor(a.writers)
    pend, t0, n_new, nbytes = [], time.time(), 0, 0
    counts = {"train": 0, "test": 0}
    with open(meta_p, "a") as mf:
        while done < a.frames:
            if n_new % 200 == 0 and disk_free_gb(a.out) < a.min_free_gb:
                print(f"STOP: disk free {disk_free_gb(a.out):.0f} GB < {a.min_free_gb}", flush=True)
                break
            if a.pause_for_games and n_new % 100 == 0 and user_game_running():
                print("user game running: paused", flush=True)
                mf.flush()
                tp = time.time()
                while user_game_running():
                    time.sleep(30)
                t0 += time.time() - tp  # frames/s excludes the pause
                print(f"resumed after {time.time() - tp:.0f}s", flush=True)
            ents, out, meta, q = prod.next()
            split = meta["map_split"]
            pinfo = post_params(rng)
            fid = f"maps-{split}-{done:06d}"
            pend.append(pool.submit(write_frame, (a.out, fid, out["rgb"], out["z"], out["iid"], out.get("normal"),
                                                  pinfo, a.format)))
            mf.write(json.dumps(map_record(fid, split, ents, meta, q, pinfo, a.w, a.h)) + "\n")
            counts[split] += 1
            done += 1
            n_new += 1
            while len(pend) > a.writers * 3:
                nbytes += pend.pop(0).result()
            if n_new % 250 == 0:
                mf.flush()
                el = time.time() - t0
                print(f"{done}/{a.frames}  {n_new / el:.1f} fps  rej {prod.rejected} {prod.stats['reject']}  {counts}  "
                      f"occluded {prod.n_occ / max(1, prod.n_frames):.2f} (tried {prod.stats.get('occ_try', 0)} placed "
                      f"{prod.stats.get('occ_placed', 0)})  modes {prod.stats['modes']}  "
                      f"{nbytes / max(1, n_new - len(pend)) / 2 ** 20:.2f} MB/frame  vram {proc_vram_mb()} MB  "
                      f"free {disk_free_gb(a.out):.0f} GB", flush=True)
    for p in pend:
        nbytes += p.result()
    pool.shutdown()
    prod.close()
    prod.map_pool.shutdown(cancel_futures=True)
    el = time.time() - t0
    print(f"done: {n_new} new frames in {el:.0f}s ({n_new / max(el, 1e-6):.1f} fps), "
          f"{nbytes / max(1, n_new) / 2 ** 20:.2f} MB/frame, rejected {prod.rejected}, stats {prod.stats}, "
          f"occluded {prod.n_occ / max(1, prod.n_frames):.2f}", flush=True)
    tries = n_new + prod.rejected
    json.dump({"frames": n_new, "fps": round(n_new / max(el, 1e-6), 2), "rejected": prod.rejected,
               "reject_rate": round(prod.rejected / max(1, tries), 3),
               "reject_rate_sunk_or_in_prop": round((prod.stats["reject"].get("sunk", 0) +
                                                     prod.stats["reject"].get("in_prop", 0)) / max(1, tries), 3),
               "capsule_spot_reject_rate": round(prod.stats["capsule_hits"] / max(1, prod.stats["capsule_tests"]), 3),
               **prod.stats}, open(os.path.join(a.out, f"gen_stats_{int(time.time())}.json"), "w"), indent=1)


def write_split(out, models, maps):
    sp = {"by": "map (synthetic studio on game maps)",
          "rule": "per-frame 'split' = the map's split (map-level hold-out: GMod split_plan test maps + ~10 % of map "
                  "families; maps another dataset trains on stay train); test maps only show test models",
          "test_maps": sorted(m["id"] for m in maps if m["split"] == "test"),
          "train_maps": sorted(m["id"] for m in maps if m["split"] == "train"),
          "test_models": sorted(m["id"] for m in models if m.get("split") == "test"), "done": True}
    json.dump(sp, open(os.path.join(out, "split.json"), "w"), indent=0)


# ---------------------------------------------------------------------- sheet / qc

def sheet(a):
    import cv2
    root = a.data
    recs = [json.loads(l) for l in open(os.path.join(root, "meta.jsonl"))]
    recs = [r for r in recs if os.path.exists(os.path.join(root, r["id"] + "_mask.png"))]
    rng = random.Random(a.seed)
    pick, seen_maps = [], set()
    keys = [("fp", False), ("tp", False), ("close", False), ("medium", False), ("full", False), ("fp", True),
            ("tp", True), ("medium", True)] * 2
    for i, (mode, occ) in enumerate(keys):
        want_split = "test" if i in (5, 13) else None
        c = [r for r in recs if r["framing"] == mode and bool(r.get("occluded")) == occ and r["map"] not in seen_maps
             and (want_split is None or r["split"] == want_split)]
        if not c:
            c = [r for r in recs if r["framing"] == mode and r not in pick]
        if c:
            r = rng.choice(c)
            pick.append(r)
            seen_maps.add(r["map"])
    tw, th = 480, 270
    rows = []
    for r in pick[:16]:
        s = os.path.join(root, r["id"])
        rgb = read_rgb(s)
        inv = read_invdepth(s)
        val = cv2.imread(s + "_valid.png", 0) > 0
        m = cv2.imread(s + "_mask.png", 0)
        tiles = [cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
                 for t in (rgb, colour_depth(inv, val), colour_mask(m))]
        occ = max([o for o in r.get("occlusion") or [] if o is not None] or [0])
        lab = f"{r['map_name']} {r['framing']} n={r['n_chars']} {'occ%.0f%%' % (100 * occ) if r.get('occluded') else ''} {r['split']}"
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
    from collections import Counter
    root = a.data
    recs = [json.loads(l) for l in open(os.path.join(root, "meta.jsonl"))]

    def have(s):
        return has_rgb(s) and has_invdepth(s) and os.path.exists(s + "_valid.png") and os.path.exists(s + "_mask.png")
    missing = sum(not have(os.path.join(root, r["id"])) for r in recs)
    rng = random.Random(0)
    bad = 0
    for r in rng.sample(recs, min(300, len(recs))):
        d = read_invdepth(os.path.join(root, r["id"]), mmap=False)
        bad += int(d is None or not np.isfinite(d).all() or (d < 0).any() or (d > 0).mean() < 0.15)
    tr_maps = {r["map"] for r in recs if r["split"] == "train"}
    te_maps = {r["map"] for r in recs if r["split"] == "test"}
    tr_mod = {m["id"] for r in recs if r["split"] == "train" for m in r["models"]}
    te_mod = {m["id"] for r in recs if r["split"] == "test" for m in r["models"]}
    holes = [h for r in recs for h in r["qc"]["holes"] if h is not None]
    sky = np.array([r["qc"]["sky_frac"] for r in recs])
    cf = np.array([r["qc"]["char_frac"] for r in recs])
    d99 = np.array([r["qc"]["depth_p1_p99"][1] for r in recs if r["qc"].get("depth_p1_p99")])
    rep = {
        "frames": len(recs), "split": dict(Counter(r["split"] for r in recs)),
        "maps_train": len(tr_maps), "maps_test": len(te_maps), "map_overlap_train_test": len(tr_maps & te_maps),
        "models_train": len(tr_mod), "models_test": len(te_mod), "model_overlap_train_test": len(tr_mod & te_mod),
        "frames_by_game": dict(Counter(r["game_src"] for r in recs)),
        "by_author": dict(Counter(r["author"] for r in recs)),
        "frames_per_map_min_med_max": [int(x) for x in np.percentile(list(Counter(r["map"] for r in recs).values()),
                                                                      [0, 50, 100])],
        "mode": dict(Counter(r["framing"] for r in recs)), "n_chars": dict(Counter(r["n_chars"] for r in recs)),
        "occluded_frac": round(float(np.mean([bool(r.get("occluded")) for r in recs])), 3),
        "main_char_h_ge_15pct_frac": round(float(np.mean([(r.get("char_h") or 0) >= 0.15 for r in recs])), 3),
        "sunk_max_p99": round(float(np.percentile([r["qc"].get("sunk_max", 0) for r in recs], 99)), 4),
        "in_prop_max_p99": round(float(np.percentile([r["qc"].get("sunk_prop_max", 0) for r in recs], 99)), 4),
        "pose_cat_main": dict(Counter(str(r.get("pose_cat")) for r in recs)),
        "pose_cat_all_chars": dict(Counter(str(v.get("pose_cat")) for r in recs for v in r.get("views", []))),
        "seat_kind_all_chars": dict(Counter(str(v.get("seat")) for r in recs for v in r.get("views", []))),
        "lifted_char_frac": round(float(np.mean([v.get("lift_m", 0) > 0 for r in recs for v in r.get("views", [])])), 3),
        "occluder_kind": dict(Counter(str(r.get("occluder")) for r in recs)),
        "light": dict(Counter(r.get("light") for r in recs)), "shading": dict(Counter(r["shading"] for r in recs)),
        "missing_files": missing, "depth_files_bad_of_300": bad, "nan_frames": sum(r["qc"]["nan"] > 0 for r in recs),
        "sky_frac_p50_p95_max": [round(float(np.percentile(sky, p)), 3) for p in (50, 95, 100)],
        "char_frac_p5_p50_p95": [round(float(np.percentile(cf, p)), 4) for p in (5, 50, 95)],
        "depth_p99_m_p5_p50_p95": [round(float(np.percentile(d99, p)), 1) for p in (5, 50, 95)] if d99.size else None,
        "hole_frac_p50_p95": [round(float(np.percentile(holes, p)), 4) for p in (50, 95)] if holes else None,
    }
    json.dump(rep, open(os.path.join(root, "qc.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--index", default=os.path.join(assets.MODELS, "index.json"))
    g.add_argument("--extra-dir", default=None)
    g.add_argument("--maps", default=os.path.join(MAPS, "index.json"))
    g.add_argument("--out", default=OUT)
    g.add_argument("--frames", type=int, default=10000)
    g.add_argument("--w", type=int, default=1024)
    g.add_argument("--h", type=int, default=576)
    g.add_argument("--views-per-model", type=int, default=6)
    g.add_argument("--frames-per-map", type=int, default=60)
    g.add_argument("--occ-target", type=float, default=0.3)
    g.add_argument("--author-share", default=None,
                   help="optional, e.g. NAME=0.3: share of model loads for named authors (default: uniform over "
                        "models)")
    g.add_argument("--model-budget-mb", type=int, default=500)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--format", choices=["compact", "full"], default="compact")
    g.add_argument("--normals", action="store_true")
    g.add_argument("--writers", type=int, default=5)
    g.add_argument("--min-free-gb", type=float, default=110)
    g.add_argument("--pause-for-games", action="store_true", help="sleep while a user game is running")
    s_ = sub.add_parser("sheet")
    s_.add_argument("out_img")
    s_.add_argument("--data", default=OUT)
    s_.add_argument("--seed", type=int, default=3)
    q = sub.add_parser("qc")
    q.add_argument("--data", default=OUT)
    a = ap.parse_args()
    try:
        cur = os.nice(0)
        if cur < 10:
            os.nice(10 - cur)
    except OSError:
        pass
    {"gen": gen, "sheet": sheet, "qc": qc}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

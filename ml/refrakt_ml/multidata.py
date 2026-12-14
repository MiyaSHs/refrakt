# SPDX-License-Identifier: MIT-0
"""Multi-game training data: dataset discovery + splits, compact disk cache, per-game balanced sampling,
game-frame augmentations (colour, blur, JPEG, resolution, HUD-like overlays).

A dataset dir is `~/.cache/refrakt/datasets/<name>` in the ingest layout (meta.jsonl + per-sample files). It
is *ready* once it has a finished split file:
  split.json / splits.json  {"train": [...], "test": [...]}  (entries: sample ids, maps/scenes or models)
                            optionally {"done": true}; "holdout"/"eval"/"val" are accepted for "test"
  split.txt / test.txt      one test id / map / model per line
or every meta record carries "split": "train"|"test". Built-in fallback: TF2 holds out cp_dustbowl +
pl_badwater (the tf2-v0 protocol). Records whose id, map, scene, session or model is listed as test go to
test, everything else trains.
"""
import io
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .data import DepthSet, _resize, jitter, load_meta, load_sample
from .sample_io import has_rgb

BUILTIN_HOLDOUT = {"tf2": ["cp_dustbowl", "pl_badwater"], "tf2-lora": ["cp_dustbowl", "pl_badwater"]}
SPLIT_FILES = ("split.json", "splits.json", "split.txt", "test.txt")
KEYS = ("id", "map", "scene", "session", "district", "model", "playermodel", "models", "items", "item", "workshop",
        "workshop_ids", "characters")


def _keys(r):
    out = set()
    for k in KEYS:
        v = r.get(k)
        if v is None:
            continue
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if isinstance(x, dict):  # e.g. GMod {"mdl": ..., "item": workshop id}
                out.update(str(x[f]) for f in ("id", "item", "mdl", "name") if x.get(f) is not None)
            else:
                out.add(str(x))
    return out


def _split_spec(root):
    name = os.path.basename(os.path.normpath(root))
    for f in SPLIT_FILES:
        p = os.path.join(root, f)
        if not os.path.exists(p):
            continue
        if f.endswith(".json"):
            try:
                d = json.load(open(p))
            except ValueError:
                return None  # being written
            if d.get("done") is False:
                return None
            test = []
            for k, v in d.items():  # "test", "holdout", "eval", "val", "test_items", "test_maps", "test_models", ...
                if k in ("test", "holdout", "eval", "val") or k.startswith(("test_", "holdout_")):
                    if isinstance(v, dict):  # {"maps": [...], "models": [...]}
                        v = [x for vv in v.values() for x in (vv if isinstance(vv, list) else [vv])]
                    test += v if isinstance(v, list) else [v]
            train = d.get("train", []) or []
            return {"test": set(map(str, test)), "train": set(map(str, train if isinstance(train, list) else []))}
        return {"test": {l.strip() for l in open(p) if l.strip() and not l.startswith("#")}, "train": set()}
    if name in BUILTIN_HOLDOUT:
        return {"test": set(BUILTIN_HOLDOUT[name]), "train": set()}
    return None


def dataset_ready(root):
    if not os.path.exists(os.path.join(root, "meta.jsonl")):
        return False
    if _split_spec(root) is not None:
        return True
    try:  # per-record split field
        with open(os.path.join(root, "meta.jsonl")) as f:
            return "split" in json.loads(f.readline())
    except (ValueError, OSError):
        return False


def clean_record(name, r):
    """Per-frame capture QC. Any game: depth_bad true -> out. GMod: only frames from the fixed depth pass
    (fixv >= 3; older frames missed translucent and some opaque models)."""
    if r.get("depth_bad"):
        return False
    if name.startswith("gmod") and int(r.get("fixv") or 0) < 3:
        return False
    return True


def gmod_ramp(n_clean):
    """GMod share from its clean training-frame count: .15 below 800, .3 below 2000, then .5."""
    return 0.15 if n_clean < 800 else 0.3 if n_clean < 2000 else 0.5


# Frame groups from capture tags (meta.jsonl), each with its own sampling share (when --shares names it) and its
# own held-out eval subset '<dataset>/<group>':
#   void - characters in front of a flat backdrop, no floor (scene=void): flat-background report
#   hero - close, crowded frames of hero character sources (meta "source" = a source tag from the capture's hero
#          list; see HERO_SOURCES). Its eval set is the capture's own model-disjoint hold-out, eval_set=hero-test
#          (load_dataset puts those frames in test, never train).
#   synth - synthetic studio renders (source=synth; the original model author is in "author" / "authors").
#           Exact rendered depth; model-disjoint split per frame (split / eval_set=synth-test). Use it as a share
#           key (synth=0.15) or by dataset name (synth-studio).
#   studio / maps - synth frames on studio-like scenes (synth-studio, synth-posed; scene != map) and every map
#           frame (synth-maps, synth-maps-posed). A frame takes the first group the --shares name, so these
#           coexist with 'synth'.
#   synth-focus / hero-focus - eval only, and only when REFRAKT_FOCUS_AUTHOR names a model author tag: synth and
#           hero-test frames with that author's models get their own report. Sampling stays uniform over authors
#           by design (no author weighting).
# Hero source tags: REFRAKT_HERO_SOURCES=a,b,c (comma list); unset = any single non-synth source tag (frames
# whose models come from several hero sources, 'a+b', stay out of the group).
HERO_SOURCES = tuple(filter(None, os.environ.get("REFRAKT_HERO_SOURCES", "").lower().split(",")))
FOCUS_AUTHOR = os.environ.get("REFRAKT_FOCUS_AUTHOR", "").strip().lower()
# datasets whose GT has flat polygon facets that the smooth-shaded RGB cannot show (low-poly Source characters:
# GMod and TF2);
# train_multi --facet-lowpass / --w-smooth treat their object interiors differently (losses.facet_interior)
FACETED = ("gmod", "tf2")  # Source engine: low-poly characters in both
# datasets whose training samples are not written to the npz cache (2026-12-11: gmod-anime at <= 0.15 share would
# refill ~80 GB; disk is needed for the cp2077 capture). REFRAKT_NOCACHE="" caches everything again.
NOCACHE = set(filter(None, os.environ.get("REFRAKT_NOCACHE", "gmod-anime").split(",")))


def _author(r):
    return str(r.get("author") or "").lower()


def _source(r):
    return str(r.get("source") or "").lower()


def is_hero(r):
    s = _source(r)
    if HERO_SOURCES:
        return s in HERO_SOURCES
    return bool(s) and s != "synth" and "+" not in s


def has_focus_author(r):
    """Frame shows REFRAKT_FOCUS_AUTHOR's models (synth: primary author; gmod: one of the '+'-joined sources)."""
    return bool(FOCUS_AUTHOR) and (_author(r) == FOCUS_AUTHOR or FOCUS_AUTHOR in _source(r).split("+"))


GROUPS = {  # first match wins; scene_groups picks the first group NAMED IN THE SHARES
    "synth-focus": lambda r: _source(r) == "synth" and has_focus_author(r),  # eval only (see above)
    "synth": lambda r: r.get("source") == "synth",
    "studio": lambda r: r.get("source") == "synth" and r.get("scene") != "map",
    "maps": lambda r: r.get("source") == "synth" and r.get("scene") == "map",
    # H onward (2026-12-14): no author weighting - one key for every studio-like synth frame, uniform over frames
    "studio": lambda r: r.get("source") == "synth" and r.get("scene") != "map",
    "void": lambda r: r.get("scene") == "void",
    "hero": is_hero,
}
FLAT_GROUPS = ("void",)  # eval subsets that also report the art-check flat-background score


def frame_group(r):
    for g, f in GROUPS.items():
        if f(r):
            return g
    return None


def share_match(group, key):
    """Does share key `key` apply to sampling group `group`? Tag groups ('gmod-anime/void') match only their own
    key ('void'); dataset groups match the key exactly or as a name prefix ('gmod' -> 'gmod-anime')."""
    if "/" in group:
        return group.rsplit("/", 1)[1] == key
    return group == key or group.startswith(key)


def scene_groups(recs, shares):
    """r['_grp'] = '<dataset>/<group>' for frames whose tag group has its own key in `shares`, else the dataset."""
    for r in recs:
        g = next((k for k, f in GROUPS.items() if k in shares and f(r)), None)  # first group the shares name
        r["_grp"] = f"{r['_ds']}/{g}" if g else r["_ds"]
    return recs


def resolve_shares(targets, counts):
    """targets {prefix: share or 'ramp'}; counts {dataset: clean train frames}. A 'ramp' game gets
    gmod_ramp(count) and the other targets are scaled to fill the rest."""
    ramp = {k for k, v in targets.items() if v == "ramp"}
    fixed = {k: float(v[:-1]) for k, v in targets.items() if isinstance(v, str) and v.endswith("!")}
    if not ramp and not fixed:
        return targets
    # a fixed share whose group has no frames yet (e.g. void before its capture lands) takes nothing
    fixed = {k: v for k, v in fixed.items() if any(share_match(d, k) for d, c in counts.items() if c)}
    out, used = dict(fixed), sum(fixed.values())
    rest = {k: float(v) for k, v in targets.items() if k not in ramp and k not in fixed and v != "ramp"
            and not (isinstance(v, str) and v.endswith("!"))}
    ramped = {}
    for k in ramp:
        n = sum(c for d, c in counts.items() if share_match(d, k))
        ramped[k] = gmod_ramp(n) if n else 0.0
    # fixed + ramp shares must leave >= 25 % to the other games (2026-12-11: hero 0.3! + ggst 0.2! + gmod ramp 0.56
    # summed past 1 and gave negative sampling weights): scale the ramp down to fit
    room = max(0.0, 1.0 - used - (0.25 if rest else 0.0))
    rs = sum(ramped.values())
    for k, v in ramped.items():
        out[k] = v * min(1.0, room / rs) if rs else 0.0
    used += sum(out[k] for k in ramped)
    tot = sum(rest.values()) or 1.0
    for k, v in rest.items():
        out[k] = v / tot * max(0.0, 1.0 - used)
    return out


def load_dataset(root):
    """-> (name, train_recs, test_recs). Only records whose files exist."""
    name = os.path.basename(os.path.normpath(root))
    from .badframes import bad_ids
    bad = bad_ids(name)  # black / no-depth frames found by `python -m refrakt_ml.badframes`
    from .synth.contrast import reject_ids
    bad = bad | reject_ids(name)  # synth characters lost in the backdrop colour (`python -m refrakt_ml.synth.contrast`)
    recs = [r for r in load_meta(root) if r["id"] not in bad and clean_record(name, r)
            and has_rgb(os.path.join(root, r["id"]))]
    spec = _split_spec(root)
    tr, te = [], []
    for r in recs:
        r["_ds"] = name
        if r.get("eval_set") == "hero-test":  # model-disjoint hold-out tagged by the capture: never trained on
            te.append(r)
            continue
        if r.get("split") in ("train", "test", "holdout", "eval", "val"):  # the capture's own per-frame decision wins
            (te if r["split"] in ("test", "holdout", "eval", "val") else tr).append(r)
            continue
        keys = _keys(r)
        if spec and keys & spec["test"]:
            te.append(r)
        elif spec and spec["train"] and not keys & spec["train"]:
            continue  # neither list: unused
        else:
            tr.append(r)
    return name, tr, te


def discover(base, names=None, exclude=("tf2-lora",)):
    """Ready datasets under base (or exactly `names`)."""
    out = []
    for n in sorted(names or os.listdir(base)):
        p = os.path.join(base, n)
        if os.path.isdir(p) and (names or n not in exclude) and dataset_ready(p):
            out.append(p)
    return out


def load_teacher(r, res_h, agree=0.05):
    """-> (teacher (h,w), dmask (h,w)) at the cache resolution: the arbitrated teacher label and where it is
    trusted for edge distillation: teacher weight x (no real depth there, or within `agree` of it)."""
    stem = os.path.join(r["_root"], r["id"])
    if not os.path.exists(stem + "_teacher.npy"):
        return None, None
    t = torch.from_numpy(np.load(stem + "_teacher.npy", mmap_mode="r").astype(np.float32))
    tw = torch.from_numpy(np.array(Image.open(stem + "_tweight.png"))).float() / 255
    m = tw
    if os.path.exists(stem + "_invdepth.npy"):
        gt = torch.from_numpy(np.load(stem + "_invdepth.npy", mmap_mode="r").astype(np.float32))
        v = torch.from_numpy(np.array(Image.open(stem + "_valid.png")) > 0) & (gt > 0)
        ok = ~v | ((t - gt).abs() < agree * gt.abs().clamp(min=1e-6))
        m = tw * ok.float()
    H, W = t.shape
    if res_h and res_h < H:
        h, w = res_h, round(W * res_h / H)
        x = _resize(torch.stack([t, m]), h, w, "bilinear")
        t, m = x[0], (x[1] * (x[1] > 0.5)).float()
    return t, m


# sample cache size control (2026-12-14: the float32 cache grew 51 GB in an hour at 6.2 MB / sample)
CACHE_CAP_GB = float(os.environ.get("REFRAKT_CACHE_CAP_GB", 60))      # LRU-evicted (oldest use first) above this
CACHE_MIN_FREE_GB = float(os.environ.get("REFRAKT_CACHE_MIN_FREE_GB", 80))  # below this free disk: no new writes
_cache_state = {"n": 0}


def cache_pack(c):
    """Compact npz payload: all-zero teacher / dmask are dropped (no teacher: 1.55 MB / sample), a 0/1 weight is
    bit-packed; rgb uint8 and the float32 target are kept as they are (lossless)."""
    out = {"rgb": c["rgb"].numpy(), "target": c["target"].numpy(), "gt16": c["gt16"].numpy()}
    w = c["weight"].numpy()
    if np.isin(w, (0, 1)).all():
        out["weight_bits"], out["shape"] = np.packbits(w.astype(bool)), np.array(w.shape)
    else:
        out["weight"] = w
    for k in ("teacher", "dmask"):
        if c[k].any():
            out[k] = c[k].numpy()
    return out


def cache_unpack(z):
    """Reads both layouts (full 6-key npz and cache_pack)."""
    c = {"rgb": torch.from_numpy(z["rgb"]), "target": torch.from_numpy(z["target"]), "gt16": torch.from_numpy(z["gt16"])}
    if "weight_bits" in z.files:
        sh = tuple(int(v) for v in z["shape"])
        c["weight"] = torch.from_numpy(np.unpackbits(z["weight_bits"])[: sh[0] * sh[1]].reshape(sh).astype(np.float16))
    else:
        c["weight"] = torch.from_numpy(z["weight"])
    c["teacher"] = torch.from_numpy(z["teacher"]) if "teacher" in z.files else torch.zeros(c["target"].shape, dtype=torch.float16)
    c["dmask"] = torch.from_numpy(z["dmask"]) if "dmask" in z.files else torch.zeros(c["target"].shape, dtype=torch.uint8)
    return c


def _touch(p):
    try:
        os.utime(p)
    except OSError:
        pass


def cache_room(cache_dir):
    """May this worker write one more cache file? Skips writes below CACHE_MIN_FREE_GB free disk; every 200 writes
    it sums the cache and evicts least-recently-used files down to 90 % of CACHE_CAP_GB."""
    import shutil
    if shutil.disk_usage(cache_dir if os.path.exists(cache_dir) else os.path.dirname(cache_dir)).free < CACHE_MIN_FREE_GB * 2 ** 30:
        return False
    _cache_state["n"] += 1
    if _cache_state["n"] % 200 == 1:
        files = []
        for dp, _, fs in os.walk(cache_dir):
            for f in fs:
                if f.endswith(".npz") and ".tmp." not in f:
                    try:
                        st = os.stat(os.path.join(dp, f))
                        files.append((st.st_mtime, st.st_size, os.path.join(dp, f)))
                    except OSError:
                        pass
        tot, cap = sum(f[1] for f in files), CACHE_CAP_GB * 2 ** 30
        if tot > cap:
            files.sort()
            for _, sz, fp in files:
                if tot <= 0.9 * cap:
                    break
                try:
                    os.remove(fp)
                    tot -= sz
                except OSError:
                    pass
    return True


class CachedSet(DepthSet):
    """DepthSet whose compact samples (colour, combined target/weight, teacher + distillation mask) live in a
    disk cache shared by DataLoader workers and restarts, plus game-frame augmentations."""

    def __init__(self, recs, cache_dir, aug=True, use_teacher=True, prior=None, **kw):
        super().__init__(recs, **kw)
        self.cache_dir, self.aug, self.use_teacher = cache_dir, aug, use_teacher
        self.prior = prior  # (dir, model): frozen zero-shot prior (prior_cache.py) in the teacher channel, dmask = 1

    def _get(self, r):
        root = r["_root"]
        has_t = self.use_teacher and os.path.exists(os.path.join(root, r["id"] + "_teacher.npy"))
        d = os.path.join(self.cache_dir, r.get("_ds", os.path.basename(os.path.normpath(root))))
        # samples are cached with the HUD weight baked in: a data-built HUD mask (hud_build.py) gets its own key
        hb = "_hb" if os.path.exists(os.path.join(os.path.expanduser("~/.cache/refrakt/train-multi/hud"),
                                                  os.path.basename(os.path.normpath(root)) + ".png")) else ""
        from .vfx_mask import VFX_SETS, VFX_VERSION
        if os.path.basename(os.path.normpath(root)) in VFX_SETS:  # VFX mask baked into the weight
            hb += f"_vfx{VFX_VERSION}"
        # _g32 (2026-12-13): the target is cached in float32 (it was float16, which terraced every training GT) and
        # the sample carries gt16 = the dataset file itself stores float16 GT
        p = os.path.join(d, f"{r['id']}{'_t' if has_t else ''}_{self.cache_res}{hb}_g32.npz")
        try:
            c = cache_unpack(np.load(p))
            _touch(p)  # LRU clock for the size cap
        except (OSError, ValueError, KeyError, EOFError):
            s = load_sample(r, self.cache_res, self.tw, use_teacher=self.use_teacher)
            t, m = load_teacher(r, self.cache_res) if self.use_teacher else (None, None)
            if t is None or t.shape != s["target"].shape:
                t, m = torch.zeros_like(s["target"]), torch.zeros_like(s["target"])
            from .sample_io import invdepth_dtype
            c = {"rgb": (s["rgb"] * 255 + 0.5).clamp(0, 255).byte(), "target": s["target"].float(),
                 "weight": s["weight"].half(), "teacher": t.half(), "dmask": (m * 255 + 0.5).byte(),
                 "gt16": torch.tensor(int(invdepth_dtype(os.path.join(root, r["id"])) == "float16"), dtype=torch.uint8)}
            if os.path.basename(d) not in NOCACHE and cache_room(self.cache_dir):  # NOCACHE: decoded every use
                os.makedirs(d, exist_ok=True)
                tmp = f"{p}.{os.getpid()}.tmp.npz"
                np.savez(tmp, **cache_pack(c))
                os.replace(tmp, p)
        weight = c["weight"].float()
        teacher, dmask = c["teacher"].float(), c["dmask"].float() / 255
        if self.prior:  # not part of the npz cache: the prior can be rebuilt / swapped without re-caching samples
            from .prior_cache import load_prior
            pr = load_prior(self.prior[0], self.prior[1], r.get("_ds", os.path.basename(os.path.normpath(root))),
                            r["id"], *weight.shape)
            teacher = pr if pr is not None else torch.zeros_like(weight)
            dmask = torch.ones_like(weight) if pr is not None else torch.zeros_like(weight)
        return {"rgb": c["rgb"].float() / 255, "target": c["target"].float(), "weight": weight,
                "teacher": teacher, "dmask": dmask, "sky": self._sky(root, weight), "gt16": int(c["gt16"])}

    def _sky(self, root, weight):
        """Engine far plane / sky: invalid pixels connected to the top border, minus the game's HUD mask."""
        from .qa_masks import sky_mask
        H, W = weight.shape
        key = (root, H, W)
        hud = self.__dict__.setdefault("_hud", {})
        if key not in hud:
            from .qa_masks import hud_mask
            hud[key] = hud_mask(root, H, W)
        return torch.from_numpy(sky_mask(weight.numpy() > 0, hud[key])).float()

    def __getitem__(self, i):
        g = random.Random()
        r = self.recs[i % len(self.recs)]
        for _ in range(20):  # datasets are rewritten while capture runs: skip samples whose files vanished
            try:
                s = self._get(r)
                break
            except (OSError, ValueError) as e:
                print(f"skip {r['id']}: {e}", flush=True)
                r = self.recs[g.randrange(len(self.recs))]
        else:
            raise RuntimeError("20 unreadable samples in a row")
        H, W = s["rgb"].shape[1:]
        P = self.P
        need_h, need_w = self.h + P, self.w + P
        lo = max(need_h / H, need_w / W)
        hi = min(1.0, lo * getattr(self, "max_zoom", 1e9))
        scale = lo + (hi - lo) * g.random() if lo < 1 else lo
        sh, sw = max(need_h, round(H * scale)), max(need_w, round(W * scale))
        rgb = _resize(s["rgb"], sh, sw, "bilinear") if (sh, sw) != (H, W) else s["rgb"]
        ch = torch.stack([s["target"], s["weight"], s["teacher"], s["dmask"], s["sky"]])
        ch = _resize(ch, sh, sw, "nearest") if (sh, sw) != (H, W) else ch
        y0, x0 = g.randint(0, sh - need_h), g.randint(0, sw - need_w)
        big = rgb[:, y0:y0 + need_h, x0:x0 + need_w]
        ch = ch[:, y0:y0 + self.h, x0:x0 + self.w]
        prev = self.by_id.get((r["_root"], r.get("prev"))) if r.get("prev") else None
        a = big[:, : self.h, : self.w]
        if prev is not None:
            try:
                pr = self._get(prev)["rgb"]
            except (OSError, ValueError):
                prev = None
        if prev is not None:
            pr = _resize(pr, sh, sw, "bilinear") if (sh, sw) != tuple(pr.shape[1:]) else pr
            b, mode, dx, dy = pr[:, y0:y0 + self.h, x0:x0 + self.w], 1, 0, 0
        else:
            dx, dy = g.randint(0, P), g.randint(0, P)
            b, mode = big[:, dy:dy + self.h, dx:dx + self.w], 0
        if g.random() < 0.5:  # mirror: synthetic shifted pairs become pure photometric pairs
            a, ch = a.flip(-1), ch.flip(-1)
            b = b.flip(-1) if mode == 1 else a
            dx = dy = 0
        tg = torch.Generator().manual_seed(g.randint(0, 1 << 30))
        a_j = jitter(a, tg)
        b_j = jitter(b, tg) if mode == 0 else jitter_like(b, a, a_j)
        weight = ch[1]
        if self.aug:
            a_j, b_j, weight = degrade_pair(a_j, b_j, weight, g)
        return {"img": a_j, "img_b": b_j, "raw": a, "raw_b": b, "target": ch[0], "weight": weight,
                "teacher": ch[2], "dmask": ch[3], "sky": ch[4], "mode": mode, "dx": dx, "dy": dy,
                "faceted": int(str(r.get("_ds", "")).startswith(FACETED)), "gt16": s["gt16"]}


def jitter_like(b, a, a_j):
    """Real pair: apply the same photometric change as a -> a_j (per-channel affine fit) so the pair stays consistent."""
    A = a.flatten(1)
    J = a_j.flatten(1)
    ma, mj = A.mean(1, keepdim=True), J.mean(1, keepdim=True)
    s = ((A - ma) * (J - mj)).mean(1, keepdim=True) / ((A - ma) ** 2).mean(1, keepdim=True).clamp(min=1e-6)
    return ((b.flatten(1) - ma) * s + mj).view_as(b).clamp(0, 1)


# ---- augmentations -------------------------------------------------------------------------------------

def _blur(x, sigma):
    k = max(3, int(sigma * 3) * 2 + 1)
    t = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-t * t / (2 * sigma * sigma))
    g = g / g.sum()
    x = F.conv2d(F.pad(x[:, None], (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))
    return x[:, 0]


def _jpeg(x, q):
    im = Image.fromarray((x.permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().numpy())
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return torch.from_numpy(np.asarray(Image.open(b).convert("RGB")).copy()).permute(2, 0, 1).float() / 255


def _down_up(x, f):
    H, W = x.shape[1:]
    y = F.interpolate(x[None], (max(8, int(H * f)), max(8, int(W * f))), mode="bilinear", antialias=True, align_corners=False)
    return F.interpolate(y, (H, W), mode="bilinear", align_corners=False)[0]


def hud_overlay(H, W, g):
    """Random HUD-like layer: corner panels, bars, text-ish glyph rows, crosshair -> (rgba (4,H,W), opaque mask)."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    for _ in range(g.randint(1, 5)):
        w, h = g.randint(W // 12, W // 3), g.randint(H // 20, H // 6)
        corner = g.choice(["tl", "tr", "bl", "br", "b", "t"])
        x = {"tl": 4, "bl": 4, "tr": W - w - 4, "br": W - w - 4, "b": (W - w) // 2, "t": (W - w) // 2}[corner]
        y = {"tl": 4, "tr": 4, "t": 4, "bl": H - h - 4, "br": H - h - 4, "b": H - h - 4}[corner]
        x += g.randint(-4, 4)
        y += g.randint(-4, 4)
        col = tuple(g.randint(0, 255) for _ in range(3))
        a = g.choice([90, 140, 200, 255])
        dr.rectangle([x, y, x + w, y + h], fill=col + (a,))
        tc = (255, 255, 255, 255) if sum(col) < 380 else (0, 0, 0, 255)
        for row in range(g.randint(0, 3)):  # glyph-like strokes
            yy = y + 3 + row * max(6, h // 4)
            xx = x + 4
            while xx < x + w - 6 and yy < y + h - 4:
                gw = g.randint(2, 6)
                dr.rectangle([xx, yy, xx + gw, yy + max(3, h // 6)], fill=tc)
                xx += gw + g.randint(1, 4)
        if g.random() < 0.4:  # health/ammo bar
            dr.rectangle([x + 2, y + h - 5, x + 2 + int((w - 4) * g.random()), y + h - 2], fill=(g.randint(150, 255), g.randint(0, 200), 40, 255))
    if g.random() < 0.7:
        cx, cy, r = W // 2, H // 2, g.randint(3, 10)
        c = (g.randint(150, 255), g.randint(150, 255), g.randint(0, 255), 255)
        dr.line([cx - r, cy, cx + r, cy], fill=c, width=g.randint(1, 2))
        dr.line([cx, cy - r, cx, cy + r], fill=c, width=g.randint(1, 2))
    t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    return t, t[3] > 0.6


def degrade_pair(a, b, weight, g):
    """Same degradation on both views (HUD is screen-fixed). Opaque HUD pixels get zero loss weight."""
    H, W = a.shape[1:]
    ops = []
    if g.random() < 0.25:
        ops.append(("blur", g.uniform(0.4, 1.6)))
    if g.random() < 0.3:
        ops.append(("res", g.uniform(0.35, 0.8)))
    if g.random() < 0.3:
        ops.append(("jpeg", g.randint(25, 85)))
    if g.random() < 0.2:  # colour grading: gamma / tint / vignette-ish
        ops.append(("grade", (g.uniform(0.7, 1.4), [g.uniform(0.85, 1.15) for _ in range(3)])))
    hud = hud_overlay(H, W, g) if g.random() < 0.35 else None

    def f(x):
        for op, p in ops:
            if op == "blur":
                x = _blur(x, p)
            elif op == "res":
                x = _down_up(x, p)
            elif op == "jpeg":
                x = _jpeg(x, p)
            else:
                x = (x.clamp(0, 1) ** p[0]) * torch.tensor(p[1])[:, None, None]
        if hud is not None:
            x = x * (1 - hud[0][3:]) + hud[0][:3] * hud[0][3:]
        return x.clamp(0, 1)
    a, b = f(a), f(b)
    if hud is not None:
        weight = torch.where(hud[1], torch.zeros_like(weight), weight)
    return a, b, weight


# ---- per-game balanced sampling ---------------------------------------------------------------------------

def is_stylized(r):
    """GMod capture tags frames with non-human-proportion characters (random bone scales): stylized=true."""
    v = r.get("stylized")
    return v is True or str(v).lower() in ("1", "true", "yes")


def parse_shares(s):
    """'gmod-anime=0.5,cp2077=0.2,ggst=0.1!' -> dict (dataset dir name prefix -> target share). 'ramp' = gmod_ramp
    by size; a trailing '!' = fixed absolute share (taken from the plain-number games, not from the ramp)."""
    out = {}
    for kv in (s or "").split(","):
        if "=" in kv:
            k, v = kv.split("=")
            v = v.strip()
            out[k.strip()] = v if v == "ramp" or v.endswith("!") else float(v)
    return out


def balanced_weights(recs, alpha=0.5, game_key="_ds", boost=None, stylized=2.5, targets=None, full_at=600):
    """Sampling weight per record so game g gets a share proportional to n_g**alpha (0 = equal per game,
    1 = proportional to size). boost: {game: factor}. Within a game, stylized frames are drawn `stylized` x
    as often as the others (the game's share stays the same).
    targets: {name or name prefix: share} overrides the n**alpha rule for those games; a game smaller than
    `full_at` frames gets its target scaled by n / full_at (so a few hundred frames are not repeated to death);
    games without a target get n**alpha relative to the mean target weight."""
    from collections import Counter
    n = Counter(r[game_key] for r in recs)
    share = {k: (v ** alpha) * ((boost or {}).get(k, 1.0)) for k, v in n.items()}
    if targets:
        def key(k):
            for t in targets:
                if share_match(k, t):
                    return t
            return None
        # a key matching several groups (one tag group in several datasets) splits its share by frame count;
        # otherwise each group would get the full share
        kn = Counter()
        for k in n:
            if key(k) is not None:
                kn[key(k)] += n[k]
        known = {k: targets[key(k)] * n[k] / kn[key(k)] for k in n if key(k) is not None}
        if known:
            mean_t = sum(known.values()) / len(known)
            mean_n = sum(n[k] ** alpha for k in known) / len(known)
            for k in n:
                if k in known:
                    share[k] = known[k] * min(1.0, n[k] / full_at)
                else:
                    share[k] = mean_t * (n[k] ** alpha) / mean_n * min(1.0, n[k] / full_at)
    tot = sum(share.values())
    rw = [stylized if is_stylized(r) else 1.0 for r in recs]
    norm = Counter()
    for r, x in zip(recs, rw):
        norm[r[game_key]] += x
    return ([share[r[game_key]] / tot * x / norm[r[game_key]] for r, x in zip(recs, rw)],
            {k: round(v / tot, 3) for k, v in share.items()})

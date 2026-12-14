# SPDX-License-Identifier: MIT-0
"""Promote a run's best checkpoint into the model zoo when it beats the registered best of its track.

    python -m refrakt_ml.promote RUN_DIR --track quality|fast [--force] [--no-commit]
    python -m refrakt_ml.promote --trt-pending          # refraktd TensorRT checks deferred while a game ran
    python -m refrakt_ml.promote --write-docs

Steps: snapshot RUN/best.pt -> score it and the track's registered best on every ready dataset's held-out split
(evaluate_multi, <= 300 frames per set, each at its own resolution; tf2-v0 at 518x294 for reference) -> if the
combined median AbsRel is lower: export ONNX (static shape at the run's resolution, onnxruntime parity check) to
~/.local/share/refrakt/models/refrakt-depth-vN.onnx (track fast: refrakt-depth-fast-vN.onnx), point
refrakt-depth-best.onnx / refrakt-depth-fast.onnx at it, verify in refraktd (TensorRT engine build + inference,
`refraktd --bench synthetic --trt`; deferred while a game holds capture-slot-1), record it in
ZOO/zoo.json, regenerate docs/depth-results.md and commit it on the worktree branch.
The user's default model is never changed here.
"""
import argparse
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
TM = os.environ.get("REFRAKT_TM", os.path.join(HOME, ".cache/refrakt/train-multi"))
ZOO = os.path.join(TM, "zoo")
MODELS = os.environ.get("REFRAKT_MODELS_DIR", os.path.join(HOME, ".local/share/refrakt/models"))
DATASETS = os.path.join(HOME, ".cache/refrakt/datasets")
V0 = os.path.join(HOME, ".cache/refrakt/train-tf2/da2s/student.pt")
REPO = os.environ.get("REFRAKT_DOCS_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
_REPO_REFRAKTD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "daemon", "refraktd"))
REFRAKTD = os.environ.get("REFRAKTD") or (_REPO_REFRAKTD if os.path.exists(_REPO_REFRAKTD) else "refraktd")
SLOT = os.environ.get("REFRAKT_SLOT", os.path.join(HOME, ".cache/refrakt/locks/capture-slot-1.lock"))
TRAILER = os.environ.get("REFRAKT_COMMIT_TRAILER", "").replace("\\n", "\n")  # optional commit trailer lines
PREFIX = {"quality": "refrakt-depth-v", "fast": "refrakt-depth-fast-v", "hq": "refrakt-depth-hq-v"}
LINK = {"quality": "refrakt-depth-best", "fast": "refrakt-depth-fast", "hq": "refrakt-depth-hq"}


def slot_held(path=SLOT):
    """True when some process holds a lock on the capture slot file (read from /proc/locks; never takes it)."""
    try:
        ino = os.stat(path).st_ino
    except OSError:
        return False
    owner = os.environ.get("REFRAKT_SLOT_OWNER")  # the training driver holding the slot for its speed suite
    try:
        for l in open("/proc/locks"):
            f = l.split()
            # e.g. "1: FLOCK  ADVISORY  WRITE 1234 00:2a:5678 0 EOF"
            if owner and len(f) > 4 and f[4] == owner:
                continue
            for tok in f:
                if tok.count(":") == 2 and tok.rsplit(":", 1)[-1] == str(ino):
                    return True
    except OSError:
        return False
    return False


def load_zoo():
    p = os.path.join(ZOO, "zoo.json")
    return json.load(open(p)) if os.path.exists(p) else {"models": []}


def save_zoo(z):
    os.makedirs(ZOO, exist_ok=True)
    p = os.path.join(ZOO, "zoo.json")
    json.dump(z, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def ckpt_res(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("w", 518), ck.get("h", 294), ck.get("start", "da2s"), ck.get("step")


def score(ckpt, w, h, max_frames, names=None, fp32=False):
    from .evaluate_multi import evaluate_all, make_sets
    from .multidata import discover
    from .student import load_student
    import torch
    roots = discover(DATASETS, names)
    sets = make_sets(roots, w, h, max_frames)
    m = load_student(ckpt, "cuda")[0]

    def p(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            return m(x)[0]
    with torch.inference_mode():
        res = evaluate_all(sets, p)
    del m
    torch.cuda.empty_cache()
    res["res"] = f"{w}x{h}"
    res["precision"] = "fp32" if fp32 else "bf16"
    return res


def torch_speed(ckpt, w, h, iters=60, warm=10):
    """HQ release runtime: PyTorch fp32 (no TensorRT, no fp16: the parallax project needs pixel-exact edges;
    TensorRT fp16 cost DA3-Mono-L 1.4-1.5 edge points on cp2077 / ggst, 2026-12-10). -> median / p95 ms + peak VRAM."""
    import numpy as np
    import torch
    from .student import load_student
    m = load_student(ckpt, "cuda")[0]
    x = torch.randn(1, 3, h, w, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t = []
    with torch.inference_mode():
        for i in range(warm + iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            m(x)
            b.record()
            b.synchronize()
            if i >= warm:
                t.append(a.elapsed_time(b))
    r = {"runtime": "pytorch-fp32", "median": round(float(np.median(t)), 2), "p95": round(float(np.percentile(t, 95)), 2),
         "vram_mb": round(torch.cuda.max_memory_allocated() / 2**20), "res": f"{w}x{h}"}
    del m
    torch.cuda.empty_cache()
    return r


def score_predictor(kind, max_frames):
    """Reference rows: 'da2s' (pretrained DA2-Small, 518x294) or 'moge3' (MoGe-3 ViT-L SSR0, ~full resolution)."""
    import torch
    from .evaluate_multi import evaluate_all, make_sets
    from .multidata import discover
    roots = discover(DATASETS)
    if kind == "da2s":
        from .student import Student
        w, h = 518, 294
        m = Student("da2s").to("cuda").eval()

        def p(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return m(x)[0]
    elif kind.startswith("da3"):  # HQ reference: DA3 zero-shot in fp32 (the HQ release runtime)
        from .da3 import load
        w, h = 518, 294
        m = load(kind, "cuda").eval()

        def p(x):
            return m(x)[0].float()
    else:
        from moge.model.v3 import MoGeModel
        from .data import MEAN, STD
        w, h = 1918, 1078
        m = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").to("cuda").eval()

        def p(x):
            rgb = (x[0] * STD.to(x.device) + MEAN.to(x.device)).clamp(0, 1)
            o = m.infer(rgb, num_tokens=3600, refine_steps=0, use_fp16=True, apply_mask=False)
            d = o["depth"].float()
            ok = torch.isfinite(d) & (d > 0)
            return torch.where(ok, 1 / d.clamp(min=1e-6), torch.zeros_like(d))
    sets = make_sets(roots, w, h, max_frames)
    with torch.inference_mode():
        res = evaluate_all(sets, p)
    del m
    torch.cuda.empty_cache()
    res["res"] = f"{w}x{h}"
    return res


HQ_EDGE_SETS = ("ggst", "palworld")  # stylized / anime-3D + far-range sets the parallax project cares about
HQ_EDGE_TOL = 0.01  # an HQ candidate may lose at most 1 point of edges correct (eF1) there vs DA3-Mono-L zero-shot


def hq_reference(max_frames):
    """DA3-Mono-L zero-shot scores (fp32, 518x294), cached in the zoo per eval-set signature + frame count."""
    from .multidata import discover, load_dataset
    sig = json.dumps([sorted((os.path.basename(r), len(load_dataset(r)[2])) for r in discover(DATASETS)), max_frames])
    z = load_zoo()
    if z.get("hq_ref", {}).get("sig") != sig or "sep_global" not in z["hq_ref"]["eval"]["combined"]:  # sep is local-fit since 2026-12-13
        r = score_predictor("da3mono-l", max_frames)
        z = load_zoo()
        z["hq_ref"] = {"sig": sig, "eval": r, "when": time.strftime("%F %T")}
        save_zoo(z)
    return z["hq_ref"]["eval"]


HQ_EDGE_ADVISORY = ("ggst",)  # 2026-12-11: GGST face GT edges are unreliable (custom normals / fake geometry)


def hq_gate(rc, ref, art=None):
    """HQ (parallax) gate: edges on HQ_EDGE_SETS within HQ_EDGE_TOL of DA3-Mono-L zero-shot, and separation better
    than it with bleed no worse (combined; 2026-12-11, replaces the art flat-background condition). -> (ok, details)"""
    d = {}
    ok = True
    for sname in HQ_EDGE_SETS:
        if sname in rc["sets"] and sname in ref["sets"]:
            c, r = rc["sets"][sname]["eF1"]["median"], ref["sets"][sname]["eF1"]["median"]
            d[f"{sname}_eF1"] = {"candidate": c, "da3mono-l": r, "ok": c >= r - HQ_EDGE_TOL}
            if sname in HQ_EDGE_ADVISORY:  # unreliable GT edges (GGST faces): reported, not blocking
                d[f"{sname}_eF1"]["advisory"] = True
            else:
                ok &= d[f"{sname}_eF1"]["ok"]
    cs, rs = rc["combined"].get("sep"), ref["combined"].get("sep")
    cb, rb = rc["combined"].get("bleed"), ref["combined"].get("bleed")
    s_ok = cs is not None and rs is not None and cs > rs
    b_ok = cb is not None and rb is not None and cb <= rb
    d["sep"] = {"candidate": cs, "da3mono-l": rs, "ok": s_ok}
    d["bleed"] = {"candidate": cb, "da3mono-l": rb, "ok": b_ok}
    d["art_flat"] = {"candidate": (art or {}).get("candidate"), "da3mono-l": (art or {}).get("da3mono-l"), "info": True}
    return ok and s_ok and b_ok, d


HERO_KEEP = {"tf2": "absrel", "cp2077": "absrel", "palworld": "d1"}  # palworld: AbsRel breaks on its far range
HERO_TOL = 0.005  # 0.5 points (accuracy = 100 - AbsRel %, within-25 % = d1 %)


def hero_gate(rc, rref):
    """When a hero set (hero-test) is scored: the candidate must improve hero-test edges (and flat score) over
    the reference while tf2 / cp2077 (accuracy) and palworld (within 25 %) lose at most 0.5 points.
    -> (ok or None when there is no hero set / reference, details)"""
    hero = [k for k in rc["sets"] if k.endswith(("/hero", "/hero-test")) or k.startswith("hero")]
    if not hero or not rref:
        return None, {}
    d, ok = {}, True
    for k in hero:  # post-effect view (2026-12-11): hero-test edges must improve, its flat score (if any) too
        if k in rref["sets"]:
            c, r = rc["sets"][k]["eF1"]["median"], rref["sets"][k]["eF1"]["median"]
            d[k] = {"candidate_edges": round(100 * c, 1), "ref_edges": round(100 * r, 1), "ok": c > r}
            if "flat" in rc["sets"][k] and "flat" in rref["sets"][k]:
                fc, fr = rc["sets"][k]["flat"]["median"], rref["sets"][k]["flat"]["median"]
                d[k].update(candidate_flat=round(fc, 3), ref_flat=round(fr, 3), ok=d[k]["ok"] and fc < fr)
            ok &= d[k]["ok"]
    for k, m in HERO_KEEP.items():
        if k in rc["sets"] and k in rref["sets"]:
            c, r = rc["sets"][k][m]["median"], rref["sets"][k][m]["median"]
            drop = (c - r) if m == "absrel" else (r - c)
            d[k] = {m: [c, r], "drop_points": round(100 * drop, 2), "ok": drop <= HERO_TOL}
            ok &= d[k]["ok"]
    return ok, d


def baselines(max_frames, check=False):
    """Score DA2-S and MoGe-3 once per eval-set signature (datasets + held-out sizes); only with an idle GPU."""
    from .multidata import discover, load_dataset
    sig = json.dumps(sorted((os.path.basename(r), len(load_dataset(r)[2])) for r in discover(DATASETS)))
    z = load_zoo()
    b = z.get("baselines", {})
    if b.get("sig") == sig:
        return 0
    if check:
        return 10  # needed
    if slot_held():
        print("baselines deferred: a game holds the capture slot")
        return 0
    out = {"sig": sig, "when": time.strftime("%F %T")}
    for k in ("da2s", "moge3"):
        out[k] = score_predictor(k, max_frames)
        print(k, json.dumps(out[k]["combined"]), flush=True)
    z = load_zoo()
    z["baselines"] = out
    save_zoo(z)
    write_docs()
    git_commit("depth results: DA2-S / MoGe-3 reference rows", ["docs/depth-results.md"])
    return 0


def refraktd_check(onnx_path):
    """TensorRT engine build + inference through refraktd. -> dict or None when deferred."""
    if slot_held():
        return None
    if not os.path.exists(REFRAKTD):
        return {"ok": False, "error": f"no refraktd at {REFRAKTD}"}
    t = time.time()
    r = subprocess.run([REFRAKTD, "--bench", "synthetic", "--model", onnx_path, "--trt", "--iters", "200"],
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    m = re.search(r"p50 ([\d.]+)\s+p90 ([\d.]+)\s+min ([\d.]+)", out)
    prov = re.search(r"provider (\S+)", out)
    return {"ok": r.returncode == 0 and m is not None, "provider": prov.group(1).rstrip(",") if prov else None,
            "p50": float(m.group(1)) if m else None, "p90": float(m.group(2)) if m else None,
            "min": float(m.group(3)) if m else None, "secs": round(time.time() - t), "log": out[-600:],
            "when": time.strftime("%F %T")}


SPEED_DIR = os.path.join(HOME, ".cache/refrakt/train-multi/speed-gate")


def _engine(onnx):
    """TensorRT fp16 engine for an ONNX, built the way refraktd's TensorRT EP builds it (fp16, 2 GB workspace,
    static input = the model's in-game size, same tensorrt-cu13 libs); cached per ONNX path + mtime."""
    from .trt_bench import build
    os.makedirs(SPEED_DIR, exist_ok=True)
    key = f"{os.path.basename(onnx)}.{int(os.path.getmtime(onnx))}.fp16.engine"
    eng = os.path.join(SPEED_DIR, key)
    if not os.path.exists(eng):
        build(onnx, eng + ".tmp", fp16=True)
        os.replace(eng + ".tmp", eng)
    return eng


def speed_ab(cand_onnx, ref_onnx, rounds=10, iters=60):
    """Back-to-back speed of candidate (A) vs reference (B) on the same GPU state: A/B/A/B... interleaved rounds
    (order alternates per round), median and p95 over all iterations. VRAM = free-memory drop when the engine and
    its execution context are created. -> dict."""
    import numpy as np
    import torch
    from .trt_bench import Runner
    res, run = {}, {}
    for tag, onnx in (("candidate", cand_onnx), ("reference", ref_onnx)):
        eng = _engine(onnx)
        torch.cuda.synchronize()
        f0 = torch.cuda.mem_get_info()[0]
        run[tag] = Runner(eng)
        torch.cuda.synchronize()
        # engine-reported VRAM (weights ~ serialized engine + activation scratch): the free-memory drop is noisy while
        # other processes allocate (2026-12-10: -10 MB); keep both
        e = run[tag].eng
        act = getattr(e, "device_memory_size_v2", None) or e.device_memory_size
        res[tag] = {"onnx": os.path.basename(onnx), "vram_mb": round((os.path.getsize(eng) + act) / 2**20),
                    "vram_drop_mb": round((f0 - torch.cuda.mem_get_info()[0]) / 2**20)}
    t = {"candidate": [], "reference": []}
    for r in range(rounds):
        for tag in (("candidate", "reference") if r % 2 == 0 else ("reference", "candidate")):
            t[tag] += run[tag].times(iters)
    for tag, v in t.items():
        v = np.array(v)
        res[tag].update(median=round(float(np.median(v)), 3), p95=round(float(np.percentile(v, 95)), 3), n=int(v.size))
    del run
    torch.cuda.empty_cache()
    c, b = res["candidate"], res["reference"]
    res["ok"] = c["median"] <= 1.05 * b["median"] and c["p95"] <= 1.10 * b["p95"]
    res["rule"] = "median <= 1.05 x reference and p95 <= 1.10 x reference"
    return res


def export(ckpt, out, w, h):
    from .export_onnx import main as ex
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.onnx"
    rc = ex([ckpt, tmp, "--h", str(h), "--w", str(w)])
    if rc:
        raise SystemExit("export failed")
    os.replace(tmp, out)
    j = os.path.splitext(tmp)[0] + ".json"
    if os.path.exists(j):
        os.replace(j, os.path.splitext(out)[0] + ".json")


def relink(track, onnx):
    for ext in (".onnx", ".pt", ".json"):
        dst = os.path.join(MODELS, LINK[track] + ext)
        src = os.path.splitext(onnx)[0] + ext
        if os.path.exists(src):
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.basename(src), dst)


def git_commit(msg, paths):
    try:
        subprocess.run(["git", "-C", REPO, "add", "--"] + paths, check=True, capture_output=True)
        d = subprocess.run(["git", "-C", REPO, "diff", "--cached", "--quiet"])
        if d.returncode != 0:
            subprocess.run(["git", "-C", REPO, "commit", "-q", "-m", msg + (f"\n\n{TRAILER}" if TRAILER else "")], check=True, capture_output=True)
            return True
    except subprocess.CalledProcessError as e:
        print("git:", e.stderr.decode()[-300:] if e.stderr else e, flush=True)
    return False


def default_model(z):
    """The zoo entry refrakt-depth-best points at (the user's in-game default)."""
    dflt = os.path.realpath(os.path.join(MODELS, LINK["quality"] + ".onnx"))
    return next((m for m in z["models"] if m.get("onnx") and os.path.realpath(m["onnx"]) == dflt), None)


def post_rule(rc, cand_onnx, art_c, ref, ref_res, art_r, cand_ckpt=None):
    """Main-track promotion rule (postscore.py): post-effect metrics must not regress and their weighted sum must
    win; accuracy is only a guard (<= 2 points per set). -> compare() dict with the metrics of both sides."""
    from .interior import photo_noise
    from .postscore import compare, flicker_wobble, post_metrics
    wc = flicker_wobble(cand_onnx)[0] if cand_onnx and os.path.exists(cand_onnx) else None
    wr = flicker_wobble(ref["onnx"])[0] if ref.get("onnx") and os.path.exists(ref["onnx"]) else None
    try:  # noise inside the character on the user's photos
        cpath = cand_ckpt or (os.path.splitext(cand_onnx)[0] + ".pt" if cand_onnx else None)
        pn = photo_noise([p for p in (cpath, ref["ckpt"]) if p and os.path.exists(p)])
        nc, nr = (pn.get(cpath) or {}).get("mean"), (pn.get(ref["ckpt"]) or {}).get("mean")
    except Exception as e:
        print("photo noise failed:", e, flush=True)
        nc = nr = None
    pc, pr = post_metrics(rc, art_c, wc, nc), post_metrics(ref_res, art_r, wr, nr)
    out = compare(rc, pc, ref_res, pr)
    out["ref"] = ref["name"]
    return out


def promote(run, track, force=False, commit=True, max_frames=300):
    best = os.path.join(run, "best.pt")
    if not os.path.exists(best):
        print("no best.pt in", run)
        return 1
    os.makedirs(ZOO, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    cand = os.path.join(ZOO, f"cand-{track}-{ts}.pt")
    shutil.copy(best, cand)
    w, h, start, step = ckpt_res(cand)
    z = load_zoo()
    reg = [m for m in z["models"] if m["track"] == track]
    cur = reg[-1] if reg else None
    hq = track == "hq"  # HQ: scored, timed and released in PyTorch fp32 only
    rc = score(cand, w, h, max_frames, fp32=hq)
    print("candidate", json.dumps(rc["combined"]), json.dumps({k: v["absrel"]["median"] for k, v in rc["sets"].items()}), flush=True)
    # speed gate (every track; binding only for the default refrakt-depth-best): candidate ONNX + TensorRT fp16 vs
    # the current default (v6), interleaved A/B at the in-game input size
    cand_onnx = os.path.join(ZOO, f"cand-{track}-{ts}.onnx")
    speed = None
    try:
        if hq:
            speed = torch_speed(cand, w, h)
            print(f"speed (PyTorch fp32, HQ release runtime; no TensorRT): {w}x{h} median {speed['median']} ms "
                  f"p95 {speed['p95']} ms VRAM {speed['vram_mb']} MB", flush=True)
            raise StopIteration
        export(cand, cand_onnx, w, h)
        ref_onnx = os.path.realpath(os.path.join(MODELS, LINK["quality"] + ".onnx"))
        speed = speed_ab(cand_onnx, ref_onnx)
        print(f"speed (TensorRT fp16, interleaved A/B): candidate {w}x{h} median {speed['candidate']['median']} ms "
              f"p95 {speed['candidate']['p95']} ms VRAM {speed['candidate']['vram_mb']} MB | default "
              f"{speed['reference']['onnx']} median {speed['reference']['median']} ms p95 {speed['reference']['p95']} ms "
              f"VRAM {speed['reference']['vram_mb']} MB -> in-game gate {'pass' if speed['ok'] else 'FAIL'}"
              f"{' (not binding: hq track)' if track == 'hq' else ''}", flush=True)
    except StopIteration:
        pass
    except Exception as e:
        print("speed gate failed to measure:", e, flush=True)
    rb = score(cur["ckpt"], *cur["res_wh"], max_frames, fp32=hq) if cur else None
    if rb:
        print("registered", cur["name"], json.dumps(rb["combined"]), flush=True)
    r0 = score(V0, 518, 294, max_frames)
    print("tf2-v0", json.dumps(r0["combined"]), flush=True)
    from .evaluate_multi import beats_everywhere
    better = (rb is None or rc["combined"]["absrel"] < rb["combined"]["absrel"]) and \
        (rc["combined"]["absrel"] < r0["combined"]["absrel"] * (1.1 if track == "fast" else 1.0))
    dm = default_model(z) if track == "quality" else None  # quality: judged on the post-effect rule below
    # quality: must beat tf2-v0; fast: within 10 % of it (the fast track trades a little accuracy for speed)
    # sanity gate, never overridden by --force: a collapsed / flat model (main3, 2026-12-09 20:09: eF1 .03, d1 .43)
    sane = rc["combined"].get("eF1", 0) > 0.3 and rc["combined"].get("d1", 0) > 0.7
    if not sane:
        print("REJECTED by sanity gate (needs eF1 > 0.3 and d1 > 0.7)", flush=True)
        better = force = False
    # art check (user's own anime images): candidate vs v6 vs DA3-Mono-L, flat-background score (lower = better)
    art = None
    try:
        from .try_images import ART, art_check
        art_out = os.path.join(ART, "refrakt-depth", "ALL_comparison.jpg")
        extra = [m["ckpt"] for m in (cur, dm) if m and m["name"] != "refrakt-depth-v6" and os.path.exists(m["ckpt"])]
        art = art_check([cand, "v6", "da3mono-l"] + sorted(set(extra)), out=art_out,
                        labels={cand: f"candidate ({track} step {step})"})
        art = {("candidate" if k == cand else k): round(v, 3) for k, v in art.items()}
        if art:
            shutil.copy(art_out, os.path.join(ZOO, f"art-{track}-{ts}.jpg"))
        print("art check (flat-background score, lower is better)", json.dumps(art), "->", art_out, flush=True)
    except Exception as e:  # never blocks a promotion on its own
        print("art check failed:", e, flush=True)
    # main (in-game) track: by design, promotion follows what the post effects show, see postscore.py
    postg = postd = None
    if track in ("quality", "hq") and sane:  # HQ: same rule without flicker (no ONNX; PyTorch fp32 release)
        def art_of(m):
            return (art or {}).get("v6" if m["name"] == "refrakt-depth-v6" else m["ckpt"])
        try:
            if cur:
                postg = post_rule(rc, cand_onnx, (art or {}).get("candidate"), cur, rb, art_of(cur))
                print("post-effect rule vs", cur["name"], json.dumps(postg), flush=True)
                better = postg["ok"]
            else:
                better = True
        except Exception as e:
            print("post-effect rule failed:", e, flush=True)
            better = False
    # hard guard, by design: no main-track promotion when the candidate is noisier inside the characters
    # on the art-check photos than v6 (the clean model; 0.089 %)
    noiseg = None
    if track == "quality" and better:
        try:
            from .interior import photo_noise
            pn = photo_noise([cand, os.path.join(ZOO, "refrakt-depth-v6.pt")])
            nc, n6 = pn[cand]["mean"], pn[os.path.join(ZOO, "refrakt-depth-v6.pt")]["mean"]
            noiseg = {"candidate": nc, "v6": n6, "ok": nc is not None and n6 is not None and nc <= n6}
        except Exception as e:
            noiseg = {"error": str(e), "ok": False}
        print("photo interior-noise guard (candidate <= v6):", json.dumps(noiseg), flush=True)
        better = better and noiseg["ok"]
    herog = None
    if better and not hq:
        hok, herog = hero_gate(rc, rb)
        if hok is not None:
            print("hero gate (hero-test edges up, tf2 / cp2077 accuracy and palworld within-25 % down <= 0.5 points vs",
                  cur["name"] if cur else None, "):", json.dumps(herog), "->", "pass" if hok else "FAIL", flush=True)
            better = better and hok
    hqg = None
    if hq and better:
        try:
            ok, hqg = hq_gate(rc, hq_reference(max_frames), art)
            z["hq_ref"] = load_zoo().get("hq_ref")  # keep the cached reference when this z is saved below
        except Exception as e:
            ok, hqg = False, {"error": str(e)}
        print("HQ gate (edges on ggst / palworld within 1 point of DA3-Mono-L zero-shot, separation better, bleed "
              "no worse):",
              json.dumps(hqg), "->", "pass" if ok else "FAIL", flush=True)
        better = better and ok
    if not better and not force:
        for f in (cand_onnx, os.path.splitext(cand_onnx)[0] + ".json"):
            if os.path.exists(f):
                os.remove(f)
        os.remove(cand)
        z.setdefault("rejected", []).append({"run": run, "track": track, "when": ts, "step": step,
                                             "cand": rc["combined"], "registered": rb["combined"] if rb else None,
                                             "art": art, "speed": speed, "hq_gate": hqg, "hero_gate": herog,
                                             "post": postg, "noise_guard": noiseg})
        save_zoo(z)
        print("not better than", cur["name"] if cur else None)
        return 0
    n = 1 + max([m["version"] for m in z["models"] if m["track"] == track] or [0])
    name = f"{PREFIX[track]}{n}"
    onnx = os.path.join(MODELS, name + ".onnx")
    if hq:  # HQ release = the PyTorch checkpoint (run offline in fp32); no ONNX, no TensorRT engine
        onnx = None
    elif os.path.exists(cand_onnx):  # already exported for the speed gate
        os.replace(cand_onnx, onnx)
        if os.path.exists(os.path.splitext(cand_onnx)[0] + ".json"):
            os.replace(os.path.splitext(cand_onnx)[0] + ".json", os.path.splitext(onnx)[0] + ".json")
    else:
        export(cand, onnx, w, h)
    keep = os.path.join(ZOO, name + ".pt")
    os.replace(cand, keep)
    if hq:
        os.makedirs(MODELS, exist_ok=True)
        for ext, src in ((".pt", keep), (".json", None)):
            dst = os.path.join(MODELS, name + ext)
            if src:
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(src, dst)
            else:
                json.dump({"name": name, "arch": start, "res_wh": [w, h], "runtime": "pytorch-fp32",
                           "note": "offline HQ / parallax depth: run in PyTorch fp32 (bf16 only after an edge parity "
                                   "check); never TensorRT fp16 - pixel-exact edges",
                           "output": "inverse depth (affine-invariant)"}, open(dst, "w"), indent=1)
    # the user's default (refrakt-depth-best) moves only when the candidate wins the post-effect rule against it
    # (post metrics no worse, weighted sum better, accuracy guard), passes the speed gate and, when hero-test exists,
    # the hero rule against it; other tracks relink on their normal gates
    move = True
    if track == "quality" and dm:
        rd = rb if (cur and cur["name"] == dm["name"]) else score(dm["ckpt"], *dm["res_wh"], max_frames)
        try:
            art_d = (art or {}).get("v6" if dm["name"] == "refrakt-depth-v6" else dm["ckpt"])
            postd = postg if (cur and cur["name"] == dm["name"]) else \
                post_rule(rc, onnx, (art or {}).get("candidate"), dm, rd, art_d, cand_ckpt=keep)
        except Exception as e:
            print("post-effect rule vs the default failed:", e, flush=True)
            postd = {"ok": False, "error": str(e)}
        hok, hd = hero_gate(rc, rd)
        speed_ok = bool(speed) and speed["ok"]
        move = bool(postd.get("ok")) and speed_ok and hok is not False
        print(f"default {dm['name']}: post-effect rule {json.dumps(postd)}, hero {hok}, speed gate {speed_ok} -> "
              f"{'moves' if move else 'stays'}", flush=True)
    if move:
        relink(track, onnx if not hq else os.path.join(MODELS, name + ".pt"))
    entry = {"name": name, "track": track, "version": n, "ckpt": keep, "onnx": onnx, "run": run, "step": step,
             "arch": start, "res_wh": [w, h], "when": time.strftime("%F %T"), "eval": rc, "eval_v0": r0,
             "beats_v0_everywhere": beats_everywhere(rc, r0), "prev": cur["name"] if cur else None,
             "eval_prev": rb, "trt": refraktd_check(onnx) if onnx else None, "runtime": "pytorch-fp32" if hq else "tensorrt-fp16",
             "art": art, "speed": speed, "hq_gate": hqg, "hero_gate": herog, "post": postg, "post_default": postd, "noise_guard": noiseg,
             "default": move}
    z["models"].append(entry)
    save_zoo(z)
    print(f"registered {name}: combined {rc['combined']}, trt {entry['trt'] and entry['trt'].get('p50')}", flush=True)
    write_docs()
    if commit:
        git_commit(f"depth results: {name} ({start} {w}x{h}, combined AbsRel {rc['combined']['absrel']})",
                   ["docs/depth-results.md"])
    return 0


def trt_pending():
    z = load_zoo()
    changed = False
    for m in z["models"]:
        if m.get("trt") is None and m.get("onnx") and os.path.exists(m["onnx"]):
            r = refraktd_check(m["onnx"])
            if r is None:
                return 0
            m["trt"] = r
            changed = True
            print(m["name"], json.dumps({k: r.get(k) for k in ("ok", "provider", "p50", "min")}), flush=True)
    if changed:
        save_zoo(z)
        write_docs()
        git_commit("depth results: refraktd TensorRT checks", ["docs/depth-results.md"])
    return 0


def _row(name, res, sets, note=""):
    c = res["combined"]
    cells = []
    for s in sets:
        v = res["sets"].get(s)
        cells.append(f"{v['absrel']['median']:.3f} / {v['d1']['median']:.3f} / {v['eF1']['median']:.3f}" if v else "—")
    qa = " | ".join(f"{c[k]:.3f}" if k in c else "—" for k in ("tex", "sky"))
    return (f"| {name} | {res.get('res', '')} | **{c['absrel']:.4f}** | {c['d1']:.3f} | {c['eF1']:.3f} | {qa} | "
            + " | ".join(cells) + f" | {note} |")


def write_docs():
    z = load_zoo()
    path = os.path.join(REPO, "docs", "depth-results.md")
    head = open(path).read() if os.path.exists(path) else ""
    B, E = "<!-- auto:begin -->", "<!-- auto:end -->"
    if B not in head:
        # REUSE-IgnoreStart
        head = ("<!-- SPDX-License-Identifier: MIT-0 -->\n# Depth model results (multi-game training)\n\n"
        # REUSE-IgnoreEnd
                "Generated by `ml/refrakt_ml/promote.py` from `~/.cache/refrakt/train-multi/zoo/zoo.json`; text outside "
                "the markers is hand-written.\n\n" + B + "\n" + E + "\n")
    from .evaluate_multi import label
    lines = []
    ms = z["models"]
    if ms:
        last = ms[-1]
        sets = sorted({s for m in ms for s in m["eval"]["sets"]} | {s for k in ("da2s", "moge3") for s in z.get("baselines", {}).get(k, {}).get("sets", {})})
        lines.append(f"Held-out sets (median AbsRel / delta1 / edge F1 per set; combined = mean of per-set medians; "
                     f"'<game>/stylized' = held-out stylized characters, reported separately, not in the combined score), "
                     f"latest scoring {last['when']}:\n")
        lines.append("Effects-QA columns (combined sets, see 'Effects QA metrics' below): texture copy (lower is better), "
                     "sky farthest share (higher is better); '—' = scored before these metrics existed.\n")
        lines.append("| model | input | combined AbsRel | combined delta1 | combined edge F1 | texture copy | sky farthest | "
                     + " | ".join(label(x) for x in sets) + " | notes |")
        lines.append("|---|---|---|---|---|---|---|" + "---|" * len(sets) + "---|")
        lines.append(_row("refrakt-depth-tf2-v0 (reference)", last["eval_v0"], sets))
        rng = [(m["name"], m["eval"]) for m in ms if any("g" in v for v in m["eval"]["sets"].values())]
        if rng:
            rl = ["\nRange flattening per set (fitted exponent g: 1 = engine range, > 1 compressed, < 1 over-expanded; track |log g|) / AbsRel after "
                  "the power fit, latest models:\n", "| model | " + " | ".join(label(x) for x in sets) + " |", "|---|" + "---|" * len(sets)]
            rl.append("| refrakt-depth-tf2-v0 (reference) | " + " | ".join(
                f"{last['eval_v0']['sets'][x]['g']['median']:.2f} / {last['eval_v0']['sets'][x]['absrel_pow']['median']:.3f}"
                if "g" in last["eval_v0"]["sets"].get(x, {}) else "—" for x in sets) + " |")
            for nm, ev in rng[-4:]:
                rl.append(f"| {nm} | " + " | ".join(
                    f"{ev['sets'][x]['g']['median']:.2f} / {ev['sets'][x]['absrel_pow']['median']:.3f}"
                    if "g" in ev["sets"].get(x, {}) else "—" for x in sets) + " |")
            range_lines = rl
        else:
            range_lines = []
        bl = z.get("baselines", {})
        if "da2s" in bl:
            lines.append(_row("DA2-Small pretrained (reference)", bl["da2s"], sets, f"scored {bl['when']}"))
        if "moge3" in bl:
            lines.append(_row("MoGe-3 ViT-L SSR0, full res (teacher reference)", bl["moge3"], sets, f"scored {bl['when']}"))
        for m in ms:
            t = m.get("trt") or {}
            note = f"{m['arch']}, step {m['step']}"
            note += f"; refraktd TRT p50 {t['p50']:.2f} ms (min {t['min']:.2f})" if t.get("p50") else ("; TRT check pending" if not t else "; TRT check failed")
            note += "; beats tf2-v0 on every set" if m.get("beats_v0_everywhere") else ""
            sp = m.get("speed") or {}
            if sp.get("runtime") == "pytorch-fp32":
                note += f"; PyTorch fp32 (HQ release runtime) median {sp['median']} / p95 {sp['p95']} ms, VRAM {sp['vram_mb']} MB"
            if sp.get("candidate"):
                note += (f"; TRT fp16 A/B median {sp['candidate']['median']} / p95 {sp['candidate']['p95']} ms, "
                         f"VRAM {sp['candidate']['vram_mb']} MB (default {sp['reference']['median']} / "
                         f"{sp['reference']['p95']} ms)")
            if m.get("art"):
                note += f"; art flat {m['art'].get('candidate')} (v6 {m['art'].get('v6')})"
            lines.append(_row(f"{m['name']} ({m['track']})", m["eval"], sets, note))
        lines.append("\nEach row was scored when it was registered (later rows may include more held-out sets). "
                     "`refraktd --model refrakt-depth-best` / `refrakt-depth-fast` load the latest of each track; "
                     "the default model is unchanged.\n")
        lines += range_lines
    sp =os.path.join(TM, "bench", "speed.jsonl")
    if os.path.exists(sp):
        rows = [json.loads(l) for l in open(sp) if l.strip()]
        lines.append("\nTensorRT latency, RTX 5060 Ti (`refrakt_ml.trt_bench`, enqueueV3 timed with CUDA events, "
                     "300 iterations, GPU otherwise idle unless noted):\n")
        lines.append("| model | input | precision | min ms | p50 ms | p99 ms | GPU util/mem at start |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in rows:
            lines.append(f"| {r['model']} | {r['res']} | {r['mode']} | {r['min']:.2f} | {r['p50']:.2f} | {r['p99']:.2f} | {r.get('gpu_util_mem', '')} |")
    body = "\n".join(lines)
    a, b = head.index(B) + len(B), head.index(E)
    open(path, "w").write(head[:a] + "\n" + body + "\n" + head[b:])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--track", choices=("quality", "fast", "hq"), default="quality")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-commit", action="store_true")
    ap.add_argument("--max-frames", type=int, default=int(os.environ.get("REFRAKT_PROMOTE_FRAMES", 150)))
    ap.add_argument("--trt-pending", action="store_true")
    ap.add_argument("--write-docs", action="store_true")
    ap.add_argument("--baselines", action="store_true", help="DA2-S + MoGe-3 reference rows (idle GPU only)")
    ap.add_argument("--check", action="store_true", help="with --baselines: exit 10 when they need re-scoring")
    a = ap.parse_args(argv)
    lock = open(os.path.join(TM, "promote.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if a.write_docs:
        write_docs()
        return 0
    if a.trt_pending:
        return trt_pending()
    if a.baselines:
        return baselines(a.max_frames, a.check)
    return promote(a.run, a.track, a.force, not a.no_commit, a.max_frames)


if __name__ == "__main__":
    sys.exit(main())

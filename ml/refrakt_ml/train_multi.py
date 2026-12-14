# SPDX-License-Identifier: MIT-0
"""Multi-game student training: per-game balanced sampling, per-dataset held-out evaluation, best-checkpoint
tracking, datasets folded in automatically as they land.

    python -m refrakt_ml.train_multi --out ~/.cache/refrakt/train-multi/main --start da2s \
        --init ~/.cache/refrakt/train-tf2/da2s/student.pt --minutes 600 [--names tf2,gmod-anime] [--resume RUN/student.pt]

Data: every ready dataset under --datasets (multidata.dataset_ready: meta.jsonl + finished split file) except
tf2-lora (or exactly --names); rescanned every --rescan-minutes, a new dataset rebuilds the sampler and the eval
sets and restarts the LR cycle. Sampling: game g gets a share proportional to n_g**--balance (0.5 default).

Loss on the combined target (engine depth where valid; teacher labels only where engine depth is invalid, at
--teacher-weight x arbitration weight; HUD and opaque synthetic HUD overlays at 0):
  SSI L1 + w_grad * multi-scale gradient matching + w_edge * edge/thin-structure band term
  + w_distill * MoGe-3/DA3 edge-gradient distillation (where the teacher has no real depth to contradict it or
    agrees with it within 5%) + w_temporal * (static-pixel flicker on real pairs | shift consistency).
Augmentations (multidata.degrade_pair): colour jitter/grading, blur, JPEG, down-up resolution, HUD overlays.

Every --eval-minutes: per-dataset held-out score (evaluate_multi, <= --eval-frames per set); RUN/eval.jsonl;
RUN/best.pt + best.json when the combined median AbsRel improves for the current set of eval datasets; the
--baseline checkpoint (tf2-v0) is scored once per eval-set signature for comparison. VRAM: capped with
--vram-cap-gb; waits at start while free VRAM < cap + 2.5 GB (then halves the batch).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import torch

from .data import normalize
from .evaluate_multi import EvalSet, beats_everywhere, evaluate_all, make_sets, table
from .losses import halo_loss
from .losses import flow_consistency_loss
from .losses import distill_grad_loss, edge_band, interior_kd_loss, facet_interior, lowpass_interior, smooth_loss, edge_loss, flat_loss, log_depth_loss, prior_loss, sky_far_loss, gradient_loss, shift_consistency_loss, ssi_loss, temporal_pair_loss
from .multidata import CachedSet, balanced_weights, discover, load_dataset
from .student import Student, load_student


def _prior_count(base, model):
    d = os.path.join(base, model)
    return sum(len(os.listdir(os.path.join(d, x))) for x in os.listdir(d)) if os.path.isdir(d) else 0


def _count(root):
    """Number of clean meta records (a dataset that grows by 25 % is folded in again; GMod: fixed-pass frames)."""
    from .multidata import clean_record
    name = os.path.basename(os.path.normpath(root))
    try:
        with open(os.path.join(root, "meta.jsonl")) as f:
            return sum(1 for ln in f if ln.strip() and clean_record(name, json.loads(ln)))
    except (OSError, ValueError):
        return 0


def _split_mtime(root):
    for f in ("split.json", "splits.json", "split.txt", "test.txt"):
        p = os.path.join(root, f)
        if os.path.exists(p):
            return os.path.getmtime(p)
    return 0.0


def free_vram_gb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.split()
        return int(o[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 99.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names", help="comma list of dataset dirs to use (default: every ready one but tf2-lora)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/refrakt/train-multi/cache"))
    ap.add_argument("--start", default="da2s", help="da2s | moge2s | da2s-l{4,6,8,9} | cnn-<key> (students.py) | da3s | da3b | da3mono-l (da3.py)")
    ap.add_argument("--init", help="initial weights (student.pt of the same architecture)")
    ap.add_argument("--resume", help="train_multi checkpoint: weights + optimiser + step + clock")
    ap.add_argument("--baseline", default=os.path.expanduser("~/.cache/refrakt/train-tf2/da2s/student.pt"),
                    help="checkpoint to score per eval-set signature (tf2-v0); '' = none")
    ap.add_argument("--baseline-res", default="518x294")
    ap.add_argument("--h", type=int, default=294)
    ap.add_argument("--w", type=int, default=518)
    ap.add_argument("--max-zoom", type=float, default=1.8, help="crop scale range [lo, lo*max_zoom]: crops cover most of the frame, like inference")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=600)
    ap.add_argument("--max-steps", type=int, default=0, help="stop (save + final eval) at this step (ablations)")
    ap.add_argument("--cycle-minutes", type=float, default=90, help="cosine LR cycle; restarted (peak x0.7) at the end and on new data")
    ap.add_argument("--freeze-blocks", type=int, default=0, help="freeze patch embedding + the first N ViT blocks")
    ap.add_argument("--frozen-bf16", action="store_true", help="store the frozen ViT blocks in bf16")
    ap.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing on the trainable ViT blocks")
    ap.add_argument("--lr-backbone", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--balance", type=float, default=0.5)
    ap.add_argument("--shares", default="gmod=0.5,cp2077=0.2,tf2=0.15,palworld=0.15",
                    help="target sampling share per dataset (name prefix); size-adjusted below 600 frames")
    ap.add_argument("--stylized-boost", type=float, default=2.5)
    ap.add_argument("--w-grad", type=float, default=0.5)
    ap.add_argument("--w-edge", type=float, default=0.3)
    ap.add_argument("--w-distill", type=float, default=0.1)
    ap.add_argument("--w-temporal", type=float, default=0.2)
    ap.add_argument("--w-flat", type=float, default=1.0, help="effects QA: planar engine depth stays planar (texture copying)")
    ap.add_argument("--w-log", type=float, default=0.0, help="far range: SILog on the affine-aligned depth. OFF: collapses the model to flat output within ~300 steps (2026-12-09)")
    ap.add_argument("--log-min-range", type=float, default=0.0, help="apply --w-log only to frames with GT inv range p99/p1 above this")
    ap.add_argument("--w-sky", type=float, default=0.1, help="effects QA: engine sky / far plane predicted farthest")
    ap.add_argument("--sky-margin", type=float, default=0.0, help="sky hinge slack, in units of the target spread")
    ap.add_argument("--sky-erode", type=int, default=0, help="erode the sky mask by this many px (true sky only)")
    ap.add_argument("--kd", help="distil from this (bigger) student checkpoint: SSI + gradient loss on its prediction, all pixels")
    ap.add_argument("--w-kd", type=float, default=0.5)
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-teacher", action="store_true",
                    help="real engine depth only: no teacher fill of invalid pixels (they are masked out), no teacher distillation")
    ap.add_argument("--eval-minutes", type=float, default=20)
    ap.add_argument("--eval-frames", type=int, default=120)
    ap.add_argument("--eval-steps", type=int, default=0, help="also evaluate every N steps (comparable arms)")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="EMA of the weights with this decay (e.g. 0.999); with --eval-steps also saves emaN.pt, "
                         "and student_ema.pt at the end (the in-training eval stays on the raw weights)")
    ap.add_argument("--no-overlay-train", action="store_true",
                    help="drop train frames listed in DATASET/overlay_masked.jsonl (HUD / popup leftovers; eval unchanged)")
    ap.add_argument("--clip-sets", default="", help="comma list of clip datasets (frame pairs + engine motion, "
                    "refrakt_ml.clips) for the temporal-consistency regulariser; images + motion only, never depth")
    ap.add_argument("--clip-batch", type=int, default=2, help="clip pairs per step")
    ap.add_argument("--w-flow", type=float, default=0.0,
                    help="temporal-consistency weight; negative = calibrate to that fraction of the loss after --flow-calib steps")
    ap.add_argument("--flow-calib", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None, help="seed python / numpy / torch (A/B runs)")
    ap.add_argument("--ema-start", type=int, default=1000, help="step at which the EMA copy starts")
    ap.add_argument("--cycle-steps", type=int, default=0,
                    help="step-based cosine LR cycle instead of --cycle-minutes (arms whose speed differs stay comparable)")
    ap.add_argument("--rescan-minutes", type=float, default=5)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--end-at", help="local wall-clock HH:MM (today, or tomorrow if past) to stop at: save + final eval")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiply both LRs (e.g. larger batch)")
    ap.add_argument("--vram-cap-gb", type=float, default=4.5)
    # HQ prior preservation (2026-12-11: plain fine-tuning took DA3-Mono-L's art flat score 1.33 -> 4.94, sky rank .97 -> .42)
    ap.add_argument("--prior", help="prior cache dir (prior_cache.py): frozen zero-shot predictions of the start model")
    ap.add_argument("--prior-model", default="da3mono-l")
    ap.add_argument("--w-prior", type=float, default=0.0, help="prior preservation term (aligned KD toward the cached prior, "
                    "weighted to sky / far / no-GT / edge pixels)")
    ap.add_argument("--prior-mode", choices=("preserve", "interior"), default="preserve",
                    help="preserve: HQ prior preservation (sky / far / no-GT / edge band); interior: light teacher "
                    "regulariser inside object interiors only (away from GT depth edges; silhouettes from GT alone)")
    ap.add_argument("--l2sp", type=float, default=0.0, help="per-step pull of the trainable weights toward their start "
                    "values (decoupled L2-SP: w -= l2sp * (w - w0)); weight decay off when set")
    ap.add_argument("--eval-fp32", action="store_true", help="in-training eval in fp32 (the HQ release runtime)")
    ap.add_argument("--art-eval", action="store_true", help="add the art-check flat score ($REFRAKT_TEST_IMAGES) to every eval")
    ap.add_argument("--facet-lowpass", action="store_true", help="faceted datasets (multidata.FACETED, GMod): inside "
                    "object interiors (>= 3 px from GT depth edges) regress a low-passed GT and match gradients only "
                    "at coarse scales; silhouettes keep the full-resolution terms")
    ap.add_argument("--w-halo", type=float, default=0.0,
                    help="anti-AO-halo loss weight (losses.halo_loss); < 0 = auto: after --halo-calib steps (halo off) "
                         "set it so the term is |value| of the total loss (e.g. -0.1 = 10 %%)")
    ap.add_argument("--halo-calib", type=int, default=50)
    ap.add_argument("--w-smooth", type=float, default=0.0, help="edge-aware 2nd-order smoothness of the prediction inside "
                    "faceted-dataset object interiors, weighted by low image gradient")
    ap.add_argument("--select", choices=("post", "absrel"), default="post",
                    help="best.pt selection: post = the post-effect rule (postscore.py: separation / bleed first, then "
                    "edges, ordering, minor flat / texture terms; weighted sum must beat the current best, accuracy "
                    "guard <= 2 points per set vs the line's first eval); absrel = combined median AbsRel (old)")
    ap.add_argument("--gate-ref", action="store_true", help="HQ gate in training: the first eval (start weights) is the "
                    "reference; best.pt only when ggst / palworld edges stay within 1 point of it, separation is "
                    "higher and bleed no higher (OUT/gate_ref.json, if present, supplies reference values missing "
                    "from the state)")
    a = ap.parse_args(argv)
    if a.seed is not None:  # A/B arms: same init noise, sampler order and augmentation draws
        import random
        import numpy as np
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    evf = open(os.path.join(a.out, "eval.jsonl"), "a")

    def note(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    if a.vram_cap_gb <= 0:  # whole GPU: everything free now minus a 1 GB reserve
        a.vram_cap_gb = free_vram_gb() - 1.0
        note(f"VRAM cap {a.vram_cap_gb:.1f} GB (all free minus 1 GB)")
    else:
        while free_vram_gb() < a.vram_cap_gb + 2.5:
            if free_vram_gb() >= a.vram_cap_gb / 2 + 2.5 and a.batch > 1:
                a.batch //= 2
                a.vram_cap_gb /= 2
                note(f"low VRAM: batch {a.batch}, cap {a.vram_cap_gb:.1f} GB")
                break
            note(f"waiting for VRAM (free {free_vram_gb():.1f} GB)")
            time.sleep(60)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gb / total))

    model = Student(a.start).to(dev).train()
    if a.init:
        ick = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = ick["model"]
        if a.start.startswith("da2s-l") and ick.get("start", "da2s") == "da2s":  # prune a fine-tuned full DA2-S
            from .students import prune_state_dict
            sd = prune_state_dict(sd, int(a.start[6:]))
        model.load_state_dict(sd)
        note(f"initialised from {a.init}")
    if a.no_teacher:
        a.w_distill = 0.0
    if a.freeze_blocks:
        from .student import freeze_early
        note(f"froze patch embedding + first {freeze_early(model, a.freeze_blocks, bf16=a.frozen_bf16)} ViT blocks")
    if a.grad_ckpt:
        from .student import grad_checkpoint
        note(f"activation checkpointing on {grad_checkpoint(model)} ViT blocks")
    a.lr_backbone *= a.lr_scale
    a.lr_head *= a.lr_scale
    opt = torch.optim.AdamW(model.param_groups(a.lr_backbone, a.lr_head), weight_decay=0.0 if a.l2sp else 1e-4)
    w0 = None
    if a.l2sp:  # fp32 copy of the trainable start weights (bf16 rounding would bias the pull)
        w0 = [(p, p.detach().clone()) for p in model.parameters() if p.requires_grad]
        note(f"L2-SP toward the start weights: {sum(p.numel() for p, _ in w0) / 1e6:.1f} M params, {a.l2sp} per step")
    st = {"step": 0, "elapsed": 0.0, "cycle_t0": 0.0, "cycle_peak": 1.0, "best": None, "sig": None, "datasets": []}
    ema = {}  # name -> fp32 tensor; filled at --ema-start
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.update({k: v.to(dev) for k, v in (ck.get("ema") or {}).items()})
        st.update(ck.get("state", {}))
        note(f"resumed {a.resume} at step {st['step']}")
    t0 = time.time() - st["elapsed"]

    def now():
        return time.time() - t0

    def save(name="student.pt", extra=None):
        st["elapsed"] = now()
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": st["step"], "elapsed": st["elapsed"],
              "start": a.start, "config": model.net.config.to_dict() if hasattr(model.net, "config") else None,
              "h": a.h, "w": a.w, "args": vars(a), "state": st}
        if ema and name == "student.pt":
            ck["ema"] = ema
        if extra:
            ck.update(extra)
        p = os.path.join(a.out, name)
        torch.save(ck, p + ".tmp")
        os.replace(p + ".tmp", p)

    def save_ema(name):  # the EMA weights as a plain student checkpoint (load_student reads "model")
        if not ema:
            return
        sd = model.state_dict()
        ck = {"model": {k: v.to(sd[k].dtype) for k, v in ema.items()}, "step": st["step"], "start": a.start,
              "config": model.net.config.to_dict() if hasattr(model.net, "config") else None,
              "h": a.h, "w": a.w, "args": vars(a), "ema_decay": a.ema}
        p = os.path.join(a.out, name)
        torch.save(ck, p + ".tmp")
        os.replace(p + ".tmp", p)

    kd = None
    if a.kd:
        kd = load_student(a.kd, dev)[0].eval()
        for p_ in kd.parameters():
            p_.requires_grad_(False)
        note(f"distilling from {a.kd}")
    names = a.names.split(",") if a.names else None
    loader = None
    sets, roots = [], []

    def build():
        nonlocal loader, sets, roots
        roots = discover(a.datasets, names)
        tr = []
        for r in roots:
            n, t, e = load_dataset(r)
            if not e:  # still being captured / split not final: never train on a set without a held-out split
                note(f"dataset {n}: train {len(t)}, test 0 -> skipped until it has a held-out split")
                continue
            ov = os.path.join(r, "overlay_masked.jsonl")
            if a.no_overlay_train and os.path.exists(ov):  # HUD-clean training: drop frames with a masked overlay
                bad_ov = {json.loads(l)["id"] for l in open(ov) if l.strip()}
                k0 = len(t)
                t = [x for x in t if x["id"] not in bad_ov]
                note(f"dataset {n}: {k0 - len(t)} train frames with a masked screen overlay dropped")
            tr += t
            note(f"dataset {n}: train {len(t)}, test {len(e)}")
        from .multidata import parse_shares
        from collections import Counter
        from .multidata import resolve_shares
        if a.prior and a.w_prior:  # prior preservation needs the prior on every frame: train only on cached ones
            from .prior_cache import prior_path
            n0 = len(tr)
            tr = [r for r in tr if os.path.exists(prior_path(a.prior, a.prior_model, r["_ds"], r["id"]))]
            note(f"prior cached for {len(tr)}/{n0} train frames (the rest join as prior_cache.py fills in)")
            st["prior_n"] = _prior_count(a.prior, a.prior_model)
        from .multidata import scene_groups
        ps = parse_shares(a.shares)
        scene_groups(tr, ps)  # e.g. 'void=0.1!,hero=0.3!' -> those tagged frames sampled as their own groups
        tg = resolve_shares(ps, Counter(r["_grp"] for r in tr))
        w, shares = balanced_weights(tr, a.balance, game_key="_grp", targets=tg, stylized=a.stylized_boost, full_at=300)
        note(f"sampling shares {shares}")
        ds = CachedSet(tr, a.cache, aug=not a.no_aug, use_teacher=not a.no_teacher, h=a.h, w=a.w, teacher_weight=a.teacher_weight,
                       prior=(a.prior, a.prior_model) if a.prior and a.w_prior else None)
        ds.max_zoom = a.max_zoom
        sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=4000, replacement=True)
        loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                             drop_last=True, persistent_workers=False, prefetch_factor=2 if a.workers else None)
        st["datasets"] = [os.path.basename(r) for r in roots]
        st["counts"] = {os.path.basename(r): _count(r) for r in roots}
        st["splits"] = {os.path.basename(r): _split_mtime(r) for r in roots}

    def evaluate():
        model.eval()

        def pred(x):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.eval_fp32):
                return model(x)[0]
        sets = make_sets(roots, a.w, a.h, a.eval_frames)  # built per evaluation, freed after (RAM)
        res = evaluate_all(sets, pred)
        if a.art_eval:
            res["art_flat"] = art_flat()
        model.train()
        sig = ",".join(sorted(f"{k}:{v}" for k, v in res["n"].items())) + "|c:" + ",".join(sorted(es.name for es in sets if es.in_combined))  # new combined definition -> new best line
        res.update(step=st["step"], t=round(now()), kind="student")
        if sig != st["sig"]:  # eval set changed: new best line, re-score the baseline
            st["sig"], st["best"] = sig, None
            if a.baseline and os.path.exists(a.baseline):
                bw, bh = (int(v) for v in a.baseline_res.split("x"))
                bsets = sets if (bw, bh) == (a.w, a.h) else make_sets(roots, bw, bh, a.eval_frames)
                bm = load_student(a.baseline, dev)[0]

                def bp(x):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return bm(x)[0]
                with torch.inference_mode():
                    b = evaluate_all(bsets, bp)
                del bm
                torch.cuda.empty_cache()
                b.update(step=st["step"], kind="baseline", model=a.baseline, sig=sig)
                evf.write(json.dumps(b) + "\n")
                json.dump(b, open(os.path.join(a.out, "baseline.json"), "w"), indent=1)
                note(table(b, "baseline"))
        res["sig"] = sig
        evf.write(json.dumps(res) + "\n")
        evf.flush()
        note(table(res, f"step {st['step']}"))
        del sets
        import gc
        gc.collect()
        try:  # hand freed eval buffers back to the OS before the next DataLoader forks its workers
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        c = res["combined"].get("absrel")
        sane = res["combined"].get("eF1", 0) > 0.3 and res["combined"].get("d1", 0) > 0.7  # collapsed models never become best
        if a.gate_ref:
            if st.get("ref") is None and st["step"] == 0:  # start weights = the zero-shot reference
                st["ref"] = {"eF1": {k: res["sets"][k]["eF1"]["median"] for k in ("ggst", "palworld") if k in res["sets"]},
                             "art_flat": res.get("art_flat"), "sep": res["combined"].get("sep"),
                             "bleed": res["combined"].get("bleed")}
            ref = dict(st.get("ref") or {})
            grj = os.path.join(a.out, "gate_ref.json")
            if os.path.exists(grj):  # reference values measured after the run started (sep / bleed, 2026-12-11)
                ref.update({k: v for k, v in json.load(open(grj)).items() if ref.get(k) is None})
            g = {f"{k}_eF1": [round(res["sets"][k]["eF1"]["median"], 4), v, res["sets"][k]["eF1"]["median"] >= v - 0.01]
                 for k, v in ref.get("eF1", {}).items() if k in res["sets"]}
            cs, cb = res["combined"].get("sep"), res["combined"].get("bleed")
            if ref.get("sep") is not None and cs is not None:
                g["sep"] = [cs, ref["sep"], cs > ref["sep"]]
            if ref.get("bleed") is not None and cb is not None:
                g["bleed"] = [cb, ref["bleed"], cb <= ref["bleed"]]
            res["gate"] = g
            ok = bool(g) and all(v[2] for k, v in g.items() if k != "ggst_eF1") and "sep" in g and "bleed" in g  # ggst: advisory
            note(f"HQ gate vs start weights: {json.dumps(g)} -> {'pass' if ok else 'fail'}")
            sane = sane and ok
        if not sane:
            note(f"eval looks collapsed (eF1 {res['combined'].get('eF1')}, d1 {res['combined'].get('d1')}): not saved as best")
        better = c is not None and (st["best"] is None or c < st["best"])
        if a.select == "post" and c is not None:
            from .postscore import GLOBAL_GUARD, compare, guard, train_metrics
            if st.get("line_ref") is None or st.get("line_ref_sig") != sig:  # the line's first eval: accuracy guard
                first = None
                if st.get("line_ref") is None:  # resumed run from before --select: its first eval of this line
                    for ln in open(os.path.join(a.out, "eval.jsonl")):
                        e = json.loads(ln) if ln.strip() else {}
                        if e.get("kind") == "student" and e.get("sig") == sig:
                            first = e
                            break
                else:
                    st["best_res"] = None
                st["line_ref"], st["line_ref_sig"] = first or res, sig
            g_ok, gd = guard(res, st["line_ref"])
            # hard interior-noise guard (2026-12-11): never noisier inside objects than the line's start (3 % eval noise)
            n0, n1 = train_metrics(st["line_ref"]).get("inoise"), train_metrics(res).get("inoise")
            if n0 is not None and n1 is not None and n1 > n0 * 1.03:
                g_ok = False
                gd["inoise"] = {"start": round(n0, 4), "now": round(n1, 4), "ok": False}
            bres = st.get("best_res")
            if bres is None and st["best"] is not None:  # resumed from an absrel-selected run: its best.json
                bj = os.path.join(a.out, "best.json")
                bres = json.load(open(bj)) if os.path.exists(bj) else None
                bres = bres if bres and bres.get("sig") == sig else None
            if bres is None:
                better = g_ok
                note(f"post rule: first eval of the line, accuracy guard {'pass' if g_ok else 'FAIL'}")
            else:
                cmp = compare(res, train_metrics(res), bres, train_metrics(bres))
                better = g_ok and cmp["score"] < 1 and all(cmp["guard"][k]["ok"] for k in GLOBAL_GUARD if k in cmp["guard"])
                note(f"post rule vs best (step {bres.get('step')}): score {cmp['score']} "
                     f"{json.dumps({k: v['ratio'] for k, v in cmp['terms'].items()})}, accuracy guard "
                     f"{'pass' if g_ok else 'FAIL ' + json.dumps({k: v for k, v in gd.items() if not v['ok']})}")
        if better and sane:
            st["best"], st["best_res"] = c, res
            save("best.pt", {"eval": res})
            bj = os.path.join(a.out, "baseline.json")
            res["beats_baseline_everywhere"] = beats_everywhere(res, json.load(open(bj))) if os.path.exists(bj) else None
            json.dump(res, open(os.path.join(a.out, "best.json"), "w"), indent=1)
            open(os.path.join(a.out, "NEW_BEST"), "w").write(f"{st['step']} {c}\n")
            note(f"new best combined AbsRel {c} (beats baseline everywhere: {res['beats_baseline_everywhere']})")

    def art_flat():
        """Mean art-check flat-background score of the current model on the user's test images (fp32, the model's
        training width as long side, like try_images)."""
        from PIL import Image as _I
        from .try_images import ART, fit14, flat_score
        import numpy as _np
        sc = []
        for f in sorted(os.listdir(ART)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            img = _I.open(os.path.join(ART, f)).convert("RGB")
            w_, h_ = fit14(img.width, img.height, a.w)
            x = torch.from_numpy(_np.asarray(img.resize((w_, h_), _I.BICUBIC)).copy()).to(dev).permute(2, 0, 1).float()[None] / 255
            with torch.no_grad():
                inv = model(normalize(x))[0].float()
            sc.append(flat_score(img, inv.cpu()))  # same call as try_images.art_check (model-resolution inverse depth)
        return round(float(_np.nanmean(sc)), 3) if sc else None

    stop = {"flag": False}
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))  # driver: save + exit cleanly
    build()
    last_eval, last_scan = st.get("last_eval_t", now()), now()  # eval clock survives restarts
    if not a.resume:
        evaluate()
    end = a.minutes * 60
    if a.end_at:
        import datetime as _dt
        hh, mm = (int(v) for v in a.end_at.split(":"))
        n_ = _dt.datetime.now()
        e_ = n_.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if e_ <= n_:
            e_ += _dt.timedelta(days=1)
        end = min(end, now() + (e_ - n_).total_seconds())
    clip_it = None
    if a.clip_sets and a.w_flow:
        from .clips import ClipPairs, clip_records

        crec, cnotes = clip_records(a.datasets, a.clip_sets.split(","))
        for n_ in cnotes:
            note(n_)
        cl = torch.utils.data.DataLoader(ClipPairs(crec, a.h, a.w), batch_size=a.clip_batch, num_workers=1,
                                         sampler=torch.utils.data.RandomSampler(crec, replacement=True, num_samples=10**8),
                                         drop_last=True, prefetch_factor=2)
        clip_it = iter(cl)
    done = False
    while not done:
        for bt in loader:
            B = bt["img"].shape[0]
            x = torch.cat([bt["img"], bt["img_b"]]).to(dev, non_blocking=True)
            tgt, w = bt["target"].to(dev), bt["weight"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = model(normalize(x)).float()
            pa, pb = y[:B], y[B:]
            inner = None
            if a.facet_lowpass or a.w_smooth:
                inner = facet_interior(tgt, w, bt["faceted"].to(dev))
            l_ssi, res, _ = ssi_loss(pa, lowpass_interior(tgt, inner) if a.facet_lowpass else tgt, w)
            gt16 = bt["gt16"].to(dev).float().view(-1, 1, 1)  # float16-stored GT: coarse-scale gradients only
            coarse = gt16.expand_as(w)
            if a.facet_lowpass:
                coarse = torch.maximum(coarse, inner)
            l_grad = gradient_loss(res, w, coarse_only=coarse)
            l_smooth = smooth_loss(pa, inner, bt["raw"].to(dev)) if a.w_smooth else pa.sum() * 0
            l_edge = edge_loss(res, w, edge_band(tgt, w), no_grad=bt["gt16"].to(dev)) if a.w_edge else pa.sum() * 0
            l_dist = distill_grad_loss(pa, bt["teacher"].to(dev), bt["dmask"].to(dev)) if a.w_distill else pa.sum() * 0
            l_flat = flat_loss(res, tgt, w, bt["raw"].to(dev)) if a.w_flat else pa.sum() * 0
            l_log = log_depth_loss(pa, tgt, w, a.log_min_range) if a.w_log else pa.sum() * 0
            l_sky = sky_far_loss(pa, tgt, w, bt["sky"].to(dev), margin=a.sky_margin, erode=a.sky_erode) if a.w_sky else pa.sum() * 0
            mode = bt["mode"].to(dev)
            l_t = pa.sum() * 0
            pair = mode == 1
            if pair.any():
                l_t = l_t + temporal_pair_loss(pa[pair], pb[pair], tgt[pair], w[pair], bt["raw"].to(dev)[pair], bt["raw_b"].to(dev)[pair])
            if (~pair).any():
                idx = (~pair).nonzero()[:, 0]
                l_t = l_t + shift_consistency_loss(pa[idx], pb[idx], bt["dx"][idx.cpu()], bt["dy"][idx.cpu()])
            if not a.w_prior:
                l_prior = pa.sum() * 0
            elif a.prior_mode == "interior":
                l_prior = interior_kd_loss(pa, bt["teacher"].to(dev), bt["dmask"].to(dev), tgt, w)
            else:
                l_prior = prior_loss(pa, bt["teacher"].to(dev), bt["dmask"].to(dev), w, bt["sky"].to(dev))
            l_kd = pa.sum() * 0
            if kd is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    yk = kd(normalize(bt["img"].to(dev))).float()
                ok = torch.ones_like(yk)
                l_kd, rk, _ = ssi_loss(pa, yk, ok)
                l_kd = l_kd + a.w_grad * gradient_loss(rk, ok)
            loss = a.w_kd * l_kd + l_ssi + a.w_grad * l_grad + a.w_edge * l_edge + a.w_distill * l_dist + a.w_temporal * l_t
            loss = loss + a.w_flat * l_flat + a.w_sky * l_sky + a.w_log * l_log + a.w_prior * l_prior + a.w_smooth * l_smooth
            l_halo = halo_loss(res, tgt, w) if a.w_halo else pa.sum() * 0
            if a.w_halo < 0 and st.get("w_halo") is None:  # calibration: measure, do not train on it yet
                cal = st.setdefault("halo_cal", [0.0, 0.0, 0])
                cal[0], cal[1], cal[2] = cal[0] + float(loss.detach()), cal[1] + float(l_halo.detach()), cal[2] + 1
                if cal[2] >= a.halo_calib:
                    f = -a.w_halo
                    st["w_halo"] = f / (1 - f) * cal[0] / max(cal[1], 1e-8)
                    note(f"halo loss weight calibrated: {st['w_halo']:.4g} (mean total {cal[0] / cal[2]:.4g}, "
                         f"halo {cal[1] / cal[2]:.4g} over {cal[2]} steps -> {f:.0%} of the loss)")
            w_halo = a.w_halo if a.w_halo > 0 else (st.get("w_halo") or 0.0)
            loss = loss + w_halo * l_halo
            l_flow = pa.sum() * 0
            if clip_it is not None:  # temporal consistency on real consecutive frames (images + engine motion only)
                cb = next(clip_it)
                nc = cb["cur"].shape[0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    yc = model(normalize(torch.cat([cb["cur"], cb["prev"]]).to(dev, non_blocking=True))).float()
                l_flow = flow_consistency_loss(yc[:nc], yc[nc:], cb["flow"].to(dev), cb["mask"].to(dev))
                if a.w_flow < 0 and st.get("w_flow") is None:  # calibration: measure, do not train on it yet
                    fc = st.setdefault("flow_cal", [0.0, 0.0, 0])
                    fc[0], fc[1], fc[2] = fc[0] + float(loss.detach()), fc[1] + float(l_flow.detach()), fc[2] + 1
                    if fc[2] >= a.flow_calib:
                        f = -a.w_flow
                        st["w_flow"] = f / (1 - f) * fc[0] / max(fc[1], 1e-8)
                        note(f"temporal (flow) weight calibrated: {st['w_flow']:.4g} (mean total {fc[0] / fc[2]:.4g}, "
                             f"flow term {fc[1] / fc[2]:.4g} over {fc[2]} steps -> {f:.0%} of the loss)")
                w_flow = a.w_flow if a.w_flow > 0 else (st.get("w_flow") or 0.0)
                loss = loss + w_flow * l_flow
            if not torch.isfinite(loss):
                terms = {"ssi": l_ssi, "grad": l_grad, "edge": l_edge, "temporal": l_t, "flat": l_flat, "sky": l_sky, "log": l_log, "prior": l_prior}
                bad_t = [k for k, v in terms.items() if not torch.isfinite(torch.as_tensor(v)).all()]
                note(f"non-finite loss ({','.join(bad_t)}), batch skipped")
                # drop this batch's autograd graph before the next forward (keeping it alive doubled VRAM -> OOM)
                del loss, y, pa, pb, res, l_ssi, l_grad, l_edge, l_dist, l_t, l_kd, l_flat, l_sky, l_log, l_prior, terms
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if a.cycle_steps:  # step-based: cycle k spans steps [k * N, (k + 1) * N), peak x0.7 per cycle
                k_, r_ = divmod(st["step"], a.cycle_steps)
                st["cycle_peak"], frac = 0.7 ** k_, r_ / a.cycle_steps
            else:
                ct = now() - st["cycle_t0"]
                if ct > a.cycle_minutes * 60:  # next cycle
                    st["cycle_t0"], st["cycle_peak"], ct = now(), st["cycle_peak"] * 0.7, 0.0
                    note(f"new LR cycle, peak x{st['cycle_peak']:.2f}")
                frac = min(1.0, ct / (a.cycle_minutes * 60))
            sc = st["cycle_peak"] * min(1.0, (st["step"] + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g_, lr0 in zip(opt.param_groups, (a.lr_backbone, a.lr_head)):
                g_["lr"] = lr0 * sc
            opt.step()
            if w0 is not None:
                with torch.no_grad():
                    for p_, p0 in w0:
                        p_.sub_(a.l2sp * (p_ - p0))
            st["step"] += 1
            if a.ema and st["step"] >= a.ema_start:
                with torch.no_grad():
                    for k_e, v_e in model.state_dict().items():
                        if not v_e.is_floating_point():
                            ema[k_e] = v_e.clone()
                        elif k_e not in ema:
                            ema[k_e] = v_e.detach().float().clone()
                        else:
                            ema[k_e].lerp_(v_e.float(), 1 - a.ema)
            if st["step"] % 20 == 0 or st["step"] == 1:
                rec = {"step": st["step"], "t": round(now(), 1), "lr_sc": round(sc, 4), "loss": round(loss.item(), 5),
                       "ssi": round(l_ssi.item(), 5), "grad": round(float(l_grad), 5), "edge": round(float(l_edge), 5),
                       "distill": round(float(l_dist), 5), "temporal": round(float(l_t), 5), "flowc": round(float(l_flow), 5), "flat": round(float(l_flat), 5), "sky": round(float(l_sky), 5), "log": round(float(l_log), 5), "kd": round(float(l_kd), 5), "prior": round(float(l_prior), 5),
                       "vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
            if st["step"] % a.save_every == 0 or now() - st.get("_last_save", 0) > a.save_minutes * 60:
                st["_last_save"] = now()
                save()
            if now() - last_eval > a.eval_minutes * 60 or (a.eval_steps and st["step"] % a.eval_steps == 0
                                                           and not (a.max_steps and st["step"] >= a.max_steps)):
                save()
                if a.eval_steps and st["step"] % a.eval_steps == 0:  # kept for offline selection / comparison
                    save(f"step{st['step']}.pt")
                    save_ema(f"ema{st['step']}.pt")
                evaluate()
                last_eval = st["last_eval_t"] = now()
            if now() - last_scan > a.rescan_minutes * 60:
                last_scan = now()
                fr = discover(a.datasets, names)
                found = [os.path.basename(r) for r in fr]
                grown = [os.path.basename(r) for r in fr
                         if _count(r) >= max(1.25 * st.get("counts", {}).get(os.path.basename(r), 1e9),
                                             st.get("counts", {}).get(os.path.basename(r), 1e9) + 150)
                         or _split_mtime(r) != st.get("splits", {}).get(os.path.basename(r), _split_mtime(r))]
                if a.prior and a.w_prior:  # prior cache filled in: those frames join the sampler
                    pn = _prior_count(a.prior, a.prior_model)
                    if pn >= st.get("prior_n", 0) + max(2000, 0.25 * st.get("prior_n", 0)):
                        grown.append(f"prior cache {st.get('prior_n', 0)} -> {pn}")
                if grown:
                    note(f"datasets grown or re-split: {grown}")
                if found != st["datasets"] or grown:
                    note(f"datasets changed: {st['datasets']} -> {found}")
                    new_game = found != st["datasets"]
                    save()
                    build()
                    if new_game:  # a new game restarts the LR cycle; a grown one just joins the sampler
                        st["cycle_t0"], st["cycle_peak"] = now(), 1.0
                    evaluate()
                    last_eval = st["last_eval_t"] = now()
                    break  # new loader
            if now() > end or stop["flag"] or (a.max_steps and st["step"] >= a.max_steps):
                done = True
                break
    save()
    if stop["flag"]:
        note(f"SIGTERM: saved at step {st['step']}")
        return 0
    save_ema("student_ema.pt")
    evaluate()
    open(os.path.join(a.out, "DONE"), "w").write(f"{st['step']}\n")
    note(f"done at step {st['step']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

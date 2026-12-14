# SPDX-License-Identifier: MIT-0
"""Student training.

    python -m refrakt_ml.train --data DIR [--data DIR2 ...] --out RUN_DIR [--minutes 60 | --steps N]

Loss per batch:
  SSI L1 + gradient matching on the combined target: real engine depth where valid (weight 1), teacher
  labels on the rest (weight teacher_weight * arbitration weight; full weight on samples without real depth);
  + temporal term: real consecutive frames -> static-pixel flicker loss; otherwise a synthetic pair
  (shifted, re-jittered view) -> shift consistency.
Checkpoints: RUN_DIR/student.pt (latest) ; RUN_DIR/log.jsonl.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from .data import DepthSet, load_meta, normalize, split_groups
from .losses import gradient_loss, shift_consistency_loss, ssi_loss, temporal_pair_loss
from .student import Student


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="da2s", choices=("da2s", "moge2s"))
    ap.add_argument("--resume")
    ap.add_argument("--init", help="start from this student.pt's weights (fresh optimiser, step 0)")
    ap.add_argument("--resume-elapsed", type=float, help="seconds already trained (for --minutes/--cosine); default: from the checkpoint")
    ap.add_argument("--holdout", action="append", default=[], help="game, map or game/map to keep out of training")
    ap.add_argument("--limit", type=int, help="use only the first N records (smoke runs)")
    ap.add_argument("--h", type=int, default=294)
    ap.add_argument("--w", type=int, default=518)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this wall time (0 = steps only)")
    ap.add_argument("--lr-backbone", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=5e-5)
    ap.add_argument("--w-grad", type=float, default=0.5)
    ap.add_argument("--w-temporal", type=float, default=0.2)
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=200, help="linear LR warm-up steps")
    ap.add_argument("--cosine", action="store_true", help="cosine LR decay over --minutes (or --steps)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.h % 14 or a.w % 14:
        raise SystemExit("--h/--w must be multiples of 14")

    recs = [r for d in a.data for r in load_meta(d)]
    tr, ev = split_groups(recs, a.holdout)
    if a.limit:
        tr = tr[: a.limit]
    print(f"train {len(tr)} samples, held out {len(ev)}", flush=True)
    ds = DepthSet(tr, a.h, a.w, teacher_weight=a.teacher_weight, epoch_len=max(len(tr), 1000))
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0)
    dev = a.device
    model = Student(a.start).to(dev).train()
    opt = torch.optim.AdamW(model.param_groups(a.lr_backbone, a.lr_head), weight_decay=1e-4)
    step = 0
    elapsed0 = 0.0
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"initialised from {a.init}", flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        elapsed0 = a.resume_elapsed if a.resume_elapsed is not None else ck.get("elapsed", 0.0)
        print(f"resumed {a.resume} at step {step}, {elapsed0:.0f} s already trained", flush=True)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time() - elapsed0  # wall-time budget and cosine schedule continue across resumes

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": time.time() - t0, "start": a.start, "config": model.net.config.to_dict() if hasattr(model.net, "config") else None,
                    "h": a.h, "w": a.w, "args": vars(a)}, os.path.join(a.out, "student.pt.tmp"))
        os.replace(os.path.join(a.out, "student.pt.tmp"), os.path.join(a.out, "student.pt"))

    done = False
    while not done:
        for bt in dl:
            B = bt["img"].shape[0]
            x = torch.cat([bt["img"], bt["img_b"]]).to(dev, non_blocking=True)
            tgt, w = bt["target"].to(dev), bt["weight"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                y = model(normalize(x)).float()
            pa, pb = y[:B], y[B:]
            l_ssi, res, _ = ssi_loss(pa, tgt, w)
            l_grad = gradient_loss(res, w)
            mode = bt["mode"].to(dev)
            l_t = pa.sum() * 0
            pair = mode == 1
            if pair.any():
                l_t = l_t + temporal_pair_loss(pa[pair], pb[pair], tgt[pair], w[pair], bt["raw"].to(dev)[pair], bt["raw_b"].to(dev)[pair])
            if (~pair).any():
                idx = (~pair).nonzero()[:, 0]
                l_t = l_t + shift_consistency_loss(pa[idx], pb[idx], bt["dx"][idx.cpu()], bt["dy"][idx.cpu()])
            loss = l_ssi + a.w_grad * l_grad + a.w_temporal * l_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            frac = min(1.0, (time.time() - t0) / (a.minutes * 60)) if a.minutes else min(1.0, step / a.steps)
            sc = min(1.0, (step + 1) / max(1, a.warmup)) * ((0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))) if a.cosine else 1.0)
            for g_, lr0 in zip(opt.param_groups, (a.lr_backbone, a.lr_head)):
                g_["lr"] = lr0 * sc
            opt.step()
            step += 1
            if step % 10 == 0 or step == 1:
                rec = {"step": step, "t": round(time.time() - t0, 1), "loss": round(loss.item(), 5), "ssi": round(l_ssi.item(), 5),
                       "grad": round(float(l_grad.detach()), 5), "temporal": round(float(l_t.detach()), 5)}
                if dev.startswith("cuda"):
                    rec["vram_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step % a.save_every == 0:
                save()
            if step >= a.steps or (a.minutes and time.time() - t0 > a.minutes * 60):
                done = True
                break
    save()
    print(f"saved {os.path.join(a.out, 'student.pt')} at step {step} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

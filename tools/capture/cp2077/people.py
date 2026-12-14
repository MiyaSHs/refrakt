# SPDX-License-Identifier: MIT-0
"""Character coverage of Cyberpunk 2077 frames: tag each frame with the tallest detected person (share of the
frame height), so captures can be steered toward close / medium characters and counted.

    people.py [SESSION ...] [--data ~/.cache/refrakt/datasets/cp2077] [--all-new] [--report]

Detector: torchvision Faster R-CNN MobileNetV3-FPN (COCO, CPU, 640 px input; weights fetched by torchvision into
~/.cache/torch, used only to measure the dataset, nothing is trained on its output). Results go to
DATA/people.json {id: tallest person height / frame height, 0 = none} (score >= 0.6).
--report prints the share of frames with a person >= 15 % / >= 30 % of the frame height.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def detector():
    import torch
    import torchvision
    torch.set_num_threads(4)
    w = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.6).eval()
    return m


def tallest(m, path):
    import torch
    im = Image.open(path).convert("RGB")
    im.draft("RGB", (640, 360))
    im = im.resize((640, 360), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        o = m([x])[0]
    h = [float(b[3] - b[1]) / 360 for b, l in zip(o["boxes"], o["labels"]) if int(l) == 1]
    return round(max(h), 3) if h else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    ap.add_argument("--all-new", action="store_true", help="every frame with a cp_shot tag")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    pp = os.path.join(a.data, "people.json")
    res = json.load(open(pp)) if os.path.exists(pp) else {}
    recs = [json.loads(l) for l in open(os.path.join(a.data, "meta.jsonl")) if l.strip()]
    todo = [r for r in recs if r["id"] not in res and ((a.all_new and "cp_shot" in r) or r.get("session") in a.sessions)]
    if todo:
        m = detector()
        for i, r in enumerate(todo):
            res[r["id"]] = tallest(m, os.path.join(a.data, r["id"] + ".png"))
            if i % 50 == 49:
                json.dump(res, open(pp + ".tmp", "w"))
                os.replace(pp + ".tmp", pp)
        json.dump(res, open(pp + ".tmp", "w"))
        os.replace(pp + ".tmp", pp)
    if a.report:
        ids = {r["id"]: r for r in recs if "cp_shot" in r}
        v = np.array([res[i] for i in ids if i in res])
        if v.size:
            print(f"people: {v.size} frames scored, person >= 15 % of height: {(v >= 0.15).mean():.1%}, "
                  f">= 30 %: {(v >= 0.3).mean():.1%}, any: {(v > 0).mean():.1%}")
        by = {}
        for i, r in ids.items():
            if i in res:
                by.setdefault(r["session"], []).append(res[i] >= 0.15)
        for s, l in sorted(by.items()):
            print(f"  {s}: {np.mean(l):.0%} of {len(l)}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT-0
"""Status of the raw GMod recording sessions: mode, map, size, raw files left, ingested / flow GT done.

    python3 rec_status.py

Used for disk cleanup: a shots session that is ingested (gmod-anime) or a clip session with .flow_gt_done
(gmod-clips) can have its raw files deleted; "PARTIAL" = no gmod_session.json (game or driver killed).
"""
import glob
import json
import os
import subprocess

H = os.path.expanduser("~")
anime = set()
for l in open(f"{H}/.cache/refrakt/datasets/gmod-anime/meta.jsonl"):
    anime.add(json.loads(l).get("session"))
clips = set()
mp = f"{H}/.cache/refrakt/datasets/gmod-clips/meta.jsonl"
if os.path.exists(mp):
    for l in open(mp):
        clips.add(json.loads(l).get("session"))
for d in sorted(glob.glob(f"{H}/.cache/refrakt/train-gmod/rec*/gmod.exe-*")):
    g = os.path.join(d, "gmod_session.json")
    j = json.load(open(g)) if os.path.exists(g) else {}
    name = os.path.basename(d)
    size = subprocess.run(["du", "-sm", d], capture_output=True, text=True).stdout.split()[0]
    raw = len(glob.glob(d + "/*.raw"))
    mode = j.get("mode", "shots") if j else "PARTIAL"
    tag = name.split("-")[-1]  # build_dataset work sessions are named map__rN__HHMMSS__split
    ing = any(s and tag in s for s in anime) if mode == "shots" else (name in clips)
    flow_done = os.path.exists(os.path.join(d, ".flow_gt_done"))
    print(f"{d.split('train-gmod/')[1]:45s} {mode:8s} {j.get('map', '?'):22s} {size:>6s} MB raw={raw:5d} "
          f"ingested={ing} flow_gt_done={flow_done}")

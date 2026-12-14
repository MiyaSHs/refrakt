# SPDX-License-Identifier: MIT-0
"""Hero model list from your own workshop item lists, with a hero-test hold-out of ~15 % of models per source.

    hero_models.py --source TAG=IDS_FILE [--source TAG2=IDS_FILE2 ...] [--index INDEX.json ...]

Each IDS_FILE is a text file you supply (one workshop item id per line); TAG is the source label written into the
dataset meta ("source"). An item listed under several sources gets the first one given. Item -> model lists come
from the prepare_addons.py indexes (default: every index*.json in ~/.cache/refrakt/train-gmod and
~/.cache/refrakt/hero). Models already used in train frames stay train; already-test models stay test.
Writes hero_models.json: [{mdl, item, name, source, split}] and hero_sources.json {item: source}."""
import argparse, glob, json, os, random, collections
H = os.path.expanduser("~/.cache/refrakt/hero")
T = os.path.expanduser("~/.cache/refrakt/train-gmod")
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--source", action="append", required=True, metavar="TAG=IDS_FILE",
                help="source tag and its item id list (repeatable; first listed wins)")
ap.add_argument("--index", action="append", default=None, help="prepare_addons.py index json (repeatable)")
a = ap.parse_args()
ix = {}
for p in a.index or sorted(glob.glob(T + "/index*.json")) + sorted(glob.glob(H + "/index*.json")):
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            if v.get("models"):
                ix[k] = v
src = {}
for spec in a.source:
    tag, _, path = spec.partition("=")
    if not tag or not path:
        ap.error(f"--source wants TAG=IDS_FILE, got {spec!r}")
    for l in open(os.path.expanduser(path)):
        if l.strip():
            src.setdefault(l.strip(), tag.lower())
# model usage so far (frames in gmod-anime): train / test
use = collections.defaultdict(set)
for l in open(os.path.expanduser("~/.cache/refrakt/datasets/gmod-anime/meta.jsonl")):
    r = json.loads(l)
    for m in r.get("models") or []:
        use[m["mdl"]].add(r.get("split"))
plan = json.load(open(T + "/split_plan.json"))
psplit = {m["mdl"]: m.get("split") for m in plan.get("models", [])}
out = []
rng = random.Random(11)
prev_item = {}
if os.path.exists(H + "/hero_models.json"):
    for m in json.load(open(H + "/hero_models.json")):
        prev_item[m["item"]] = m["split"]
for item, s in sorted(src.items()):
    if item not in ix:
        continue
    for m in ix[item]["models"]:
        out.append({"mdl": m["mdl"], "item": item, "name": m.get("name", ""), "source": s})
by = collections.defaultdict(list)
for m in out:
    by[m["source"]].append(m)
for s, ms in by.items():
    # hold out whole items (all models of a pack together), ~15 % of models; never items seen in train frames
    items = collections.defaultdict(list)
    for m in ms:
        items[m["item"]].append(m)
    cand = [i for i, xs in items.items() if not any("train" in use[x["mdl"]] for x in xs)]
    forced = [i for i, xs in items.items() if any(psplit.get(x["mdl"]) == "test" for x in xs)]
    # stable across re-runs: items already in hero_models.json keep their split
    forced += [i for i in items if prev_item.get(i) == "test"]
    cand = [i for i in cand if i not in prev_item]
    rng.shuffle(cand)
    test, n = set(forced), sum(len(items[i]) for i in forced)
    for i in cand:
        if n >= 0.15 * len(ms):
            break
        if i not in test:
            test.add(i); n += len(items[i])
    for m in ms:
        m["split"] = "test" if m["item"] in test else "train"
    print(s, "models", len(ms), "items", len(items), "hero-test models", sum(m["split"] == "test" for m in ms),
          "items", len(test))
json.dump(out, open(H + "/hero_models.json", "w"), indent=0)
json.dump(src, open(H + "/hero_sources.json", "w"))

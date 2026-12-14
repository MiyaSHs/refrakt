# SPDX-License-Identifier: MIT-0
"""Plan the GMod anime capture (model/map split, per-map model subsets) and run it map by map.

    python3 plan_and_run.py --index index.json --maps maps.txt --test-maps a,b,c --rec REC_ROOT \
        --split-out split.json [--shots 150] [--per-map 48] [--rounds 1] [--dry]

The split is by workshop ITEM (all outfits/variants of one character stay on one side): items are
shuffled with a fixed seed and moved to the test side until >= --test-frac of the playermodels are
held out. Each train-map session gets a rotating slice of train models plus a few test models (frames
whose scene uses test models are test frames); test-map sessions draw from all models. Before each
session the runner checks that the user has not started a game (Steam game / Sober); if so it stops.
Sessions already completed (gmod_session.json with done=true for that map/round) are skipped.

Clip sessions (ground-truth optical flow, gmod_drive.py --mode clip) are extra plan entries: after the
shots session of (map, round), a clip session of the same map runs when crc32("map:round:clip") < --clip-frac
(stable across restarts); --clip-sessions map[:round],... forces those; --after-clip runs after every clip session (e.g.
tools/capture/flow/gmod_flow_gt.py). Default: no clip sessions (identical to before).
"""
import argparse
import fcntl
import glob
import json
import os
import random
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def user_gaming():
    """A game the user started: a Steam-launched game (SteamLaunch reaper) or Sober."""
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if ("SteamLaunch AppId=" in line or "/sober" in line.lower() or "vinegarhq.sober" in line.lower()) \
                and "refrakt" not in line:
            return line.strip()
    return None


def make_split(index, test_frac, seed):
    items = sorted(i for i, v in index.items() if v["models"])
    rng = random.Random(seed)
    rng.shuffle(items)
    total = sum(len(index[i]["models"]) for i in items)
    test, n = set(), 0
    for i in items:
        if n >= test_frac * total:
            break
        if len(index[i]["models"]) > 0.05 * total:  # keep giant packs (Genshin) on the train side
            continue
        test.add(i)
        n += len(index[i]["models"])
    models, seen = [], set()
    for i in items:
        for m in index[i]["models"]:
            if m["mdl"] in seen:  # the same model re-uploaded in another item
                continue
            seen.add(m["mdl"])
            models.append({"mdl": m["mdl"], "item": i, "name": m["name"], "split": "test" if i in test else "train"})
    return models, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--maps", required=True, help="file: one map per line: <map> <item id or 'base'>")
    ap.add_argument("--test-maps", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--split-out", required=True)
    ap.add_argument("--shots", type=int, default=150)
    ap.add_argument("--per-map", type=int, default=48)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-s", type=float, default=1200)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--stylized-items", help="file of item ids with stylized proportions (chibi, cartoon, anthro...)")
    ap.add_argument("--hold-min", type=float, default=75, help="release capture-slot-1.lock after this long")
    ap.add_argument("--pause-min", type=float, default=1.5, help="then leave the slot to other games this long")
    ap.add_argument("--priority-items", help="file of item ids captured first (stylized authors); 15 %% of them held out")
    ap.add_argument("--stop-at", default="18:50", help="no new session after this local time (HH:MM)")
    ap.add_argument("--after", default="", help="shell command run after every session (dataset update)")
    ap.add_argument("--rec-all", default="", help="comma-separated rec roots of all instances (done/shot totals)")
    ap.add_argument("--claims", default="", help="dir of (map, round) claim files shared by parallel instances")
    ap.add_argument("--no-slot", action="store_true", help="a supervisor holds capture-slot-1.lock")
    ap.add_argument("--pause-file", default="",
                    help="comma-separated files: while any exists, start no new session (<file>.<tag>.ack written)")
    ap.add_argument("--allow-user-game", action="store_true",
                    help="keep capturing while the user plays (light load; the supervisor guards VRAM/RAM)")
    ap.add_argument("--gm-root", default="", help="this instance's GMod tree (default: the driver's)")
    ap.add_argument("--round-shots", type=int, default=120, help="shots per model round inside one map load")
    ap.add_argument("--tag", default="", help="instance tag for logs and claims")
    ap.add_argument("--dark-file", help="build_dataset's dark_dropped.json: maps with >50%% dark frames are skipped")
    ap.add_argument("--hero", default=os.path.expanduser("~/.cache/refrakt/train-gmod/hero.json"), help="hero.json: {frac, models: hero_models.json, cfg: {...}}: that share of "
                    "shots sessions uses only the hero models (their own hero-test hold-out) with the hero framing cfg")
    ap.add_argument("--clip-frac", type=float, default=0.0, help="share of sessions run in clip mode (flow GT)")
    ap.add_argument("--clip-sessions", default="", help="map[:round],... always run in clip mode")
    ap.add_argument("--clips", type=int, default=16, help="clips per clip-mode session")
    ap.add_argument("--clip-fps", type=int, default=30)
    ap.add_argument("--after-clip", default="", help="shell command run after every clip session (flow GT build)")
    a = ap.parse_args()

    maps = [l.split() for l in open(a.maps) if l.strip() and not l.startswith("#")]
    test_maps = set(a.test_maps.split(","))
    state = {"mtime": None, "models": []}

    def hero_conf():
        if not a.hero or not os.path.isfile(a.hero):
            return None
        try:
            h = json.load(open(a.hero))
            h["list"] = json.load(open(os.path.expanduser(h["models"])))
            return h
        except (OSError, ValueError, KeyError):
            return None

    def hero_split():
        h = hero_conf()
        return {m["mdl"]: m["split"] for m in h["list"]} if h else {}

    def load():
        """(Re)build the split from the index; new items keep the seeded 15 % rule, known models keep theirs."""
        mt = (os.path.getmtime(a.index),
              os.path.getmtime(a.stylized_items) if a.stylized_items and os.path.isfile(a.stylized_items) else 0)
        if mt == state["mtime"]:
            return
        state["mtime"] = mt
        index = json.load(open(a.index))
        if os.path.isfile(a.split_out):
            old = json.load(open(a.split_out))
            known = {m["mdl"]: m["split"] for m in old["models"]}
            models, _ = make_split(index, a.test_frac, a.seed)
            test_items = set(old["test_items"])
            for m in models:
                m["split"] = known.get(m["mdl"], "test" if m["item"] in test_items else "train")
            rng = random.Random(a.seed + 1)
            for it in sorted({m["item"] for m in models if m["mdl"] not in known}):
                if rng.random() < a.test_frac:
                    test_items.add(it)
                    for m in models:
                        if m["item"] == it:
                            m["split"] = "test"
        else:
            models, test_items = make_split(index, a.test_frac, a.seed)
        sty = set(open(a.stylized_items).read().split()) if a.stylized_items and os.path.isfile(a.stylized_items) else set()
        pri = set(open(a.priority_items).read().split()) if a.priority_items and os.path.isfile(a.priority_items) else set()
        # priority (stylized-author) items new to the split: exactly ~15 % of them held out
        known_items = {m["item"] for m in old["models"]} if os.path.isfile(a.split_out) else set()
        fresh = sorted({m["item"] for m in models if m["item"] in pri and m["item"] not in known_items})
        if fresh:  # top the held-out share of all priority items up to ~test_frac with the fresh ones
            r2 = random.Random(a.seed + 2 + len(known_items))
            r2.shuffle(fresh)
            all_pri = {m["item"] for m in models if m["item"] in pri}
            held = {m["item"] for m in models if m["item"] in pri and m["item"] not in fresh and m["split"] == "test"}
            need = max(0, round(a.test_frac * len(all_pri)) - len(held))
            hold = set(fresh[:need])
            for m in models:
                if m["item"] in fresh:
                    m["split"] = "test" if m["item"] in hold else "train"
            test_items = (set(test_items) - set(fresh)) | hold
        for m in models:
            m["stylized"] = m["item"] in sty
            m["priority"] = m["item"] in pri
        hs = hero_split()
        for m in models:
            if m["mdl"] in hs:
                m["split"] = hs[m["mdl"]]
        test_items = set(test_items) | {m["item"] for m in models if m["mdl"] in hs and hs[m["mdl"]] == "test"}
        split = {"by": "workshop item (character), plus whole maps, plus bone-scale presets tinybody/longneck",
                 "stylized_items": sorted(sty & set(index)), "test_bone_presets": ["longneck", "tinybody"],
                 "test_items": sorted(test_items), "test_maps": sorted(test_maps),
                 "train_maps": sorted(m[0] for m in maps if m[0] not in test_maps),
                 "models": models,
                 "rule": "test frame = any test model or test bone preset in the shot OR map in test_maps; train = the rest"}
        os.makedirs(os.path.dirname(os.path.abspath(a.split_out)), exist_ok=True)
        json.dump(split, open(a.split_out + f".{os.getpid()}.tmp", "w"), indent=1)
        os.replace(a.split_out + f".{os.getpid()}.tmp", a.split_out)
        state["models"] = models
        n_te = sum(m["split"] == "test" for m in models)
        print(f"models {len(models)} (train {len(models) - n_te}, test {n_te}, stylized "
              f"{sum(m['stylized'] for m in models)}), test items {len(test_items)}, maps {len(maps)} "
              f"(test {len(test_maps)})", flush=True)

    cnt_p = os.path.join(os.path.dirname(os.path.abspath(a.split_out)), "assign_counts.json")
    counts = json.load(open(cnt_p)) if os.path.isfile(cnt_p) else {}
    rng = random.Random(a.seed)

    def take(split, n):
        """n models of this split, least-used first (coverage before repeats)."""
        try:  # models seen missing from depth even with the depth pass (build_dataset's auto blocklist)
            block = json.load(open(os.path.expanduser("~/.cache/refrakt/train-gmod/depth_blocklist.json")))
        except (OSError, ValueError):
            block = {}
        pool = [m for m in state["models"] if m["split"] == split and block.get(m["mdl"], {}).get("frames", 0) < 2]
        pool.sort(key=lambda m: (counts.get(m["mdl"], 0), not m.get("priority"), rng.random()))
        sub = pool[:n]
        for m in sub:
            counts[m["mdl"]] = counts.get(m["mdl"], 0) + 1
        return sub

    load()
    roots = [a.rec] + [r for r in a.rec_all.split(",") if r and os.path.abspath(r) != os.path.abspath(a.rec)]

    def all_sessions():
        out = []
        for r in roots:
            for f in glob.glob(os.path.join(r, "*", "gmod_session.json")):
                try:
                    out.append(json.load(open(f)))
                except (OSError, ValueError):
                    pass
        return out

    targets = {}

    def count_done():
        sd = {}
        for j in all_sessions():
            if j.get("fixv", 0) < 3:  # captured before the depth-capture fix: recapture
                continue
            md = j.get("mode", "shots")
            key = (j["map"], j.get("round", 0), md)
            sd[key] = sd.get(key, 0) + j.get("shots", 0)
            targets[key] = min(targets.get(key, a.shots if md == "shots" else a.clips),
                               j.get("target", a.shots if md == "shots" else a.clips))
        return sd

    def is_done(key, got):
        return got >= 0.8 * targets.get(key, a.shots if key[2] == "shots" else a.clips)

    clip_set = {x.strip() for x in a.clip_sessions.split(",") if x.strip()}

    def wants_clip(mp, rnd):
        if mp in clip_set or f"{mp}:{rnd}" in clip_set:
            return True
        return zlib.crc32(f"{mp}:{rnd}:clip".encode()) / 2 ** 32 < a.clip_frac

    shots_done = count_done()
    done_maps = {k for k, v in shots_done.items() if is_done(k, v)}

    def claim(mp, rnd, mode="shots"):
        """Atomic (map, round) claim shared by the parallel instances; a dead owner's claim is taken over."""
        if not a.claims:
            return True
        os.makedirs(a.claims, exist_ok=True)
        cp = os.path.join(a.claims, f"{mp}__r{rnd}" + ("__clip" if mode == "clip" else ""))
        for _ in range(2):
            try:
                fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {a.tag}\n".encode())
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    pid = int(open(cp).read().split()[0])
                    os.kill(pid, 0)
                    return False  # another live instance has it
                except (OSError, ValueError, IndexError):
                    try:
                        os.unlink(cp)  # stale claim
                    except OSError:
                        pass
        return False

    def unclaim(mp, rnd, mode="shots"):
        if a.claims:
            try:
                os.unlink(os.path.join(a.claims, f"{mp}__r{rnd}" + ("__clip" if mode == "clip" else "")))
            except OSError:
                pass
    plan = [(rnd, mp, item, md) for rnd in range(a.rounds) for mp, item in maps
            for md in (("shots", "clip") if wants_clip(mp, rnd) else ("shots",))]
    lockp = os.path.expanduser("~/.cache/refrakt/locks/capture-slot-1.lock")
    slot, t_slot, fails = None, 0.0, 0
    hh, mm = map(int, a.stop_at.split(":"))

    def release():
        nonlocal slot
        if slot:
            slot.close()
            slot = None
            print(time.strftime("%H:%M:%S"), "released capture slot", flush=True)

    for rnd, mp, item, mode in plan:
        lt = time.localtime()
        if lt.tm_hour * 60 + lt.tm_min >= hh * 60 + mm:
            print("stop time reached", flush=True)
            break
        if (mp, rnd, mode) in done_maps:
            print("skip (done)", mp, rnd, flush=True)
            continue
        if a.dark_file and os.path.exists(a.dark_file):
            # mostly-black map (build_dataset drops frames with mean luma < 20): cap it at one round
            try:
                dark = json.load(open(a.dark_file)).get(mp, 0)
            except (OSError, ValueError):
                dark = 0
            tot = 0
            for j in all_sessions():
                if j.get("map") == mp:
                    tot += j.get("shots", 0)
            if tot and dark > 0.5 * tot:
                print("skip (dark map: %d of %d shots dropped)" % (dark, tot), mp, rnd, flush=True)
                continue
        if os.path.exists(os.path.join(a.rec, "XID_STOP")):
            print("XID_STOP present: no more GPU work", flush=True)
            return 3
        g = None if a.allow_user_game else user_gaming()
        if g:
            print("USER GAME RUNNING, stopping:", g, flush=True)
            return 2
        pfs = [f for f in a.pause_file.split(",") if f]
        while any(os.path.exists(f) for f in pfs):  # supervisor: slot lent to another agent, or RAM low
            for f in pfs:
                open(f + "." + (a.tag or "x") + ".ack", "w").write(str(os.getpid()))
            time.sleep(10)
        for f in pfs:
            try:
                os.unlink(f + "." + (a.tag or "x") + ".ack")
            except OSError:
                pass
        shots_done.update({k: v for k, v in count_done().items() if v > shots_done.get(k, 0)})
        K = (mp, rnd, mode)
        if is_done(K, shots_done.get(K, 0)):
            print("skip (done)", mp, rnd, flush=True)
            continue
        if not claim(mp, rnd, mode):
            print("skip (claimed by another instance)", mp, rnd, flush=True)
            continue
        load()
        with open(cnt_p + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if os.path.isfile(cnt_p):
                counts.clear()
                counts.update(json.load(open(cnt_p)))
            sub = []
            n_sets = 1 if mode == "clip" else max(1, -(-a.shots // a.round_shots))
            for rs in range(1, n_sets + 1):  # one model set per round of the load
                if mp in test_maps:
                    part = take("test", a.per_map // 2) + take("train", a.per_map - a.per_map // 2)
                else:
                    n_te = max(4, a.per_map // 6)
                    part = take("train", a.per_map - n_te) + take("test", n_te)
                for m in part:
                    m = dict(m)
                    m["rset"] = rs
                    sub.append(m)
            json.dump(counts, open(cnt_p + f".{os.getpid()}.tmp", "w"))
            os.replace(cnt_p + f".{os.getpid()}.tmp", cnt_p)
        hero = hero_conf() if mode != "clip" else None
        if hero and (not hero.get("maps") or mp in hero["maps"]) and random.random() < float(hero.get("frac", 0)):
            with open(cnt_p + ".lock", "a") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                if os.path.isfile(cnt_p):
                    counts.clear()
                    counts.update(json.load(open(cnt_p)))
                sub = []
                n_sets = max(1, -(-a.shots // a.round_shots))
                for rs in range(1, n_sets + 1):
                    mix = hero.get("mix") or {}  # source -> share of the session's models
                    for sp, n in (("test", max(4, a.per_map // 6)), ("train", a.per_map - max(4, a.per_map // 6))):
                        srcs = sorted({m.get("source") for m in hero["list"]})
                        w = {k: float(mix.get(k, 1.0 / len(srcs))) for k in srcs}
                        tw = sum(w.values()) or 1.0
                        for k in srcs:
                            nk = max(1, round(n * w[k] / tw))
                            pool = [dict(m, stylized=True) for m in hero["list"] if m["split"] == sp and m.get("source") == k]
                            pool.sort(key=lambda m: (counts.get(m["mdl"], 0), rng.random()))
                            for m in pool[:nk]:
                                counts[m["mdl"]] = counts.get(m["mdl"], 0) + 1
                                m["rset"] = rs
                                sub.append(m)
                json.dump(counts, open(cnt_p + f".{os.getpid()}.tmp", "w"))
                os.replace(cnt_p + f".{os.getpid()}.tmp", cnt_p)
            print("hero session:", len(sub), "hero models", flush=True)
        else:
            hero = None
        mfile = os.path.join(os.path.dirname(os.path.abspath(a.split_out)), f"models_{mp}_r{rnd}_{mode}.json")
        json.dump([{"mdl": m["mdl"], "item": m["item"], "split": m["split"], "stylized": m["stylized"],
                    "rset": m["rset"]} for m in sub],
                  open(mfile, "w"))
        cmd = [sys.executable, os.path.join(HERE, "gmod_drive.py"), "--map", mp, "--models", mfile,
               "--shots", str(a.shots), "--split", "test" if mp in test_maps else "train", "--rec", a.rec,
               "--seed", str(1000 * rnd + abs(hash(mp)) % 1000), "--max-s", str(a.max_s), "--round", str(rnd)]
        if item != "base":
            cmd += ["--items", item]
        if a.gm_root:
            cmd += ["--gm-root", a.gm_root]
        if mode == "clip":
            cmd += ["--mode", "clip", "--clips", str(a.clips), "--clip-fps", str(a.clip_fps)]
        if hero:
            cmd += ["--cfg-extra", json.dumps(dict(hero.get("cfg") or {}, hero=1))]
        print(time.strftime("%H:%M:%S"), "run", mp, "round", rnd, len(sub), "models",
              *(["(clip mode)"] if mode == "clip" else []), flush=True)
        if a.dry:
            continue
        if not a.no_slot and slot and time.time() - t_slot > a.hold_min * 60:
            release()
            time.sleep(a.pause_min * 60)  # let the other capture agents take their turn
        if not slot and not a.no_slot:
            slot = open(lockp, "a")
            print(time.strftime("%H:%M:%S"), "waiting for capture slot", flush=True)
            fcntl.flock(slot, fcntl.LOCK_EX)
            t_slot = time.time()
            print(time.strftime("%H:%M:%S"), "got capture slot", flush=True)
        # a session can end early when the game crashes (big maps, client ragdolls): relaunch the same
        # map for the missing shots, at most 2 extra launches
        got, launches = shots_done.get(K, 0), 0
        while not is_done(K, got) and launches < 3:
            before = set(glob.glob(os.path.join(a.rec, "*", "gmod_session.json")))
            c2 = list(cmd)
            if mode == "clip":
                c2[c2.index("--clips") + 1] = str(max(4, a.clips - got))
            else:
                c2[c2.index("--shots") + 1] = str(max(40, targets.get(K, a.shots) - got))
            c2[c2.index("--seed") + 1] = str(int(c2[c2.index("--seed") + 1]) + 7919 * launches)
            subprocess.run(c2 + ["--slot-held"])
            new = [f for f in glob.glob(os.path.join(a.rec, "*", "gmod_session.json")) if f not in before]
            g = sum(json.load(open(f)).get("shots", 0) for f in new)
            for f in new:
                t = json.load(open(f)).get("target")
                if t:
                    targets[K] = min(targets.get(K, a.shots), t)
            got += g
            launches += 1
            print(time.strftime("%H:%M:%S"), mp, "shots", g, f"(total {got}, launch {launches})", flush=True)
            if g == 0 or os.path.exists(os.path.join(a.rec, "XID_STOP")):
                break
            if any(os.path.exists(f) for f in pfs):  # slot lent / RAM low: no relaunch now
                print("pause requested: no relaunch", flush=True)
                break
        shots_done[K] = got
        unclaim(mp, rnd, mode)
        fails = 0 if got else fails + 1
        if fails >= 2:
            print("two sessions in a row without shots: stopping", flush=True)
            release()
            return 4
        if mode == "clip" and a.after_clip:
            subprocess.Popen(a.after_clip, shell=True)
        if a.after and mode == "shots":
            subprocess.Popen(a.after, shell=True)  # dataset update in the background (build_dataset.py serialises itself)
    release()
    return 0


if __name__ == "__main__":
    sys.exit(main())

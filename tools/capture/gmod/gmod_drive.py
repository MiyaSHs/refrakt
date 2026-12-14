# SPDX-License-Identifier: MIT-0
"""Run one Garry's Mod capture session (one map) and pair recorder frames with Lua shots.

    python3 gmod_drive.py --map gm_construct --models models.json --shots 150 --split train \
        --rec ~/.cache/refrakt/train-gmod/rec [--seed 1] [--max-s 900]

Writes data/refrakt/{cfg,models}.txt into the scratch GMod tree, starts gmod_launch.sh in injector
mode (KDISP must name the hidden kwin's Xwayland), then hand-shakes every shot: when Lua writes
state.txt = k (scene on screen for >= 8 frames), the driver waits for two new recorder captures,
assigns the second one to shot k and writes ack.txt = k. At the end the session dir gets
lua_shots.jsonl (Lua's shot records) and shot_frames.jsonl ({frame, k}); unassigned raw dumps are
deleted.

--mode clip (ground-truth optical flow, tools/capture/flow/gmod_flow_gt.py): --clips smooth camera
clips of 60-150 consecutive frames instead of shots. The recorder records EVERY presented frame
(REFRAKT_RECORD_EVERY=0) while data/refrakt/clip_rec.txt says "1" (REFRAKT_RECORD_TRIGGER), the game
runs at +fps_max --clip-fps, and the handshake is per clip: Lua writes state.txt = k once clip k is
recorded, the driver waits until frames.jsonl stops growing, logs the clip's capture range to
clip_frames.jsonl and acks. Nothing is pruned. The session dir gets lua_poses.jsonl (one camera/
character line per rendered clip frame), lua_clips.jsonl and clip_frames.jsonl.
"""
import argparse
import fcntl
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# capture-pipeline version: 3 = one scene view per frame (no monitors / water views / 3D sky), depth pass for
# see-through model materials, injector copy-extend (gmod_launch.sh). Frames below 3 are not trusted.
FIXV = 3


def nlines(p):
    try:
        with open(p) as f:
            return [l for l in f.read().splitlines() if l.strip()]
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--shots", type=int, default=150)
    ap.add_argument("--split", default="train", choices=("train", "test"))
    ap.add_argument("--rec", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-s", type=float, default=900)
    ap.add_argument("--gm-root", default=os.path.expanduser("~/.cache/refrakt/gmod-scratch/GarrysMod"))
    ap.add_argument("--znear", type=float, default=2.0)
    ap.add_argument("--zfar", type=float, default=40000.0)
    ap.add_argument("--rec-every", type=float, default=0.3)
    ap.add_argument("--store", default=os.path.expanduser("~/.cache/refrakt/gmod-addons"),
                    help="extracted items (ws_<id>/), symlinked into addons/ per session")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--slot-held", action="store_true", help="caller already holds capture-slot-1.lock")
    ap.add_argument("--items", default="", help="extra item ids to mount (the map's item)")
    ap.add_argument("--cfg-extra", default="{}", help="JSON merged into the Lua cfg (ab, survey, depth_fix, ...)")
    ap.add_argument("--mode", default="shots", choices=("shots", "clip"))
    ap.add_argument("--clips", type=int, default=16, help="clip mode: clips per session")
    ap.add_argument("--clip-fps", type=int, default=30, help="clip mode: fps_max (the recorder writes every frame)")
    ap.add_argument("--anim-frac", type=float, default=0.0, help="clip mode: share of clips with animated characters (masked out of the flow GT; default 0 = frozen poses, exact camera reprojection on characters)")
    ap.add_argument("--min-free-gb", type=float, default=40, help="clip mode: end the session below this much free disk")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the cleanup in `finally`

    gd = os.path.join(a.gm_root, "garrysmod")
    dd = os.path.join(gd, "data", "refrakt")
    os.makedirs(dd, exist_ok=True)
    clipm = a.mode == "clip"
    for f in ("state.txt", "ack.txt", "shots.txt", "floor.txt", "load_stats.txt", "survey.txt") + (
            ("poses.txt", "clips.txt") if clipm else ()):
        try:
            os.remove(os.path.join(dd, f))
        except OSError:
            pass
    trigger = os.path.join(dd, "clip_rec.txt")
    if clipm:
        open(trigger, "w").write("0")  # recorder idle until Lua starts a clip
    lua_dst = os.path.join(gd, "addons", "refrakt_capture", "lua", "autorun")
    os.makedirs(lua_dst, exist_ok=True)
    shutil.copy(os.path.join(HERE, "lua", "refrakt_capture.lua"), os.path.join(lua_dst, "refrakt_capture.lua"))
    cfg = {"shots": a.shots, "seed": a.seed, "map_split": a.split, "znear": a.znear, "zfar": a.zfar,
           "max_s": a.max_s - 120, "explore_s": 20, "test_model_frac": 0.15, "ragdoll_frac": 0.0, "light_frac": 0.3,
           "scale_frac": 0.3, "studio_frac": 0.3, "lineup_frac": 0.15, "lineup_studio_frac": 0.35, "void_frac": 0.12,
           "fixv": FIXV}
    if clipm:
        cfg.update(mode="clip", clips=a.clips, clip_fps=a.clip_fps, anim_frac=a.anim_frac, ragdoll_frac=0,
                   ack_timeout=30, clip_warmup=8)
    cfg.update(json.loads(a.cfg_extra))
    once = os.path.expanduser("~/.cache/refrakt/train-gmod/cfg_once.json")  # one shots session's overrides
    if not clipm and os.path.exists(once):
        try:
            cfg.update(json.load(open(once)))
            print("cfg_once applied:", open(once).read().strip(), flush=True)
        except ValueError:
            pass
        os.remove(once)
    json.dump(cfg, open(os.path.join(dd, "cfg.txt"), "w"))
    shutil.copy(a.models, os.path.join(dd, "models.txt"))
    # mount only this session's items: symlinks from the addon store (map item + model items)
    ad = os.path.join(gd, "addons")
    for e in os.listdir(ad):
        if e.startswith("ws_") and os.path.islink(os.path.join(ad, e)):
            os.remove(os.path.join(ad, e))
    items = {m["item"] for m in json.load(open(a.models))} | set(a.items.split(",") if a.items else [])
    for it in items:
        src = os.path.join(a.store, "ws_" + it)
        if os.path.isdir(src):
            os.symlink(src, os.path.join(ad, "ws_" + it))

    if a.slot_held:  # the caller (plan_and_run.py) holds capture-slot-1.lock across sessions
        slot = open(os.devnull)
        while free_vram() < int(os.environ.get("GM_VRAM_NEED", "6000")):
            print(f"waiting for VRAM: {free_vram()} MiB free", flush=True)
            time.sleep(30)
    else:
        slot = take_slot()
    print("capture slot", slot.name, flush=True)
    # disk guard: under GM_DISK_LOW GB free (default 100) start nothing until the ingest backlog (dataset
    # build / flow GT, which delete the raw dumps) brings it back over GM_DISK_RESUME GB (default 120)
    low, hi = float(os.environ.get("GM_DISK_LOW", "100")), float(os.environ.get("GM_DISK_RESUME", "120"))
    if shutil.disk_usage(a.rec if os.path.isdir(a.rec) else os.path.expanduser("~")).free < low * 2 ** 30:
        while shutil.disk_usage(os.path.expanduser("~")).free < hi * 2 ** 30:
            print(f"disk: {shutil.disk_usage(os.path.expanduser('~')).free / 2 ** 30:.0f} GB free < {hi:.0f}: waiting for ingest",
                  flush=True)
            time.sleep(60)
    os.makedirs(a.rec, exist_ok=True)
    before =set(glob.glob(os.path.join(a.rec, "*")))
    env = dict(os.environ, GM_REC=a.rec, REC_EVERY=str(a.rec_every), GM_ROOT=a.gm_root)
    extra = []
    if clipm:  # every presented frame, gated by the trigger file Lua writes around each clip
        env.update(REC_EVERY="0", REFRAKT_RECORD_TRIGGER=trigger, REFRAKT_RECORD_RING=os.environ.get("GM_CLIP_RING", "16"))
        extra = ["+fps_max", str(a.clip_fps)]
    logd = env.setdefault("GM_LOG", os.path.expanduser("~/.cache/refrakt/train-gmod/logs"))
    os.makedirs(logd, exist_ok=True)
    out = open(os.path.join(logd, f"game-{a.map}.out"), "w")
    proc = subprocess.Popen(["bash", os.path.join(HERE, "gmod_launch.sh"), "inject", a.map] + extra, env=env,
                            stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    sess = None
    pairs, last_state, done = [], None, False
    clips, n_acked = [], 0
    gone, last_gc = set(), 0.0
    state_p = os.path.join(dd, "state.txt")
    try:
        while time.time() - t0 < a.max_s and proc.poll() is None:
            if sess is None:
                new = [d for d in glob.glob(os.path.join(a.rec, "*")) if d not in before and os.path.isdir(d)]
                if new:
                    sess = max(new, key=os.path.getmtime)
                    print("session", sess, flush=True)
            try:
                s = open(state_p).read().strip()
            except OSError:
                s = ""
            if s == "done":
                done = True
                break
            if clipm and s and s != last_state and s.isdigit() and sess:
                last_state = s
                clips.append(clip_frames(os.path.join(sess, "frames.jsonl"), int(s), n_acked))
                n_acked = clips[-1]["n_end"]
                open(os.path.join(dd, "ack.txt"), "w").write(s)
                print(f"{a.map}: clip {s}: {clips[-1]['captures']} captures, {time.time() - t0:.0f} s", flush=True)
                if shutil.disk_usage(a.rec).free < a.min_free_gb * 2 ** 30:
                    print(f"under {a.min_free_gb} GB free disk: ending this session", flush=True)
                    break
            elif s and s != last_state and s.isdigit() and sess:
                last_state = s
                fp = os.path.join(sess, "frames.jsonl")
                n0 = len(nlines(fp))
                tw = time.time()
                while time.time() - tw < 6:
                    ls = nlines(fp)
                    if len(ls) >= n0 + 2:
                        fr = json.loads(ls[n0 + 1])
                        pairs.append({"frame": fr["frame"], "k": int(s)})
                        break
                    time.sleep(0.05)
                open(os.path.join(dd, "ack.txt"), "w").write(s)
                if len(pairs) % 25 == 0 and pairs:
                    print(f"{a.map}: {len(pairs)} shots, {time.time() - t0:.0f} s", flush=True)
            if sess and time.time() - last_gc > 3:
                last_gc = time.time()
                if free_vram() < int(os.environ.get("GM_VRAM_MIN", "2500")):
                    print("free VRAM under GM_VRAM_MIN: ending this session", flush=True)
                    break
                if xid_since(t0):
                    print("Xid in the kernel log: stopping all GPU work", flush=True)
                    open(os.path.join(a.rec, "XID_STOP"), "w").write("\n".join(xid_since(t0)))
                    break
                if not clipm:
                    prune(sess, {p["frame"] for p in pairs}, gone, margin=6)
            time.sleep(0.05)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        subprocess.run(["bash", os.path.join(HERE, "gmod_kill.sh")], env=env)
        out.close()
        slot.close()  # releases the flock
    if clipm:
        print(f"{a.map}: done={done} clips={len(clips)} in {time.time() - t0:.0f} s", flush=True)
        if not sess:
            return 1
        for src, dst in (("poses.txt", "lua_poses.jsonl"), ("clips.txt", "lua_clips.jsonl"), ("floor.txt", "lua_floor.txt")):
            if os.path.exists(os.path.join(dd, src)):
                shutil.copy(os.path.join(dd, src), os.path.join(sess, dst))
        with open(os.path.join(sess, "clip_frames.jsonl"), "w") as f:
            for c in clips:
                f.write(json.dumps(c) + "\n")
        json.dump({"map": a.map, "split": a.split, "znear": a.znear, "zfar": a.zfar, "seed": a.seed, "done": done,
                   "round": a.round, "mode": "clip", "clips": len(clips), "shots": len(clips), "clip_fps": a.clip_fps,
                   "fixv": FIXV},
                  open(os.path.join(sess, "gmod_session.json"), "w"))
        return 0
    print(f"{a.map}: done={done} shots={len(pairs)} in {time.time() - t0:.0f} s", flush=True)
    if not sess:
        return 1
    shutil.copy(os.path.join(dd, "shots.txt"), os.path.join(sess, "lua_shots.jsonl")) if os.path.exists(
        os.path.join(dd, "shots.txt")) else None
    for f in ("floor.txt", "load_stats.txt"):
        if os.path.exists(os.path.join(dd, f)):
            shutil.copy(os.path.join(dd, f), os.path.join(sess, "lua_" + f))
    with open(os.path.join(sess, "shot_frames.jsonl"), "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    try:  # Lua's map-size target: "<floor points> <cells> <target shots> <nav areas>"
        fl = [int(x) for x in open(os.path.join(dd, "floor.txt")).read().split()]
    except (OSError, ValueError):
        fl = []
    target = fl[2] if len(fl) > 2 else a.shots
    json.dump({"map": a.map, "split": a.split, "znear": a.znear, "zfar": a.zfar, "seed": a.seed, "done": done,
               "round": a.round, "shots": len(pairs), "fixv": FIXV, "target": target,
               "cells": fl[1] if len(fl) > 1 else None, "nav_areas": fl[3] if len(fl) > 3 else None},
              open(os.path.join(sess, "gmod_session.json"), "w"))
    prune(sess, {p["frame"] for p in pairs}, gone, margin=0)
    return 0


def clip_frames(fp, k, n0, settle=1.0, max_wait=20.0):
    """Clip k finished (trigger off): wait until the recorder's frames.jsonl stops growing, then
    -> {clip, n_start, n_end (line range of frames.jsonl), first/last recorder frame, captures}."""
    t, n, tn = time.time(), len(nlines(fp)), time.time()
    while time.time() - t < max_wait and time.time() - tn < settle:
        time.sleep(0.1)
        m = len(nlines(fp))
        if m != n:
            n, tn = m, time.time()
    ls = nlines(fp)[n0:n]
    fr = [json.loads(l)["frame"] for l in ls]
    return {"clip": k, "n_start": n0, "n_end": n, "first": fr[0] if fr else None, "last": fr[-1] if fr else None,
            "captures": len(fr)}


def take_slot(need_mib=6000):
    """The single GPU capture slot (locks/capture-slot-1.lock, shared with the other capture agents),
    held for the whole game session; then wait until at least need_mib of VRAM is free."""
    d = os.path.expanduser("~/.cache/refrakt/locks")
    os.makedirs(d, exist_ok=True)
    f = open(os.path.join(d, "capture-slot-1.lock"), "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    while free_vram() < need_mib:
        print(f"waiting for VRAM: {free_vram()} MiB free", flush=True)
        time.sleep(30)
    return f


def free_vram():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.split(",")
        return int(o[1]) - int(o[0])
    except Exception:
        return 0


def xid_since(t):
    o = subprocess.run(["journalctl", "-k", "--since", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))],
                       capture_output=True, text=True).stdout
    return [l for l in o.splitlines() if "Xid" in l]


def prune(sess, keep, gone, margin):
    """Delete raw dumps of captures no shot uses (all but the newest `margin` captures)."""
    ls = nlines(os.path.join(sess, "frames.jsonl"))
    for l in ls[:len(ls) - margin] if margin else ls:
        fr = json.loads(l)
        if fr["frame"] in keep or fr["frame"] in gone:
            continue
        gone.add(fr["frame"])
        for kk in ("color", "depth", "scene"):
            if kk in fr:
                try:
                    os.remove(os.path.join(sess, fr[kk]["file"]))
                except OSError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())

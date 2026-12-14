# SPDX-License-Identifier: MIT-0
"""Drive Palworld in the hidden kwin's Xwayland through XTest (xdotool) for refrakt depth capture.

    pal_drive.py mark SCENE start|end       frame index of the recorder session -> scenes.jsonl (split_session.py)
    pal_drive.py charcreate SECS            character creation: random presets, zoom, rotation
    pal_drive.py explore SECS [SEED]        third-person roaming: run/sprint/jump/glide, camera sweeps,
                                            zoom, occasional stops looking around (pals, foliage, water)
    pal_drive.py look DX DY | hold KEY SECS | key KEY...

Needs: the kwin started by kwin_up.sh (XwaylandEisNoPrompt, else XTest is dropped).
Env: KDISP (Xwayland display), REC (recorder root), SCENES (scenes.jsonl path).
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lib"))
from hidden_display import guarded_env  # noqa: E402

ENV = dict(os.environ, DISPLAY=os.environ["KDISP"])
ENV.pop("WAYLAND_DISPLAY", None)
ENV = guarded_env(ENV)  # exits 3 unless KDISP is a hidden kwin's Xwayland: XTest never reaches the user
REC = os.environ.get("REC", os.path.expanduser("~/.cache/refrakt/palworld-scratch/rec"))
SCENES = os.environ.get("SCENES", os.path.expanduser("~/.cache/refrakt/palworld-scratch/scenes.jsonl"))


def xdo(*a):
    subprocess.run(["xdotool", *map(str, a)], env=ENV, check=False)


def look(dx, dy, steps=25, dt=0.012):
    ax = ay = 0
    for i in range(steps):
        nx = round(dx * (i + 1) / steps) - ax
        ny = round(dy * (i + 1) / steps) - ay
        ax, ay = ax + nx, ay + ny
        if nx or ny:
            xdo("mousemove_relative", "--", nx, ny)
        time.sleep(dt)


def hold(k, secs):
    xdo("keydown", k)
    time.sleep(secs)
    xdo("keyup", k)


def wheel(n):
    for _ in range(abs(n)):
        xdo("click", 4 if n > 0 else 5)
        time.sleep(0.05)


def session():
    fs = sorted(glob.glob(os.path.join(REC, "*", "frames.jsonl")), key=os.path.getmtime)
    return fs[-1] if fs else None


def mark(scene, what):
    s = session()
    n = sum(1 for _ in open(s)) if s else 0
    with open(SCENES, "a") as f:
        f.write(json.dumps({"map": scene, what: [s, n], "time": time.time()}) + "\n")
    print(scene, what, s, n, flush=True)


def charcreate(secs):
    t0 = time.time()
    xdo("mousemove", 960, 600)
    while time.time() - t0 < secs:
        xdo("key", "r")  # random appearance
        time.sleep(0.6)
        wheel(random.randint(-6, 6))
        xdo("mousemove", 960, 600, "mousedown", 1)  # drag = rotate the character
        look(random.randint(-500, 500), random.randint(-60, 60), steps=20)
        xdo("mouseup", 1)
        time.sleep(random.uniform(1.0, 2.0))


def explore(secs, seed=0):
    rnd = random.Random(seed)
    t0 = time.time()
    while time.time() - t0 < secs:
        r = rnd.random()
        if r < 0.55:  # run forward (sprint sometimes) with a steering sweep
            xdo("keydown", "w")
            if rnd.random() < 0.5:
                xdo("keydown", "shift")
            for _ in range(rnd.randint(2, 6)):
                look(rnd.randint(-350, 350), rnd.randint(-40, 40), steps=20)
                if rnd.random() < 0.25:
                    xdo("key", "space")  # jump / climb out of water
                time.sleep(rnd.uniform(0.4, 1.4))
            xdo("keyup", "shift")
            xdo("keyup", "w")
        elif r < 0.75:  # stand and look around (pals, scenery), vary camera pitch
            for _ in range(rnd.randint(2, 4)):
                look(rnd.randint(-900, 900), rnd.randint(-150, 150), steps=30)
                time.sleep(rnd.uniform(0.8, 1.8))
            look(0, rnd.randint(-120, 120))
        elif r < 0.85:  # strafe / back off
            hold(rnd.choice("asd"), rnd.uniform(0.8, 2.0))
        elif r < 0.93:  # turn around fully and run
            look(rnd.choice([-1, 1]) * rnd.randint(1200, 2200), 0, steps=40)
            hold("w", rnd.uniform(1.5, 3.0))
        else:  # jump + glide attempt (needs a glider; harmless otherwise)
            xdo("keydown", "w")
            xdo("key", "space")
            time.sleep(0.3)
            hold("space", 1.5)
            time.sleep(1.0)
            xdo("keyup", "w")


def travel(secs, seed=0):
    """Cover ground: long sprints with gentle steering, then a camera sweep (360 deg, pitch varied)."""
    rnd = random.Random(seed)
    t0 = time.time()
    while time.time() - t0 < secs:
        # re-level the camera (random pitch steps drift): clamp fully down (+y), then up to -20..+2 deg
        # (about 7 px per degree at the game's default sensitivity)
        look(0, 1500, steps=15)
        look(0, -rnd.randint(480, 640), steps=15)
        xdo("keydown", "w")
        xdo("keydown", "shift")
        for _ in range(rnd.randint(3, 8)):
            look(rnd.randint(-120, 120), rnd.randint(-15, 15), steps=10)
            if rnd.random() < 0.3:
                xdo("key", "space")
            time.sleep(rnd.uniform(0.6, 1.2))
        xdo("keyup", "shift")
        xdo("keyup", "w")
        if rnd.random() < 0.5:  # sweep around: other views, pals, character from the front
            for _ in range(rnd.randint(3, 6)):
                look(rnd.randint(300, 700) * rnd.choice([-1, 1]), rnd.randint(-80, 80), steps=25)
                time.sleep(rnd.uniform(0.5, 1.0))
        if rnd.random() < 0.15:  # wall / dead end: turn
            look(rnd.choice([-1, 1]) * rnd.randint(600, 1400), 0, steps=25)
        if rnd.random() < 0.2:
            wheel(rnd.randint(-3, 3))  # camera distance


def main():
    cmd = sys.argv[1]
    if cmd == "mark":
        mark(sys.argv[2], sys.argv[3])
    elif cmd == "charcreate":
        charcreate(float(sys.argv[2]))
    elif cmd == "explore":
        explore(float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif cmd == "travel":
        travel(float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif cmd == "look":
        look(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "hold":
        hold(sys.argv[2], float(sys.argv[3]))
    elif cmd == "key":
        for k in sys.argv[2:]:
            xdo("key", k)
            time.sleep(0.3)


if __name__ == "__main__":
    main()

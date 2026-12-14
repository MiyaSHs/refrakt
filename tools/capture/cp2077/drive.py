# SPDX-License-Identifier: MIT-0
"""Drive Cyberpunk 2077 in the hidden kwin's Xwayland through XTest (xdotool), no uinput.

    drive.py shot NAME                    screenshot (640x360 png) into $R/shots/NAME.png
    drive.py key K [K ...]                tap keys (xdotool names: Escape, Return, w, F1 ...)
    drive.py hold K SECS                  hold a key
    drive.py look DX DY [STEPS]           relative mouse motion in STEPS steps
    drive.py click X Y [button]           click at screen coordinates (menu cursor)
    drive.py goto X Y                     move the menu cursor to screen coordinates
    drive.py loadmenu K                   open Load Game scrolled so list index K is on row 4
    drive.py skiptime H                   hub -> Skip Time -> wait H hours
    drive.py loadidx K                    pause menu -> Load Game, keyboard-select list index K (newest = 0)
    drive.py loadrow N                    load the save on visible row N (0-based), confirm
    drive.py waitload [TRIES]             tap space every 5 s while the save loads
    drive.py repin [SEED] [R]             map pin within R px of V, then autodrive (G)
    drive.py mark SCENE start|end [K=V..] record the recorder's frame index for split_session.py
    drive.py auto walk|drive|cruise|photo SECS [SEED]  randomised walking / driving / autodrive camera sweeps /
                                          photo-mode camera orbits (after drive.py photo on)
    drive.py photo on|off                 enter photo mode + hide its UI (Tab) / leave it

Env: R (run dir), REC (recorder session dir, for mark).
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

R = os.environ.get("R", os.path.expanduser("~/.cache/refrakt/cp2077-run"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lib"))
from hidden_display import guarded_env  # noqa: E402

DISPLAY = open(os.path.join(R, "display")).read().strip()
ENV = dict(os.environ, DISPLAY=DISPLAY)
ENV.pop("WAYLAND_DISPLAY", None)
ENV = guarded_env(ENV)  # exits 3 unless $R/display is a hidden kwin's Xwayland: XTest never reaches the user


def xdo(*a):
    subprocess.run(["xdotool", *map(str, a)], env=ENV, check=False)


def window():
    out = subprocess.run(["xdotool", "search", "--name", "Cyberpunk 2077 \\(C\\)"], env=ENV,
                         capture_output=True, text=True).stdout.split()
    return out[-1] if out else None


def focus():
    w = window()
    if w:
        xdo("windowactivate", "--sync", w)
    return w


def shot(name):
    d = os.path.join(R, "shots")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".png")
    w = window()
    xwd = subprocess.run(["xwd", "-silent"] + (["-id", w] if w else ["-root"]), env=ENV,
                         capture_output=True).stdout
    subprocess.run(["magick", "xwd:-", "-resize", os.environ.get("SHOT_SIZE", "640x360"), p], input=xwd, check=False)
    print(p)


def grab_small():
    """64x36 grey thumbnail of the game window as bytes (for motion checks)."""
    w = window()
    xwd = subprocess.run(["xwd", "-silent"] + (["-id", w] if w else ["-root"]), env=ENV,
                         capture_output=True).stdout
    return subprocess.run(["magick", "xwd:-", "-resize", "64x36!", "-colorspace", "gray", "gray:-"],
                          input=xwd, capture_output=True).stdout


def grab_rgb(w=64, h=36):
    win = window()
    xwd = subprocess.run(["xwd", "-silent"] + (["-id", win] if win else ["-root"]), env=ENV,
                         capture_output=True).stdout
    return subprocess.run(["magick", "xwd:-", "-resize", f"{w}x{h}!", "rgb:-"], input=xwd, capture_output=True).stdout


def in_pause_menu():
    """The pause / main / death menu: a dark red panel down the left side (x 3-15 %, y 20-80 % of the screen)."""
    b = grab_rgb()
    if len(b) != 64 * 36 * 3:
        return False
    px = [(b[(y * 64 + x) * 3], b[(y * 64 + x) * 3 + 1], b[(y * 64 + x) * 3 + 2]) for y in range(8, 28) for x in range(3, 9)]
    r = sum(p[0] for p in px) / len(px)
    g = sum(p[1] for p in px) / len(px)
    return r > 40 and r > 2.2 * g


def pause_menu():
    """Open the pause menu from the game (Escape until the menu panel shows; max 3 tries)."""
    for _ in range(3):
        if in_pause_menu():
            return True
        xdo("key", "Escape")
        time.sleep(1.8)
    return in_pause_menu()


def still(gap=1.0):
    """True when the view doesn't change over `gap` seconds (no camera input meanwhile)."""
    a = grab_small()
    time.sleep(gap)
    b = grab_small()
    if not a or len(a) != len(b):
        return False
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a) < 2.0


def blocked(thresh=0.012):
    """True when the centre of the latest recorded depth is close (reversed-Z raw z > thresh,
    roughly < 2 m; a wall at arm's length reads 0.03-0.05): walking into a wall."""
    rec = os.environ.get("REC")
    if not rec:
        return False
    try:
        sess = sorted(glob.glob(os.path.join(rec, "*", "frames.jsonl")), key=os.path.getmtime)[-1]
        with open(sess, "rb") as f:
            f.seek(max(0, os.path.getsize(sess) - 4096))
            fr = json.loads(f.read().decode(errors="ignore").strip().splitlines()[-1])
        d = fr["depth"]
        w, h = d["w"], d["h"]
        import array
        a = array.array("f")
        with open(os.path.join(os.path.dirname(sess), d["file"]), "rb") as f:
            for y in range(h * 3 // 8, h * 5 // 8, 8):  # centre band, sparse
                f.seek((y * w + w * 3 // 8) * 4)
                a.frombytes(f.read((w // 4) * 4))
        v = sorted(a[::7])
        return bool(v) and v[len(v) // 2] > thresh
    except (OSError, ValueError, KeyError, IndexError):
        return False


def look(dx, dy, steps=20, dt=0.01):
    sx, sy = dx / steps, dy / steps
    ax = ay = 0.0
    for i in range(steps):
        nx, ny = round(sx * (i + 1)) - round(ax), round(sy * (i + 1)) - round(ay)
        ax, ay = ax + nx, ay + ny
        if nx or ny:
            xdo("mousemove_relative", "--", nx, ny)
        time.sleep(dt)


def goto(x, y):
    look(-4000, -4000, 20, 0.005)
    time.sleep(0.1)
    look(x, y, max(10, int(max(x, y) / 60)), 0.005)
    time.sleep(0.2)


def repin(rnd, r=260):
    """Open the map (centred on V), drop a custom pin at a random nearby spot, back to the game.
    The recorder keeps running: the frames of the map view are marked as a menu span (ingest drops them)."""
    menu_mark("start")
    xdo("key", "m")
    time.sleep(3)
    goto(960 + int(rnd.uniform(-r, r)), 540 + int(rnd.uniform(-r, r)))
    xdo("click", 3)
    time.sleep(1)
    xdo("key", "Escape")
    time.sleep(1.5)
    xdo("key", "Escape")
    time.sleep(1.5)
    menu_mark("end")


def menu_mark(what):
    """{"menu": start|end, "at": [frames.jsonl, line count]} in $R/scenes.jsonl: frames to drop."""
    rec = os.environ.get("REC")
    if not rec:
        return
    try:
        sess = sorted(glob.glob(os.path.join(rec, "*", "frames.jsonl")), key=os.path.getmtime)[-1]
        n = sum(1 for _ in open(sess))
    except (IndexError, OSError):
        return
    with open(os.path.join(R, "scenes.jsonl"), "a") as f:
        f.write(json.dumps({"menu": what, "at": [sess, n], "time": time.time()}) + "\n")


def hold(k, secs):
    xdo("keydown", k)
    time.sleep(secs)
    xdo("keyup", k)


def mark(scene, what, tags=()):
    rec = os.environ["REC"]
    sess = sorted(glob.glob(os.path.join(rec, "*", "frames.jsonl")), key=os.path.getmtime)[-1]
    n = sum(1 for _ in open(sess))
    r = {"map": scene, what: [sess, n], "time": time.time()}
    if tags:
        r["tags"] = dict(t.split("=", 1) for t in tags)
    with open(os.path.join(R, "scenes.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
    print(scene, what, sess, n)


def auto(mode, secs, seed=0):
    rnd = random.Random(seed)
    end = time.time() + secs
    down = set()
    stops = 0

    def press(k):
        if k not in down:
            xdo("keydown", k)
            down.add(k)

    def release(k):
        if k in down:
            xdo("keyup", k)
            down.discard(k)

    try:
        while time.time() < end and not os.path.exists(os.path.join(R, "STOP")):
            if mode == "walk":
                if blocked():  # facing a wall: turn around
                    release("w")
                    look(rnd.choice([-1, 1]) * rnd.uniform(2500, 4500), 0, steps=40, dt=0.01)
                press("w")
                if rnd.random() < 0.5:
                    press("Shift_L") if rnd.random() < 0.3 else release("Shift_L")
                side = rnd.choice([None, None, "a", "d"])
                for k in ("a", "d"):
                    (press if k == side else release)(k)
                look(rnd.uniform(-900, 900), rnd.uniform(-60, 60), steps=40, dt=0.02)
                if rnd.random() < 0.15:  # stop and look around
                    release("w")
                    look(rnd.uniform(-1500, 1500), rnd.uniform(-100, 100), steps=60, dt=0.02)
                if rnd.random() < 0.1:
                    xdo("key", "space")
                time.sleep(rnd.uniform(0.3, 1.5))
            elif mode == "cruise":  # autodrive (G) to a map pin: only the camera moves
                if still():  # stopped (arrived, blocked, red light): nudge, re-engage autodrive
                    stops += 1
                    if stops >= 3:  # probably arrived: new pin
                        repin(rnd, int(os.environ.get("PIN_R", "200")))
                        stops = 0
                    hold("w", 2.0)
                    xdo("key", "g")
                    time.sleep(1.0)
                else:
                    stops = 0
                look(rnd.uniform(-700, 700), rnd.uniform(-40, 40), steps=50, dt=0.03)
                if rnd.random() < 0.08:
                    xdo("key", "q")  # first / third person
                time.sleep(rnd.uniform(1.0, 3.0))
            elif mode == "photo":  # photo mode (world frozen, UI hidden): orbit / dolly the free camera
                # never F or Space here: they save a photo-mode screenshot into the prefix's Pictures
                # left drag = move the camera, right drag = rotate it, wheel = distance to V
                xdo("mousedown", 1)
                look(rnd.uniform(-300, 300), rnd.uniform(-80, 80), steps=25, dt=0.01)
                xdo("mouseup", 1)
                xdo("mousedown", 3)
                look(rnd.uniform(-500, 500), rnd.uniform(-120, 120), steps=25, dt=0.01)
                xdo("mouseup", 3)
                if rnd.random() < 0.4:
                    for _ in range(rnd.randint(1, 3)):
                        xdo("click", rnd.choice([4, 5]))
                xdo("mousemove_relative", "--", 4000, 4000)  # park the photo-mode cursor in the bottom-right corner
                time.sleep(rnd.uniform(0.9, 1.4))
            else:  # drive
                press("w")
                r = rnd.random()
                if r < 0.35:
                    k = rnd.choice(["a", "d"])
                    hold(k, rnd.uniform(0.2, 0.9))
                elif r < 0.45:  # stuck: reverse and turn
                    release("w")
                    xdo("keydown", "s")
                    hold(rnd.choice(["a", "d"]), rnd.uniform(0.8, 1.6))
                    xdo("keyup", "s")
                if rnd.random() < 0.3:
                    look(rnd.uniform(-600, 600), rnd.uniform(-30, 30), steps=30, dt=0.02)
                time.sleep(rnd.uniform(0.5, 2.0))
    finally:
        for k in list(down):
            xdo("keyup", k)


def main():
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "shot":
        shot(a[1])
    elif cmd == "key":
        focus()
        for k in a[1:]:
            xdo("key", "--delay", "80", k)
            time.sleep(0.25)
    elif cmd == "hold":
        focus()
        hold(a[1], float(a[2]))
    elif cmd == "look":
        focus()
        look(float(a[1]), float(a[2]), int(a[3]) if len(a) > 3 else 20)
    elif cmd == "click":  # the game draws its own cursor from relative motion: home it, then move
        focus()
        goto(int(a[1]), int(a[2]))
        xdo("click", a[3] if len(a) > 3 else 1)
    elif cmd == "goto":
        focus()
        goto(int(a[1]), int(a[2]))
    elif cmd == "mark":
        mark(a[1], a[2], a[3:])
    elif cmd == "loadmenu":  # pause menu -> Load Game, scrolled so that list index K is on row 4
        focus()
        k = int(a[1])
        xdo("key", "Escape")
        time.sleep(1.5)
        goto(255, 555)
        xdo("click", 1)
        time.sleep(2.5)
        goto(1500, 700)
        if k > 4:
            for _ in range(k - 4):
                xdo("click", 5)
                time.sleep(0.08)
        time.sleep(1)
        os.environ["SHOT_SIZE"] = "1280x720"
        shot("loadmenu")
    elif cmd == "skiptime":  # hub (H) -> Skip Time -> wait H hours (1..24; the dial starts at 3 h) -> confirm
        focus()
        h = int(a[1])
        menu_mark("start")
        xdo("key", "h")
        time.sleep(2)
        xdo("mousemove_relative", "--", -3000, -3000)  # this menu wants small relative steps
        time.sleep(0.2)
        for _ in range(9):
            xdo("mousemove_relative", "--", 50, 95)
            time.sleep(0.05)
        time.sleep(0.5)
        xdo("click", 1)
        time.sleep(2)
        for _ in range(abs(h - 3)):
            xdo("key", "equal" if h > 3 else "minus")
            time.sleep(0.25)
        shot("skiptime")  # the dial shows "from -> to"
        xdo("click", 1)
        time.sleep(10)  # the skip animation; the hub closes by itself
        menu_mark("end")
    elif cmd == "loadlist":  # pause menu -> Load Game, list scrolled by N wheel clicks (screenshot)
        focus()
        if not pause_menu():
            print("pause menu not found")
            sys.exit(1)
        goto(255, 552)
        xdo("click", 1)
        time.sleep(2.5)
        goto(1500, 700)
        for _ in range(int(a[1]) if len(a) > 1 else 0):
            xdo("click", 5)
            time.sleep(0.12)
        time.sleep(1)
        os.environ["SHOT_SIZE"] = "960x540"
        shot("loadlist")
    elif cmd == "photo":  # photo on|off: enter photo mode and hide its UI / leave it
        focus()
        if a[1] == "on":
            xdo("key", "n")
            time.sleep(3)
            xdo("key", "Tab")
            time.sleep(1)
        else:
            xdo("key", "n")  # asks "exit photo mode?"
            time.sleep(1.5)
            xdo("key", "Return")
            time.sleep(2)
        os.environ["SHOT_SIZE"] = "480x270"
        shot("photo")
    elif cmd == "inpause":
        print(in_pause_menu())
    elif cmd == "loadidx":  # pause menu -> Load Game -> select list index K with the keyboard (screenshot)
        focus()
        xdo("key", "Escape")
        time.sleep(1.5)
        goto(255, 555)
        xdo("click", 1)
        time.sleep(2.5)
        for _ in range(int(a[1]) + 1):  # the first Down only highlights row 0
            xdo("key", "Down")
            time.sleep(0.15)
        time.sleep(1)
        os.environ["SHOT_SIZE"] = "960x540"
        shot("loadidx")
    elif cmd == "loadrow":  # click row N (0-based) of the visible save list, then confirm
        focus()
        goto(1035, 300 + 110 * int(a[1]))
        xdo("click", 1)
        time.sleep(1.5)
        xdo("key", "Return")
    elif cmd == "waitload":  # tap space until the world is back (space = jump / handbrake: harmless)
        focus()
        for _ in range(int(a[1]) if len(a) > 1 else 14):
            xdo("key", "space")
            time.sleep(5)
    elif cmd == "repin":  # new map pin near V, then nudge and engage autodrive
        focus()
        repin(random.Random(int(a[1]) if len(a) > 1 else None), int(a[2]) if len(a) > 2 else 200)
        hold("w", 1.5)
        xdo("key", "g")
    elif cmd == "auto":
        focus()
        auto(a[1], float(a[2]), int(a[3]) if len(a) > 3 else 0)


if __name__ == "__main__":
    main()

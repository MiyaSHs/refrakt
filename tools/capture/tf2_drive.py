# SPDX-License-Identifier: MIT-0
"""Drive a local, offline TF2 listen server over RCON for refrakt dataset capture.

    TF2_RCON=path/to/rcon.py TF2_RAW=recorder_root python3 tf2_drive.py MAP1,MAP2,... SECONDS_PER_MAP [--change-first]

The game must already run on the first map (-insecure +sv_lan 1 +sv_cheats 1 -usercon
-ip 127.0.0.1 +rcon_password ...) under `refrakt inject --record`. Per map: HUD and
viewmodel off, spectator, 16 bots, then random in-eye / chase spectating and free
roams (spec_mode 6 + setang + +forward). Writes maps.jsonl (frame windows per map,
for split_session.py) next to this run's TF2_LOG.
"""
import random, subprocess, sys, time, json, os, glob
RCON = os.environ["TF2_RCON"]
RAW = os.environ["TF2_RAW"]
LOG = os.environ.get("TF2_LOG", "maps.jsonl")
MAPS = sys.argv[1].split(","); PER = float(sys.argv[2])
CHANGE_FIRST = len(sys.argv) > 3


def rc(*cmds):
    try:
        return subprocess.run(["python3", RCON, *cmds], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def nframes():
    fs = sorted(glob.glob(RAW + "/*/frames.jsonl"))
    return (fs[-1], sum(1 for _ in open(fs[-1]))) if fs else (None, 0)


def setup():
    rc("cl_drawhud 0", "r_drawviewmodel 0", "hidepanel info", "jointeam spectator", "mp_waitingforplayers_cancel 1",
       "mp_autoteambalance 0", "tf_bot_difficulty 2", "tf_bot_add 16", "@sleep3", "spec_mode 5", "spec_next")


def ang():
    return "setang %.0f %.0f 0" % (random.uniform(-25, 30), random.uniform(-180, 180))


log = open(LOG, "a")
for i, m in enumerate(MAPS):
    if i or CHANGE_FIRST:
        rc("changelevel " + m)
        time.sleep(6)
        for _ in range(60):
            if ("map     : " + m) in rc("status"):
                break
            time.sleep(2)
        time.sleep(8)
    setup()
    t0 = time.time()
    log.write(json.dumps({"map": m, "start": nframes(), "t": t0}) + "\n"); log.flush()
    while time.time() - t0 < PER:
        r = random.random()
        if r < 0.35:
            rc("spec_mode 4", "spec_next"); time.sleep(random.uniform(6, 12))
        elif r < 0.65:
            rc("spec_mode 5", "spec_next"); time.sleep(random.uniform(6, 12))
        else:  # noclip-style free roam from the current camera
            rc("spec_mode 6")
            for _ in range(random.randint(2, 4)):
                rc(ang(), "+forward")
                time.sleep(random.uniform(1.5, 4)); rc("-forward"); time.sleep(random.uniform(1, 2))
    log.write(json.dumps({"map": m, "end": nframes(), "t": time.time()}) + "\n"); log.flush()

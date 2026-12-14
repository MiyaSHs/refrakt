# SPDX-License-Identifier: MIT-0
"""Self-scheduling driver for continuous depth training on a GPU shared with capture agents
(docs/depth-capture-rules.md, "GPU sharing" and "Schedule"). Run once with nohup; it survives the agent session.

    nohup python -m refrakt_ml.driver --config ~/.cache/refrakt/train-multi/driver.json > .../driver.out 2>&1 &

Loop (every --interval s), config re-read each time (edit driver.json to change jobs; changed args restart a job):
  * mode: "capped" while a game holds capture-slot-1.lock (seen in /proc/locks, never taken), else "full" once
    the slot has been free for --full-after s. Mode change -> jobs restarted (SIGTERM = checkpoint + exit,
    then --resume) with that mode's batch / VRAM cap / LR scale.
  * jobs (train_multi runs): started/resumed when their mode settings allow it; an "optional" job in capped
    mode only starts while free VRAM stays >= 2.5 GB + its cap, and is the first one terminated when free VRAM
    drops below the floor. A crashed job is restarted (with back-off).
  * teacher labels: in full mode, datasets with frames lacking engine depth (>= min_invalid invalid pixels) and
    no teacher file are labelled (label.py, MoGe-3 + DA3MONO) before the optional jobs run.
  * promotion: a job's NEW_BEST file -> promote.py (export, refraktd TensorRT check, register, docs, commit).
  * deferred refraktd TensorRT checks and the one-off speed suite (trt_bench) run when no game is capturing.
  * Xid in the kernel log -> SIGKILL every job and exit. File PAUSE in the work dir -> SIGSTOP all jobs
    (user is playing); removing it resumes.
State: WORK/driver.state.json, log: WORK/driver.log, job logs WORK/<job>.log, pids WORK/main.pid (for gpu_guard).
"""
import argparse
import json
import re
import os
import shutil
import signal
import subprocess
import sys
import time

from .promote import SLOT as SLOT1, slot_held

HOME = os.path.expanduser("~")
PY = sys.executable
ML = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV = dict(os.environ, HF_HOME=os.path.join(HOME, ".cache/proj-bench/hf"), HF_HUB_OFFLINE="1",
           PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def nvsmi(q):
    try:
        o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.split(",")
        return [float(x) for x in o]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def free_gb():
    r = nvsmi("memory.free")
    return r[0] / 1024 if r else 99.0


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # zombie?
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except OSError:
        return False



NOT_GAMES = {b"python", b"python3", b"bash", b"sh", b"zsh", b"fish", b"node", b"claude", b"timeout", b"nice", b"env",
             b"steam", b"steamwebhelper", b"pressure-vessel-wrap", b"srt-bwrap", b"gamescope"}


def _cgroup(pid):
    try:
        return open(f"/proc/{pid}/cgroup", "rb").read()
    except OSError:
        return b""


def user_game():
    """A game the user is playing -> short description, or None. Counts only:
      * Sober / Roblox (executable name sober*, roblox*),
      * a Steam game (the `reaper ... SteamLaunch AppId=N` wrapper),
      * a Wine / Proton game executable (argv[0] ends in .exe, not a Wine system / Proton helper path).
    Never counted: interpreters and shells (a bare python3 with 'sober' or '.exe' in its arguments was a false
    positive on 2026-12-10), our refrakt units and other agents' tools (by cgroup: refrakt-*.service, claude), and
    our headless capture sessions (rfx-* in the environment, games under ~/.cache/refrakt)."""
    me = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            c = open(f"/proc/{d}/cmdline", "rb").read()
        except OSError:
            continue
        if not c:
            continue
        argv = c.split(b"\0")
        a0 = argv[0]
        base = a0.replace(b"\\", b"/").rsplit(b"/", 1)[-1].lower()
        if base in NOT_GAMES or base.startswith(b"python"):
            continue
        hit = (base.startswith((b"sober", b"roblox"))
               or (base == b"reaper" and b"SteamLaunch" in c)
               or (base.endswith(b".exe") and not any(k in a0.lower() for k in (b"\\windows\\", b"proton", b"wine", b"/steam/", b"steam.exe"))))
        if not hit:
            continue
        cg = _cgroup(d)
        if b"refrakt" in cg or b"claude" in cg or b"refrakt" in c:
            continue
        try:
            if b"rfx-" in open(f"/proc/{d}/environ", "rb").read():
                continue
        except OSError:
            continue
        return a0.decode(errors="replace")[-60:]
    return None


def in_hours(spec):
    """spec "hours": local hours (0-23) in which the job may run (alternating optional jobs); none = always."""
    h = spec.get("hours")
    return h is None or time.localtime().tm_hour in h


def remove_own_request(req):
    """Delete the capture slot-request only if this driver wrote it (other agents use the same file)."""
    try:
        with open(req) as f:
            mine = f.read(64).startswith("refrakt-train driver")
    except OSError:
        return
    if mine:
        os.remove(req)


EVAL_LOCK = os.path.join(HOME, ".cache/refrakt/locks/eval.pid")
MAX_FAILS = 6  # consecutive crashes (each within 30 min of its start) before a job is given up


def eval_busy():
    """One heavy eval at a time: a manual eval / art / report run writes its pid to EVAL_LOCK; promotions wait."""
    try:
        return alive(int(open(EVAL_LOCK).read().split()[0]))
    except (OSError, ValueError, IndexError):
        return False


def night_key():
    """The night a time belongs to: 'YYYY-MM-DD' of the evening (before 12:00 counts as the previous day)."""
    return time.strftime("%F", time.localtime(time.time() - 12 * 3600))


def gmod_instances():
    """Running GMod game processes (gmod.exe under Proton or hl2_linux). Counting the headless kwin sessions
    (rfx-gmod-*) over-counted: they stay up between capture runs (2026-12-10: 2 sessions, no game)."""
    n = 0
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                cl = open(f"/proc/{d}/cmdline", "rb").read()
            except OSError:
                continue
            a0 = cl.split(b"\0")[0].split(b" ")[0]
            base = a0.replace(b"\\", b"/").rsplit(b"/", 1)[-1].lower()
            # gmod.exe's Chromium helpers (--type=renderer/utility/gpu-process) are the same binary: not instances
            if base in (b"gmod.exe", b"hl2_linux", b"hl2.exe", b"gmod") and b"--type=" not in cl:
                n += 1
    return n


def mem_available_gb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 2**20
    return 0.0


def cgroup_mem_gb():
    """Anonymous + shmem memory of this process's cgroup (the systemd-run unit), GB; page cache excluded (the
    kernel reclaims it at MemoryMax). 0 if unknown."""
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        st = dict(ln.split() for ln in open(f"/sys/fs/cgroup{cg}/memory.stat"))
        return (int(st["anon"]) + int(st.get("shmem", 0))) / 2**30
    except (OSError, ValueError):
        return 0.0


def tree_rss_gb(pid):
    """RSS of pid and all its descendants (dataloader workers), GB."""
    kids, rss = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = open(f"/proc/{d}/stat").read()
            f = st[st.rfind(")") + 2:].split()
            kids.setdefault(int(f[1]), []).append(int(d))
            rss[int(d)] = int(f[21]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            continue
    tot, todo = 0, [pid]
    while todo:
        q = todo.pop()
        tot += rss.get(q, 0)
        todo += kids.get(q, [])
    return tot / 2**30

class Driver:
    def __init__(self, a):
        self.a = a
        self.work = os.path.dirname(os.path.abspath(a.config))
        self.logf = open(os.path.join(self.work, "driver.log"), "a")
        self.state_p = os.path.join(self.work, "driver.state.json")
        self.st = {}
        for sp in (self.state_p, self.state_p + ".bak"):  # fall back to the previous state if one is corrupt
            try:
                self.st = json.load(open(sp))
                break
            except (OSError, ValueError):
                continue
        self.st.setdefault("jobs", {})
        self.st.setdefault("promoted", {})
        self.procs = {}  # name -> Popen (this driver's children)
        self.mode = None
        self.slot_free_since = None
        self.since = time.strftime("%Y-%m-%d %H:%M:%S")
        self.paused = False
        self.promo = None  # running promote.py (Popen)

    def log(self, msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def save(self):
        with open(self.state_p + ".tmp", "w") as f:  # fsync: a power cut left a zero-filled state (2026-12-09)
            json.dump(self.st, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(self.state_p):
            shutil.copyfile(self.state_p, self.state_p + ".bak")
        os.replace(self.state_p + ".tmp", self.state_p)
        pids = [str(j["pid"]) for j in self.st["jobs"].values() if alive(j.get("pid"))]
        open(os.path.join(self.work, "main.pid"), "w").write("\n".join(pids) + "\n")

    def cfg(self):
        try:
            def ex(v):  # "~/..." strings expanded, so the repo copy (ml/configs/driver-night.json) runs as is
                if isinstance(v, str):
                    return os.path.expanduser(v) if v.startswith("~/") else v
                if isinstance(v, list):
                    return [ex(x) for x in v]
                if isinstance(v, dict):
                    return {k: ex(x) for k, x in v.items()}
                return v
            return ex(json.load(open(self.a.config)))
        except (OSError, ValueError) as e:
            self.log(f"config unreadable ({e}); keeping the last one")
            return self.st.get("last_cfg", {})

    # ---- jobs -------------------------------------------------------------------------------------------
    def job_cmd(self, name, spec, mode):
        m = spec[mode]
        out = spec["out"]
        args = [PY, "-m"] + spec.get("module", ["refrakt_ml.train_multi"]) + ["--out", out] + spec.get("args", [])
        ck = os.path.join(out, "student.pt")
        if os.path.exists(ck):
            args += ["--resume", ck]
        elif spec.get("init"):
            args += ["--init", spec["init"]]
        args += ["--batch", str(m["batch"]), "--lr-scale", str(m.get("lr_scale", 1.0))]
        cap = m["cap"]
        if cap == "rest":  # full mode: everything free minus the reserve and the other jobs' caps
            others = sum(float(self.cfg()["jobs"][o][mode]["cap"]) for o in self.cfg()["jobs"]
                         if o != name and self.cfg()["jobs"][o].get("enabled", True) and mode in self.cfg()["jobs"][o]
                         and self.cfg()["jobs"][o][mode].get("cap") != "rest" and not self.cfg()["jobs"][o][mode].get("off"))
            cap = max(2.0, free_gb() + self.mine_gb(name) - self.a.reserve_gb - others)
        if getattr(self, "game", None):  # the user is playing: small cap
            cap = min(float(cap), self.a.game_cap_gb)
        args += ["--vram-cap-gb", f"{float(cap):.2f}"]
        w = m.get("workers")
        if mem_available_gb() < self.a.job_ram_gb + 2:  # RAM tight: no DataLoader worker processes (in-process loading)
            w = 0
        if w is not None:
            args += ["--workers", str(w)]
        return args, float(cap)

    def mine_gb(self, exclude=None):
        """VRAM held by our running jobs (per nvidia-smi compute apps)."""
        pids = {j.get("pid") for n, j in self.st["jobs"].items() if n != exclude and alive(j.get("pid"))}
        try:
            o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return 0.0
        tot = 0.0
        for l in o.splitlines():
            p, mem = (x.strip() for x in l.split(","))
            if p.isdigit() and int(p) in pids:
                tot += float(mem) / 1024
        return tot

    def start(self, name, spec, mode):
        args, cap = self.job_cmd(name, spec, mode)
        os.makedirs(spec["out"], exist_ok=True)
        lf = open(os.path.join(self.work, f"{name}.log"), "a")
        lf.write(f"\n===== {time.strftime('%F %T')} driver start ({mode}): {' '.join(args)}\n")
        lf.flush()
        sc = spec.get("scope")  # own memory-capped scope + high OOM score: the OOM killer takes this job first
        if sc:
            args = ["systemd-run", "--user", "--scope", "-q", "--collect"] + \
                   [f"-p{k}={v}" for k, v in sc.items() if k != "oom_score_adj"] + args
        p = subprocess.Popen(args, cwd=ML, env=ENV, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        if sc:
            time.sleep(1)
            try:
                open(f"/proc/{p.pid}/oom_score_adj", "w").write(str(sc.get("oom_score_adj", 900)))
            except OSError as e:
                self.log(f"{name}: oom_score_adj not set: {e}")
        self.procs[name] = p
        prev = self.st["jobs"].get(name, {})
        sig = json.dumps([spec.get("args"), spec[mode], spec.get("out"), spec.get("init")])
        self.st["jobs"][name] = {"pid": p.pid, "mode": mode, "sig": sig, "started": time.time(), "cap": cap}
        # keep the crash history across restarts (2026-12-11: start() dropped it, so the back-off never grew and an
        # OOM-ing job restarted every 2.5 min for hours); a new config starts a new history
        if prev.get("sig") == sig:
            for k in ("fails", "failed_slot"):
                if k in prev:
                    self.st["jobs"][name][k] = prev[k]
        self.log(f"start {name} pid {p.pid} ({mode}, cap {cap:.1f} GB, batch {spec[mode]['batch']})")
        self.save()

    def stop(self, name, why, timeout=180):
        j = self.st["jobs"].get(name)
        if not j or not alive(j.get("pid")):
            return
        pid = j["pid"]
        self.log(f"stop {name} pid {pid}: {why}")
        try:
            os.kill(pid, signal.SIGCONT)
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        t = time.time()
        while alive(pid) and time.time() - t < timeout:
            if name in self.procs:
                self.procs[name].poll()
            time.sleep(1)
        if alive(pid):
            self.log(f"{name} did not exit; SIGKILL")
            os.kill(pid, signal.SIGKILL)
        if name in self.procs:
            self.procs[name].wait()
            del self.procs[name]
        j["pid"] = None
        self.save()

    def reap(self):
        for n, p in list(self.procs.items()):
            if p.poll() is not None:
                self.log(f"{n} exited rc={p.returncode}")
                del self.procs[n]
                j = self.st["jobs"].get(n, {})
                j["pid"] = None
                if p.returncode == -9 and self.st.get("last_cfg", {}).get("jobs", {}).get(n, {}).get("scope"):
                    # SIGKILL not sent by us (stop() unregisters first) = the OOM killer / scope MemoryMax
                    self.st.setdefault("oom_night", {})[n] = night_key()
                    self.log(f"{n} OOM-killed (memory scope): back to its safe RAM start line for the rest of the night")
                if p.returncode != 0:
                    ran = time.time() - j.get("started", time.time())
                    j["fails"] = 1 if ran > 1800 else j.get("fails", 0) + 1  # a long healthy run starts a new count
                    if j["fails"] >= MAX_FAILS:
                        j["gave_up"] = j.get("sig")
                        self.log(f"{n}: {j['fails']} failures in a row - given up until its config changes "
                                 f"(or 'gave_up' is cleared in driver.state.json)")
                    alt = self.st.get("last_cfg", {}).get("alternate") or {}
                    j["failed_slot"] = int(time.time() // (60 * float(alt.get("slot_min", 90))))
                    j["retry_at"] = time.time() + min(1800, 60 * 2 ** min(5, j["fails"]))
                else:
                    j["fails"] = 0
                    spec = self.st.get("last_cfg", {}).get("jobs", {}).get(n, {})
                    if os.path.exists(os.path.join(spec.get("out", "/nonexistent"), "DONE")):
                        j["done"] = True  # reached --minutes: not restarted until its args change
                    else:
                        j["retry_at"] = time.time() + 20  # SIGTERM from outside (checkpointed): resume
                self.save()

    # ---- main loop --------------------------------------------------------------------------------------
    def xid(self):
        try:
            o = subprocess.run(["journalctl", "-k", "--since", self.since, "--no-pager", "-q"], capture_output=True,
                               text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [l for l in o.splitlines() if "Xid" in l]

    def run_tool(self, name, args, timeout=7200):
        lf = open(os.path.join(self.work, f"{name}.log"), "a")
        lf.write(f"\n===== {time.strftime('%F %T')} {' '.join(args)}\n")
        lf.flush()
        self.log(f"run {name}: {' '.join(args[2:])}")
        try:
            r = subprocess.run(args, cwd=ML, env=ENV, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            self.log(f"{name} rc={r.returncode}")
            return r.returncode
        except subprocess.TimeoutExpired:
            self.log(f"{name} timed out")
            return -1

    def labels_needed(self, cfg):
        lc = cfg.get("label")
        if not lc or not lc.get("enabled", True):
            return []
        from .multidata import discover
        todo = []
        for root in discover(cfg.get("datasets", os.path.join(HOME, ".cache/refrakt/datasets"))):
            n = os.path.basename(root)
            if n in lc.get("skip", ["tf2"]):
                continue
            mark = self.st.setdefault("labelled", {}).get(n)
            cnt = sum(1 for _ in open(os.path.join(root, "meta.jsonl")))
            if mark != cnt:
                todo.append((n, root, cnt))
        return todo

    def tick(self):
        cfg = self.cfg()
        self.st["last_cfg"] = cfg
        x = self.xid()
        if x:
            for n in list(self.st["jobs"]):
                j = self.st["jobs"][n]
                if alive(j.get("pid")):
                    os.kill(j["pid"], signal.SIGKILL)
            self.log(f"XID in kernel log -> killed all jobs, driver exits: {x[-1]}")
            open(os.path.join(self.work, "XID-STOPPED"), "w").write("\n".join(x) + "\n")
            sys.exit(3)
        # manual pause (user playing)
        if os.path.exists(os.path.join(self.work, "PAUSE")):
            if not self.paused:
                for j in self.st["jobs"].values():
                    if alive(j.get("pid")):
                        os.kill(j["pid"], signal.SIGSTOP)
                self.paused = True
                self.log("PAUSE file: all jobs SIGSTOPped")
            return
        if self.paused:
            for j in self.st["jobs"].values():
                if alive(j.get("pid")):
                    os.kill(j["pid"], signal.SIGCONT)
            self.paused = False
            self.log("PAUSE removed: jobs resumed")
        held = slot_held(cfg.get("slot", os.path.join(HOME, ".cache/refrakt/locks/capture-slot-1.lock")))
        if held:
            self.slot_free_since = None
            mode = "capped"
        else:
            self.slot_free_since = self.slot_free_since or time.time()
            mode = "full" if time.time() - self.slot_free_since >= self.a.full_after else (self.mode or "capped")
        game = user_game()
        if game:
            mode = "capped"  # the user is playing: never full mode
        if bool(game) != bool(getattr(self, "game", None)):
            self.log(f"user game {'started: ' + game if game else 'ended'}: restarting jobs "
                     f"({'cap ' + str(self.a.game_cap_gb) + ' GB, optional jobs off' if game else 'normal caps'})")
            for n in list(self.st["jobs"]):
                self.stop(n, "user game state changed")
        self.game = game
        if mode != self.mode:
            self.log(f"mode {self.mode} -> {mode}")
            if self.mode is not None:
                for n in list(self.st["jobs"]):
                    self.stop(n, f"mode {mode}")
            self.mode = mode
        self.reap()
        fg = free_gb()
        jobs = cfg.get("jobs", {})
        # alternation (cfg "alternate": {"jobs": [a, b], "slot_min": 90, "when_gmod_ge": 2}): while that many GMod
        # captures run, the two jobs take turns in fixed wall-clock slots (the other one SIGTERMed = clean save) and no
        # other optional job runs; with fewer captures the normal rules (incl. the reserve rule) apply to both
        alt = cfg.get("alternate") or {}
        alt_jobs = [n for n in alt.get("jobs", []) if n in jobs and jobs[n].get("enabled", True) and mode in jobs[n]]
        alt_active = None
        if gmod_instances() >= int(alt.get("when_gmod_ge", 2)):
            self.alt_seen = time.time()
        # hysteresis: a capture instance restarting between maps (~1-3 min) must not flip the jobs
        if len(alt_jobs) == 2 and not getattr(self, "game", None) and \
                time.time() - getattr(self, "alt_seen", 0) < 60 * float(alt.get("hold_min", 15)):
            slot_min = float(alt.get("slot_min", 90))
            slot = int(time.time() // (60 * slot_min))
            left = (slot + 1) * 60 * slot_min - time.time()
            alt_active = alt_jobs[slot % 2]
            aj = self.st["jobs"].get(alt_active, {})
            # lend the slot when its owner backs off (RAM / crash), for the rest of the slot once it crashed twice
            # (2026-12-11 05:51-06:00: a crashing da3l reclaimed it every ~2.5 min and restarted main each time), and
            # don't start the owner in the last 10 min (05:59:40 start, stopped at 06:00:11)
            if not alive(aj.get("pid")):
                if aj.get("fails", 0) >= 2 and aj.get("failed_slot") == slot or aj.get("done") \
                        or time.time() < aj.get("retry_at", 0) or left < 600:
                    alt_active = alt_jobs[1 - alt_jobs.index(alt_active)]
            if self.st.get("alt_active") != alt_active:
                self.log(f"alternating: {alt_active}'s {slot_min:.0f}-min slot")
            for n, spec in jobs.items():
                if n != alt_active and (n in alt_jobs or spec.get(mode, {}).get("optional")) \
                        and alive(self.st["jobs"].get(n, {}).get("pid")):
                    self.stop(n, f"alternating: {alt_active}'s slot")
            fg = free_gb()
        elif self.st.get("alt_active"):
            self.log("alternation off (fewer GMod captures): normal rules")
        self.st["alt_active"] = alt_active
        # stop jobs that were disabled / changed / outside their hours window
        for n, j in list(self.st["jobs"].items()):
            spec = jobs.get(n)
            if alive(j.get("pid")) and spec and not in_hours(spec) and n != alt_active:
                self.stop(n, "outside its hours window (alternating optional jobs)")
                continue
            if alive(j.get("pid")) and (not spec or not spec.get("enabled", True) or spec.get(mode, {}).get("off")
                                        or j.get("sig") != json.dumps([spec.get("args"), spec[mode], spec.get("out"), spec.get("init")])):
                self.stop(n, "disabled or config changed")
                j["done"] = False
        # RAM: log every 5 min; stop optional jobs when RAM gets short (the GMod runner needs 6-8 GB, desktop ~4 GB)
        ma, cg = mem_available_gb(), cgroup_mem_gb()
        if time.time() - getattr(self, "_rss_t", 0) > 300:
            self._rss_t = time.time()
            per = {n: round(tree_rss_gb(j["pid"]), 2) for n, j in self.st["jobs"].items() if alive(j.get("pid"))}
            self.log(f"RAM: available {ma:.1f} GB, unit {cg:.1f} GB, job RSS (with workers) {per}")
        gm = gmod_instances()
        ram_low = (ma < self.a.ram_floor_gb or (cg and cg > self.a.ram_cap_gb) or gm >= 2  # 2 GMod captures: no optional jobs
                   or bool(self.game))  # the user is playing: no optional jobs (fast392, HQ)
        # incremental black / no-depth frame scan (CPU, streams one frame at a time) every 30 min
        bf = getattr(self, "_bf", None)
        if bf is not None and bf.poll() is not None:
            self._bf = None
        if getattr(self, "_bf", None) is None and time.time() - getattr(self, "_bf_t", 0) > 1800:
            self._bf_t = time.time()
            self._bf = subprocess.Popen(["nice", "-n", "15", PY, "-m", "refrakt_ml.badframes"], cwd=ML, env=ENV,
                                        stdout=open(os.path.join(self.work, "badframes.log"), "a"), stderr=subprocess.STDOUT)
        def job_low(spec):  # "gmod_ok" jobs ignore the GMod count; stop below ram_stop_gb MemAvailable instead
            if spec.get("gmod_ok") and not self.game:
                return ma < float(spec.get("ram_stop_gb", 5.0)) or bool(cg and cg > self.a.ram_cap_gb)
            return ram_low
        if any(job_low(sp) for sp in jobs.values()):
            for n, spec in jobs.items():
                if spec.get(mode, {}).get("optional") and job_low(spec) and alive(self.st["jobs"].get(n, {}).get("pid")):
                    self.stop(n, f"RAM low (available {ma:.1f} GB, unit {cg:.1f} GB)")
                    self.st["jobs"][n]["retry_at"] = time.time() + 900
                    break
        # VRAM floor: terminate optional jobs first (they free their VRAM; SIGSTOP would not)
        floor = self.a.floor_gb if mode == "capped" else 1.0
        if 0 < fg < floor:
            for n, spec in jobs.items():
                # the job owning an alternation slot is the only training job (like main): stopped only below 1.5 GB
                if n == alt_active and fg >= min(floor, 1.5):
                    continue
                if spec.get(mode, {}).get("optional") and alive(self.st["jobs"].get(n, {}).get("pid")):
                    self.stop(n, f"free VRAM {fg:.1f} GB < floor")
                    self.st["jobs"][n]["retry_at"] = time.time() + 600
                    break
        # labelling (full mode only, before optional jobs take VRAM)
        if mode == "full" and not held:
            todo = self.labels_needed(cfg)
            if todo:
                for n in list(self.st["jobs"]):
                    self.stop(n, "teacher labelling first (needs the VRAM)")
                fg = free_gb()
                lc = cfg["label"]
                for n, root, cnt in todo:
                    if fg < lc.get("need_gb", 7.0) + self.a.reserve_gb:
                        self.log(f"labelling {n} waits: free {fg:.1f} GB")
                        break
                    rc = self.run_tool("label", [PY, "-m", "refrakt_ml.label", root, "--refine-steps", str(lc.get("refine", 1)),
                                                 "--min-invalid", str(lc.get("min_invalid", 0.03)), "--skip-test"], timeout=4 * 3600)
                    if rc == 0:
                        self.st["labelled"][n] = cnt
                        self.save()
                    fg = free_gb()
                    if slot_held():
                        break
        # (re)start jobs
        for n, spec in jobs.items():
            if not spec.get("enabled", True) or mode not in spec or spec[mode].get("off"):
                continue
            if alt_active and n != alt_active and (n in alt_jobs or spec[mode].get("optional")):
                continue
            if not in_hours(spec) and n != alt_active:
                continue
            j = self.st["jobs"].get(n, {})
            if alive(j.get("pid")) or j.get("done") or time.time() < j.get("retry_at", 0):
                continue
            if j.get("gave_up") and j["gave_up"] == json.dumps([spec.get("args"), spec[mode], spec.get("out"), spec.get("init")]):
                continue
            if mem_available_gb() < self.a.job_ram_gb:  # new jobs only with MemAvailable >= --job-ram-gb
                if time.time() - self.st.setdefault("skip_log", {}).get(n + "/ram", 0) > 600:
                    self.st["skip_log"][n + "/ram"] = time.time()
                    self.log(f"{n}: waiting for RAM (available {mem_available_gb():.1f} GB < {self.a.job_ram_gb})")
                continue
            if n == alt_active:  # its slot: the only training job, plain capped-mode VRAM floor + the RAM stop line
                if spec.get("gmod_ok") and job_low(spec):
                    continue
                if fg - float(spec[mode]["cap"]) < self.a.floor_gb:
                    if time.time() - self.st.setdefault("skip_log", {}).get(n, 0) > 600:
                        self.st["skip_log"][n] = time.time()
                        self.log(f"{n}: waiting for VRAM in its slot (free {fg:.1f} GB, cap {spec[mode]['cap']})")
                    continue
                self.start(n, spec, mode)
                time.sleep(20)
                fg = free_gb()
                continue
            if spec[mode].get("optional"):  # only once every required job of this mode runs
                req = [o for o, sp in jobs.items() if sp.get("enabled", True) and mode in sp and not sp[mode].get("off")
                       and not sp[mode].get("optional") and not self.st["jobs"].get(o, {}).get("done")]
                if not all(alive(self.st["jobs"].get(o, {}).get("pid")) for o in req):
                    continue
            if spec[mode].get("optional") and spec.get("gmod_ok"):  # start only if MemAvailable stays > 6 GB after it
                rs = float(spec.get("ram_start_gb", 8.5))
                if self.st.get("oom_night", {}).get(n) == night_key():  # OOM-killed tonight: the safe line
                    rs = max(rs, float(spec.get("ram_start_oom_gb", 8.5)))
                if job_low(spec) or mem_available_gb() < rs:
                    if time.time() - self.st.setdefault("skip_log", {}).get(n, 0) > 600:
                        self.st["skip_log"][n] = time.time()
                        self.log(f"{n}: waiting for RAM (available {mem_available_gb():.1f} GB, unit {cg:.1f} GB)")
                    continue
            elif spec[mode].get("optional") and (ram_low or mem_available_gb() < self.a.ram_floor_gb + 4):
                continue
            if spec[mode].get("optional"):  # leave --floor-gb + --gmod-reserve-gb per running GMod capture instance free
                gi = gmod_instances()
                if fg - float(spec[mode]["cap"]) < self.a.floor_gb + self.a.gmod_reserve_gb * gi:
                    if time.time() - self.st.setdefault("skip_log", {}).get(n, 0) > 600:
                        self.st["skip_log"][n] = time.time()
                        self.log(f"{n}: waiting for VRAM (free {fg:.1f} GB, cap {spec[mode]['cap']}, GMod instances {gi})")
                    continue
            elif mode == "capped" and fg - float(spec[mode]["cap"]) < self.a.floor_gb:
                self.log(f"{n}: waiting for VRAM (free {fg:.1f} GB)")
                continue
            self.start(n, spec, mode)
            time.sleep(20)  # let it allocate before the next decision
            fg = free_gb()
        # promotion (asynchronous: the loop keeps watching the capture slot and VRAM meanwhile)
        if self.promo is not None and self.promo.poll() is not None:
            self.log(f"promote rc={self.promo.returncode}")
            self.promo = None
        # final pass (cfg "final_promote_at": "HH:MM", local time, once per day): re-promote every track's
        # best.pt so the best model of each track is registered before the deadline, even if it was seen before
        fa = cfg.get("final_promote_at")
        day = time.strftime("%F")
        if fa and time.strftime("%H:%M") >= fa and time.strftime("%H:%M") < "12:00" and self.st.get("final_done") != day:
            self.st["final_done"] = day
            for n in jobs:
                self.st["promoted"].pop(n, None)
            self.log(f"final promotion pass ({fa}): every track re-promoted")
        for n, spec in jobs.items():
            nb = os.path.join(spec["out"], "NEW_BEST")
            if self.promo is None and os.path.exists(nb) and spec.get("track") in ("quality", "fast", "hq"):
                key = open(nb).read().strip()
                try:  # step-0 "best" = the untouched start weights (first eval of a fresh run): nothing to promote
                    if json.load(open(os.path.join(spec["out"], "best.json"))).get("step") == 0:
                        continue
                except (OSError, ValueError):
                    pass
                if (self.st["promoted"].get(n) != key and fg > 1.5 + (self.a.floor_gb if mode == "capped" else 1.0)
                        and mem_available_gb() > 5.0 and cgroup_mem_gb() < 7.5 and not eval_busy()):  # streaming promote: ~1.5 GB extra; runs even with 2 GMod captures
                    self.st["promoted"][n] = key
                    self.save()
                    lf = open(os.path.join(self.work, "promote.log"), "a")
                    args = [PY, "-m", "refrakt_ml.promote", spec["out"], "--track", spec.get("track", "quality")]
                    lf.write(f"\n===== {time.strftime('%F %T')} {' '.join(args)}\n")
                    lf.flush()
                    self.log(f"promote {n} (async)")
                    self.promo = subprocess.Popen(args, cwd=ML, env=ENV, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        # TensorRT speed suite: GMod holds capture slot 1 continuously, so ask for it (slot-request file); the runner
        # releases the slot for ~30 min between sessions. Take it (flock), run what fits in 28 min, release it.
        suite = cfg.get("speed_suite") or []
        done = self.st.setdefault("speed_done", [])
        todo = [c for c in suite if json.dumps(c) not in done]
        req = os.path.join(os.path.dirname(cfg.get("slot", SLOT1)), "slot-request")
        if todo and self.promo is None:
            if not os.path.exists(req):
                open(req, "w").write(f"refrakt-train driver (pid {os.getpid()}): TensorRT speed suite, {len(todo)} runs, "
                                     f"needs an idle GPU for up to 30 min; requested {time.strftime('%F %T')}\n")
                self.log("slot-request written (speed suite)")
            if not held:
                self.speed_window(cfg, todo, done, req)
                return
        elif not todo:
            remove_own_request(req)
        # GPU-quiet work
        if not held and mode == "full" and self.promo is None:  # slot free for >= full_after s
            pass
            if slot_held():
                self.save()
                return
            if time.time() - self.st.get("trt_checked", 0) > 600:
                self.st["trt_checked"] = time.time()
                from .promote import load_zoo
                if any(m.get("trt") is None for m in load_zoo()["models"]):
                    self.run_tool("trt-pending", [PY, "-m", "refrakt_ml.promote", "--trt-pending"], timeout=3600)
            if time.time() - self.st.get("baselines_checked", 0) > 1800:
                self.st["baselines_checked"] = time.time()
                if self.run_tool("baselines-check", [PY, "-m", "refrakt_ml.promote", "--baselines", "--check"], timeout=600) == 10:
                    for n in list(self.st["jobs"]):
                        self.stop(n, "DA2-S / MoGe-3 reference scoring (needs the VRAM)")
                    self.run_tool("baselines", [PY, "-m", "refrakt_ml.promote", "--baselines"], timeout=5400)
        self.save()

    def speed_window(self, cfg, todo, done, req):
        import fcntl
        slot = cfg.get("slot", SLOT1)
        fd = os.open(slot, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return
        self.log(f"took capture slot for the speed suite ({len(todo)} runs)")
        ENV["REFRAKT_SLOT_OWNER"] = str(os.getpid())
        try:
            for n in list(self.st["jobs"]):
                self.stop(n, "speed suite (holding the capture slot)")
            t0 = time.time()
            for cmd in todo:
                left = 28 * 60 - (time.time() - t0)
                if left < 120:
                    break
                if self.run_tool("speed", [PY, "-m"] + cmd, timeout=left) == 0:  # cmd[0]: module
                    done.append(json.dumps(cmd))
                    self.save()
            self.run_tool("docs", [PY, "-m", "refrakt_ml.promote", "--write-docs"], timeout=300)
        finally:
            ENV.pop("REFRAKT_SLOT_OWNER", None)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            left_n = len([c for c in (cfg.get("speed_suite") or []) if json.dumps(c) not in done])
            if not left_n:
                remove_own_request(req)
            self.log(f"released capture slot; speed runs left: {left_n}")
            self.save()

    def loop(self):
        self.log(f"driver start (pid {os.getpid()})")
        # adopt jobs left running by a previous driver: stop them so this driver owns its children
        for n, j in self.st["jobs"].items():
            if alive(j.get("pid")):
                self.stop(n, "driver restart")
        while True:
            try:
                self.tick()
            except SystemExit:
                raise
            except Exception as e:  # keep driving
                import traceback
                self.log(f"tick error: {e}\n{traceback.format_exc()[-1500:]}")
            time.sleep(self.a.interval)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--full-after", type=float, default=180, help="seconds the capture slot must be free before full mode")
    ap.add_argument("--floor-gb", type=float, default=2.5, help="minimum free VRAM while a game captures")
    ap.add_argument("--reserve-gb", type=float, default=2.0, help="free VRAM left in full mode (>= 1 GB rule + tools)")
    ap.add_argument("--job-ram-gb", type=float, default=6.0,
                    help="start a job only with MemAvailable >= this; below this + 2 GB jobs start with 0 DataLoader workers")
    ap.add_argument("--gmod-reserve-gb", type=float, default=1.5, help="extra free VRAM per running GMod instance before an optional job starts (measured GMod growth ~1.5 GB)")
    ap.add_argument("--game-cap-gb", type=float, default=3.0, help="VRAM cap for the main job while the user plays")
    ap.add_argument("--ram-floor-gb", type=float, default=6.0, help="system MemAvailable below this stops optional jobs")
    ap.add_argument("--ram-cap-gb", type=float, default=8.0, help="unit (cgroup) memory above this stops optional jobs")
    a = ap.parse_args(argv)
    Driver(a).loop()


if __name__ == "__main__":
    sys.exit(main())

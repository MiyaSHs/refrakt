#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Hidden display for refrakt tooling: the only sanctioned way to put anything graphical on screen.

Starts a hidden `kwin_wayland --virtual` (or `gamescope --backend headless`), proves that the Wayland
socket and the Xwayland DISPLAY it hands out belong to the process tree it started, and refuses
(exit 3 / HiddenDisplayRefused) whenever the result could be the user's session.

Incident 2026-12-14: a launcher picked the user's :0 because kwin was slow and an inode filter came
back empty; a game ran on the user's desktop for ~2 minutes. Every check here fails closed.

Ownership proof (no guessing from socket inode order):
  Wayland  the socket's `<name>.lock` is flock()ed by a PID of our tree (/proc/locks), and the
           socket is listening (/proc/net/unix).
  X11      /tmp/.X<n>-lock names a PID of our tree, /tmp/.X11-unix/X<n> is listening, no readable
           process outside the tree holds that socket, and a running Xwayland of the tree serves :<n>.
           kwin 6 starts Xwayland lazily: until then the lowest display whose lock our kwin holds is
           the one it serves (the next one is its init display).
guard_env (before every exec of a game/app): DISPLAY / WAYLAND_DISPLAY must not be a user display
(:0, :1, wayland-0, wayland-1, $REFRAKT_USER_DISPLAYS, $REFRAKT_USER_WAYLAND, the caller's original
values) and their lock owner must be a hidden compositor (kwin_wayland --virtual, gamescope
--backend headless, or a nested gamescope whose own parent display is hidden) or one of its children.

CLI (bash twin: tools/lib/hidden-display.sh):
  hidden_display.py start [--backend kwin|gamescope] [--width W] [--height H] [--no-xwayland]
                          [--socket NAME] [--runtime-dir DIR] [--kwin-config DIR] [--log FILE]
                          [--timeout S] [--nice N] [--no-dbus] [--format sh|json] [-- EXTRA ARGS]
        prints HD_PID / HD_WAYLAND_DISPLAY / HD_DISPLAY / HD_RUNTIME_DIR / HD_LOG; exit 3 = refused
  hidden_display.py guard                 check the current environment; exit 3 = refused
  hidden_display.py exec -- CMD ...       guard, then exec CMD
  hidden_display.py verify --pid P [--display :N] [--wayland NAME] [--runtime-dir DIR]
  hidden_display.py stop PID              SIGTERM, then SIGKILL, the process group of PID

Test hooks (never needed in real use): HD_KWIN_BIN, HD_GAMESCOPE_BIN, HD_X11_DIR (/tmp/.X11-unix),
HD_XLOCK_DIR (/tmp), HD_DBUS_RUN=0 (no dbus-run-session), HD_TIMEOUT (default 60 s).
"""
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REFUSED = 3
USER_DISPLAYS = (":0", ":1")
USER_WAYLAND = ("wayland-0", "wayland-1")

# The caller's original values, recorded once per process tree: the outermost launcher (bash twin at
# source time, or this module at import) exports them so children that unset DISPLAY still know.
for _k in ("DISPLAY", "WAYLAND_DISPLAY"):
    os.environ.setdefault(f"HD_ORIG_{_k}", os.environ.get(_k, ""))


class HiddenDisplayRefused(RuntimeError):
    pass


def _x11_dir():
    return os.environ.get("HD_X11_DIR", "/tmp/.X11-unix")


def _xlock_dir():
    return os.environ.get("HD_XLOCK_DIR", "/tmp")


def _default_rt():
    return os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"


# ---------------------------------------------------------------------------------------------- /proc
def _read(path, mode="r"):
    try:
        with open(path, mode) as f:
            return f.read()
    except OSError:
        return None


def _stat(pid):
    s = _read(f"/proc/{pid}/stat")
    if not s:
        return None
    rest = s[s.rfind(")") + 2:].split()
    return {"comm": s[s.find("(") + 1:s.rfind(")")], "state": rest[0], "ppid": int(rest[1])}


def _alive(pid):
    st = _stat(pid)
    return bool(st) and st["state"] not in ("Z", "X")


def _cmdline(pid):
    c = _read(f"/proc/{pid}/cmdline", "rb")
    return [a.decode(errors="replace") for a in c.split(b"\0") if a] if c else []


def _environ(pid):
    c = _read(f"/proc/{pid}/environ", "rb")
    if c is None:
        return None
    env = {}
    for kv in c.split(b"\0"):
        k, eq, v = kv.decode(errors="replace").partition("=")
        if eq:
            env[k] = v
    return env


def _all_pids():
    return [int(p) for p in os.listdir("/proc") if p.isdigit()]


def descendants(roots):
    """roots plus every live descendant (by ppid)."""
    kids = {}
    for p in _all_pids():
        st = _stat(p)
        if st:
            kids.setdefault(st["ppid"], []).append(p)
    out, todo = set(), [r for r in roots if _alive(r)]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo.extend(kids.get(p, ()))
    return out


def _ancestors(pid, limit=64):
    out = []
    while pid > 1 and limit:
        out.append(pid)
        st = _stat(pid)
        if not st:
            break
        pid, limit = st["ppid"], limit - 1
    return out


def unix_listeners():
    """path -> socket inode for listening Unix sockets (/proc/net/unix; '@' = abstract)."""
    out = {}
    for line in (_read("/proc/net/unix") or "").splitlines()[1:]:
        f = line.split()
        if len(f) >= 8 and int(f[3], 16) & 0x10000:  # __SO_ACCEPTCON
            out[f[7]] = int(f[6])
    return out


def _socket_holders(inode):
    """PIDs (whose fd tables we can read) holding socket:[inode]."""
    want, out = f"socket:[{inode}]", set()
    for p in _all_pids():
        try:
            for fd in os.listdir(f"/proc/{p}/fd"):
                try:
                    if os.readlink(f"/proc/{p}/fd/{fd}") == want:
                        out.add(p)
                        break
                except OSError:
                    pass
        except OSError:
            pass
    return out


def flock_holders(path):
    """PIDs holding a lock on PATH (/proc/locks), empty if none or no such file."""
    try:
        st = os.stat(path)
    except OSError:
        return set()
    out = set()
    for line in (_read("/proc/locks") or "").splitlines():
        f = line.replace("->", "").split()
        if len(f) < 6:
            continue
        try:
            maj, mnr, ino = f[5].split(":")
            if (int(maj, 16), int(mnr, 16), int(ino)) == (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino):
                out.add(int(f[4]))
        except ValueError:
            pass
    return out


def x_lock_pid(n):
    s = _read(os.path.join(_xlock_dir(), f".X{n}-lock"))
    try:
        return int(s.strip()) if s else None
    except ValueError:
        return None


def x_lock_displays():
    out = []
    try:
        names = os.listdir(_xlock_dir())
    except OSError:
        return out
    for name in names:
        if name.startswith(".X") and name.endswith("-lock") and name[2:-5].isdigit():
            out.append(int(name[2:-5]))
    return sorted(out)


# ---------------------------------------------------------------------------------------------- names
def parse_display(d):
    """':N', ':N.S', 'unix:N' -> N; anything else (TCP, garbage) -> None."""
    host, sep, rest = (d or "").partition(":")
    if not sep or host not in ("", "unix"):
        return None
    num = rest.split(".", 1)[0]
    return int(num) if num.isdigit() else None


def wayland_path(name, runtime_dir=None):
    return name if name.startswith("/") else os.path.join(runtime_dir or _default_rt(), name)


def _split(v):
    return [x for x in (v or "").replace(",", " ").split() if x]


def user_displays():
    s = {d for d in USER_DISPLAYS}
    s.update(_split(os.environ.get("REFRAKT_USER_DISPLAYS")))
    return {f":{parse_display(d)}" for d in s if parse_display(d) is not None}


def user_waylands():
    return set(USER_WAYLAND) | set(_split(os.environ.get("REFRAKT_USER_WAYLAND")))


# ---------------------------------------------------------------------------------------------- hidden?
def _arg_value(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a[len(flag) + 1:]
    return None


def _classify(pid, depth):
    """True = hidden compositor, False = a real (user) compositor / display server, None = neither."""
    st = _stat(pid)
    if not st:
        return None
    comm, args = st["comm"], _cmdline(pid)
    names = {os.path.basename(a) for a in args[:3]} | {comm}
    if any(n.startswith("kwin_wayland") for n in names):  # kwin_wayland, kwin_wayland_wrapper
        prog = next((i for i, a in enumerate(args) if os.path.basename(a) == "kwin_wayland"), None)
        if comm == "kwin_wayland" and prog is not None and "--virtual" in args[prog + 1:] \
                and "--drm" not in args:
            return True
        return False
    if comm.startswith("gamescope") or any(n == "gamescope" for n in names):
        backend = _arg_value(args, "--backend")
        if backend == "headless":
            return True
        if backend in ("wayland", "sdl") and depth < 3:
            env = _environ(pid)  # nested: hidden only if its own parent display is
            if env is None:
                return False
            sub = {k: env[k] for k in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR") if k in env}
            if not sub.get("DISPLAY") and not sub.get("WAYLAND_DISPLAY"):
                return False
            return not check_env(sub, depth + 1)
        return False
    if comm in ("Xorg", "X", "Xwayland", "gnome-shell", "sway", "Hyprland", "weston", "mutter", "labwc",
                "river", "wayfire", "niri", "cosmic-comp", "startplasma-wayland", "plasmashell"):
        return None if comm == "Xwayland" else False  # Xwayland: decided by its compositor
    return None


def owner_hidden(pid, depth=0):
    for p in _ancestors(pid):
        r = _classify(p, depth)
        if r is not None:
            return r
    return False


def _describe(pid):
    st = _stat(pid)
    return f"pid {pid} ({st['comm'] if st else 'gone'}: {' '.join(_cmdline(pid))[:120]})"


def _orig_is_user(var, value):
    """The caller's original value counts as the user's session unless a hidden compositor owns it."""
    orig = os.environ.get(f"HD_ORIG_{var}", "")
    if not orig or orig != value:
        return False
    if var == "DISPLAY":
        n = parse_display(value)
        pid = x_lock_pid(n) if n is not None else None
        return not (pid and _alive(pid) and owner_hidden(pid))
    hold = [p for p in flock_holders(wayland_path(value) + ".lock") if _alive(p)]
    return not (hold and all(owner_hidden(p) for p in hold))


def check_env(env=None, depth=0):
    """Problems (empty list = OK) with launching a graphical program in ENV (default os.environ)."""
    env = os.environ if env is None else env
    bad = []
    if env.get("WAYLAND_SOCKET"):
        bad.append("WAYLAND_SOCKET is set (an inherited compositor fd)")
    d = env.get("DISPLAY") or ""
    if d:
        n = parse_display(d)
        if n is None:
            bad.append(f"DISPLAY={d}: only local ':N' displays are allowed")
        elif f":{n}" in user_displays():
            bad.append(f"DISPLAY={d} is the user's session display")
        elif depth == 0 and _orig_is_user("DISPLAY", d):
            bad.append(f"DISPLAY={d} is the caller's original display and no hidden compositor owns it")
        else:
            pid = x_lock_pid(n)
            if not pid or not _alive(pid):
                bad.append(f"DISPLAY={d}: no live owner of {_xlock_dir()}/.X{n}-lock (stale or unknown display)")
            elif not owner_hidden(pid, depth):
                bad.append(f"DISPLAY={d} belongs to {_describe(pid)}, not a hidden compositor")
    w = env.get("WAYLAND_DISPLAY") or ""
    if w and os.path.basename(w) in user_waylands():
        bad.append(f"WAYLAND_DISPLAY={w} is the user's session socket")
    elif w and depth == 0 and _orig_is_user("WAYLAND_DISPLAY", w):
        bad.append(f"WAYLAND_DISPLAY={w} is the caller's original socket and no hidden compositor owns it")
    elif w or os.path.exists(wayland_path("wayland-0", env.get("XDG_RUNTIME_DIR"))):
        name = w or "wayland-0"  # libwayland's default when WAYLAND_DISPLAY is unset
        path = wayland_path(name, env.get("XDG_RUNTIME_DIR"))
        if os.path.exists(path):
            hold = [p for p in flock_holders(path + ".lock") if _alive(p)]
            if not hold:
                bad.append(f"WAYLAND_DISPLAY={name}: {path} has no live owner (stale socket)")
            else:
                for p in hold:
                    if not owner_hidden(p, depth):
                        bad.append(f"WAYLAND_DISPLAY={name} belongs to {_describe(p)}, not a hidden compositor")
    return bad


def guard_env(env=None, what="launch"):
    """Raise HiddenDisplayRefused if ENV (default os.environ) could reach the user's session."""
    bad = check_env(env)
    if bad:
        raise HiddenDisplayRefused(f"refusing to {what}: " + "; ".join(bad))
    return env if env is not None else os.environ


def guarded_env(env):
    """guard_env for a subprocess env dict; exits the program (status 3) on refusal."""
    try:
        return guard_env(env)
    except HiddenDisplayRefused as e:
        print(f"hidden-display: REFUSED: {e}", file=sys.stderr)
        sys.exit(REFUSED)


# ---------------------------------------------------------------------------------------------- verify
def owned_by(tree, wayland=None, runtime_dir=None, want_x=True, display=None):
    """(wayland_name, display) proven to belong to TREE, or raise HiddenDisplayRefused / return None (not yet)."""
    listen = unix_listeners()
    wl = None
    if wayland:
        path = wayland_path(wayland, runtime_dir)
        hold = flock_holders(path + ".lock")
        if hold - tree:
            raise HiddenDisplayRefused(f"{path} is locked by a process outside ours: "
                                       + ", ".join(_describe(p) for p in hold - tree))
        if not (hold & tree) or path not in listen:
            return None
        wl = wayland
    disp = None
    if want_x:
        cands = [n for n in ([parse_display(display)] if display else x_lock_displays())
                 if n is not None and x_lock_pid(n) in tree]
        if display and not cands and x_lock_pid(parse_display(display) or 0):
            raise HiddenDisplayRefused(f"{display} is owned by {_describe(x_lock_pid(parse_display(display)))}")
        xw = {}
        for p in tree:
            if (_stat(p) or {}).get("comm") == "Xwayland":
                a = _cmdline(p)
                if len(a) > 1 and parse_display(a[1]) is not None:
                    xw[parse_display(a[1])] = p
        if xw:
            cands = [n for n in cands if n in xw]
        if not cands:
            return None
        n = min(cands)
        sock = os.path.join(_x11_dir(), f"X{n}")
        if sock not in listen:
            return None
        outside = {p for p in _socket_holders(listen[sock]) if p not in tree}
        if outside:
            raise HiddenDisplayRefused(f"X socket {sock} is also held outside our tree: "
                                       + ", ".join(_describe(p) for p in outside))
        disp = f":{n}"
    return wl, disp


def _refuse_user(wl, disp):
    if disp and (disp in user_displays() or disp == os.environ.get("HD_ORIG_DISPLAY")):
        raise HiddenDisplayRefused(f"hidden compositor came up on {disp}, a user session display")
    if wl and (os.path.basename(wl) in user_waylands() or wl == os.environ.get("HD_ORIG_WAYLAND_DISPLAY")):
        raise HiddenDisplayRefused(f"hidden compositor came up on {wl}, a user session socket")


class HiddenDisplay:
    def __init__(self, pid, wayland, display, runtime_dir, log=None, proc=None):
        self.pid, self.wayland, self.display, self.runtime_dir, self.log, self.proc = \
            pid, wayland, display, runtime_dir, log, proc

    def env(self, base=None, x11_only=False):
        """BASE (default os.environ) pointed at this hidden display only."""
        e = {k: v for k, v in (os.environ if base is None else base).items()
             if k not in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET")}
        e["XDG_RUNTIME_DIR"] = self.runtime_dir
        if self.wayland and not x11_only:
            e["WAYLAND_DISPLAY"] = self.wayland
        if self.display:
            e["DISPLAY"] = self.display
        return e

    def alive(self):
        return _alive(self.pid)

    def stop(self, grace=3.0):
        stop(self.pid, grace)
        if self.proc:
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass

    def as_dict(self):
        return {"HD_PID": self.pid, "HD_WAYLAND_DISPLAY": self.wayland or "", "HD_DISPLAY": self.display or "",
                "HD_RUNTIME_DIR": self.runtime_dir, "HD_LOG": self.log or ""}


def stop(pid, grace=3.0):
    """TERM, then KILL, PID's process group (start() makes it a session + group leader). Never SIGINT
    (gamescope segfaults in the driver on SIGINT)."""
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return
    if pgid != pid:  # not a group we started: only the tree
        for p in descendants({pid}):
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    end = time.time() + grace
    while time.time() < end and _alive(pid):
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def wait_owned(tree_fn, wayland=None, runtime_dir=None, want_x=True, timeout=None, alive_fn=None, display=None):
    """Poll until owned_by() proves the sockets, TREE_FN() = current PID set. Raises on timeout/refusal."""
    timeout = float(os.environ.get("HD_TIMEOUT", 60)) if timeout is None else timeout
    end = time.time() + timeout
    while True:
        if alive_fn and not alive_fn():
            raise HiddenDisplayRefused("the hidden compositor exited before its display was proven")
        r = owned_by(tree_fn(), wayland, runtime_dir, want_x, display)
        if r:
            _refuse_user(*r)
            return r
        if time.time() >= end:
            raise HiddenDisplayRefused(
                f"no proof after {timeout:g} s that {'Xwayland and ' if want_x else ''}"
                f"{wayland or 'the Wayland socket'} belong to the compositor we started "
                "(slow start, missing socket or lock): not handing out any display")
        time.sleep(0.25)


def start(backend="kwin", width=1920, height=1080, xwayland=True, socket=None, runtime_dir=None,
          kwin_config=None, log=None, timeout=None, nice=None, dbus=None, extra_args=(), env_extra=None):
    """Start a hidden compositor and return a verified HiddenDisplay (raises HiddenDisplayRefused)."""
    rt = runtime_dir or _default_rt()
    os.makedirs(rt, mode=0o700, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET")}
    env["XDG_RUNTIME_DIR"] = rt
    env.update(env_extra or {})
    if kwin_config:  # own config dir, never the user's kwinrc; XTest through EIS without the prompt
        os.makedirs(kwin_config, exist_ok=True)
        with open(os.path.join(kwin_config, "kwinrc"), "w") as f:
            f.write("[Xwayland]\nXwaylandEisNoPrompt=true\n")
        env["XDG_CONFIG_HOME"] = kwin_config
    if dbus is None:
        dbus = os.environ.get("HD_DBUS_RUN", "1") != "0"
    report = None
    if backend == "kwin":
        sock = socket or f"rfx-hd-{os.getpid()}-{secrets.token_hex(3)}"
        if os.path.basename(sock) in user_waylands() or sock == os.environ.get("HD_ORIG_WAYLAND_DISPLAY"):
            raise HiddenDisplayRefused(f"socket name {sock} is a user session socket")
        path = wayland_path(sock, rt)
        if any(_alive(p) for p in flock_holders(path + ".lock")):
            raise HiddenDisplayRefused(f"{path} is already in use")
        argv = [os.environ.get("HD_KWIN_BIN", "kwin_wayland"), "--virtual", "--no-lockscreen",
                "--no-global-shortcuts", "--width", str(width), "--height", str(height), "--socket", sock]
        if xwayland:
            argv.append("--xwayland")
    elif backend == "gamescope":
        sock = None
        report = os.path.join(tempfile.mkdtemp(prefix="hd-gs-", dir=rt), "env")
        argv = [os.environ.get("HD_GAMESCOPE_BIN", "gamescope"), "--backend", "headless", "-W", str(width),
                "-H", str(height), "-w", str(width), "-h", str(height), *extra_args, "--",
                "sh", "-c", 'env > "$1.tmp" && mv "$1.tmp" "$1"; exec sleep infinity', "hd-report", report]
        extra_args = ()
    else:
        raise ValueError(f"unknown backend {backend}")
    argv += list(extra_args)
    if dbus and shutil.which("dbus-run-session"):
        argv = ["dbus-run-session", "--"] + argv
    if nice is not None:
        argv = ["nice", "-n", str(nice)] + argv
    logf = open(log, "ab") if log else subprocess.DEVNULL
    proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True, close_fds=True)
    if log:
        logf.close()
    try:
        if backend == "gamescope":
            end = time.time() + (float(os.environ.get("HD_TIMEOUT", 60)) if timeout is None else timeout)
            while not os.path.exists(report):
                if proc.poll() is not None:
                    raise HiddenDisplayRefused("gamescope exited before its display was proven")
                if time.time() >= end:
                    raise HiddenDisplayRefused("gamescope did not report its display in time")
                time.sleep(0.25)
            rep = dict(l.split("=", 1) for l in open(report).read().splitlines() if "=" in l)
            shutil.rmtree(os.path.dirname(report), ignore_errors=True)
            sock = rep.get("GAMESCOPE_WAYLAND_DISPLAY") or rep.get("WAYLAND_DISPLAY") or None
            want = rep.get("DISPLAY")
            if want and parse_display(want) is None:
                raise HiddenDisplayRefused(f"gamescope reported DISPLAY={want}")
            wl, disp = wait_owned(lambda: descendants({proc.pid}), sock, rt, bool(want), timeout,
                                  lambda: proc.poll() is None, display=want)
        else:
            wl, disp = wait_owned(lambda: descendants({proc.pid}), sock, rt, xwayland, timeout,
                                  lambda: proc.poll() is None)
        hd = HiddenDisplay(proc.pid, wl, disp, rt, log, proc)
        guard_env(hd.env(), "hand out the hidden display")
        return hd
    except BaseException:
        stop(proc.pid, 1.0)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        if report:
            shutil.rmtree(os.path.dirname(report), ignore_errors=True)
        raise


def verify(pid, display=None, wayland=None, runtime_dir=None, timeout=0.0):
    """Prove DISPLAY / WAYLAND belong to PID's process tree (e.g. a kwin started elsewhere)."""
    tree_fn = lambda: descendants({pid})  # noqa: E731
    wl, disp = wait_owned(tree_fn, wayland, runtime_dir, bool(display), timeout, lambda: _alive(pid), display)
    if display and disp != f":{parse_display(display)}":
        raise HiddenDisplayRefused(f"{display} is not the display of pid {pid} ({disp})")
    return wl, disp


# ---------------------------------------------------------------------------------------------- CLI
def _main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="hidden_display.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--backend", choices=("kwin", "gamescope"), default="kwin")
    s.add_argument("--width", type=int, default=1920)
    s.add_argument("--height", type=int, default=1080)
    s.add_argument("--no-xwayland", action="store_true")
    s.add_argument("--socket")
    s.add_argument("--runtime-dir")
    s.add_argument("--kwin-config", help="private XDG_CONFIG_HOME for kwin (XwaylandEisNoPrompt for xdotool)")
    s.add_argument("--log")
    s.add_argument("--timeout", type=float)
    s.add_argument("--nice", type=int)
    s.add_argument("--no-dbus", action="store_true")
    s.add_argument("--setenv", action="append", default=[], metavar="K=V", help="extra env for the compositor")
    s.add_argument("--format", choices=("sh", "json"), default="sh")
    s.add_argument("extra", nargs="*")
    sub.add_parser("guard")
    e = sub.add_parser("exec")
    e.add_argument("command", nargs=argparse.REMAINDER)
    v = sub.add_parser("verify")
    v.add_argument("--pid", type=int, required=True)
    v.add_argument("--display")
    v.add_argument("--wayland")
    v.add_argument("--runtime-dir")
    v.add_argument("--timeout", type=float, default=0.0)
    k = sub.add_parser("stop")
    k.add_argument("pid", type=int)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "start":
            hd = start(a.backend, a.width, a.height, not a.no_xwayland, a.socket, a.runtime_dir, a.kwin_config,
                       a.log, a.timeout, a.nice, False if a.no_dbus else None, a.extra,
                       dict(kv.split("=", 1) for kv in a.setenv))
            d = hd.as_dict()
            if a.format == "json":
                print(json.dumps(d))
            else:
                print("\n".join(f"{k}={shlex.quote(str(v))}" for k, v in d.items()))
            sys.stdout.flush()
            os._exit(0)  # leave the compositor running (no Popen cleanup)
        if a.cmd == "guard":
            guard_env()
            return 0
        if a.cmd == "exec":
            cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
            if not cmd:
                ap.error("exec needs a command")
            guard_env(what=f"exec {cmd[0]}")
            os.execvp(cmd[0], cmd)
        if a.cmd == "verify":
            wl, disp = verify(a.pid, a.display, a.wayland, a.runtime_dir, a.timeout)
            print(f"HD_WAYLAND_DISPLAY={shlex.quote(wl or '')}\nHD_DISPLAY={shlex.quote(disp or '')}")
            return 0
        if a.cmd == "stop":
            stop(a.pid)
            return 0
    except HiddenDisplayRefused as ex:
        print(f"hidden-display: REFUSED: {ex}", file=sys.stderr)
        return REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

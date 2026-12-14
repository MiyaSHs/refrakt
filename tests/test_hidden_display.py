#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""tools/lib/hidden-display.sh / hidden_display.py refuse every way a launch could reach the user's
session (incident 2026-12-14: a slow kwin + an empty inode filter put a game on :0).

Nothing real is started: kwin_wayland is a mock (a Python script with the same name that binds Unix
sockets and lock files in a temp dir), X sockets / lock files live in a temp dir (HD_X11_DIR /
HD_XLOCK_DIR), and PATH shims for kwin_wayland / gamescope / Xwayland / dbus-run-session trip a
wire file if anything tries to run the real ones.

    python3 tests/test_hidden_display.py
"""
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "tools", "lib")
SH = os.path.join(LIB, "hidden-display.sh")

MOCK_KWIN = textwrap.dedent("""\
    #!{py}
    # mock kwin_wayland: MOCK_MODE ok | slow | no_x | x_foreign | x_user0 | die
    import fcntl, os, socket, sys, time
    mode, a = os.environ.get("MOCK_MODE", "ok"), sys.argv[1:]
    if "--virtual" not in a and mode != "user":
        sys.exit("mock: refusing to run without --virtual")
    if mode == "die":
        sys.exit(1)
    if mode == "slow":
        time.sleep(float(os.environ.get("MOCK_DELAY", "30")))
    keep = []
    def listen(path):
        s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen(1); keep.append(s)
    if "--socket" in a:
        rt, name = os.environ["XDG_RUNTIME_DIR"], a[a.index("--socket") + 1]
        lk = open(os.path.join(rt, name + ".lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX); keep.append(lk)
        listen(os.path.join(rt, name))
    xd, xl = os.environ["HD_X11_DIR"], os.environ["HD_XLOCK_DIR"]
    if "--xwayland" in a and mode != "no_x":
        n = 0 if mode == "x_user0" else int(os.environ.get("MOCK_X_BASE", "20"))
        while mode != "x_user0" and os.path.exists(os.path.join(xl, f".X{{n}}-lock")):
            n += 2
        owner = os.environ["MOCK_FOREIGN_PID"] if mode == "x_foreign" else str(os.getpid())
        for k in (n, n + 1):
            with open(os.path.join(xl, f".X{{k}}-lock"), "w") as f:
                f.write(f"{{owner:>10}}\\n")
            listen(os.path.join(xd, f"X{{k}}"))
    while True:
        time.sleep(1)
""")

TRIP = """#!/bin/sh
echo "$0 $*" >> "{wire}"
exit 99
"""


def _read(path):
    with open(path) as f:
        return f.read()


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


class HiddenDisplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="hdtest-")
        cls.bin, cls.shim = os.path.join(cls.tmp, "bin"), os.path.join(cls.tmp, "shim")
        for d in ("bin", "shim", "x11", "xlock", "rt"):
            os.makedirs(os.path.join(cls.tmp, d), mode=0o700)
        cls.wire = os.path.join(cls.tmp, "tripwire")
        for name in ("kwin_wayland", "gamescope", "Xwayland", "dbus-run-session"):
            p = os.path.join(cls.shim, name)
            _write(p, TRIP.format(wire=cls.wire))
            os.chmod(p, 0o755)
        cls.kwin = os.path.join(cls.bin, "kwin_wayland")
        _write(cls.kwin, MOCK_KWIN.format(py=os.path.realpath(sys.executable)))
        os.chmod(cls.kwin, 0o755)
        cls.env = {"PATH": cls.shim + ":" + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": cls.tmp,
                   "XDG_RUNTIME_DIR": os.path.join(cls.tmp, "rt"), "HD_X11_DIR": os.path.join(cls.tmp, "x11"),
                   "HD_XLOCK_DIR": os.path.join(cls.tmp, "xlock"), "HD_KWIN_BIN": cls.kwin,
                   "HD_GAMESCOPE_BIN": os.path.join(cls.shim, "gamescope"), "HD_DBUS_RUN": "0",
                   "HD_TIMEOUT": "2", "HD_ORIG_DISPLAY": "", "HD_ORIG_WAYLAND_DISPLAY": ""}
        cls.saved = dict(os.environ)
        for k in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "REFRAKT_USER_DISPLAYS", "REFRAKT_USER_WAYLAND"):
            os.environ.pop(k, None)
        os.environ.update(cls.env)
        sys.path.insert(0, LIB)
        import hidden_display
        cls.hd = hidden_display
        cls.procs = []

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            p.wait()
        os.environ.clear()
        os.environ.update(cls.saved)
        subprocess.run(["rm", "-rf", cls.tmp])

    def tearDown(self):
        os.environ.pop("DISPLAY", None)
        os.environ.pop("WAYLAND_DISPLAY", None)
        os.environ.pop("MOCK_MODE", None)
        os.environ["HD_ORIG_DISPLAY"] = os.environ["HD_ORIG_WAYLAND_DISPLAY"] = ""
        self.assertFalse(os.path.exists(self.wire), "a real compositor binary was invoked: "
                         + (_read(self.wire) if os.path.exists(self.wire) else ""))

    # ---- helpers
    def mock_procs(self):
        out = []
        for p in os.listdir("/proc"):
            if p.isdigit():
                try:
                    if _read(f"/proc/{p}/comm").strip() == "kwin_wayland" and \
                            self.kwin in _read(f"/proc/{p}/cmdline"):
                        out.append(int(p))
                except OSError:
                    pass
        return out

    def start(self, mode, **kw):
        os.environ["MOCK_MODE"] = mode
        return self.hd.start(width=64, height=64, **kw)

    def run_sh(self, script, **env):
        e = dict(os.environ, **env)
        return subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True, timeout=30)

    def fake_user_session(self, n):
        """A live 'user compositor' (mock without --virtual) owning .X<n>-lock + X<n>."""
        e = dict(os.environ, MOCK_MODE="user", MOCK_X_BASE=str(n))
        p = subprocess.Popen([self.kwin, "--xwayland"], env=e, start_new_session=True)
        self.procs.append(p)
        lock = os.path.join(self.env["HD_XLOCK_DIR"], f".X{n}-lock")
        for _ in range(100):
            if os.path.exists(lock):
                break
            time.sleep(0.05)
        return p

    # ---- the happy path (proves the mocks are realistic enough)
    def test_ok_hands_out_own_display(self):
        hd = self.start("ok")
        try:
            self.assertTrue(hd.display and hd.display not in (":0", ":1"), hd.display)
            self.assertTrue(hd.wayland.startswith("rfx-hd-"))
            self.assertEqual(self.hd.check_env(hd.env()), [])
            self.assertEqual(self.hd.verify(hd.pid, hd.display, hd.wayland, hd.runtime_dir)[1], hd.display)
        finally:
            hd.stop()
        self.assertEqual(self.mock_procs(), [])

    # ---- failure modes
    def test_kwin_slow_to_start(self):
        os.environ["MOCK_DELAY"] = "30"
        t0 = time.time()
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.start("slow", timeout=1.5)
        self.assertLess(time.time() - t0, 10)
        self.assertEqual(self.mock_procs(), [], "the slow compositor must be killed on refusal")

    def test_empty_inode_no_xwayland(self):
        # kwin up (Wayland socket proven) but its X sockets never appear: the old filter then matched every
        # X socket, :0 included. Now: no display is handed out at all.
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.start("no_x", timeout=1.5)
        self.assertEqual(self.mock_procs(), [])

    def test_compositor_dies(self):
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.start("die", timeout=5)

    def test_x_lock_of_another_process(self):
        user = self.fake_user_session(40)
        os.environ["MOCK_FOREIGN_PID"] = str(user.pid)
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.start("x_foreign", timeout=1.5)

    def test_compositor_lands_on_user_display_0(self):
        with self.assertRaises(self.hd.HiddenDisplayRefused) as cm:
            self.start("x_user0", timeout=3)
        self.assertIn(":0", str(cm.exception))
        self.assertEqual(self.mock_procs(), [])
        for k in (0, 1):  # the mock's fake :0 / :1 files
            for f in (os.path.join(self.env["HD_XLOCK_DIR"], f".X{k}-lock"),
                      os.path.join(self.env["HD_X11_DIR"], f"X{k}")):
                if os.path.exists(f):
                    os.unlink(f)

    def test_stale_sockets(self):
        import socket
        xd, xl, rt = self.env["HD_X11_DIR"], self.env["HD_XLOCK_DIR"], self.env["XDG_RUNTIME_DIR"]
        # stale X display: socket file left behind, lock names a dead pid
        dead = subprocess.Popen(["true"]); dead.wait()
        _write(os.path.join(xl, ".X30-lock"), f"{dead.pid:>10}\n")
        s = socket.socket(socket.AF_UNIX); s.bind(os.path.join(xd, "X30")); s.close()
        # stale Wayland socket: file + unlocked .lock
        s = socket.socket(socket.AF_UNIX); s.bind(os.path.join(rt, "rfx-stale")); s.close()
        _write(os.path.join(rt, "rfx-stale.lock"), "")
        self.assertTrue(self.hd.check_env({"DISPLAY": ":30", "XDG_RUNTIME_DIR": rt}))
        self.assertTrue(self.hd.check_env({"WAYLAND_DISPLAY": "rfx-stale", "XDG_RUNTIME_DIR": rt}))
        r = self.run_sh(f'. "{SH}"; guard_env; echo LAUNCHED', DISPLAY=":30")
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertNotIn("LAUNCHED", r.stdout)
        # the stale :30 must not be picked up while our kwin has no X yet
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.start("no_x", timeout=1.5)
        # a live non-hidden owner (the user's compositor) is refused too
        self.fake_user_session(50)
        bad = self.hd.check_env({"DISPLAY": ":50"})
        self.assertTrue(bad and "not a hidden compositor" in bad[0], bad)

    def test_inherited_display_0(self):
        os.environ["DISPLAY"], os.environ["WAYLAND_DISPLAY"] = ":0", "wayland-1"
        with self.assertRaises(self.hd.HiddenDisplayRefused):
            self.hd.guard_env()
        marker = os.path.join(self.tmp, "launched")
        for script in (f'. "{SH}"; guard_env; touch "{marker}"',
                       f'"{SH}" exec -- touch "{marker}"',
                       f'python3 -I "{LIB}/hidden_display.py" exec -- touch "{marker}"'):
            for disp, wl in ((":0", ""), (":0.0", ""), ("unix:1", ""), ("", "wayland-1"), ("", "wayland-0")):
                env = {"DISPLAY": disp, "WAYLAND_DISPLAY": wl}
                r = self.run_sh(script, **env)
                self.assertEqual(r.returncode, 3, (script, env, r.stdout, r.stderr))
                self.assertFalse(os.path.exists(marker), (script, env))
        # the helper itself ignores the inherited :0 and hands out its own display, never :0
        out = self.run_sh(f'. "{SH}"; hd_start --width 64 --height 64 && hd_use && echo "D=$DISPLAY" && guard_env '
                          f'&& echo GUARD_OK; hd_stop', DISPLAY=":0", WAYLAND_DISPLAY="wayland-1",
                          MOCK_MODE="ok", HD_ORIG_DISPLAY=":0", HD_ORIG_WAYLAND_DISPLAY="wayland-1")
        self.assertIn("GUARD_OK", out.stdout, out.stderr)
        self.assertNotIn("D=:0\n", out.stdout)
        self.assertEqual(self.mock_procs(), [])

    def test_original_display_of_caller(self):
        # the caller's own (non-standard) session display, e.g. :50, is refused like :0
        self.fake_user_session(60)
        os.environ["HD_ORIG_DISPLAY"] = ":60"
        bad = self.hd.check_env({"DISPLAY": ":60"})
        self.assertTrue(any("original" in b or "not a hidden" in b for b in bad), bad)
        os.environ["REFRAKT_USER_DISPLAYS"] = ":60"
        try:
            r = self.run_sh(f'. "{SH}"; guard_env; echo LAUNCHED', DISPLAY=":60")
            self.assertEqual(r.returncode, 3)
        finally:
            del os.environ["REFRAKT_USER_DISPLAYS"]

    def test_tcp_display_and_wayland_socket_fd(self):
        self.assertTrue(self.hd.check_env({"DISPLAY": "localhost:0"}))
        self.assertTrue(self.hd.check_env({"WAYLAND_SOCKET": "3"}))

    def test_no_display_at_all_is_fine(self):
        self.assertEqual(self.hd.check_env({"XDG_RUNTIME_DIR": self.env["XDG_RUNTIME_DIR"]}), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

# SPDX-License-Identifier: MIT-0
"""Tests for `refrakt setup` (cli/refrakt_setup.py), install.sh's questions, and beta Mesa's
Vulkan driver on AMD / Intel (cli/refrakt.py game_mesa_vk_env & co). Everything runs under a
temporary HOME with mocked GPUs: nothing is fetched, no service is touched, the user's
refrakt.ini is never read or written."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent
_ROOT = _DIR.parent

_MODULE_TMP = tempfile.TemporaryDirectory()
_H = _MODULE_TMP.name
os.environ.update(HOME=_H, XDG_CONFIG_HOME=f"{_H}/.config", XDG_DATA_HOME=f"{_H}/.local/share",
                  XDG_CACHE_HOME=f"{_H}/.cache", REFRAKT_TTY="/nonexistent/tty", REFRAKT_GPU_VENDOR="nvidia")
for _k in ("REFRAKT_CONFIG", "REFRAKT_ZINK_MESA", "REFRAKT_MESA_VULKAN", "REFRAKT_MESA_BETA", "REFRAKT_AI_DEPTH",
           "REFRAKT_NVIDIA_FILES", "REFRAKT_SHADER_PACKS", "REFRAKT_LOOK", "REFRAKT_BUILD_GAMESCOPE",
           "REFRAKT_HOME_KEY", "REFRAKT_FETCH_MESA", "LD_LIBRARY_PATH"):
    os.environ.pop(_k, None)

_spec = importlib.util.spec_from_file_location("refrakt_cli_setup", _DIR / "refrakt.py")
R = importlib.util.module_from_spec(_spec)
sys.modules["refrakt_cli_setup"] = R
_spec.loader.exec_module(R)
S = R._setup_module()

NV = {"gpu": "nvidia", "installer": True, "trt_present": False, "first_install": True,
      "mesa_configured": False, "pacman": True, "kde": True, "shader_packs_installed": False}


def ctx(**kw):
    return {**NV, **kw}


def keys(qs):
    return [q.key for q in qs]


class FakeTty(S.Tty):
    def __init__(self, text):
        super().__init__(io.StringIO(text), io.StringIO())


class Parsing(unittest.TestCase):
    def test_yes_no(self):
        for t in ("y", "Y", "yes", "YES", "1", "true", "on", " y "):
            self.assertIs(S.parse_yes_no(t, False), True, t)
        for t in ("n", "No", "0", "false", "off"):
            self.assertIs(S.parse_yes_no(t, True), False, t)
        self.assertIs(S.parse_yes_no("", True), True)
        self.assertIs(S.parse_yes_no("  ", False), False)
        self.assertIsNone(S.parse_yes_no("maybe", True))

    def test_look(self):
        self.assertEqual(S.parse_look("", "Natural"), "Natural")
        self.assertEqual(S.parse_look("1", None), "None")
        self.assertEqual(S.parse_look("4", None), "Cinematic")
        self.assertEqual(S.parse_look("bodycam", None), "Bodycam")
        self.assertIsNone(S.parse_look("6", None))
        self.assertIsNone(S.parse_look("Film", None))

    def test_prompts_show_default(self):
        qs = {q.key: q for q in S.questions(ctx())}
        self.assertTrue(S.prompt_for(qs["mesa_beta"]).endswith("[y/N] "))
        self.assertTrue(S.prompt_for(qs["ai_depth"]).endswith("[Y/n] "))
        self.assertIn("Enter = Natural", S.prompt_for(qs["look"]))


class Applicability(unittest.TestCase):
    def test_nvidia_installer_first_install(self):
        qs = S.questions(ctx())
        self.assertEqual(keys(qs), ["mesa_beta", "ai_depth", "nvidia_files", "shader_packs", "look",
                                    "gamescope", "home_key"])
        q = {q.key: q for q in qs}
        self.assertIn("Zink", q["mesa_beta"].text)
        self.assertNotIn("RADV", q["mesa_beta"].text)
        self.assertIs(q["mesa_beta"].default, False)
        self.assertIn(S.TRT_SIZE, q["ai_depth"].text)
        self.assertIs(q["shader_packs"].default, False)
        self.assertEqual(q["look"].default, "Natural")

    def test_amd_skips_nvidia_only(self):
        qs = S.questions(ctx(gpu="amd", kde=False))
        self.assertNotIn("nvidia_files", keys(qs))
        self.assertNotIn("home_key", keys(qs))
        q = {q.key: q for q in qs}
        self.assertIn("RADV", q["mesa_beta"].text)
        self.assertIn("experimental", q["ai_depth"].text)
        self.assertNotIn("TensorRT", q["ai_depth"].text)
        self.assertIn("ANV", {q.key: q for q in S.questions(ctx(gpu="intel"))}["mesa_beta"].text)

    def test_no_gpu_no_depth_and_rerun(self):
        qs = S.questions(ctx(gpu="none", first_install=False, installer=False, pacman=False,
                             shader_packs_installed=True))
        self.assertEqual(keys(qs), ["shader_packs", "home_key"])
        self.assertIs(qs[0].default, True)  # already installed: keep them updated

    def test_trt_present_and_mesa_configured(self):
        q = {q.key: q for q in S.questions(ctx(trt_present=True, mesa_configured=True))}
        self.assertNotIn("TensorRT runtime (", q["ai_depth"].text)
        self.assertIn("Keep beta Mesa", q["mesa_beta"].text)
        self.assertIs(q["mesa_beta"].default, True)


class Resolve(unittest.TestCase):
    def setUp(self):
        self.qs = S.questions(ctx())
        self.warns = []

    def res(self, flags=None, env=None, **kw):
        return S.resolve(self.qs, flags or {}, env or {}, warn=self.warns.append, **kw)

    def test_no_tty_uses_defaults(self):
        self.assertIsNone(S.open_tty("/nonexistent/tty"))
        a, src = self.res(tty=None)
        self.assertEqual(a, {"mesa_beta": False, "ai_depth": True, "nvidia_files": True, "shader_packs": False,
                             "look": "Natural", "gamescope": True, "home_key": True})
        self.assertEqual(set(src.values()), {"default"})

    def test_flag_beats_env_beats_default(self):
        tty = FakeTty("")  # would answer defaults; must not be read
        a, src = self.res(flags={"mesa_beta": True, "look": "cinematic"},
                          env={"REFRAKT_MESA_BETA": "0", "REFRAKT_AI_DEPTH": "no", "REFRAKT_LOOK": "2"},
                          yes=True, tty=tty)
        self.assertIs(a["mesa_beta"], True)
        self.assertEqual(src["mesa_beta"], "flag")
        self.assertEqual(a["look"], "Cinematic")
        self.assertIs(a["ai_depth"], False)
        self.assertEqual(src["ai_depth"], "env")
        self.assertIs(a["nvidia_files"], True)
        self.assertEqual(src["nvidia_files"], "default")
        self.assertEqual(tty.out.getvalue(), "")

    def test_bad_env_warns_and_falls_through(self):
        a, src = self.res(env={"REFRAKT_SHADER_PACKS": "perhaps"}, yes=True)
        self.assertIs(a["shader_packs"], False)
        self.assertTrue(any("REFRAKT_SHADER_PACKS" in w for w in self.warns))
        with self.assertRaises(SystemExit):
            self.res(flags={"look": "Film"})

    def test_interactive(self):
        # mesa: y; ai: Enter (yes); nvidia files: junk then n; shaders: Enter; look: 3; then EOF
        tty = FakeTty("y\n\nwhat\nn\n\n3\n")
        a, src = self.res(tty=tty)
        self.assertEqual((a["mesa_beta"], a["ai_depth"], a["nvidia_files"], a["shader_packs"], a["look"]),
                         (True, True, False, False, "Bodycam"))
        self.assertIs(a["gamescope"], True)  # end of input: defaults
        self.assertEqual(src["mesa_beta"], "answer")
        out = tty.out.getvalue()
        self.assertIn("[y/N]", out)
        self.assertIn("please answer y or n", out)

    def test_plan_and_answers_file(self):
        c = ctx(gpu="amd", kde=False)
        qs = S.questions(c)
        a, src = S.resolve(qs, {"mesa_beta": True}, {}, yes=True)
        plan = "\n".join(S.plan_lines(qs, a, src, c))
        self.assertIn("mesa-git", plan)
        self.assertIn("Vulkan driver", plan)
        self.assertIn("[flag]", plan)
        with tempfile.TemporaryDirectory() as d:
            f = f"{d}/answers"
            S.write_answers(f, qs, a, c)
            text = Path(f).read_text()
            self.assertIn("gpu=amd\n", text)
            self.assertIn("nvidia_files=0\n", text)  # did not apply
            self.assertIn("home_key=0\n", text)
            back, bits = S.read_answers(f)
            self.assertEqual(bits["gpu"], "amd")
            self.assertIs(back["mesa_beta"], True)
            self.assertEqual(back["look"], "Natural")


INI = """; my settings
[general]
chain = sharpen, vignette   ; mine
fps_limit = 117

[zink]
; keep this comment
"""


class ConfigEdit(unittest.TestCase):
    def test_set_and_remove_keep_the_rest(self):
        out = S.edit_config_text(INI, {"zink.mesa_dir": "/m/usr/lib", "mesa.vulkan": "true"})
        self.assertEqual(R.ini_get(out, "zink", "mesa_dir"), "/m/usr/lib")
        self.assertEqual(R.ini_get(out, "mesa", "vulkan"), "true")
        self.assertIn("chain = sharpen, vignette   ; mine", out)
        self.assertIn("; keep this comment", out)
        self.assertIn("; my settings", out)
        self.assertEqual(R.ini_get(out, "general", "fps_limit"), "117")
        back = S.edit_config_text(out, {"zink.mesa_dir": None, "mesa.vulkan": None, "nope.x": None})
        self.assertIsNone(R.ini_get(back, "zink", "mesa_dir"))
        self.assertIsNone(R.ini_get(back, "mesa", "vulkan"))
        self.assertIn("chain = sharpen, vignette   ; mine", back)


def fake_mesa(root: Path, icds=("radeon_icd.x86_64.json", "intel_icd.x86_64.json")) -> Path:
    lib = root / "usr/lib"
    (lib / "dri").mkdir(parents=True)
    for f in ("libGLX_mesa.so.0", "libEGL_mesa.so.0", "dri/zink_dri.so", "libvulkan_radeon.so",
              "libvulkan_intel.so"):
        (lib / f).write_bytes(b"\x7fELF")
    (lib / "vulkan-icd").mkdir()
    for n in icds:
        drv = "libvulkan_radeon.so" if n.startswith("radeon") else "libvulkan_intel.so"
        (lib / "vulkan-icd" / n).write_text(json.dumps({"ICD": {"library_path": str(lib / drv)},
                                                        "file_format_version": "1.0.1"}))
    return lib


class ApplyMesa(unittest.TestCase):
    """The beta Mesa answer: fetch (a fake script), refrakt.ini, and the refraktd drop-in."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.lib = fake_mesa(d / "mesa")
        script = d / "fetch.sh"
        script.write_text(f"#!/bin/sh\necho 'fetching...' >&2\necho {self.lib}\n")
        self.cfg = d / "refrakt.ini"
        self.cfg.write_text(INI)
        self.env = {"REFRAKT_FETCH_MESA": str(script), "REFRAKT_CONFIG": str(self.cfg),
                    "XDG_CONFIG_HOME": str(d / "cfg")}
        self.old_env = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        self.restarts = []
        self.saved = (S._restart_refraktd, R.mesa_vk_check)
        S._restart_refraktd = lambda dry: self.restarts.append(dry)  # never the real service

    def tearDown(self):
        S._restart_refraktd, R.mesa_vk_check = self.saved
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_nvidia_sets_mesa_dir_only(self):
        R.mesa_vk_check = lambda *a, **k: self.fail("no Vulkan check on NVIDIA")
        self.assertTrue(S.apply_mesa(True, ctx(), False))
        text = self.cfg.read_text()
        self.assertEqual(R.ini_get(text, "zink", "mesa_dir"), str(self.lib))
        self.assertIsNone(R.ini_get(text, "mesa", "vulkan"))
        self.assertIn("; keep this comment", text)
        self.assertEqual(R.ini_get(text, "general", "fps_limit"), "117")
        self.assertFalse(R.refraktd_mesa_dropin().exists())

    def test_amd_vulkan_ok_then_off(self):
        R.mesa_vk_check = lambda icds, **k: (True, "AMD Radeon RX 9070 (RADV GFX1201)")
        self.assertTrue(S.apply_mesa(True, ctx(gpu="amd"), False))
        text = self.cfg.read_text()
        self.assertEqual(R.ini_get(text, "mesa", "vulkan"), "true")
        drop = R.refraktd_mesa_dropin()
        self.assertTrue(drop.exists())
        env = R.refraktd_mesa_env()
        self.assertTrue(env["VK_DRIVER_FILES"].startswith(str(self.lib / "vulkan-icd/radeon_icd.x86_64.json")))
        self.assertNotIn("intel_icd", env["VK_DRIVER_FILES"])
        self.assertEqual(env["LD_LIBRARY_PATH"], str(self.lib))
        self.assertEqual(self.restarts, [False])
        # answer no later: back to the system Mesa and driver
        self.assertTrue(S.apply_mesa(False, ctx(gpu="amd", mesa_configured=True), False))
        text = self.cfg.read_text()
        self.assertIsNone(R.ini_get(text, "zink", "mesa_dir"))
        self.assertIsNone(R.ini_get(text, "mesa", "vulkan"))
        self.assertFalse(drop.exists())
        self.assertIn("chain = sharpen, vignette   ; mine", text)

    def test_amd_vulkan_check_fails_keeps_system_driver(self):
        R.mesa_vk_check = lambda icds, **k: (False, "vulkaninfo found no GPU on it")
        self.assertTrue(S.apply_mesa(True, ctx(gpu="amd"), False))
        text = self.cfg.read_text()
        self.assertEqual(R.ini_get(text, "zink", "mesa_dir"), str(self.lib))  # Zink may still use it
        self.assertIsNone(R.ini_get(text, "mesa", "vulkan"))
        self.assertFalse(R.refraktd_mesa_dropin().exists())

    def test_fetch_failure_changes_nothing(self):
        Path(os.environ["REFRAKT_FETCH_MESA"]).write_text("#!/bin/sh\nexit 1\n")
        self.assertFalse(S.apply_mesa(True, ctx(gpu="amd"), False))
        self.assertEqual(self.cfg.read_text(), INI)

    def test_dry_run_writes_nothing(self):
        self.assertTrue(S.apply_mesa(True, ctx(gpu="amd"), True))
        self.assertEqual(self.cfg.read_text(), INI)


class MesaVulkan(unittest.TestCase):
    """Games launched through refrakt on beta Mesa's RADV / ANV (opt-in, AMD / Intel only)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.lib = fake_mesa(d / "mesa")
        self.cfg = d / "refrakt.ini"
        self.cfg.write_text(f"[zink]\nmesa_dir = {self.lib}\n[mesa]\nvulkan = true\n")
        self.sys = d / "icd.d"
        self.sys.mkdir()
        for n in ("radeon_icd.x86_64.json", "nvidia_icd.json"):
            (self.sys / n).write_text("{}")
        self.old = {k: os.environ.get(k) for k in ("REFRAKT_CONFIG", "REFRAKT_GPU_VENDOR")}
        os.environ.update(REFRAKT_CONFIG=str(self.cfg), REFRAKT_GPU_VENDOR="amd")
        self.ok = lambda icds: (True, "AMD Radeon")

    def tearDown(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_driver_files_keep_other_gpus(self):
        icds = R.private_vk_icds(str(self.lib), ["amd"])
        self.assertEqual([os.path.basename(p) for p in icds], ["radeon_icd.x86_64.json"])
        files = R.vk_driver_files(icds, [str(self.sys)])
        self.assertEqual(files, [icds[0], str(self.sys / "nvidia_icd.json")])  # system RADV replaced
        self.assertEqual([os.path.basename(p) for p in R.private_vk_icds(str(self.lib), ["intel"])],
                         ["intel_icd.x86_64.json"])
        self.assertEqual(R.private_vk_icds(str(self.lib), ["nvidia"]), [])

    def test_game_env(self):
        env = R.game_mesa_vk_env(["/usr/bin/vkcube"], check=self.ok)
        self.assertTrue(env["VK_DRIVER_FILES"].startswith(str(self.lib / "vulkan-icd/radeon_icd")))
        self.assertEqual(env["VK_ICD_FILENAMES"], env["VK_DRIVER_FILES"])
        self.assertTrue(env["LD_LIBRARY_PATH"].startswith(str(self.lib)))
        # Flatpak: host paths, never
        self.assertEqual(R.game_mesa_vk_env(["flatpak", "run", "org.example.Game"], check=self.ok), {})
        # check fails: the system driver
        self.assertEqual(R.game_mesa_vk_env(["/usr/bin/vkcube"], check=lambda i: (False, "x")), {})
        # NVIDIA: the private Mesa is only for Zink
        os.environ["REFRAKT_GPU_VENDOR"] = "nvidia"
        self.assertEqual(R.game_mesa_vk_env(["/usr/bin/vkcube"], check=self.ok), {})
        # opt-in only
        os.environ["REFRAKT_GPU_VENDOR"] = "intel"
        self.cfg.write_text(f"[zink]\nmesa_dir = {self.lib}\n")
        self.assertEqual(R.game_mesa_vk_env(["/usr/bin/vkcube"], check=self.ok), {})

    def test_launch_commands_get_it(self):
        saved = R.mesa_vk_check
        R.mesa_vk_check = self.ok
        try:
            _, env = R.build_inject(["/usr/bin/vkcube"])
            self.assertIn("VK_DRIVER_FILES", env)
            argv, _ = R.build_run(["/usr/bin/vkcube"], width=1920, height=1080, refresh=60,
                                  no_gamescope=False)
            self.assertTrue(any(a.startswith("VK_DRIVER_FILES=") for a in argv))
            argv, _ = R.build_run(["flatpak", "run", "org.example.Game"], width=1920, height=1080,
                                  refresh=60, no_gamescope=False)
            self.assertFalse(any("VK_DRIVER_FILES" in a for a in argv))
        finally:
            R.mesa_vk_check = saved

    def test_check(self):
        icds = R.private_vk_icds(str(self.lib), ["amd"])

        class Res:
            def __init__(self, out, rc=0):
                self.stdout, self.stderr, self.returncode = out, "", rc

        calls = []

        def runner(cmd, **kw):
            calls.append((cmd, kw["env"]["VK_DRIVER_FILES"]))
            return Res("GPU0:\n\tdeviceName         = AMD Radeon RX 9070 (RADV GFX1201)\n")

        ok, why = R.mesa_vk_check(icds, runner=runner, use_cache=False, which=lambda n: "/usr/bin/vulkaninfo")
        self.assertTrue(ok)
        self.assertIn("RADV", why)
        self.assertEqual(calls[0][0], ["/usr/bin/vulkaninfo", "--summary"])
        self.assertEqual(calls[0][1], icds[0])  # only the private driver is checked
        ok, why = R.mesa_vk_check(icds, runner=lambda c, **k: Res("\tdeviceName = llvmpipe (LLVM 20)\n"),
                                  use_cache=False, which=lambda n: "/usr/bin/vulkaninfo")
        self.assertFalse(ok)
        ok, why = R.mesa_vk_check(icds, runner=lambda c, **k: Res("", 1), use_cache=False,
                                  which=lambda n: "/usr/bin/vulkaninfo")
        self.assertFalse(ok)
        self.assertFalse(R.mesa_vk_check([], use_cache=False)[0])
        (self.lib / "libvulkan_radeon.so").unlink()
        ok, why = R.mesa_vk_check(icds, runner=runner, use_cache=False, which=lambda n: "/usr/bin/vulkaninfo")
        self.assertFalse(ok)
        self.assertIn("missing", why)


def _scratch_env(home: str, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("REFRAKT")}
    env.update(HOME=home, XDG_CONFIG_HOME=f"{home}/.config", XDG_DATA_HOME=f"{home}/.local/share",
               XDG_CACHE_HOME=f"{home}/.cache", REFRAKT_TTY="/nonexistent/tty", REFRAKT_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


class Cli(unittest.TestCase):
    """`refrakt setup --dry-run` and install.sh --help / --dry-run, in a scratch HOME."""

    def run_cli(self, args, **env):
        with tempfile.TemporaryDirectory() as home:
            r = subprocess.run([sys.executable, str(_DIR / "refrakt.py"), "setup", *args],
                               capture_output=True, text=True, timeout=60, env=_scratch_env(home, **env))
            left = sorted(str(p.relative_to(home)) for p in Path(home).rglob("*") if p.is_file())
        return r, left

    def test_dry_run_plan_changes_nothing(self):
        r, left = self.run_cli(["--dry-run"], REFRAKT_GPU_VENDOR="amd", REFRAKT_MESA_BETA="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Plan (amd GPU, dry run):", r.stdout)
        self.assertIn("no terminal", r.stderr)
        self.assertRegex(r.stdout, r"mesa beta .*mesa-git.*\[env\]")
        self.assertNotIn("nvidia files", r.stdout)
        self.assertIn("look           Natural", r.stdout)
        self.assertIn("+ bash ", r.stdout)  # would fetch
        self.assertNotIn(".config/refrakt/refrakt.ini", left)
        self.assertEqual([f for f in left if not f.startswith(".cache/")], [])

    def test_ask_only_answers_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = f"{d}/answers"
            r, _ = self.run_cli(["--installer", "--ask-only", "--answers-out", f, "--gpu", "nvidia", "--yes",
                                 "--no-gamescope", "--look", "Performance", "--shader-packs"])
            self.assertEqual(r.returncode, 0, r.stderr)
            text = Path(f).read_text()
        for line in ("gpu=nvidia", "ai_depth=1", "nvidia_files=1", "shader_packs=1", "look=Performance",
                     "gamescope=0", "mesa_beta=0"):
            self.assertIn(line + "\n", text)
        self.assertNotIn("  * ", r.stdout)  # ask only: nothing applied

    def test_install_sh_help(self):
        r = subprocess.run(["bash", str(_ROOT / "install.sh"), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0)
        for s in ("--mesa-beta", "REFRAKT_MESA_BETA", "--ai-depth", "--nvidia-files", "--shader-packs",
                  "--look NAME", "REFRAKT_LOOK", "--home-key", "--dry-run", "refrakt setup"):
            self.assertIn(s, r.stdout)

    def test_install_sh_dry_run(self):
        with tempfile.TemporaryDirectory() as home:
            env = _scratch_env(home, TMPDIR=home, PATH=os.environ.get("PATH", "/usr/bin:/bin"))
            r = subprocess.run(["bash", str(_ROOT / "install.sh"), "--dry-run", "--no-deps", "--no-gamescope",
                                "--no-model", "--mesa-beta", "--look", "Bodycam"],
                               capture_output=True, text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
            out = r.stdout + r.stderr
            self.assertEqual(r.returncode, 0, out[-3000:])
            left = [str(p.relative_to(home)) for p in Path(home).rglob("*") if p.is_file()]
        self.assertIn("==> Questions", out)
        self.assertIn("Plan (", out)
        self.assertRegex(out, r"mesa beta .*\[flag\]")
        self.assertRegex(out, r"look +Bodycam .*\[flag\]")
        self.assertRegex(out, r"gamescope +no .*\[flag\]")
        # questions before the build, the answers applied after the install
        self.assertLess(out.index("==> Questions"), out.index("==> Build"))
        self.assertLess(out.index("==> Install into"), out.index("==> Your choices"))
        self.assertIn("--no-shaders", out)
        self.assertIn("refrakt preset apply Bodycam", out)
        self.assertEqual([f for f in left if not f.startswith(".cache/")], [])

    def test_install_sh_dry_run_amd(self):
        """AMD (mocked): no NVIDIA questions, beta Mesa offers RADV for games and refraktd."""
        with tempfile.TemporaryDirectory() as home:
            env = _scratch_env(home, TMPDIR=home, REFRAKT_GPU_VENDOR="amd", REFRAKT_MESA_BETA="1",
                               PATH=os.environ.get("PATH", "/usr/bin:/bin"))
            r = subprocess.run(["bash", str(_ROOT / "install.sh"), "--dry-run", "--no-deps", "--no-gamescope",
                                "--no-model"], capture_output=True, text=True, timeout=120, env=env,
                               stdin=subprocess.DEVNULL)
            out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out[-3000:])
        self.assertIn("Plan (amd GPU, dry run):", out)
        self.assertNotIn("nvidia files", out)
        self.assertNotIn("TensorRT runtime", out)
        self.assertRegex(out, r"mesa beta .*Vulkan driver.*\[env\]")
        self.assertIn("refraktd drop-in", out)


if __name__ == "__main__":
    unittest.main()

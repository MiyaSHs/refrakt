# SPDX-License-Identifier: MIT-0
"""Unit tests for pure logic in cli/refrakt.py. Run: python3 -m unittest"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "refrakt.py"
_spec = importlib.util.spec_from_file_location("refrakt_cli", _SRC)
R = importlib.util.module_from_spec(_spec)
sys.modules["refrakt_cli"] = R
_spec.loader.exec_module(R)

INI = """; top comment
[general]
enabled = true          ; on/off
order = auto
chain = taa, sharpen

[effect.sharpen]
strength = 0.6
"""


class Ini(unittest.TestCase):
    def test_parse(self):
        d = R.ini_parse(INI)
        self.assertEqual(d["general"]["enabled"], "true")
        self.assertEqual(d["effect.sharpen"]["strength"], "0.6")
        self.assertEqual(R.parse_list(d["general"]["chain"]), ["taa", "sharpen"])

    def test_set_existing_keeps_comment(self):
        out = R.ini_set(INI, "general", "enabled", "false")
        self.assertIn("enabled = false          ; on/off", out)
        self.assertIn("; top comment", out)
        self.assertEqual(R.ini_get(out, "general", "enabled"), "false")

    def test_set_new_key_in_section(self):
        out = R.ini_set(INI, "general", "fps_limit", "120")
        self.assertEqual(R.ini_get(out, "general", "fps_limit"), "120")
        # stays inside [general], before [effect.sharpen]
        self.assertLess(out.index("fps_limit"), out.index("[effect.sharpen]"))

    def test_set_new_section(self):
        out = R.ini_set(INI, "effect.vignette", "radius", "0.8")
        self.assertEqual(R.ini_get(out, "effect.vignette", "radius"), "0.8")
        self.assertEqual(R.ini_get(out, "effect.sharpen", "strength"), "0.6")

    def test_split_key(self):
        self.assertEqual(R.split_key("effect.sharpen.strength"), ("effect.sharpen", "strength"))
        self.assertEqual(R.split_key("enabled"), ("general", "enabled"))


class Presets(unittest.TestCase):
    def test_apply_replaces_effect_sections(self):
        pre = "[general]\nchain = vignette\n[effect.vignette]\nstrength = 0.4\n[panel]\nlist = vignette\n"
        out = R.apply_preset(INI + "[fx]\ndefines = A=1\n", pre)
        d = R.ini_parse(out)
        self.assertEqual(d["general"]["chain"], "vignette")
        self.assertEqual(d["general"]["enabled"], "true")
        self.assertEqual(d["general"]["order"], "auto")
        self.assertNotIn("effect.sharpen", d)
        self.assertEqual(d["effect.vignette"]["strength"], "0.4")
        self.assertEqual(d["fx"]["defines"], "A=1")
        self.assertEqual(d["panel"]["list"], "vignette")
        self.assertIn("; top comment", out)

    def test_remove_key(self):
        out = R.ini_remove_key(INI, "general", "order")
        self.assertNotIn("order", R.ini_parse(out)["general"])

    def test_find_preset_rejects_bad_names(self):
        self.assertIsNone(R.find_preset("../etc/passwd"))
        self.assertIsNone(R.find_preset(".hidden"))


OPT_PRESET = """[general]
chain = refrakt_ssgi, refrakt_ssr, dlss5, sharpen
[preset]
optional = refrakt_ssgi, dlss5
label.refrakt_ssgi = Bounced light (SSGI)
needs.refrakt_ssgi = depth
default.refrakt_ssgi = 1
fallback.refrakt_ssgi = refrakt_gtao
cost.refrakt_ssgi = 1080p 1.1 ms, 1440p 1.7 ms, 4K 3.2 ms
label.dlss5 = DLSS 5 neural rendering
needs.dlss5 = dlss5
default.dlss5 = 0
cost.dlss5 = 1080p 9 ms, 1440p 12 ms, 4K 20 ms
[effect.refrakt_gtao]
radius = 1.0
[effect.sharpen]
strength = 0.3
"""


class PresetOptions(unittest.TestCase):
    """Optional heavy parts ([preset] optional / fallback / default / needs)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.shipped = t / "shipped"
        self.shipped.mkdir()
        (self.shipped / "Cinematic.ini").write_text(OPT_PRESET)
        (self.shipped / "Natural.ini").write_text(OPT_PRESET)
        self.cfg = t / "cfg/refrakt.ini"
        self.cfg.parent.mkdir()
        self.cfg.write_text(INI)
        self.env = {"REFRAKT_PRESETS_DIR": str(self.shipped), "REFRAKT_CONFIG": str(self.cfg),
                    "REFRAKT_GPU_VENDOR": "nvidia", "REFRAKT_DLSS5_RUNTIME": "1"}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def run_cli(self, *argv):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = R.main(list(argv))
        return rc, err.getvalue()

    def chain(self):
        return R.parse_list(R.ini_get(self.cfg.read_text(), "general", "chain"))

    def test_parse_and_cost(self):
        o = R.preset_options(OPT_PRESET)
        self.assertEqual([x["id"] for x in o], ["refrakt_ssgi", "dlss5"])
        self.assertEqual(o[0]["fallback"], "refrakt_gtao")
        self.assertTrue(o[0]["default"])
        self.assertFalse(o[1]["default"])
        self.assertEqual(o[0]["costs"], {1080: 1.1, 1440: 1.7, 2160: 3.2})
        self.assertEqual(R.cost_for_height(o[0]["costs"], None), 1.1)
        self.assertEqual(R.cost_for_height(o[0]["costs"], 1600), 1.7)
        self.assertEqual(R.cost_for_height(o[1]["costs"], 2160), 20.0)

    def test_defaults_and_fallback(self):
        self.assertEqual(self.run_cli("preset", "apply", "Cinematic")[0], 0)
        self.assertEqual(self.chain(), ["refrakt_ssgi", "refrakt_ssr", "sharpen"])
        text = self.cfg.read_text()
        self.assertNotIn("[preset]", text)
        self.assertNotIn("options.Cinematic", text)  # defaults are not remembered
        self.assertIn("[effect.refrakt_gtao]", text)  # fallback section comes along

    def test_with_without_aliases(self):
        rc, _ = self.run_cli("preset", "apply", "Cinematic", "--without", "SSGI", "--with", "dlss5")
        self.assertEqual(rc, 0)
        self.assertEqual(self.chain(), ["refrakt_gtao", "refrakt_ssr", "dlss5", "sharpen"])
        self.assertEqual(R.ini_get(self.cfg.read_text(), "panel", "options.Cinematic"), "dlss5")
        with self.assertRaises(SystemExit):
            self.run_cli("preset", "apply", "Cinematic", "--with", "bogus")

    def test_bare_name_means_apply(self):
        self.assertEqual(self.run_cli("preset", "Cinematic", "--with", "ssgi,dlss5")[0], 0)
        self.assertEqual(self.chain(), ["refrakt_ssgi", "refrakt_ssr", "dlss5", "sharpen"])

    def test_precedence(self):
        self.cfg.write_text(R.ini_set(INI, "panel", "options.Cinematic", ""))
        self.run_cli("preset", "apply", "Cinematic")  # remembered empty set beats default.X
        self.assertEqual(self.chain(), ["refrakt_gtao", "refrakt_ssr", "sharpen"])
        self.run_cli("preset", "apply", "Cinematic", "--with", "ssgi")  # CLI beats remembered
        self.assertEqual(self.chain(), ["refrakt_ssgi", "refrakt_ssr", "sharpen"])
        self.assertEqual(R.ini_get(self.cfg.read_text(), "panel", "options.Cinematic"), "refrakt_ssgi")
        self.run_cli("preset", "apply", "Cinematic")  # now remembered
        self.assertEqual(self.chain(), ["refrakt_ssgi", "refrakt_ssr", "sharpen"])

    def test_retired_name_enables_option(self):
        rc, err = self.run_cli("preset", "apply", "Cinematic-GI")
        self.assertEqual(rc, 0)
        self.assertIn("merged into 'Cinematic'", err)
        self.cfg.write_text(R.ini_set(INI, "panel", "options.Natural", ""))
        self.run_cli("preset", "apply", "Realism-DLSS5")
        self.assertIn("dlss5", self.chain())
        self.assertEqual(R.ini_get(self.cfg.read_text(), "panel", "preset"), "Natural")

    def test_unavailable(self):
        os.environ["REFRAKT_DLSS5_RUNTIME"] = "0"
        rc, err = self.run_cli("preset", "apply", "Cinematic", "--with", "dlss5")
        self.assertEqual(rc, 0)
        self.assertIn("needs the DLSS 5 runtime", err)
        self.assertIn("dlss5", self.chain())  # fail-open: left on when asked for
        self.run_cli("preset", "apply", "Cinematic")  # remembered but unavailable: off
        self.assertNotIn("dlss5", self.chain())
        os.environ["REFRAKT_GPU_VENDOR"] = "amd"
        caps = R.option_caps()
        self.assertEqual(R.option_available(["depth"], caps), (False, "needs depth (AI depth off)"))
        self.assertEqual(R.option_available(["nvidia"], caps), (False, "needs an NVIDIA GPU"))
        self.assertEqual(R.option_available(["dlss5"], caps), (False, "needs an NVIDIA GPU"))

    def test_list_json_options(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            R.main(["preset", "list", "--json"])
        rows = {r["name"]: r for r in json.loads(out.getvalue())}
        opts = rows["Cinematic"]["options"]
        self.assertEqual([o["id"] for o in opts], ["refrakt_ssgi", "dlss5"])
        for k in ("id", "label", "needs", "default", "cost", "available", "reason"):
            self.assertIn(k, opts[0])


class RetiredPresets(unittest.TestCase):
    """Merged built-in looks map to their replacement; Debug is hidden."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.shipped = t / "shipped"
        self.shipped.mkdir()
        # a stale copy from an older install, plus the replacement
        (self.shipped / "Photoreal.ini").write_text("[general]\nchain = fx:old.fx:Old\n")
        (self.shipped / "Bodycam.ini").write_text("[general]\nchain = local_tonemap\n")
        self.cfg = t / "cfg/refrakt.ini"
        self.cfg.parent.mkdir()
        self.cfg.write_text(INI)
        self.user = t / "cfg/presets"
        self.env = {"REFRAKT_PRESETS_DIR": str(self.shipped), "REFRAKT_CONFIG": str(self.cfg)}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_shipped_set(self):
        src = sorted(p.stem for p in (R.SOURCE_ROOT / "data/presets").glob("*.ini"))
        self.assertEqual(src, ["Bodycam", "Cinematic", "Debug", "Natural", "None", "Performance"])
        for old, new in R.RETIRED_PRESETS.items():
            self.assertNotIn(old, src)
            self.assertIn(new, src)

    def test_old_name_maps_with_note(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            f = R.find_preset("Photoreal")
        self.assertEqual(f.stem, "Bodycam")
        self.assertIn("merged into 'Bodycam'", err.getvalue())
        self.assertEqual(R.find_preset("realism", quiet=True).stem, "Natural")
        self.assertEqual(R.find_preset("Sharp", quiet=True).stem, "Performance")
        self.assertNotIn("Photoreal", R.list_presets())
        self.assertNotIn("Photoreal", R.builtin_presets())

    def test_user_preset_of_old_name_wins(self):
        self.user.mkdir()
        (self.user / "Film.ini").write_text("[general]\nchain = vignette\n")
        self.assertEqual(R.find_preset("Film"), self.user / "Film.ini")
        self.assertIn("Film", R.list_presets())

    def test_debug_hidden_from_list(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["preset", "list"])
        self.assertNotIn("Debug", out.getvalue().split())
        self.assertIn("None", out.getvalue().split())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["preset", "list", "--all"])
        self.assertIn("Debug", out.getvalue())


class PresetSave(unittest.TestCase):
    """`refrakt preset save NAME`: built-ins refused, user presets replaced."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.shipped = t / "shipped"
        self.shipped.mkdir()
        (self.shipped / "Shipped.ini").write_text("[general]\nchain = sharpen\n")
        self.cfg = t / "cfg/refrakt.ini"
        self.cfg.parent.mkdir()
        self.cfg.write_text(INI + "[panel]\nlist = taa, sharpen\n")
        self.user = t / "cfg/presets"
        self.env = {"REFRAKT_PRESETS_DIR": str(self.shipped), "REFRAKT_CONFIG": str(self.cfg)}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def save(self, name):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = R.main(["preset", "save", name])
        return code, err.getvalue()

    def test_builtin_refused_case_insensitive_and_none(self):
        for n, shown in (("Shipped", "Shipped"), ("shipped", "Shipped"), ("None", "None"),
                         ("NONE", "None"), (" none ", "None")):
            code, err = self.save(n)
            self.assertEqual(code, 1, n)
            self.assertIn(f"{shown} is a built-in look: choose another name", err)
        self.assertFalse(self.user.exists())  # nothing written
        self.assertEqual((self.shipped / "Shipped.ini").read_text(), "[general]\nchain = sharpen\n")
        self.assertNotIn("preset", R.ini_parse(self.cfg.read_text()).get("panel", {}))

    def test_new_then_overwrite(self):
        code, err = self.save("Mine (custom)")
        self.assertEqual(code, 0)
        self.assertIn("saved Mine (custom)", err)
        f = self.user / "Mine (custom).ini"
        d = R.ini_parse(f.read_text())
        self.assertEqual(d["general"]["chain"], "taa, sharpen")
        self.assertEqual(d["effect.sharpen"]["strength"], "0.6")
        self.assertEqual(d["panel"]["list"], "taa, sharpen")
        self.assertNotIn("enabled", d["general"])
        self.assertEqual(R.ini_parse(self.cfg.read_text())["panel"]["preset"], "Mine (custom)")
        self.assertEqual(R.find_preset("Mine (custom)"), f)
        # overwrite (any case) replaces the file, no twin
        self.cfg.write_text(R.ini_set(self.cfg.read_text(), "effect.sharpen", "strength", "0.9"))
        code, err = self.save("mine (CUSTOM)")
        self.assertEqual(code, 0)
        self.assertIn("replaced Mine (custom)", err)
        files = sorted(p.name for p in self.user.iterdir())
        self.assertEqual(files, ["mine (CUSTOM).ini"])
        self.assertEqual(R.ini_parse((self.user / files[0]).read_text())["effect.sharpen"]["strength"], "0.9")

    def test_from_empty_chain(self):
        self.cfg.write_text("[general]\nenabled = true\nchain =\n")
        code, _ = self.save("Blank")
        self.assertEqual(code, 0)
        text = (self.user / "Blank.ini").read_text()
        self.assertEqual(R.ini_parse(text)["general"]["chain"], "")
        # applying it back gives an empty chain
        self.assertEqual(R.ini_parse(R.apply_preset(INI, text))["general"]["chain"], "")

    def test_invalid_name(self):
        self.assertEqual(self.save("../x")[0], 1)
        self.assertEqual(self.save(".hidden")[0], 1)

    def test_shipped_wins_over_old_user_copy(self):
        self.user.mkdir()
        (self.user / "Shipped.ini").write_text("[general]\nchain = vignette\n")
        self.assertEqual(R.find_preset("Shipped"), self.shipped / "Shipped.ini")


class PresetAvailability(unittest.TestCase):
    """Presets whose effects are not installed are hidden (preset list / panel)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        (t / "data/effects").mkdir(parents=True)
        (t / "data/effects/effects.json").write_text(json.dumps(
            {"effects": [{"name": "sharpen"}, {"name": "vignette"}]}))  # no dlss_dlaa in this build
        sh = t / "shaders"
        (sh / "repo/Shaders").mkdir(parents=True)
        (sh / "repo/Shaders/Look Here.fx").write_text("technique Look {}\n")
        cur = sh / "curated/insane/Shaders"
        cur.mkdir(parents=True)
        (cur / "LocalContrastCS.fx").write_text("technique LocalContrastCS {}\n")
        (cur / "Leftover.fx").write_text("technique Leftover {}\n")  # entry dropped by its compile check
        (sh / "curated/insane/.refrakt-source.json").write_text(json.dumps({"entries": ["insane-localcontrast"]}))
        pre = t / "presets"
        pre.mkdir()
        presets = {
            "Ok": "chain = sharpen, fx:repo/Shaders/Look%20Here.fx:Look, fx:curated/insane/Shaders/LocalContrastCS.fx:LocalContrastCS",
            "NoDlss": "chain = dlss_dlaa, sharpen",
            "NoPack": "chain = vignette, fx:author/Shaders/Foo.fx:Foo",
            "WrongTech": "chain = fx:repo/Shaders/Look%20Here.fx:Other",
            "Leftover": "chain = fx:curated/insane/Shaders/Leftover.fx:Leftover",
        }
        for n, c in presets.items():
            (pre / f"{n}.ini").write_text(f"[general]\n{c}\n")
        (pre / "Imported.ini").write_text(f"[general]\nchain = fx:Ext.fx:Ext\n[fx]\nsearch_paths = {t / 'ext'}\n")
        (t / "ext").mkdir()
        (t / "ext/Ext.fx").write_text("technique Ext {}\n")
        self.names = [*presets, "Imported"]
        self.env = {"REFRAKT_DATA_DIR": str(t / "data"), "REFRAKT_SHADER_DIR": str(sh),
                    "REFRAKT_FX_BUNDLED_DIR": str(t / "none"), "REFRAKT_PRESETS_DIR": str(pre),
                    "REFRAKT_CONFIG": str(t / "cfg/refrakt.ini")}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_missing_effects(self):
        av = R.preset_availability(self.names)
        self.assertEqual(av["Ok"], [])
        self.assertEqual(av["NoDlss"], ["dlss_dlaa"])
        self.assertEqual(av["NoPack"], ["fx:author/Shaders/Foo.fx:Foo"])
        self.assertEqual(av["WrongTech"], ["fx:repo/Shaders/Look%20Here.fx:Other"])
        self.assertEqual(av["Leftover"], ["fx:curated/insane/Shaders/Leftover.fx:Leftover"])
        self.assertEqual(av["Imported"], [])  # its own [fx] search_paths count
        # appears as soon as the effect is installed
        (Path(self.tmp.name) / "shaders/author/Shaders").mkdir(parents=True)
        (Path(self.tmp.name) / "shaders/author/Shaders/Foo.fx").write_text("technique Foo {}\n")
        self.assertEqual(R.preset_availability(["NoPack"])["NoPack"], [])

    def test_list_json_and_all(self):
        import contextlib
        import io
        def run(*args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(R.main(["preset", "list", *args]), 0)
            return buf.getvalue()
        rows = {r["name"]: r for r in json.loads(run("--json", "--all"))}
        self.assertFalse(rows["NoDlss"]["available"])
        self.assertEqual(rows["NoDlss"]["missing"], ["dlss_dlaa"])
        self.assertTrue(rows["Ok"]["available"])
        shown = {r["name"] for r in json.loads(run("--json"))}
        self.assertIn("Ok", shown)
        self.assertNotIn("NoDlss", shown)
        plain = run().split()
        self.assertIn("Ok", plain)
        self.assertNotIn("NoPack", plain)
        self.assertIn("NoPack  (hidden: needs fx:author/Shaders/Foo.fx:Foo)", run("--all"))

    def test_unknown_builtins_never_hide(self):
        inv = R.EffectInventory(None, {})
        self.assertEqual(inv.missing("[general]\nchain = whatever, sharpen\n"), [])
        self.assertEqual(R.decode_fx_name("fx:a%2Cb/c%20d.fx:T"), ("a,b/c d.fx", "T"))


class Blockcheck(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(R.parse_blockcheck(0, "refrakt-blockcheck v1 ALLOWED\n"), (True, ""))
        ok, why = R.parse_blockcheck(10, "refrakt-blockcheck v1 BLOCKED flatpak app x\n")
        self.assertFalse(ok)
        self.assertEqual(why, "flatpak app x")
        # fail closed: wrong output / exit code is never "allowed"
        self.assertFalse(R.parse_blockcheck(0, "")[0])
        self.assertFalse(R.parse_blockcheck(1, "refrakt-blockcheck v1 ALLOWED")[0])


class Monitor(unittest.TestCase):
    def test_kscreen(self):
        j = {"outputs": [
            {"name": "DP-2", "enabled": True, "connected": True, "priority": 2,
             "currentModeId": "3", "rotation": 1,
             "modes": [{"id": "3", "refreshRate": 144.0, "size": {"width": 2560, "height": 1440}}]},
            {"name": "HDMI-A-1", "enabled": True, "connected": True, "priority": 1,
             "currentModeId": "1", "rotation": 1,
             "modes": [{"id": "1", "refreshRate": 60, "size": {"width": 3840, "height": 2160}}]},
            {"name": "X", "enabled": False, "connected": True, "priority": 0,
             "currentModeId": "1", "modes": [{"id": "1", "refreshRate": 30,
                                              "size": {"width": 1, "height": 1}}]}]}
        self.assertEqual(R.parse_kscreen_json(json.dumps(j)), (3840, 2160, 60.0))
        self.assertIsNone(R.parse_kscreen_json("garbage"))

    def test_xrandr(self):
        t = """Screen 0: minimum 16 x 16, current 3840 x 2160
HDMI-1 connected primary 3840x2160+0+0 (normal) 600mm x 340mm
   3840x2160     60.00*+  30.00
   1920x1080     60.00
DP-1 connected 1920x1080+3840+0
   1920x1080    143.98*
"""
        self.assertEqual(R.parse_xrandr(t), (3840, 2160, 60.0))


class Run(unittest.TestCase):
    def test_nested(self):
        argv, env = R.build_run(["game", "-x"], width=3840, height=2160, refresh=59.94,
                                inherited_env={"REFRAKT_DEBUG": "1"})
        self.assertEqual(env["REFRAKT"], "1")
        self.assertEqual(env["REFRAKT_MODE"], "post")
        self.assertEqual(argv[:4], ["gamescope", "--backend", "sdl", "-f"])
        self.assertIn("-r", argv)
        self.assertEqual(argv[argv.index("-r") + 1], "60")
        child = argv[argv.index("--") + 1:]
        self.assertEqual(child[0], "env")
        for v in ("REFRAKT", "REFRAKT_MODE", "REFRAKT_DEBUG", "VK_ADD_IMPLICIT_LAYER_PATH"):
            self.assertIn(v, child)
        self.assertEqual(child[-2:], ["game", "-x"])
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION=1", child)

    def test_refresh_flag_only_when_different(self):
        argv, _ = R.build_run(["g"], width=1, height=1, refresh=60, monitor_refresh=59.95,
                              inherited_env={}, gamescope_bin="/opt/gs")
        self.assertEqual(argv[0], "/opt/gs")
        self.assertNotIn("-r", argv[:argv.index("--")])
        argv, _ = R.build_run(["g"], width=1, height=1, refresh=120, monitor_refresh=60,
                              inherited_env={})
        self.assertEqual(argv[argv.index("-r") + 1], "120")

    def test_softfork_tags_and_resolve(self):
        gsm = R._gamescope_module()
        out = ("a\trefs/tags/3.16.9\nb\trefs/tags/3.17.1\nc\trefs/tags/dmemcg-experimental\n"
               "d\trefs/tags/3.16.30.2\ne\trefs/tags/3.17.1^{}\n")
        self.assertEqual(gsm.parse_tags(out), ["3.17.1", "3.16.30.2", "3.16.9"])
        self.assertEqual(gsm.resolve_gamescope({"use": "stock", "tag": "3.17.1"}), "gamescope")
        self.assertEqual(gsm.resolve_gamescope({}), "gamescope")

    def test_smooth_motion_plain(self):
        argv, env = R.build_run(["game"], width=1, height=1, refresh=60,
                                smooth_motion=True, inherited_env={})
        child = argv[argv.index("--") + 1:]
        self.assertIn("NVPRESENT_ENABLE_SMOOTH_MOTION=1", child)
        self.assertNotIn("NVPRESENT_ENABLE_SMOOTH_MOTION", env)

    def test_smooth_motion_flatpak(self):
        argv, _ = R.build_run(["flatpak", "run", "org.example.App", "--arg"],
                              width=1, height=1, refresh=60, smooth_motion=True,
                              inherited_env={})
        child = argv[argv.index("--") + 1:]
        i = child.index("flatpak")
        self.assertEqual(child[i + 1], "run")
        self.assertIn("--env=NVPRESENT_ENABLE_SMOOTH_MOTION=1", child)
        self.assertLess(child.index("--env=NVPRESENT_ENABLE_SMOOTH_MOTION=1"),
                        child.index("org.example.App"))
        self.assertEqual(child[-1], "--arg")

    def test_frame_lead(self):
        argv, env = R.build_run(["game"], width=1, height=1, refresh=60, inherited_env={},
                                vblank_lead_us=3000)
        self.assertEqual(env["gamescope_nested_vblank_lead_us"], "3000")
        child = argv[argv.index("--") + 1:]
        # gamescope only: the game gets it removed again
        self.assertIn("gamescope_nested_vblank_lead_us", child[:child.index("game")])
        _, env = R.build_run(["game"], width=1, height=1, refresh=60, inherited_env={},
                             gamescope_bin="/opt/gs", gs_hook="/x/librefrakt_gamescope.so",
                             vblank_lead_us=0)
        self.assertEqual(env["gamescope_nested_vblank_lead_us"], "0")
        _, env = R.build_run(["game"], width=1, height=1, refresh=60, inherited_env={})
        self.assertNotIn("gamescope_nested_vblank_lead_us", env)
        _, env = R.build_run(["g"], width=0, height=0, refresh=0, no_gamescope=True,
                             inherited_env={}, vblank_lead_us=3000)
        self.assertNotIn("gamescope_nested_vblank_lead_us", env)

    def test_upscale_argv(self):
        argv, _ = R.build_run(["game"], width=3840, height=2160, refresh=60, inherited_env={},
                              monitor_refresh=60, render=(2560, 1440), upscale_filter="fsr",
                              upscale_sharpness=2)
        gs = argv[:argv.index("--")]
        self.assertEqual(gs[gs.index("-W") + 1], "3840")
        self.assertEqual(gs[gs.index("-w") + 1], "2560")
        self.assertEqual(gs[gs.index("-h") + 1], "1440")
        self.assertEqual(gs[gs.index("-F") + 1], "fsr")
        self.assertEqual(gs[gs.index("--sharpness") + 1], "2")
        # the user's own -F wins (no second -F, no sharpness of ours)
        argv, _ = R.build_run(["game"], width=1920, height=1080, refresh=60, inherited_env={},
                              gamescope_args=["-F", "nis"], upscale_filter="fsr", upscale_sharpness=2)
        gs = argv[:argv.index("--")]
        self.assertEqual(gs.count("-F"), 1)
        self.assertEqual(gs[gs.index("-F") + 1], "nis")
        self.assertNotIn("--sharpness", gs)
        # no upscaling asked: native size, no filter
        argv, _ = R.build_run(["game"], width=1920, height=1080, refresh=60, inherited_env={})
        gs = argv[:argv.index("--")]
        self.assertEqual(gs[gs.index("-w") + 1], "1920")
        self.assertNotIn("-F", gs)

    def test_render_scale(self):
        self.assertEqual(R.parse_render_scale("1.5"), 1.5)
        self.assertEqual(R.parse_render_scale("2 ; half"), 2.0)
        self.assertAlmostEqual(R.parse_render_scale("50%"), 2.0)
        self.assertEqual(R.parse_render_scale("native"), 1.0)
        self.assertIsNone(R.parse_render_scale("0.5"))     # supersampling is not this option
        self.assertIsNone(R.parse_render_scale("x"))
        self.assertIsNone(R.parse_render_scale(""))
        self.assertEqual(R.render_size(3840, 2160, 1.5), (2560, 1440))
        self.assertEqual(R.render_size(2560, 1440, 2.0), (1280, 720))
        self.assertEqual(R.render_size(1920, 1080, 1.0), (1920, 1080))
        w, h = R.render_size(2560, 1440, 1 / 0.67)
        self.assertEqual((w % 2, h % 2), (0, 0))

    def test_resolve_upscale(self):
        # auto: the best filter that fits the budget
        up = R.resolve_upscale(None, 1.5, {}, None, 3840, 2160, 60)
        self.assertEqual(up["filter"], R.UPSCALE_AUTO_ORDER[0])
        self.assertEqual(up["render"], (2560, 1440))
        self.assertTrue(up["why"].startswith("auto"))
        # a tiny budget (very high refresh) falls back to cheaper filters
        up = R.resolve_upscale(None, None, {}, None, 7680, 4320, 1000)
        self.assertEqual(up["filter"], "linear")
        self.assertEqual(up["scale"], 1.0)
        # precedence: CLI > ini > game hint > auto
        hint = {"filter": "nis", "reason": "test", "render_scale": "1.5"}
        self.assertEqual(R.resolve_upscale(None, None, {}, hint, 1920, 1080, 60)["filter"], "nis")
        self.assertEqual(R.resolve_upscale(None, None, {}, hint, 1920, 1080, 60)["scale"], 1.5)
        self.assertEqual(R.resolve_upscale(None, None, {"filter": "linear"}, hint, 1920, 1080, 60)["filter"],
                         "linear")
        self.assertEqual(R.resolve_upscale(None, None, {"filter": "auto"}, hint, 1920, 1080, 60)["filter"],
                         "nis")
        self.assertEqual(R.resolve_upscale("sgsr", None, {"filter": "linear"}, hint, 1920, 1080, 60)["filter"],
                         "sgsr")
        self.assertEqual(R.resolve_upscale(None, 2.0, {"render_scale": "1.5"}, hint, 1920, 1080, 60)["scale"],
                         2.0)
        self.assertEqual(R.resolve_upscale(None, None, {"render_scale": "1.25"}, hint, 1920, 1080, 60)["scale"],
                         1.25)
        # a filter this gamescope lacks falls back to auto
        up = R.resolve_upscale("sgsr", None, {}, None, 1920, 1080, 60, ("fsr", "nis", "linear"))
        self.assertEqual(up["filter"], "fsr")
        self.assertIn("not supported", up["why"])
        # sharpness: filter default, ini override, none for filters without it
        self.assertEqual(R.resolve_upscale("nis", None, {}, None, 1920, 1080, 60)["sharpness"],
                         R.UPSCALE_SHARPNESS["nis"])
        self.assertEqual(R.resolve_upscale("fsr", None, {"sharpness": "5"}, None, 1920, 1080, 60)["sharpness"], 5)
        self.assertIsNone(R.resolve_upscale("linear", None, {"sharpness": "5"}, None, 1920, 1080, 60)["sharpness"])

    def test_parse_lead_us(self):
        self.assertIsNone(R.parse_lead_us(None))
        self.assertIsNone(R.parse_lead_us(""))
        self.assertEqual(R.parse_lead_us("6000"), 6000)
        self.assertEqual(R.parse_lead_us("3000 ; comment"), 3000)
        self.assertEqual(R.parse_lead_us("-5"), 0)
        self.assertEqual(R.normalize_run_argv(["run", "--frame-lead-us", "0", "--", "g"]),
                         ["run", "--frame-lead-us", "0", "--", "g"])

    def test_fps_low_latency(self):
        _, env = R.build_run(["g"], width=1, height=1, refresh=60, fps=120,
                             low_latency="nv_sleep", inherited_env={})
        self.assertEqual(env["REFRAKT_FPS_LIMIT"], "120")
        self.assertEqual(env["REFRAKT_LOW_LATENCY"], "nv_sleep")

    def test_no_gamescope(self):
        argv, env = R.build_run(["g"], width=0, height=0, refresh=0,
                                no_gamescope=True, inherited_env={})
        self.assertNotIn("gamescope", argv)
        self.assertEqual(env["REFRAKT_MODE"], "injector")

    def test_gs_hook_wayland(self):
        argv, env = R.build_run(["game"], width=1, height=1, refresh=60, inherited_env={},
                                gamescope_bin="/opt/gs", gs_hook="/x/librefrakt_gamescope.so",
                                layer_dir="/dev-layer")
        self.assertEqual(argv[:3], ["/opt/gs", "--backend", "wayland"])
        self.assertEqual(env["REFRAKT_GS_HOOK"], "/x/librefrakt_gamescope.so")
        for k in ("REFRAKT", "REFRAKT_MODE", "VK_ADD_IMPLICIT_LAYER_PATH"):
            self.assertNotIn(k, env)  # no layer in gamescope with the hook
        child = argv[argv.index("--") + 1:]
        self.assertIn("REFRAKT_GS_HOOK", child[:child.index("game")])  # env -u for the game
        self.assertIn("REFRAKT", child[:child.index("game")])

    def test_always_fullscreen(self):
        argv, _ = R.build_run(["g"], width=1, height=1, refresh=60, inherited_env={})
        self.assertIn("-f", argv[:argv.index("--")])
        argv, _ = R.build_run(["g"], width=1, height=1, refresh=60, inherited_env={},
                              gs_hook="/x/h.so")
        self.assertIn("-f", argv[:argv.index("--")])
        self.assertNotIn("--force-composition", argv)  # the hook decides per frame
        with self.assertRaises(TypeError):
            R.build_run(["g"], width=1, height=1, refresh=60, windowed=True)

    def test_lead_scaled_to_refresh(self):
        self.assertEqual(R.nested_lead_us(6000, 60), 6000)
        self.assertEqual(R.nested_lead_us(6000, 144), 2500)
        self.assertEqual(R.nested_lead_us(3000, 144), 2500)
        self.assertEqual(R.nested_lead_us(0, 60), 0)
        _, env = R.build_run(["g"], width=1, height=1, refresh=120, inherited_env={},
                             vblank_lead_us=6000)
        self.assertEqual(env[R.GS_LEAD_VAR], "3000")

    def test_game_env_forced(self):
        argv, _ = R.build_run(["g"], width=1, height=1, refresh=60, inherited_env={})
        child = argv[argv.index("--") + 1:]
        for k, v in R.GAME_ENV.items():
            self.assertIn(f"{k}={v}", child)
        _, env = R.build_inject(["g"])
        for k, v in R.GAME_ENV.items():
            self.assertEqual(env[k], v)
        self.assertEqual(R.GAME_ENV["PROTON_ENABLE_NVAPI"], "1")
        for k, v in R.DLSS_ENV.items():
            if k != "DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE":
                self.assertIn(f"{k}={v}", child)
        self.assertIn("DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE=60", child)

    def test_smooth_motion_cap(self):
        self.assertEqual(R.smooth_motion_cap(60), 30)
        self.assertEqual(R.smooth_motion_cap(None), None)
        # injector: the layer caps the game at refresh / 2
        _, env = R.build_run(["g"], width=0, height=0, refresh=0, no_gamescope=True,
                             display_refresh=144, smooth_motion=True, inherited_env={})
        self.assertEqual(env[R.FPS_OVERRIDE_VAR], "72")
        # an explicit fps wins
        _, env = R.build_run(["g"], width=0, height=0, refresh=0, no_gamescope=True,
                             display_refresh=144, smooth_motion=True, fps=50, inherited_env={})
        self.assertEqual(env[R.FPS_OVERRIDE_VAR], "50")
        # post: DXVK / vkd3d-proton cap the game, gamescope is not capped
        argv, env = R.build_run(["g"], width=1, height=1, refresh=60, smooth_motion=True,
                                inherited_env={})
        child = argv[argv.index("--") + 1:]
        self.assertIn("DXVK_FRAME_RATE=30", child)
        self.assertIn("VKD3D_FRAME_RATE=30", child)
        self.assertNotIn(R.FPS_OVERRIDE_VAR, env)
        _, env = R.build_inject(["g"], smooth_motion=True, display_refresh=60)
        self.assertEqual(env[R.FPS_OVERRIDE_VAR], "30")
        _, env = R.build_inject(["g"], display_refresh=60)
        self.assertNotIn(R.FPS_OVERRIDE_VAR, env)
        self.assertEqual(env["DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE"], "60")

    def test_dlss_override_hint(self):
        from unittest import mock
        with mock.patch.object(R, "game_hints", return_value={"steam_1": {"no_dlss_override": True}}):
            self.assertNotIn(next(iter(R.DLSS_ENV)), R.game_env("steam_1"))
            self.assertIn(next(iter(R.DLSS_ENV)), R.game_env("steam_2"))
            self.assertEqual(R.game_env("steam_1")["PROTON_ENABLE_NGX_UPDATER"], "1")
        self.assertIsInstance(R.game_hints(), dict)
        # the effect-hints schema: games keyed by Steam AppID (+ exe names)
        db = {"games": {"10": {"exe": ["foo"], "no_dlss_override": True}, "20": {}}}
        with mock.patch.object(R._games_module(), "load_hints", return_value=db):
            h = R.game_hints()
            self.assertTrue(h["steam_10"]["no_dlss_override"])
            self.assertIs(h["foo"], h["steam_10"])
            self.assertNotIn(next(iter(R.DLSS_ENV)), R.game_env("steam_10"))
            self.assertIn(next(iter(R.DLSS_ENV)), R.game_env("steam_20"))

    def test_gs_hook_user_backend(self):
        # user forces sdl: back to the layer
        argv, env = R.build_run(["g"], width=1, height=1, refresh=60, inherited_env={},
                                gs_hook="/x/h.so", gamescope_args=["--backend", "sdl"])
        self.assertEqual(env["REFRAKT"], "1")
        self.assertNotIn("REFRAKT_GS_HOOK", env)
        self.assertEqual(argv[:argv.index("--")].count("--backend"), 1)
        # user picks drm: hook stays
        argv, env = R.build_run(["g"], width=1, height=1, refresh=60, inherited_env={},
                                gs_hook="/x/h.so", gamescope_args=["--backend=drm"])
        self.assertEqual(env["REFRAKT_GS_HOOK"], "/x/h.so")
        self.assertNotIn("--backend", argv[:argv.index("--")])
        self.assertEqual(R.gamescope_backend(["--backend", "sdl", "--backend=wayland"]), "wayland")

    def test_gamescope_has_hook(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gs"
            p.write_bytes(b"\x7fELF...refrakt_gs_process\0...")
            p.chmod(0o755)
            self.assertTrue(R.gamescope_has_hook(str(p)))
            p.write_bytes(b"\x7fELF...stock")
            self.assertFalse(R.gamescope_has_hook(str(p)))
            self.assertFalse(R.gamescope_has_hook(str(Path(d) / "missing")))

    def test_dash_g_values(self):
        n = R.normalize_run_argv
        self.assertEqual(n(["run", "-g", "--force-grab-cursor", "--", "game", "-g", "x"]),
                         ["run", "--gamescope-arg=--force-grab-cursor", "--", "game", "-g", "x"])
        self.assertEqual(n(["run", "-g=--force-grab-cursor", "--fps", "60", "game", "-g", "x"]),
                         ["run", "--gamescope-arg=--force-grab-cursor", "--fps", "60", "game", "-g", "x"])
        self.assertEqual(n(["run", "--gamescope-arg", "-e --mangoapp", "-g-S", "--", "g"]),
                         ["run", "--gamescope-arg=-e --mangoapp", "--gamescope-arg=-S", "--", "g"])
        self.assertEqual(n(["status", "-g"]), ["status", "-g"])
        a = R.make_parser().parse_args(n(["run", "-g", "--force-grab-cursor", "-g", "-e", "--", "vkcube"]))
        self.assertEqual(a.gamescope_arg, ["--force-grab-cursor", "-e"])
        self.assertEqual(a.cmd, ["--", "vkcube"])

    def test_no_inject_sober(self):
        _, env = R.build_run(["flatpak", "run", "org.vinegarhq.Sober"], width=0, height=0,
                             refresh=0, no_gamescope=True, inherited_env={})
        self.assertEqual(env, {})


class Inject(unittest.TestCase):
    def test_env(self):
        argv, env = R.build_inject(["game", "-x"], smooth_motion=True, record="/tmp/rec", record_every=5)
        self.assertEqual(argv, ["game", "-x"])
        self.assertEqual(env["REFRAKT"], "1")
        self.assertEqual(env["REFRAKT_MODE"], "injector")
        self.assertEqual(env["NVPRESENT_ENABLE_SMOOTH_MOTION"], "1")
        self.assertEqual(env["REFRAKT_RECORD"], "/tmp/rec")
        self.assertEqual(env["REFRAKT_RECORD_EVERY"], "5")
        self.assertNotIn("gamescope", argv)

    def test_flatpak_env(self):
        argv, _ = R.build_inject(["flatpak", "run", "org.example.Game"])
        self.assertIn("--env=REFRAKT_MODE=injector", argv)

    def test_blockcheck(self):
        class P:
            def __init__(self, rc, out=""):
                self.returncode, self.stdout, self.stderr = rc, out, ""
        calls = []
        why = R.inject_blocked(["g"], exe="/x/refrakt-blockcheck",
                               runner=lambda a, **k: calls.append(a) or P(0, "refrakt-blockcheck v1 ALLOWED\n"))
        self.assertIsNone(why)
        self.assertEqual(calls[0], ["/x/refrakt-blockcheck", "--", "g"])
        why = R.inject_blocked(["g"], exe="/x/b",
                               runner=lambda a, **k: P(10, "refrakt-blockcheck v1 BLOCKED EasyAntiCheat found\n"))
        self.assertIn("EasyAntiCheat", why)
        # unexpected output / exit code fails closed
        self.assertIsNotNone(R.inject_blocked(["g"], exe="/x/b", runner=lambda a, **k: P(0, "")))
        self.assertIsNotNone(R.inject_blocked(["flatpak", "run", "org.vinegarhq.Sober"], exe="/x/b",
                                              runner=lambda a, **k: P(0, "refrakt-blockcheck v1 ALLOWED\n")))


class Order(unittest.TestCase):
    E = {
        "taa": {"stage": "Temporal"},
        "sharpen": {"stage": "FinalLook", "after": ["taa"]},
        "vignette": {"stage": "FinalLook", "after": ["sharpen"]},
        "ao": {"stage": "Scene"},
        "split_view": {"stage": "FinalLook"},
        "a": {"stage": "Scene", "after": ["b"]},
        "b": {"stage": "Scene", "after": ["a"]},
    }

    def test_auto(self):
        o, w = R.auto_order(["split_view", "vignette", "sharpen", "taa", "ao"], self.E)
        self.assertEqual(o, ["ao", "taa", "sharpen", "vignette", "split_view"])
        self.assertEqual(w, [])

    def test_cycle_and_unknown(self):
        o, w = R.auto_order(["b", "a", "zzz"], self.E)
        self.assertEqual(o[:2], ["b", "a"])
        self.assertTrue(any("cycle" in x for x in w))
        self.assertTrue(any("zzz" in x for x in w))


class Status(unittest.TestCase):
    def test_format(self):
        s = R.format_status({"fps": 60.0, "present_interval_ms": {"p50": 16.6, "p99": 17.1},
                             "gpu_ms_total": 0.31, "chain": ["sharpen"],
                             "effects": {"sharpen": 0.2}, "warnings": ["w1"]})
        self.assertIn("60.0", s)
        self.assertIn("sharpen", s)
        self.assertIn("warning: w1", s)
        R.format_status({})  # tolerates missing fields

    def test_sources_inject(self):
        s = R.format_status({"mode": "injector", "depth_source": "engine", "motion_source": "engine",
                             "warnings": ["fog_depth: skipped, needs depth (AI depth off)", "w2"]})
        self.assertIn("Inject", s)
        self.assertIn("depth          engine", s)
        self.assertIn("motion         engine", s)
        self.assertNotIn("AI depth off", s)  # engine depth runs: never blamed on the AI switch
        self.assertIn("warning: w2", s)
        s = R.format_status({"mode": "injector", "depth_source": "model", "motion_source": "nvof"})
        self.assertIn("fallback", s)
        self.assertIn("no engine motion", s)

    def test_sources_overlay(self):
        s = R.format_status({"mode": "gamescope", "depth_source": "model", "motion_source": "compute",
                             "warnings": ["fog_depth: skipped, needs depth (AI depth off)"]})
        self.assertIn("Overlay", s)
        self.assertIn("depth          AI model", s)
        self.assertNotIn("fallback", s)
        self.assertIn("AI depth off", s)  # in Overlay mode the switch is the reason


class InstallRoundtrip(unittest.TestCase):
    def test_install_uninstall(self):
        with tempfile.TemporaryDirectory() as d:
            old = dict(os.environ)
            try:
                os.environ.update(HOME=d, XDG_DATA_HOME=f"{d}/share",
                                  XDG_CONFIG_HOME=f"{d}/cfg", PATH="/usr/bin:/bin")
                os.environ.pop("REFRAKT_CONFIG", None)
                os.environ.pop("REFRAKT_BUILD_DIR", None)
                b = Path(d) / "build/layer"
                b.mkdir(parents=True)
                (b / "libVkLayer_refrakt.so").write_bytes(b"\x7fELF")
                rc = R.main(["install", "--build-dir", str(b.parent), "--no-shortcut", "--no-shaders"])
                self.assertEqual(rc, 0)
                man = Path(d) / "share/vulkan/implicit_layer.d/refrakt.json"
                self.assertTrue(man.exists())
                self.assertIn(str(Path(d) / ".local/lib/refrakt/libVkLayer_refrakt.so"),
                              man.read_text())
                self.assertTrue((Path(d) / ".local/bin/refrakt").exists())
                self.assertTrue((Path(d) / "cfg/refrakt/refrakt.ini").exists())
                # soft-fork module + patches; the installed module finds the patches
                mod = Path(d) / ".local/lib/refrakt/python/refrakt_gamescope.py"
                self.assertTrue(mod.exists())
                import importlib.util
                spec = importlib.util.spec_from_file_location("gs_installed", mod)
                gsm = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(gsm)
                self.assertTrue(gsm.patches())
                self.assertTrue(all(str(p).startswith(f"{d}/share/refrakt/patches/gamescope/") for p in gsm.patches()))
                (Path(d) / ".local/bin/unrelated").write_text("x")
                R.main(["uninstall"])
                left = sorted(str(p.relative_to(d)) for p in Path(d).rglob("*") if p.is_file())
                self.assertEqual(left, [".local/bin/unrelated", "build/layer/libVkLayer_refrakt.so"])
            finally:
                os.environ.clear()
                os.environ.update(old)


class Profile(unittest.TestCase):
    def test_ids(self):
        f = lambda c, e=None: R.profile_id_for_command(c, e or {})
        self.assertEqual(f(["vkcube"]), "vkcube")
        self.assertEqual(f(["/usr/bin/Game", "-x"]), "game")
        self.assertEqual(f(["foo"], {"SteamAppId": "730"}), "steam_730")
        self.assertEqual(f(["steam", "steam://rungameid/570"]), "steam_570")
        self.assertEqual(f(["flatpak", "run", "--branch=x", "com.Example.Game"]), "com.example.game")
        self.assertEqual(f(["env", "DXVK_HUD=1", "wine", "C:\\Games\\Foo.exe"]), "foo")
        self.assertEqual(f(["gamemoderun", "mangohud", "./bin/thing"]), "thing")

    def test_env_passed_to_gamescope_only(self):
        argv, env = R.build_run(["vkcube"], width=1, height=1, refresh=60, inherited_env={})
        self.assertEqual(env["REFRAKT_PROFILE"], "vkcube")
        i = argv.index("--")
        self.assertIn("REFRAKT_PROFILE", argv[i:])  # stripped via env -u
        argv, env = R.build_run(["vkcube"], width=1, height=1, refresh=60, inherited_env={},
                                profile="custom")
        self.assertEqual(env["REFRAKT_PROFILE"], "custom")


FAKE_GAMESCOPE = """#!/usr/bin/env python3
# stands in for gamescope: layers loaded into this process setenv() things, then
# gamescope sets its own vars and spawns everything after `--`
import os, sys
if os.environ.get("REFRAKT") == "1":
    os.environ.setdefault("__NGX_CONF_FILE", "/run/user/x/refrakt/nvidia-ngx-conf.json")
os.environ.setdefault("DLSSNR_LAYER_OBJECT", "/home/x/.local/share/dlss5all/layer/x.so")
os.environ["DISPLAY"] = ":42"
os.environ["GAMESCOPE_WAYLAND_DISPLAY"] = "gamescope-0"
a = sys.argv[sys.argv.index("--") + 1:]
os.execvp(a[0], a)
"""

# stands in for `flatpak run [--env=K=V] [--unset-env=K] <app> ...`: applies the
# options like flatpak does to the (forwarded) host env and prints the result
FAKE_FLATPAK = """#!/usr/bin/env python3
import os, sys
args = sys.argv[sys.argv.index("run") + 1:]
env = dict(os.environ)
while args and args[0].startswith("-"):
    o = args.pop(0)
    if o.startswith("--env="):
        k, v = o[6:].split("=", 1); env[k] = v
    elif o.startswith("--unset-env="):
        env.pop(o[12:], None)
env["FLATPAK_ID"] = args[0]
for k, v in sorted(env.items()):
    print(f"{k}={v}")
"""


class ChildEnv(unittest.TestCase):
    """Regression (Sober crash report 2026-12-09): what the game spawned by
    `refrakt run` gets — run the real argv with fake gamescope/flatpak."""

    def run_child(self, cmd, inherited, **kw):
        with tempfile.TemporaryDirectory() as d:
            for name, src in (("gamescope", FAKE_GAMESCOPE), ("flatpak", FAKE_FLATPAK)):
                p = Path(d) / name
                p.write_text(src)
                p.chmod(0o755)
            cmd = [str(Path(d) / "flatpak") if c == "flatpak" else c for c in cmd]
            argv, env_add = R.build_run(cmd, width=1920, height=1080, refresh=60,
                                        inherited_env=inherited,
                                        gamescope_bin=str(Path(d) / "gamescope"), **kw)
            env = {**inherited, **env_add, "PATH": os.environ.get("PATH", "/usr/bin")}
            out = __import__("subprocess").run(argv, env=env, capture_output=True,
                                               text=True, check=True).stdout
        return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)

    BASE = {"HOME": "/home/u", "XDG_RUNTIME_DIR": "/run/user/1", "LANG": "C.UTF-8",
            "WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0", "FOO": "bar",
            "REFRAKT_CONFIG": "/tmp/r.ini"}

    def check(self, child, user_ngx=None):
        for k in ("REFRAKT", "REFRAKT_MODE", "REFRAKT_PROFILE", "REFRAKT_CONFIG",
                  "VK_ADD_IMPLICIT_LAYER_PATH", "VK_LOADER_LAYERS_ENABLE",
                  "DLSSNR_LAYER_OBJECT"):
            self.assertNotIn(k, child, k)
        self.assertEqual(child.get("__NGX_CONF_FILE"), user_ngx)
        self.assertEqual(child["FOO"], "bar")           # user env intact
        self.assertEqual(child["HOME"], "/home/u")
        self.assertEqual(child["DISPLAY"], ":42")       # gamescope's own vars intact
        self.assertEqual(child["GAMESCOPE_WAYLAND_DISPLAY"], "gamescope-0")

    def test_flatpak_sober(self):
        child = self.run_child(["flatpak", "run", "org.vinegarhq.Sober"], dict(self.BASE),
                               layer_dir="/tmp/devlayer")
        self.check(child)
        self.assertEqual(child["FLATPAK_ID"], "org.vinegarhq.Sober")

    def test_native_with_smooth_motion(self):
        child = self.run_child(["env"], dict(self.BASE), smooth_motion=True)
        self.check(child)
        self.assertEqual(child["NVPRESENT_ENABLE_SMOOTH_MOTION"], "1")

    def test_users_own_ngx_conf_kept(self):
        child = self.run_child(["env"], {**self.BASE, "__NGX_CONF_FILE": "/my/ngx.json"})
        self.check(child, user_ngx="/my/ngx.json")


class SingleInstance(unittest.TestCase):
    def test_app_id_and_ps(self):
        self.assertEqual(R.flatpak_app_id(["flatpak", "run", "--branch=x", "org.A.B", "-x"]),
                         "org.A.B")
        self.assertIsNone(R.flatpak_app_id(["game"]))
        self.assertEqual(R.parse_flatpak_ps("Application\norg.vinegarhq.Sober\n\norg.x.Y\n"),
                         ["org.vinegarhq.Sober", "org.x.Y"])

    def test_wait(self):
        t = [0.0]
        states = iter([True, True, False])
        ok = R.wait_single_instance("a", timeout=5, running=lambda a: next(states),
                                    sleep=lambda s: t.__setitem__(0, t[0] + s),
                                    clock=lambda: t[0])
        self.assertTrue(ok)
        t[0] = 0.0
        ok = R.wait_single_instance("a", timeout=2, running=lambda a: True,
                                    sleep=lambda s: t.__setitem__(0, t[0] + s),
                                    clock=lambda: t[0])
        self.assertFalse(ok)


class GlBackend(unittest.TestCase):
    """OpenGL games in injector mode through Mesa Zink (docs/zink.md)."""
    OK = (True, "zink Vulkan 1.4(NVIDIA)")

    def test_choose(self):
        c = R.choose_gl_backend
        self.assertEqual(c(None, api="opengl", bits=64, verified=True, check=self.OK)[0], "zink")
        self.assertEqual(c("auto", api="opengl", bits=64, verified=False, check=self.OK)[0], "native")
        self.assertIn("gl-backend zink", c("auto", api="opengl", bits=64, verified=False, check=None)[1])
        self.assertEqual(c("zink", api="unknown", bits=64, verified=False, check=self.OK)[0], "zink")
        self.assertEqual(c("native", api="opengl", bits=64, verified=True, check=self.OK)[0], "native")
        # clean fallbacks: Zink broken / missing, 32-bit game (the layer is 64-bit only)
        g, why = c("zink", api="opengl", bits=64, verified=False, check=(False, "Mesa fell back to llvmpipe"))
        self.assertEqual(g, "native")
        self.assertIn("llvmpipe", why)
        g, why = c("zink", api="opengl", bits=32, verified=True, check=self.OK)
        self.assertEqual(g, "native")
        self.assertIn("32-bit", why)
        self.assertEqual(c("bogus", api="vulkan", bits=64, verified=False, check=None)[0], "native")
        # auto + idle layer (empty chain): native GL, Zink costs fps; an explicit zink keeps Zink
        g, why = c("auto", api="opengl", bits=64, verified=True, check=self.OK, idle="no effects in the chain")
        self.assertEqual(g, "native")
        self.assertIn("no effects", why)
        self.assertEqual(c("zink", api="opengl", bits=64, verified=True, check=self.OK, idle="x")[0], "zink")

    def test_env(self):
        e = R.zink_env()
        self.assertEqual(e["__GLX_VENDOR_LIBRARY_NAME"], "mesa")
        self.assertEqual(e["MESA_LOADER_DRIVER_OVERRIDE"], "zink")
        if "__EGL_VENDOR_LIBRARY_FILENAMES" in e:  # Mesa's vendor first, the others after it
            self.assertIn("mesa", e["__EGL_VENDOR_LIBRARY_FILENAMES"].split(":")[0])

    def test_mesa_dir(self):
        """[zink] mesa_dir / REFRAKT_ZINK_MESA: a newer Mesa for Zink games, fail-open."""
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d) / "usr/lib"
            (lib / "dri").mkdir(parents=True)
            old = os.environ.get(R.ZINK_MESA_VAR)
            os.environ[R.ZINK_MESA_VAR] = str(lib)
            try:
                self.assertIsNone(R.zink_mesa_dir(check=lambda **k: (True, "zink")))  # incomplete
                for f in ("libGLX_mesa.so.0", "libEGL_mesa.so.0", "dri/zink_dri.so"):
                    (lib / f).write_bytes(b"")
                self.assertEqual(R.zink_mesa_dir(check=lambda **k: (True, "zink")), str(lib))
                self.assertIsNone(R.zink_mesa_dir(check=lambda **k: (False, "llvmpipe")))  # Zink broken
                os.environ[R.ZINK_MESA_VAR] = ""
                self.assertIsNone(R.zink_mesa_dir(check=lambda **k: (True, "zink")))
            finally:
                if old is None:
                    os.environ.pop(R.ZINK_MESA_VAR, None)
                else:
                    os.environ[R.ZINK_MESA_VAR] = old
            e = R.zink_env(str(lib))
            self.assertEqual(e["LD_LIBRARY_PATH"].split(":")[0], str(lib))
            self.assertEqual(e["LIBGL_DRIVERS_PATH"], str(lib / "dri"))
            self.assertNotIn("LD_LIBRARY_PATH", R.zink_env())

    def test_build_inject(self):
        _, env = R.build_inject(["glxgears"], gl_backend="zink")
        self.assertEqual(env["MESA_LOADER_DRIVER_OVERRIDE"], "zink")
        self.assertEqual(env["REFRAKT_MODE"], "injector")
        _, env = R.build_inject(["glxgears"])
        self.assertNotIn("MESA_LOADER_DRIVER_OVERRIDE", env)
        argv, env = R.build_inject(["flatpak", "run", "org.example.Gl"], gl_backend="zink")
        self.assertIn("--env=MESA_LOADER_DRIVER_OVERRIDE=zink", argv)
        _, env = R.build_run(["glxgears"], width=0, height=0, refresh=0, no_gamescope=True,
                             gl_backend="zink")
        self.assertEqual(env["__GLX_VENDOR_LIBRARY_NAME"], "mesa")

    def test_resolve(self):
        with tempfile.TemporaryDirectory() as d:
            g64 = Path(d) / "game64"
            g64.write_bytes(b"\x7fELF\x02" + b"\0" * 64 + b"libGL.so.1\0")
            g32 = Path(d) / "game32"
            g32.write_bytes(b"\x7fELF\x01" + b"\0" * 64 + b"libGL.so.1\0")
            self.assertEqual(R.elf_bits(str(g64)), 64)
            self.assertEqual(R.elf_bits(str(g32)), 32)
            self.assertIsNone(R.elf_bits(str(Path(d) / "missing")))
            self.assertEqual(R.game_binary(["env", "A=1", str(g64), "-w"]), str(g64))
            cfg = Path(d) / "refrakt.ini"
            cfg.write_text("[general]\nenabled = true\nchain = sharpen\n")
            old = os.environ.pop(R.GL_BACKEND_VAR, None)
            old_cfg = os.environ.get("REFRAKT_CONFIG")
            os.environ["REFRAKT_CONFIG"] = str(cfg)
            calls = []
            ck = lambda: calls.append(1) or self.OK  # noqa: E731
            try:
                self.assertEqual(R.resolve_gl_backend([str(g64)], "zink", "x", checker=ck)[0], "zink")
                self.assertEqual(R.resolve_gl_backend([str(g32)], "zink", "x", checker=ck)[0], "native")
                self.assertEqual(R.resolve_gl_backend(["java", "-jar", "mc.jar"], None, "java",
                                                      checker=ck)[0], "zink")
                # empty chain: auto runs native GL (no check), unless the layer is needed
                cfg.write_text("[general]\nenabled = true\nchain =\n")
                self.assertEqual(R.layer_idle_reason("java"), "no effects in the chain")
                self.assertEqual(R.resolve_gl_backend(["java"], None, "java", checker=ck)[0], "native")
                self.assertEqual(R.resolve_gl_backend(["java"], None, "java", checker=ck,
                                                      layer_needed=True)[0], "zink")
                # a per-game profile chain wins over refrakt.ini's
                (Path(d) / "profiles").mkdir()
                (Path(d) / "profiles" / "java.ini").write_text("[general]\nchain = vignette\n")
                self.assertIsNone(R.layer_idle_reason("java"))
                cfg.write_text("[general]\nenabled = false\nchain = sharpen\n")
                self.assertEqual(R.layer_idle_reason(None), "refrakt is disabled")
                os.environ[R.GL_BACKEND_VAR] = "native"
                self.assertEqual(R.resolve_gl_backend(["java"], None, "java", checker=ck)[0], "native")
            finally:
                os.environ.pop(R.GL_BACKEND_VAR, None)
                if old is not None:
                    os.environ[R.GL_BACKEND_VAR] = old
                if old_cfg is None:
                    os.environ.pop("REFRAKT_CONFIG", None)
                else:
                    os.environ["REFRAKT_CONFIG"] = old_cfg
            self.assertEqual(len(calls), 3)  # no check for 32-bit, native or an idle layer

    def test_check_detects_llvmpipe(self):
        class P:
            def __init__(self, out):
                self.stdout, self.stderr, self.returncode = out, "", 0
        if R.zink_driver(64) is None:
            self.skipTest("Mesa without Zink")
        ok, why = R.zink_check(runner=lambda *a, **k: P("RENDERER llvmpipe (LLVM)\n"), use_cache=False)
        self.assertFalse(ok)
        self.assertIn("llvmpipe", why)
        ok, why = R.zink_check(runner=lambda *a, **k: P("RENDERER zink Vulkan 1.4(X)\n"), use_cache=False)
        self.assertTrue(ok)


class GpuCapabilities(unittest.TestCase):
    """AI depth / NVIDIA-only features by machine (mocked: NVIDIA, AMD, none)."""

    def setUp(self):
        self.old = os.environ.pop("REFRAKT_GPU_VENDOR", None)
        self.oldp = os.environ.pop("REFRAKT_PROVIDERS_JSON", None)
        self.oldr = os.environ.get("REFRAKT_REFRAKTD")
        os.environ["REFRAKT_REFRAKTD"] = "/nonexistent/refraktd"  # never run the real one here

    def tearDown(self):
        os.environ.pop("REFRAKT_GPU_VENDOR", None)
        os.environ.pop("REFRAKT_PROVIDERS_JSON", None)
        if self.old is not None:
            os.environ["REFRAKT_GPU_VENDOR"] = self.old
        if self.oldp is not None:
            os.environ["REFRAKT_PROVIDERS_JSON"] = self.oldp
        if self.oldr is None:
            os.environ.pop("REFRAKT_REFRAKTD", None)
        else:
            os.environ["REFRAKT_REFRAKTD"] = self.oldr

    @staticmethod
    def providers(path: str | None, vendor: str = "amd", ms: float | None = None) -> dict:
        """A `refraktd --providers` answer: Vulkan on `path` (None = no Vulkan device)."""
        vk = {"name": "vulkan", "available": path is not None, "detail": "Mock GPU"}
        if path:
            vk.update(path=path, coopmat=path == "vulkan-coopmat", vendor=vendor, device="Mock GPU")
            if ms is not None:
                vk["ms"] = ms
        return {"providers": [{"name": "tensorrt", "available": False, "detail": "libonnxruntime not found"},
                              {"name": "cuda", "available": False, "detail": "libonnxruntime not found"},
                              vk, {"name": "cpu", "available": False, "detail": "libonnxruntime not found"}],
                "auto": "vulkan" if path else "none"}

    def test_mock_vendors(self):
        nv = R.gpu_capabilities(vendor="nvidia")
        self.assertTrue(nv["ai_depth"] and nv["nvidia"])
        amd = R.gpu_capabilities(vendor="amd")
        self.assertFalse(amd["ai_depth"] or amd["nvidia"])
        self.assertEqual(amd["vendor"], "amd")
        self.assertIn("Vulkan 1.3", amd["ai_depth_reason"])
        none = R.gpu_capabilities(vendor="none")
        self.assertEqual((none["vendor"], none["ai_depth"], none["nvidia"]), ("none", False, False))
        os.environ["REFRAKT_GPU_VENDOR"] = "intel"
        self.assertEqual(R.gpu_capabilities()["vendor"], "intel")

    def test_real_inputs(self):
        c = R.gpu_capabilities(vendors=["nvidia"], driver="580.1", ort=["cuda"], daemon="")
        self.assertTrue(c["ai_depth"])
        c = R.gpu_capabilities(vendors=["nvidia"], driver="580.1", ort=[], daemon="")
        self.assertFalse(c["ai_depth"])
        self.assertTrue(c["nvidia"])  # DLSS etc. still fine
        self.assertIn("ONNX Runtime", c["ai_depth_reason"])
        c = R.gpu_capabilities(vendors=["nvidia"], driver="", ort=["cuda"], daemon="")
        self.assertFalse(c["ai_depth"] or c["nvidia"])
        # hybrid laptop: the NVIDIA dGPU counts
        c = R.gpu_capabilities(vendors=["intel", "nvidia"], driver="580.1", ort=["cuda"], daemon="")
        self.assertEqual(c["vendor"], "nvidia")
        # refraktd reporting a GPU provider wins (a future Vulkan backend on AMD), CPU never does
        c = R.gpu_capabilities(vendors=["amd"], driver="", ort=[], daemon="vulkan")
        self.assertTrue(c["ai_depth"])
        self.assertFalse(c["nvidia"])
        c = R.gpu_capabilities(vendors=["amd"], driver="", ort=[], daemon="cpu")
        self.assertFalse(c["ai_depth"])

    def test_vulkan_providers(self):
        # AMD / Intel with cooperative matrix: AI depth via Vulkan, experimental
        for v in ("amd", "intel"):
            c = R.gpu_capabilities(vendor=v, providers=self.providers("vulkan-coopmat", v))
            self.assertTrue(c["ai_depth"])
            self.assertFalse(c["ai_depth_slow"] or c["nvidia"])
            self.assertTrue(c["ai_depth_experimental"])
            self.assertEqual(c["ai_depth_reason"], R.AI_DEPTH_VULKAN_EXPERIMENTAL)
            self.assertEqual(c["ai_depth_provider"], "vulkan-coopmat")
        # FMA only: available (slow), off by default, with the measured ms (or the estimate)
        c = R.gpu_capabilities(vendor="amd", providers=self.providers("vulkan-fma", ms=21.7))
        self.assertFalse(c["ai_depth"])
        self.assertTrue(c["ai_depth_slow"])
        self.assertEqual(c["ai_depth_ms"], 21.7)
        self.assertIn("available (slow)", c["ai_depth_reason"])
        self.assertIn("~22 ms per frame", c["ai_depth_reason"])
        self.assertIn("available (slow, off)", "\n".join(R.gpu_lines(c)))
        c = R.gpu_capabilities(vendor="amd", providers=self.providers("vulkan-fma"))
        self.assertIn("slower than with cooperative matrix", c["ai_depth_reason"])
        # no Vulkan device: unavailable
        c = R.gpu_capabilities(vendor="amd", providers=self.providers(None))
        self.assertFalse(c["ai_depth"] or c["ai_depth_slow"])
        # refraktd already running on the FMA path (the user enabled it): on, but slow
        c = R.gpu_capabilities(vendors=["amd"], driver="", ort=[], daemon="vulkan-fma", providers={})
        self.assertTrue(c["ai_depth"] and c["ai_depth_slow"])
        c = R.gpu_capabilities(vendors=["amd"], driver="", ort=[], daemon="vulkan-coopmat", providers={})
        self.assertTrue(c["ai_depth"] and c["ai_depth_experimental"])
        self.assertIn("experimental on AMD/Intel", c["ai_depth_reason"])
        # NVIDIA without ONNX Runtime but with Vulkan cooperative matrix: Vulkan, not experimental
        c = R.gpu_capabilities(vendors=["nvidia"], driver="620.85", ort=[], daemon="",
                               providers=self.providers("vulkan-coopmat", "nvidia"))
        self.assertTrue(c["ai_depth"] and c["nvidia"])
        self.assertFalse(c["ai_depth_experimental"])
        # the env mock (panel / QA): $REFRAKT_GPU_VENDOR + $REFRAKT_PROVIDERS_JSON (text or file)
        os.environ["REFRAKT_GPU_VENDOR"] = "intel"
        os.environ["REFRAKT_PROVIDERS_JSON"] = json.dumps(self.providers("vulkan-coopmat", "intel"))
        self.assertTrue(R.gpu_capabilities()["ai_depth"])
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "providers.json"
            f.write_text(json.dumps(self.providers("vulkan-fma", "intel", 30.0)))
            os.environ["REFRAKT_PROVIDERS_JSON"] = str(f)
            c = R.gpu_capabilities()
            self.assertTrue(c["ai_depth_slow"] and not c["ai_depth"])
            self.assertEqual(c["ai_depth_ms"], 30.0)

    def test_depth_model_on_vulkan(self):
        import contextlib
        import io
        os.environ["REFRAKT_GPU_VENDOR"] = "amd"
        os.environ["REFRAKT_PROVIDERS_JSON"] = json.dumps(self.providers("vulkan-coopmat"))
        with tempfile.TemporaryDirectory() as t:
            old = {k: os.environ.get(k) for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME")}
            os.environ["XDG_DATA_HOME"] = str(Path(t) / "data")
            os.environ["XDG_CONFIG_HOME"] = str(Path(t) / "config")
            try:
                models = Path(t) / "data/refrakt/models"
                models.mkdir(parents=True)
                (models / R.DEPTH_MODELS["fast"][0]).write_text("")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(R.main(["depth-model", "fast", "--no-restart"]), 0)
                self.assertIn("refrakt-depth-fast.onnx", R._depth_dropin().read_text())
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(R.main(["depth-model", "--json"]), 0)
                d = json.loads(out.getvalue())
                self.assertTrue(d["available"])
                self.assertEqual(d["current"], "fast")
                # FMA only: the choice is still allowed (it never starts refraktd)
                os.environ["REFRAKT_PROVIDERS_JSON"] = json.dumps(self.providers("vulkan-fma"))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(R.main(["depth-model", "fast", "--no-restart"]), 0)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_pci_and_driver(self):
        with tempfile.TemporaryDirectory() as t:
            for name, cls, ven in (("0000:01:00.0", "0x030000", "0x1002"), ("0000:00:1f.3", "0x040300", "0x8086"),
                                   ("0000:02:00.0", "0x030200", "0x10de")):
                d = Path(t) / name
                d.mkdir()
                (d / "class").write_text(cls + "\n")
                (d / "vendor").write_text(ven + "\n")
            self.assertEqual(R.pci_display_vendors(Path(t)), ["amd", "nvidia"])
            v = Path(t) / "version"
            v.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build\n")
            self.assertEqual(R.nvidia_driver_version(v), "620.85.02")
            self.assertIsNone(R.nvidia_driver_version(Path(t) / "missing"))
            lib = Path(t) / "libonnxruntime.so.1.23"
            lib.write_text("")
            self.assertEqual(R.ort_gpu_providers(lib), [])
            (Path(t) / "libonnxruntime_providers_cuda.so").write_text("")
            self.assertEqual(R.ort_gpu_providers(lib), ["cuda"])

    def test_run_note_and_env(self):
        effects = {"ssao": {"name": "ssao", "needs": ["depth"]}, "sharpen": {"name": "sharpen", "needs": []}}
        amd, nv = R.gpu_capabilities(vendor="amd"), R.gpu_capabilities(vendor="nvidia")
        note = R.ai_depth_run_note(["sharpen", "ssao", "fx:qUINT/MXAO.fx:MXAO"], effects, amd, overlay=True)
        self.assertIn("AI depth unavailable", note)
        self.assertIn("ssao, fx:qUINT/MXAO.fx:MXAO are skipped", note)
        self.assertIn("Continuing without it", note)
        self.assertIsNone(R.ai_depth_run_note(["sharpen"], effects, amd, overlay=True))
        self.assertIsNone(R.ai_depth_run_note(["ssao"], effects, amd, overlay=False))  # Inject: engine depth
        self.assertIsNone(R.ai_depth_run_note(["ssao"], effects, nv, overlay=True))
        env = {}
        os.environ.pop(R.DEPTH_SOCKET_VAR, None)
        R.no_ai_depth_env(env, amd)
        self.assertEqual(env[R.DEPTH_SOCKET_VAR], R.NO_DEPTH_SOCKET)  # no CPU refraktd
        env = {}
        R.no_ai_depth_env(env, nv)
        self.assertEqual(env, {})

    def test_cli_gpu_json_and_depth_model(self):
        import contextlib
        import io
        os.environ["REFRAKT_GPU_VENDOR"] = "amd"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["gpu", "--json"]), 0)
        d = json.loads(out.getvalue())
        self.assertEqual((d["vendor"], d["ai_depth"], d["nvidia"]), ("amd", False, False))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(R.main(["depth-model", "fast", "--no-restart"]), 3)  # never (re)starts refraktd
        self.assertIn("unavailable", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(R.smooth_motion_allowed(True, d))
        self.assertTrue(R.smooth_motion_allowed(True, R.gpu_capabilities(vendor="nvidia")))


class InjectEnvTest(unittest.TestCase):
    def test_vkd3d_identifier_disabled_and_merged(self):
        self.assertEqual(R.inject_env({}), {"VKD3D_DISABLE_EXTENSIONS": "VK_EXT_shader_module_identifier"})
        merged = R.inject_env({"VKD3D_DISABLE_EXTENSIONS": "VK_KHR_foo"})["VKD3D_DISABLE_EXTENSIONS"]
        self.assertEqual(merged, "VK_KHR_foo,VK_EXT_shader_module_identifier")
        same = R.inject_env({"VKD3D_DISABLE_EXTENSIONS": "VK_EXT_shader_module_identifier"})
        self.assertEqual(same["VKD3D_DISABLE_EXTENSIONS"], "VK_EXT_shader_module_identifier")

    def test_build_inject_sets_it(self):
        _, env = R.build_inject(["/bin/true"])
        self.assertIn("VK_EXT_shader_module_identifier", env["VKD3D_DISABLE_EXTENSIONS"])


if __name__ == "__main__":
    unittest.main()

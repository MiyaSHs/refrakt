# SPDX-License-Identifier: MIT-0
"""Unit tests for cli/refrakt_fx.py (preset import, scanning, safe extract)."""
import importlib.util
import io
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _DIR / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


FX = _load("refrakt_fx", "refrakt_fx.py")
R = _load("refrakt_cli_fx", "refrakt.py")

PRESET = """﻿PreprocessorDefinitions=SMAA_PRESET=2,MACRO(x)=(x,1)
Techniques=SMAA@SMAA.fx,LumaSharpen@LumaSharpen.fx,Vibrance
TechniqueSorting=SMAA@SMAA.fx,LumaSharpen@LumaSharpen.fx,Vibrance@Vibrance.fx,Unused@Unused.fx

[LumaSharpen.fx]
sharp_strength=0.650000
pattern=1
offset_bias=1.0
Name=some text

[Vibrance.fx]
Vibrance=0.150000
VibranceRGBBalance=1.000000,0.500000,0.250000

[Unused.fx]
X=1

[SMAA.fx]
PreprocessorDefinitions=SMAA_USE_DEPTH=1
EdgeDetectionThreshold=0.100000
"""

INDEX = {
    "sweetfx/Shaders/LumaSharpen.fx": ["LumaSharpen"],
    "sweetfx/Shaders/SMAA.fx": ["SMAA"],
    "other/Shaders/SMAA.fx": ["SMAA"],
    "sweetfx/Shaders/Vibrance.fx": ["Vibrance"],
}


class Preset(unittest.TestCase):
    def test_parse(self):
        p = FX.parse_reshade_preset(PRESET)
        self.assertEqual(p["globals"]["Techniques"].split(",")[0], "SMAA@SMAA.fx")
        self.assertEqual(p["sections"]["LumaSharpen.fx"]["pattern"], "1")

    def test_list_split_keeps_parens(self):
        self.assertEqual(FX.split_preset_list("A=1,M(x)=(x,1), B"), ["A=1", "M(x)=(x,1)", "B"])

    def test_plan(self):
        plan = FX.preset_to_ini(FX.parse_reshade_preset(PRESET), INDEX)
        self.assertEqual(plan["chain"], ["fx:other/Shaders/SMAA.fx:SMAA",
                                         "fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen",
                                         "fx:sweetfx/Shaders/Vibrance.fx:Vibrance"])
        self.assertTrue(any("several matches" in w for w in plan["warnings"]))
        luma = plan["params"]["effect.fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen"]
        self.assertEqual(luma, {"sharp_strength": "0.65", "pattern": "1", "offset_bias": "1.0"})
        vib = plan["params"]["effect.fx:sweetfx/Shaders/Vibrance.fx:Vibrance"]
        self.assertEqual(vib["VibranceRGBBalance.y"], "0.5")
        self.assertNotIn("effect.fx:Unused.fx:Unused", plan["params"])
        # global defines stay global; [SMAA.fx] PreprocessorDefinitions are per file
        self.assertEqual(plan["defines"], "SMAA_PRESET=2, MACRO(x)=(x,1)")
        self.assertEqual(plan["file_defines"], {"other/Shaders/SMAA.fx": "SMAA_USE_DEPTH=1"})
        self.assertTrue(any("string value" in n for n in plan["notes"]))

    def test_apply(self):
        plan = FX.preset_to_ini(FX.parse_reshade_preset(PRESET), INDEX)
        out = FX.apply_plan(R.DEFAULT_CONFIG, plan, R.ini_set, R.ini_parse)
        d = R.ini_parse(out)
        self.assertEqual(d["general"]["order"], "manual")
        self.assertEqual(R.parse_list(d["general"]["chain"])[1], "fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen")
        self.assertEqual(d["fx"]["defines"], "SMAA_PRESET=2, MACRO(x)=(x,1)")
        self.assertEqual(d["fx"]["defines.other/Shaders/SMAA.fx"], "SMAA_USE_DEPTH=1")
        self.assertEqual(d["effect.fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen"]["pattern"], "1")
        app = FX.apply_plan("[general]\nchain = sharpen\n", plan, R.ini_set, R.ini_parse, append=True)
        self.assertEqual(R.parse_list(R.ini_get(app, "general", "chain"))[0], "sharpen")


def _with_env(env: dict, fn):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class ReShadeImport(unittest.TestCase):
    def test_sorting_order(self):
        g = {"Techniques": "B@b.fx,A@a.fx,Old,D@d.fx",
             "TechniqueSorting": "A@a.fx,X@x.fx,Old@o.fx,B@b.fx"}
        # sorting order, filtered by Techniques; unsorted enabled ones last
        self.assertEqual(FX.ordered_techniques(g), ["A@a.fx", "Old", "B@b.fx", "D@d.fx"])
        self.assertEqual(FX.ordered_techniques({"Techniques": "B,A"}), ["B", "A"])
        self.assertEqual(FX.ordered_techniques({"TechniqueSorting": "A@a.fx"}), [])

    def test_resolve_case_and_subdirs(self):
        idx = {"r1/Shaders/SMAA.fx": ["SMAA"], "r2/Shaders/Sub/SMAA.fx": ["SMAA"],
               "r2/Shaders/Deband.fx": ["Deband"]}
        origin = {"r1/Shaders/SMAA.fx": 0, "r2/Shaders/Sub/SMAA.fx": 1, "r2/Shaders/Deband.fx": 1}
        self.assertEqual(FX.resolve_fx_file("deband.FX", idx)[0], "r2/Shaders/Deband.fx")
        self.assertEqual(FX.resolve_fx_file("Sub\\SMAA.fx", idx)[0], "r2/Shaders/Sub/SMAA.fx")
        self.assertEqual(FX.resolve_fx_file("SMAA.fx", idx, origin, {1})[0], "r2/Shaders/Sub/SMAA.fx")
        self.assertEqual(FX.resolve_fx_file("SMAA.fx", idx, origin, set())[0], "r1/Shaders/SMAA.fx")
        self.assertIsNone(FX.resolve_fx_file("Nope.fx", idx)[0])

    def test_missing_and_duplicates(self):
        pre = FX.parse_reshade_preset(
            "Techniques=MXAO@qUINT_mxao.fx,LumaSharpen@LumaSharpen.fx,LumaSharpen@LumaSharpen.fx+2,"
            "Gone@LumaSharpen.fx\nKeyLumaSharpen=46,0,0,0\n[LumaSharpen.fx+2]\nsharp_strength=9\n"
            "[LumaSharpen.fx]\nsharp_strength=1\n")
        plan = FX.preset_to_ini(pre, INDEX)
        self.assertEqual(plan["chain"], ["fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen"])
        self.assertEqual(plan["params"]["effect.fx:sweetfx/Shaders/LumaSharpen.fx:LumaSharpen"],
                         {"sharp_strength": "1"})
        miss = {(f, t) for f, t, _ in plan["missing"]}
        self.assertIn(("qUINT_mxao.fx", "MXAO"), miss)
        self.assertIn(("sweetfx/Shaders/LumaSharpen.fx", "Gone"), miss)
        self.assertIn("bring your own", [h for f, t, h in plan["missing"] if t == "MXAO"][0])
        self.assertTrue(any("toggle key" in n for n in plan["notes"]))
        self.assertTrue(any("duplicate" in n for n in plan["notes"]))

    def test_repo_hints(self):
        self.assertIn("refrakt fx fetch prod80", FX.repo_hint("PD80_04_Color_Balance.fx"))
        self.assertIn("refrakt fx fetch sweetfx", FX.repo_hint("Shaders\\Vibrance.fx"))
        self.assertIn("bring your own", FX.repo_hint("MartysMods_MXAO.fx"))
        self.assertIn("cshade", FX.repo_hint("cCAS.fx"))
        self.assertIn("unknown", FX.repo_hint("combine.fx"))

    def test_search_paths(self):
        sp = FX.parse_search_paths(r".\reshade-shaders\Shaders\**, Z:\home\u\fx, C:\x, ~/y/**", Path("/g"))
        self.assertEqual(sp[0], (Path("/g/reshade-shaders/Shaders"), True))
        self.assertEqual(sp[1], (Path("/home/u/fx"), False))
        self.assertEqual(len(sp), 3)  # C:\x is not reachable from Linux
        self.assertTrue(sp[2][1] and str(sp[2][0]).endswith("/y"))
        self.assertEqual(FX.format_search_paths(sp[:2]), "/g/reshade-shaders/Shaders/**, /home/u/fx")

    def test_reshade_ini_and_import(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "game"
            sh = g / "reshade-shaders/Shaders/Sub"
            sh.mkdir(parents=True)
            (g / "reshade-shaders/Textures").mkdir()
            (sh / "Bloom Thing.fx").write_text("technique Bloom {}\n")
            (g / "reshade-shaders/Shaders/Top.fx").write_text("technique Top {}\n")
            (g / "ReShade.ini").write_text(
                "[GENERAL]\nEffectSearchPaths=.\\reshade-shaders\\Shaders\\**\n"
                "TextureSearchPaths=.\\reshade-shaders\\Textures,.\\missing\n"
                "PreprocessorDefinitions=RESHADE_DEPTH_INPUT_IS_REVERSED=1\n")
            rs = FX.parse_reshade_ini((g / "ReShade.ini").read_text(), g)
            self.assertEqual(rs["effect_paths"], [(g / "reshade-shaders/Shaders", True)])
            self.assertEqual(rs["texture_paths"], [(g / "reshade-shaders/Textures", False)])
            self.assertTrue(any("does not exist" in w for w in rs["warnings"]))
            (g / "My.ini").write_text("Techniques=Top@Top.fx,Bloom@Bloom Thing.fx\n"
                                      "TechniqueSorting=Bloom@Bloom Thing.fx,Top@Top.fx\n"
                                      "PreprocessorDefinitions=FOO=2\n[Bloom Thing.fx]\nX=1,2\n")
            env = {"REFRAKT_SHADER_DIR": str(Path(d) / "none"), "REFRAKT_FX_BUNDLED_DIR": str(Path(d) / "none2")}
            # ReShade.ini is found next to the preset
            plan = _with_env(env, lambda: FX.import_reshade(g / "My.ini", None, {}))
            self.assertEqual(plan["chain"], ["fx:Sub/Bloom%20Thing.fx:Bloom", "fx:Top.fx:Top"])
            self.assertEqual(plan["defines"], "RESHADE_DEPTH_INPUT_IS_REVERSED=1, FOO=2")
            self.assertEqual(plan["search_paths"], f"{g}/reshade-shaders/Shaders/**")
            self.assertEqual(plan["texture_paths"], f"{g}/reshade-shaders/Textures")
            self.assertEqual(plan["params"]["effect.fx:Sub/Bloom%20Thing.fx:Bloom"], {"X.x": "1", "X.y": "2"})
            text = FX.preset_text(plan, "My", "My.ini")
            pre = R.ini_parse(text)
            self.assertEqual(pre["general"]["order"], "manual")
            self.assertEqual(pre["fx"]["search_paths"], f"{g}/reshade-shaders/Shaders/**")
            # applying it: defines replaced, search paths added, effect sections replaced
            cfg = ("[general]\nchain = sharpen\n[fx]\ndefines = OLD=1\ndefines.x.fx = Y=1\nsearch_paths = /a\n"
                   "[effect.sharpen]\nstrength = 1\n")
            out = R.ini_parse(R.apply_preset(cfg, text))
            self.assertEqual(out["fx"]["defines"], "RESHADE_DEPTH_INPUT_IS_REVERSED=1, FOO=2")
            self.assertNotIn("defines.x.fx", out["fx"])
            self.assertEqual(out["fx"]["search_paths"], f"/a, {g}/reshade-shaders/Shaders/**")
            self.assertNotIn("effect.sharpen", out)
            # a preset without [fx] keeps the user's [fx]
            out2 = R.ini_parse(R.apply_preset(cfg, "[general]\nchain = vignette\n"))
            self.assertEqual(out2["fx"]["defines"], "OLD=1")

    def test_effect_name_encoding(self):
        self.assertEqual(FX.effect_name("a b/x,y%.fx", "T"), "fx:a%20b/x%2Cy%25.fx:T")

    def test_preset_import_command(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"XDG_CONFIG_HOME": str(Path(d) / "cfg"),
                   "REFRAKT_CONFIG": str(Path(d) / "cfg/refrakt/refrakt.ini"),
                   "REFRAKT_SHADER_DIR": str(Path(d) / "shaders"), "REFRAKT_FX_BUNDLED_DIR": str(Path(d) / "nb")}
            (Path(d) / "shaders/r/Shaders").mkdir(parents=True)
            (Path(d) / "shaders/r/Shaders/Vibrance.fx").write_text("technique Vibrance {}\n")
            (Path(d) / "p.ini").write_text("Techniques=Vibrance@Vibrance.fx,MXAO@qUINT_mxao.fx\n"
                                           "[Vibrance.fx]\nVibrance=0.2\n")
            a = R.make_parser().parse_args(["preset", "import", str(Path(d) / "p.ini"), "--name", "Imp", "--apply"])
            self.assertEqual(_with_env(env, lambda: R.cmd_preset(a)), 0)
            pre = (Path(d) / "cfg/refrakt/presets/Imp.ini").read_text()
            self.assertIn("chain = fx:r/Shaders/Vibrance.fx:Vibrance", pre)
            cfg = R.ini_parse((Path(d) / "cfg/refrakt/refrakt.ini").read_text())
            self.assertEqual(cfg["general"]["chain"], "fx:r/Shaders/Vibrance.fx:Vibrance")
            self.assertEqual(cfg["effect.fx:r/Shaders/Vibrance.fx:Vibrance"]["Vibrance"], "0.2")


class Upstream(unittest.TestCase):
    """refrakt shaders update: latest, pinned fallback, offline, never bundled."""

    def setUp(self):
        self.saved = {k: getattr(FX, k) for k in ("github_head", "_download", "check_tree", "apply_patches")}
        self.fetched: list[str] = []

        def dl(s, ref, tmp):
            self.fetched.append(ref)
            (tmp / "CRCGI_v3.fx").write_text(f"// {ref}\n")
            (tmp / "LICENSE").write_text("licence\n")
        FX._download = dl
        FX.apply_patches = lambda name, tree, log=print: True

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(FX, k, v)

    def test_sources_not_bundled(self):
        for n, s in FX.UPSTREAM.items():
            self.assertFalse(s["bundle"], n)
            self.assertEqual(s["fetch"], "upstream-latest")
            self.assertRegex(s["pin"], r"^[0-9a-f]{40}$")
        self.assertTrue(FX.UPSTREAM["crcgi"]["install"])
        self.assertFalse(FX.UPSTREAM["lumenitefx"]["install"])

    def test_latest_then_fallback(self):
        pin = FX.UPSTREAM["crcgi"]["pin"]
        quiet = lambda m: None  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            FX.github_head = lambda repo, branch: "a" * 40
            FX.check_tree = lambda tree, files, log=print: "a" * 10 not in (tree / files[0]).read_text()
            self.assertTrue(FX.update_upstream("crcgi", root, log=quiet))
            self.assertEqual(self.fetched, ["a" * 40, pin])  # latest broken -> pinned
            m = FX.read_meta(root / "crcgi")
            self.assertEqual((m["commit"], m["pinned"]), (pin, True))
            self.assertTrue((root / "crcgi/LICENSE").is_file())
            # offline: keeps the installed copy, downloads nothing
            FX.github_head = lambda repo, branch: None
            self.fetched.clear()
            self.assertTrue(FX.update_upstream("crcgi", root, log=quiet))
            self.assertEqual(self.fetched, [])
            # a working latest replaces the pinned one; then it is up to date
            FX.github_head = lambda repo, branch: "b" * 40
            FX.check_tree = lambda tree, files, log=print: True
            self.assertTrue(FX.update_upstream("crcgi", root, log=quiet))
            self.assertEqual(FX.read_meta(root / "crcgi")["commit"], "b" * 40)
            self.fetched.clear()
            self.assertTrue(FX.update_upstream("crcgi", root, log=quiet))
            self.assertEqual(self.fetched, [])
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["crcgi"])  # no temp dirs left

    def test_offline_fresh_install_uses_pin(self):
        with tempfile.TemporaryDirectory() as d:
            FX.github_head = lambda repo, branch: None
            FX.check_tree = lambda tree, files, log=print: None  # no checker available
            self.assertTrue(FX.update_upstream("crcgi", Path(d), log=lambda m: None))
            self.assertEqual(self.fetched, [FX.UPSTREAM["crcgi"]["pin"]])

    def test_background_check_is_daily_and_opt_in(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            env = {"REFRAKT_SHADER_DIR": str(Path(d) / "sh"), "XDG_CACHE_HOME": str(Path(d) / "c")}
            calls = []
            real = subprocess.Popen
            subprocess.Popen = lambda *a, **k: calls.append(a)
            try:
                _with_env(env, lambda: FX.maybe_background_update(Path("refrakt.py")))
                self.assertEqual(calls, [])  # nothing installed: never fetches on its own
                (Path(d) / "sh/crcgi").mkdir(parents=True)
                (Path(d) / "sh/crcgi" / FX.SOURCE_META).write_text("{}")
                _with_env(env, lambda: FX.maybe_background_update(Path("refrakt.py")))
                _with_env(env, lambda: FX.maybe_background_update(Path("refrakt.py")))
                self.assertEqual(len(calls), 1)  # stamp: once a day
            finally:
                subprocess.Popen = real


class Scan(unittest.TestCase):
    def test_techniques(self):
        src = "// technique Commented\n/* technique Block */\ntechnique A < ui_label = \"x\"; >\n{}\ntechnique B{}\n"
        self.assertEqual(FX.find_techniques(src), ["A", "B"])
        # tooltips and #define bodies are not declarations
        src = ('technique C < ui_tooltip = "Place this technique before X"; > {}\n'
               "#define MAKE(n) \\\n  technique n {}\n  #define X technique Y\nMAKE(D)\n")
        self.assertEqual(FX.find_techniques(src), ["C"])

    def test_scan_dir(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "repo/Shaders"
            p.mkdir(parents=True)
            (p / "X.fx").write_text("technique One {}\ntechnique Two {}\n")
            self.assertEqual(FX.scan_fx(Path(d)), {"repo/Shaders/X.fx": ["One", "Two"]})


class Extract(unittest.TestCase):
    def test_safe_extract(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            def add(name, data=b"x", kind=tarfile.REGTYPE, link=""):
                ti = tarfile.TarInfo(name)
                ti.type = kind
                ti.linkname = link
                ti.size = len(data) if kind == tarfile.REGTYPE else 0
                tf.addfile(ti, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
            add("top/Shaders/A.fx", b"technique A {}")
            add("top/../../evil.txt")
            add("top/link", kind=tarfile.SYMTYPE, link="/etc/passwd")
        with tempfile.TemporaryDirectory() as d:
            n = FX.safe_extract(buf.getvalue(), Path(d) / "out")
            self.assertEqual(n, 1)
            self.assertTrue((Path(d) / "out/Shaders/A.fx").exists())
            self.assertFalse((Path(d) / "evil.txt").exists())
            self.assertFalse((Path(d) / "out/link").exists())

    def test_sources_permissive(self):
        for n, s in FX.SOURCES.items():
            lic = [s["licence"]] if s.get("licence") else list(s["files"].values())
            for x in lic:
                self.assertIn(x, FX.PERMISSIVE, n)
        for n in FX.DEFAULT_SET:
            self.assertIn(n, FX.SOURCES)


def _tarball(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in files.items():
            data = text.encode()
            ti = tarfile.TarInfo("repo-sha/" + name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


class Curated(unittest.TestCase):
    def test_manifest(self):
        ok = FX.PERMISSIVE | FX.CURATED_ATTRIBUTION
        for name, p in FX.CURATED_PACKS.items():
            self.assertRegex(p["commit"], r"^[0-9a-f]{40}$", name)
            self.assertIn(FX.tier_of(name), FX.TIER_DIRS, name)
            self.assertTrue(p["author"] and p["repo"].count("/") == 1, name)
            if FX.tier_of(name) == "curated":
                self.assertIn(p["licence"], ok, name)  # tier 1: redistributable only
                self.assertTrue(p["licence_marker"], name)
            else:  # tier 2: what the user is shown before consenting
                self.assertTrue(p["licence"] and p["licence_summary"], name)
            self.assertTrue(FX.curated_for_pack(name), f"{name}: pack without entries")
        for i, e in FX.CURATED.items():
            self.assertIn(e["pack"], FX.CURATED_PACKS, i)
            self.assertIn(e["category"], FX.CURATED_CATEGORIES, i)
            self.assertTrue(e["file"].endswith(".fx") and e["technique"] and e.get("why"), i)
            if FX.tier_of(e["pack"]) == "curated":
                self.assertIn(e.get("licence", FX.CURATED_PACKS[e["pack"]]["licence"]), ok, i)
            else:
                self.assertFalse(e.get("default"), f"{i}: from-author entries are never installed by default")
            self.assertEqual(len(e["ms"]), 2, i)
        all_ids = {i for ids in FX.resolve_curated_names(["curated-all"]).values() for i in ids}
        self.assertFalse({i for i in all_ids if FX.tier_of(FX.CURATED[i]["pack"]) == "author"})
        self.assertNotIn(None, FX.resolve_curated_names(["curated", "curated-all", *FX.CURATED_PACKS]).values())
        self.assertIsNone(FX.resolve_curated_names(["nope"]))
        defaults = FX.resolve_curated_names(["curated"])
        self.assertTrue(all(FX.CURATED[i]["default"] for ids in defaults.values() for i in ids))

    def test_install(self):
        saved = {k: getattr(FX, k) for k in ("CURATED_PACKS", "CURATED", "_get", "check_tree")}
        calls = []
        upstream = {"LICENSE": "MIT License\n", "Shaders/A.fx": '#include "A.fxh"\ntechnique A {}\n',
                    "Shaders/A.fxh": "//\n", "Shaders/B.fx": "technique B {}\n", "Shaders/Other.fx": "technique O {}\n"}

        def get(url, timeout=60):
            calls.append(url)
            return _tarball(upstream)
        try:
            FX.CURATED_PACKS = {"p": {"repo": "o/r", "commit": "c" * 40, "author": "a", "licence": "MIT",
                                      "licence_file": "LICENSE", "licence_marker": "MIT License"}}
            FX.CURATED = {"a": {"pack": "p", "file": "Shaders/A.fx", "technique": "A", "needs": ["Shaders/A.fxh"],
                                "category": "lut", "default": True},
                          "b": {"pack": "p", "file": "Shaders/B.fx", "technique": "B", "category": "lut",
                                "default": False}}
            FX._get = get
            FX.check_tree = lambda tree, files, log=print, defines=None: "Shaders/B.fx" not in files
            quiet = lambda m: None  # noqa: E731
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.assertTrue(FX.update_curated("p", root, ["a"], log=quiet))
                dest = root / "curated/p"
                self.assertEqual(sorted(str(f.relative_to(dest)) for f in dest.rglob("*") if f.is_file()),
                                 [FX.SOURCE_META, "LICENSE", "Shaders/A.fx", "Shaders/A.fxh"])
                self.assertEqual(FX.installed_curated(root), {"p": ["a"]})
                self.assertTrue(FX.update_curated("p", root, ["a"], log=quiet))
                self.assertEqual(len(calls), 1)  # pinned and installed: no network
                # B does not compile: left out, A kept
                self.assertTrue(FX.update_curated("p", root, ["b"], log=quiet))
                self.assertEqual(FX.installed_curated(root), {"p": ["a"]})
                # licence changed upstream: nothing replaced
                upstream["LICENSE"] = "Some other licence\n"
                self.assertTrue(FX.update_curated("p", root, ["a"], force=True, log=quiet))
                self.assertTrue((dest / "LICENSE").read_text().startswith("MIT"))
                self.assertEqual(sorted(p.name for p in (root / "curated").iterdir()), ["p"])  # no temp dirs
        finally:
            for k, v in saved.items():
                setattr(FX, k, v)

    def test_author_tier_needs_consent(self):
        saved = {k: getattr(FX, k) for k in ("CURATED_PACKS", "CURATED", "_get", "check_tree")}
        calls = []
        upstream = {"Shaders/C.fx": "// Copyright X. All rights reserved.\ntechnique C {}\n"}

        def get(url, timeout=60):
            calls.append(url)
            return _tarball(upstream)
        try:
            FX.CURATED_PACKS = {"q": {"tier": "author", "repo": "o/q", "commit": "d" * 40, "author": "X",
                                      "licence": "LicenseRef-x", "licence_file": None,
                                      "licence_marker": "All rights reserved", "licence_summary": "no licence"}}
            FX.CURATED = {"c": {"pack": "q", "file": "Shaders/C.fx", "technique": "C", "category": "clarity",
                                "default": False}}
            FX._get = get
            FX.check_tree = lambda tree, files, log=print, defines=None: True
            quiet = lambda m: None  # noqa: E731
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.assertFalse(FX.update_curated("q", root, ["c"], log=quiet))  # no consent: nothing fetched
                self.assertEqual(calls, [])
                self.assertEqual(FX.resolve_curated_names(["curated", "curated-all"]), {})
                self.assertTrue(FX.update_curated("q", root, ["c"], accepted=True, log=quiet))
                dest = root / "from-author/q"
                self.assertEqual((dest / "Shaders/C.fx").read_text(), upstream["Shaders/C.fx"])  # unmodified
                m = FX.read_meta(dest)
                self.assertEqual((m["tier"], m["entries"]), ("author", ["c"]))
                self.assertIn("personal use", m["consent"])
                self.assertTrue(FX.update_curated("q", root, [], log=quiet))  # installed: no consent needed
                j = FX.curated_json(root)
                self.assertEqual((j[0]["tier"], j[0]["installed"]), ("author", True))
                self.assertIn("personal use", j[0]["notice"])
        finally:
            for k, v in saved.items():
                setattr(FX, k, v)

    def test_licence_check_manifest_exemption(self):
        import subprocess
        script = Path(__file__).resolve().parents[2] / "tools/check-licences.sh"
        g = "G" + "PL"
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "cli").mkdir()
            m = Path(d) / "cli/refrakt_fx.py"
            # REUSE-IgnoreStart
            m.write_text(f'# SPDX-License-Identifier: MIT-0\nX = {{\n    "licence": "{g}-3.0-only",\n}}\n')
            # REUSE-IgnoreEnd

            def run():
                # not a work tree even when TMPDIR is inside the checkout (meson test): the script uses find
                env = {**os.environ, "GIT_DIR": str(Path(d) / "no-repo")}
                return subprocess.run(["bash", str(script), d], cwd=d, env=env, capture_output=True, text=True)
            r = run()
            self.assertEqual(r.returncode, 0, r.stdout)
            m.write_text(m.read_text() + f"# taken from a {g}-3.0 project\n")  # not metadata: rejected
            self.assertNotEqual(run().returncode, 0)
            # REUSE-IgnoreStart
            m.write_text('# SPDX-License-Identifier: MIT-0\n')
            # REUSE-IgnoreEnd
            # REUSE-IgnoreStart
            (Path(d) / "cli/other.py").write_text(f'# SPDX-License-Identifier: MIT-0\nL = {{"licence": "{g}-3.0"}}\n')
            # REUSE-IgnoreEnd
            self.assertNotEqual(run().returncode, 0)  # only the manifest is exempt

    def test_technique_via_include(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Shaders"
            p.mkdir()
            (p / "Pack.fxh").write_text("#define TexName X\ntechnique PD_Technique_Name { pass {} }\n")
            (p / "Lut.fx").write_text('#define PD_Technique_Name real_lut\n#include "Pack.fxh"\n')
            (p / "Raw.fx").write_text('#include "Pack.fxh"\n')  # macro never defined: not a name
            self.assertEqual(FX.scan_fx(Path(d)), {"Shaders/Lut.fx": ["real_lut"],
                                                   "Shaders/Raw.fx": ["PD_Technique_Name"]})


class Cli(unittest.TestCase):
    def test_parser(self):
        a = R.make_parser().parse_args(["fx", "import", "p.ini", "--dry-run"])
        self.assertEqual((a.command, a.fx_command, a.preset, a.dry_run), ("fx", "import", "p.ini", True))


if __name__ == "__main__":
    unittest.main()
